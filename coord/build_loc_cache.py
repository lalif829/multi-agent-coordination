"""Build the shared localization cache (pipeline stages 1-6) for SWE-bench Lite instances.

Each instance runs localization and the chain vote once; every condition later reads the result.
This makes paid LLM calls (~180 per instance), so instances must be named explicitly, and
--dry-run shows what would run and the expected call and token counts first.

    python -m coord.build_loc_cache build --instances psf__requests-2317 --dry-run
    python -m coord.build_loc_cache build --all --workers 4
    python -m coord.build_loc_cache report
    python -m coord.build_loc_cache import-legacy <stage cache json> --call-log <jsonl>

The pipeline's repository helpers keep the current issue in module globals, so instances run in
separate processes (--workers), never threads. Each worker loads the embedding model (~2 GB RAM).
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = "moatless/benchmark/swebench_lite_all_evaluations.json"
GOLD = "data/gold/lite_gold_locations.json"
LOG_DIR = "tmp/logs/loc_cache"
# Localization + vote measured on psf__requests-2317 with gpt-6.1-sol
MEASURED = {"calls": 177, "prompt_tokens": 187_000, "completion_tokens": 36_500}

os.chdir(ROOT)
if os.path.join(ROOT, "localization") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "localization"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env", override=True)

from coord.loc_cache import LocalizationCache, chain_hits, make_entry  # noqa: E402

_PIPELINE = None


def _load_instances() -> Dict[str, Dict[str, Any]]:
    with open(DATASET) as f:
        return {i["instance_id"]: i for i in json.load(f)}


def _init_worker(max_calls: int) -> None:
    # torch must load before faiss (pulled in by the pipeline) on macOS
    import logging

    import torch  # noqa: F401

    from coord.llm import CallLogger, LLMClient, LLMConfig
    from entity_localization_pipeline import EntityLocalizationPipeline

    logging.basicConfig(level=logging.WARNING)
    config = LLMConfig.from_env()
    config.max_calls = max_calls
    global _PIPELINE
    _PIPELINE = EntityLocalizationPipeline(llm_client=LLMClient(config, CallLogger()),
                                           loc_cache=LocalizationCache())


def _localize_one(instance: Dict[str, Any], run_id: str, attempt: int) -> Dict[str, Any]:
    from coord.llm import CallLogger

    iid = instance["instance_id"]
    llm = _PIPELINE.llm
    llm.call_logger = CallLogger(os.path.join(LOG_DIR, f"{iid}.attempt{attempt}.jsonl"))
    llm.set_context(run_id=run_id, condition="localization", seed=0, attempt=attempt)
    llm.reset_call_count()
    # A retry replaces the earlier attempt's entry (a stored non-'ok' outcome)
    if attempt and _PIPELINE.loc_cache.exists(iid):
        os.remove(_PIPELINE.loc_cache.path(iid))
    start = time.monotonic()
    row = {"instance_id": iid, "attempt": attempt}
    try:
        entry = _PIPELINE.run_pipeline(instance, "context", max_initial_entities=5, localize_only=True)
        row.update({k: entry[k] for k in ("status", "stored", "llm_calls", "failed_llm_calls",
                                          "prompt_tokens", "completion_tokens")})
    except Exception as e:  # one instance's failure must not stop the build
        row.update(status="error", stored=False, error=f"{type(e).__name__}: {e}")
    row["wall_s"] = round(time.monotonic() - start, 1)
    return row


def _select(args, instances: Dict[str, Dict[str, Any]], cache: LocalizationCache) -> List[str]:
    if args.all:
        ids = sorted(instances)
    else:
        ids = list(args.instances)
        unknown = [i for i in ids if i not in instances]
        if unknown:
            raise SystemExit(f"not in SWE-bench Lite: {unknown}")
    if not args.force:
        ids = [i for i in ids if not cache.exists(i)]
    return ids[:args.limit] if args.limit else ids


def cmd_build(args) -> None:
    instances = _load_instances()
    cache = LocalizationCache()
    ids = _select(args, instances, cache)
    n = len(ids)
    print(f"{n} instance(s) to localize into {cache.dir} (cached ones skipped unless --force)")
    print(f"expected from the smoke run: ~{MEASURED['calls'] * n} calls, "
          f"~{MEASURED['prompt_tokens'] * n / 1e6:.2f}M input / {MEASURED['completion_tokens'] * n / 1e6:.2f}M "
          f"output tokens (larger repos may cost more); hard cap {args.max_calls} calls per attempt, "
          f"up to {1 + args.retries} attempt(s)")
    if args.dry_run or not ids:
        for i in ids:
            print(" ", i)
        return

    run_id = f"loc-cache-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    os.makedirs(cache.dir, exist_ok=True)
    build_log = os.path.join(cache.dir, "_build_log.jsonl")
    attempts = Counter()
    pending = list(ids)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                             initializer=_init_worker, initargs=(args.max_calls,)) as pool:
        futures = {}

        def submit(iid: str) -> None:
            futures[pool.submit(_localize_one, instances[iid], run_id, attempts[iid])] = iid
            attempts[iid] += 1

        for iid in pending:
            submit(iid)
        while futures:
            future = next(as_completed(futures))
            iid = futures.pop(future)
            row = future.result()
            row["run_id"] = run_id
            with open(build_log, "a") as f:
                f.write(json.dumps(row) + "\n")
            # Failed calls (or a crash) leave the instance uncached, and a localization that found no
            # winning chain removes the instance from every condition; both get fresh attempts, and the
            # last attempt's result stands
            if (not row["stored"] or row["status"] != "ok") and attempts[iid] <= args.retries:
                print(f"  {iid}: {row['status']}, stored={row['stored']} "
                      f"({row.get('failed_llm_calls', '-')} failed calls) - retrying")
                submit(iid)
                continue
            done += 1
            print(f"[{done}/{n}] {iid}: {row['status']} stored={row['stored']} calls={row.get('llm_calls')} "
                  f"{row['wall_s']}s {row.get('error', '')}", flush=True)


def cmd_report(args) -> None:
    cache = LocalizationCache()
    with open(GOLD) as f:
        gold = json.load(f)
    rows = []
    for iid in cache.instance_ids():
        entry = cache.load(iid)
        row = {"instance_id": iid, "status": entry["status"], "llm_calls": entry["llm_calls"],
               "prompt_tokens": entry["prompt_tokens"], "completion_tokens": entry["completion_tokens"],
               "multi_location": gold[iid]["multi_location"], **chain_hits(entry, gold[iid])}
        rows.append(row)
    n = len(rows)
    if not n:
        print(f"no entries in {cache.dir}")
        return

    def count(key: str) -> str:
        k = sum(r[key] for r in rows)
        return f"{k}/{n} ({100 * k / n:.0f}%)"

    summary = {
        "n": n,
        "status": dict(Counter(r["status"] for r in rows)),
        "any_chain_has_gold_entity": count("any_entity_hit"),
        "winning_chain_has_gold_entity": count("winning_entity_hit"),
        "any_chain_has_gold_file": count("any_file_hit"),
        "winning_chain_has_gold_file": count("winning_file_hit"),
        "mean_calls": round(sum(r["llm_calls"] for r in rows) / n, 1),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
    }
    out = os.path.join(cache.dir, "_report.json")
    with open(out, "w") as f:
        json.dump({"summary": summary, "instances": rows}, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"per-instance rows: {out}")


def cmd_import_legacy(args) -> None:
    """Convert a native timestamp-keyed stage cache (plus its call log) into a cache entry."""
    with open(args.stage_cache) as f:
        stages = json.load(f)
    stage6 = stages["stage_6_voting_result"]["data"]
    voting_result = stage6["voting_result"]
    iid = os.path.basename(os.path.dirname(os.path.abspath(args.stage_cache)))
    ok = bool(voting_result.get("success") and voting_result.get("winning_chain"))
    with open(args.call_log) as f:
        calls = [r for r in map(json.loads, f) if r.get("event") == "llm_call"
                 and r.get("context", {}).get("instance_id") == iid
                 and not str(r.get("tags", {}).get("stage", "")).startswith("plan_")]
    localization = {
        "instance_id": iid,
        "status": "ok" if ok else "no_winning_chain",
        "initial_entities": stages["stage_1_initial_entities"]["data"]["initial_entities"],
        "all_chains": stages["stage_3_localization_chains"]["data"]["all_chains"],
        "chains_with_code": stage6["chains_with_code"],
        "voting_result": voting_result,
        # The deliberation recorded the chain exactly as its agents saw it
        "chain_info": stages["stage_7_round1_analysis"]["data"]["chain_info"] if ok else None,
    }
    model = args.model or os.getenv("COORD_MODEL")
    entry = make_entry(localization, calls, model)
    path = LocalizationCache().save(entry)
    print(f"{iid}: {entry['status']}, {entry['llm_calls']} calls ({entry['failed_llm_calls']} failed), "
          f"model {model} -> {path}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="localize instances into the cache (paid LLM calls)")
    which = build.add_mutually_exclusive_group(required=True)
    which.add_argument("--instances", nargs="+", metavar="ID")
    which.add_argument("--all", action="store_true", help="all 300 Lite instances")
    build.add_argument("--limit", type=int, help="localize at most this many of the selected instances")
    build.add_argument("--workers", type=int, default=1, help="parallel processes (each loads the embedding model)")
    build.add_argument("--max-calls", type=int, default=400, help="hard cap on LLM calls per attempt")
    build.add_argument("--retries", type=int, default=1,
                       help="re-attempts for an instance that was not stored or found no winning chain")
    build.add_argument("--force", action="store_true", help="rebuild instances that are already cached")
    build.add_argument("--dry-run", action="store_true", help="list instances and expected cost; no LLM calls")
    build.set_defaults(func=cmd_build)

    report = sub.add_parser("report", help="chain-hit rates of cached localizations against gold")
    report.set_defaults(func=cmd_report)

    legacy = sub.add_parser("import-legacy", help="convert a native stage cache into a cache entry")
    legacy.add_argument("stage_cache")
    legacy.add_argument("--call-log", required=True, help="JSONL call log of the run that wrote stage_cache")
    legacy.add_argument("--model", help="model the run used (default: COORD_MODEL)")
    legacy.set_defaults(func=cmd_import_legacy)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
