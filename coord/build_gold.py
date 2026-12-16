"""Build gold locations for SWE-bench Lite and check them against moatless's expected_spans.

Reads gold patches and base commits from moatless/benchmark/swebench_lite_all_evaluations.json
and file contents from local clones (tmp/repos/swe-bench_<owner>__<repo>). No network, no LLM.

    python -m coord.build_gold --out data/gold/lite_gold_locations.json
"""

import argparse
import json
import os
from collections import Counter
from typing import Dict, List, Set

from coord.targets import git_source_at, gold_locations

DATASET = "moatless/benchmark/swebench_lite_all_evaluations.json"


def _span_kind(span_id: str) -> str:
    if span_id in ("imports", "docstring") or span_id.startswith("impl"):
        return "module"
    return "entity"


def expected_entities(expected_spans: Dict[str, List[str]]) -> Set[str]:
    """Moatless spans normalized to our convention.

    Moatless lists a class span next to the method that was edited (``C`` and ``C.m``) and numbers
    chunks of a class body (``C:32``). We keep only the most specific entity.
    """
    entities = {
        f"{path}:{span.split(':')[0]}"
        for path, spans in expected_spans.items()
        for span in spans
        if _span_kind(span) == "entity"
    }
    return {e for e in entities if not any(o.startswith(e + ".") for o in entities)}


def classify(ours: Set[str], expected: Set[str], added: Set[str] = frozenset()) -> str:
    if ours == expected:
        return "match"
    ours_only, exp_only = ours - expected, expected - ours
    # Differences explained by a newly defined class/function: moatless names the new entity,
    # we credit the existing class (or the module) it was added to.
    containers = {a.rsplit(".", 1)[0] for a in added if "." in a.split(":", 1)[1]}
    if exp_only <= added and ours_only <= containers:
        return "added_definition"
    # A pure insertion of a new method: we credit the enclosing class (the only entity that exists
    # at the base commit); moatless names the new method, which exists only after the patch.
    if ours_only and exp_only and all(any(e.startswith(c + ".") for c in ours_only) for e in exp_only):
        return "insertion_into_class"
    if not ours_only:
        return "expected_superset"
    if not exp_only:
        return "ours_superset"
    return "different"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--repo-dir", default=os.getenv("REPO_DIR", "tmp/repos"))
    parser.add_argument("--out", default="data/gold/lite_gold_locations.json")
    parser.add_argument("--report", default="data/gold/lite_gold_check.json")
    args = parser.parse_args()

    with open(args.dataset) as f:
        instances = json.load(f)

    gold_out = {}
    disagreements = []
    stats = Counter()
    for inst in instances:
        repo_dir = os.path.join(args.repo_dir, f"swe-bench_{inst['repo'].replace('/', '__')}")
        if not os.path.isdir(os.path.join(repo_dir, ".git")):
            stats["missing_repo"] += 1
            continue
        get_source = git_source_at(repo_dir, inst["base_commit"])
        # Innermost is kept for reference; outermost-function matches moatless spans and is the study's level
        inner = gold_locations(inst["golden_patch"], get_source)
        gold = gold_locations(inst["golden_patch"], get_source, outermost_function=True)

        expected = inst.get("expected_spans") or {}
        exp_files = set(expected)
        exp_entities = expected_entities(expected)

        stats["instances"] += 1
        stats["multi_file"] += gold.is_multi_file
        stats["files_match"] += gold.files == exp_files
        stats["entities_match"] += gold.entities == exp_entities
        kind = classify(gold.entities, exp_entities, gold.added_entities)
        stats[f"kind_{kind}"] += 1
        stats["multi_entity"] += len(gold.entities) > 1
        stats["multi_location_incl_module"] += len(gold.entities) + len(gold.module_level_files) >= 2
        stats["unparsed"] += bool(gold.unparsed_files)
        stats["module_only"] += not gold.entities and bool(gold.module_level_files)
        stats["nested_def_collapsed"] += inner.entities != gold.entities
        stats["patches_with_shifted_hunks"] += gold.shifted_hunks > 0
        stats["patches_with_unlocated_hunks"] += gold.unlocated_hunks > 0

        gold_out[inst["instance_id"]] = {
            "repo": inst["repo"],
            "base_commit": inst["base_commit"],
            "files": sorted(gold.files),
            "entities": sorted(gold.entities),
            "entities_innermost": sorted(inner.entities),
            "added_entities": sorted(gold.added_entities),
            "module_level_files": sorted(gold.module_level_files),
            "new_files": sorted(gold.new_files),
            "unparsed_files": sorted(gold.unparsed_files),
            "multi_file": gold.is_multi_file,
            # Lite gold patches are all single-file, so multi-location analyses count locations instead of files:
            # primary = 2+ gold functions/classes; sensitivity = also counting module-level edits (mostly imports)
            "n_entities": len(gold.entities),
            "multi_location": len(gold.entities) >= 2,
            "multi_location_incl_module": len(gold.entities) + len(gold.module_level_files) >= 2,
        }
        if gold.files != exp_files or gold.entities != exp_entities:
            disagreements.append({
                "instance_id": inst["instance_id"],
                "kind": kind,
                "ours_only": sorted((gold.entities - exp_entities) | (gold.files - exp_files)),
                "expected_only": sorted((exp_entities - gold.entities) | (exp_files - gold.files)),
                "expected_spans": expected,
            })

    for path in (args.out, args.report):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(gold_out, f, indent=1, sort_keys=True)
    with open(args.report, "w") as f:
        json.dump({"stats": stats, "disagreements": disagreements}, f, indent=1)

    n = stats["instances"] or 1
    print(f"instances checked: {stats['instances']} (missing repo: {stats['missing_repo']})")
    print(f"file sets match expected_spans:   {stats['files_match']}/{n} ({stats['files_match'] / n:.1%})")
    print(f"entity sets match expected_spans: {stats['entities_match']}/{n} ({stats['entities_match'] / n:.1%})")
    print(f"multi-file gold: {stats['multi_file']} | module-level only: {stats['module_only']} | "
          f"unparsed files: {stats['unparsed']} | nested defs collapsed: {stats['nested_def_collapsed']}")
    kinds = {k[5:]: v for k, v in sorted(stats.items()) if k.startswith("kind_")}
    print(f"entity comparison: {kinds}")
    print(f"multi-location (2+ functions/classes): {stats['multi_entity']} | "
          f"incl. module-level edits: {stats['multi_location_incl_module']}")
    print(f"patches with hunks placed by context: {stats['patches_with_shifted_hunks']} | "
          f"with hunks not found: {stats['patches_with_unlocated_hunks']}")
    print(f"disagreements written to {args.report}")


if __name__ == "__main__":
    main()
