"""Instance-keyed cache of the shared localization prefix (pipeline stages 1-6).

Every condition of the factorial deliberates over the same winning chain, so stages 1-6
(entity extraction, graph search, diverse chain selection, chain code, chain vote) run once per
instance and all 16 conditions read the stored result. Localization is not repeatable run to run,
so this cache is what holds it constant across conditions.

An entry is stored only when none of its LLM calls failed: many localization stages fall back to
heuristics on a failed call, and a degraded localization must not be shared by every condition.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

CACHE_VERSION = "v1"
DEFAULT_ROOT = os.path.join("data", "loc_cache")

# How localization ended. Only 'ok' has a winning chain to deliberate over; the other two are
# shared outcomes too, so every condition records the same failure without rerunning localization.
STATUSES = ("ok", "no_initial_entities", "no_winning_chain")

REQUIRED_KEYS = ("version", "instance_id", "status", "model", "llm_calls", "failed_llm_calls",
                 "initial_entities", "all_chains", "chains_with_code", "voting_result", "chain_info",
                 "chain_hashes", "chain_info_sha256")


class CacheError(Exception):
    """A cache entry is malformed, degraded, or was built under different settings."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chain_hashes(chains_with_code: List[Dict[str, Any]]) -> Dict[str, str]:
    """Hash of each chain's entities and code, to detect an entry edited after it was built."""
    return {c["chain_id"]: _sha256(json.dumps(c.get("entities_with_code", []), sort_keys=True, ensure_ascii=False))
            for c in chains_with_code}


def make_entry(localization: Dict[str, Any], calls: Iterable[Dict[str, Any]], model: str) -> Dict[str, Any]:
    """Build a cache entry from a localization result and the `llm_call` records of the run that made it."""
    calls = list(calls)
    chains = localization.get("chains_with_code") or []
    chain_info = localization.get("chain_info")
    return {
        "version": CACHE_VERSION,
        "instance_id": localization["instance_id"],
        "status": localization["status"],
        "model": model,
        "created": datetime.now(timezone.utc).isoformat(),
        "llm_calls": len(calls),
        "failed_llm_calls": sum(not c.get("ok") for c in calls),
        "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
        "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls),
        "initial_entities": localization.get("initial_entities") or [],
        "all_chains": localization.get("all_chains") or [],
        "chains_with_code": chains,
        "voting_result": localization.get("voting_result"),
        # The winning chain exactly as the deliberation agents see it
        "chain_info": chain_info,
        "chain_hashes": chain_hashes(chains),
        "chain_info_sha256": _sha256(chain_info) if chain_info is not None else None,
    }


def validate_entry(entry: Dict[str, Any], model: Optional[str] = None) -> None:
    """Raise CacheError unless the entry is complete, undegraded and (if given) built with `model`."""
    missing = [k for k in REQUIRED_KEYS if k not in entry]
    if missing:
        raise CacheError(f"missing keys {missing}")
    iid = entry["instance_id"]
    if entry["version"] != CACHE_VERSION:
        raise CacheError(f"{iid}: version {entry['version']!r}, expected {CACHE_VERSION!r}")
    if entry["status"] not in STATUSES:
        raise CacheError(f"{iid}: unknown status {entry['status']!r}")
    if entry["failed_llm_calls"]:
        raise CacheError(f"{iid}: {entry['failed_llm_calls']} failed LLM calls; a degraded localization is never cached")
    if model is not None and entry["model"] != model:
        raise CacheError(f"{iid}: localization was built with {entry['model']!r}, this run uses {model!r}")
    if chain_hashes(entry["chains_with_code"]) != entry["chain_hashes"]:
        raise CacheError(f"{iid}: chain code does not match its stored hashes")
    if entry["status"] == "ok":
        winning = (entry["voting_result"] or {}).get("winning_chain")
        if not winning or not entry["chain_info"]:
            raise CacheError(f"{iid}: status 'ok' without a winning chain")
        if _sha256(entry["chain_info"]) != entry["chain_info_sha256"]:
            raise CacheError(f"{iid}: chain_info does not match its stored hash")


class LocalizationCache:
    """One JSON file per instance under <root>/<version>/."""

    def __init__(self, root: Optional[str] = None, version: str = CACHE_VERSION):
        self.root = root or os.getenv("COORD_LOC_CACHE_DIR") or DEFAULT_ROOT
        self.dir = os.path.join(self.root, version)

    def path(self, instance_id: str) -> str:
        return os.path.join(self.dir, f"{instance_id}.json")

    def exists(self, instance_id: str) -> bool:
        return os.path.exists(self.path(instance_id))

    def instance_ids(self) -> List[str]:
        if not os.path.isdir(self.dir):
            return []
        return sorted(f[:-5] for f in os.listdir(self.dir) if f.endswith(".json") and not f.startswith("_"))

    def load(self, instance_id: str, model: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The validated entry, or None if the instance has not been localized yet."""
        if not self.exists(instance_id):
            return None
        with open(self.path(instance_id), encoding="utf-8") as f:
            entry = json.load(f)
        validate_entry(entry, model)
        return entry

    def save(self, entry: Dict[str, Any]) -> str:
        validate_entry(entry)
        os.makedirs(self.dir, exist_ok=True)
        path = self.path(entry["instance_id"])
        # Write then rename, so parallel builders and readers never see a half-written entry
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=1, ensure_ascii=False)
        os.replace(tmp, path)
        return path


def _entity_file(entity_id: str) -> str:
    return entity_id.split(":", 1)[0]


def chain_hits(entry: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    """Which candidate chains reach the gold locations (from data/gold/lite_gold_locations.json).

    A chain node hits when it is a gold function/class or is nested inside one; a node that only
    contains a gold location (e.g. its whole class) does not count, since its code is what agents see.
    """
    gold_entities = set(gold.get("entities", [])) | set(gold.get("entities_innermost", []))
    gold_files = set(gold.get("files", []))

    def entity_hit(eid: str) -> bool:
        return eid in gold_entities or any(eid.startswith(g + ".") for g in gold_entities)

    entity_chains, file_chains = [], []
    for chain in entry.get("chains_with_code", []):
        ids = [e["entity_id"] for e in chain.get("entities_with_code", [])]
        if any(entity_hit(i) for i in ids):
            entity_chains.append(chain["chain_id"])
        if any(_entity_file(i) in gold_files for i in ids):
            file_chains.append(chain["chain_id"])
    winning_id = (entry.get("voting_result") or {}).get("winning_chain_id")
    return {
        "n_chains": len(entry.get("chains_with_code", [])),
        "entity_hit_chains": entity_chains,
        "file_hit_chains": file_chains,
        "any_entity_hit": bool(entity_chains),
        "any_file_hit": bool(file_chains),
        "winning_chain_id": winning_id,
        "winning_entity_hit": winning_id in entity_chains,
        "winning_file_hit": winning_id in file_chains,
    }
