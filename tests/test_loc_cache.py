import copy
import json
import os
import tempfile
import unittest

from coord.loc_cache import CacheError, LocalizationCache, chain_hits, make_entry, validate_entry


def _chain(chain_id, entity_ids):
    return {"chain_id": chain_id,
            "entities_with_code": [{"entity_id": e, "type": "function", "code": f"def {e}(): pass"}
                                   for e in entity_ids]}


CHAINS = [
    _chain("chain_1", ["requests/api.py:request", "requests/models.py:PreparedRequest.prepare_method"]),
    _chain("chain_2", ["requests/sessions.py:Session.request", "requests/sessions.py:Session.send"]),
]
LOCALIZATION = {
    "instance_id": "psf__requests-2317",
    "status": "ok",
    "initial_entities": ["builtin_str"],
    "all_chains": [{"chain": ["requests/api.py:request"]}],
    "chains_with_code": CHAINS,
    "voting_result": {"success": True, "winning_chain_id": "chain_2", "winning_chain": CHAINS[1]},
    "chain_info": "**Winning Localization Chain (chain_2):** ...",
}
CALLS = [
    {"event": "llm_call", "ok": True, "prompt_tokens": 100, "completion_tokens": 10},
    {"event": "llm_call", "ok": True, "prompt_tokens": 50, "completion_tokens": None},
]


class MakeEntryTest(unittest.TestCase):
    def test_counts_calls_tokens_and_hashes(self):
        entry = make_entry(LOCALIZATION, CALLS, "gpt-6.1-sol")
        self.assertEqual((entry["llm_calls"], entry["failed_llm_calls"]), (2, 0))
        self.assertEqual((entry["prompt_tokens"], entry["completion_tokens"]), (150, 10))
        self.assertEqual(set(entry["chain_hashes"]), {"chain_1", "chain_2"})
        validate_entry(entry, model="gpt-6.1-sol")

    def test_failed_call_makes_entry_invalid(self):
        entry = make_entry(LOCALIZATION, CALLS + [{"event": "llm_call", "ok": False}], "m")
        self.assertEqual(entry["failed_llm_calls"], 1)
        with self.assertRaisesRegex(CacheError, "failed LLM calls"):
            validate_entry(entry)

    def test_model_mismatch_and_tampering_are_rejected(self):
        entry = make_entry(LOCALIZATION, CALLS, "gpt-6.1-sol")
        with self.assertRaisesRegex(CacheError, "built with"):
            validate_entry(entry, model="other-model")
        edited = copy.deepcopy(entry)
        edited["chains_with_code"][1]["entities_with_code"][0]["code"] = "changed"
        with self.assertRaisesRegex(CacheError, "hashes"):
            validate_entry(edited)
        edited = dict(entry, chain_info="changed")
        with self.assertRaisesRegex(CacheError, "chain_info"):
            validate_entry(edited)

    def test_failed_localizations_are_valid_shared_outcomes(self):
        entry = make_entry({"instance_id": "x", "status": "no_initial_entities"}, CALLS[:1], "m")
        validate_entry(entry)
        self.assertIsNone(entry["chain_info_sha256"])
        with self.assertRaisesRegex(CacheError, "without a winning chain"):
            validate_entry(dict(entry, status="ok"))


class LocalizationCacheTest(unittest.TestCase):
    def test_save_load_roundtrip_and_listing(self):
        with tempfile.TemporaryDirectory() as d:
            cache = LocalizationCache(root=d)
            self.assertIsNone(cache.load("psf__requests-2317"))
            path = cache.save(make_entry(LOCALIZATION, CALLS, "m"))
            self.assertEqual(path, os.path.join(d, "v1", "psf__requests-2317.json"))
            self.assertEqual(cache.load("psf__requests-2317", model="m")["chain_info"], LOCALIZATION["chain_info"])
            # Build logs and reports in the cache directory are not instances
            open(os.path.join(cache.dir, "_report.json"), "w").close()
            self.assertEqual(cache.instance_ids(), ["psf__requests-2317"])
            self.assertEqual([f for f in os.listdir(cache.dir) if f.endswith(".tmp")], [])

    def test_refuses_to_save_degraded_entry(self):
        with tempfile.TemporaryDirectory() as d:
            cache = LocalizationCache(root=d)
            with self.assertRaises(CacheError):
                cache.save(make_entry(LOCALIZATION, [{"ok": False}], "m"))
            self.assertFalse(cache.exists("psf__requests-2317"))

    def test_load_validates_file_on_disk(self):
        with tempfile.TemporaryDirectory() as d:
            cache = LocalizationCache(root=d)
            cache.save(make_entry(LOCALIZATION, CALLS, "m"))
            with open(cache.path("psf__requests-2317")) as f:
                entry = json.load(f)
            entry["version"] = "v0"
            with open(cache.path("psf__requests-2317"), "w") as f:
                json.dump(entry, f)
            with self.assertRaisesRegex(CacheError, "version"):
                cache.load("psf__requests-2317")


class ChainHitsTest(unittest.TestCase):
    def test_entity_and_file_hits(self):
        entry = make_entry(LOCALIZATION, CALLS, "m")
        gold = {"entities": ["requests/sessions.py:Session.request"], "entities_innermost": [],
                "files": ["requests/sessions.py"]}
        hits = chain_hits(entry, gold)
        self.assertEqual(hits["entity_hit_chains"], ["chain_2"])
        self.assertTrue(hits["winning_entity_hit"])
        self.assertTrue(hits["winning_file_hit"])

    def test_nested_node_hits_but_enclosing_class_does_not(self):
        chains = [_chain("chain_1", ["a.py:C.m.inner"]), _chain("chain_2", ["a.py:C"])]
        entry = make_entry(dict(LOCALIZATION, chains_with_code=chains,
                                voting_result={"success": True, "winning_chain_id": "chain_2",
                                               "winning_chain": chains[1]}), CALLS, "m")
        hits = chain_hits(entry, {"entities": ["a.py:C.m"], "files": ["a.py"]})
        self.assertEqual(hits["entity_hit_chains"], ["chain_1"])
        self.assertFalse(hits["winning_entity_hit"])
        self.assertEqual(hits["file_hit_chains"], ["chain_1", "chain_2"])


if __name__ == "__main__":
    unittest.main()
