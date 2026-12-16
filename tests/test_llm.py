import ast
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from coord.llm import CallLimitExceeded, CallLogger, LLMClient, LLMConfig, derive_seed

PIPELINE = os.path.join(os.path.dirname(__file__), "..", "localization", "entity_localization_pipeline.py")


class FakeCompletions:
    def __init__(self, outputs: List[Any]):
        # Each output is a response text, or an Exception to raise
        self.outputs = list(outputs)
        self.calls: List[Dict[str, Any]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=out))],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
            model="fake-model-2026",
            system_fingerprint="fp_x",
        )


def make_client(outputs, **config) -> (LLMClient, FakeCompletions):
    completions = FakeCompletions(outputs)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    cfg = LLMConfig(model="test-model", retry_backoff=0, **config)
    return LLMClient(cfg, CallLogger(), client=fake), completions


MESSAGES = [{"role": "user", "content": "hi"}]


class LLMClientTest(unittest.TestCase):
    def test_records_tokens_context_and_tags(self):
        client, completions = make_client(["hello"])
        client.set_context(instance_id="django__django-1", condition="A0B0C0D0", seed=0)
        result = client.complete(MESSAGES, temperature=0.7, max_tokens=50, tags={"stage": "plan_propose", "agent_id": 2})

        self.assertEqual(result.text, "hello")
        rec = client.call_logger.records[0]
        self.assertEqual(rec["event"], "llm_call")
        self.assertEqual((rec["prompt_tokens"], rec["completion_tokens"]), (11, 7))
        self.assertEqual(rec["context"]["instance_id"], "django__django-1")
        self.assertEqual(rec["tags"], {"stage": "plan_propose", "agent_id": 2})
        self.assertEqual(rec["response_model"], "fake-model-2026")
        self.assertTrue(rec["ok"])
        self.assertEqual(completions.calls[0]["model"], "test-model")
        self.assertEqual(completions.calls[0]["seed"], rec["seed"])

    def test_seed_is_deterministic_and_varies_by_agent_and_run_seed(self):
        client, _ = make_client(["a", "b", "c", "d"])
        client.set_context(instance_id="x", condition="c", seed=0)
        s1 = client.complete(MESSAGES, tags={"stage": "s", "agent_id": 1}).record.seed
        s1_again = client.complete(MESSAGES, tags={"stage": "s", "agent_id": 1}).record.seed
        s2 = client.complete(MESSAGES, tags={"stage": "s", "agent_id": 2}).record.seed
        client.update_context(seed=1)
        s1_seed1 = client.complete(MESSAGES, tags={"stage": "s", "agent_id": 1}).record.seed
        self.assertEqual(s1, s1_again)
        self.assertEqual(len({s1, s2, s1_seed1}), 3)

    def test_token_param_name_is_configurable(self):
        client, completions = make_client(["a"], token_param="max_completion_tokens")
        client.complete(MESSAGES, max_tokens=99)
        self.assertEqual(completions.calls[0]["max_completion_tokens"], 99)
        self.assertNotIn("max_tokens", completions.calls[0])

    def test_send_temperature_false_omits_temperature_but_logs_request(self):
        client, completions = make_client(["a"], send_temperature=False)
        rec = client.complete(MESSAGES, temperature=0.7).record
        self.assertNotIn("temperature", completions.calls[0])
        self.assertIsNone(rec.temperature)
        self.assertEqual(rec.temperature_requested, 0.7)

    def test_send_seed_false_omits_seed(self):
        client, completions = make_client(["a"], send_seed=False)
        rec = client.complete(MESSAGES).record
        self.assertNotIn("seed", completions.calls[0])
        self.assertIsNone(rec.seed)

    def test_retries_transport_errors_then_succeeds(self):
        client, completions = make_client([RuntimeError("503"), "ok"], max_retries=2)
        result = client.complete(MESSAGES)
        self.assertEqual(result.text, "ok")
        self.assertEqual(result.record.attempts, 2)
        self.assertEqual(len(completions.calls), 2)

    def test_exhausted_retries_log_failure_and_raise(self):
        client, _ = make_client([RuntimeError("a"), RuntimeError("b")], max_retries=1)
        with self.assertRaises(RuntimeError):
            client.complete(MESSAGES)
        rec = client.call_logger.records[0]
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["attempts"], 2)
        self.assertIn("b", rec["error"])

    def test_jsonl_file_output(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "logs", "calls.jsonl")
            client, _ = make_client(["a"], log_path=path)
            client = LLMClient(client.config, CallLogger(path), client=client._client)
            r = client.complete(MESSAGES)
            client.log_parse(r.record.call_id, ok=False, error="bad json", stage="s")
            with open(path) as f:
                events = [json.loads(line) for line in f]
        self.assertEqual([e["event"] for e in events], ["llm_call", "parse"])
        self.assertEqual(events[1]["call_id"], events[0]["call_id"])

    def test_from_env(self):
        env = {"COORD_MODEL": "m", "COORD_API_BASE": "http://localhost:1", "COORD_SEND_SEED": "false"}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            cfg = LLMConfig.from_env()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual((cfg.model, cfg.base_url, cfg.send_seed), ("m", "http://localhost:1", False))

    def test_call_limit_logs_a_failed_call_and_raises(self):
        client, completions = make_client(["a", "b"], max_calls=1)
        client.complete(MESSAGES)
        with self.assertRaises(CallLimitExceeded):
            client.complete(MESSAGES)
        self.assertEqual(len(completions.calls), 1)
        rec = client.call_logger.records[-1]
        self.assertEqual((rec["ok"], rec["attempts"]), (False, 0))
        client.reset_call_count()
        self.assertEqual(client.complete(MESSAGES).text, "b")

    def test_derive_seed_range(self):
        self.assertTrue(0 <= derive_seed("a", 1, None) < 2**31)


def _load_pipeline_method(name: str) -> Callable:
    """Compile one pipeline method alone; importing the module needs the full dependency stack."""
    with open(PIPELINE) as f:
        tree = ast.parse(f.read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EntityLocalizationPipeline")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    import logging

    ns: Dict[str, Any] = {"Any": Any, "Callable": Callable, "Dict": Dict, "List": List, "Optional": Optional,
                          "logging": logging}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), PIPELINE, "exec"), ns)
    return ns[name]


def _load_call_and_parse() -> Callable:
    return _load_pipeline_method("_call_and_parse")


class RecordOutcomeTest(unittest.TestCase):
    def test_outcome_is_exposed_and_logged(self):
        record_outcome = _load_pipeline_method("_record_outcome")
        client, _ = make_client([])
        client.set_context(instance_id="i1", condition="native")
        stub = SimpleNamespace(llm=client, _run_calls=lambda: [])
        with self.assertLogs(level="WARNING"):
            record_outcome(stub, "i1", "empty_plan", n_modifications=0, error="Final plan parsing failed")
        self.assertEqual(stub.last_outcome["status"], "empty_plan")
        self.assertEqual((stub.last_outcome["llm_calls"], stub.last_outcome["failed_llm_calls"]), (0, 0))
        event = client.call_logger.records[-1]
        self.assertEqual((event["event"], event["status"], event["context"]["condition"]),
                         ("pipeline_outcome", "empty_plan", "native"))


class CallAndParseTest(unittest.TestCase):
    def _stub(self, outputs, parse_retries):
        client, completions = make_client(outputs)
        stub = SimpleNamespace(llm=client, parse_retries=parse_retries)
        stub._call_llm = lambda messages, temp, max_tokens, tags: client.complete(messages, temp, max_tokens, tags)
        return stub, client, completions

    def _parse(self, text):
        try:
            return {"analysis": json.loads(text)}
        except ValueError as e:
            return {"analysis": None, "error": str(e)}

    def test_native_default_does_not_retry(self):
        call_and_parse = _load_call_and_parse()
        stub, client, completions = self._stub(["not json", '{"a": 1}'], parse_retries=0)
        out = call_and_parse(stub, MESSAGES, 0.7, 10, {"stage": "s"}, self._parse, lambda r: r["analysis"] is not None)
        self.assertIsNone(out["analysis"])
        self.assertEqual(len(completions.calls), 1)
        parse_events = [e for e in client.call_logger.records if e["event"] == "parse"]
        self.assertEqual([e["ok"] for e in parse_events], [False])

    def test_retry_uses_new_seed_and_stops_on_success(self):
        call_and_parse = _load_call_and_parse()
        stub, client, completions = self._stub(["not json", '{"a": 1}', '{"b": 2}'], parse_retries=2)
        out = call_and_parse(stub, MESSAGES, 0.7, 10, {"stage": "s"}, self._parse, lambda r: r["analysis"] is not None)
        self.assertEqual(out["analysis"], {"a": 1})
        self.assertEqual(len(completions.calls), 2)
        self.assertNotEqual(completions.calls[0]["seed"], completions.calls[1]["seed"])
        parse_events = [e for e in client.call_logger.records if e["event"] == "parse"]
        self.assertEqual([e["ok"] for e in parse_events], [False, True])
        self.assertEqual(parse_events[1]["tags"]["attempt"], 1)


if __name__ == "__main__":
    unittest.main()
