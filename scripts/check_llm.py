"""Send one tiny request through the study's LLM client, using the settings in .env.

Checks that the endpoint answers, that it accepts the configured parameters (temperature,
seed, token limit), and that its output parses as JSON. Run from the repository root:

    python scripts/check_llm.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv(".env", override=True)

from coord.llm import CallLogger, LLMClient, LLMConfig

config = LLMConfig.from_env()
config.max_retries = 0
client = LLMClient(config, CallLogger())
print(f"model={config.model} base_url={config.base_url or '(OpenAI default)'} "
      f"token_param={config.token_param} send_temperature={config.send_temperature}")

result = client.complete([{"role": "user", "content": 'Reply with exactly this JSON and nothing else: {"ok": true}'}],
                         temperature=0.7, max_tokens=200, tags={"stage": "check"})
record = result.record
print(f"reply: {result.text.strip()[:200]!r}")
print(f"tokens in/out: {record.prompt_tokens}/{record.completion_tokens}, latency {record.latency_ms:.0f} ms, "
      f"provider model {record.response_model}")
try:
    json.loads(result.text.strip().strip("`").removeprefix("json").strip())
    print("JSON: ok")
except ValueError:
    print("JSON: did not parse (check the model's output format before running the pipeline)")
