"""Run native SWE-Debate (localization, chain vote, debate; no patch generation) on one instance.

Uses the model settings in .env and stops after --max-calls requests. Each call is logged to
tmp/logs/smoke_<instance>.jsonl, and the edit prompt is written next to it. Run from the
repository root:

    python scripts/smoke_pipeline.py psf__requests-2317 --max-calls 300
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "localization")]

from dotenv import load_dotenv

load_dotenv(".env", override=True)

import torch  # noqa: F401  (must load before faiss on macOS)

from coord.llm import CallLogger, LLMClient, LLMConfig
from entity_localization_pipeline import EntityLocalizationPipeline

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("instance_id")
parser.add_argument("--max-calls", type=int, default=300)
args = parser.parse_args()

with open("moatless/benchmark/swebench_lite_all_evaluations.json") as f:
    instance = {i["instance_id"]: i for i in json.load(f)}[args.instance_id]
with open("data/gold/lite_gold_locations.json") as f:
    gold = json.load(f)[args.instance_id]

log_path = f"tmp/logs/smoke_{args.instance_id}.jsonl"
if os.path.exists(log_path):
    os.remove(log_path)
config = LLMConfig.from_env()
config.max_calls = args.max_calls
llm = LLMClient(config, CallLogger(log_path))
llm.set_context(run_id="smoke", condition="native", seed=0)

start = time.monotonic()
pipeline = EntityLocalizationPipeline(llm_client=llm)
edit_prompt = pipeline.run_pipeline(instance, "context", max_initial_entities=5)
elapsed = time.monotonic() - start

with open(f"tmp/logs/smoke_{args.instance_id}_edit_prompt.txt", "w") as f:
    f.write(edit_prompt if isinstance(edit_prompt, str) else json.dumps(edit_prompt, indent=1, default=str))

print(f"{elapsed:.0f}s, {llm.calls_made} requests")
print("outcome:", getattr(pipeline, "last_outcome", None))
print("gold entities:", gold["entities"])
print("call log:", log_path)
