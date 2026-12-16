# A Causal Study of Multi-Agent Coordination Mechanisms in Issue Resolution

This repository is the testbed for a controlled study of how coordination mechanisms affect
multi-agent issue resolution on [SWE-bench Lite](https://www.swebench.com/). It is built on
[SWE-Debate](#upstream-swe-debate), a competitive multi-agent debate framework. The study
instruments SWE-Debate's pipeline so that the debate stage can be varied while everything
before it is held fixed.

<div align="center">
  <img src="asset/overview.png" alt="SWE-Debate workflow" width="800"/>
  <p><i>The SWE-Debate workflow the study builds on.</i></p>
</div>

## What this fork adds

The original SWE-Debate pipeline runs in eight stages. Stages 1–6 extract entities, search the
graph, build localization chains, select diverse chains, attach their code and vote on a winner.
Stage 7 is the multi-agent debate that writes the modification plan, and stage 8 formats that
plan for the edit agent. The fork adds the following:

| Component | Location | Purpose |
|---|---|---|
| Instrumented LLM client | [coord/llm.py](coord/llm.py) | All pipeline LLM calls go through one client. The model and endpoint are set in the environment, each call gets a deterministic seed derived from (instance, condition, seed, stage, agent, round), and each call and each parse outcome is written to a JSONL log. |
| Shared localization cache | [coord/loc_cache.py](coord/loc_cache.py), [coord/build_loc_cache.py](coord/build_loc_cache.py) | Stages 1–6 run once per instance and are cached. Every experimental condition then debates over the same winning chain. A run with any failed LLM call is not cached, and entries are checked against hashes and the model that built them. |
| Gold locations | [coord/targets.py](coord/targets.py), [coord/build_gold.py](coord/build_gold.py) | Parses the gold patches to get the functions and classes they touch, and cross-checks them against moatless `expected_spans`. Agent-proposed targets are canonicalized so they can be scored against these locations. |
| Parse retries | `COORD_PARSE_RETRIES` | Optional retries for debate agents whose output does not parse. Set to `0` to reproduce native SWE-Debate, where those agents are dropped. |
| Outcome recording | `localization/entity_localization_pipeline.py` | Each run is labelled `ok`, `no_initial_entities`, `no_winning_chain` or `empty_plan`, so failed deliberations are counted rather than lost. |
| Fixes for running on macOS and Python 3.12 | `workflow.py`, `localization/` | Imports torch before faiss to avoid an OpenMP segfault, fixes a syntax error in the released `workflow.py`, and replaces hard-coded machine paths with environment variables. |

With `COORD_PARSE_RETRIES=0` and `COORD_LOC_CACHE_DIR` unset, the pipeline behaves like native
SWE-Debate.

## Repository layout

```
coord/            Study code: LLM client, localization cache, gold locations
tests/            Unit tests for coord/
scripts/          Endpoint check, single-instance smoke run, repository cloning
data/gold/        Gold locations for SWE-bench Lite and the check against moatless spans
data/loc_cache/   Cached localization results (stages 1–6)
localization/     SWE-Debate entity localization pipeline (stages 1–8)
moatless/         Vendored Moatless tree-search framework (MCTS edit agent)
workflow.py       End-to-end issue resolution (localization, debate, MCTS patch generation)
datasets/         SWE-bench instance splits
supplementary.pdf SWE-Debate supplementary material (hyperparameters and prompts)
```

## Setup

The study environment was Python 3.12 on macOS (arm64).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-py312-macos.txt   # pinned, tested environment
# or, on Linux with CUDA: pip install -r localization/requirements.txt

cp .env.example .env                         # then fill in the values below
```

Key settings in `.env`:

| Variable | Meaning |
|---|---|
| `COORD_MODEL`, `COORD_API_BASE`, `COORD_API_KEY` | Model and an OpenAI-compatible endpoint. If unset, the endpoint and key fall back to `OPENAI_API_*` and then `CUSTOM_LLM_*`. |
| `COORD_TOKEN_PARAM` | `max_completion_tokens` for newer OpenAI models, `max_tokens` for most other providers. |
| `COORD_SEND_TEMPERATURE`, `COORD_SEND_SEED` | Set to `false` for providers that reject these parameters. |
| `COORD_LOC_CACHE_DIR` | Shared localization cache (default `data/loc_cache`). Leave it unset to localize on every run. |
| `COORD_LOG_PATH` | JSONL call log (default `tmp/logs/llm_calls.jsonl`). |
| `REPO_DIR`, `INDEX_STORE_DIR`, `GRAPH_INDEX_DIR` | Local data folders for repository clones and indexes. |

`.env.example` also has a commented block for running a local open-source model served by vLLM.

Clone the 12 SWE-bench Lite repositories (about 1.8 GB):

```bash
bash scripts/clone_lite_repos.sh
```

## Usage

Check that the endpoint answers and accepts the configured parameters:

```bash
python scripts/check_llm.py
```

Run native SWE-Debate localization and debate on one instance, without patch generation:

```bash
python scripts/smoke_pipeline.py psf__requests-2317 --max-calls 300
```

Build the gold locations. This makes no LLM calls and needs the cloned repositories:

```bash
python -m coord.build_gold --out data/gold/lite_gold_locations.json
```

Build the shared localization cache. This makes about 180 paid LLM calls per instance, so preview
it with `--dry-run` first:

```bash
python -m coord.build_loc_cache build --instances psf__requests-2317 --dry-run
python -m coord.build_loc_cache build --all --workers 4
python -m coord.build_loc_cache report      # localization accuracy against the gold locations
```

Run end-to-end issue resolution with MCTS patch generation:

```bash
python workflow.py --instance_ids psf__requests-2317 --max_iterations 10 --max_finished_nodes 3
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

The tests cover the LLM client, the localization cache and the gold-location and target logic.
They make no network calls.

## Upstream: SWE-Debate

SWE-Debate frames issue resolution as graph-guided localization followed by a structured debate.
It extracts code entities from the issue and traverses the code dependency graph to build
localization chains. Several agents then debate which chain to fix and how, and their plan
guides a Moatless MCTS edit agent. For the method's full description, see the SWE-Debate paper
and [supplementary.pdf](supplementary.pdf).

### Related work

- [Moatless Tree Search](https://github.com/aorwall/moatless-tree-search)
- [LocAgent](https://github.com/gersteinlab/LocAgent)
- [SWE-bench](https://www.swebench.com/)

## Acknowledgments

This work builds on SWE-Debate, the Moatless framework and LocAgent. We thank their authors for
releasing their code.

## License

Apache License 2.0. See [LICENSE](LICENSE).
