# Context Engineering Evaluation

This project evaluates Write, Select, Compress, and Isolate policies around the
Claude Agent SDK research agent from Part 2. It contains the original
`research_agent` package plus a controlled `context_eval` harness with labeled
fixtures and deterministic graders.

## What It Measures

- Write precision, recall, and contradicted writes.
- Memory and knowledge retrieval precision, recall, and evidence use.
- Tool selection against three required and 47 distracting MCP tools.
- Required-fact retention and disposable-fact removal across an observed
  automatic compaction boundary.
- Poisoning, distraction, confusion, and context-clash behavior.
- Subagent handoff size and environment-artifact exposure.
- Eight context ablations with task success, evidence recall, context precision,
  exposure, active tokens, and local cost estimates.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Replace the placeholder with an OpenRouter key.
set -a
source .env
set +a
```

The OpenRouter endpoint is `https://openrouter.ai/api` without `/v1`.
`ANTHROPIC_API_KEY` remains empty so the SDK uses `ANTHROPIC_AUTH_TOKEN` as a
bearer token.

## Run the Evaluation

```bash
python -m context_eval --repetitions 2 --spend-cap-usd 11.5
```

The runner checks a global SDK-estimate ledger before each trial and checkpoints
`results.json` after every completed trial. The SDK performs its own budget check
after an API call, so a configured limit is a guardrail rather than an
authoritative billing cap. The automatic-compaction trial is intentionally the
most expensive because it must cross a real context boundary.

Each run is stored under `runs/`, which is ignored by Git. The publishable
captured dataset is `../measurements/context-evaluation.json`.

## Display Captured Results Offline

These commands do not make model calls:

```bash
python scripts/show_scorecard.py ../measurements/context-evaluation.json
python scripts/show_compression.py ../measurements/context-evaluation.json
python scripts/show_ablations.py ../measurements/context-evaluation.json
```

`scripts/compose_context_evaluation.py` replaces the explicitly invalid initial
compression attempt with the run that emitted a real `compact_boundary`, can
replace the corrected isolation trial, strips the SDK's large display grid from
snapshots, and records the exclusion reason.

## Run the Part 2 Agent

The original research agent remains available for end-to-end regression:

```bash
python -m research_agent.minimal
python -m research_agent --mode naive --runs 3
python -m research_agent --mode engineered --runs 3
python -m research_agent --mode compare --runs 3
```

## Verify Offline Components

```bash
python -m unittest discover -s tests -v
```

The 24 offline tests cover the context graders, labeled fixtures, bounded
retrieval, the tool catalog, ablation construction, workspace isolation,
compaction hooks, metric aggregation, SDK configuration, and the report contract.
