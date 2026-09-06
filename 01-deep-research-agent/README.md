# Context-Engineered Research Agent

This project runs the same technical research task with two Claude Agent SDK
configurations:

- `naive`: one agent, tool search disabled, raw corpus loading, no scratchpad,
  no subagents, and no compaction hook.
- `engineered`: structured workspace files, on-demand tool search, selective
  retrieval, compaction checkpoints, and three context-isolated subagents.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-api-key"
```

For OpenRouter, copy `.env.example` to `.env`, replace only the OpenRouter-key
placeholder, and load it into the shell before running:

```bash
set -a
source .env
set +a
```

The OpenRouter endpoint is `https://openrouter.ai/api` without `/v1`.
`ANTHROPIC_API_KEY` must remain explicitly empty so the SDK uses
`ANTHROPIC_AUTH_TOKEN` as a bearer token.

## Run

```bash
python -m research_agent.minimal
python -m research_agent --mode naive --runs 3
python -m research_agent --mode engineered --runs 3
python -m research_agent --mode compare --runs 3
```

Override the default research question with `--question`. Each run writes its
artifacts and `metrics.json` beneath `runs/`. The comparison command also writes
`runs/comparison.json`.

The engineered controller checks `workspace/final_report.md` for substantive
content and at least two citation URLs. If the first query returns without a
complete artifact, it allows one focused repair query in the same session.

The article's captured three-run comparison is stored outside the ignored run
directory. Display it without making an API request:

```bash
python scripts/show_comparison.py ../measurements/comparison.json
```

## Verify Offline Components

```bash
python -m unittest discover -s tests -v
```

The unit tests do not call Claude. They verify workspace initialization,
retrieval limits, path isolation, compaction checkpoints, SDK configuration,
metric collection, multi-query accounting, and the completion contract.

The two screenshot helpers are also safe to run without API authentication:

```bash
python scripts/show_workspace.py
python scripts/demonstrate_failure.py
python scripts/show_naive_trial.py ../measurements/comparison.json
```
