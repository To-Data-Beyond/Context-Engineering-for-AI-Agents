# Context Engineering for AI Agents

Code accompanying the book **_Context Engineering for AI Agents: Concepts,
Implementation, and Evaluation_** by Youssef Hosni, published by
[To Data & Beyond](https://todatabeyond.substack.com).

> **More at [To Data & Beyond](https://todatabeyond.com)**: [articles](https://todatabeyond.com/blog), [books](https://todatabeyond.com/books) and [courses](https://todatabeyond.com/courses) on AI, LLMs and data science from the author of this repository. The book is a free ebook with its own page there: [Context Engineering for AI Agents](https://todatabeyond.com/books/context-engineering-for-ai-agents). There is also a [video course](https://todatabeyond.com/courses/context-engineering-for-ai-agents) on the same subject.

Two projects, corresponding to Chapters 2 and 3 of the book. Both are built on
the [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview) and
both run the same technical research task, so that the second can evaluate the
context policies of the first.

---

## Repository layout

| Directory | Book chapter | What it is |
|:----------|:-------------|:-----------|
| [`01-deep-research-agent/`](01-deep-research-agent) | Chapter 2 | One research agent in two configurations — a naive baseline and a context-engineered version — plus the measurement layer used to compare them. |
| [`02-context-evaluation/`](02-context-evaluation) | Chapter 3 | A `context_eval` harness with labelled fixtures and deterministic graders for the Write, Select, Compress, and Isolate policies. Contains the Chapter 2 agent unchanged. |

The `research_agent` package appears in both directories and is byte-identical.
Chapter 3's harness evaluates the same agent Chapter 2 builds, so the second
project carries its own copy in order to run standalone.

---

## What the code demonstrates

The book works through four operations for controlling what a language model
sees at each step of an agent's execution.

- **Write** — a filesystem-backed scratchpad (`plan.md`, `research_notes.md`,
  `sources.json`, `open_questions.md`) that holds curated state outside the
  conversation.
- **Select** — phase-specific file reads, deferred tool schemas via tool
  search, and a bounded knowledge retrieval tool backed by SQLite FTS5.
- **Compress** — preservation instructions in `CLAUDE.md` plus a `PreCompact`
  hook that checkpoints the transcript before compaction rewrites it.
- **Isolate** — three scoped subagents with an explicit return contract, and
  large payloads materialised to disk and returned as a path.

Chapter 3 then asks whether the information crossing those boundaries was the
right information, using labelled fixtures, stress tests for the four context
failure modes, and ablations.

---

## Setup

Both projects use the same environment. Python 3.10 or later.

```bash
cd 01-deep-research-agent          # or 02-context-evaluation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Supply credentials by copying the example environment file:

```bash
cp .env.example .env
# edit .env and insert your key
set -a; source .env; set +a
```

The examples were run through OpenRouter's Anthropic-compatible endpoint. The
base URL is `https://openrouter.ai/api` with no `/v1` suffix, and
`ANTHROPIC_API_KEY` must remain explicitly empty so the SDK uses
`ANTHROPIC_AUTH_TOKEN` as a bearer token. To use the Anthropic API directly,
set `ANTHROPIC_API_KEY` and leave the other variables unset.

> **`.env` is gitignored and contains live credentials. Never commit it.**

---

## Running

### Chapter 2 — the research agent

```bash
python -m research_agent.minimal                    # smallest working agent
python -m research_agent --mode naive      --runs 3
python -m research_agent --mode engineered --runs 3
python -m research_agent --mode compare    --runs 3
```

### Chapter 3 — the evaluation harness

```bash
python -m context_eval --repetitions 2 --spend-cap-usd 11.5
```

The harness checks a global spend ledger before each trial and checkpoints
results after every completed trial.

---

## Running without spending anything

Every display script reads captured results and makes no API calls:

```bash
# Chapter 2
python scripts/show_workspace.py
python scripts/demonstrate_failure.py
python scripts/show_naive_trial.py  measurements/comparison.json
python scripts/show_comparison.py   measurements/comparison.json

# Chapter 3
python scripts/show_scorecard.py    measurements/results.json
python scripts/show_compression.py  measurements/results.json
python scripts/show_ablations.py    measurements/results.json
```

The offline test suites also require no credentials:

```bash
python -m unittest discover -s tests -v
```

The `measurements/` directory in each project holds the captured run data behind
the figures reported in the book.

---

## A note on cost

A full reproduction of both suites costs roughly **$50** in model usage. The
compression trial in Chapter 3 is the most expensive single test, at
approximately $6.50, because it must build enough history to cross a real
automatic compaction boundary. The captured results are committed so the
analysis can be inspected and the display scripts run without spending anything.

---

## Reported results

The headline comparison from Chapter 2, three runs per architecture:

| Metric | Naive | Context-engineered |
|:-------|------:|-------------------:|
| Artifact success | 3/3 | 3/3 |
| SDK success | 3/3 | 1/3 |
| Mean tree input (tokens) | 102,210 | 737,036 |
| Mean peak context (tokens) | 17,184 | 32,668 |
| Final tool-result tokens | 7,351 | 6,202 |
| Mean subagents | 0 | 3 |
| Mean estimated cost | $0.663 | $3.270 |
| Compaction boundaries | 0 | 0 |

Isolation reduced the lead agent's tool-result payload by 18.0 per cent and
increased whole-tree token consumption by 621.1 per cent. The book discusses at
length why both numbers matter and why the second is not an argument against the
technique.

Model behaviour and SDK defaults change between releases. Reproducing these
experiments will produce different absolute numbers; the reasoning about which
boundary to measure is what transfers.

---

## Versions

Pinned to `claude-agent-sdk==0.2.139`. Agent SDK defaults change between
releases, and at least one of them — tool search — materially affects the naive
baseline, so the version is fixed deliberately rather than floated.

---

## The book

**_Context Engineering for AI Agents: Concepts, Implementation, and Evaluation_**

Chapter 1 covers what context engineering is, the four sources of context in an
agent, and the four failure modes: poisoning, distraction, confusion, and clash.
Chapter 2 builds the agent in `01-deep-research-agent/`. Chapter 3 builds the
evaluation harness in `02-context-evaluation/`.

More at [To Data & Beyond](https://todatabeyond.substack.com).

---

## License

Copyright © 2026 Youssef Hosni. All rights reserved.

The code is published for instructional purposes alongside the book and is
supplied without warranty of any kind.
