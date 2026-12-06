# Benchmark Monitor

Benchmark Monitor builds benchmark leaderboards from the LaTeX of citing papers. It extracts every score, checks each one against its table, and has a reviewer agent settle the uncertain or conflicting entries. Each ranked row links back to a paper, table, row and column, and human decisions always take precedence.

[Final results](out/final_results/README.md) · [Harness reference](docs/harness.md) · [Evaluation](evaluation/README.md) · [Dashboard](dashboard/README.md)

| System | Command | What it is |
|---|---|---|
| Baseline one-shot | `baseline/one_shot.py` | One call per paper with the whole LaTeX |
| Baseline single-agent | `baseline/single_agent.py` | One tool-calling agent per paper (search / read / submit) |
| Harness | `bmon` | Pipeline: discover → select → extract → identify → check → verify → rank |
| Benchmark Monitor | `bmon-agent` | Harness + reviewer agent over `needs_review` and conflict rows |

All four write the same `claims.jsonl` / `leaderboards.json` format, so one scorer evaluates them.

## Setup

Python 3.11+:

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,eval]'
.venv/bin/python -m pytest -q
```

Put `ANTHROPIC_API_KEY` (Claude models) and `OPENROUTER_API_KEY` (the GPT verifier) in the environment or `.env`. `S2_API_KEY` raises Semantic Scholar rate limits.

## Run

```sh
# Live: discover new papers, extract, review, rank
.venv/bin/bmon-agent data/registry.json charxiv --out out/live

# Reproduce out/final_results on a fixed paper set (any run's seen.json pins it)
P=out/final_results/baseline_one_shot
.venv/bin/bmon data/registry.json charxiv --same-papers-as $P --out out/final_results/harness --no-cache
.venv/bin/bmon-agent data/registry.json charxiv --from out/final_results/harness --out out/final_results/harness_agent \
  --steps review,eval --eval-out out/final_results/evaluation --no-cache
.venv/bin/python baseline/one_shot.py data/registry.json charxiv --model anthropic/claude-sonnet-5.5 --same-papers-as $P --out out/final_results/baseline_one_shot --no-cache
.venv/bin/python baseline/single_agent.py data/registry.json charxiv --model anthropic/claude-sonnet-5.5 --same-papers-as $P --out out/final_results/baseline_single_agent
.venv/bin/python evaluation/eval_bench.py --out out/final_results/evaluation charxiv

# Rebuild boards from saved claims and decisions (no model calls)
.venv/bin/bmon data/registry.json charxiv --out out/live --rerank
```

Swap in `culturalbench` for the second gold benchmark. Identical model requests replay from `.cache/llm` unless you pass `--no-cache`. `bmon-agent` stops starting new work once it has spent `--budget` (default $5).

## Outputs

Each system writes `<out>/<benchmark>/`:

- **All systems:** `claims.jsonl`, `leaderboards.json`, `seen.json` (the paper cohort), `usage.json`, `run.json`, `log.txt`.
- **Harness:** adds `metrics.json`.
- **Baselines:** add `papers.jsonl`; the single agent also saves `traces/`.
- **Benchmark Monitor:** adds `reviews.json`, `agent_trace.jsonl`, `agent_usage.json`, `report.json` and `history.jsonl`.

Reviews never edit `claims.jsonl`, so every decision can be reversed with `--rerank`.

[data/registry.json](data/registry.json) is the curated benchmark registry the harness reads. [registry/](registry/) is the separate corpus pipeline that proposes candidate records for it.
