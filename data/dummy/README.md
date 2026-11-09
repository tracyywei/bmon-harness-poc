# Dummy data for testing the harness

Everything here is made up: the benchmarks, papers, authors and every number. The arXiv ids use month 99
(`2699.xxxxx`), so they can never match a real paper.

- `registry.json`: three benchmarks in the corpus side's registry format.
- `papers/`: seven citing papers for week 1.
- `papers_week2/`: one new paper, for testing `--incremental`.

Each paper folder holds a `meta.json` (what Semantic Scholar would return, plus which benchmarks it cites) and its
LaTeX. `--local` reads these folders instead of calling Semantic Scholar and arXiv. The LLM calls are still real.

## Run

```bash
pytest -q tests/test_dummy.py        # offline, scripted LLMs: checks the expected outcome below

# real LLMs (needs GOOGLE_API_KEY and OPENROUTER_API_KEY in .env)
bmon data/dummy/registry.json all --local data/dummy/papers --out out/dummy
bmon data/dummy/registry.json all --local data/dummy/papers data/dummy/papers_week2 --out out/dummy --incremental
```

Then compare `out/dummy/<benchmark>/leaderboards.json` and `claims.jsonl` against the table below.

## Benchmarks

| id | What it tests |
|---|---|
| `toyqa` | Full metadata: 2 splits, 3 subsets, 2 versions, 4 baselines |
| `chartlens` | DOI only (no arXiv id), **lower is better**, no splits, subsets, versions or baselines |
| `webtasker` | Agent benchmark: subsets only, one `single_agent` baseline |

## Papers and expected outcome

| Paper | Cites | What should happen |
|---|---|---|
| p1 StepWise | toyqa | Main table: Zero-shot row is **copied** (†, cite), CoT is **rerun**, StepWise is a **new result**, on 2 backbones. The v1/v2 table gives a v1 board. The ablation rows should be refuted or not extracted. The GSM8K table is never shown to the extractor. The appendix table goes to a **dev**-split board. |
| p2 survey | toyqa, chartlens | Every number is copied (cite on each row), so nothing from it is ranked. |
| p3 SqueezeKV | toyqa | Only mentions ToyQA in related work, so triage should drop it. Even if kept, it has no relevant tables. |
| p4 ChartReader-VL | chartlens | ER claims accepted; the board sorts ascending (ChartReader-VL 12.4 first). The F1 column fails `unofficial_metric`. The PlotBench column must not be extracted (wrong benchmark). |
| p5 TaskForce | webtasker | `\multirow` agent type. Boards split by agent type and backbone: single-agent GPT-4o has the registry ReAct 22.5 (the paper's copied 22.5 is excluded); multi-agent GPT-4o has TaskForce 33.0. |
| p6 (no arXiv) | toyqa | Skipped at triage (log: "skipped 1 papers without arXiv id"). |
| p7 TinyThinker | toyqa | Results appear only in prose, so there should be 0 claims. The throughput table is shown to the extractor and must yield nothing. |
| p8 StepWise++ (week 2) | toyqa | With `--incremental`, only this paper is processed. StepWise++ 60.1 tops the v2/test/overall/Llama-3-8B board; its copied StepWise 55.6 is excluded, and p1's original stays. |

Expected ToyQA v2 / test / overall / Llama-3-8B board after week 1: StepWise 55.6 (p1), CoT 47.9 (p1 rerun,
beats the registry's 47.8), Zero-shot 41.2 (registry).

Real-LLM runs won't match exactly. Things to look for: hallucinated numbers end up as `failed_checks`, ablations
end up as `refuted`, and copied rows never appear on a board.
