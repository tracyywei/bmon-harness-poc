# Harness reference

`bmon` runs the extraction pipeline. `bmon-agent` (Benchmark Monitor) wraps it with a reviewer agent. Run either one with `--help` for the full option list. Setup and the final-results commands are in the [README](../README.md).

## Pipeline (`bmon`)

| Stage | What it does |
|---|---|
| Discover | Fetches citing papers from Semantic Scholar. `--web` adds web search through the search model. `--same-papers-as DIR` pins the cohort to `DIR/<benchmark>/seen.json`, looking up any paper Semantic Scholar no longer returns on arXiv. |
| Select | Fetches the arXiv LaTeX, flattens includes and expands zero-argument macros. Keeps a paper when a table names the benchmark, is `\ref`'d from a paragraph that does, or shares its header row with such a table. PDF-only papers are logged and skipped. `--triage` adds a model filter on the title and abstract. |
| Extract | Claude Opus 5.5 reads the relevant tables, 5 per call, and gives each score a table, row, column and part index. A batch that fails to parse is retried table by table, then on halves of the rows. A coverage pass then asks about every unclaimed cell that looks like a benchmark score. |
| Identify | Claude Sonnet 5.5 resolves each method's full name and backbone from the setup sections, then the whole paper, then model knowledge. It records where the backbone came from. An approach applied to a model is named `<backbone> + <approach>`; named systems keep their own names. |
| Check | Deterministic rules against the parsed table: the cell exists, the score and row label match, and the column belongs to the benchmark. They also catch cross-split averages, averages over the unqualified subset's dimension, a method that is just the benchmark's name, and claims named only in related work. A missing version is filled in from the cell's headers or the paper's only version mention. Generic names ("Ours") and backbone/row-block contradictions are flagged for review. |
| Verify | GPT-6.2 Sol checks each table's claims blind, against the table and the paragraphs that cite it. Any error refutes the claim, except two: a wrong split is only recorded, and insufficient evidence sends it to `needs_review`. A `protocol_fix` repairs a wrong protocol and keeps the original in `protocol_as_extracted`. `--no-verify` is the ablation. |
| Rank | Builds comparable boards from accepted and `needs_review` claims plus the defining paper's registry baselines. Review decisions in `reviews.json` are applied here. `--provenance` adds a new-result / rerun / copied label per row. |

## Ranking rules

- **Board key:** version, split, subset, metric, protocol, backbone and agent type. A model evaluated as-is has no separate backbone, so it lands on the shared board.
- **Entries:** within a board, an entry is a method plus a setting. A repeat with an equivalent score (at the printed precision) collapses into the first row's `also_reported_by`. A different score is kept and flagged `conflict`. `<backbone> + X` and `X` are the same entry on that backbone's board. Metric direction sets the order.
- **Scaling:** a percent metric printed as fractions is scaled per table, never per cell.
- **Missing split:** filled from the registry's only split, then from unambiguous defining-paper score anchors in the same table, then from `default_split`. Each row records `split_source`.
- **No overall score:** a benchmark without one sets `unqualified_subset` for bare scores. For CharXiv that is Reasoning.
- **Separate boards:** non-official question sets and scorers get their own boards.
- **References:** human, random and heuristic baselines appear as `references` on comparable official boards.

The curated [registry](../data/registry.json) defines metrics, versions, splits, subset groups and parents, aliases, defaults and baseline scores. [schemas.py](../src/bmon/schemas.py) is the full contract.

## Reviewer agent (`bmon-agent`)

Each invocation is one pass; nothing keeps running between them. Steps run in this order, and you can pick any subset with `--steps`:

| Step | What it does |
|---|---|
| `update` | Runs `bmon --incremental` on unseen papers. Arguments after `--` are passed to `bmon`. |
| `review` | Works through the queue and writes decisions to `reviews.json`. |
| `rank` | Runs `bmon --rerank`. It always runs after `update` or `review`. |
| `eval` | Scores the run against the gold set, paired with the `--from` run, and audits the agent's decisions. It writes to `--eval-out` (default `evaluation/out`). |

- **Queue:** ranked rows flagged `needs_review`, plus rows in conflict on their board. A row a human decided is never queued. Rows the agent already decided are queued again only with `--redo`.
- **Tools:** each queued row is one Claude Sonnet 5.5 conversation (up to `--max-turns`, default 8), with these tools:
  - `read_table`: the table plus the paragraphs that cite it;
  - `search_paper`: keyword search over the paper's paragraphs;
  - `board`: the top rows and every row from the same paper;
  - `decide`.
- **Decisions:**
  - `accept`, `rename` and `reject` are saved with `by: "agent"`;
  - `defer` leaves the row for a human;
  - an agent decision never overwrites a human one.
- **Re-runs:** `--from DIR` starts the output folder as a copy of an existing run, for a paired review of that exact extraction. It cannot be combined with `update`. An existing output folder resumes from its saved decisions.
- **Budget:** `--budget` (default $5 per invocation) is checked before each benchmark update and each review row. Calls already in flight can finish above it. `--dry-run` decides without writing anything.
- **Outputs:** `reviews.json`, `agent_trace.jsonl` (every conversation), `agent_usage.json`, `report.json` (new papers and claims, leader changes, decisions, registry suggestions, cost) and a line in `history.jsonl`.

The [dashboard](../dashboard/README.md) writes human decisions to the same `reviews.json` and reranks with the same code.

## Operations and measurement

- **Local papers and parallelism:** `--local DIR` reads subfolders holding a paper's LaTeX and `meta.json`. `--workers N` sets per-paper parallelism.
- **Incremental runs:** `--incremental` skips seen papers and accumulates claims, counters, time and usage. Papers that hit a transient fetch failure stay unseen, so the next run retries them.
- **Caching:** model responses are cached in `.cache/llm` by request; `--no-cache` forces fresh calls. arXiv sources are cached in `.cache/arxiv`.
- **Reranking:** `--rerank` re-keys saved claims with the current registry and review decisions, with no model calls. Adding `--no-verify` writes `leaderboards.no_verify.json` and `metrics.no_verify.json`, the free verifier ablation.
- **Provenance files:** `usage.json` holds calls, tokens, cost, latency and failures by stage, model and paper. `metrics.json` holds the funnel from papers to ranked rows, losses by check and error type, and cost per claim. `run.json` holds arguments, models, prompt and registry hashes, the git state and timestamps.

```sh
.venv/bin/python -m bmon.metrics data/registry.json out/live charxiv          # post-hoc metrics summary
.venv/bin/bmon data/registry.json charxiv --out out/live --rerank --no-verify # verifier ablation
.venv/bin/bmon-stress data/registry.json charxiv --run out/live --out out/stress
.venv/bin/python evaluation/stress_report.py out/stress                      # error-injection tables with CIs
```

The stress test swaps a share of accepted claims for known mutants:
- a shifted row, an ablation passed off as the full method, or another numeric column;
- the wrong subset, backbone or setting.

It reports how many the rules, the verifier and the whole pipeline catch, and how often clean claims are falsely refuted. Gold-set metrics are defined in the [evaluation specification](../evaluation/METRICS_SPEC.md).
