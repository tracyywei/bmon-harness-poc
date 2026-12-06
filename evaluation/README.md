# Gold-set evaluation

The same scorer evaluates the one-shot baseline, single-agent baseline, harness, and Benchmark Monitor. Each benchmark has its own gold annotations and required fields.

| Benchmark | Seen papers | Papers with gold results | Gold cells | Fields required for combined joint F1 |
|---|---:|---:|---:|---|
| CharXiv | 25 | 14 | 326 | Method, backbone, table, subset |
| CulturalBench | 26 | 4 | 258 | Method, backbone, table, version, subset |

## Run the comparison

From the repository root with the `eval` extra installed, score both benchmarks with the saved final runs.

```sh
.venv/bin/python evaluation/eval_bench.py --out out/final_results/evaluation charxiv
.venv/bin/python evaluation/eval_bench.py --out out/final_results/evaluation culturalbench
```

To compare other runs, append their benchmark directories. The first run is the reference in paired comparisons. Every run must contain the same unique paper IDs in `seen.json`. Use `bmon-agent --steps review,eval --from DIR --eval-out DIR2` for a paired reviewer audit. Running the four-way scorer afterwards refreshes the comparison and preserves the reviewer decision files.

## Read the results

- **Cell F1** measures recovery of reported scores. Within each paper a one-to-one assignment matches rounding-compatible scores, using table, method, coordinates and benchmark fields to disambiguate repeats. The headline uses accepted claims. Each stage is matched independently.
- **Combined joint F1** also requires the fields in the table above. Name matching credits model and approach spelled together, and recognizes identity tokens distributed across method and setting. A backbone field alone cannot supply the name missing from a method. The scorer uses a table map inferred from the paper’s scores. Cell coordinates are an additional diagnostic where available.
- **Leaderboard, review and cost** are separate analyses. Leaderboard evaluation rebuilds boards on the partitions gold describes. Review accuracy counts correct accept/reject decisions on the all-candidate alignment. Cost includes pipeline and reviewer calls. Local response-cache hits are free for the current run. The estimated uncached cost imputes their stage/model mean when available.
- **Uncertainty** uses paired resampling of papers. CulturalBench has four gold-positive papers, including one with 174 of 258 cells. Read the per-paper breakdown alongside its intervals. The runs share cohorts and scoring rules, but their models and historical registry inputs can differ.

Each benchmark’s `comparison.md` and LaTeX tables summarize the four systems. Per-run folders contain `summary.json`, `per_paper.csv`, `accepted_pairs.csv` (headline matches), `matched_pairs.csv` (all candidates for review auditing), field errors, reconstructed boards and difficulty breakdowns. `agent_eval.json` and `agent_decisions.csv` contain the reviewer audit.

## Annotation conventions

CharXiv excludes rows marked drop, corrects the paper ID 2611.41629 to 2610.41629, and treats 2611.29773 as a drop. Unqualified subsets count as Reasoning under the convention metric. CulturalBench excludes 902 defining-paper rows attributed to 2610.17456 and retains that paper’s own results. The scorer combines its split and subset annotations into one partition. CulturalBench has no gold cell coordinates or origin labels. A seen paper with no retained gold rows is negative.

The primary metric counts unmatched accepted claims as false positives. A secondary view excludes unmatched non-official-protocol claims that gold may omit. [Metric definitions and limitations](METRICS_SPEC.md) · [Final results](../out/final_results/README.md)
