# bmon-harness evaluation: metric specification

Describes `evaluation/eval_bench.py` and `evaluation/stress_report.py` as implemented. **[TODO]** marks intended parts that are not implemented. Gold-file quirks are in `evaluation/README.md`.

---

## 0. Shared definitions

### 0.1 Objects

| Term | Definition |
|---|---|
| **Paper** | One arXiv paper in the run's `seen.json`. All compared runs must have the same seen set. |
| **Gold cell** | One reported target-benchmark score in a paper (paper, printed table label, row, col, score, fields). Gold is **exhaustive**: a seen paper with no gold row is `drop`. |
| **Claim** | One record in `claims.jsonl`. |
| **Review decision** | An entry of the run's `reviews.json` (bmon-agent or the dashboard): `reject`, or `accept` with an optional rename. Applied as `bmon.reviews.apply` applies it before ranking: reject → status `rejected_by_review`; accept turns `needs_review` / `refuted` into `accepted`; a rename replaces the method. |
| **Accepted claim** | `status == "accepted"` after review decisions. `needs_review`, `refuted`, `failed_checks` and `rejected_by_review` are not accepted. |
| **Published claim** | Accepted or `needs_review` after review decisions: eligible for ranking. Board construction also applies partition and duplicate rules. |

Every metric is computed for each **system** of §0.6. Accepted claims are the headline.

### 0.2 Score equality (rounding-consistent)

`a ≡ b` if they agree after rescaling and rounding to the coarser precision:
1. The harness value is compared as printed. A value between 0 and 1 inclusive is also multiplied by 100 (a 0–1 value against 0–100 gold); either
   match counts. Multiplying uses up two of its decimals. Gold is never rescaled.
2. `d = min(decimals(h), decimals(g))`. Decimals are counted from the string: gold is read as a string, and harness floats are formatted with `repr`.
3. `a ≡ b` iff both round to the same value at `d` decimals, rounding half up (as papers print scores).

Examples: 61.99 ≡ 62.0, 62.0 ≡ 62, 0.806 ≡ 80.6, 62.25 ≡ 62.3, 61.9 ≢ 62.0, 80.6 ≢ 0.806.

### 0.3 Name normalization (method, backbone)

- **Strict:** case- and whitespace-normalized string equality.
- **Normalized:** additionally drop `(ours)`, `(base)`, `(baseline)`, `(reported)` and `(average)`, the suffixes `-instruct`, `-it` and `-chat`, and all punctuation. Then map through `evaluation/alias_table.csv` if that file exists.
- **Gold's backbone in the method (method, normalized and combined):** the harness names an approach applied to a model `<backbone> + <approach>` (`Qwen 3.6 27B + GRPO-indiv`), while gold sometimes keeps the model only in its backbone column (`GRPO-indiv`, backbone `Qwen 3.6 27B`). Both say the same thing, so a method equal (normalized) to `<gold backbone> + <gold method>` is also correct. It does not apply when gold's method already names its backbone (a model evaluated as-is, `Qwen3.8-27B + CoT`, a resolved placeholder). Strict stays a literal comparison.
- **Combined (method only):** papers and annotators split one identity between method and setting differently. For example, the harness has method `Qwen3.5-9B` + setting `thinking` where gold has `Qwen3.5-9B-Thinking`. So the method also counts as correct when:
  - every identity token of the gold reference name (lowercase alphanumeric runs, ignoring ours/base/baseline/reported/average/instruct/it/chat) appears in the claim's method ∪ setting, **and**
  - no more specific gold method of the same paper (a strict token superset) is also contained in the claim. So `Retriever-Perceiver-Reasoner (Vision-R1-7B)` does not count as the plain `Vision-R1-7B` baseline.

  Extra descriptive words are allowed. The claim's backbone is **not** read: the method must name the model and the approach itself, so method `CoT` + backbone `Qwen3.8-27B` is wrong against gold `Qwen3.8-27B + CoT`, and `STEM specialist` is wrong against `Qwen3-VL-30B-A3B-Instruct + STEM`. The other direction is the rule above: method `Qwen 3.6 27B + GRPO-indiv` is right against gold `GRPO-indiv` with backbone `Qwen 3.6 27B`.
- **Placeholder names (all method levels):** a method name made only of role or setting words (`Base`, `Base model (start)`, `Baseline`, `Ours`, `Full cache`, `Zero-shot`, `High (SFT+RL)`; the list is `PLACEHOLDER_WORDS` in `eval_bench.py`) does not say what the method is and is wrong at the strict, normalized and combined levels, whatever the backbone or gold says. Parenthetical qualifiers are ignored unless they contain a model-like token with letters and digits (`Baseline (Qwen2.5-VL-7B)` is not a placeholder).
- **Gold reference name:** where gold transcribes a placeholder row label (CulturalBench `Base` with backbone `Qwen 3.6 27B`, `Zero-shot` with backbone `Mistral-7B-Instruct-v0.2`), claims are scored against the gold backbone plus the label's setting words (`Qwen 3.6 27B`; `Mistral-7B-Instruct-v0.2 zero-shot`). Otherwise the reference is the gold method.

**[TODO]** The alias table is not built yet. The intended protocol: collect all name strings, propose pairs with string similarity, have two annotators label same/different, report κ and adjudicate. Names that cannot be resolved stay separate. The intended canonical-method tuple (checkpoint, modification, setting, agent_type within a leaderboard key) is also not implemented.

### 0.4 Aligning claims with gold cells

Within each paper, a claim–gold pair is a **candidate** if the scores are equal (§0.2). Candidates are assigned one-to-one with the Hungarian algorithm, minimizing

```
cost = 1 + [table ≠ mapped label] + 0.5·[cell offset inconsistent] + 0.5·(1 − method similarity) + 0.25·(# key-field mismatches)
```

- **Table map:** score-equal candidates vote for run table → printed label. Every run has real table ids (the baselines map each claim to the harness parser's table id, or `loc:<location>`), so the map is made one-to-one by maximizing total votes; a printed table that repeats another table's scores keeps its own label.
- **Cell offset:** for each (table, label), the most common (Δrow, Δcol) among candidates.
- **Key fields:** subset (CharXiv, by the convention variant); version and subset (CulturalBench).

A pair is **ambiguous** if either side had more than one candidate; the count is reported. Each stage is matched independently using its active claims and method names. The scoped non-official sensitivity view reuses the accepted alignment. `accepted_pairs.csv` contains the headline matches. `matched_pairs.csv` contains the all-candidate alignment used for auditing review decisions.

### 0.5 Statistics

- **Micro** P/R/F1 is the headline. **Macro** F1 is the mean of per-paper F1 over gold-positive papers.
- **95% CIs:** paper-level cluster bootstrap, B = 10,000, seed 0 (seed 1 for cross-run detection differences), percentile method. A resample with no gold cell gives an undefined F1, which is excluded. Dimension 1 uses Wilson intervals instead.
- **Leave-one-paper-out** F1 range. Any paper whose removal moves F1 by more than 5 points is named.
- **Run comparison:** paired bootstrap of ΔF1 over the same papers, with a CI and a two-sided p-value.
- **Within-run step comparison:** paired bootstrap of ΔP, ΔR, ΔF1 between two systems of one run (§0.6), same resamples.
- **Proportions** that are not cluster-level (verifier audit, review decisions, stress test): Wilson 95% intervals.
- **[TODO]** Run variance (≥3 seeds) and inter-annotator agreement (double-annotate ≥20% of papers).

### 0.6 Systems (pipeline stages)

A system is the set of a run's claims at one point of the pipeline. Detection and field accuracy are
computed for every system.

| System | Claims |
|---|---|
| all claims | everything extracted (harness: after identify) |
| passed checks | not `failed_checks`; what would be ranked with no verifier (`stages.without_verifier`) |
| verifier published | pipeline status accepted or needs_review: ranked before any review |
| verifier accepted | pipeline status accepted |
| published claims | accepted or needs_review after review decisions |
| accepted claims | accepted after review decisions (headline) |
| accepted, non-official extras out | accepted claims minus non-official-protocol claims that match no gold cell. Such a claim ranks on a board of its own, and gold mostly leaves those boards out (CharXiv's modified-question tables), so it is out of gold's scope rather than extraneous. Gold does transcribe some non-official cells (subsamples, a substitute judge); a claim matching one stays, so recall equals the headline's. Reported beside the headline, never in place of it. Dimension 5 reports decision accuracy with the same scope |

For a baseline (no checks, verifier or reviews) the first four coincide. **Pipeline ladder:** each step is scored by
the paired Δ (§0.5) between the system after it and the system before it, at the cell and all-fields (combined) levels:
rule checks (passed checks − all claims), **verifier ablation** (verifier published − passed checks), dropping
needs_review rows (verifier accepted − verifier published), review (published − verifier published; accepted −
verifier accepted). A step that changes no claim is omitted.

---

## Dimension 1: Paper relevance (keep / drop)

**Unit.** Each paper in `seen.json`. Gold is `keep` if the paper has ≥1 gold cell.

**Predictions.**
- **≥1 accepted claim** (primary).
- ≥1 published claim.
- ≥1 claim.
- Passed `select`, parsed from `log.txt` (harness only).
- `reports_results` from `papers.jsonl` (one-shot baselines only).

**Metrics.**
- Keep accuracy, drop accuracy, overall accuracy and balanced accuracy, with Wilson CIs.
- Keep P/R/F1, drop P/R/F1 and macro-F1.
- Every misclassified paper, listed by id.

---

## Dimension 2: Extraction accuracy

### Detection (P/R/F1 over gold cells)

A true positive is a matched claim that also has the level's required field correct. Precision is over claims and recall is over gold cells.

| Level | Required field |
|---|---|
| cell | (score; matching only) |
| + method | normalized name; combined (§0.3) |
| + backbone | normalized name |
| benchmark levels | CharXiv: location (cell), subset (strict), subset (convention). CulturalBench: location (table), version, subset (strict), subset (lenient) |
| all fields | joint (strict), joint (normalized), joint (combined) |

A level whose field the run does not emit is reported as N/A.

### Field accuracy (matched pairs)

| Field | Correct if |
|---|---|
| Score | Always, by construction. *Score errors show up as lost recall instead.* |
| Method | Strict, normalized and combined (§0.3). |
| Backbone | Strict and normalized (§0.3). Gold uses the underlying LLM for a VLM (`LLaVA-OV-1.5-8B` → `Qwen3-8B`). The harness often repeats the model name instead, and this is scored as an error. |
| Location (table) | The harness table maps to the gold printed label (§0.4). **[TODO]** The harness should emit the printed label directly, because the map is currently inferred. |
| Location (cell) | Table is correct, and (Δrow, Δcol) equals the paper's dominant offset. N/A when either side has no row/col: both baselines (row = col = −1), and CulturalBench gold. |
| Subset (CharXiv) | Labels are mapped to {Reasoning, Descriptive, overall}. *Strict:* exact match. *Convention:* an unlabeled/overall claim counts as Reasoning. |
| Version (CulturalBench) | Easy/Hard, exact match. |
| Subset (CulturalBench) | Gold `split` is merged into `subset`, and any whole-benchmark label counts as overall. *Strict:* equal. *Lenient:* one partition name contains the other. |
| Joint | CharXiv: method ∧ backbone ∧ table ∧ subset. CulturalBench: method ∧ backbone ∧ table ∧ version ∧ subset. *Strict* uses the strict variant of every field. *Normalized* uses the normalized/convention/lenient variants. *Combined* is normalized, with method (combined). |
| *Diagnostic only* | metric, agent_type, origin, method fuzzy (similarity ≥ 0.8). |

Accuracy CIs use the ratio bootstrap from §0.5.

### Diagnostics

- **Error taxonomy per field** (accepted matched claims). Method and backbone: exact / normalized / under- or over-specified / near-miss / missing / different. Method has four more categories: "placeholder name in harness" (checked first), "correct with gold's backbone" for a method written `<gold backbone> + <gold method>`, "split across method/setting" for pairs that are correct only under the combined rule, and "model named only in backbone" for pairs whose method is the approach or setting alone (wrong). Subset, version and location each have their own categories. A few examples are shown for each category.
- **Recall by stratum** (cell and joint):
  - CharXiv: `is_ablation`, `origin`, appendix, `subset`, `agent_type`.
  - CulturalBench: `is_ablation`, `version`, `location`, `metric`, `agent_type`.
- **Gold-cell fate:** not extracted (paper has 0 claims or not) / extracted but not accepted (by status) / accepted with some field wrong / accepted with all fields correct.
- Per-paper field accuracy, and the CharXiv subset confusion matrix.
- **Accepted claims by claim attribute:** precision (share matching a gold cell) and method / backbone / joint accuracy,
  split by identify's `backbone_source` (setup_section / paper / knowledge / none), aggregate cell (`aggregate_of`),
  official protocol, multi-score cell (`part > 0`), row block, and verified / verifier skipped. Attributes with one
  value are omitted.
- **Renaming steps:** method accuracy (normalized, combined) on matched claims before and after identify (the
  extractor's label `method_as_extracted` → identify's name) and after review renames, with the number of names each
  step fixed (wrong → right) and broke (right → wrong), and examples.

---

## Dimension 3: Leaderboard quality

Scores the artifact the harness exists to produce: the leaderboard. Dimension 2 asks whether each cell was read
correctly; this asks whether a reader of the board sees the right entries in the right order.

**Boards.** One per benchmark partition, built the same way from gold and from the run's accepted claims:
- CharXiv: one board per subset (Reasoning, Descriptive); an unlabeled "CharXiv" score goes to Reasoning (the
  convention). Validation and test are not separated, because the harness's claims carry no split before ranking.
- CulturalBench: one board per version (Easy / Hard) × partition (overall, a region or country, seen / unseen ...).

Entries are result cells ranked by score, higher first, with competition ranks (1 + the entries strictly above).
Identical entries (same board, paper, method, backbone and score: a row a paper repeats across tables) collapse to one
on both sides. Ablation rows stay on the board, as they do on the harness's own boards.

**System entries.** Accepted claims.
- *Correct:* the claim matches a gold cell (§0.4) and every board field is right (CharXiv: subset (convention);
  CulturalBench: version and subset (lenient)). It stands for that gold entry and is ranked by its submitted score. For these percentage benchmarks, published tables with every score between 0 and 1 are scaled by 100. This
  holds whatever the claim's protocol label: gold has no protocol facet, and it transcribes some non-official cells
  (2611.24578's 128-question subsample, the substitute-judge cells of 2611.22161 and 2611.32463, 2609.39076's held-out
  split). A run that labels such a cell's protocol correctly is not penalized for it.
- *Intruder:* any other official-protocol claim, ranked by its own score on the board its own fields name. *Misfiled*
  if it matches a gold cell of another board, *no gold cell* otherwise (a wrong score, or a cell gold leaves out). An
  intruder on a board gold does not have is counted separately.
- A non-official-protocol claim that matches no gold cell, or matches one but sits on the wrong board, ranks on a board
  of its own and is not scored (it is neither an entry nor an intruder). Same scope as the "accepted, non-official
  extras out" system (§0.6).

**Metrics.** Pooled over every gold entry of every board unless noted.
- *Gold entries at their true rank:* the entry is on the system's board at the rank it has on gold's. A missing entry
  above it (it moves up) and an intruder above it (it moves down) both count against it. This is the headline. It is
  strict on large boards: on CharXiv's two cross-paper boards, one missing entry near the top moves every entry below it.
- *… and correctly named:* also method (combined) ∧ backbone (normalized) right, so a reader can tell which entry it is.
- *Gold top-5 in the system's top 5:* of the gold entries ranked 1–5 on their board, the share at rank ≤ 5 on the
  system's board.
- *Gold entries on the right board (any rank):* entry recall, regardless of position.
- *Mean rank shift:* mean |system rank − gold rank| over the gold entries the system shows.
- *Boards whose leader is right* (Wilson CI over boards): every rank-1 system entry is correct and is a gold leader.
  Also: boards led by an intruder, boards with no system entry.
- *Entries on gold boards that are correct* (board precision, Wilson CI), with intruders by kind.

The first four metrics get a paper-level cluster-bootstrap CI (§0.5). A resampled paper drawn k times contributes k
copies of its entries to both boards, and the boards are re-ranked. Each other run is paired against the first on the
same resamples. Per run: `leaderboard_boards.csv` (one row per board) and `leaderboard_entries.csv` (every gold entry
with its gold and system rank, and every intruder).

---

## Dimension 4: Results by paper difficulty

**Unit.** Keep papers. Drop papers are Dimension 1's concern.

**Features per paper.**
- *Gold result cells* and *result tables (gold)*: the distinct printed labels the cells come from. How much there is to
  extract.
- *Tables in the paper:* `table` / `table*` / `sidewaystable` / `wraptable` environments. *Paper length:* source lines.
  Both come from the paper's LaTeX as the harness reads it (`bmon.latex.load_source` on `.cache/arxiv/<id>`). How much
  paper the results hide in. NaN if the source is not cached.
- *Difficulty index:* the mean of the paper's percentile ranks on the features it has.

**Metrics.** For each feature and the index, the keep papers split at the median (easier ≤ median < harder; a feature
that does not separate the papers is skipped).
- P / R / F1 pooled within each half (accepted claims), at the cell and all fields (combined) levels.
- Paired ΔF1, first run − each other run, within each half of the difficulty index. This is a cluster bootstrap over
  that half's papers.
- Spearman ρ between the feature and per-paper F1 (= 2 TP / (claims + gold cells)). Negative means the run does worse on
  harder papers.

With 4 (CulturalBench) or 14 (CharXiv) keep papers, a half holds 2–7 papers. Read the direction, not the p-values.
Per run: `difficulty_by_paper.csv`.

---

## Stage audits against gold

**Verifier.** Unit: every claim with a verdict. *Bad* = extraneous, or matched with some field wrong (joint combined).
*Flagged* = refuted or needs_review by the verdict (`stages.verdict_status`).
- Flag precision / recall for bad claims, and the same for refutations alone.
- Flag rate on extraneous claims, on matched claims with a wrong field, and on fully correct claims (false flags).
- Per error type named: count, on extraneous / on fully correct claims, and for the types with a gold field
  (wrong_method → method (combined); wrong_backbone → backbone (normalized); wrong_subset → subset (convention /
  lenient); wrong_version → version): precision (gold agrees the field is wrong) and recall (the error is named when
  gold says the field is wrong). Types the verifier never named are listed with their recall.

**Rule checks.** Per failed check: claims failed, of which extraneous (right call) and matched a gold cell (valid cell
lost).

**Error injection** (`stress_report.py` over `python -m bmon.stress` output): per mutation kind (row_shift,
ablation_as_full, wrong_subset, wrong_backbone, other_column, wrong_setting) the share caught by the rule checks, by the
verifier alone (it judges every item) and by the pipeline, and the share where the verifier named the expected error;
on clean claims, false refutation and false rejection. Wilson CIs, pooled and per benchmark.

---

## Dimension 5: Review decisions

**Unit.** Each claim with a `reviews.json` decision. **Gold:** keep if the claim matches a gold cell, else drop.
Accept-on-keep and reject-on-drop are correct.

**Metrics.** Accuracy (Wilson CI) and confusion; valid cells rejected; extraneous claims accepted; accepted valid cells
with all fields correct; renames (method accuracy before → after, fixed / broken); human workload left (published
needs_review rows before → after review); accuracy by reviewer (agent / human), by the agent's queue kind
(`agent_trace.jsonl`: needs_review / conflict) and by pipeline status. The effect of the review on detection is the
review rows of the pipeline ladder (§0.6).

---

## Dimension 6: Cost and effort

**Cost** from the run's `usage.json` and, for an agent run, the review step's `agent_usage.json` in the benchmark
folder.
- Billed cost, calls, cache hits, uncached tokens, and cost per stage (when `usage.json` has stages).
- *Est. uncached* cost: each cached call is priced at the mean cost of the uncached calls of the same stage and model
  (model only when `usage.json` has no stages). If some cached calls have no uncached call to price them by, the estimate is a
  lower bound (≥).
- Cost per paper, per correct cell (cell TP, accepted claims) and per fully correct claim (all fields combined TP),
  from the estimate.

**Effort** (single-agent baseline, `papers.jsonl`): turns, search / read calls, turns cut off at max_tokens, share of
the paper's lines read, papers with no valid submission, and Spearman ρ between share read and per-paper cell recall.

---

## Outputs

`evaluation/out/<bench>/` (or `--out DIR` → `DIR/<bench>/`):

- `comparison.md`: one compact table per dimension, with runs as columns and accepted claims unless noted. It covers:
  - Dimension 1 rules.
  - Dimension 2 detection (with paired ΔF1 against the reference run), field accuracy, field errors and gold-cell fate.
  - Dimension 3 (leaderboard quality, with paired Δ) and Dimension 4 (results by paper difficulty) tables.
  - All-claims F1, macro-F1 and leave-one-paper-out as one-line notes.
- `headline_table.tex` (Dimensions 1–2 P/R/F1), `leaderboard_table.tex` (Dimension 3, with CIs), `difficulty_table.tex`
  (Dimension 4: F1 on the easier and harder half by the difficulty index), `pipeline_table.tex` (the ladder of each run
  with more than one distinct system) and `cost_table.tex` (F1 against est. cost).
- `comparison.md` also has *5. Pipeline stages* (ladder, renaming steps, verifier and check audits), *6. Review
  decisions* (runs with reviews.json) and *7. Cost and effort*; with three or more runs every run is paired against the
  first.
- `evaluation/out/stress/`: `stress.md`, `stress.json`, `stress_table.tex` from `stress_report.py`.
- Per run in `<run>/`, where `<run>` is the run's path under `out/` without its benchmark folder (`out/final_results/harness/charxiv` → `final_results/harness`):
  - `summary.json`: every number, including CIs on field accuracy.
  - `accepted_pairs.csv` contains the headline accepted-claim alignment.
  - `matched_pairs.csv`: one row per matched pair, with harness/gold fields, `ok:` flags, `err:` categories and the run's board decision.
  - `extraneous_claims.csv` (claims that match no gold cell) and `missed_or_wrong_gold.csv`.
  - `leaderboard_boards.csv`, `leaderboard_entries.csv` (Dimension 3) and `difficulty_by_paper.csv` (Dimension 4).
  - `per_paper.csv`: counts and field accuracy per paper.

**Limitations to state in the paper:**
- The number of papers is small, and CulturalBench CIs come from only 4 gold-positive papers.
- Gold was annotated by an author, with harness output visible if applicable.
- Each gold file covers a single benchmark.
- Name matching is string/token-based until the alias table exists, and the combined method rule is a lenient reading.
- Dimension 3 boards pool papers per partition; ranks on large boards are sensitive to a single missing entry.
- Dimension 4 splits few papers, and its features are correlated with each other.
- Cost estimates for runs that replayed cached answers are lower bounds unless every stage and model had an uncached call.
- Gold transcribes printed labels, so renaming steps that expand abbreviations score as broken.
