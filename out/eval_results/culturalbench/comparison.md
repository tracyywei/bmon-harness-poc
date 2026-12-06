# CulturalBench evaluation

26 papers (4 keep), 258 gold cells. Accepted claims unless noted. [Brackets]: 95% CI, paper-level cluster bootstrap (B=10,000). Definitions: `evaluation/METRICS_SPEC.md`. Per-run detail: `<run>/summary.json` and CSVs.

|  | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| Kind | harness | harness | single_agent | one_shot |
| Claims | 261 | 261 | 249 | 249 |
| Accepted | 260 | 259 | 249 | 249 |
| Published (accepted + needs_review) | 260 | 260 | 249 | 249 |
| Not accepted | refuted 1 | needs_review 1, refuted 1 | – | – |
| Verifier | ran | ran | n/a | n/a |
| Review decisions (reviews.json) | agent:accept 15 | – | – | – |

## 1. Paper relevance

| Rule | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| ≥1 accepted claim (primary) | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) |
| ≥1 claim | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) |
| >=1 published claim | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) |
| passed select (table mentions CulturalBench) | 24/26 (keep 4/4, drop 20/22); wrongly kept 2510.08608, 2602.01161 | 24/26 (keep 4/4, drop 20/22); wrongly kept 2510.08608, 2602.01161 | – | – |
| reports_results=True (model's relevance call) | – | – | 26/26 (keep 4/4, drop 22/22) | 26/26 (keep 4/4, drop 22/22) |

Primary rule, keep P / R / F1: Benchmark Monitor 100.0 / 100.0 / 100.0; Harness 100.0 / 100.0 / 100.0; Baseline single-agent 100.0 / 100.0 / 100.0; Baseline one-shot 100.0 / 100.0 / 100.0.

## 2. Extraction

**Detection**: P / R / F1 over gold cells. A TP is a matched claim with the level's field correct.

| Level | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot | ΔF1 Benchmark Monitor − Harness (paired) | ΔF1 Benchmark Monitor − Baseline single-agent (paired) | ΔF1 Benchmark Monitor − Baseline one-shot (paired) |
|---|---|---|---|---|---|---|---|
| Cell (score) | 98.8 / 99.6 / **99.2** [95.1, 100.0] | 98.8 / 99.2 / **99.0** [93.3, 100.0] | 100.0 / 96.5 / **98.2** [90.6, 100.0] | 100.0 / 96.5 / **98.2** [90.6, 100.0] | +0.2 [+0.0, +1.7], p=0.71 | +1.0 [-2.6, +9.4], p=0.53 | +1.0 [-2.6, +9.4], p=0.53 |
| + method (normalized) | 64.6 / 65.1 / **64.9** [13.1, 97.4] | 64.9 / 65.1 / **65.0** [13.3, 97.4] | 80.7 / 77.9 / **79.3** [69.1, 100.0] | 79.1 / 76.4 / **77.7** [62.5, 82.2] | -0.1 [-0.5, +0.0], p=0.71 | -14.4 [-56.0, -2.6], p=0.00 | -12.8 [-56.0, +22.4], p=0.10 |
| + method (combined) | 88.5 / 89.1 / **88.8** [68.9, 97.4] | 88.4 / 88.8 / **88.6** [66.7, 97.4] | 81.9 / 79.1 / **80.5** [71.9, 100.0] | 92.0 / 88.8 / **90.3** [80.0, 100.0] | +0.2 [+0.0, +2.2], p=0.71 | +8.3 [-11.1, +12.6], p=0.40 | -1.5 [-11.1, +1.6], p=0.29 |
| + backbone (normalized) | 90.8 / 91.5 / **91.1** [0.0, 100.0] | 90.7 / 91.1 / **90.9** [0.0, 100.0] | 80.3 / 77.5 / **78.9** [0.0, 100.0] | 92.0 / 88.8 / **90.3** [0.0, 100.0] | +0.2 [+0.0, +1.7], p=0.71 | +12.2 [+0.0, +94.3], p=0.12 | +0.8 [+0.0, +4.8], p=0.12 |
| + location (table) | 98.8 / 99.6 / **99.2** [95.1, 100.0] | 98.8 / 99.2 / **99.0** [93.3, 100.0] | 100.0 / 96.5 / **98.2** [90.6, 100.0] | 100.0 / 96.5 / **98.2** [90.6, 100.0] | +0.2 [+0.0, +1.7], p=0.71 | +1.0 [-2.6, +9.4], p=0.53 | +1.0 [-2.6, +9.4], p=0.53 |
| + version | 98.8 / 99.6 / **99.2** [95.1, 100.0] | 98.8 / 99.2 / **99.0** [93.3, 100.0] | 100.0 / 96.5 / **98.2** [90.6, 100.0] | 100.0 / 96.5 / **98.2** [90.6, 100.0] | +0.2 [+0.0, +1.7], p=0.71 | +1.0 [-2.6, +9.4], p=0.53 | +1.0 [-2.6, +9.4], p=0.53 |
| + subset (strict) | 92.7 / 93.4 / **93.1** [90.8, 100.0] | 92.7 / 93.0 / **92.8** [90.8, 100.0] | 100.0 / 96.5 / **98.2** [90.6, 100.0] | 98.4 / 95.0 / **96.6** [80.0, 100.0] | +0.2 [+0.0, +1.7], p=0.71 | -5.2 [-9.2, +9.4], p=0.55 | -3.6 [-9.2, +17.4], p=0.75 |
| + subset (lenient) | 98.8 / 99.6 / **99.2** [95.1, 100.0] | 98.8 / 99.2 / **99.0** [93.3, 100.0] | 100.0 / 96.5 / **98.2** [90.6, 100.0] | 98.4 / 95.0 / **96.6** [80.0, 100.0] | +0.2 [+0.0, +1.7], p=0.71 | +1.0 [-2.6, +9.4], p=0.53 | +2.6 [+0.0, +17.4], p=0.06 |
| All fields (strict) | 12.3 / 12.4 / **12.4** [0.0, 25.7] | 12.4 / 12.4 / **12.4** [0.0, 25.7] | 34.9 / 33.7 / **34.3** [0.0, 58.2] | 30.9 / 29.8 / **30.4** [0.0, 62.5] | -0.0 [-0.1, +0.0], p=0.88 | -22.0 [-58.2, +25.7], p=0.31 | -18.0 [-58.2, +0.0], p=0.06 |
| All fields (normalized) | 57.3 / 57.8 / **57.5** [0.0, 73.6] | 57.5 / 57.8 / **57.6** [0.0, 73.6] | 63.5 / 61.2 / **62.3** [0.0, 79.9] | 73.1 / 70.5 / **71.8** [0.0, 82.2] | -0.1 [-0.3, +0.0], p=0.71 | -4.8 [-56.0, +48.6], p=0.76 | -14.3 [-56.0, +0.0], p=0.06 |
| All fields (combined) | 80.4 / 81.0 / **80.7** [0.0, 92.5] | 80.3 / 80.6 / **80.5** [0.0, 92.5] | 64.7 / 62.4 / **63.5** [0.0, 80.0] | 83.9 / 81.0 / **82.4** [0.0, 92.5] | +0.2 [+0.0, +2.2], p=0.71 | +17.2 [-11.1, +77.1], p=0.22 | -1.8 [-11.1, +0.4], p=0.27 |

- Combined method matching credits identity tokens in the method and setting. A model named only in the backbone receives no method credit. Placeholder names also receive no method credit. All fields (combined) uses it in place of method (normalized).
- All claims (before verification), F1 cell / all fields (combined): Benchmark Monitor 99.4 / 80.2; Harness 99.4 / 80.2; Baseline single-agent 98.2 / 63.5; Baseline one-shot 98.2 / 82.4.
- Non-official extras out of scope (an accepted non-official-protocol claim that matches no gold cell ranks on a board of its own, which gold leaves out, so it is dropped instead of counted extraneous; recall is unchanged), P / R / F1 cell; all fields (combined): Benchmark Monitor 98.8 / 99.6 / 99.2 ; 80.4 / 81.0 / 80.7 (260 of 260 accepted); Harness 98.8 / 99.2 / 99.0 ; 80.3 / 80.6 / 80.5 (259 of 259 accepted); Baseline single-agent 100.0 / 96.5 / 98.2 ; 64.7 / 62.4 / 63.5 (249 of 249 accepted); Baseline one-shot 100.0 / 96.5 / 98.2 ; 83.9 / 81.0 / 82.4 (249 of 249 accepted).
- Macro-F1 cell / all fields (combined): Benchmark Monitor 98.1 / 59.6; Harness 97.7 / 59.1; Baseline single-agent 96.3 / 40.0; Baseline one-shot 96.3 / 63.4.
- Leave-one-paper-out F1 (cell): Benchmark Monitor 97.6–99.8; Harness 97.0–99.8; Baseline single-agent 94.3–99.3; Baseline one-shot 94.3–99.3.

**Field accuracy** (%) on matched accepted claims. Score is correct by construction (it is the matching key), so score errors show up as lost recall.

| Field | Benchmark Monitor (n=257) | Harness (n=256) | Baseline single-agent (n=249) | Baseline one-shot (n=249) |
|---|---|---|---|---|
| method (strict / normalized / combined) | 14.8 / 65.4 / 89.5 | 14.8 / 65.6 / 89.5 | 47.4 / 80.7 / 81.9 | 30.9 / 79.1 / 92.0 |
| backbone (strict / normalized) | 91.8 / 91.8 | 91.8 / 91.8 | 80.3 / 80.3 | 92.0 / 92.0 |
| location (table / cell) | 100.0 / – | 100.0 / – | 100.0 / – | 100.0 / – |
| version | 100.0 | 100.0 | 100.0 | 100.0 |
| subset (strict / lenient) | 93.8 / 100.0 | 93.8 / 100.0 | 100.0 / 100.0 | 98.4 / 98.4 |
| joint (strict / normalized / combined) | 12.5 / 58.0 / 81.3 | 12.5 / 58.2 / 81.2 | 34.9 / 63.5 / 64.7 | 30.9 / 73.1 / 83.9 |
| *metric* (diagnostic) | 92.6 | 92.6 | 92.0 | 92.0 |
| *agent_type* (diagnostic) | 78.2 | 78.1 | 81.1 | 81.1 |
| *origin* (diagnostic) | – | – | – | – |
| *method (fuzzy>=0.8)* (diagnostic) | 22.6 | 22.7 | 76.3 | 45.0 |

**Field errors** on matched accepted claims (all pairs with categories: `<run>/matched_pairs.csv`).

| Field | Error | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot | Example (harness → gold) |
|---|---|---|---|---|---|---|
| method | split across method/setting (correct when combined) | 62 (24%) | 61 (24%) | 3 (1%) | 32 (13%) | `Mistral-7B-Instruct-v0.2 + Multi-cultural MTL LoRA (r=16)` → `Multi-cultural (MTL, r = 16)` |
|  | different | 20 (8%) | 20 (8%) | 8 (3%) | 10 (4%) | `Mistral-7B-Instruct-v0.2 + Prepending culture desc.` → `Prepending culture descriptions` |
|  | placeholder name in harness ('Base', 'Baseline', 'Zero-shot', ...) | – | – | 26 (10%) | 4 (2%) | `Zero-shot` → `Mistral-7B-Instruct-v0.2 zero-shot` |
|  | near-miss (similarity ≥0.8) | – | – | 11 (4%) | – | `Prepending culture desc.` → `Prepending culture descriptions` |
|  | over-specified (gold ⊂ harness) | 4 (2%) | 4 (2%) | – | – | `Qwen 3.6 27B + C-RL - LLM-Blender` → `C-RL (ours)` |
|  | model named only in backbone (method is the approach/setting alone) | 3 (1%) | 3 (1%) | – | – | `Base (untrained policy) - LLM-Blender` → `Qwen 3.6 27B` |
|  | under-specified (harness ⊂ gold) | – | – | – | 6 (2%) | `T2L` → `Text2LoRA` |
| backbone | different | 9 (4%) | 9 (4%) | 20 (8%) | 20 (8%) | `Apertus 8B` → `8B multilingual LLM` |
|  | missing in harness | 10 (4%) | 10 (4%) | 29 (12%) | – | `None` → `8B multilingual LLM` |
|  | near-miss (similarity ≥0.8) | 2 (1%) | 2 (1%) | – | – | `Pool 2: LLMs from Diverse Academic Research` → `Pool 2: Diverse Academic Research` |
| subset | harness names a partition, gold overall | – | – | – | 4 (2%) | `Avg. (All Subsets)` → `Overall` |

**Accepted claims by claim attribute**: precision = share matching a gold cell; field accuracy on the matched ones (%).

| Run | Attribute | Value | n | Precision | Method (comb.) | Backbone (norm.) | All fields (comb.) |
|---|---|---|---|---|---|---|---|
| Benchmark Monitor | backbone source (identify) | none | 10 | 100.0 | 100.0 | 0.0 | 0.0 |
|  | backbone source (identify) | paper | 9 | 100.0 | 100.0 | 0.0 | 0.0 |
|  | backbone source (identify) | setup_section | 241 | 98.8 | 88.7 | 99.2 | 87.8 |
|  | official protocol | False | 35 | 100.0 | 82.9 | 94.3 | 77.1 |
|  | official protocol | True | 225 | 98.7 | 90.5 | 91.4 | 82.0 |
|  | multi-score cell (part > 0) | False | 202 | 98.5 | 86.4 | 89.4 | 75.9 |
|  | multi-score cell (part > 0) | True | 58 | 100.0 | 100.0 | 100.0 | 100.0 |
|  | under a row block | False | 182 | 100.0 | 92.3 | 100.0 | 92.3 |
|  | under a row block | True | 78 | 96.2 | 82.7 | 72.0 | 54.7 |
| Harness | backbone source (identify) | none | 10 | 100.0 | 100.0 | 0.0 | 0.0 |
|  | backbone source (identify) | paper | 9 | 100.0 | 100.0 | 0.0 | 0.0 |
|  | backbone source (identify) | setup_section | 240 | 98.8 | 88.6 | 99.2 | 87.8 |
|  | official protocol | False | 35 | 100.0 | 82.9 | 94.3 | 77.1 |
|  | official protocol | True | 224 | 98.7 | 90.5 | 91.4 | 81.9 |
|  | multi-score cell (part > 0) | False | 201 | 98.5 | 86.4 | 89.4 | 75.8 |
|  | multi-score cell (part > 0) | True | 58 | 100.0 | 100.0 | 100.0 | 100.0 |
|  | under a row block | False | 181 | 100.0 | 92.3 | 100.0 | 92.3 |
|  | under a row block | True | 78 | 96.2 | 82.7 | 72.0 | 54.7 |

**Gold-cell fate** (all fields = normalized):

| Fate | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| accepted, all fields correct | 149 | 149 | 158 | 182 |
| accepted, some field wrong | 108 | 107 | 91 | 67 |
| extracted, needs_review | 0 | 1 | 0 | 0 |
| extracted, refuted | 1 | 1 | 0 | 0 |
| not extracted | 0 | 0 | 9 | 9 |

## 3. Leaderboard quality

The official leaderboards rebuilt from gold and from each run's accepted claims: one board per version × subset (lenient) (gold's partitions), entries ranked by score with competition ranks. A system entry is correct when its claim matches a gold cell and the board fields are right; any other accepted official-protocol claim is an intruder on the board its own fields name. *True rank*: the gold entry is on the system's board at the rank it has on gold's, so a missing entry above it or an intruder above it both count against it. Identical entries (same paper, method, backbone and score: a row a paper repeats across tables) collapse to one. Gold has no protocol facet and transcribes some non-official cells (subsamples, a substitute judge), so a claim matching a gold cell stands for it whatever its protocol label; a non-official-protocol claim that matches none ranks on a board of its own and is not scored. Δ: paired difference Benchmark Monitor − run (cluster bootstrap over papers). Per board: `<run>/leaderboard_boards.csv`; per entry: `<run>/leaderboard_entries.csv`.

|  | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| Boards (gold) / without any system entry | 24 / 0 | 24 / 0 | 24 / 0 | 24 / 0 |
| Gold entries (gold cells) / accepted claims on official boards | 246 (258) / 260 | 246 (258) / 259 | 246 (258) / 249 | 246 (258) / 249 |
| Non-official-protocol claims: matching a gold cell (scored on its board) / not scored | 31 / 0 | 31 / 0 | 0 / 0 | 0 / 0 |
| Gold entries shown at their true rank | 65.9 [14.3, 100.0] | 65.9 [14.3, 100.0] | 67.5 [41.9, 100.0] | 67.9 [41.9, 100.0] |
| ↳ and correctly named (method ∧ backbone) | 57.3 [0.0, 92.4] | 57.3 [0.0, 92.4] | 50.0 [0.0, 84.0] | 57.7 [0.0, 92.4] |
| Gold top-5 entries in the system's top 5 | 94.8 [91.7, 100.0] | 94.8 [91.7, 100.0] | 95.7 [95.0, 100.0] | 95.7 [82.4, 100.0] |
| Gold entries on the right board (any rank) | 99.6 [95.0, 100.0] | 99.2 [95.0, 100.0] | 99.2 [93.5, 100.0] | 97.6 [80.0, 100.0] |
| Mean rank shift of the gold entries shown (places) | 8.48 | 8.48 | 8.50 | 8.61 |
| Boards whose leader is right (Wilson CI) | 91.7% (22/24) [74.2, 97.7] | 91.7% (22/24) [74.2, 97.7] | 95.8% (23/24) [79.8, 99.3] | 95.8% (23/24) [79.8, 99.3] |
| Boards led by an intruder | 0 | 0 | 0 | 0 |
| Entries on gold boards that are correct | 98.8% (245/248) [96.5, 99.6] | 98.8% (244/247) [96.5, 99.6] | 100.0% (244/244) [98.4, 100.0] | 100.0% (240/240) [98.4, 100.0] |
| ↳ intruders: no gold cell | 3 | 3 | 0 | 0 |
| Entries on boards gold does not have (boards) | 0 (0) | 0 (0) | 0 (0) | 4 (1) |

Paired Δ, Benchmark Monitor − run:

| Metric | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|
| Gold entries shown at their true rank | +0.0 [+0.0, +0.0], p=1.00 | -1.6 [-72.0, +58.1], p=0.65 | -2.0 [-72.0, +58.1], p=0.71 |
| ↳ and correctly named (method ∧ backbone) | +0.0 [+0.0, +0.0], p=1.00 | +7.3 [-64.0, +74.2], p=0.56 | -0.4 [-64.0, +38.7], p=0.71 |
| Gold top-5 entries in the system's top 5 | +0.0 [+0.0, +0.0], p=1.00 | -0.9 [-8.3, +0.0], p=0.72 | -0.9 [-2.4, +12.0], p=1.00 |
| Gold entries on the right board (any rank) | +0.4 [+0.0, +4.0], p=0.70 | +0.4 [-5.0, +6.5], p=0.90 | +2.0 [+0.0, +15.0], p=0.24 |

## 4. Results by paper difficulty

Keep papers only (4). Features per paper: gold result cells and the printed tables they come from (how much there is to extract); `table` environments and source lines in the paper's LaTeX (how much paper it hides in). The difficulty index is the mean of a paper's percentile ranks on the four. Each feature splits the papers at its median (easier ≤ median < harder); P / R / F1 is pooled within each half. Cells: F1 cell / F1 all fields (combined). Per paper: `<run>/difficulty_by_paper.csv`.

| Feature | Half (papers) | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|---|
| difficulty index | easier (2), ≤ 0.656 | 99.1 / 49.5 | 99.1 / 49.5 | 94.2 / 0.0 | 94.2 / 50.0 |
|  | harder (2) | 99.3 / 89.0 | 99.0 / 88.7 | 99.3 / 79.9 | 99.3 / 90.8 |
| gold result cells | easier (2), ≤ 32 | 96.0 / 42.0 | 94.9 / 40.4 | 96.8 / 46.3 | 96.8 / 46.3 |
|  | harder (2) | 100.0 / 90.0 | 100.0 / 90.0 | 98.5 / 67.5 | 98.5 / 90.8 |
| result tables (gold) | easier (2), ≤ 2.5 | 99.1 / 49.5 | 99.1 / 49.5 | 94.2 / 0.0 | 94.2 / 50.0 |
|  | harder (2) | 99.3 / 89.0 | 99.0 / 88.7 | 99.3 / 79.9 | 99.3 / 90.8 |
| tables in the paper | easier (2), ≤ 9 | 99.1 / 49.5 | 99.1 / 49.5 | 94.2 / 0.0 | 94.2 / 50.0 |
|  | harder (2) | 99.3 / 89.0 | 99.0 / 88.7 | 99.3 / 79.9 | 99.3 / 90.8 |
| paper length (source lines) | easier (2), ≤ 1.24e+03 | 96.0 / 42.0 | 94.9 / 40.4 | 96.8 / 46.3 | 96.8 / 46.3 |
|  | harder (2) | 100.0 / 90.0 | 100.0 / 90.0 | 98.5 / 67.5 | 98.5 / 90.8 |

Paired ΔF1 by half of the difficulty index, Benchmark Monitor − run (cluster bootstrap over the half's papers):

| Half, level | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|
| easier half, cell | +0.0 [+0.0, +0.0], p=1.00 | +4.9 [-2.6, +9.4], p=0.51 | +4.9 [-2.6, +9.4], p=0.51 |
| easier half, all fields (combined) | +0.0 [+0.0, +0.0], p=1.00 | +49.5 [+0.0, +77.1], p=0.51 | -0.5 [-4.1, +0.0], p=0.51 |
| harder half, cell | +0.2 [+0.0, +1.7], p=0.50 | +0.0 [+0.0, +0.5], p=0.50 | +0.0 [+0.0, +0.5], p=0.50 |
| harder half, all fields (combined) | +0.3 [+0.0, +2.2], p=0.50 | +9.1 [-11.1, +12.6], p=0.51 | -1.8 [-11.1, +0.0], p=0.50 |

Spearman ρ of the feature with per-paper F1 (cell / all fields); negative = the run does worse on harder papers. n = 4 papers, so read the sign, not the p-value (in summary.json).

| Feature | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| difficulty index | +0.21 / +0.80 | +0.21 / +0.80 | +0.11 / +0.74 | +0.11 / +0.80 |
| gold result cells | +0.74 / +1.00 | +0.74 / +1.00 | -0.11 / +0.21 | -0.11 / +1.00 |
| result tables (gold) | -0.06 / +0.63 | -0.06 / +0.63 | -0.06 / +0.89 | -0.06 / +0.63 |
| tables in the paper | -0.06 / +0.63 | -0.06 / +0.63 | -0.06 / +0.89 | -0.06 / +0.63 |
| paper length (source lines) | +0.74 / +1.00 | +0.74 / +1.00 | -0.11 / +0.21 | -0.11 / +1.00 |

Per paper, hardest first (F1 cell / all fields):

| Paper | gold result cells | result tables (gold) | tables in the paper | paper length (source lines) | difficulty index | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|---|---|---|---|---|
| 2510.19733 | 174 | 3 | 11 | 1936 | 0.94 | 100.0 / 92.5 | 100.0 / 92.5 | 100.0 / 79.9 | 100.0 / 92.5 |
| 2610.17456 | 29 | 3 | 11 | 1178 | 0.69 | 95.1 / 68.9 | 93.3 / 66.7 | 94.5 / 80.0 | 94.5 / 80.0 |
| 2609.39076 | 35 | 2 | 7 | 1294 | 0.62 | 100.0 / 77.1 | 100.0 / 77.1 | 90.6 / 0.0 | 90.6 / 81.2 |
| 2610.11585 | 20 | 1 | 5 | 603 | 0.25 | 97.4 / 0.0 | 97.4 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 |

## 5. Pipeline stages

What each step changes, on the run's own claims: detection after each step, and the paired difference to the system it is compared with (cluster bootstrap over papers). `passed checks` is what would be ranked with no verifier, so its row against `verifier published` is the verifier ablation, for free. Steps that change nothing are left out.

| Run | System | Step | n | Cell P / R / F1 | All fields (comb.) P / R / F1 | ΔP cell | ΔR cell | ΔF1 all fields (comb.) |
|---|---|---|---|---|---|---|---|---|
| Benchmark Monitor | all claims | extract (harness: + identify) | 261 | 98.9 / 100.0 / 99.4 | 79.7 / 80.6 / 80.2 |  |  |  |
|  | verifier published | verifier (ablation: off → on) (vs passed checks) | 260 | 98.8 / 99.6 / 99.2 | 80.0 / 80.6 / 80.3 | -0.0 [-0.1, +0.0] p=1.00 | -0.4 [-5.0, +0.0] p=0.72 | +0.2 [+0.0, +0.5] p=0.78 |
|  | verifier accepted | drop needs_review rows (vs verifier published) | 259 | 98.8 / 99.2 / 99.0 | 80.3 / 80.6 / 80.5 | -0.0 [-0.3, +0.0] p=0.70 | -0.4 [-3.4, +0.0] p=0.70 | +0.2 [+0.0, +1.1] p=0.70 |
|  | published claims | review (published rows) (vs verifier published) | 260 | 98.8 / 99.6 / 99.2 | 80.4 / 81.0 / 80.7 | +0.0 [+0.0, +0.0] p=1.00 | +0.0 [+0.0, +0.0] p=1.00 | +0.4 [+0.0, +3.3] p=0.70 |
|  | accepted claims | review (accepted rows) (vs verifier accepted) | 260 | 98.8 / 99.6 / 99.2 | 80.4 / 81.0 / 80.7 | +0.0 [+0.0, +0.3] p=0.70 | +0.4 [+0.0, +3.4] p=0.70 | +0.2 [+0.0, +2.2] p=0.70 |
| Harness | all claims | extract (harness: + identify) | 261 | 98.9 / 100.0 / 99.4 | 79.7 / 80.6 / 80.2 |  |  |  |
|  | verifier published | verifier (ablation: off → on) (vs passed checks) | 260 | 98.8 / 99.6 / 99.2 | 80.0 / 80.6 / 80.3 | -0.0 [-0.1, +0.0] p=1.00 | -0.4 [-5.0, +0.0] p=0.72 | +0.2 [+0.0, +0.5] p=0.78 |
|  | verifier accepted | drop needs_review rows (vs verifier published) | 259 | 98.8 / 99.2 / 99.0 | 80.3 / 80.6 / 80.5 | -0.0 [-0.3, +0.0] p=0.70 | -0.4 [-3.4, +0.0] p=0.70 | +0.2 [+0.0, +1.1] p=0.70 |
| Baseline single-agent | all claims | extract (harness: + identify) | 249 | 100.0 / 96.5 / 98.2 | 64.7 / 62.4 / 63.5 |  |  |  |
| Baseline one-shot | all claims | extract (harness: + identify) | 249 | 100.0 / 96.5 / 98.2 | 83.9 / 81.0 / 82.4 |  |  |  |

**Renaming steps** on matched accepted claims: method accuracy before → after the step (identify: the extractor's label → identify's name; review renames: the pipeline's name → the reviewer's). A placeholder ('Base', 'Baseline', 'Zero-shot') is wrong at every level, so renaming one to the real model counts as fixed.

| Run | Step | n | Renamed | Method (norm.) % | Method (comb.) % | Fixed / broken (norm.) | Fixed / broken (comb.) | Examples (before → after; gold) |
|---|---|---|---|---|---|---|---|---|
| Benchmark Monitor | identify | 257 | 164 | 50.6 → 65.4 | 79.8 → 89.1 | 41 / 3 | 27 / 3 | fixed `Zero-shot` → `Mistral-7B-Instruct-v0.2 + Zero-shot`; broken `Multiagent FT` → `Multiagent Fine-tuning` (gold `Multiagent FT`) |
| Benchmark Monitor | review renames | 1 | 1 | 0.0 → 0.0 | 0.0 → 100.0 | 0 / 0 | 1 / 0 |  |
| Harness | identify | 256 | 164 | 50.8 → 65.6 | 80.1 → 89.5 | 41 / 3 | 27 / 3 | fixed `Zero-shot` → `Mistral-7B-Instruct-v0.2 + Zero-shot`; broken `Multiagent FT` → `Multiagent Fine-tuning` (gold `Multiagent FT`) |

Gold transcribes the printed label, so a rename that expands an abbreviation ('Het. Swarms' → 'Heterogeneous Swarms') counts as broken until the alias table exists; check the examples before reading a drop as a regression.

**Verifier against gold**: every claim the verifier judged. *Bad* = matches no gold cell, or has a field wrong (all fields, combined). *Flagged* = refuted or needs_review by the verdict.

|  | Benchmark Monitor | Harness |
|---|---|---|
| Claims judged (extraneous / field wrong / correct) | 261 (3 / 50 / 208) | 261 (3 / 50 / 208) |
| Flag precision (flagged that are bad) | 100.0% (1/1) [20.7, 100.0] | 100.0% (1/1) [20.7, 100.0] |
| Flag recall (bad that are flagged) | 1.9% (1/53) [0.3, 9.9] | 1.9% (1/53) [0.3, 9.9] |
| Refute precision / recall | 100.0 / 1.9 | 100.0 / 1.9 |
| Flag rate: extraneous | 0.0% (0/3) [0.0, 56.2] | 0.0% (0/3) [0.0, 56.2] |
| Flag rate: matched, some field wrong | 2.0% (1/50) [0.4, 10.5] | 2.0% (1/50) [0.4, 10.5] |
| Flag rate: matched, all fields correct (false flag) | 0.0% (0/208) [0.0, 1.8] | 0.0% (0/208) [0.0, 1.8] |

Per error type: precision = gold agrees the field is wrong when the verifier names it (matched claims); recall = the verifier names it when gold says the field is wrong. `wrong_split` never refutes.

| Run | Error named | n | on extraneous | on correct claims | Gold field | Precision vs gold | Recall vs gold |
|---|---|---|---|---|---|---|---|
| Benchmark Monitor | wrong_subset | 1 | 0 | 0 | subset (lenient) | 0.0% (0/1) [0.0, 79.3] | – |
|  | wrong_method | 0 | – | – | method (combined) | – | 0.0% (0/28) [0.0, 12.1] |
|  | wrong_backbone | 0 | – | – | backbone (normalized) | – | 0.0% (0/22) [0.0, 14.9] |
|  | wrong_version | 0 | – | – | version | – | – |
| Harness | wrong_subset | 1 | 0 | 0 | subset (lenient) | 0.0% (0/1) [0.0, 79.3] | – |
|  | wrong_method | 0 | – | – | method (combined) | – | 0.0% (0/28) [0.0, 12.1] |
|  | wrong_backbone | 0 | – | – | backbone (normalized) | – | 0.0% (0/22) [0.0, 14.9] |
|  | wrong_version | 0 | – | – | version | – | – |

## 6. Review decisions (reviews.json)

Accepting a claim that matches a gold cell, or rejecting one that matches none, is correct. [Brackets]: Wilson 95% CI.

|  | Benchmark Monitor |
|---|---|
| Decisions | 15 |
| Correct | 100.0% (15/15) [79.6, 100.0] |
| ↳ non-official extras out of scope (decisions on unmatched non-official-protocol claims left out) | 100.0% (15/15) [79.6, 100.0] |
| Valid cells rejected | 0 |
| Extraneous claims accepted | 0 |
| Accepted valid cells with all fields correct | 86.7% (13/15) [62.1, 96.3] |
| Renames: method (comb.) before → after, fixed / broken | 1: 0.0 → 100.0, 1 / 0 |
| needs_review rows left for a human (before → after) | 1 → 0 |
| ↳ reviewer: agent | 100.0% (15/15) [79.6, 100.0] |
| ↳ queue: conflict | 100.0% (14/14) [78.5, 100.0] |
| ↳ queue: needs_review | 100.0% (1/1) [20.7, 100.0] |
| ↳ pipeline status: accepted | 100.0% (14/14) [78.5, 100.0] |
| ↳ pipeline status: needs_review | 100.0% (1/1) [20.7, 100.0] |

## 7. Cost and effort

Billed = what this run paid (a cached answer costs nothing again). *Est. uncached* prices each cached call at the mean cost of the uncached calls of the same stage and model; ≥ marks a lower bound (some cached calls had no uncached call to price them by). Per-output costs use est. uncached and accepted claims.

|  | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| Billed | $1.93 | $1.62 | $1.26 | $2.51 |
| Est. uncached | $1.93 | $1.62 | $1.26 | $2.51 |
| Pipeline or baseline calls (cached) | 27 (0) | 27 (0) | 68 (0) | 24 (0) |
| Pipeline or baseline tokens (prompt + completion, uncached) | 268,318 + 56,820 | 268,318 + 56,820 | 450,989 + 72,535 | 1,047,528 + 41,457 |
| Review step (bmon-agent) | $0.31 (40 calls) | – | – | – |
| $ per paper | $0.0743 | $0.0622 | $0.0484 | $0.0965 |
| $ per correct cell | $0.0075 | $0.0063 | $0.0051 | $0.0101 |
| $ per fully correct claim (all fields, comb.) | $0.0092 | $0.0078 | $0.0078 | $0.0120 |
| ↳ stage extract (billed, calls) | $0.89, 9 | $0.89, 9 | – | – |
| ↳ stage extract.coverage (billed, calls) | $0.10, 4 | $0.10, 4 | – | – |
| ↳ stage identify (billed, calls) | $0.25, 4 | $0.25, 4 | – | – |
| ↳ stage identify.full_paper (billed, calls) | $0.06, 1 | $0.06, 1 | – | – |
| ↳ stage verify (billed, calls) | $0.32, 9 | $0.32, 9 | – | – |
| ↳ stage single_agent (billed, calls) | – | – | $1.26, 68 | – |
| ↳ stage unattributed (billed, calls) | – | – | – | $2.51, 24 |
| Agent turns per paper (mean / median) | – | – | 2.8 / 2 | – |
| Agent search / read calls per paper | – | – | 1.6 / 1.6 | – |
| Share of the paper's lines read (mean / median) | – | – | 3.6% / 0.5% | – |
| Papers with no valid submission | – | – | 2 | – |
| Turns cut off at max_tokens | – | – | 0 | – |
| Spearman ρ, share read vs cell recall | – | – | ρ=-0.74, p=0.26, n=4 | – |
