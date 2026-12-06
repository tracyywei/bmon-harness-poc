# CharXiv evaluation

25 papers (14 keep), 326 gold cells. Accepted claims unless noted. [Brackets]: 95% CI, paper-level cluster bootstrap (B=10,000). Definitions: `evaluation/METRICS_SPEC.md`. Per-run detail: `<run>/summary.json` and CSVs.

|  | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| Kind | harness | harness | single_agent | one_shot |
| Claims | 463 | 463 | 320 | 335 |
| Accepted | 405 | 404 | 320 | 335 |
| Published (accepted + needs_review) | 405 | 405 | 320 | 335 |
| Not accepted | refuted 51, failed_checks 7 | refuted 51, failed_checks 7, needs_review 1 | – | – |
| Verifier | ran | ran | n/a | n/a |
| Review decisions (reviews.json) | agent:accept 17 | – | – | – |

## 1. Paper relevance

| Rule | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| ≥1 accepted claim (primary) | 25/25 (keep 14/14, drop 11/11) | 25/25 (keep 14/14, drop 11/11) | 25/25 (keep 14/14, drop 11/11) | 25/25 (keep 14/14, drop 11/11) |
| ≥1 claim | 24/25 (keep 14/14, drop 10/11); wrongly kept 2611.30096 | 24/25 (keep 14/14, drop 10/11); wrongly kept 2611.30096 | 25/25 (keep 14/14, drop 11/11) | 25/25 (keep 14/14, drop 11/11) |
| >=1 published claim | 25/25 (keep 14/14, drop 11/11) | 25/25 (keep 14/14, drop 11/11) | 25/25 (keep 14/14, drop 11/11) | 25/25 (keep 14/14, drop 11/11) |
| passed select (table mentions CharXiv) | 19/25 (keep 14/14, drop 5/11); wrongly kept 2611.01617, 2611.11371, 2611.18482, 2611.24422, 2611.25228, 2611.30096 | 19/25 (keep 14/14, drop 5/11); wrongly kept 2611.01617, 2611.11371, 2611.18482, 2611.24422, 2611.25228, 2611.30096 | – | – |
| reports_results=True (model's relevance call) | – | – | 25/25 (keep 14/14, drop 11/11) | 24/25 (keep 14/14, drop 10/11); wrongly kept 2611.30096 |

Primary rule, keep P / R / F1: Benchmark Monitor 100.0 / 100.0 / 100.0; Harness 100.0 / 100.0 / 100.0; Baseline single-agent 100.0 / 100.0 / 100.0; Baseline one-shot 100.0 / 100.0 / 100.0.

## 2. Extraction

**Detection**: P / R / F1 over gold cells. A TP is a matched claim with the level's field correct.

| Level | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot | ΔF1 Benchmark Monitor − Harness (paired) | ΔF1 Benchmark Monitor − Baseline single-agent (paired) | ΔF1 Benchmark Monitor − Baseline one-shot (paired) |
|---|---|---|---|---|---|---|---|
| Cell (score) | 79.8 / 99.1 / **88.4** [64.3, 99.7] | 79.7 / 98.8 / **88.2** [63.9, 99.5] | 88.8 / 87.1 / **87.9** [72.2, 100.0] | 84.8 / 87.1 / **85.9** [67.7, 100.0] | +0.2 [+0.0, +0.7], p=0.72 | +0.4 [-15.4, +15.2], p=0.97 | +2.4 [-9.3, +15.6], p=0.81 |
| + method (normalized) | 47.2 / 58.6 / **52.3** [33.2, 69.6] | 47.0 / 58.3 / **52.1** [32.9, 69.2] | 48.8 / 47.9 / **48.3** [27.8, 69.1] | 51.3 / 52.8 / **52.0** [32.7, 72.3] | +0.2 [+0.0, +0.9], p=0.72 | +4.0 [-10.1, +19.1], p=0.58 | +0.2 [-9.6, +9.6], p=0.95 |
| + method (combined) | 63.5 / 78.8 / **70.3** [45.4, 94.5] | 63.4 / 78.5 / **70.1** [45.2, 94.3] | 55.0 / 54.0 / **54.5** [33.6, 77.1] | 58.2 / 59.8 / **59.0** [38.8, 80.9] | +0.2 [+0.0, +0.8], p=0.72 | +15.8 [-6.1, +41.4], p=0.24 | +11.3 [-5.4, +31.4], p=0.32 |
| + backbone (normalized) | 55.8 / 69.3 / **61.8** [35.8, 86.4] | 55.9 / 69.3 / **61.9** [35.9, 86.6] | 56.9 / 55.8 / **56.3** [38.3, 74.5] | 55.8 / 57.4 / **56.6** [38.3, 76.3] | -0.1 [-0.4, +0.0], p=0.72 | +5.5 [-8.0, +20.2], p=0.54 | +5.3 [-5.9, +18.6], p=0.68 |
| + location (cell) | 75.1 / 93.3 / **83.2** [58.6, 98.4] | 75.0 / 92.9 / **83.0** [58.3, 98.2] | N/A | N/A | +0.2 [+0.0, +0.8], p=0.72 | – | – |
| + subset (strict) | 49.4 / 61.3 / **54.7** [21.2, 92.5] | 49.5 / 61.3 / **54.8** [21.3, 92.9] | 64.1 / 62.9 / **63.5** [28.2, 95.2] | 61.2 / 62.9 / **62.0** [27.4, 95.1] | -0.1 [-0.4, +0.0], p=0.72 | -8.7 [-14.3, -0.6], p=0.02 | -7.3 [-10.7, -0.6], p=0.02 |
| + subset (convention) | 79.8 / 99.1 / **88.4** [64.3, 99.7] | 79.7 / 98.8 / **88.2** [63.9, 99.5] | 86.9 / 85.3 / **86.1** [66.7, 100.0] | 83.0 / 85.3 / **84.1** [61.7, 100.0] | +0.2 [+0.0, +0.7], p=0.72 | +2.3 [-8.7, +15.7], p=0.80 | +4.3 [-3.7, +16.4], p=0.70 |
| All fields (strict) | 10.9 / 13.5 / **12.0** [4.1, 26.5] | 10.9 / 13.5 / **12.1** [4.1, 26.6] | 17.2 / 16.9 / **17.0** [4.0, 40.4] | 17.6 / 18.1 / **17.9** [4.8, 41.4] | -0.0 [-0.1, +0.0], p=0.72 | -5.0 [-18.5, +2.7], p=0.47 | -5.8 [-18.8, +0.7], p=0.15 |
| All fields (normalized) | 27.9 / 34.7 / **30.9** [13.7, 52.2] | 28.0 / 34.7 / **31.0** [13.7, 52.4] | 25.9 / 25.5 / **25.7** [11.0, 49.9] | 28.7 / 29.4 / **29.0** [13.1, 53.9] | -0.0 [-0.2, +0.0], p=0.72 | +5.2 [-8.1, +17.8], p=0.48 | +1.9 [-8.9, +10.8], p=0.79 |
| All fields (combined) | 42.7 / 53.1 / **47.3** [19.7, 79.6] | 42.8 / 53.1 / **47.4** [19.7, 79.8] | 30.0 / 29.4 / **29.7** [14.6, 54.5] | 33.1 / 34.0 / **33.6** [16.9, 58.9] | -0.1 [-0.3, +0.0], p=0.72 | +17.6 [-2.7, +42.1], p=0.15 | +13.7 [-2.9, +33.0], p=0.21 |

- Combined method matching credits identity tokens in the method and setting. A model named only in the backbone receives no method credit. Placeholder names also receive no method credit. All fields (combined) uses it in place of method (normalized).
- All claims (before verification), F1 cell / all fields (combined): Benchmark Monitor 82.4 / 44.4; Harness 82.4 / 44.4; Baseline single-agent 87.9 / 29.7; Baseline one-shot 85.9 / 33.6.
- Non-official extras out of scope (an accepted non-official-protocol claim that matches no gold cell ranks on a board of its own, which gold leaves out, so it is dropped instead of counted extraneous; recall is unchanged), P / R / F1 cell; all fields (combined): Benchmark Monitor 99.4 / 99.1 / 99.2 ; 53.2 / 53.1 / 53.1 (325 of 405 accepted); Harness 99.4 / 98.8 / 99.1 ; 53.4 / 53.1 / 53.2 (324 of 404 accepted); Baseline single-agent 100.0 / 87.1 / 93.1 ; 33.8 / 29.4 / 31.5 (284 of 320 accepted); Baseline one-shot 100.0 / 87.1 / 93.1 ; 39.1 / 34.0 / 36.4 (284 of 335 accepted).
- Macro-F1 cell / all fields (combined): Benchmark Monitor 93.2 / 54.1; Harness 92.2 / 54.9; Baseline single-agent 92.0 / 38.0; Baseline one-shot 91.6 / 44.3.
- Leave-one-paper-out F1 (cell): Benchmark Monitor 85.4–99.1 (influential: 2611.23769 +10.7); Harness 85.2–98.9 (influential: 2611.23769 +10.7); Baseline single-agent 83.7–93.0 (influential: 2611.23769 +5.1, 2611.24578 +5.1); Baseline one-shot 81.1–93.0 (influential: 2611.23769 +7.0).

**Field accuracy** (%) on matched accepted claims. Score is correct by construction (it is the matching key), so score errors show up as lost recall.

| Field | Benchmark Monitor (n=323) | Harness (n=322) | Baseline single-agent (n=284) | Baseline one-shot (n=284) |
|---|---|---|---|---|
| method (strict / normalized / combined) | 51.7 / 59.1 / 79.6 | 51.6 / 59.0 / 79.5 | 48.9 / 54.9 / 62.0 | 50.7 / 60.6 / 68.7 |
| backbone (strict / normalized) | 65.0 / 70.0 | 65.2 / 70.2 | 62.7 / 64.1 | 62.7 / 65.8 |
| location (table / cell) | 99.7 / 94.1 | 99.7 / 94.1 | 100.0 / – | 100.0 / – |
| subset (strict / convention) | 61.9 / 100.0 | 62.1 / 100.0 | 72.2 / 97.9 | 72.2 / 97.9 |
| joint (strict / normalized / combined) | 13.6 / 35.0 / 53.6 | 13.7 / 35.1 / 53.7 | 19.4 / 29.2 / 33.8 | 20.8 / 33.8 / 39.1 |
| *metric* (diagnostic) | 100.0 | 100.0 | 100.0 | 100.0 |
| *agent_type* (diagnostic) | 85.1 | 85.1 | 83.8 | 81.0 |
| *origin* (diagnostic) | 0.0 | 0.0 | 85.2 | 72.5 |
| *method (fuzzy>=0.8)* (diagnostic) | 79.6 | 79.5 | 59.9 | 65.1 |

**Field errors** on matched accepted claims (all pairs with categories: `<run>/matched_pairs.csv`).

| Field | Error | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot | Example (harness → gold) |
|---|---|---|---|---|---|---|
| method | split across method/setting (correct when combined) | 66 (20%) | 66 (20%) | 20 (7%) | 23 (8%) | `Qwen2.5-VL-3B-Instruct + GRPO` → `GRPO-3B` |
|  | different | 21 (7%) | 21 (7%) | 44 (15%) | 46 (16%) | `RL-Charts` → `Nemotron 3.5 Super VL - Trained` |
|  | model named only in backbone (method is the approach/setting alone) | 35 (11%) | 35 (11%) | 38 (13%) | 19 (7%) | `Retriever-Perceiver-Reasoner` → `Retriever–Perceiver–Reasoner (Vision-R1-7B)` |
|  | under-specified (harness ⊂ gold) | 10 (3%) | 10 (3%) | 20 (7%) | 23 (8%) | `Nemotron 3.5 Super` → `Nemotron 3.5 Super VL` |
|  | placeholder name in harness ('Base', 'Baseline', 'Zero-shot', ...) | – | – | 4 (1%) | – | `High (SFT+RL)` → `PRIOR - High, tool-on` |
|  | near-miss (similarity ≥0.8) | – | – | 1 (0%) | 1 (0%) | `BaseRSI - strength preset (1.0)` → `BaseRSI - strength preset (step 1.0)` |
|  | over-specified (gold ⊂ harness) | – | – | 1 (0%) | – | `GLM-4.6V-Flash-9B` → `GLM-4.6V-Flash` |
| backbone | different | 57 (18%) | 57 (18%) | 57 (20%) | 52 (18%) | `LLaVA-OV-1.5-8B` → `Qwen3-8B` |
|  | near-miss (similarity ≥0.8) | 21 (7%) | 21 (7%) | 21 (7%) | 21 (7%) | `Qwen2.5-VL-7B` → `Qwen2.5-7B` |
|  | over-specified (gold ⊂ harness) | 10 (3%) | 10 (3%) | 10 (4%) | 10 (4%) | `Phi-4-reasoning-vision-15B` → `Phi-4-Reasoning` |
|  | under-specified (harness ⊂ gold) | 8 (2%) | 8 (2%) | 6 (2%) | 8 (3%) | `Emu3-Chat-8B` → `Emu3-8B (pretrained from scratch)` |
|  | missing in harness | 1 (0%) | – | 8 (3%) | 6 (2%) | `None` → `Qwen3.6-35B-A3B` |
| subset | unlabeled 'CharXiv' (convention → Reasoning) | 123 (38%) | 122 (38%) | 73 (26%) | 73 (26%) | `None` → `Reasoning` |
|  | swapped (Reasoning → Descriptive) | – | – | 6 (2%) | 6 (2%) | `Descriptive` → `Reasoning` |
| location | table correct, cell offset inconsistent | 18 (6%) | 18 (6%) | – | – |  |
|  | wrong table | 1 (0%) | 1 (0%) | – | – |  |

**Accepted claims by claim attribute**: precision = share matching a gold cell; field accuracy on the matched ones (%).

| Run | Attribute | Value | n | Precision | Method (comb.) | Backbone (norm.) | All fields (comb.) |
|---|---|---|---|---|---|---|---|
| Benchmark Monitor | backbone source (identify) | knowledge | 17 | 100.0 | 100.0 | 5.9 | 5.9 |
|  | backbone source (identify) | none | 1 | 100.0 | 100.0 | 0.0 | 0.0 |
|  | backbone source (identify) | paper | 69 | 97.1 | 56.7 | 82.1 | 44.8 |
|  | backbone source (identify) | setup_section | 318 | 74.8 | 84.5 | 71.4 | 59.7 |
|  | aggregate cell | False | 404 | 80.0 | 79.6 | 70.0 | 53.6 |
|  | aggregate cell | True | 1 | 0.0 | – | – | – |
|  | official protocol | False | 121 | 33.9 | 82.9 | 80.5 | 75.6 |
|  | official protocol | True | 284 | 99.3 | 79.1 | 68.4 | 50.4 |
|  | multi-score cell (part > 0) | False | 385 | 79.0 | 78.3 | 72.4 | 54.9 |
|  | multi-score cell (part > 0) | True | 20 | 95.0 | 100.0 | 31.6 | 31.6 |
|  | under a row block | False | 145 | 68.3 | 77.8 | 72.7 | 53.5 |
|  | under a row block | True | 260 | 86.2 | 80.4 | 68.8 | 53.6 |
| Harness | backbone source (identify) | knowledge | 17 | 100.0 | 100.0 | 5.9 | 5.9 |
|  | backbone source (identify) | paper | 69 | 97.1 | 56.7 | 82.1 | 44.8 |
|  | backbone source (identify) | setup_section | 318 | 74.8 | 84.5 | 71.4 | 59.7 |
|  | aggregate cell | False | 403 | 79.9 | 79.5 | 70.2 | 53.7 |
|  | aggregate cell | True | 1 | 0.0 | – | – | – |
|  | official protocol | False | 121 | 33.9 | 82.9 | 80.5 | 75.6 |
|  | official protocol | True | 283 | 99.3 | 79.0 | 68.7 | 50.5 |
|  | multi-score cell (part > 0) | False | 384 | 78.9 | 78.2 | 72.6 | 55.1 |
|  | multi-score cell (part > 0) | True | 20 | 95.0 | 100.0 | 31.6 | 31.6 |
|  | under a row block | False | 144 | 68.1 | 77.6 | 73.5 | 54.1 |
|  | under a row block | True | 260 | 86.2 | 80.4 | 68.8 | 53.6 |
| Baseline single-agent | official protocol | False | 99 | 63.6 | 50.8 | 81.0 | 47.6 |
|  | official protocol | True | 221 | 100.0 | 65.2 | 59.3 | 29.9 |
| Baseline one-shot | official protocol | False | 110 | 53.6 | 49.2 | 79.7 | 45.8 |
|  | official protocol | True | 225 | 100.0 | 73.8 | 62.2 | 37.3 |

**Gold-cell fate** (all fields = normalized):

| Fate | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| accepted, all fields correct | 113 | 113 | 83 | 96 |
| accepted, some field wrong | 210 | 209 | 201 | 188 |
| extracted, needs_review | 0 | 1 | 0 | 0 |
| extracted, refuted | 2 | 2 | 0 | 0 |
| not extracted | 1 | 1 | 42 | 42 |

## 3. Leaderboard quality

The official leaderboards rebuilt from gold and from each run's accepted claims: one board per subset (convention) (gold's partitions), entries ranked by score with competition ranks. A system entry is correct when its claim matches a gold cell and the board fields are right; any other accepted official-protocol claim is an intruder on the board its own fields name. *True rank*: the gold entry is on the system's board at the rank it has on gold's, so a missing entry above it or an intruder above it both count against it. Identical entries (same paper, method, backbone and score: a row a paper repeats across tables) collapse to one. Gold has no protocol facet and transcribes some non-official cells (subsamples, a substitute judge), so a claim matching a gold cell stands for it whatever its protocol label; a non-official-protocol claim that matches none ranks on a board of its own and is not scored. Δ: paired difference Benchmark Monitor − run (cluster bootstrap over papers). Per board: `<run>/leaderboard_boards.csv`; per entry: `<run>/leaderboard_entries.csv`.

|  | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| Boards (gold) / without any system entry | 2 / 0 | 2 / 0 | 2 / 0 | 2 / 0 |
| Gold entries (gold cells) / accepted claims on official boards | 311 (326) / 325 | 311 (326) / 324 | 311 (326) / 278 | 311 (326) / 278 |
| Non-official-protocol claims: matching a gold cell (scored on its board) / not scored | 39 / 80 | 39 / 80 | 57 / 42 | 53 / 57 |
| Gold entries shown at their true rank | 89.4 [37.6, 100.0] | 40.5 [23.7, 99.5] | 26.4 [7.4, 100.0] | 26.4 [7.4, 100.0] |
| ↳ and correctly named (method ∧ backbone) | 47.6 [13.4, 76.2] | 26.4 [6.9, 69.2] | 9.3 [1.4, 43.4] | 9.6 [2.0, 46.8] |
| Gold top-5 entries in the system's top 5 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 60.0 [60.0, 100.0] | 60.0 [60.0, 100.0] |
| Gold entries on the right board (any rank) | 99.0 [98.2, 100.0] | 98.7 [97.4, 99.6] | 89.4 [74.8, 100.0] | 89.4 [74.8, 100.0] |
| Mean rank shift of the gold entries shown (places) | 0.10 | 0.60 | 18.97 | 18.97 |
| Boards whose leader is right (Wilson CI) | 100.0% (2/2) [34.2, 100.0] | 100.0% (2/2) [34.2, 100.0] | 100.0% (2/2) [34.2, 100.0] | 100.0% (2/2) [34.2, 100.0] |
| Boards led by an intruder | 0 | 0 | 0 | 0 |
| Entries on gold boards that are correct | 99.4% (308/310) [97.7, 99.8] | 99.4% (307/309) [97.7, 99.8] | 100.0% (278/278) [98.6, 100.0] | 100.0% (278/278) [98.6, 100.0] |
| ↳ intruders: no gold cell | 2 | 2 | 0 | 0 |
| Entries on boards gold does not have (boards) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |

Paired Δ, Benchmark Monitor − run:

| Metric | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|
| Gold entries shown at their true rank | +48.9 [-28.1, +63.2], p=0.91 | +63.0 [-51.7, +87.0], p=0.28 | +63.0 [-51.7, +87.0], p=0.28 |
| ↳ and correctly named (method ∧ backbone) | +21.2 [-2.3, +31.7], p=0.80 | +38.3 [-10.5, +66.9], p=0.17 | +37.9 [-12.7, +66.7], p=0.20 |
| Gold top-5 entries in the system's top 5 | +0.0 [+0.0, +0.0], p=1.00 | +40.0 [+0.0, +40.0], p=0.40 | +40.0 [+0.0, +40.0], p=0.40 |
| Gold entries on the right board (any rank) | +0.3 [+0.0, +1.5], p=0.72 | +9.6 [-0.9, +24.0], p=0.21 | +9.6 [-0.9, +24.0], p=0.21 |

## 4. Results by paper difficulty

Keep papers only (14). Features per paper: gold result cells and the printed tables they come from (how much there is to extract); `table` environments and source lines in the paper's LaTeX (how much paper it hides in). The difficulty index is the mean of a paper's percentile ranks on the four. Each feature splits the papers at its median (easier ≤ median < harder); P / R / F1 is pooled within each half. Cells: F1 cell / F1 all fields (combined). Per paper: `<run>/difficulty_by_paper.csv`.

| Feature | Half (papers) | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|---|
| difficulty index | easier (7), ≤ 0.469 | 69.2 / 52.3 | 69.2 / 52.3 | 83.5 / 58.7 | 78.1 / 58.4 |
|  | harder (7) | 98.9 / 44.6 | 98.7 / 44.7 | 90.2 / 15.0 | 90.2 / 20.1 |
| gold result cells | easier (8), ≤ 14 | 63.0 / 39.8 | 62.3 / 40.0 | 79.3 / 35.6 | 73.0 / 38.1 |
|  | harder (6) | 99.0 / 50.5 | 99.0 / 50.5 | 91.1 / 27.5 | 91.1 / 31.8 |
| result tables (gold) | easier (10), ≤ 1 | 74.0 / 47.4 | 73.6 / 47.6 | 86.5 / 44.4 | 81.9 / 47.0 |
|  | harder (4) | 98.8 / 47.3 | 98.8 / 47.3 | 88.9 / 19.5 | 88.9 / 23.7 |
| tables in the paper | easier (8), ≤ 9 | 99.6 / 60.1 | 99.6 / 60.1 | 100.0 / 54.7 | 100.0 / 59.8 |
|  | harder (6) | 83.1 / 41.4 | 82.9 / 41.4 | 81.1 / 15.5 | 78.2 / 19.2 |
| paper length (source lines) | easier (7), ≤ 1.47e+03 | 81.0 / 28.4 | 81.0 / 28.4 | 90.6 / 29.0 | 87.3 / 27.9 |
|  | harder (7) | 99.3 / 75.5 | 99.0 / 75.8 | 83.8 / 30.8 | 83.8 / 42.7 |

Paired ΔF1 by half of the difficulty index, Benchmark Monitor − run (cluster bootstrap over the half's papers):

| Half, level | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|
| easier half, cell | +0.0 [+0.0, +0.0], p=1.00 | -14.3 [-20.0, +0.0], p=0.19 | -8.9 [-11.9, +0.0], p=0.19 |
| easier half, all fields (combined) | +0.0 [+0.0, +0.0], p=1.00 | -6.4 [-13.3, +15.3], p=0.66 | -6.1 [-8.6, +1.3], p=0.67 |
| harder half, cell | +0.2 [+0.0, +1.2], p=0.67 | +8.8 [-1.4, +25.0], p=0.49 | +8.8 [-1.4, +25.0], p=0.49 |
| harder half, all fields (combined) | -0.1 [-0.7, +0.0], p=0.67 | +29.6 [+0.6, +59.8], p=0.04 | +24.5 [-0.1, +48.6], p=0.06 |

Spearman ρ of the feature with per-paper F1 (cell / all fields); negative = the run does worse on harder papers. n = 14 papers, so read the sign, not the p-value (in summary.json).

| Feature | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| difficulty index | +0.07 / -0.01 | +0.03 / -0.01 | -0.31 / -0.19 | -0.31 / -0.19 |
| gold result cells | -0.11 / +0.09 | +0.19 / +0.09 | -0.14 / +0.02 | -0.14 / -0.00 |
| result tables (gold) | -0.17 / -0.14 | -0.02 / -0.14 | -0.47 / -0.16 | -0.47 / -0.22 |
| tables in the paper | -0.19 / -0.08 | -0.25 / -0.08 | -0.58 / -0.28 | -0.58 / -0.30 |
| paper length (source lines) | +0.27 / +0.00 | -0.03 / +0.00 | -0.07 / -0.16 | -0.07 / -0.04 |

Per paper, hardest first (F1 cell / all fields):

| Paper | gold result cells | result tables (gold) | tables in the paper | paper length (source lines) | difficulty index | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|---|---|---|---|---|
| 2611.24578 | 80 | 4 | 34 | 1854 | 0.91 | 98.8 / 93.8 | 98.8 / 93.8 | 65.5 / 26.9 | 65.5 / 42.0 |
| 2611.33648 | 25 | 6 | 18 | 1229 | 0.79 | 100.0 / 28.0 | 100.0 / 28.0 | 98.0 / 0.0 | 98.0 / 0.0 |
| 2611.22837 | 84 | 2 | 12 | 1135 | 0.72 | 98.2 / 9.5 | 98.2 / 9.5 | 100.0 / 11.9 | 100.0 / 11.9 |
| 2611.34397 | 10 | 1 | 17 | 1953 | 0.62 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 20.0 | 100.0 / 20.0 |
| 2611.12426 | 18 | 1 | 9 | 1967 | 0.62 | 100.0 / 11.1 | 100.0 / 11.1 | 100.0 / 0.0 | 100.0 / 11.1 |
| 2611.02026 | 4 | 1 | 11 | 2168 | 0.54 | 100.0 / 75.0 | 85.7 / 85.7 | 100.0 / 100.0 | 100.0 / 100.0 |
| 2611.25989 | 14 | 1 | 7 | 1706 | 0.47 | 100.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 |
| 2611.32463 | 14 | 1 | 8 | 1486 | 0.46 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| 2610.41629 | 28 | 1 | 9 | 727 | 0.46 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| 2611.30662 | 22 | 2 | 4 | 1079 | 0.46 | 100.0 / 45.5 | 100.0 / 45.5 | 100.0 / 50.0 | 100.0 / 45.5 |
| 2611.23769 | 6 | 1 | 11 | 1461 | 0.45 | 13.2 / 0.0 | 13.2 / 0.0 | 25.0 / 0.0 | 19.0 / 0.0 |
| 2611.26409 | 7 | 1 | 7 | 1578 | 0.39 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 42.9 | 100.0 / 100.0 |
| 2611.22161 | 4 | 1 | 9 | 1147 | 0.34 | 100.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 |
| 2611.27365 | 10 | 1 | 5 | 945 | 0.27 | 94.7 / 94.7 | 94.7 / 94.7 | 100.0 / 80.0 | 100.0 / 90.0 |

## 5. Pipeline stages

What each step changes, on the run's own claims: detection after each step, and the paired difference to the system it is compared with (cluster bootstrap over papers). `passed checks` is what would be ranked with no verifier, so its row against `verifier published` is the verifier ablation, for free. Steps that change nothing are left out.

| Run | System | Step | n | Cell P / R / F1 | All fields (comb.) P / R / F1 | ΔP cell | ΔR cell | ΔF1 all fields (comb.) |
|---|---|---|---|---|---|---|---|---|
| Benchmark Monitor | all claims | extract (harness: + identify) | 463 | 70.2 / 99.7 / 82.4 | 37.8 / 53.7 / 44.4 |  |  |  |
|  | passed checks | rule checks (vs all claims) | 456 | 71.3 / 99.7 / 83.1 | 38.4 / 53.7 / 44.8 | +1.1 [+0.0, +3.1] p=0.24 | +0.0 [+0.0, +0.0] p=1.00 | +0.4 [+0.0, +1.1] p=0.24 |
|  | verifier published | verifier (ablation: off → on) (vs passed checks) | 405 | 79.8 / 99.1 / 88.4 | 42.7 / 53.1 / 47.3 | +8.5 [-0.0, +11.7] p=0.25 | -0.6 [-1.5, +0.0] p=0.25 | +2.6 [-0.8, +6.9] p=0.65 |
|  | verifier accepted | drop needs_review rows (vs verifier published) | 404 | 79.7 / 98.8 / 88.2 | 42.8 / 53.1 / 47.4 | -0.1 [-0.3, +0.0] p=0.77 | -0.3 [-1.4, +0.0] p=0.72 | +0.1 [+0.0, +0.3] p=0.72 |
|  | published claims | review (published rows) (vs verifier published) | 405 | 79.8 / 99.1 / 88.4 | 42.7 / 53.1 / 47.3 | +0.0 [+0.0, +0.0] p=1.00 | +0.0 [+0.0, +0.0] p=1.00 | +0.0 [+0.0, +0.0] p=1.00 |
|  | accepted claims | review (accepted rows) (vs verifier accepted) | 405 | 79.8 / 99.1 / 88.4 | 42.7 / 53.1 / 47.3 | +0.1 [+0.0, +0.3] p=0.77 | +0.3 [+0.0, +1.4] p=0.72 | -0.1 [-0.3, +0.0] p=0.72 |
| Harness | all claims | extract (harness: + identify) | 463 | 70.2 / 99.7 / 82.4 | 37.8 / 53.7 / 44.4 |  |  |  |
|  | passed checks | rule checks (vs all claims) | 456 | 71.3 / 99.7 / 83.1 | 38.4 / 53.7 / 44.8 | +1.1 [+0.0, +3.1] p=0.24 | +0.0 [+0.0, +0.0] p=1.00 | +0.4 [+0.0, +1.1] p=0.24 |
|  | verifier published | verifier (ablation: off → on) (vs passed checks) | 405 | 79.8 / 99.1 / 88.4 | 42.7 / 53.1 / 47.3 | +8.5 [-0.0, +11.7] p=0.25 | -0.6 [-1.5, +0.0] p=0.25 | +2.6 [-0.8, +6.9] p=0.65 |
|  | verifier accepted | drop needs_review rows (vs verifier published) | 404 | 79.7 / 98.8 / 88.2 | 42.8 / 53.1 / 47.4 | -0.1 [-0.3, +0.0] p=0.77 | -0.3 [-1.4, +0.0] p=0.72 | +0.1 [+0.0, +0.3] p=0.72 |
| Baseline single-agent | all claims | extract (harness: + identify) | 320 | 88.8 / 87.1 / 87.9 | 30.0 / 29.4 / 29.7 |  |  |  |
| Baseline one-shot | all claims | extract (harness: + identify) | 335 | 84.8 / 87.1 / 85.9 | 33.1 / 34.0 / 33.6 |  |  |  |

**Renaming steps** on matched accepted claims: method accuracy before → after the step (identify: the extractor's label → identify's name; review renames: the pipeline's name → the reviewer's). A placeholder ('Base', 'Baseline', 'Zero-shot') is wrong at every level, so renaming one to the real model counts as fixed.

| Run | Step | n | Renamed | Method (norm.) % | Method (comb.) % | Fixed / broken (norm.) | Fixed / broken (comb.) | Examples (before → after; gold) |
|---|---|---|---|---|---|---|---|---|
| Benchmark Monitor | identify | 323 | 62 | 53.3 → 58.8 | 76.8 → 79.3 | 28 / 10 | 14 / 6 | fixed `Base model + ReconSpatial spatial SFT 10k` → `Qwen3.6-35B-A3B + SFT 10k`; broken `GRPO-3B` → `Qwen2.5-VL-3B-Instruct + GRPO` (gold `GRPO-3B`); broken `DAPO-3B` → `Qwen2.5-VL-3B-Instruct + DAPO` (gold `DAPO-3B`) |
| Benchmark Monitor | review renames | 1 | 1 | 0.0 → 100.0 | 0.0 → 100.0 | 1 / 0 | 1 / 0 | fixed `Base model (before ReconSpatial spatial fine-tuning)` → `Qwen3.6-35B-A3B` |
| Harness | identify | 322 | 62 | 53.4 → 59.0 | 77.0 → 79.5 | 28 / 10 | 14 / 6 | fixed `Base model + ReconSpatial spatial SFT 10k` → `Qwen3.6-35B-A3B + SFT 10k`; broken `GRPO-3B` → `Qwen2.5-VL-3B-Instruct + GRPO` (gold `GRPO-3B`); broken `DAPO-3B` → `Qwen2.5-VL-3B-Instruct + DAPO` (gold `DAPO-3B`) |

Gold transcribes the printed label, so a rename that expands an abbreviation ('Het. Swarms' → 'Heterogeneous Swarms') counts as broken until the alias table exists; check the examples before reading a drop as a regression.

**Verifier against gold**: every claim the verifier judged. *Bad* = matches no gold cell, or has a field wrong (all fields, combined). *Flagged* = refuted or needs_review by the verdict.

|  | Benchmark Monitor | Harness |
|---|---|---|
| Claims judged (extraneous / field wrong / correct) | 456 (131 / 150 / 175) | 456 (131 / 150 / 175) |
| Flag precision (flagged that are bad) | 96.1% (49/51) [86.8, 98.9] | 96.1% (49/51) [86.8, 98.9] |
| Flag recall (bad that are flagged) | 17.4% (49/281) [13.4, 22.3] | 17.4% (49/281) [13.4, 22.3] |
| Refute precision / recall | 96.1 / 17.4 | 96.1 / 17.4 |
| Flag rate: extraneous | 36.6% (48/131) [28.9, 45.2] | 36.6% (48/131) [28.9, 45.2] |
| Flag rate: matched, some field wrong | 0.7% (1/150) [0.1, 3.7] | 0.7% (1/150) [0.1, 3.7] |
| Flag rate: matched, all fields correct (false flag) | 1.1% (2/175) [0.3, 4.1] | 1.1% (2/175) [0.3, 4.1] |

Per error type: precision = gold agrees the field is wrong when the verifier names it (matched claims); recall = the verifier names it when gold says the field is wrong. `wrong_split` never refutes.

| Run | Error named | n | on extraneous | on correct claims | Gold field | Precision vs gold | Recall vs gold |
|---|---|---|---|---|---|---|---|
| Benchmark Monitor | wrong_benchmark | 1 | 0 | 0 | – | – | – |
|  | wrong_method | 1 | 0 | 1 | method (combined) | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/68) [0.0, 5.3] |
|  | wrong_setting | 12 | 12 | 0 | – | – | – |
|  | wrong_split | 38 | 0 | 38 | – | – | – |
|  | wrong_subset | 38 | 36 | 1 | subset (convention) | 0.0% (0/2) [0.0, 65.8] | – |
|  | wrong_backbone | 0 | – | – | backbone (normalized) | – | 0.0% (0/97) [0.0, 3.8] |
| Harness | wrong_benchmark | 1 | 0 | 0 | – | – | – |
|  | wrong_method | 1 | 0 | 1 | method (combined) | 0.0% (0/1) [0.0, 79.3] | 0.0% (0/68) [0.0, 5.3] |
|  | wrong_setting | 12 | 12 | 0 | – | – | – |
|  | wrong_split | 38 | 0 | 38 | – | – | – |
|  | wrong_subset | 38 | 36 | 1 | subset (convention) | 0.0% (0/2) [0.0, 65.8] | – |
|  | wrong_backbone | 0 | – | – | backbone (normalized) | – | 0.0% (0/97) [0.0, 3.8] |

**Rule checks against gold**: claims each check failed that were extraneous (right call) or matched a gold cell (valid cell lost). A claim can fail several checks.

| Run | Check | Failed | Extraneous | Valid cells lost |
|---|---|---|---|---|
| Benchmark Monitor | column_not_benchmark | 4 | 4 | 0 |
| Benchmark Monitor | unofficial_metric | 3 | 3 | 0 |
| Harness | column_not_benchmark | 4 | 4 | 0 |
| Harness | unofficial_metric | 3 | 3 | 0 |

## 6. Review decisions (reviews.json)

Accepting a claim that matches a gold cell, or rejecting one that matches none, is correct. [Brackets]: Wilson 95% CI.

|  | Benchmark Monitor |
|---|---|
| Decisions | 17 |
| Correct | 100.0% (17/17) [81.6, 100.0] |
| ↳ non-official extras out of scope (decisions on unmatched non-official-protocol claims left out) | 100.0% (17/17) [81.6, 100.0] |
| Valid cells rejected | 0 |
| Extraneous claims accepted | 0 |
| Accepted valid cells with all fields correct | 23.5% (4/17) [9.6, 47.3] |
| Renames: method (comb.) before → after, fixed / broken | 1: 0.0 → 100.0, 1 / 0 |
| needs_review rows left for a human (before → after) | 1 → 0 |
| ↳ reviewer: agent | 100.0% (17/17) [81.6, 100.0] |
| ↳ queue: conflict | 100.0% (16/16) [80.6, 100.0] |
| ↳ queue: needs_review | 100.0% (1/1) [20.7, 100.0] |
| ↳ pipeline status: accepted | 100.0% (16/16) [80.6, 100.0] |
| ↳ pipeline status: needs_review | 100.0% (1/1) [20.7, 100.0] |

## 7. Cost and effort

Billed = what this run paid (a cached answer costs nothing again). *Est. uncached* prices each cached call at the mean cost of the uncached calls of the same stage and model; ≥ marks a lower bound (some cached calls had no uncached call to price them by). Per-output costs use est. uncached and accepted claims.

|  | Benchmark Monitor | Harness | Baseline single-agent | Baseline one-shot |
|---|---|---|---|---|
| Billed | $4.82 | $4.45 | $1.32 | $3.48 |
| Est. uncached | $4.82 | $4.45 | $1.49 | $3.48 |
| Pipeline or baseline calls (cached) | 84 (0) | 84 (0) | 99 (11) | 25 (0) |
| Pipeline or baseline tokens (prompt + completion, uncached) | 882,656 + 146,956 | 882,656 + 146,956 | 657,425 + 69,029 | 1,449,783 + 58,028 |
| Review step (bmon-agent) | $0.37 (38 calls) | – | – | – |
| $ per paper | $0.1929 | $0.1780 | $0.0594 | $0.1392 |
| $ per correct cell | $0.0149 | $0.0138 | $0.0052 | $0.0123 |
| $ per fully correct claim (all fields, comb.) | $0.0279 | $0.0257 | $0.0155 | $0.0313 |
| ↳ stage extract (billed, calls) | $2.26, 25 | $2.26, 25 | – | – |
| ↳ stage extract.coverage (billed, calls) | $0.18, 6 | $0.18, 6 | – | – |
| ↳ stage identify (billed, calls) | $1.13, 19 | $1.13, 19 | – | – |
| ↳ stage identify.full_paper (billed, calls) | $0.10, 1 | $0.10, 1 | – | – |
| ↳ stage verify (billed, calls) | $0.77, 33 | $0.77, 33 | – | – |
| ↳ stage single_agent (billed, calls) | – | – | $1.32, 99 | – |
| ↳ stage unattributed (billed, calls) | – | – | – | $3.48, 25 |
| Agent turns per paper (mean / median) | – | – | 4.0 / 4 | – |
| Agent search / read calls per paper | – | – | 1.8 / 1.7 | – |
| Share of the paper's lines read (mean / median) | – | – | 7.6% / 5.7% | – |
| Papers with no valid submission | – | – | 0 | – |
| Turns cut off at max_tokens | – | – | 0 | – |
| Spearman ρ, share read vs cell recall | – | – | ρ=-0.55, p=0.04, n=14 | – |
