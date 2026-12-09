# CulturalBench evaluation

26 papers (4 keep), 258 gold cells. Accepted claims unless noted. [Brackets]: 95% CI, paper-level cluster bootstrap (B=10,000). Definitions: `evaluation/METRICS_SPEC.md`. Per-run detail: `<run>/summary.json` and CSVs.

|  | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| Kind | one_shot | harness | harness |
| Claims | 249 | 112 | 297 |
| Accepted | 249 | 112 | 297 |
| Published (accepted + needs_review) | 249 | 112 | 297 |
| Not accepted | – | – | – |
| Verifier | n/a | ran | ran |
| Review decisions (reviews.json) | – | – | – |

## 1. Paper relevance

| Rule | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| ≥1 accepted claim (primary) | 26/26 (keep 4/4, drop 22/22) | 5/26 (keep 3/4, drop 2/22); wrongly kept 2508.07069, 2510.11178, 2510.14014, 2511.05681, 2511.21322, 2601.15337, 2601.21257, 2602.01161, 2603.12117, 2604.13069, 2605.19190, 2605.25360, 2606.07877, 2607.08034, 2607.19243, 2609.06831, 2609.16006, 2609.25298, 2609.28990, 2610.02622; wrongly dropped 2610.17456 | 25/26 (keep 4/4, drop 21/22); wrongly kept 2602.01161 |
| ≥1 claim | 26/26 (keep 4/4, drop 22/22) | 5/26 (keep 3/4, drop 2/22); wrongly kept 2508.07069, 2510.11178, 2510.14014, 2511.05681, 2511.21322, 2601.15337, 2601.21257, 2602.01161, 2603.12117, 2604.13069, 2605.19190, 2605.25360, 2606.07877, 2607.08034, 2607.19243, 2609.06831, 2609.16006, 2609.25298, 2609.28990, 2610.02622; wrongly dropped 2610.17456 | 25/26 (keep 4/4, drop 21/22); wrongly kept 2602.01161 |
| >=1 published claim | 26/26 (keep 4/4, drop 22/22) | 5/26 (keep 3/4, drop 2/22); wrongly kept 2508.07069, 2510.11178, 2510.14014, 2511.05681, 2511.21322, 2601.15337, 2601.21257, 2602.01161, 2603.12117, 2604.13069, 2605.19190, 2605.25360, 2606.07877, 2607.08034, 2607.19243, 2609.06831, 2609.16006, 2609.25298, 2609.28990, 2610.02622; wrongly dropped 2610.17456 | 25/26 (keep 4/4, drop 21/22); wrongly kept 2602.01161 |
| reports_results=True (model's relevance call) | 26/26 (keep 4/4, drop 22/22) | – | – |

Primary rule, keep P / R / F1: Baseline one-shot 100.0 / 100.0 / 100.0; emnlp 13.0 / 75.0 / 22.2; emnlp_adapted 80.0 / 100.0 / 88.9.

## 2. Extraction

**Detection**: P / R / F1 over gold cells. A TP is a matched claim with the level's field correct.

| Level | Baseline one-shot | emnlp | emnlp_adapted | ΔF1 Baseline one-shot − emnlp (paired) | ΔF1 Baseline one-shot − emnlp_adapted (paired) |
|---|---|---|---|---|---|
| Cell (score) | 100.0 / 96.5 / **98.2** [90.6, 100.0] | 13.4 / 5.8 / **8.1** [0.0, 11.0] | 83.8 / 96.5 / **89.7** [45.5, 100.0] | +90.1 [+83.6, +94.5], p=0.00 | +8.5 [+0.0, +54.5], p=0.71 |
| + method (normalized) | 79.1 / 76.4 / **77.7** [62.5, 82.2] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 65.3 / 75.2 / **69.9** [0.0, 92.9] | +77.7 [+62.5, +82.2], p=0.00 | +7.8 [-26.4, +69.1], p=0.48 |
| + method (combined) | 92.0 / 88.8 / **90.3** [80.0, 100.0] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 72.1 / 82.9 / **77.1** [38.8, 92.9] | +90.3 [+80.0, +100.0], p=0.00 | +13.2 [-4.9, +48.9], p=0.16 |
| + backbone (normalized) | 92.0 / 88.8 / **90.3** [0.0, 100.0] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 9.8 / 11.2 / **10.5** [0.0, 63.4] | +90.3 [+0.0, +100.0], p=0.06 | +79.9 [+0.0, +100.0], p=0.11 |
| + location (table) | 100.0 / 96.5 / **98.2** [90.6, 100.0] | 11.6 / 5.0 / **7.0** [0.0, 10.7] | 61.6 / 70.9 / **65.9** [35.9, 92.9] | +91.2 [+83.6, +94.9], p=0.00 | +32.3 [+0.0, +59.6], p=0.07 |
| + version | 100.0 / 96.5 / **98.2** [90.6, 100.0] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 74.1 / 85.3 / **79.3** [0.0, 100.0] | +98.2 [+90.6, +100.0], p=0.00 | +18.9 [+0.0, +90.6], p=0.24 |
| + subset (strict) | 98.4 / 95.0 / **96.6** [80.0, 100.0] | 0.9 / 0.4 / **0.5** [0.0, 2.2] | 77.8 / 89.5 / **83.2** [45.5, 96.3] | +96.1 [+80.0, +100.0], p=0.00 | +13.4 [-8.4, +47.0], p=0.25 |
| + subset (lenient) | 98.4 / 95.0 / **96.6** [80.0, 100.0] | 4.5 / 1.9 / **2.7** [0.0, 3.7] | 77.8 / 89.5 / **83.2** [45.5, 96.3] | +93.9 [+80.0, +96.7], p=0.00 | +13.4 [-8.4, +47.0], p=0.25 |
| All fields (strict) | 30.9 / 29.8 / **30.4** [0.0, 62.5] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | +30.4 [+0.0, +62.5], p=0.06 | +30.4 [+0.0, +62.5], p=0.06 |
| All fields (normalized) | 73.1 / 70.5 / **71.8** [0.0, 82.2] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | +71.8 [+0.0, +82.2], p=0.06 | +71.8 [+0.0, +82.2], p=0.06 |
| All fields (combined) | 83.9 / 81.0 / **82.4** [0.0, 92.5] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | +82.4 [+0.0, +92.5], p=0.06 | +82.4 [+0.0, +92.5], p=0.06 |

- Combined method matching credits identity tokens in the method and setting. A model named only in the backbone receives no method credit. Placeholder names also receive no method credit. All fields (combined) uses it in place of method (normalized).
- All claims (before verification), F1 cell / all fields (combined): Baseline one-shot 98.2 / 82.4; emnlp 8.1 / 0.0; emnlp_adapted 89.7 / 0.0.
- Non-official extras out of scope (an accepted non-official-protocol claim that matches no gold cell ranks on a board of its own, which gold leaves out, so it is dropped instead of counted extraneous; recall is unchanged), P / R / F1 cell; all fields (combined): Baseline one-shot 100.0 / 96.5 / 98.2 ; 83.9 / 81.0 / 82.4 (249 of 249 accepted); emnlp 13.4 / 5.8 / 8.1 ; 0.0 / 0.0 / 0.0 (112 of 112 accepted); emnlp_adapted 83.8 / 96.5 / 89.7 ; 0.0 / 0.0 / 0.0 (297 of 297 accepted).
- Macro-F1 cell / all fields (combined): Baseline one-shot 96.3 / 63.4; emnlp 11.8 / 0.0; emnlp_adapted 96.3 / 0.0.
- Leave-one-paper-out F1 (cell): Baseline one-shot 94.3–99.3; emnlp 6.4–8.8; emnlp_adapted 72.5–98.2 (influential: 2510.19733 -17.3, 2602.01161 +8.5).

**Field accuracy** (%) on matched accepted claims. Score is correct by construction (it is the matching key), so score errors show up as lost recall.

| Field | Baseline one-shot (n=249) | emnlp (n=15) | emnlp_adapted (n=249) |
|---|---|---|---|
| method (strict / normalized / combined) | 30.9 / 79.1 / 92.0 | 0.0 / 0.0 / 0.0 | 71.1 / 77.9 / 85.9 |
| backbone (strict / normalized) | 92.0 / 92.0 | 0.0 / 0.0 | 11.6 / 11.6 |
| location (table / cell) | 100.0 / – | 86.7 / – | 73.5 / – |
| version | 100.0 | 0.0 | 88.4 |
| subset (strict / lenient) | 98.4 / 98.4 | 6.7 / 33.3 | 92.8 / 92.8 |
| joint (strict / normalized / combined) | 30.9 / 73.1 / 83.9 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| *metric* (diagnostic) | 92.0 | 20.0 | 100.0 |
| *agent_type* (diagnostic) | 81.1 | 0.0 | 0.0 |
| *origin* (diagnostic) | – | – | – |
| *method (fuzzy>=0.8)* (diagnostic) | 45.0 | 0.0 | 82.7 |

**Field errors** on matched accepted claims (all pairs with categories: `<run>/matched_pairs.csv`).

| Field | Error | Baseline one-shot | emnlp | emnlp_adapted | Example (harness → gold) |
|---|---|---|---|---|---|
| method | split across method/setting (correct when combined) | 32 (13%) | – | 20 (8%) | `Culture-specific LoRA` → `Culture-specific` |
|  | placeholder name in harness ('Base', 'Baseline', 'Zero-shot', ...) | 4 (2%) | – | 26 (10%) | `Base` → `Qwen 3.6 27B` |
|  | missing in harness | – | 15 (100%) | – | `None` → `T2L` |
|  | different | 10 (4%) | – | 2 (1%) | `Mistral-7B-Instruct-v0.2 + Prepending culture desc.` → `Prepending culture descriptions` |
|  | under-specified (harness ⊂ gold) | 6 (2%) | – | – | `T2L` → `Text2LoRA` |
|  | near-miss (similarity ≥0.8) | – | – | 5 (2%) | `Prepending culture desc.` → `Prepending culture descriptions` |
|  | over-specified (gold ⊂ harness) | – | – | 2 (1%) | `C-RL (ours) (LLM-Blender)` → `C-RL (ours)` |
| backbone | missing in harness | – | 15 (100%) | 200 (80%) | `None` → `Mistral-7B-Instruct-v0.2` |
|  | different | 20 (8%) | – | 20 (8%) | `Apertus 8B` → `8B multilingual LLM` |
| version | swapped (hard → culturalbench) | – | 1 (7%) | 29 (12%) | `CulturalBench` → `CulturalBench-Hard` |
|  | swapped (easy → 10 benchmarks (arcc, arce, bq, hs, oqa, piqa, wg, gsm8k, he, mbpp) with sni training) | – | 1 (7%) | – | `10 benchmarks (ArcC, ArcE, BQ, HS, OQA, PIQA, WG, GSM8K, HE, MBPP) with SNI training` → `CulturalBench-Easy` |
|  | swapped (easy → (seen countries)) | – | 1 (7%) | – | `CulturalBench (seen countries)` → `CulturalBench-Easy` |
|  | swapped (hard → (seen countries)) | – | 1 (7%) | – | `CulturalBench (seen countries)` → `CulturalBench-Hard` |
|  | swapped (easy → (unseen countries)) | – | 1 (7%) | – | `CulturalBench (unseen countries)` → `CulturalBench-Easy` |
|  | swapped (hard → (unseen countries)) | – | 1 (7%) | – | `CulturalBench (unseen countries)` → `CulturalBench-Hard` |
|  | swapped (easy → (all countries)) | – | 1 (7%) | – | `CulturalBench (all countries)` → `CulturalBench-Easy` |
|  | swapped (hard → (all countries)) | – | 1 (7%) | – | `CulturalBench (all countries)` → `CulturalBench-Hard` |
|  | swapped (easy → (regions)) | – | 1 (7%) | – | `CulturalBench (regions)` → `CulturalBench-Easy` |
|  | swapped (hard → (regions)) | – | 1 (7%) | – | `CulturalBench (regions)` → `CulturalBench-Hard` |
|  | swapped (hard → ifeval) | – | 1 (7%) | – | `IFEval` → `CulturalBench-Hard` |
|  | swapped (hard → truthfulqa) | – | 1 (7%) | – | `TruthfulQA` → `CulturalBench-Hard` |
|  | swapped (easy → average over gmmluc, includec, arc, marc, hs, mhs, xnli, obqa, xwg (1b model, 100b tokens, english + top 20 languages)) | – | 1 (7%) | – | `Average over GMMLUc, INCLUDEc, ARC, mARC, HS, mHS, XNLI, OBQA, XWG (1B model, 100B tokens, English + Top 20 languages)` → `CulturalBench-Easy` |
|  | swapped (easy → include (chinese, japanese, french, portuguese average; 1b model, 30b tokens)) | – | 1 (7%) | – | `INCLUDE (Chinese, Japanese, French, Portuguese average; 1B model, 30B tokens)` → `CulturalBench-Easy` |
|  | swapped (easy → easy (8b model, avg. all subsets)) | – | 1 (7%) | – | `CulturalBench-Easy (8B model, avg. all subsets)` → `CulturalBench-Easy` |
| subset | harness names a partition, gold overall | 4 (2%) | 6 (40%) | 18 (7%) | `Avg. (All Subsets)` → `Overall` |
|  | different partition | – | 4 (27%) | – | `10 benchmarks (ArcC, ArcE, BQ, HS, OQA, PIQA, WG, GSM8K, HE, MBPP) with SNI training` → `Overall` |
| location | wrong table | – | 2 (13%) | 66 (27%) |  |

**Gold-cell fate** (all fields = normalized):

| Fate | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| accepted, all fields correct | 182 | 0 | 0 |
| accepted, some field wrong | 67 | 15 | 249 |
| not extracted | 9 | 214 | 9 |
| not extracted (paper has 0 claims) | 0 | 29 | 0 |

## 3. Leaderboard quality

The official leaderboards rebuilt from gold and from each run's accepted claims: one board per version × subset (lenient) (gold's partitions), entries ranked by score with competition ranks. A system entry is correct when its claim matches a gold cell and the board fields are right; any other accepted official-protocol claim is an intruder on the board its own fields name. *True rank*: the gold entry is on the system's board at the rank it has on gold's, so a missing entry above it or an intruder above it both count against it. Identical entries (same paper, method, backbone and score: a row a paper repeats across tables) collapse to one. Gold has no protocol facet and transcribes some non-official cells (subsamples, a substitute judge), so a claim matching a gold cell stands for it whatever its protocol label; a non-official-protocol claim that matches none ranks on a board of its own and is not scored. Δ: paired difference Baseline one-shot − run (cluster bootstrap over papers). Per board: `<run>/leaderboard_boards.csv`; per entry: `<run>/leaderboard_entries.csv`.

|  | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| Boards (gold) / without any system entry | 24 / 0 | 24 / 24 | 24 / 0 |
| Gold entries (gold cells) / accepted claims on official boards | 246 (258) / 249 | 246 (258) / 112 | 246 (258) / 297 |
| Non-official-protocol claims: matching a gold cell (scored on its board) / not scored | 0 / 0 | 0 / 0 | 0 / 0 |
| Gold entries shown at their true rank | 67.9 [41.9, 100.0] | 0.0 [0.0, 0.0] | 60.2 [0.0, 100.0] |
| ↳ and correctly named (method ∧ backbone) | 57.7 [0.0, 92.4] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Gold top-5 entries in the system's top 5 | 95.7 [82.4, 100.0] | 0.0 [0.0, 0.0] | 94.8 [0.0, 100.0] |
| Gold entries on the right board (any rank) | 97.6 [80.0, 100.0] | 0.0 [0.0, 0.0] | 80.1 [0.0, 100.0] |
| Mean rank shift of the gold entries shown (places) | 8.61 | – | 2.06 |
| Boards whose leader is right (Wilson CI) | 95.8% (23/24) [79.8, 99.3] | 0.0% (0/24) [0.0, 13.8] | 91.7% (22/24) [74.2, 97.7] |
| Boards led by an intruder | 0 | 0 | 0 |
| Entries on gold boards that are correct | 100.0% (240/240) [98.4, 100.0] | – | 100.0% (197/197) [98.1, 100.0] |
| Entries on boards gold does not have (boards) | 4 (1) | 112 (76) | 95 (13) |

Paired Δ, Baseline one-shot − run:

| Metric | emnlp | emnlp_adapted |
|---|---|---|
| Gold entries shown at their true rank | +67.9 [+41.9, +100.0], p=0.00 | +7.7 [-20.0, +64.3], p=0.24 |
| ↳ and correctly named (method ∧ backbone) | +57.7 [+0.0, +92.4], p=0.06 | +57.7 [+0.0, +92.4], p=0.06 |
| Gold top-5 entries in the system's top 5 | +95.7 [+82.4, +100.0], p=0.00 | +0.9 [-17.6, +100.0], p=0.50 |
| Gold entries on the right board (any rank) | +97.6 [+80.0, +100.0], p=0.00 | +17.5 [-20.0, +93.5], p=0.24 |

## 4. Results by paper difficulty

Keep papers only (4). Features per paper: gold result cells and the printed tables they come from (how much there is to extract); `table` environments and source lines in the paper's LaTeX (how much paper it hides in). The difficulty index is the mean of a paper's percentile ranks on the four. Each feature splits the papers at its median (easier ≤ median < harder); P / R / F1 is pooled within each half. Cells: F1 cell / F1 all fields (combined). Per paper: `<run>/difficulty_by_paper.csv`.

| Feature | Half (papers) | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|---|
| difficulty index | easier (2), ≤ 0.656 | 94.2 / 50.0 | 17.1 / 0.0 | 94.2 / 0.0 |
|  | harder (2) | 99.3 / 90.8 | 8.5 / 0.0 | 99.3 / 0.0 |
| gold result cells | easier (2), ≤ 32 | 96.8 / 46.3 | 11.1 / 0.0 | 96.8 / 0.0 |
|  | harder (2) | 98.5 / 90.8 | 10.5 / 0.0 | 98.5 / 0.0 |
| result tables (gold) | easier (2), ≤ 2.5 | 94.2 / 50.0 | 17.1 / 0.0 | 94.2 / 0.0 |
|  | harder (2) | 99.3 / 90.8 | 8.5 / 0.0 | 99.3 / 0.0 |

Paired ΔF1 by half of the difficulty index, Baseline one-shot − run (cluster bootstrap over the half's papers):

| Half, level | emnlp | emnlp_adapted |
|---|---|---|
| easier half, cell | +77.1 [+76.0, +77.3], p=0.00 | +0.0 [+0.0, +0.0], p=1.00 |
| easier half, all fields (combined) | +50.0 [+0.0, +81.2], p=0.51 | +50.0 [+0.0, +81.2], p=0.51 |
| harder half, cell | +90.8 [+90.2, +94.5], p=0.00 | +0.0 [+0.0, +0.0], p=1.00 |
| harder half, all fields (combined) | +90.8 [+80.0, +92.5], p=0.00 | +90.8 [+80.0, +92.5], p=0.00 |

Spearman ρ of the feature with per-paper F1 (cell / all fields); negative = the run does worse on harder papers. n = 4 papers, so read the sign, not the p-value (in summary.json).

| Feature | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| difficulty index | +0.11 / +0.80 | -0.80 / – | +0.11 / – |
| gold result cells | -0.11 / +1.00 | -0.40 / – | -0.11 / – |
| result tables (gold) | -0.06 / +0.63 | -0.95 / – | -0.06 / – |

Per paper, hardest first (F1 cell / all fields):

| Paper | gold result cells | result tables (gold) | tables in the paper | paper length (source lines) | difficulty index | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|---|---|---|---|---|
| 2510.19733 | 174 | 3 | – | – | 0.94 | 100.0 / 92.5 | 9.8 / 0.0 | 100.0 / 0.0 |
| 2610.17456 | 29 | 3 | – | – | 0.69 | 94.5 / 80.0 | 0.0 / 0.0 | 94.5 / 0.0 |
| 2609.39076 | 35 | 2 | – | – | 0.62 | 90.6 / 81.2 | 13.3 / 0.0 | 90.6 / 0.0 |
| 2610.11585 | 20 | 1 | – | – | 0.25 | 100.0 / 0.0 | 24.0 / 0.0 | 100.0 / 0.0 |

## 5. Pipeline stages

What each step changes, on the run's own claims: detection after each step, and the paired difference to the system it is compared with (cluster bootstrap over papers). `passed checks` is what would be ranked with no verifier, so its row against `verifier published` is the verifier ablation, for free. Steps that change nothing are left out.

| Run | System | Step | n | Cell P / R / F1 | All fields (comb.) P / R / F1 | ΔP cell | ΔR cell | ΔF1 all fields (comb.) |
|---|---|---|---|---|---|---|---|---|
| Baseline one-shot | all claims | extract (harness: + identify) | 249 | 100.0 / 96.5 / 98.2 | 83.9 / 81.0 / 82.4 |  |  |  |
| emnlp | all claims | extract (harness: + identify) | 112 | 13.4 / 5.8 / 8.1 | 0.0 / 0.0 / 0.0 |  |  |  |
| emnlp_adapted | all claims | extract (harness: + identify) | 297 | 83.8 / 96.5 / 89.7 | 0.0 / 0.0 / 0.0 |  |  |  |

## 7. Cost and effort

Billed = what this run paid (a cached answer costs nothing again). *Est. uncached* prices each cached call at the mean cost of the uncached calls of the same stage and model; ≥ marks a lower bound (some cached calls had no uncached call to price them by). Per-output costs use est. uncached and accepted claims.

|  | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| Billed | $2.51 | – | – |
| Est. uncached | $2.51 | – | – |
| Pipeline or baseline calls (cached) | 24 (0) | – | – |
| Pipeline or baseline tokens (prompt + completion, uncached) | 1,047,528 + 41,457 | – | – |
| Review step (bmon-agent) | – | – | – |
| $ per paper | $0.0965 | – | – |
| $ per correct cell | $0.0101 | – | – |
| $ per fully correct claim (all fields, comb.) | $0.0120 | – | – |
| ↳ stage unattributed (billed, calls) | $2.51, 24 | – | – |
