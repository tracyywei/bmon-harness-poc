# CharXiv evaluation

25 papers (14 keep), 326 gold cells. Accepted claims unless noted. [Brackets]: 95% CI, paper-level cluster bootstrap (B=10,000). Definitions: `evaluation/METRICS_SPEC.md`. Per-run detail: `<run>/summary.json` and CSVs.

|  | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| Kind | one_shot | harness | harness |
| Claims | 335 | 140 | 517 |
| Accepted | 335 | 140 | 517 |
| Published (accepted + needs_review) | 335 | 140 | 517 |
| Not accepted | – | – | – |
| Verifier | n/a | ran | ran |
| Review decisions (reviews.json) | – | – | – |

## 1. Paper relevance

| Rule | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| ≥1 accepted claim (primary) | 25/25 (keep 14/14, drop 11/11) | 13/25 (keep 12/14, drop 1/11); wrongly kept 2611.01617, 2611.06272, 2611.11371, 2611.21839, 2611.24353, 2611.24422, 2611.25228, 2611.28641, 2611.29773, 2611.30096; wrongly dropped 2611.12426, 2611.26409 | 20/25 (keep 12/14, drop 8/11); wrongly kept 2611.01617, 2611.11371, 2611.18482; wrongly dropped 2611.27365, 2611.30662 |
| ≥1 claim | 25/25 (keep 14/14, drop 11/11) | 13/25 (keep 12/14, drop 1/11); wrongly kept 2611.01617, 2611.06272, 2611.11371, 2611.21839, 2611.24353, 2611.24422, 2611.25228, 2611.28641, 2611.29773, 2611.30096; wrongly dropped 2611.12426, 2611.26409 | 20/25 (keep 12/14, drop 8/11); wrongly kept 2611.01617, 2611.11371, 2611.18482; wrongly dropped 2611.27365, 2611.30662 |
| >=1 published claim | 25/25 (keep 14/14, drop 11/11) | 13/25 (keep 12/14, drop 1/11); wrongly kept 2611.01617, 2611.06272, 2611.11371, 2611.21839, 2611.24353, 2611.24422, 2611.25228, 2611.28641, 2611.29773, 2611.30096; wrongly dropped 2611.12426, 2611.26409 | 20/25 (keep 12/14, drop 8/11); wrongly kept 2611.01617, 2611.11371, 2611.18482; wrongly dropped 2611.27365, 2611.30662 |
| reports_results=True (model's relevance call) | 24/25 (keep 14/14, drop 10/11); wrongly kept 2611.30096 | – | – |

Primary rule, keep P / R / F1: Baseline one-shot 100.0 / 100.0 / 100.0; emnlp 54.5 / 85.7 / 66.7; emnlp_adapted 80.0 / 85.7 / 82.8.

## 2. Extraction

**Detection**: P / R / F1 over gold cells. A TP is a matched claim with the level's field correct.

| Level | Baseline one-shot | emnlp | emnlp_adapted | ΔF1 Baseline one-shot − emnlp (paired) | ΔF1 Baseline one-shot − emnlp_adapted (paired) |
|---|---|---|---|---|---|
| Cell (score) | 84.8 / 87.1 / **85.9** [67.7, 100.0] | 6.4 / 2.8 / **3.9** [1.5, 6.2] | 53.0 / 84.0 / **65.0** [35.4, 87.8] | +82.1 [+62.0, +98.1], p=0.00 | +20.9 [-1.1, +54.0], p=0.07 |
| + method (normalized) | 51.3 / 52.8 / **52.0** [32.7, 72.3] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 18.8 / 29.8 / **23.0** [3.9, 42.3] | +52.0 [+33.1, +72.3], p=0.00 | +29.0 [+14.1, +52.2], p=0.00 |
| + method (combined) | 58.2 / 59.8 / **59.0** [38.8, 80.9] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 22.4 / 35.6 / **27.5** [7.1, 47.5] | +59.0 [+39.5, +80.9], p=0.00 | +31.5 [+14.9, +57.5], p=0.00 |
| + backbone (normalized) | 55.8 / 57.4 / **56.6** [38.3, 76.3] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 29.8 / 47.2 / **36.5** [10.8, 58.6] | +56.6 [+38.0, +77.3], p=0.00 | +20.0 [+1.0, +50.6], p=0.04 |
| + location (cell) | N/A | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | – | – |
| + subset (strict) | 61.2 / 62.9 / **62.0** [27.4, 95.1] | 1.4 / 0.6 / **0.9** [0.0, 3.0] | 34.0 / 54.0 / **41.8** [12.3, 73.8] | +61.2 [+27.1, +93.4], p=0.00 | +20.3 [+5.0, +45.7], p=0.00 |
| + subset (convention) | 83.0 / 85.3 / **84.1** [61.7, 100.0] | 2.9 / 1.2 / **1.7** [0.0, 3.7] | 51.8 / 82.2 / **63.6** [32.8, 87.5] | +82.4 [+59.8, +99.2], p=0.00 | +20.5 [-1.2, +53.4], p=0.07 |
| All fields (strict) | 17.6 / 18.1 / **17.9** [4.8, 41.4] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 6.8 / 10.7 / **8.3** [0.0, 22.5] | +17.9 [+4.8, +42.2], p=0.00 | +9.5 [+2.3, +25.4], p=0.00 |
| All fields (normalized) | 28.7 / 29.4 / **29.0** [13.1, 53.9] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 8.3 / 13.2 / **10.2** [1.3, 26.8] | +29.0 [+13.5, +54.6], p=0.00 | +18.8 [+7.3, +37.6], p=0.00 |
| All fields (combined) | 33.1 / 34.0 / **33.6** [16.9, 58.9] | 0.0 / 0.0 / **0.0** [0.0, 0.0] | 8.7 / 13.8 / **10.7** [1.3, 27.1] | +33.6 [+17.0, +59.2], p=0.00 | +22.9 [+9.5, +43.3], p=0.00 |

- Combined method matching credits identity tokens in the method and setting. A model named only in the backbone receives no method credit. Placeholder names also receive no method credit. All fields (combined) uses it in place of method (normalized).
- All claims (before verification), F1 cell / all fields (combined): Baseline one-shot 85.9 / 33.6; emnlp 3.9 / 0.0; emnlp_adapted 65.0 / 10.7.
- Non-official extras out of scope (an accepted non-official-protocol claim that matches no gold cell ranks on a board of its own, which gold leaves out, so it is dropped instead of counted extraneous; recall is unchanged), P / R / F1 cell; all fields (combined): Baseline one-shot 100.0 / 87.1 / 93.1 ; 39.1 / 34.0 / 36.4 (284 of 335 accepted); emnlp 6.4 / 2.8 / 3.9 ; 0.0 / 0.0 / 0.0 (140 of 140 accepted); emnlp_adapted 53.0 / 84.0 / 65.0 ; 8.7 / 13.8 / 10.7 (517 of 517 accepted).
- Macro-F1 cell / all fields (combined): Baseline one-shot 91.6 / 44.3; emnlp 4.7 / 0.0; emnlp_adapted 76.3 / 12.3.
- Leave-one-paper-out F1 (cell): Baseline one-shot 81.1–93.0 (influential: 2611.23769 +7.0); emnlp 3.1–4.1; emnlp_adapted 56.3–72.8 (influential: 2611.01617 +6.1, 2611.18482 +7.8, 2611.22837 -8.7).

**Field accuracy** (%) on matched accepted claims. Score is correct by construction (it is the matching key), so score errors show up as lost recall.

| Field | Baseline one-shot (n=284) | emnlp (n=9) | emnlp_adapted (n=274) |
|---|---|---|---|
| method (strict / normalized / combined) | 50.7 / 60.6 / 68.7 | 0.0 / 0.0 / 0.0 | 31.4 / 35.4 / 42.3 |
| backbone (strict / normalized) | 62.7 / 65.8 | 0.0 / 0.0 | 56.2 / 56.2 |
| location (table / cell) | 100.0 / – | 100.0 / – | 73.4 / – |
| subset (strict / convention) | 72.2 / 97.9 | 22.2 / 44.4 | 64.2 / 97.8 |
| joint (strict / normalized / combined) | 20.8 / 33.8 / 39.1 | 0.0 / 0.0 / 0.0 | 12.8 / 15.7 / 16.4 |
| *metric* (diagnostic) | 100.0 | 44.4 | 48.5 |
| *agent_type* (diagnostic) | 81.0 | 0.0 | 0.0 |
| *origin* (diagnostic) | 72.5 | 0.0 | 0.0 |
| *method (fuzzy>=0.8)* (diagnostic) | 65.1 | 0.0 | 41.2 |

**Field errors** on matched accepted claims (all pairs with categories: `<run>/matched_pairs.csv`).

| Field | Error | Baseline one-shot | emnlp | emnlp_adapted | Example (harness → gold) |
|---|---|---|---|---|---|
| method | under-specified (harness ⊂ gold) | 23 (8%) | – | 85 (31%) | `Nemotron 3.5 Super (base)` → `Nemotron 3.5 Super VL` |
|  | different | 46 (16%) | – | 29 (11%) | `Nemotron 3.5 Super (base) + training tools` → `Nemotron 3.5 Super VL` |
|  | model named only in backbone (method is the approach/setting alone) | 19 (7%) | – | 32 (12%) | `ZoomEye` → `Qwen3.8-27B + ZoomEye` |
|  | split across method/setting (correct when combined) | 23 (8%) | – | 19 (7%) | `Qwen3.6-35B-A3B + Spatial SFT (10k)` → `Qwen3.6-35B-A3B - SFT 10k` |
|  | placeholder name in harness ('Base', 'Baseline', 'Zero-shot', ...) | – | – | 12 (4%) | `Base` → `Qwen3.6-35B-A3B` |
|  | missing in harness | – | 9 (100%) | – | `None` → `GRIT-7B` |
|  | near-miss (similarity ≥0.8) | 1 (0%) | – | – | `BaseRSI - strength preset (1.0)` → `BaseRSI - strength preset (step 1.0)` |
| backbone | different | 52 (18%) | – | 38 (14%) | `LLaVA-OV-1.5-8B` → `Qwen3-8B` |
|  | missing in harness | 6 (2%) | 9 (100%) | 58 (21%) | `None` → `Qwen2.5-VL-7B-Instruct` |
|  | near-miss (similarity ≥0.8) | 21 (7%) | – | 16 (6%) | `Qwen2.5-VL-7B` → `Qwen2.5-7B` |
|  | over-specified (gold ⊂ harness) | 10 (4%) | – | 8 (3%) | `Phi-4-reasoning-vision-15B` → `Phi-4-Reasoning` |
|  | under-specified (harness ⊂ gold) | 8 (3%) | – | – | `Emu3-Chat-8B` → `Emu3-8B (pretrained from scratch)` |
| subset | unlabeled 'CharXiv' (convention → Reasoning) | 73 (26%) | 2 (22%) | 92 (34%) | `None` → `Reasoning` |
|  | swapped (Reasoning → Descriptive) | 6 (2%) | – | 6 (2%) | `Descriptive` → `Reasoning` |
|  | non-standard subset/protocol | – | 5 (56%) | – | `CharXiv-D` → `Descriptive` |
| location | wrong table | – | – | 73 (27%) |  |

**Accepted claims by claim attribute**: precision = share matching a gold cell; field accuracy on the matched ones (%).

| Run | Attribute | Value | n | Precision | Method (comb.) | Backbone (norm.) | All fields (comb.) |
|---|---|---|---|---|---|---|---|
| Baseline one-shot | official protocol | False | 110 | 53.6 | 49.2 | 79.7 | 45.8 |
|  | official protocol | True | 225 | 100.0 | 73.8 | 62.2 | 37.3 |

**Gold-cell fate** (all fields = normalized):

| Fate | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| accepted, all fields correct | 96 | 0 | 43 |
| accepted, some field wrong | 188 | 9 | 231 |
| not extracted | 42 | 292 | 20 |
| not extracted (paper has 0 claims) | 0 | 25 | 32 |

## 3. Leaderboard quality

The official leaderboards rebuilt from gold and from each run's accepted claims: one board per subset (convention) (gold's partitions), entries ranked by score with competition ranks. A system entry is correct when its claim matches a gold cell and the board fields are right; any other accepted official-protocol claim is an intruder on the board its own fields name. *True rank*: the gold entry is on the system's board at the rank it has on gold's, so a missing entry above it or an intruder above it both count against it. Identical entries (same paper, method, backbone and score: a row a paper repeats across tables) collapse to one. Gold has no protocol facet and transcribes some non-official cells (subsamples, a substitute judge), so a claim matching a gold cell stands for it whatever its protocol label; a non-official-protocol claim that matches none ranks on a board of its own and is not scored. Δ: paired difference Baseline one-shot − run (cluster bootstrap over papers). Per board: `<run>/leaderboard_boards.csv`; per entry: `<run>/leaderboard_entries.csv`.

|  | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| Boards (gold) / without any system entry | 2 / 0 | 2 / 0 | 2 / 0 |
| Gold entries (gold cells) / accepted claims on official boards | 311 (326) / 278 | 311 (326) / 140 | 311 (326) / 517 |
| Non-official-protocol claims: matching a gold cell (scored on its board) / not scored | 53 / 57 | 0 / 0 | 0 / 0 |
| Gold entries shown at their true rank | 26.4 [7.4, 100.0] | 0.3 [0.0, 0.9] | 5.1 [0.0, 37.4] |
| ↳ and correctly named (method ∧ backbone) | 9.6 [2.0, 46.8] | 0.0 [0.0, 0.0] | 0.6 [0.0, 12.0] |
| Gold top-5 entries in the system's top 5 | 60.0 [60.0, 100.0] | 6.7 [0.0, 27.3] | 100.0 [16.7, 100.0] |
| Gold entries on the right board (any rank) | 89.4 [74.8, 100.0] | 1.3 [0.0, 3.0] | 86.2 [61.4, 97.9] |
| Mean rank shift of the gold entries shown (places) | 18.97 | 90.75 | 22.27 |
| Boards whose leader is right (Wilson CI) | 100.0% (2/2) [34.2, 100.0] | 50.0% (1/2) [9.5, 90.5] | 100.0% (2/2) [34.2, 100.0] |
| Boards led by an intruder | 0 | 0 | 0 |
| Entries on gold boards that are correct | 100.0% (278/278) [98.6, 100.0] | 80.0% (4/5) [37.6, 96.4] | 51.8% (268/517) [47.5, 56.1] |
| ↳ intruders: no gold cell | 0 | 1 | 243 |
| ↳ intruders: misfiled (gold cell of another board) | 0 | 0 | 6 |
| Entries on boards gold does not have (boards) | 0 (0) | 135 (102) | 0 (0) |

Paired Δ, Baseline one-shot − run:

| Metric | emnlp | emnlp_adapted |
|---|---|---|
| Gold entries shown at their true rank | +26.0 [+6.8, +100.0], p=0.00 | +21.2 [-9.9, +82.3], p=0.32 |
| ↳ and correctly named (method ∧ backbone) | +9.6 [+2.0, +46.8], p=0.01 | +9.0 [+0.6, +38.7], p=0.01 |
| Gold top-5 entries in the system's top 5 | +53.3 [+50.0, +100.0], p=0.00 | -40.0 [-40.0, +60.0], p=0.99 |
| Gold entries on the right board (any rank) | +88.1 [+73.2, +99.2], p=0.00 | +3.2 [-16.0, +33.0], p=0.74 |

## 4. Results by paper difficulty

Keep papers only (14). Features per paper: gold result cells and the printed tables they come from (how much there is to extract); `table` environments and source lines in the paper's LaTeX (how much paper it hides in). The difficulty index is the mean of a paper's percentile ranks on the four. Each feature splits the papers at its median (easier ≤ median < harder); P / R / F1 is pooled within each half. Cells: F1 cell / F1 all fields (combined). Per paper: `<run>/difficulty_by_paper.csv`.

| Feature | Half (papers) | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|---|
| difficulty index | easier (8), ≤ 0.464 | 73.0 / 38.1 | 3.4 / 0.0 | 65.1 / 5.7 |
|  | harder (6) | 91.1 / 31.8 | 4.8 / 0.0 | 91.2 / 16.8 |
| gold result cells | easier (8), ≤ 14 | 73.0 / 38.1 | 3.4 / 0.0 | 65.1 / 5.7 |
|  | harder (6) | 91.1 / 31.8 | 4.8 / 0.0 | 91.2 / 16.8 |
| result tables (gold) | easier (10), ≤ 1 | 81.9 / 47.0 | 4.7 / 0.0 | 76.7 / 24.8 |
|  | harder (4) | 88.9 / 23.7 | 4.2 / 0.0 | 89.4 / 6.2 |

Paired ΔF1 by half of the difficulty index, Baseline one-shot − run (cluster bootstrap over the half's papers):

| Half, level | emnlp | emnlp_adapted |
|---|---|---|
| easier half, cell | +69.6 [+30.8, +100.0], p=0.00 | +7.9 [-1.0, +28.3], p=0.21 |
| easier half, all fields (combined) | +38.1 [+10.2, +83.0], p=0.00 | +32.4 [+8.7, +70.1], p=0.00 |
| harder half, cell | +86.3 [+70.7, +96.9], p=0.00 | -0.1 [-12.2, +21.2], p=1.00 |
| harder half, all fields (combined) | +31.8 [+12.6, +61.2], p=0.00 | +15.0 [+0.9, +33.1], p=0.00 |

Spearman ρ of the feature with per-paper F1 (cell / all fields); negative = the run does worse on harder papers. n = 14 papers, so read the sign, not the p-value (in summary.json).

| Feature | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| difficulty index | -0.22 / -0.06 | +0.40 / – | -0.02 / +0.31 |
| gold result cells | -0.14 / -0.00 | +0.44 / – | +0.08 / +0.41 |
| result tables (gold) | -0.47 / -0.22 | +0.41 / – | -0.27 / +0.02 |

Per paper, hardest first (F1 cell / all fields):

| Paper | gold result cells | result tables (gold) | tables in the paper | paper length (source lines) | difficulty index | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|---|---|---|---|---|
| 2611.24578 | 80 | 4 | – | – | 0.93 | 65.5 / 42.0 | 4.3 / 0.0 | 88.1 / 2.8 |
| 2611.22837 | 84 | 2 | – | – | 0.91 | 100.0 / 11.9 | 4.3 / 0.0 | 100.0 / 11.9 |
| 2611.33648 | 25 | 6 | – | – | 0.89 | 98.0 / 0.0 | 6.5 / 0.0 | 96.2 / 0.0 |
| 2611.30662 | 22 | 2 | – | – | 0.77 | 100.0 / 45.5 | 0.0 / 0.0 | 0.0 / 0.0 |
| 2610.41629 | 28 | 1 | – | – | 0.62 | 100.0 / 100.0 | 11.1 / 0.0 | 100.0 / 100.0 |
| 2611.12426 | 18 | 1 | – | – | 0.52 | 100.0 / 11.1 | 0.0 / 0.0 | 97.1 / 0.0 |
| 2611.25989 | 14 | 1 | – | – | 0.46 | 100.0 / 0.0 | 0.0 / 0.0 | 100.0 / 0.0 |
| 2611.32463 | 14 | 1 | – | – | 0.46 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 14.3 |
| 2611.27365 | 10 | 1 | – | – | 0.39 | 100.0 / 90.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 2611.34397 | 10 | 1 | – | – | 0.39 | 100.0 / 20.0 | 0.0 / 0.0 | 100.0 / 0.0 |
| 2611.26409 | 7 | 1 | – | – | 0.34 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 42.9 |
| 2611.23769 | 6 | 1 | – | – | 0.30 | 19.0 / 0.0 | 40.0 / 0.0 | 19.7 / 0.0 |
| 2611.02026 | 4 | 1 | – | – | 0.25 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 0.0 |
| 2611.22161 | 4 | 1 | – | – | 0.25 | 100.0 / 0.0 | 0.0 / 0.0 | 66.7 / 0.0 |

## 5. Pipeline stages

What each step changes, on the run's own claims: detection after each step, and the paired difference to the system it is compared with (cluster bootstrap over papers). `passed checks` is what would be ranked with no verifier, so its row against `verifier published` is the verifier ablation, for free. Steps that change nothing are left out.

| Run | System | Step | n | Cell P / R / F1 | All fields (comb.) P / R / F1 | ΔP cell | ΔR cell | ΔF1 all fields (comb.) |
|---|---|---|---|---|---|---|---|---|
| Baseline one-shot | all claims | extract (harness: + identify) | 335 | 84.8 / 87.1 / 85.9 | 33.1 / 34.0 / 33.6 |  |  |  |
| emnlp | all claims | extract (harness: + identify) | 140 | 6.4 / 2.8 / 3.9 | 0.0 / 0.0 / 0.0 |  |  |  |
| emnlp_adapted | all claims | extract (harness: + identify) | 517 | 53.0 / 84.0 / 65.0 | 8.7 / 13.8 / 10.7 |  |  |  |

## 7. Cost and effort

Billed = what this run paid (a cached answer costs nothing again). *Est. uncached* prices each cached call at the mean cost of the uncached calls of the same stage and model; ≥ marks a lower bound (some cached calls had no uncached call to price them by). Per-output costs use est. uncached and accepted claims.

|  | Baseline one-shot | emnlp | emnlp_adapted |
|---|---|---|---|
| Billed | $3.48 | – | – |
| Est. uncached | $3.48 | – | – |
| Pipeline or baseline calls (cached) | 25 (0) | – | – |
| Pipeline or baseline tokens (prompt + completion, uncached) | 1,449,783 + 58,028 | – | – |
| Review step (bmon-agent) | – | – | – |
| $ per paper | $0.1392 | – | – |
| $ per correct cell | $0.0123 | – | – |
| $ per fully correct claim (all fields, comb.) | $0.0313 | – | – |
| ↳ stage unattributed (billed, calls) | $3.48, 25 | – | – |
