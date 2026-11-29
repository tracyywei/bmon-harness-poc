# benchmark-monitor agent harness (prototype)

## Pipeline

![pipeline](../bmon-harness-diagrams/01-pipeline.png)

```mermaid
flowchart TD
  REG[("Stage 0 · registry.json<br/>names, aliases, official metrics,<br/>splits, subsets, versions, baselines")]
  PRIOR[("out/&lt;benchmark&gt;/<br/>claims.jsonl + seen.json<br/>from earlier runs")]

  subgraph S1["Stage 1 · Find papers"]
    DISC["1a · Discover<br/>Semantic Scholar citations of the defining paper,<br/>with citation contexts<br/>(--local: local paper folders instead)<br/>excludes defining paper + seen papers"]
    TRI["1b · Triage<br/>Gemini 3.5 Flash-Lite<br/>batches of 10, newest first,<br/>until --max-papers kept · keep if unsure"]
  end

  FETCH["Fetch arXiv LaTeX<br/>(--local: read folder)<br/>flatten \input, parse tables into cell grids"]
  EXT["Stage 2 · Extract<br/>Gemini 3.5 Flash<br/>relevant tables only, 5 per call<br/>cites table, row and column"]
  CHK["Stage 3 · Checks without LLM<br/>cell exists, score, row label, column header,<br/>named outside related work, official metric<br/>+ canonical ranking key; harness fills excerpt"]
  VER["Stage 4 · Verify<br/>DeepSeek V4.1 Flash via OpenRouter<br/>blind, tries to refute · one call per table"]
  PROV["Stage 5 · Provenance<br/>Gemini 3.5 Flash-Lite · accepted + needs_review claims<br/>new_result, rerun, copied, unknown"]
  RANK["Stage 6 · Rank<br/>registry baselines + accepted and needs_review, non-copied claims<br/>one board per (version, split, subset,<br/>metric, backbone, agent_type), best per method<br/>human / random / heuristic baselines shown as references"]

  DROP(["Dropped, logged"])
  NOARX(["Skipped, logged"])
  ERR(["Error logged,<br/>paper skipped"])
  REJ(["Rejected: failed_checks, refuted<br/>kept in claims.jsonl, not ranked"])
  COPY(["Kept in claims.jsonl,<br/>not ranked"])

  OUT[("claims.jsonl · seen.json · log.txt")]
  LB(["leaderboards.json<br/>needs_review rows flagged<br/>'unsure, needs review' → human review"])

  REG --> DISC
  DISC --> TRI
  TRI -->|"keep"| FETCH
  TRI -.->|"clearly only a mention"| DROP
  TRI -.->|"no arXiv id"| NOARX
  FETCH --> EXT
  FETCH -.->|"fetch / parse error"| ERR
  EXT --> CHK
  CHK -->|"pending"| VER
  CHK -.->|"any check fails"| REJ
  VER -->|"supported, no errors → accepted"| PROV
  VER -->|"no verdict / insufficient evidence →<br/>needs_review (unsure)"| PROV
  VER -.->|"real error → refuted"| REJ
  PROV --> RANK
  PROV -.->|"copied"| COPY
  REG -.->|"baselines"| RANK
  RANK --> LB
  RANK --> OUT

  PRIOR -.->|"Stage 7 · --incremental:<br/>skip seen papers"| DISC
  PRIOR -.->|"Stage 7 · re-rank prior + new claims"| RANK

  classDef llm fill:#ecebff,stroke:#8b6ad8,color:#222
  classDef ext fill:#e6f1fb,stroke:#3b74b0,color:#222
  classDef det fill:#e8f5ea,stroke:#5c9e68,color:#222
  classDef store fill:#f2f1f6,stroke:#8a879a,color:#222
  classDef drop fill:#fdeceb,stroke:#cc7a76,color:#222
  classDef queue fill:#fffbe0,stroke:#bda94a,color:#222
  class TRI,EXT,PROV llm
  class VER ext
  class DISC,FETCH,CHK,RANK det
  class REG,PRIOR,OUT store
  class DROP,NOARX,ERR,COPY,REJ drop
  class LB queue
```

## Setup

```bash
python3 -m venv ~/.venvs/bmon-harness-poc && ln -sfn ~/.venvs/bmon-harness-poc .venv
.venv/bin/pip install -e '.[dev]'
# .env: GOOGLE_API_KEY, OPENROUTER_API_KEY (optional: S2_API_KEY)
.venv/bin/pytest -q
.venv/bin/bmon data/registry.json all --max-papers 2 --out out/e2e
.venv/bin/bmon data/registry.json all --out out/e2e --rerank   # rebuild leaderboards.json from claims.jsonl only
```

`--rerank` makes no LLM or network calls. Use it after editing the registry (aliases, parents, `default_split`).

The virtualenv lives outside the repo because macOS keeps marking its `.pth` file hidden when it sits under an
iCloud-synced folder (Desktop), and Python 3.12 skips hidden `.pth` files, so `import bmon` fails.

## Registry (`data/registry.json`)

One entry per benchmark (see `Benchmark` in `src/bmon/schemas.py`):

- `metrics`: name, `aliases`, `higher_is_better`, `percent` (tables printing fractions are ranked x100), and
  `description` (shown to the LLMs).
- `splits`, `versions`: strings, or `{"name", "aliases"}` so other spellings land on the same board.
- `default_split` (optional): the split assumed when a citing paper names none and no anchor settles it. Leave it
  unset unless citing papers show a clear convention.
- `subsets`: groups `{"name": "Region", "values": [...], "source": "Tables 10-11"}`, where `source: null` means
  the paper defines the subset but reports no results by it. A flat list also works. A value can name a `parent`
  in another group (CharXiv: `Counting` has parent `Descriptive`), which makes the subsets a tree.
- `baselines`: scores from the defining paper. `kind` is `model` (ranked) or `human` / `random` / `heuristic`
  (listed under `references` on every board with the same version, split, subset and metric). `source` is
  `"Table N (latex-label)"`.
- `leaderboard_url`, `notes`: recorded only.

## How results with missing context are placed

Rank (Stage 6) never edits `claims.jsonl`. It only decides which board each ranked row goes on:

- **Split.** Each row carries a `split_source`:
  - `stated`: the paper named the split.
  - `only_split`: the registry has only one split.
  - `inferred`: the table re-runs or copies a defining-paper model whose score matches exactly one split's
    registry score, to the printed precision. All anchors in the table must agree, and the row's `split_evidence`
    names them.
  - `assumed`: the registry's `default_split` was used.
  - `null`: unresolved. The row goes on a board with no split.
- **Subset.** Each board carries `subset_group`, `subset_parent` and `registry_subset`. `registry_subset: false`
  marks a subset the registry doesn't define (unknown spellings pass through `canon()`), for example one paper's
  own per-country breakdown.
