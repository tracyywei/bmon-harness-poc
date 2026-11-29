# benchmark-monitor agent harness (prototype)

## Pipeline

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Georgia, 'Times New Roman', serif", "fontSize": "14px", "lineColor": "#555", "primaryTextColor": "#1a1a1a"}, "flowchart": {"curve": "basis", "nodeSpacing": 28, "rankSpacing": 36}}}%%
flowchart LR
  REG[("<b>Registry</b><br/>metrics · splits · subsets<br/>baselines")]

  subgraph F["<b>Find papers</b>"]
    direction TB
    D["<b>1 Discover</b><br/>citing papers<br/><i>Semantic Scholar (+ web)</i>"]
    S["<b>2 Select</b><br/>fetch arXiv LaTeX, keep tables<br/>that name the benchmark"]
    D --> S
  end

  subgraph X["<b>Extract and verify claims</b>"]
    direction TB
    E["<b>3 Extract</b><br/>table cells → claims<br/><i>Claude Sonnet 5.5</i>"]
    C["<b>4 Check</b><br/>cell, score, labels, metric<br/><i>rule-based</i>"]
    V["<b>5 Verify</b><br/>blind refutation attempt<br/><i>GPT-5.6 Terra</i>"]
    P["<b>5′ Provenance</b><br/>new · rerun · copied<br/><i>Claude Haiku 5.5</i>"]
    E --> C --> V --> P
  end

  subgraph R["<b>Rank</b>"]
    direction TB
    K["<b>6 Leaderboards</b><br/>one per comparable setting,<br/>baselines as references"]
    H(["Human review<br/>of unsure rows"])
    K --> H
  end

  REG --> D
  S --> E
  P --> K
  REG -.-> K
  K -.->|"--incremental"| D

  classDef llm fill:#dce6f2,stroke:#3d6a9e,stroke-width:1.2px,color:#1a1a1a
  classDef det fill:#ffffff,stroke:#555,stroke-width:1.2px,color:#1a1a1a
  classDef store fill:#f1f1f1,stroke:#777,stroke-width:1px,color:#1a1a1a
  classDef human fill:#fdf3d8,stroke:#a8862f,stroke-width:1px,color:#1a1a1a
  class E,V,P llm
  class D,S,C,K det
  class REG store
  class H human
  style F fill:#fafafa,stroke:#bbb,stroke-dasharray:3 3
  style X fill:#fafafa,stroke:#bbb,stroke-dasharray:3 3
  style R fill:#fafafa,stroke:#bbb,stroke-dasharray:3 3
```

*Figure 1.* Blue steps call an LLM; white steps are deterministic. Verification uses a different model family from
extraction. Claims that fail a check or are refuted, and claims copied from earlier papers, stay in `claims.jsonl`
but are not ranked. Rows the verifier could not settle are ranked but flagged for human review. Optional: `--web`
adds web-search discovery, `--local` reads local paper folders, `--triage` adds an LLM title/abstract filter before
Select, and `--incremental` skips papers already seen and re-ranks prior claims with the new ones.

## Setup

```bash
python3 -m venv ~/.venvs/bmon-harness-poc && ln -sfn ~/.venvs/bmon-harness-poc .venv
.venv/bin/pip install -e '.[dev]'
# .env: OPENROUTER_API_KEY (optional: S2_API_KEY). All LLM calls go through OpenRouter; models are set in src/bmon/llm.py
.venv/bin/pytest -q
.venv/bin/bmon data/registry.json all --max-papers 2 --out out/e2e
.venv/bin/bmon data/registry.json all --out out/e2e --rerank   # rebuild leaderboards.json from claims.jsonl only
```

`--web` adds papers found by web search (OpenRouter's web plugin, paid per search) to the Semantic Scholar
citations. It catches papers that report results without Semantic Scholar linking them to the defining paper.
It cannot be combined with `--local`.

`--rerank` makes no LLM or network calls. Use it after editing the registry (aliases, parents, `default_split`).

The virtualenv lives outside the repo because macOS keeps marking its `.pth` file hidden when it sits under an
iCloud-synced folder (Desktop), and Python 3.12 skips hidden `.pth` files, so `import bmon` fails.

## Registry (`data/registry.json`)

One entry per benchmark (see `Benchmark` in `src/bmon/schemas.py`):

- `metrics`: name, `aliases`, `higher_is_better`, `percent` (tables printing fractions are ranked x100), and
  `description` (shown to the LLMs).
- `splits`, `versions`: strings, or `{"name", "aliases"}` so other spellings land on the same board.
- `default_split` (optional): the split assumed when a citing paper names none and no anchor settles it. Unset
  means the benchmark's test split, if it has one.
- `unqualified_subset` (optional): the default category for a benchmark with no overall, meaning its registry
  lists no "overall" subset and none of its baselines lacks a subset. Every claim keyed overall, whether a bare
  benchmark number or a paper's own average, ranks under this subset instead (`subset_source: "assumed"`). CharXiv
  sets `Reasoning`. If it's unset, those claims aren't ranked. CulturalBench and FLEX compute an overall in their
  papers, so they keep theirs.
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
  - `assumed`: no split stated or inferred, so the test split (or the registry's `default_split`) was used.
  - `null`: unresolved. The row goes on a board with no split.
- **Subset.** Each board carries `subset_group`, `subset_parent` and `registry_subset`. `registry_subset: false`
  marks a subset the registry doesn't define (unknown spellings pass through `canon()`), for example one paper's
  own per-country breakdown.
