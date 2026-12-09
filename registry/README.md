# Stage 0: Benchmark registry

Run these commands from the `registry/` checkout. The output is a candidate inventory. The harness consumes the curated [registry](../data/registry.json), which adds stable benchmark IDs, aliases and comparison rules.

## Setup

```bash
conda create -n 224v python=3.12
conda activate 224v
pip install -r requirements.txt
```

`extract.py` needs `latexpand`, which ships with TeX Live (e.g. `brew install --cask mactex-no-gui`). Without it, every paper falls back to PDF text.

Set your OpenReview login in `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD`. Set the API key for your chosen LLM provider in the environment (e.g. `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`); see the litellm docs for provider names.

## Run order

```bash
python scrape_corpus.py                      # -> data/corpus.jsonl
python web_discover.py --model <litellm-model>   # -> data/corpus_web.jsonl (optional)
python screen.py --model <litellm-model>     # -> data/screened.jsonl
python extract.py --model <litellm-model>    # -> data/registry.jsonl, data/dropped.jsonl
python sample.py                             # -> data/review_sample.csv
```

## Full text

`extract.py` looks up each paper on arXiv by exact (normalized) title and, if found, downloads its LaTeX source and flattens it with `latexpand`. Otherwise it uses the text of the published PDF, extracted with PyMuPDF. Each record's `text_source` is `arxiv` or `pdf`.

## Evidence

The LLM returns a verbatim quote for each non-null `official_metrics`, `splits`, `subsets` and `versions`, and for each baseline result. Each quote is located in the published PDF (exact match after normalization, else `rapidfuzz` partial ratio >= 90) to set its page. Fields whose quote is missing or not found are set to `null`; baselines are removed. Each removal is logged to `data/dropped.jsonl` with `id`, `benchmark`, `field` and `reason`.

`screen.py` and `extract.py` accept `--limit N` to process at most N papers per run, and skip papers already processed, so they can be rerun after an interruption.

## Coverage

- Venues: ICLR, ICML and NeurIPS main conferences; NeurIPS Datasets and Benchmarks track; ACL, EMNLP and NAACL main volumes.
- Years: 2021-2025.
- Accepted papers only.
- Keyword match: "benchmark" and an LLM term in the title or abstract, or, for OpenReview papers, keywords or primary area.
- Screening: title and abstract; benchmarks for LLMs or vision-language models with text or image-text inputs.
- **Gaps:** ICML 2021 and 2022 are not hosted on OpenReview and are not included. ACL/EMNLP/NAACL Findings volumes are excluded.
- **Web source (optional):** `web_discover.py` adds arXiv papers found by web search (any venue or year; `source: "web"`, `venue: "arXiv"`, plus the `query` and `found_url` that surfaced them), skipping papers already in `corpus.jsonl`. These papers are screened and extracted like the others. It needs a litellm model that supports `web_search_options`.

## Registry fields

One record per benchmark (a new version such as a v2 is its own record): `benchmark_name`, `modality`, `official_metrics`, `splits`, `subsets`, `versions`, `baselines` (each with its own `evidence`), `evidence` (quote and page per field), `text_source`, plus paper info `paper_id`, `title`, `venue`, `track`, `year`, `url`. Fields the paper does not report are `null`. Schema: `schema.py`.
