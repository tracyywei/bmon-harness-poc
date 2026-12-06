# Stage 0: Benchmark registry

Run these commands from the `registry/` checkout. The output is a candidate inventory. The harness consumes the curated [registry](../data/registry.json), which adds stable benchmark IDs, aliases and comparison rules.

## Setup

```bash
conda create -n 224v python=3.12
conda activate 224v
pip install -r requirements.txt
```

Set `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD` in the environment for OpenReview scraping. Set the API key for your chosen LLM provider in the environment (e.g. `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`); see the litellm docs for provider names.

## Run order

```bash
python scrape_corpus.py                      # -> data/corpus.jsonl
python web_discover.py --model <litellm-model>   # -> data/corpus_web.jsonl (optional)
python screen.py --model <litellm-model>     # -> data/screened.jsonl
python extract.py --model <litellm-model>    # -> data/registry.jsonl, data/dropped.jsonl
python sample.py                             # -> data/review_sample.csv
```

`screen.py` and `extract.py` accept `--limit N` to process at most N papers per run, and skip papers already processed, so they can be rerun after an interruption.

## Coverage

- Venues: ICLR, ICML and NeurIPS main conferences; NeurIPS Datasets and Benchmarks track; ACL, EMNLP and NAACL main volumes.
- Years: 2021-2025.
- Accepted papers only.
- **Gaps:** ICML 2021 and 2022 are not hosted on OpenReview and are not included. ACL/EMNLP/NAACL Findings volumes are excluded.
- **Web source (optional):** `web_discover.py` adds arXiv papers found by web search (any venue or year; `source: "web"`, `venue: "arXiv"`, plus the `query` and `found_url` that surfaced them), skipping papers already in `corpus.jsonl`. It needs a litellm model that supports `web_search_options`.

## Registry fields

One record per benchmark (a new version such as a v2 is its own record): `benchmark_name`, `modality`, `official_metrics`, `splits`, `subsets`, `versions`, `baselines`, `evidence` (quote and page per field), plus paper info `paper_id`, `title`, `venue`, `track`, `year`, `url`. Fields the paper does not report are `null`. Schema: `schema.py`.
