"""Extract benchmark registry records from the full text of screened papers.

Reads papers marked include in data/screened.jsonl, sends each paper's full
text (arXiv LaTeX source if available, otherwise PDF text) to an LLM, and
appends one record per benchmark to data/registry.jsonl. Each evidence quote
is located in the published PDF to set its page; fields and baselines whose
quote is missing or not found are set to null or removed. Papers that report
no results or yield no benchmarks, and removed fields and baselines, are
logged to data/dropped.jsonl. Papers already in either output are skipped.
"""

import json
import re
import sys
from string import Template

from pydantic import ValidationError
from pylatexenc.latex2text import LatexNodes2Text
from rapidfuzz import fuzz

from schema import EVIDENCE_FIELDS, BenchmarkRecord, Extraction
from scrape_corpus import paper_text
from screen import (DATA_DIR, SCREENED_PATH, ask_json, parse_args,
                    read_corpus, read_jsonl)

REGISTRY_PATH = DATA_DIR / "registry.jsonl"
DROPPED_PATH = DATA_DIR / "dropped.jsonl"
FUZZY_THRESHOLD = 90

EXTRACT_PROMPT = Template("""\
You are extracting metadata from a conference paper for a registry of LLM \
benchmarks.

Return one entry per benchmark the paper introduces, including significant \
modifications of existing benchmarks. Treat a new version of an existing \
benchmark (e.g. a v2) as its own entry.

For each benchmark, extract:
- benchmark_name
- modality: "text" (including code) or "image-text"
- official_metrics: the metric(s) the paper defines as the benchmark's \
official evaluation metric(s)
- splits: the data splits (e.g. train, dev, test)
- subsets: named subsets, categories or tasks within the benchmark
- versions: named versions of the benchmark described in the paper
- baselines: results the paper itself reports, each as \
{"model": ..., "metric": ..., "score": ..., "split": ..., \
"evidence": {"quote": "<short verbatim quote reporting this result>"}}
- evidence: for each of official_metrics, splits, subsets and versions that \
is not null, {"quote": "<short verbatim quote>"}, keyed by the field name.

Quotes must be copied verbatim from the paper, one sentence or less.

Use null for any field the paper does not report.

Set reports_results to false if the paper reports no evaluation results.

Paper text:
$text

Respond with only a JSON object of this shape. official_metrics, splits, \
subsets, versions and baselines must each be a JSON array (even with one \
item) or null:
{"reports_results": true,
 "benchmarks": [
  {"benchmark_name": "ExampleBench",
   "modality": "text",
   "official_metrics": ["accuracy"],
   "splits": ["dev", "test"],
   "subsets": ["math", "science"],
   "versions": null,
   "baselines": [{"model": "GPT-4", "metric": "accuracy", "score": 71.2, \
"split": "test", "evidence": {"quote": "GPT-4 reaches 71.2% accuracy"}}],
   "evidence": {"official_metrics": {"quote": "We report accuracy"},
                "splits": {"quote": "split into dev and test sets"},
                "subsets": {"quote": "covering math and science"}}}
 ]}""")

latex_to_text = LatexNodes2Text().latex_to_text


def normalize(text):
    text = re.sub(r"-\n(?=\w)", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def locate_quote(quote, pages):
    """Returns the 1-based page of the PDF whose text contains the quote,
    or None."""
    quote = normalize(latex_to_text(quote))
    if not quote:
        return None
    pages = [normalize(page) for page in pages]
    for i, page in enumerate(pages, start=1):
        if quote in page:
            return i
    scores = [fuzz.partial_ratio(quote, page) for page in pages]
    best = max(range(len(scores)), key=scores.__getitem__, default=None)
    if best is None or scores[best] < FUZZY_THRESHOLD:
        return None
    return best + 1


def attach_pages(benchmark, pages):
    """Sets the page of each evidence quote, nulls fields and removes
    baselines whose quote is missing or not found, and returns a list of
    (field, reason) for each removal."""
    removed = []
    for name in EVIDENCE_FIELDS:
        if getattr(benchmark, name) is None:
            continue
        evidence = benchmark.evidence.get(name)
        if evidence is None:
            reason = "no evidence"
        else:
            evidence.page = locate_quote(evidence.quote, pages)
            reason = None if evidence.page else "quote not found"
        if reason:
            setattr(benchmark, name, None)
            benchmark.evidence.pop(name, None)
            removed.append((name, reason))
    if benchmark.baselines is not None:
        kept = []
        for baseline in benchmark.baselines:
            if baseline.evidence is None:
                removed.append((f"baseline {baseline.model}", "no evidence"))
                continue
            baseline.evidence.page = locate_quote(baseline.evidence.quote,
                                                  pages)
            if baseline.evidence.page is None:
                removed.append((f"baseline {baseline.model}",
                                "quote not found"))
                continue
            kept.append(baseline)
        benchmark.baselines = kept or None
    return removed


def main():
    args = parse_args(__doc__)
    corpus = {r["id"]: r for r in read_corpus()}
    done = ({r["paper_id"] for r in read_jsonl(REGISTRY_PATH)}
            | {r["id"] for r in read_jsonl(DROPPED_PATH)})
    pending = [s["id"] for s in read_jsonl(SCREENED_PATH)
               if s["include"] and s["id"] not in done]
    pending = pending[:args.limit]

    with (REGISTRY_PATH.open("a") as registry,
          DROPPED_PATH.open("a") as dropped):
        for i, paper_id in enumerate(pending, start=1):
            paper = corpus[paper_id]
            fulltext = paper_text(paper)
            if fulltext is None:
                print(f"{paper_id}: PDF download failed", file=sys.stderr)
                continue
            text, text_source, pages = fulltext
            try:
                extraction = ask_json(args.model,
                                      EXTRACT_PROMPT.substitute(text=text),
                                      Extraction)
            except ValidationError as e:
                print(f"{paper_id}: unparseable reply: {e}", file=sys.stderr)
                continue

            if not extraction.reports_results or not extraction.benchmarks:
                reason = ("no results reported"
                          if not extraction.reports_results
                          else "no benchmarks extracted")
                dropped.write(json.dumps({"id": paper_id,
                                          "reason": reason}) + "\n")
                dropped.flush()
                print(f"[{i}/{len(pending)}] {paper_id}: dropped ({reason})")
                continue

            for benchmark in extraction.benchmarks:
                for name, reason in attach_pages(benchmark, pages):
                    dropped.write(json.dumps({
                        "id": paper_id,
                        "benchmark": benchmark.benchmark_name,
                        "field": name,
                        "reason": reason,
                    }) + "\n")
                record = BenchmarkRecord(
                    **benchmark.model_dump(),
                    paper_id=paper_id,
                    title=paper["title"],
                    venue=paper["venue"],
                    track=paper["track"],
                    year=paper["year"],
                    url=paper["pdf_url"],
                    text_source=text_source,
                )
                registry.write(record.model_dump_json() + "\n")
            registry.flush()
            dropped.flush()
            print(f"[{i}/{len(pending)}] {paper_id}: "
                  f"{len(extraction.benchmarks)} benchmark(s), "
                  f"text from {text_source}")


if __name__ == "__main__":
    main()
