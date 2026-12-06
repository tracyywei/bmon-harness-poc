import json
import sys
from string import Template

from pydantic import ValidationError

from schema import BenchmarkRecord, Extraction
from scrape_corpus import paper_text
from screen import (DATA_DIR, SCREENED_PATH, ask_json, parse_args,
                    read_corpus, read_jsonl)

REGISTRY_PATH = DATA_DIR / "registry.jsonl"
DROPPED_PATH = DATA_DIR / "dropped.jsonl"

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
{"model": ..., "metric": ..., "score": ..., "split": ...}
- evidence: for each field above that is not null, \
{"quote": "<short verbatim quote>", "page": <page number>}, keyed by the \
field name. Page numbers come from the [page N] markers in the text.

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
"split": "test"}],
   "evidence": {"official_metrics": {"quote": "We report accuracy", \
"page": 4}}}
 ]}""")


def main():
    args = parse_args("""Extract benchmark registry records from the full text of screened papers.

Reads papers marked include in data/screened.jsonl, sends each paper's full
text to an LLM, and appends one record per benchmark to
data/registry.jsonl. Papers that report no results or yield no benchmarks
are logged to data/dropped.jsonl. Papers already in either output are
skipped.
""")
    corpus = {r["id"]: r for r in read_corpus()}
    done = ({r["paper_id"] for r in read_jsonl(REGISTRY_PATH)}
            | {r["id"] for r in read_jsonl(DROPPED_PATH)})
    pending = [s["id"] for s in read_jsonl(SCREENED_PATH)
               if s["include"] and s["id"] not in done][:args.limit]

    with (REGISTRY_PATH.open("a") as registry,
          DROPPED_PATH.open("a") as dropped):
        for i, paper_id in enumerate(pending, start=1):
            paper = corpus[paper_id]
            text = paper_text(paper)
            if text is None:
                print(f"{paper_id}: PDF download failed", file=sys.stderr)
                continue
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
                record = BenchmarkRecord(
                    **benchmark.model_dump(),
                    paper_id=paper_id,
                    title=paper["title"],
                    venue=paper["venue"],
                    track=paper["track"],
                    year=paper["year"],
                    url=paper["pdf_url"],
                )
                registry.write(record.model_dump_json() + "\n")
            registry.flush()
            print(f"[{i}/{len(pending)}] {paper_id}: "
                  f"{len(extraction.benchmarks)} benchmark(s)")


if __name__ == "__main__":
    main()
