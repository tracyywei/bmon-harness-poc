import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from string import Template

import litellm
import requests
from pydantic import BaseModel, ValidationError

from screen import WEB_CORPUS_PATH, read_corpus

QUERIES = [
    "new benchmark for evaluating large language models",
    "new benchmark for evaluating vision-language models",
    "new benchmark for LLM reasoning",
    "new benchmark for LLM code generation",
    "new benchmark for LLM agents and tool use",
    "new benchmark for LLM safety",
    "new multilingual or cultural benchmark for LLMs",
]

SEARCH_PROMPT = Template("""\
Search the web for research papers that introduce a new benchmark matching: \
$query

List up to $n distinct papers. Prefer arXiv links. Respond with only a JSON \
object of the form:
{"papers": [{"title": "<paper title>", "url": "<link to the paper>"}]}""")

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})")

litellm.drop_params = True


class Candidate(BaseModel):
    title: str
    url: str = ""


class SearchResult(BaseModel):
    papers: list[Candidate]


def norm_title(title):
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())


def search(model, query, n):
    response = litellm.completion(
        model=model,
        messages=[{"role": "user",
                   "content": SEARCH_PROMPT.substitute(query=query, n=n)}],
        web_search_options={"search_context_size": "medium"},
    )
    content = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    return SearchResult.model_validate_json(
        match.group(0) if match else content).papers


def arxiv_lookup(candidate):
    match = ARXIV_ID.search(candidate.url)
    if match:
        params = {"id_list": match.group(1)}
    else:
        words = re.sub(r"[^A-Za-z0-9]+", " ", candidate.title).strip()
        params = {"search_query": f'ti:"{words}"', "max_results": 5}
    time.sleep(3)
    try:
        response = requests.get(ARXIV_API, params=params, timeout=30)
        response.raise_for_status()
    except requests.RequestException:
        return None
    for entry in ET.fromstring(response.content).findall("a:entry", ATOM):
        title = " ".join(entry.findtext("a:title", "", ATOM).split())
        if not match and norm_title(title) != norm_title(candidate.title):
            continue
        arxiv_id = re.sub(r"v\d+$", "", entry.findtext("a:id", "", ATOM).rsplit("/", 1)[-1])
        if not arxiv_id:
            continue
        return {
            "arxiv_id": arxiv_id,
            "title": title,
            "abstract": " ".join(entry.findtext("a:summary", "", ATOM).split()),
            "year": int(entry.findtext("a:published", "0", ATOM)[:4]),
        }
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="litellm model with web search support")
    parser.add_argument("--query", action="append",
                        help="search query (repeatable); defaults to QUERIES")
    parser.add_argument("--per-query", type=int, default=20,
                        help="papers to request per query")
    args = parser.parse_args()

    known = read_corpus()
    seen_titles = {norm_title(r["title"]) for r in known}
    seen_ids = {r["id"] for r in known}

    added = 0
    WEB_CORPUS_PATH.parent.mkdir(exist_ok=True)
    with WEB_CORPUS_PATH.open("a") as out:
        for query in args.query or QUERIES:
            try:
                candidates = search(args.model, query, args.per_query)
            except (ValidationError, litellm.exceptions.APIError) as e:
                print(f"{query!r}: search failed: {e}", file=sys.stderr)
                continue
            for c in candidates:
                if norm_title(c.title) in seen_titles:
                    continue
                paper = arxiv_lookup(c)
                if paper is None:
                    print(f"  no arXiv match: {c.title}", file=sys.stderr)
                    continue
                record_id = f"arxiv:{paper['arxiv_id']}"
                if (record_id in seen_ids
                        or norm_title(paper["title"]) in seen_titles):
                    continue
                seen_ids.add(record_id)
                seen_titles.update({norm_title(paper["title"]),
                                    norm_title(c.title)})
                out.write(json.dumps({
                    "id": record_id,
                    "source": "web",
                    "venue": "arXiv",
                    "track": "preprint",
                    "year": paper["year"],
                    "title": paper["title"],
                    "abstract": paper["abstract"],
                    "pdf_url": f"https://arxiv.org/pdf/{paper['arxiv_id']}",
                    "query": query,
                    "found_url": c.url,
                }, ensure_ascii=False) + "\n")
                out.flush()
                added += 1
                print(f"  + {record_id}: {paper['title']}")
            print(f"{query!r}: {len(candidates)} candidates")
    print(f"Added {added} papers to {WEB_CORPUS_PATH}")


if __name__ == "__main__":
    main()
