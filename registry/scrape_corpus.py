"""Scrape candidate LLM benchmark papers from OpenReview and the ACL Anthology.

Collects accepted 2021-2025 papers from the ICLR, ICML and NeurIPS main
conferences, the NeurIPS Datasets and Benchmarks track, and the ACL, EMNLP
and NAACL main volumes (Findings excluded). Papers matching every keyword
group are written to data/corpus.jsonl.

ICML 2021 and 2022 are not hosted on OpenReview and are not covered.
"""

import gzip
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

import arxiv
import openreview
import pymupdf
import requests
from acl_anthology import Anthology

DATA_DIR = Path(__file__).parent / "data"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"

OPENREVIEW_USERNAME = os.environ.get("OPENREVIEW_USERNAME")
OPENREVIEW_PASSWORD = os.environ.get("OPENREVIEW_PASSWORD")

OPENREVIEW_VENUES = ["ICLR.cc", "ICML.cc", "NeurIPS.cc"]
ACL_VENUES = ["emnlp", "acl", "naacl"]
YEARS = range(2021, 2026)
ACL_MAIN_VOLUME_IDS = {"main", "long", "short"}

# Each inner list is OR; the outer list is AND
KEYWORD_GROUPS = [
    [r"benchmark"],
    [r"\bllms?\b", r"language models?", r"\bgpt", r"\bchatbots?\b"],
]
KEYWORD_GROUPS = [[re.compile(t) for t in g] for g in KEYWORD_GROUPS]
OPENREVIEW_FIELDS = ("keywords", "primary_area", "title", "abstract")


def login_with_retry(make_client):
    """Calls make_client, waiting out one OpenReview login rate limit."""
    try:
        return make_client()
    except openreview.OpenReviewException as e:
        error = e.args[0] if e.args else None
        if not isinstance(error, dict) or error.get("status") != 429:
            raise
        reset_time = error.get("details", {}).get("resetTime")
        if reset_time is None:
            raise
        wait = (datetime.fromisoformat(reset_time)
                - datetime.now(timezone.utc)).total_seconds()
        print(f"OpenReview login rate-limited; waiting {max(wait, 0):.0f}s")
        time.sleep(max(wait, 0) + 1)
        return make_client()


@cache
def openreview_clients():
    """Returns logged-in (v2, v1) OpenReview API clients."""
    if not (OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD):
        raise SystemExit("Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD "
                         "to scrape OpenReview.")
    client = login_with_retry(lambda: openreview.api.OpenReviewClient(
        baseurl="https://api2.openreview.net",
        username=OPENREVIEW_USERNAME,
        password=OPENREVIEW_PASSWORD,
    ))
    client_v1 = login_with_retry(lambda: openreview.Client(
        baseurl="https://api.openreview.net",
        username=OPENREVIEW_USERNAME,
        password=OPENREVIEW_PASSWORD,
    ))
    return client, client_v1


def matches_keywords(text):
    return all(any(p.search(text) for p in group) for group in KEYWORD_GROUPS)


def get_conference_year(conference_id):
    years = [str(i) for i in range(2010, 2028)]
    for part in conference_id.split("/"):
        if part in years:
            return int(part)
    return None


def field(note, name):
    v = (note.content or {}).get(name)
    if isinstance(v, dict) and "value" in v:   # v2 wraps values
        v = v["value"]
    return v


def note_text(note):
    parts = []
    for f in OPENREVIEW_FIELDS:
        v = field(note, f)
        if v is not None:
            parts.append(" ".join(v) if isinstance(v, list) else str(v))
    return " ".join(parts).lower()


def openreview_venue_ids(client):
    """Returns main-conference and Datasets and Benchmarks venue IDs in
    YEARS."""
    venue_ids = []
    for v_id in client.get_groups("venues")[0].members:
        if "Conference" not in v_id and "Datasets_and_Benchmarks" not in v_id:
            continue
        if not any(venue in v_id for venue in OPENREVIEW_VENUES):
            continue
        if get_conference_year(v_id) in YEARS:
            venue_ids.append(v_id)
    return venue_ids


def accepted_notes(venue_id):
    """Returns (accepted notes, API version) for a venue."""
    client, client_v1 = openreview_clients()
    try:
        group = client.get_group(venue_id)
    except openreview.OpenReviewException:
        return [], None

    if group.domain:
        return client.get_all_notes(content={"venueid": venue_id}), "v2"

    match = re.search(
        r"BLIND_SUBMISSION_ID\s*=\s*['\"]([^'\"]*)['\"]", group.web or ""
    )
    if not match:
        return [], "v1"
    notes = client_v1.get_all_notes(invitation=match.group(1))
    return [n for n in notes if field(n, "venueid") == venue_id], "v1"


def scrape_openreview():
    client, _ = openreview_clients()
    records = []
    for venue_id in openreview_venue_ids(client):
        notes, ver = accepted_notes(venue_id)
        matched = [n for n in notes if matches_keywords(note_text(n))]
        print(f"{venue_id}: {len(notes)} accepted, {len(matched)} matched")
        track = (
            "datasets_and_benchmarks"
            if "Datasets_and_Benchmarks" in venue_id else "main"
        )
        for note in matched:
            records.append({
                "id": note.id,
                "source": f"openreview-{ver}",
                "venue": venue_id.split(".cc")[0],
                "track": track,
                "year": get_conference_year(venue_id),
                "title": field(note, "title"),
                "abstract": field(note, "abstract"),
                "pdf_url": f"https://openreview.net/pdf?id={note.id}",
            })
        time.sleep(0.1 if ver == "v2" else 2)
    return records


def scrape_acl():
    anthology = Anthology.from_repo()
    records = []
    for venue_name in ACL_VENUES:
        for year in YEARS:
            collection = anthology.get_collection(f"{year}.{venue_name}")
            if collection is None:
                continue
            matched = 0
            for volume in collection.volumes():
                if volume.id not in ACL_MAIN_VOLUME_IDS:
                    continue
                for paper in volume.papers():
                    if paper.is_frontmatter or paper.is_deleted:
                        continue
                    title = str(paper.title) if paper.title else ""
                    abstract = str(paper.abstract) if paper.abstract else ""
                    if not matches_keywords(f"{title} {abstract}".lower()):
                        continue
                    matched += 1
                    records.append({
                        "id": paper.full_id,
                        "source": "acl",
                        "venue": venue_name.upper(),
                        "track": "main",
                        "year": year,
                        "title": title,
                        "abstract": abstract,
                        "pdf_url": (
                            f"https://aclanthology.org/{paper.full_id}.pdf"
                        ),
                    })
            print(f"{year}.{venue_name}: {matched} matched")
    return records


def pdf_pages(record):
    """Downloads a corpus record's PDF and returns the text of each page, or
    None if the download fails."""
    if not record["source"].startswith("openreview"):
        try:
            response = requests.get(record["pdf_url"], timeout=30)
            response.raise_for_status()
        except requests.RequestException:
            return None
        pdf_bytes = response.content
    else:
        client, client_v1 = openreview_clients()
        c = client if record["source"] == "openreview-v2" else client_v1
        try:
            pdf_bytes = c.get_pdf(record["id"])
        except openreview.OpenReviewException:
            return None
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        return [page.get_text() for page in doc]


def normalize_title(title):
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


@cache
def arxiv_client():
    return arxiv.Client()


def find_arxiv_id(title):
    """Returns the arXiv ID of the paper whose title matches exactly after
    normalization, or None."""
    if not title:
        return None
    phrase = re.sub(r"[\"\\]", " ", title)
    search = arxiv.Search(query=f'ti:"{phrase}"', max_results=5)
    try:
        results = list(arxiv_client().results(search))
    except (arxiv.ArxivError, requests.RequestException):
        return None
    for result in results:
        if normalize_title(result.title) == normalize_title(title):
            return re.sub(r"v\d+$", "", result.get_short_id())
    return None


def arxiv_latex(arxiv_id):
    """Downloads an arXiv paper's source and returns it flattened into one
    LaTeX document with latexpand, or None if no LaTeX source is
    available."""
    try:
        response = requests.get(f"https://arxiv.org/e-print/{arxiv_id}",
                                timeout=60)
        response.raise_for_status()
    except requests.RequestException:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        try:
            with tarfile.open(fileobj=io.BytesIO(response.content)) as tar:
                tar.extractall(root, filter="data")
        except tarfile.TarError:
            try:
                source = gzip.decompress(response.content)
            except OSError:
                return None
            (root / "main.tex").write_bytes(source)
        mains = [
            path for path in root.rglob("*.tex")
            if "\\documentclass" in path.read_text(errors="ignore")
        ]
        if not mains:
            return None
        try:
            result = subprocess.run(
                ["latexpand", mains[0].name], cwd=mains[0].parent,
                capture_output=True, text=True, errors="ignore", timeout=60,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout or None


def paper_text(record):
    """Returns (text, text_source, pages) for a corpus record: the arXiv
    LaTeX source if available, otherwise the PDF text with [page N] markers.
    pages holds the PDF text of each page. Returns None if the PDF download
    fails."""
    pages = pdf_pages(record)
    if pages is None:
        return None
    arxiv_id = find_arxiv_id(record["title"])
    latex = arxiv_latex(arxiv_id) if arxiv_id else None
    if latex:
        return latex, "arxiv", pages
    text = "\n".join(
        f"[page {i}]\n{page}" for i, page in enumerate(pages, start=1)
    )
    return text, "pdf", pages


def main():
    records = scrape_openreview() + scrape_acl()
    DATA_DIR.mkdir(exist_ok=True)
    with CORPUS_PATH.open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} papers to {CORPUS_PATH}")


if __name__ == "__main__":
    main()
