import json
import os
import re
import time
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

import openreview
import pymupdf
import requests
from acl_anthology import Anthology

DATA_DIR = Path(__file__).parent / "data"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"


OPENREVIEW_VENUES = ["ICLR.cc", "ICML.cc", "NeurIPS.cc"]
ACL_VENUES = ["emnlp", "acl", "naacl"]
YEARS = range(2021, 2026)
ACL_MAIN_VOLUME_IDS = {"main", "long", "short"}

KEYWORD_GROUPS = [
    [r"benchmark"],
    [r"\bllms?\b", r"language models?", r"\bgpt", r"\bchatbots?\b"],
]
KEYWORD_GROUPS = [[re.compile(t) for t in g] for g in KEYWORD_GROUPS]
OPENREVIEW_FIELDS = ("keywords", "primary_area", "title", "abstract")


def login_with_retry(make_client):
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
    credentials = {key: os.environ.get(f"OPENREVIEW_{key.upper()}") for key in ("username", "password")}
    if not all(credentials.values()):
        raise SystemExit("Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD to scrape OpenReview.")
    client = login_with_retry(lambda: openreview.api.OpenReviewClient(
        baseurl="https://api2.openreview.net",
        **credentials,
    ))
    client_v1 = login_with_retry(lambda: openreview.Client(
        baseurl="https://api.openreview.net",
        **credentials,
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
    if isinstance(v, dict) and "value" in v:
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
    client, client_v1 = openreview_clients()
    try:
        group = client.get_group(venue_id)
    except openreview.OpenReviewException:
        return [], None

    if group.domain:
        return client.get_all_notes(content={"venueid": venue_id}), "v2"

    match = re.search(r"BLIND_SUBMISSION_ID\s*=\s*['\"]([^'\"]*)['\"]", group.web or "")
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
        track = "datasets_and_benchmarks" if "Datasets_and_Benchmarks" in venue_id else "main"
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
                        "pdf_url": f"https://aclanthology.org/{paper.full_id}.pdf",
                    })
            print(f"{year}.{venue_name}: {matched} matched")
    return records


def paper_text(record):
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
        return "\n".join(
            f"[page {i}]\n{page.get_text()}"
            for i, page in enumerate(doc, start=1)
        )


def main():
    records = scrape_openreview() + scrape_acl()
    DATA_DIR.mkdir(exist_ok=True)
    with CORPUS_PATH.open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} papers to {CORPUS_PATH}")


if __name__ == "__main__":
    main()
