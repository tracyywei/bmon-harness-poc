from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from bmon import stages
from bmon.schemas import Benchmark, Record, Status

FILE = "reviews.json"
OVERTURNABLE = (Status.NEEDS_REVIEW, Status.REFUTED)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def by(entry: dict) -> str:
    return entry.get("by") or "human"


def load(out: Path) -> dict[str, dict]:
    f = out / FILE
    return json.loads(f.read_text()) if f.exists() else {}


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def save(out: Path, reviews: dict[str, dict]) -> None:
    write_json(out / FILE, dict(sorted(reviews.items())))


def load_records(out: Path) -> list[Record]:
    f = out / "claims.jsonl"
    return [Record.model_validate_json(x) for x in f.read_text().splitlines() if x] if f.exists() else []


def apply(records: list[Record], reviews: dict[str, dict]) -> list[Record]:
    out = []
    for r in records:
        rv = reviews.get(r.claim_id)
        if rv is None:
            out.append(r)
        elif rv["decision"] == "accept":
            r = r.model_copy(deep=True)
            if r.status in OVERTURNABLE:
                r.status = Status.ACCEPTED
            if rv.get("method"):
                r.method_as_extracted = r.method_as_extracted or r.claim.method
                r.claim.method = rv["method"]
            out.append(r)
    return out


def annotate(boards: list[dict], reviews: dict[str, dict], records: list[Record]) -> list[dict]:
    method = {r.claim_id: r.claim.method for r in records}
    for b in boards:
        for row in b["rows"]:
            rv = reviews.get(row["claim_id"])
            if rv is None:
                continue
            mark = {"decision": rv["decision"], "by": by(rv)}
            if rv.get("method") and method.get(row["claim_id"]) not in (None, rv["method"]):
                mark["renamed_from"] = method[row["claim_id"]]
            if rv.get("note"):
                mark["note"] = rv["note"]
            row["review"] = mark
    return boards


def ranked(b: Benchmark, records: list[Record], reviews: dict[str, dict]) -> list[dict]:
    return annotate(stages.rank(b, apply(records, reviews)), reviews, records)
