from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from bmon.schemas import Benchmark, Record, Registry, Status


class Counters:
    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.counts: dict[str, Counter] = defaultdict(Counter)
            self.seconds: dict[str, float] = defaultdict(float)

    def add(self, stage: str, name: str, n: int = 1) -> None:
        with self._lock:
            self.counts[stage][name] += n

    def time(self, stage: str, seconds: float) -> None:
        with self._lock:
            self.seconds[stage] += seconds

    def snapshot(self) -> dict:
        with self._lock:
            return {"counts": {s: dict(sorted(c.items())) for s, c in sorted(self.counts.items())},
                    "seconds": {s: round(v, 3) for s, v in sorted(self.seconds.items())}}


COUNTERS = Counters()


def count(stage: str, name: str, n: int = 1) -> None:
    COUNTERS.add(stage, name, n)


@contextmanager
def timed(stage: str, counters: Counters | None = None):
    start = time.monotonic()
    try:
        yield
    finally:
        (counters or COUNTERS).time(stage, time.monotonic() - start)


def _ratio(a: float, z: float) -> float | None:
    return round(a / z, 6) if z else None


def _llm_view(u: dict) -> dict:
    keep = ("calls", "cache_hits", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cost_usd", "seconds",
            "http_errors", "parse_errors")
    return {k: (round(u[k], 6) if isinstance(u.get(k), float) else u.get(k, 0)) for k in keep}


def stage_view(usage: dict | None, counters: dict | None) -> dict:
    out: dict[str, dict] = {}
    counters = counters or {}
    for name, secs in (counters.get("seconds") or {}).items():
        out.setdefault(name, {})["seconds"] = secs
    for name, cs in (counters.get("counts") or {}).items():
        out.setdefault(name, {})["counts"] = cs
    for name, u in ((usage or {}).get("stages") or {}).items():
        top = name.split(".")[0]
        st = out.setdefault(top, {})
        agg = st.setdefault("llm", {})
        for k, v in _llm_view(u).items():
            agg[k] = round(agg.get(k, 0) + v, 6) if isinstance(v, float) else agg.get(k, 0) + v
        st.setdefault("steps", {})[name] = _llm_view(u)
    return dict(sorted(out.items()))


def summarize(b: Benchmark, records: list[Record], boards: list[dict], usage: dict | None = None,
              counters: dict | None = None, reviews: dict[str, dict] | None = None) -> dict:
    from bmon import reviews as rv
    from bmon.stages import IGNORED_ERRORS, verdict_status

    extracted = records
    records = rv.apply(extracted, reviews) if reviews else extracted
    kept = {r.claim_id for r in records}
    rejected = [r for r in extracted if r.claim_id not in kept]
    status = Counter(r.status.value for r in records)
    status_of = {r.claim_id: r.status for r in records}
    passed = [r for r in extracted if r.status != Status.FAILED_CHECKS]
    verified = [r for r in extracted if r.verdict is not None]
    skipped = [r for r in extracted if r.verify_skipped]
    rows = [x for bd in boards for x in bd["rows"] if x.get("origin") != "registry"]
    reg_rows = [x for bd in boards for x in bd["rows"] if x.get("origin") == "registry"]
    ranked_ids = {x["claim_id"] for x in rows}
    copies = sum(len(x.get("also_reported_by") or []) for bd in boards for x in bd["rows"])
    review = [r for r in records if r.status == Status.NEEDS_REVIEW]
    review_why = Counter()
    for r in review:
        if r.verify_skipped:
            review_why["flag_only"] += 1
        elif r.verdict is None:
            review_why["no_verdict"] += 1
        elif verdict_status(r.verdict) == Status.ACCEPTED:
            review_why["flag_only"] += 1
        else:
            review_why["verifier_unsure"] += 1
    renamed = [r for r in extracted if r.method_as_extracted not in (None, r.claim.method)]
    n_claims, total_cost = len(extracted), ((usage or {}).get("total") or {}).get("cost_usd", 0.0)
    per_paper: dict[str, dict] = {}
    for r in extracted:
        p = per_paper.setdefault(r.paper_id, {"claims": 0, "tables": set(), **dict.fromkeys(s.value for s in Status),
                                              "rejected_by_review": None})
        p["claims"] += 1
        p["tables"].add(r.claim.table_id)
        k = status_of[r.claim_id].value if r.claim_id in status_of else "rejected_by_review"
        p[k] = (p[k] or 0) + 1
    paper_usage = (usage or {}).get("papers") or {}
    for pid, p in per_paper.items():
        p["tables"] = len(p["tables"])
        p["ranked_rows"] = sum(x["paper_id"] == pid for x in rows)
        for k in list(p):
            if p[k] is None:
                del p[k]
        if pid in paper_usage:
            p["cost_usd"] = round(paper_usage[pid].get("cost_usd", 0.0), 6)
            p["llm_calls"] = paper_usage[pid].get("calls", 0)
    lost = {
        "failed_checks": dict(Counter(f for r in extracted for f in r.failed_checks).most_common()),
        "refuted_by_error": dict(Counter(e.value for r in records if r.status == Status.REFUTED
                                         for e in r.verdict.errors if e not in IGNORED_ERRORS).most_common()),
        "copies_dropped_on_boards": copies,
        "passed_but_unranked": sum(r.status in (Status.ACCEPTED, Status.NEEDS_REVIEW) and r.claim_id not in ranked_ids
                                   for r in records),
    }
    out = {
        "benchmark": b.id,
        "funnel": {
            "papers_with_claims": len(per_paper),
            "papers_with_ranked_rows": len({x["paper_id"] for x in rows}),
            "tables_with_claims": len({(r.paper_id, r.claim.table_id) for r in extracted}),
            "claims_extracted": n_claims,
            "claims_passed_checks": len(passed),
            "claims_verified": len(verified),
            "claims_accepted": status.get("accepted", 0),
            "claims_needs_review": status.get("needs_review", 0),
            "claims_refuted": status.get("refuted", 0),
            "claims_failed_checks": status.get("failed_checks", 0),
            "claims_rejected_by_review": len(rejected),
            "ranked_rows": len(rows),
        },
        "rates": {
            "pass_checks": _ratio(len(passed), n_claims),
            "accept_given_verified": _ratio(sum(status_of.get(r.claim_id) == Status.ACCEPTED for r in verified),
                                            len(verified)),
            "refute_given_verified": _ratio(sum(status_of.get(r.claim_id) == Status.REFUTED for r in verified),
                                            len(verified)),
            "ranked_per_claim": _ratio(len(rows), n_claims),
        },
        "losses": lost,
        "verifier": {
            "skipped": bool(skipped) and not verified,
            "claims_skipped": len(skipped),
            "errors_named": dict(Counter(e.value for r in verified for e in r.verdict.errors).most_common()),
            "supported": sum(r.verdict.supported for r in verified),
            "needs_review_why": dict(review_why),
        },
        "fields": {
            "methods_renamed_by_identify": len(renamed),
            "backbone_source": dict(Counter((r.backbone_source.value if r.backbone_source else None) for r in extracted)),
            "backbone_blank": sum(not r.claim.backbone for r in extracted),
            "generic_method_flagged": sum("generic_method_name" in r.review_flags for r in extracted),
            "multi_score_cells": sum(r.claim.part > 0 for r in extracted),
            "aggregate_cells": sum(bool(r.aggregate_of) for r in extracted),
            "non_official_protocol": sum(bool(r.claim.protocol and not r.claim.protocol.official) for r in extracted),
            "split_stated": sum(bool(r.claim.split) for r in extracted),
            "subset_stated": sum(bool(r.claim.subset) for r in extracted),
        },
        "boards": {
            "n": len(boards),
            "with_citing_rows": sum(any(x.get("origin") != "registry" for x in bd["rows"]) for bd in boards),
            "single_row": sum(len(bd["rows"]) == 1 for bd in boards),
            "with_backbone": sum(bool(bd["key"].get("backbone")) for bd in boards),
            "non_official_protocol": sum(bool(bd["key"].get("protocol")) for bd in boards),
            "registry_rows": len(reg_rows),
            "rows_needs_review": sum(bool(x.get("needs_review")) for x in rows),
            "rows_conflict": sum(bool(x.get("conflict")) for bd in boards for x in bd["rows"]),
            "split_source": dict(Counter(x.get("split_source") for x in rows)),
            "subset_source": dict(Counter(x.get("subset_source") for x in rows)),
        },
        "per_paper": dict(sorted(per_paper.items())),
    }
    if reviews:
        before = {r.claim_id: r.status for r in extracted}
        applied = {cid: d for cid, d in reviews.items() if cid in before}
        out["reviews"] = {
            "decisions": len(applied),
            "by": dict(Counter(rv.by(d) for d in applied.values())),
            "accepted": dict(Counter(f"{before[cid].value}->accepted" for cid, d in applied.items()
                                     if d["decision"] == "accept" and before[cid] in rv.OVERTURNABLE)),
            "accepted_unchanged": sum(d["decision"] == "accept" and before[cid] not in rv.OVERTURNABLE
                                      for cid, d in applied.items()),
            "rejected": dict(Counter(before[r.claim_id].value for r in rejected)),
            "renamed": sum(bool(d.get("method")) for d in applied.values() if d["decision"] == "accept"),
            "not_in_claims": len(reviews) - len(applied),
        }
    if usage:
        t = usage.get("total") or {}
        out["cost"] = {
            "total_usd": round(total_cost, 6),
            "llm_calls": t.get("calls", 0),
            "cache_hit_rate": _ratio(t.get("cache_hits", 0), t.get("calls", 0)),
            "usd_per_claim": _ratio(total_cost, n_claims),
            "usd_per_accepted_claim": _ratio(total_cost, status.get("accepted", 0)),
            "usd_per_ranked_row": _ratio(total_cost, len(rows)),
            "tokens_per_claim": _ratio(t.get("prompt_tokens", 0) + t.get("completion_tokens", 0), n_claims),
            "wasted_on_parse_errors": t.get("parse_errors", 0),
            "llm_seconds": round(t.get("seconds", 0.0), 3),
        }
    out["stages"] = stage_view(usage, counters)
    return out


def compare_verifier(records: list[Record], boards: list[dict], boards_without: list[dict]) -> dict:
    by_id = {r.claim_id: r for r in records}

    def rows(bds):
        return [x for bd in bds for x in bd["rows"] if x.get("origin") != "registry"]

    with_ids = {x["claim_id"] for x in rows(boards)}
    only = [x["claim_id"] for x in rows(boards_without) if x["claim_id"] not in with_ids]
    errors = Counter(e.value for cid in only if (r := by_id.get(cid)) and r.verdict for e in r.verdict.errors)
    return {
        "rows_with": len(rows(boards)), "rows_without": len(rows(boards_without)),
        "boards_with": len(boards), "boards_without": len(boards_without),
        "ranked_only_without": len(only),
        "refuted_ranked_by_error": dict(errors.most_common()),
        "review_with": sum(bool(x.get("needs_review")) for x in rows(boards)),
        "review_without": sum(bool(x.get("needs_review")) for x in rows(boards_without)),
        "claims_ranked_only_without": only,
    }


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def git_state(root: Path | None = None) -> dict:
    root = root or Path(__file__).resolve().parents[2]

    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if dirty is None else bool(dirty)}


def prompt_hashes() -> dict[str, str]:
    from bmon import prompts

    return {k: _sha(v) for k, v in sorted(vars(prompts).items()) if k.isupper() and isinstance(v, str)}


def run_info(b: Benchmark, argv: list[str], registry_text: str, flags: dict) -> dict:
    from bmon import llm

    return {
        "benchmark": b.id,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": argv,
        "flags": flags,
        "models": {k: getattr(llm, k) for k in ("EXTRACTOR", "IDENTIFIER", "VERIFIER", "JUDGE", "SEARCHER")},
        "prompts": prompt_hashes(),
        "registry_sha256": _sha(registry_text),
        "benchmark_sha256": _sha(b.model_dump_json()),
        "git": git_state(),
        "python": sys.version.split()[0],
    }


def counters_of(m: dict | None) -> dict | None:
    if not m or not m.get("stages"):
        return None
    st = m["stages"]
    return {"counts": {k: v["counts"] for k, v in st.items() if "counts" in v},
            "seconds": {k: v["seconds"] for k, v in st.items() if "seconds" in v}}


def with_review_usage(out: Path, usage: dict | None) -> dict | None:
    from bmon.llm import merge_usage

    path = out / "agent_usage.json"
    return merge_usage(usage, json.loads(path.read_text())) if path.exists() else usage


def load_run(out: Path) -> tuple[list[Record], list[dict], dict | None]:
    records = [Record.model_validate_json(x) for x in (out / "claims.jsonl").read_text().splitlines() if x]
    boards = json.loads((out / "leaderboards.json").read_text()) if (out / "leaderboards.json").exists() else []
    usage = json.loads((out / "usage.json").read_text()) if (out / "usage.json").exists() else None
    return records, boards, with_review_usage(out, usage)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m bmon.metrics", description="metrics for saved harness runs")
    ap.add_argument("registry")
    ap.add_argument("run", help="a run directory holding <benchmark>/claims.jsonl")
    ap.add_argument("benchmark", help="benchmark id, or 'all'")
    ap.add_argument("--write", action="store_true", help="write <run>/<benchmark>/metrics.posthoc.json")
    a = ap.parse_args(argv)
    reg = Registry.model_validate_json(Path(a.registry).read_text())
    todo = reg.benchmarks if a.benchmark == "all" else [b for b in reg.benchmarks if b.id == a.benchmark]
    for b in todo:
        out = Path(a.run) / b.id
        if not (out / "claims.jsonl").exists():
            print(f"{b.id}: no {out}/claims.jsonl, skipped", file=sys.stderr)
            continue
        records, boards, usage = load_run(out)
        from bmon import reviews
        old = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else None
        m = summarize(b, records, boards, usage, counters_of(old), reviews.load(out))
        if a.write:
            (out / "metrics.posthoc.json").write_text(json.dumps(m, indent=2))
            print(f"{b.id}: wrote {out}/metrics.posthoc.json")
        else:
            print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
