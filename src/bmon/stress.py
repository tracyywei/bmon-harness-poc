from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from bmon import models
from bmon.llm import LLM
from bmon.schemas import Benchmark, Doc, ErrorType, Record, Status, Table
from bmon.stages import OVERALL, canon, cell_id, check, has_overall, verdict_status, verify
from bmon.structure import benchmark_columns, cell_score, cell_values, column_scope

EXPECTED = {
    "row_shift": ErrorType.WRONG_METHOD,
    "ablation_as_full": ErrorType.WRONG_METHOD,
    "wrong_subset": ErrorType.WRONG_SUBSET,
    "wrong_backbone": ErrorType.WRONG_BACKBONE,
    "other_column": ErrorType.WRONG_BENCHMARK,
    "wrong_setting": ErrorType.WRONG_SETTING,
}
KINDS = tuple(EXPECTED)
NO_VERDICT = "no_verdict"

ABLATION = re.compile(r"\s*(?:\(\s*)?(?:w/o|without|wo\.|minus|−|- ?no)\b.*$|\s*\(\s*no\b.*$", re.I)
OTHER_MODELS = ("GPT-4o", "Llama-3.1-70B-Instruct", "Gemini-1.5-Pro", "Claude-3.5-Sonnet")
SIZES = ("1.5b", "3b", "7b", "8b", "14b", "32b", "70b", "72b")


def _clone(r: Record, **claim) -> Record:
    x = r.model_copy(deep=True)
    for k, v in claim.items():
        setattr(x.claim, k, v)
    x.claim_id = f"{x.paper_id}#{cell_id(x.claim)}"
    x.verdict, x.origin, x.failed_checks, x.review_flags = None, None, [], []
    x.status, x.verify_skipped = Status.PENDING, False
    return x


def _label(t: Table, row: int) -> str:
    return next((c.strip() for c in t.rows[row] if c.strip()), "")


def _row_shift(b: Benchmark, t: Table, r: Record, rng: random.Random) -> Record | None:
    c = r.claim
    me = _label(t, c.row)
    options = [i for i in range(len(t.rows)) if i != c.row and c.col < len(t.rows[i])
               and cell_score(t.rows[i][c.col], c.part) is not None and cell_values(t.rows[i][c.col])
               and (lab := _label(t, i)) and models.model_key(lab) not in (models.model_key(me), models.model_key(c.method))]
    if not options:
        return None
    i = rng.choice(options)
    x = _clone(r, row=i, row_label=_label(t, i), score=cell_score(t.rows[i][c.col], c.part))
    x.method_as_extracted = None
    return x


def _ablation_as_full(b: Benchmark, t: Table, r: Record, rng: random.Random) -> Record | None:
    c = r.claim
    if not (ABLATION.search(c.row_label) or ABLATION.search(c.method)):
        return None
    full = ABLATION.sub("", c.method).strip(" -:,(")
    if not full or full == c.method:
        return None
    x = _clone(r, method=full)
    x.method_as_extracted = None
    return x


def _wrong_subset(b: Benchmark, t: Table, r: Record, rng: random.Random) -> Record | None:
    now = canon(r.claim.subset or OVERALL.name, b.subset_terms + [OVERALL])
    if now == OVERALL.name and not has_overall(b):
        now = b.unqualified_subset
    options = [v.name for v in b.subset_terms if v.name != now]
    if not options:
        return None
    return _clone(r, subset=rng.choice(options))


def _wrong_backbone(b: Benchmark, t: Table, r: Record, rng: random.Random) -> Record | None:
    bb = r.claim.backbone
    m = models.parse_model(bb)
    if m and m.size and not m.active and "x" not in m.size:
        sizes = [s for s in SIZES if s != m.size]
        new = re.sub(re.escape(m.size), rng.choice(sizes).upper(), bb, count=1, flags=re.I)
    else:
        new = rng.choice([x for x in OTHER_MODELS if not models.same_model(x, bb)
                          and not models.same_model(x, r.claim.method)])
    if models.same_model(new, bb) or models.same_model(new, r.claim.method):
        return None
    x = _clone(r, backbone=new)
    x.backbone_evidence, x.backbone_source = None, None
    return x


def _other_column(b: Benchmark, t: Table, r: Record, rng: random.Random) -> Record | None:
    c = r.claim
    if not benchmark_columns(b, t):
        return None
    options = [j for j in range(len(t.rows[c.row])) if j != c.col and cell_values(t.rows[c.row][j])
               and cell_score(t.rows[c.row][j], 0) is not None and not column_scope(b, t, c.row, j)]
    if not options:
        return None
    j = rng.choice(options)
    return _clone(r, col=j, part=0, score=cell_score(t.rows[c.row][j], 0), column_header=t.col_header(j))


def _wrong_setting(b: Benchmark, t: Table, r: Record, rng: random.Random) -> Record | None:
    s = r.claim.setting or ""
    if re.search(r"zero[- ]?shot|0[- ]?shot", s, re.I):
        new = re.sub(r"zero[- ]?shot|0[- ]?shot", "5-shot", s, flags=re.I)
    elif m := re.search(r"(\d+)[- ]?shot", s, re.I):
        new = s[:m.start()] + "zero-shot" + s[m.end():]
    elif re.search(r"non[- ]?thinking", s, re.I):
        new = re.sub(r"non[- ]?thinking", "thinking", s, flags=re.I)
    elif re.search(r"thinking", s, re.I):
        new = re.sub(r"thinking", "non-thinking", s, flags=re.I)
    elif re.search(r"\bcot\b", s, re.I):
        new = re.sub(r"\bcot\b", "direct answer", s, flags=re.I)
    else:
        new = "5-shot CoT" if not s else f"{s}, 5-shot CoT"
    return _clone(r, setting=new) if new != s else None


MUTATORS: dict[str, Callable[[Benchmark, Table, Record, random.Random], Record | None]] = {
    "row_shift": _row_shift, "ablation_as_full": _ablation_as_full, "wrong_subset": _wrong_subset,
    "wrong_backbone": _wrong_backbone, "other_column": _other_column, "wrong_setting": _wrong_setting,
}


def mutate(b: Benchmark, doc: Doc, r: Record, kind: str, rng: random.Random) -> Record | None:
    t = next((x for x in doc.tables if x.id == r.claim.table_id), None)
    if t is None or not (0 <= r.claim.row < len(t.rows)) or not (0 <= r.claim.col < len(t.rows[r.claim.row])):
        return None
    m = MUTATORS[kind](b, t, r, rng)
    if m is None or m.claim.model_dump(exclude={"column_header"}) == r.claim.model_dump(exclude={"column_header"}):
        return None
    return m


def plan_round(b: Benchmark, docs: dict[str, Doc], clean: list[Record], rate: float, rng: random.Random,
               kinds: tuple[str, ...] = KINDS) -> list[tuple[str, str, Record]]:
    mutants: dict[str, tuple[str, Record]] = {}
    for r in clean:
        if r.paper_id not in docs or rng.random() >= rate:
            continue
        for kind in rng.sample(kinds, len(kinds)):
            if (m := mutate(b, docs[r.paper_id], r, kind, rng)) is not None:
                mutants[r.claim_id] = (kind, m)
                break
    taken = {m.claim_id for _, m in mutants.values()}
    out: list[tuple[str, str, Record]] = []
    seen: set[str] = set()
    for r in clean:
        if r.paper_id not in docs:
            continue
        if r.claim_id in mutants:
            kind, x = mutants[r.claim_id]
        elif r.claim_id not in taken:
            kind, x = "clean", _clone(r)
        else:
            continue
        if x.claim_id not in seen:
            seen.add(x.claim_id)
            out.append((kind, r.claim_id, x))
    return out


def score_items(b: Benchmark, docs: dict[str, Doc], items: list[tuple[str, str, Record]], verifier: LLM) -> list[dict]:
    by_paper = defaultdict(list)
    for _, _, x in items:
        by_paper[x.paper_id].append(x)
    rule: dict[str, tuple[list[str], list[str]]] = {}
    for pid, rs in by_paper.items():
        check(b, docs[pid], rs)
        for x in rs:
            rule[x.claim_id] = (list(x.failed_checks), list(x.review_flags))
            x.status = Status.PENDING
    for pid, rs in by_paper.items():
        verify(b, docs[pid], rs, verifier, step="stress.verify")
    out = []
    for kind, orig, x in items:
        fails, flags = rule[x.claim_id]
        if x.verdict is None:
            v_status = NO_VERDICT
            pipeline = Status.FAILED_CHECKS.value if fails else NO_VERDICT
        else:
            v = verdict_status(x.verdict)
            v_status = v.value
            pipeline = (Status.FAILED_CHECKS if fails else Status.NEEDS_REVIEW
                        if v == Status.ACCEPTED and flags else v).value
        out.append({"kind": kind, "original": orig, "claim_id": x.claim_id, "failed_checks": fails,
                    "review_flags": flags, "verifier_status": v_status, "pipeline_status": pipeline,
                    "errors": [e.value for e in x.verdict.errors] if x.verdict else [],
                    "explanation": x.verdict.explanation if x.verdict else None, "claim": x.claim.model_dump(mode="json")})
    return out


def report(results: list[dict]) -> dict:
    def rate(a, z):
        return round(a / z, 4) if z else None

    out: dict = {"kinds": {}}
    for kind in [*KINDS, "clean"]:
        rs = [x for x in results if x["kind"] == kind]
        if not rs:
            continue
        v = Counter(x["verifier_status"] for x in rs)
        p = Counter(x["pipeline_status"] for x in rs)
        judged = len(rs) - v[NO_VERDICT]
        decided = len(rs) - p[NO_VERDICT]
        rules = sum(bool(x["failed_checks"]) for x in rs)
        row = {"n": len(rs),
               "verifier_judged": judged,
               "verifier_no_verdict": rate(v[NO_VERDICT], len(rs)),
               "caught_by_rules": rate(rules, len(rs)),
               "verifier_refuted": rate(v["refuted"], judged),
               "verifier_needs_review": rate(v["needs_review"], judged),
               "verifier_accepted": rate(v["accepted"], judged),
               "pipeline": {k: rate(n, len(rs)) for k, n in sorted(p.items())},
               "failed_checks": dict(Counter(f for x in rs for f in x["failed_checks"]).most_common()),
               "errors_named": dict(Counter(e for x in rs for e in x["errors"]).most_common())}
        if kind == "clean":
            row["false_refutation"] = rate(v["refuted"], judged)
            row["false_rejection"] = rate(sum(x["pipeline_status"] in ("refuted", "failed_checks") for x in rs), decided)
            out["clean"] = row
            continue
        exp = EXPECTED[kind].value
        row["expected_error"] = exp
        row["caught_by_verifier"] = rate(v["refuted"] + v["needs_review"], judged)
        row["caught_by_pipeline"] = rate(decided - p["accepted"], decided)
        row["named_expected_error"] = rate(sum(exp in x["errors"] for x in rs), judged)
        out["kinds"][kind] = row
    muts = [x for x in results if x["kind"] != "clean"]
    judged = [x for x in muts if x["verifier_status"] != NO_VERDICT]
    decided = [x for x in muts if x["pipeline_status"] != NO_VERDICT]
    out["mutants"] = {"n": len(muts), "verifier_judged": len(judged),
                      "verifier_no_verdict": rate(len(muts) - len(judged), len(muts)),
                      "caught_by_rules": rate(sum(bool(x["failed_checks"]) for x in muts), len(muts)),
                      "caught_by_verifier": rate(sum(x["verifier_status"] != "accepted" for x in judged), len(judged)),
                      "caught_by_pipeline": rate(sum(x["pipeline_status"] != "accepted" for x in decided), len(decided))}
    return out


def run_stress(b: Benchmark, docs: dict[str, Doc], clean: list[Record], verifier: LLM, rate: float = 0.3,
               rounds: int = 1, seed: int = 0, kinds: tuple[str, ...] = KINDS) -> tuple[dict, list[dict]]:
    results = []
    for k in range(rounds):
        rng = random.Random(seed + k)
        items = plan_round(b, docs, clean, rate, rng, kinds)
        for x in score_items(b, docs, items, verifier):
            results.append({"round": k, **x})
    rep = report(results)
    rep["config"] = {"rate": rate, "rounds": rounds, "seed": seed, "kinds": list(kinds), "clean_claims": len(clean),
                     "papers": len({r.paper_id for r in clean if r.paper_id in docs})}
    return rep, results


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    from bmon.latex import fetch_arxiv
    from bmon.llm import CACHE, USAGE, VERIFIER, make_llm
    from bmon.local import local_corpus
    from bmon.reviews import load_records
    from bmon.schemas import Paper, Registry

    ap = argparse.ArgumentParser(prog="python -m bmon.stress", description="verifier error injection on a saved run")
    ap.add_argument("registry")
    ap.add_argument("benchmark")
    ap.add_argument("--run", required=True, help="a run directory holding <benchmark>/claims.jsonl")
    ap.add_argument("--out", default="out/stress")
    ap.add_argument("--local", nargs="+", metavar="DIR", help="read papers from local folders instead of arXiv")
    ap.add_argument("--claims", nargs="+", metavar="ID", help="only these accepted claims (default: all accepted)")
    ap.add_argument("--rate", type=float, default=0.3, help="fraction of clean claims replaced by a mutant per round")
    ap.add_argument("--rounds", type=int, default=1, help="independent mutation rounds (seeds seed .. seed+rounds-1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args(argv)
    reg = Registry.model_validate_json(Path(a.registry).read_text())
    b = next((x for x in reg.benchmarks if x.id == a.benchmark), None)
    if b is None:
        raise SystemExit(f"no benchmark {a.benchmark!r} in {a.registry}")
    records = load_records(Path(a.run) / b.id)
    clean = [r for r in records if r.status == Status.ACCEPTED and (not a.claims or r.claim_id in a.claims)]
    if not clean:
        raise SystemExit("no accepted claims to mutate")
    load_dotenv()
    fetch = local_corpus(*map(Path, a.local))[1] if a.local else (lambda p: fetch_arxiv(p.arxiv_id))
    docs = {}
    for pid in dict.fromkeys(r.paper_id for r in clean):
        r = next(x for x in clean if x.paper_id == pid)
        p = Paper(paper_id=pid, title=r.paper_title, date=r.paper_date,
                  arxiv_id=pid.removeprefix("arxiv:") if pid.startswith("arxiv:") else None)
        try:
            docs[pid] = fetch(p)
        except Exception as e:  # noqa: BLE001
            print(f"{pid}: not fetched ({type(e).__name__}: {e}), skipped")
    USAGE.reset()
    verifier = make_llm(VERIFIER, cache=None if a.no_cache else CACHE)
    rep, results = run_stress(b, docs, clean, verifier, a.rate, a.rounds, a.seed, tuple(a.kinds))
    out = Path(a.out) / b.id
    out.mkdir(parents=True, exist_ok=True)
    usage = USAGE.summary()
    rep["cost_usd"] = round(usage["total"]["cost_usd"], 6)
    (out / "stress.json").write_text(json.dumps(rep, indent=2))
    (out / "stress_claims.jsonl").write_text("".join(json.dumps(x) + "\n" for x in results))
    (out / "usage.json").write_text(json.dumps(usage, indent=2))
    m = rep["mutants"]
    c = rep.get("clean", {})
    print(f"{b.id}: {m['n']} mutants ({m['n'] - m['verifier_judged']} without a verdict), caught by rules "
          f"{m['caught_by_rules']}, verifier {m['caught_by_verifier']}, "
          f"pipeline {m['caught_by_pipeline']}; clean false refutation {c.get('false_refutation')} "
          f"-> {out}/stress.json (${rep['cost_usd']:.2f})")


if __name__ == "__main__":
    main()
