from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from bmon.graph import build_graph
from bmon import dashboard, metrics, reviews, stages
from bmon.llm import CACHE, EXTRACTOR, IDENTIFIER, JUDGE, SEARCHER, USAGE, VERIFIER, make_llm, merge_usage
from bmon.local import local_corpus
from bmon.schemas import Record, Registry


def write_run(out: Path, b, records: list[Record], boards: list[dict], usage: dict, counters: dict | None,
              info: dict | None = None, log: list[str] | None = None, seen: list[str] | None = None,
              revs: dict[str, dict] | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "claims.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    (out / "leaderboards.json").write_text(json.dumps(boards, indent=2))
    if log is not None:
        (out / "log.txt").write_text("\n".join(log) + "\n")
    if seen is not None:
        (out / "seen.json").write_text(json.dumps(seen))
    (out / "usage.json").write_text(json.dumps(usage, indent=2))
    m = metrics.summarize(b, records, boards, metrics.with_review_usage(out, usage), counters, revs)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    if info is not None:
        (out / "run.json").write_text(json.dumps(info, indent=2))
    return m


def rerank(b, out: Path, no_verify: bool = False) -> str:
    records = reviews.load_records(out)
    usage_path = out / "usage.json"
    usage = metrics.with_review_usage(out, json.loads(usage_path.read_text()) if usage_path.exists() else None)
    old = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else None
    revs = reviews.load(out)
    boards = reviews.ranked(b, records, revs)
    if not no_verify:
        (out / "leaderboards.json").write_text(json.dumps(boards, indent=2))
        m = metrics.summarize(b, records, boards, usage, metrics.counters_of(old), revs)
        (out / "metrics.json").write_text(json.dumps(m, indent=2))
        return f"{b.id}: re-ranked {len(records)} claims -> {len(boards)} leaderboards in {out}/"
    ablated = stages.without_verifier(records)
    boards_nv = stages.rank(b, ablated)
    m = metrics.summarize(b, ablated, boards_nv)
    m["vs_verifier"] = cmp = metrics.compare_verifier(records, stages.rank(b, records), boards_nv)
    (out / "leaderboards.no_verify.json").write_text(json.dumps(boards_nv, indent=2))
    (out / "metrics.no_verify.json").write_text(json.dumps(m, indent=2))
    return (f"{b.id}: without the verifier, {cmp['rows_without']} ranked rows on {cmp['boards_without']} boards "
            f"(with it: {cmp['rows_with']} on {cmp['boards_with']}); {cmp['ranked_only_without']} rows come from claims "
            f"the verifier refuted {cmp['refuted_ranked_by_error']}, {cmp['review_with']} vs {cmp['review_without']} "
            f"rows flagged needs_review -> {out}/leaderboards.no_verify.json")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bmon")
    ap.add_argument("registry")
    ap.add_argument("benchmark", help="benchmark id, or 'all'")
    ap.add_argument("--max-papers", type=int, default=20)
    ap.add_argument("--incremental", action="store_true", help="skip papers seen before; re-rank with prior claims")
    ap.add_argument("--local", nargs="+", metavar="DIR",
                    help="read papers from local folders instead of Semantic Scholar + arXiv (folders of <paper>/meta.json + LaTeX)")
    ap.add_argument("--web", action="store_true",
                    help="also discover papers by web search (resolved to arXiv), on top of Semantic Scholar citations")
    ap.add_argument("--triage", action="store_true",
                    help="LLM triage on title/abstract/citation contexts before fetching (the v1 behaviour); "
                         "off by default because it drops papers whose abstracts never name the benchmark")
    ap.add_argument("--provenance", action="store_true",
                    help="label each ranked claim new_result / rerun / copied / unknown (an extra LLM call per table); "
                         "off by default because ranking does not use the label")
    ap.add_argument("--no-verify", action="store_true",
                    help="the verifier ablation: claims that pass the rule checks are accepted without the verifier "
                         "(needs_review when a rule flags them). With --rerank, applied to the saved claims for free "
                         "and written beside the run's own boards (leaderboards.no_verify.json, metrics.no_verify.json)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--same-papers-as", metavar="DIR",
                    help="process exactly the papers an earlier run saw (DIR/<benchmark>/seen.json), e.g. to compare "
                         "harness versions on one paper set; ignores --max-papers")
    ap.add_argument("--workers", type=int, default=8, help="papers processed in parallel in the per-paper stages")
    ap.add_argument("--no-cache", action="store_true",
                    help=f"always call the LLMs (default: replay answers cached in {CACHE} for identical requests)")
    ap.add_argument("--rerank", action="store_true",
                    help="only rebuild leaderboards.json from the saved claims.jsonl (no LLM or network calls), "
                         "e.g. after editing the registry")
    a = ap.parse_args(argv)
    if a.web and a.local:
        ap.error("--web finds arXiv papers, so it cannot be combined with --local")
    if a.same_papers_as and (a.incremental or a.web):
        ap.error("--same-papers-as fixes the paper set, so it cannot be combined with --incremental or --web")
    reg = Registry.model_validate_json(Path(a.registry).read_text())
    todo = reg.benchmarks if a.benchmark == "all" else [b for b in reg.benchmarks if b.id == a.benchmark]
    if not todo:
        raise SystemExit(f"no benchmark {a.benchmark!r} in {a.registry}")

    if a.rerank:
        for b in todo:
            out = Path(a.out) / b.id
            if not (out / "claims.jsonl").exists():
                print(f"{b.id}: no {out}/claims.jsonl, skipped")
                continue
            print(rerank(b, out, a.no_verify))
        return

    load_dotenv()
    cache = None if a.no_cache else CACHE
    sources = dict(zip(("discover", "fetch"), local_corpus(*map(Path, a.local)))) if a.local else {}
    if a.web:
        search = make_llm(SEARCHER, web=True, cache=None)
        sources["discover"] = lambda b, ex: stages.merge(stages.discover(b, ex), stages.web_discover(b, ex, search))
    pins: dict[str, list[str]] = {}
    if a.same_papers_as:
        for b in todo:
            f = Path(a.same_papers_as) / b.id / "seen.json"
            if not f.exists():
                raise SystemExit(f"--same-papers-as: no {f}")
            pins[b.id] = json.loads(f.read_text())
        found = sources.get("discover", stages.discover)
        sources["discover"] = lambda b, ex: stages.pinned(found(b, ex), pins[b.id])
    max_papers = max(map(len, pins.values()), default=0) if pins else a.max_papers
    graph = build_graph(make_llm(EXTRACTOR, cache=cache), make_llm(VERIFIER, cache=cache), make_llm(JUDGE, cache=cache),
                        identifier=make_llm(IDENTIFIER, cache=cache), max_papers=max_papers, triage=a.triage,
                        workers=a.workers, provenance=a.provenance, verify=not a.no_verify, **sources)
    registry_text = Path(a.registry).read_text()

    for b in todo:
        out = Path(a.out) / b.id
        out.mkdir(parents=True, exist_ok=True)
        prior, seen, prior_usage, prior_log, prior_counters = [], [], None, [], None
        if a.incremental and (out / "claims.jsonl").exists():
            prior = reviews.load_records(out)
            read = {f: (out / f).read_text() for f in ("seen.json", "usage.json", "log.txt", "metrics.json")
                    if (out / f).exists()}
            seen = json.loads(read.get("seen.json", "[]"))
            prior_usage = json.loads(read.get("usage.json", "null"))
            prior_log = read.get("log.txt", "").splitlines()
            prior_counters = metrics.counters_of(json.loads(read.get("metrics.json", "null")))
        USAGE.reset()
        metrics.COUNTERS.reset()
        if prior_counters:
            for stage, counts in prior_counters["counts"].items():
                for name, count in counts.items():
                    metrics.COUNTERS.add(stage, name, count)
            for stage, seconds in prior_counters["seconds"].items():
                metrics.COUNTERS.time(stage, seconds)
        info = metrics.run_info(b, ["bmon", *(sys.argv[1:] if argv is None else argv)], registry_text, vars(a))
        s = graph.invoke({"benchmark": b, "exclude": seen, "prior": prior})
        if b.id in pins and sorted(s.get("seen", [])) != sorted(pins[b.id]):
            missing = sorted(set(pins[b.id]) - set(s.get("seen", [])))
            raise SystemExit(f"{b.id}: incomplete pinned run, missing papers: {missing}")
        records = prior + s.get("records", [])
        info["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        boards = s.get("leaderboards", [])
        if revs := reviews.load(out):
            boards = reviews.ranked(b, records, revs)
        m = write_run(out, b, records, boards, merge_usage(prior_usage, USAGE.summary()), metrics.COUNTERS.snapshot(),
                      info, prior_log + s.get("log", []), s.get("seen", seen), revs)
        print(report(b.id, out, records, boards, m))


def report(bid: str, out: Path, records: list[Record], boards: list[dict], m: dict) -> str:
    n = m["funnel"]["claims_accepted"]
    rows = [row for lb in boards for row in lb["rows"]]
    c = m.get("cost") or {}
    t = USAGE.summary()["total"]
    per_stage = ", ".join(f"{k} ${v['llm']['cost_usd']:.2f}" for k, v in m.get("stages", {}).items()
                          if v.get("llm", {}).get("calls"))
    per_claim = f", ${c['usd_per_accepted_claim']:.4f} per accepted claim" if c.get("usd_per_accepted_claim") else ""
    return (f"{bid}: {len(records)} claims ({n} accepted), {len(boards)} leaderboards, "
            f"{sum(x['needs_review'] for x in rows)} ranked rows flagged needs_review, "
            f"{sum(x['conflict'] for x in rows)} flagged conflict -> {out}/\n"
            f"  LLM: {t['calls']} calls ({t['cache_hits']} cached), {t['prompt_tokens']} prompt + "
            f"{t['completion_tokens']} completion tokens, ${t['cost_usd']:.2f}{per_claim}"
            + (f"\n  by stage: {per_stage}" if per_stage else "")
            + (f"\n  {link}" if (link := dashboard.line(out)) else ""))


if __name__ == "__main__":
    main()
