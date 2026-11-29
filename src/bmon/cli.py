"""bmon <registry.json> <benchmark-id|all> [--max-papers N] [--incremental] [--local DIR ...] [--rerank]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from bmon.graph import build_graph
from bmon.llm import EXTRACTOR, JUDGE, VERIFIER, make_llm
from bmon.local import local_corpus
from bmon.schemas import Record, Registry, Status
from bmon.stages import rank


def main() -> None:
    ap = argparse.ArgumentParser(prog="bmon")
    ap.add_argument("registry")
    ap.add_argument("benchmark", help="benchmark id, or 'all'")
    ap.add_argument("--max-papers", type=int, default=20)
    ap.add_argument("--incremental", action="store_true", help="skip papers seen before; re-rank with prior claims")
    ap.add_argument("--local", nargs="+", metavar="DIR",
                    help="read papers from local folders instead of Semantic Scholar + arXiv (folders of <paper>/meta.json + LaTeX)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--rerank", action="store_true",
                    help="only rebuild leaderboards.json from the saved claims.jsonl (no LLM or network calls), "
                         "e.g. after editing the registry")
    a = ap.parse_args()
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
            records = [Record.model_validate_json(x) for x in (out / "claims.jsonl").read_text().splitlines() if x]
            boards = rank(b, records)
            (out / "leaderboards.json").write_text(json.dumps(boards, indent=2))
            print(f"{b.id}: re-ranked {len(records)} claims -> {len(boards)} leaderboards in {out}/")
        return

    load_dotenv()  # API keys only
    sources = dict(zip(("discover", "fetch"), local_corpus(*map(Path, a.local)))) if a.local else {}
    graph = build_graph(make_llm(EXTRACTOR), make_llm(VERIFIER), make_llm(JUDGE), max_papers=a.max_papers, **sources)

    for b in todo:
        out = Path(a.out) / b.id
        out.mkdir(parents=True, exist_ok=True)
        prior, seen = [], []
        if a.incremental and (out / "claims.jsonl").exists():
            prior = [Record.model_validate_json(x) for x in (out / "claims.jsonl").read_text().splitlines() if x]
            seen = json.loads((out / "seen.json").read_text()) if (out / "seen.json").exists() else []
        s = graph.invoke({"benchmark": b, "exclude": seen, "prior": prior})
        records = prior + s.get("records", [])
        (out / "claims.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
        (out / "leaderboards.json").write_text(json.dumps(s.get("leaderboards", []), indent=2))
        (out / "log.txt").write_text("\n".join(s.get("log", [])) + "\n")
        (out / "seen.json").write_text(json.dumps(s.get("seen", seen)))
        n = sum(r.status == Status.ACCEPTED for r in records)
        unsure = sum(row["needs_review"] for lb in s.get("leaderboards", []) for row in lb["rows"])
        print(f"{b.id}: {len(records)} claims ({n} accepted), {len(s.get('leaderboards', []))} leaderboards, "
              f"{unsure} ranked rows flagged needs_review -> {out}/")


if __name__ == "__main__":
    main()
