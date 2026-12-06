from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from bmon import dashboard, prompts, stages
from bmon.latex import arxiv_dir, clean, group, load_dir, load_source
from bmon.llm import CACHE, EXTRACTOR, LLM, Usage, make_llm
from bmon.schemas import AgentType, Benchmark, Claim, Origin, Paper, Protocol, Record, Registry, Status

_P0, _P1 = prompts.EXTRACT.index("- protocol:"), prompts.EXTRACT.index("Extract every qualifying cell.")
PROTOCOL_RULE = prompts.EXTRACT[_P0:_P1].replace("the table, caption or PAPER CONTEXT says so", "the paper says so")
assert "the paper says so" in PROTOCOL_RULE, "prompts.EXTRACT's protocol rule changed: update baseline/one_shot.py"

PROMPT = """You extract benchmark results from an ML paper for a leaderboard. You are given the target benchmark and
the paper's full LaTeX source. Answer two things.

1. reports_results: true if the paper prints at least one score of its own on the target benchmark. false if it only
cites or describes the benchmark, uses it as training data, or reports only other measurements (speed, accepted
length, counts, deltas). reason: one sentence. If false, results is empty.

2. results: every score the paper prints on the target benchmark, in tables, figures with printed numbers, or the
text. A result is one numeric score, for one method, on the target benchmark, under one setting.
- Only scores on the target benchmark (or its subsets/splits). Ignore other benchmarks in the same table.
- score is the number exactly as printed. Never rescale, round or compute. Skip deltas, std devs, ranks, costs,
  latency and counts. A cell that prints several scores ("76.8 70.4", "70.9/45.2") gives one result per score; say
  in setting or subset what each position means.
- metric/split/subset/version: use the registry vocabulary when it clearly matches, otherwise the paper's term, or
  null if unstated. Never guess.
- split: null unless the paper names the split for this number. A null split is ranked as the benchmark's default
  split (DEFAULTS, if given), so never fill in a split from the benchmark's usual practice.
- subset: null unless the score is for a specific subcategory, a per-metric breakdown or a finer granularity than the
  whole benchmark. A null subset is ranked as the whole benchmark (overall), or as the benchmark's default subset
  when it has no overall (DEFAULTS); a column labelled only with the benchmark's name is null, not a subset.
  subset="overall" only for an explicit average or overall column.
- method: the system the score belongs to, named so it is unambiguous outside its table. "Ours" / "Proposed" -> the
  paper's name for its method; "Base" / "Baseline" / "Vanilla" -> the model it refers to. Ablation rows ("w/o X")
  are separate methods named after the full method ("FooNet w/o X"); variant rows are "<method> - <variant>". A row
  that only names a configuration of a known model keeps the model in the name ("Qwen3-VL-30B + SFT").
- backbone: the underlying model the method is built on, fine-tuned from or prompts (e.g. "GPT-4o"); for a public
  model evaluated as-is, the model itself; null if the paper does not say. Never guess.
- agent_type: standalone_model (answers directly, CoT included), single_agent (one model with tools/retrieval in a
  loop), multi_agent, human, unknown.
- setting: e.g. "zero-shot" or "5-shot CoT", or null.
- location: where it is printed, as in the PDF: "Table 3", "Figure 2", or the section title for text.
  latex_label: the \\label of that table or figure, or null.
- origin: new_result (produced in this paper by a method it proposes), rerun (an existing method the authors ran
  themselves), copied (taken from another paper: a \\cite on the row, a marker explained in the caption, or "reported
  in" / "taken from"), unknown (the paper doesn't say).
{protocol}List every qualifying score.""".replace("{protocol}", PROTOCOL_RULE)


class Result(BaseModel):
    method: str
    backbone: str | None
    agent_type: AgentType
    setting: str | None
    version: str | None
    split: str | None
    subset: str | None
    metric: str
    score: float
    location: str
    latex_label: str | None
    origin: Origin
    protocol: Protocol | None


class Answer(BaseModel):
    reports_results: bool
    reason: str
    results: list[Result]


def papers_seen(b: Benchmark, run_dir: Path) -> list[tuple[Paper, Path | None]]:
    seen = run_dir / b.id / "seen.json"
    if not seen.exists():
        raise SystemExit(f"--same-papers-as: no {seen}")
    meta: dict[str, tuple[str, str | None]] = {}
    if (claims := run_dir / b.id / "claims.jsonl").exists():
        for line in claims.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                meta.setdefault(r["paper_id"], (r.get("paper_title") or "", r.get("paper_date")))
    out = []
    for pid in json.loads(seen.read_text()):
        aid = pid.removeprefix("arxiv:") if pid.startswith("arxiv:") else None
        try:
            root = arxiv_dir(aid) if aid else None
        except Exception:  # noqa: BLE001
            root = None
        title, date = meta.get(pid, ("", None))
        if not title and root is not None:
            title = latex_title(root)
        out.append((Paper(paper_id=pid, title=title, date=date, arxiv_id=aid), root))
    return out


def papers_local(b: Benchmark, roots: list[Path]) -> list[tuple[Paper, Path | None]]:
    out = []
    for root in roots:
        for meta in sorted(root.glob("*/meta.json")):
            d = json.loads(meta.read_text())
            if b.id in d.get("cites", {}) and d["paper_id"] != b.defining_paper_id:
                fields = {k: v for k, v in d.items() if k in Paper.model_fields and k != "contexts"}
                out.append((Paper(**fields, contexts=d["cites"][b.id]), meta.parent))
    return out


TITLE = re.compile(r"\\(?:icml|)title\*?(?:\[[^\]]*\])?(?=\s*\{)")


def latex_title(root: Path) -> str:
    try:
        src = load_source(root)
    except FileNotFoundError:
        return ""
    g = group(src, m.end()) if (m := TITLE.search(src)) else None
    return clean(re.sub(r"\\(?:vspace|hspace)\*?\{[^}]*\}", " ", g[0])) if g else ""


def ask(b: Benchmark, paper: Paper, root: Path, llm: LLM) -> Answer:
    user = (f"{prompts.card(b)}{prompts.extract_defaults(b)}\n\nPAPER: {paper.title}\n\n"
            f"LATEX SOURCE\n{load_source(root)}")
    err = ""
    for _ in range(2):
        try:
            return llm(PROMPT, user, Answer)
        except ValueError as e:
            err = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
    raise RuntimeError(err)


def to_records(b: Benchmark, paper: Paper, root: Path, ans: Answer) -> list[Record]:
    try:
        labels = {t.label: t.id for t in load_dir(root).tables if t.label}
    except Exception:  # noqa: BLE001
        labels = {}
    recs = []
    for i, x in enumerate(ans.results):
        table_id = labels.get(x.latex_label or "") or f"loc:{x.location}"
        c = Claim(**x.model_dump(exclude={"location", "latex_label", "origin"}), table_id=table_id, row=-1, col=-1,
                  row_label="", column_header="")
        r = Record(claim_id=f"{paper.paper_id}#b{i}", paper_id=paper.paper_id, paper_title=paper.title,
                   paper_date=paper.date, claim=c, excerpt=" ".join(filter(None, [x.location, x.latex_label])),
                   status=Status.ACCEPTED, origin=x.origin)
        r.key = stages.claim_key(b, r)
        recs.append(r)
    return recs


def run(b: Benchmark, papers: list[tuple[Paper, Path | None]], llm: LLM, out: Path, usage: Usage | None = None,
        workers: int = 4) -> list[Record]:
    out.mkdir(parents=True, exist_ok=True)

    def one(item: tuple[Paper, Path | None]) -> tuple[list[Record], dict, list[str]]:
        paper, root = item
        row = {"paper_id": paper.paper_id, "title": paper.title}
        if root is None:
            return [], row | {"error": "no LaTeX source"}, [f"extract {paper.paper_id}: no LaTeX source, skipped"]
        try:
            ans = ask(b, paper, root, llm)
        except Exception as e:  # noqa: BLE001
            return [], row | {"error": f"{type(e).__name__}: {e}"}, [f"extract {paper.paper_id}: error {e}"]
        recs = to_records(b, paper, root, ans)
        log = [f"extract {paper.paper_id}: {len(recs)} claims; reports_results={ans.reports_results}"]
        if not ans.reports_results and recs:
            log.append(f"  {paper.paper_id}: reports_results=false but {len(recs)} results; results kept")
        return recs, row | {"reports_results": ans.reports_results, "reason": ans.reason, "n_claims": len(recs)}, log

    with ThreadPoolExecutor(max(1, workers)) as ex:
        done = list(ex.map(one, papers))
    return write_outputs(b, papers, done, out, usage)


def write_outputs(b, papers, done, out: Path, usage: Usage | None) -> list[Record]:
    records = [r for recs, _, _ in done for r in recs]
    (out / "claims.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    (out / "leaderboards.json").write_text(json.dumps(stages.rank(b, records), indent=2))
    (out / "papers.jsonl").write_text("".join(json.dumps(row) + "\n" for _, row, _ in done))
    (out / "log.txt").write_text("\n".join(x for _, _, log in done for x in log) + "\n")
    (out / "seen.json").write_text(json.dumps([p.paper_id for p, _ in papers]))
    if usage is not None:
        (out / "usage.json").write_text(json.dumps(usage.summary(), indent=2))
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="One-shot LLM baseline: one call per paper, full LaTeX in, every score on the benchmark out.")
    ap.add_argument("registry")
    ap.add_argument("benchmark", help="benchmark id, or 'all'")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--same-papers-as", metavar="DIR", type=Path,
                     help="the papers of a harness run: DIR/<benchmark>/seen.json (e.g. out/live)")
    src.add_argument("--local", nargs="+", metavar="DIR", type=Path,
                     help="local folders of <paper>/meta.json + LaTeX, as for `bmon --local`")
    ap.add_argument("--out", default="out/baseline", type=Path)
    ap.add_argument("--model", default=EXTRACTOR, help=f"model id (default: the harness extractor, {EXTRACTOR})")
    ap.add_argument("--max-tokens", type=int, default=64000, help="output cap: one call answers a whole paper")
    ap.add_argument("--workers", type=int, default=4, help="papers processed in parallel")
    ap.add_argument("--no-cache", action="store_true", help=f"always call the model (default: replay {CACHE})")
    a = ap.parse_args()
    load_dotenv()
    reg = Registry.model_validate_json(Path(a.registry).read_text())
    todo = reg.benchmarks if a.benchmark == "all" else [b for b in reg.benchmarks if b.id == a.benchmark]
    if not todo:
        sys.exit(f"no benchmark {a.benchmark!r} in {a.registry}")
    for b in todo:
        usage = Usage()
        llm = make_llm(a.model, max_tokens=a.max_tokens, cache=None if a.no_cache else CACHE, usage=usage)
        papers = papers_seen(b, a.same_papers_as) if a.same_papers_as else papers_local(b, a.local)
        records = run(b, papers, llm, a.out / b.id, usage=usage, workers=a.workers)
        (a.out / b.id / "run.json").write_text(json.dumps({
            "system": "one_shot", "model": a.model, "max_tokens": a.max_tokens, "no_cache": a.no_cache,
            "papers_from": str(a.same_papers_as or a.local), "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest()[:12]},
            indent=2))
        t = usage.summary()["total"]
        print(f"{b.id}: {len(papers)} papers, {len(records)} claims, one call each to {a.model} -> {a.out / b.id}/\n"
              f"  LLM: {t['calls']} calls ({t['cache_hits']} cached), {t['prompt_tokens']} prompt + "
              f"{t['completion_tokens']} completion tokens, ${t['cost_usd']:.2f}"
              + (f"\n  {link}" if (link := dashboard.line(a.out / b.id)) else ""))


if __name__ == "__main__":
    main()
