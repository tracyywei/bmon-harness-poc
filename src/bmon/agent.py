from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from bmon import cli, dashboard, llm, net, reviews, stages
from bmon.latex import clean, fetch_arxiv
from bmon.llm import CACHE, OPENROUTER, USAGE, Usage, cache_key, merge_usage, stage
from bmon.schemas import Benchmark, Doc, Record, Registry

REVIEWER = "anthropic/claude-sonnet-5.5"
STEPS = ("update", "review", "rank", "eval")
ROOT = Path(__file__).resolve().parents[2]
EVAL_BENCHES = ("charxiv", "culturalbench")


Chat = Callable[[list[dict], list[dict]], dict]


def make_chat(model: str = REVIEWER, cache: Path | None = CACHE, usage: Usage = USAGE, max_tokens: int = 4000,
              openrouter: bool = False) -> Chat:
    if model.startswith("anthropic/") and not openrouter:
        from bmon.anthropic_api import make_anthropic_chat

        return make_anthropic_chat(model, cache=cache, usage=usage, max_tokens=max_tokens)
    sampling = {"temperature": 0} if "temperature" in llm.supported_parameters(model) else {}

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        sent = [{k: v for k, v in m.items() if k != "truncated"} for m in messages]
        body = {"model": model, **sampling, "max_tokens": max_tokens, "messages": sent, "tools": tools,
                "tool_choice": "auto", "provider": {"require_parameters": True}}
        path = cache / f"{cache_key(body)}.json" if cache else None
        if path and path.exists():
            hit = json.loads(path.read_text())
            usage.add(model, hit.get("usage"), cached=True)
            return hit["message"]
        start = time.monotonic()
        try:
            r = net.request("POST", f"{OPENROUTER}/chat/completions", json={**body, "usage": {"include": True}},
                            timeout=max(300, max_tokens / 40),
                            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
            data = r.raise_for_status().json()
        except Exception:
            usage.error(model, "http")
            raise
        usage.add(model, data.get("usage"), cached=False, seconds=time.monotonic() - start)
        choice = data["choices"][0]
        m = choice["message"]
        msg = {"role": "assistant", "content": m.get("content") or None,
               "tool_calls": [{"id": c["id"], "type": "function", "function": c["function"]}
                              for c in m.get("tool_calls") or []]}
        if choice.get("finish_reason") == "length":
            msg["truncated"] = True
        if msg["content"] or msg["tool_calls"]:
            llm.store(path, {"model": model, "message": msg, "usage": data.get("usage")})
        return msg

    return chat


@dataclass
class Item:
    record: Record
    board: dict
    row: dict
    kind: str
    others: list[dict] = field(default_factory=list)


def build_queue(b: Benchmark, records: list[Record], revs: dict[str, dict], redo: bool = False) -> list[Item]:
    human = {k: v for k, v in revs.items() if reviews.by(v) == "human"}
    boards = reviews.ranked(b, records, human)
    by_id = {r.claim_id: r for r in records}
    items, queued = [], set()
    for bd in boards:
        for row in bd["rows"]:
            cid = row["claim_id"]
            if row.get("origin") == "registry" or cid in queued or cid not in by_id or cid in human:
                continue
            if cid in revs and not redo:
                continue
            kind = "needs_review" if row["needs_review"] else "conflict" if row.get("conflict") else None
            if kind:
                bb = bd["key"].get("backbone")
                others = [x for x in bd["rows"] if x is not row and stages.entry_key(x, bb) == stages.entry_key(row, bb)]
                items.append(Item(by_id[cid], bd, row, kind, others if kind == "conflict" else []))
                queued.add(cid)
    return items


SYSTEM = """You review rows of a benchmark leaderboard that an extraction pipeline built from citing papers' LaTeX \
tables. Each row is one score claimed for one method. You get rows the pipeline was unsure about (the verifier could \
not settle them, or the method name is generic such as "Ours" / "Base") and rows in conflict (the same method and \
setting appears on the board with a different score).

Read the evidence before deciding: call read_table first, then search_paper or board if the table alone does not \
settle it. Then call decide with one of:
- accept: the cell is a score on this benchmark for this method, under this board's subset and metric.
- rename: as accept, but the method name is wrong or generic and the paper says what it is. Give the full name the \
paper uses ("Ours" -> "PRIOR-7B"; an ablation keeps the method's name: "PRIOR-7B w/o RL"). An approach applied to a \
model is named with its model, "<model> + <approach>" ("Qwen3.8-27B + CoT"): keep that form, and use it when you \
rename such a row.
- reject: the cell does not support the claim: another benchmark or metric, not a score (a delta, a count, a \
latency), the wrong row or column, a subset that does not match, or a score the paper only quotes with no source.
- defer: you cannot tell from the paper. A human will look at it; say what they should check.

Rules: the split is not your concern (the registry's default split decides it when a paper names none). For a \
conflict, both scores are often right under settings the extraction did not record (another prompt, shot count, \
backbone or paper version): accept both then and say which setting differs; reject only the one the paper does not \
support. If the benchmark's registry is missing an alias (a subset, metric or model spelling that split a board), say \
so in registry_suggestion. Keep reasons to one or two sentences that cite the table cell or sentence you relied on."""

TOOLS = [
    {"type": "function", "function": {
        "name": "read_table",
        "description": "A table of the paper, rendered with row and column indexes, and the paragraphs that reference "
                       "it. Defaults to the table the row was extracted from.",
        "parameters": {"type": "object", "properties": {"table_id": {"type": "string", "description": "e.g. T4"}}}}},
    {"type": "function", "function": {
        "name": "search_paper",
        "description": "Up to 4 paragraphs of the paper that best match the query words (method names, setup, "
                       "model sizes). Use it to find what 'Ours' is or which setting a score was run under.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "board",
        "description": "The leaderboard this row is ranked on: its top rows and every row from the same paper.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "decide",
        "description": "Your decision for this row. Ends the review.",
        "parameters": {"type": "object", "properties": {
            "decision": {"type": "string", "enum": ["accept", "rename", "reject", "defer"]},
            "method": {"type": ["string", "null"], "description": "rename only: the full method name"},
            "reason": {"type": "string"},
            "registry_suggestion": {"type": ["string", "null"]}},
            "required": ["decision", "reason"]}}},
]


def row_line(row: dict) -> str:
    flags = "".join([" [needs_review]" if row.get("needs_review") else "", " [conflict]" if row.get("conflict") else ""])
    setting = f" ({row['setting']})" if row.get("setting") else ""
    return f"{row['method']}{setting}: {row['score']} | {row.get('paper_title', '')} ({row['paper_id']}){flags}"


def brief(b: Benchmark, it: Item) -> str:
    r, c = it.record, it.record.claim
    metrics = "; ".join(f"{m.name} ({'higher' if m.higher_is_better else 'lower'} is better)" for m in b.metrics)
    subsets = "; ".join(f"{g.name}: {', '.join(v.name for v in g.values)}" for g in b.subsets) or "none"
    key = " | ".join(f"{k}={v}" for k, v in it.board["key"].items())
    if it.kind == "conflict":
        why = "conflict: the same method and setting is also on this board as\n" + "\n".join(
            f"  - {row_line(x)}" for x in it.others)
    else:
        why = f"needs_review: {it.row.get('review_reason') or 'flagged'}"
    lines = [f"Benchmark: {b.name} ({b.id}). Metrics: {metrics}.",
             f"Default split: {b.assumed_split}." + (f" Scores with no subset rank under {b.unqualified_subset}."
                                                       if b.unqualified_subset else ""),
             f"Registry subsets: {subsets}",
             f"Board: {key}",
             f"Why this row is queued: {why}",
             f"Row: {row_line(it.row)}",
             f"Claim: {stages.claim_line(r).removeprefix('- ')}",
             f"Paper: {r.paper_title} ({r.paper_id}, {r.paper_date or 'no date'})",
             f"Cell: table {c.table_id}, row {c.row} '{c.row_label}', column {c.col} '{c.column_header}'"
             + (f", under row block '{r.row_block}'" if r.row_block else ""),
             f"Printed row (LaTeX): {r.excerpt or '(none)'}"]
    if r.verdict:
        lines.append(f"Verifier: supported={r.verdict.supported} errors={[e.value for e in r.verdict.errors]} "
                     f"{r.verdict.explanation}")
    return "\n".join(lines)


class Papers:
    def __init__(self, fetch: Callable[[str], Doc | None] | None = None):
        self.fetch = fetch or (lambda pid: fetch_arxiv(pid.removeprefix("arxiv:")) if pid.startswith("arxiv:") else None)
        self.docs: dict[str, Doc | None] = {}
        self.lock = threading.Lock()

    def get(self, paper_id: str) -> Doc | None:
        with self.lock:
            if paper_id not in self.docs:
                try:
                    self.docs[paper_id] = self.fetch(paper_id)
                except Exception:
                    self.docs[paper_id] = None
            return self.docs[paper_id]


def run_tool(name: str, args: dict, it: Item, doc: Doc | None) -> str:
    if name == "board":
        return "\n".join(f"{i}. {row_line(x)}" for i, x in enumerate(it.board["rows"], 1)
                         if i <= 15 or x["paper_id"] == it.record.paper_id) or "(empty board)"
    if doc is None:
        return "The paper's source is not available; decide from the brief or defer."
    if name == "read_table":
        tid = args.get("table_id") or it.record.claim.table_id
        t = next((t for t in doc.tables if t.id == tid), None)
        if t is None:
            return f"No table {tid}. Tables: " + ", ".join(f"{t.id} ({clean(t.caption)[:60]})" for t in doc.tables)
        return stages.evidence(doc, t)[:12000]
    if name == "search_paper":
        words = [w for w in re.findall(r"[\w.+-]+", (args.get("query") or "").lower()) if len(w) > 1]
        paras = [clean(p) for p in doc.paragraphs]
        scored = sorted(((sum(p.lower().count(w) for w in words), i) for i, p in enumerate(paras)), reverse=True)
        hits = [paras[i][:1500] for s, i in scored[:4] if s > 0]
        return "\n\n---\n\n".join(hits) or "No paragraph matches those words."
    return f"Unknown tool {name}."


def review_item(b: Benchmark, it: Item, chat: Chat, papers: Papers, max_turns: int = 8) -> dict:
    doc = papers.get(it.record.paper_id)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": brief(b, it)}]
    used: list[str] = []
    for turn in range(1, max_turns + 1):
        if turn == max_turns:
            messages.append({"role": "user", "content": "This is your last turn: call decide now."})
        msg = chat(messages, TOOLS)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            messages.append({"role": "user", "content": "Call a tool; call decide when you are ready."})
            continue
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            used.append(name)
            if name == "decide":
                d = {"decision": args.get("decision"), "method": (args.get("method") or "").strip() or None,
                     "reason": (args.get("reason") or "").strip(),
                     "registry_suggestion": (args.get("registry_suggestion") or "").strip() or None}
                if d["decision"] not in ("accept", "rename", "reject", "defer"):
                    d = {**d, "decision": "defer", "reason": f"invalid decision {args.get('decision')!r}"}
                if d["decision"] == "rename" and not d["method"]:
                    d = {**d, "decision": "defer", "reason": "rename without a method name: " + d["reason"]}
                if d["decision"] == "rename" and d["method"] == it.record.claim.method:
                    d = {**d, "decision": "accept", "method": None}
                return {**d, "turns": turn, "tools": used, "messages": messages}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": run_tool(name, args, it, doc)})
    return {"decision": "defer", "method": None, "reason": f"no decision within {max_turns} turns",
            "registry_suggestion": None, "turns": max_turns, "tools": used, "messages": messages}


def review(b: Benchmark, out: Path, chat: Chat, papers: Papers, *, model: str = REVIEWER, limit: int | None = None,
           redo: bool = False, dry_run: bool = False, workers: int = 4, max_turns: int = 8,
           over_budget: Callable[[], bool] = lambda: False) -> list[dict]:
    records, revs = reviews.load_records(out), reviews.load(out)
    queue = build_queue(b, records, revs, redo)[:limit]

    def one(it: Item) -> dict:
        base = {"claim_id": it.record.claim_id, "kind": it.kind, "method": it.record.claim.method,
                "score": it.row["score"], "paper_id": it.record.paper_id, "board": it.board["key"]}
        if over_budget():
            return {**base, "decision": "defer", "method_new": None, "reason": "skipped: budget reached",
                    "registry_suggestion": None, "turns": 0, "tools": [], "messages": [], "ran": False}
        with stage("agent.review", it.record.paper_id):
            try:
                d = review_item(b, it, chat, papers, max_turns)
            except Exception as e:
                d = {"decision": "defer", "method": None, "reason": f"error: {type(e).__name__}: {e}",
                     "registry_suggestion": None, "turns": 0, "tools": [], "messages": [], "ran": False}
        return {"ran": True, **base, **{k: v for k, v in d.items() if k != "method"}, "method_new": d["method"]}

    with ThreadPoolExecutor(max(1, workers)) as ex:
        results = list(ex.map(one, queue))

    at = reviews.now()
    if not dry_run:
        revs = reviews.load(out)
    for res in results:
        cid = res["claim_id"]
        if cid in revs and reviews.by(revs[cid]) == "human":
            continue
        if res["decision"] == "defer":
            if redo and res["ran"] and reviews.by(revs.get(cid, {"by": "human"})) == "agent":
                revs.pop(cid)
            continue
        entry = {"decision": "reject" if res["decision"] == "reject" else "accept", "by": "agent", "model": model,
                 "note": res["reason"], "at": at}
        if res["decision"] == "rename":
            entry["method"] = res["method_new"]
        revs[cid] = entry
    if not dry_run:
        reviews.save(out, revs)
        with (out / "agent_trace.jsonl").open("a") as f:
            for res in results:
                f.write(json.dumps({"at": at, "model": model, **res}) + "\n")
    return results


def update(registry: Path, bench: str, out_root: Path, extra: list[str], quiet: bool) -> float:
    usage = out_root / bench / "usage.json"
    cost = lambda: json.loads(usage.read_text())["total"]["cost_usd"] if usage.exists() else 0.0  # noqa: E731
    before = cost()
    cmd = [sys.executable, "-m", "bmon.cli", str(registry), bench, "--incremental", "--out", str(out_root), *extra]
    p = subprocess.run(cmd, capture_output=quiet, text=True)
    if p.returncode:
        raise SystemExit(f"update {bench} failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr or ''}")
    return cost() - before


def seed(src: Path, dst: Path) -> bool:
    source = src / "claims.jsonl"
    if not source.is_file():
        raise SystemExit(f"--from: missing {source}")
    if (dst / "claims.jsonl").exists():
        if (dst / "claims.jsonl").read_bytes() != source.read_bytes():
            raise SystemExit(f"--from: {dst} contains different claims. Choose a fresh output folder.")
        return False
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    return True


def run_label(d: Path) -> str:
    p = d.resolve()
    parts = p.relative_to(next((b for b in (ROOT / "out", ROOT) if p.is_relative_to(b)), p.parent.parent)).parts
    return "/".join(parts[:-1]) or parts[-1]


def eval_decisions(after_eval: Path, revs: dict[str, dict], non_official: set[str] = frozenset()) -> dict:
    f = after_eval / "matched_pairs.csv"
    if not f.exists():
        raise SystemExit(f"eval: no {f} (eval_bench did not score the reviewed run)")
    with f.open() as fh:
        gold = {r["claim_id"]: r for r in csv.DictReader(fh)}
    rows, tally = [], Counter()
    for cid, rv in sorted(revs.items()):
        if reviews.by(rv) != "agent":
            continue
        g = gold.get(cid)
        truth = "keep" if g else "drop"
        renamed = bool(rv.get("method")) and g is not None
        tally[f"{rv['decision']}/{truth}"] += 1
        rows.append({"claim_id": cid, "decision": rv["decision"], "method": rv.get("method") or "", "gold": truth,
                     "correct": (rv["decision"] == "accept") == (truth == "keep"),
                     "in_scope": g is not None or cid not in non_official,
                     "gold_method": (g or {}).get("method_g", ""),
                     "rename_correct": g["ok:method (normalized)"] == "True" if renamed else None,
                     "name_correct_before": g["ok_before_review:method (normalized)"] == "True" if renamed else None,
                     "note": rv.get("note", "")})
    renames = [r for r in rows if r["rename_correct"] is not None]
    scope = [r for r in rows if r["in_scope"]]
    return {"decisions": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None,
            "decisions_official": len(scope),
            "accuracy_official": sum(r["correct"] for r in scope) / len(scope) if scope else None,
            "confusion": dict(tally), "renames": len(renames),
            "renames_correct": sum(r["rename_correct"] for r in renames),
            "renames_correct_before": sum(r["name_correct_before"] for r in renames), "rows": rows}


def headline_f1(summary: dict) -> dict:
    return {d["level"]: {k: d[k] for k in ("P", "R", "F1")} for d in summary["dim2_detection"]
            if d["system"] == "accepted claims" and d["level"] in ("cell", "cell+all fields (combined)") and not d["na"]}


def evaluate(bench: str, before: Path, after: Path, eval_out: Path = ROOT / "evaluation/out") -> dict | None:
    if bench not in EVAL_BENCHES:
        return None
    rel = lambda p: os.path.relpath(p.resolve(), ROOT)  # noqa: E731
    p = subprocess.run([sys.executable, str(ROOT / "evaluation/eval_bench.py"), "--out", rel(eval_out), bench,
                        rel(before), rel(after)], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"eval {bench} failed (pip install -e '.[eval]'?):\n{p.stderr[-2000:]}")
    ev_dir = eval_out.resolve() / bench
    non_official = {r.claim_id for r in reviews.load_records(after) if r.claim.protocol and not r.claim.protocol.official}
    res = eval_decisions(ev_dir / run_label(after), reviews.load(after), non_official)
    with (ev_dir / "agent_decisions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0]) if res["rows"] else ["claim_id"])
        w.writeheader()
        w.writerows(res["rows"])
    summ = lambda d: json.loads((ev_dir / run_label(d) / "summary.json").read_text())  # noqa: E731
    res = {**{k: v for k, v in res.items() if k != "rows"}, "comparison": rel(ev_dir / "comparison.md"),
           "before": run_label(before), "after": run_label(after),
           "accepted_f1": {"before": headline_f1(summ(before)), "after": headline_f1(summ(after))}}
    reviews.write_json(ev_dir / "agent_eval.json", res)
    return res


def snapshot(out: Path) -> dict:
    read = lambda f, d: json.loads((out / f).read_text()) if (out / f).exists() else d
    return {"boards": read("leaderboards.json", []), "seen": read("seen.json", []),
            "claims": {r.claim_id: r for r in reviews.load_records(out)}}


def ranked(boards: list[dict]) -> dict[str, dict]:
    return {row["claim_id"]: row for bd in boards for row in bd["rows"] if row.get("origin") != "registry"}


def board_name(key: dict) -> str:
    return " · ".join(str(v) for k, v in key.items() if v is not None and k != "agent_type") or "overall"


def headline(b: Benchmark, boards: list[dict]) -> dict | None:
    want = {"overall", b.unqualified_subset}
    cands = [bd for bd in boards if bd["key"].get("backbone") is None and bd["rows"]]
    score = lambda bd: (bd["key"].get("subset") in want, bd["key"].get("protocol") is None,
                        sum(r.get("origin") != "registry" for r in bd["rows"]), len(bd["rows"]))
    return max(cands, key=score, default=None)


def report(b: Benchmark, out: Path, before: dict, steps: list[str], results: list[dict] | None,
           costs: dict[str, float], ev: dict | None, dry_run: bool) -> dict:
    after = snapshot(out)
    was, now_ = ranked(before["boards"]), ranked(after["boards"])
    new_papers = [p for p in after["seen"] if p not in set(before["seen"])]
    titles = {r.paper_id: r.paper_title for r in after["claims"].values()}
    tops = lambda boards: {json.dumps(bd["key"], sort_keys=True): bd["rows"][0] for bd in boards if bd["rows"]}
    t0, t1 = tops(before["boards"]), tops(after["boards"])
    leaders = [{"board": board_name(json.loads(k)), "from": t0[k]["method"], "to": row["method"],
                "score": row["score"], "paper_id": row["paper_id"]}
               for k, row in t1.items() if k in t0 and t0[k]["claim_id"] != row["claim_id"]]
    rows = list(now_.values())
    needs_review = sum(r["needs_review"] for r in rows)
    conflict = sum(r["conflict"] and "review" not in r for r in rows)
    res = results or []
    dec = Counter(r["decision"] for r in res)
    rep = {
        "benchmark": b.id, "at": reviews.now(), "out": str(out), "steps": steps, "dry_run": dry_run,
        "papers": {"before": len(before["seen"]), "after": len(after["seen"]),
                   "new": [{"paper_id": p, "title": titles.get(p)} for p in new_papers]},
        "claims": {"before": len(before["claims"]), "after": len(after["claims"]),
                   "new": len(set(after["claims"]) - set(before["claims"]))},
        "rows": {"ranked": len(rows), "added": sorted(set(now_) - set(was)), "removed": sorted(set(was) - set(now_)),
                 "needs_review": needs_review, "conflict": conflict},
        "boards": {"before": len(before["boards"]), "after": len(after["boards"]),
                   "new": len({json.dumps(bd["key"], sort_keys=True) for bd in after["boards"]}
                              - {json.dumps(bd["key"], sort_keys=True) for bd in before["boards"]})},
        "leader_changes": leaders,
        "review": {"items": len(res), **{k: dec.get(k, 0) for k in ("accept", "rename", "reject", "defer")},
                   "decisions": [{k: r[k] for k in ("claim_id", "kind", "method", "method_new", "score", "decision",
                                                    "reason")} for r in res],
                   "registry_suggestions": sorted({r["registry_suggestion"] for r in res if r.get("registry_suggestion")})},
        "cost_usd": {k: round(v, 4) for k, v in costs.items()},
        "eval": ev,
        "dashboard": dashboard.link(out, "review" if needs_review + conflict else "leaderboard"),
    }
    if not dry_run:
        reviews.write_json(out / "report.json", rep)
        with (out / "history.jsonl").open("a") as f:
            f.write(json.dumps({k: rep[k] for k in ("at", "steps", "papers", "claims", "cost_usd")}
                               | {"review": {k: rep["review"][k] for k in ("items", "accept", "rename", "reject", "defer")},
                                  "leader_changes": len(rep["leader_changes"])}) + "\n")
    return rep


def render(b: Benchmark, rep: dict, boards: list[dict], color: bool, top: int = 8) -> str:
    def s(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if color else text

    lines = [s(f"━━ {b.name} ", "1") + s("━" * max(4, 60 - len(b.name)), "2")]
    p, c, r, rv = rep["papers"], rep["claims"], rep["rows"], rep["review"]
    cost = sum(rep["cost_usd"].values())
    lines.append(f"  papers   {p['after']} seen" + (s(f"  +{len(p['new'])} new", "32") if p["new"] else "")
                 + f"     claims {c['after']}" + (s(f"  +{c['new']}", "32") if c["new"] else "")
                 + f"     ranked rows {r['ranked']}" + (f" (+{len(r['added'])} −{len(r['removed'])})"
                                                       if r["added"] or r["removed"] else "")
                 + f"     boards {rep['boards']['after']}" + (s(f"  +{rep['boards']['new']} new", "32")
                                                          if rep["boards"]["new"] else "")
                 + f"     cost ${cost:.2f}")
    if rv["items"]:
        parts = [f"{rv[k]} {lbl}" for k, lbl in (("accept", "accepted"), ("rename", "renamed"), ("reject", "rejected"),
                                                   ("defer", "left for you")) if rv[k]]
        lines.append(f"  review   {rv['items']} rows: " + ", ".join(parts) + (s("  (dry run: nothing written)", "33")
                                                                               if rep["dry_run"] else ""))
        for d in rv["decisions"][:12]:
            mark = {"accept": s("✓", "32"), "rename": s("✎", "36"), "reject": s("✕", "31"), "defer": s("?", "33")}
            name = f"{d['method']} → {d['method_new']}" if d["decision"] == "rename" else d["method"]
            lines.append(f"    {mark[d['decision']]} {name[:38]:<38} {d['score']:>7}  {s(d['reason'][:70], '2')}")
        if len(rv["decisions"]) > 12:
            lines.append(s(f"    … {len(rv['decisions']) - 12} more in report.json", "2"))
    for sug in rv["registry_suggestions"][:5]:
        lines.append(f"  registry {s('suggestion:', '33')} {sug}")
    for ch in rep["leader_changes"][:5]:
        lines.append(f"  leader   {ch['board']}: {ch['from'] or '—'} → {s(ch['to'], '1')} {ch['score']}")
    bd = headline(b, boards)
    if bd:
        added = set(rep["rows"]["added"])
        lines.append(s(f"  {board_name(bd['key'])}  ({'higher' if bd['higher_is_better'] else 'lower'} is better)", "1"))
        label = lambda x: (x["method"] + (f" ({x['setting']})" if x.get("setting") else ""))[:48]
        width = max(len(label(x)) for x in bd["rows"][:top])
        for i, x in enumerate(bd["rows"][:top], 1):
            tags = [s("★ new", "32") if x["claim_id"] in added else "", s("? unsure", "33") if x["needs_review"] else "",
                    s("≠ conflict", "35") if x.get("conflict") else "",
                    s(f"✓ {x['review']['by']}", "36") if x.get("review") else "",
                    s("paper", "2") if x.get("origin") == "registry" else ""]
            lines.append(f"  {i:>3}  {label(x):<{width}}  {x['score']:>7}  " + " ".join(t for t in tags if t))
        if len(bd["rows"]) > top:
            lines.append(s(f"       … {len(bd['rows']) - top} more", "2"))
    if r["needs_review"] + r["conflict"]:
        lines.append(f"  to check {r['needs_review']} unsure, {r['conflict']} conflict rows")
    if rep["eval"]:
        e = rep["eval"]
        pc = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731
        acc = pc(e["accuracy"])
        if e.get("decisions_official", e["decisions"]) != e["decisions"]:
            acc += f", {pc(e['accuracy_official'])} of {e['decisions_official']} in gold's scope"
        lines.append(f"  eval     agent decisions {acc} correct ({e['decisions']} scored vs gold); "
                     f"renames {e['renames_correct']}/{e['renames']} (were {e['renames_correct_before']}); "
                     f"pipeline vs agent: {e['comparison']}")
    if rep.get("dashboard"):
        up = dashboard.running()
        lines.append(f"  dashboard {s(rep['dashboard'], '1;4' if up else '4')}"
                     + ("" if up else s(f"  (not running: {dashboard.START})", "2")))
    return "\n".join(lines)


def run(argv: list[str] | None = None, chat: Chat | None = None, papers: Papers | None = None) -> list[dict]:
    argv = sys.argv[1:] if argv is None else argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(prog="bmon-agent", description="bmon-agent: one on-demand pass of the benchmark monitor. Nothing keeps running between invocations.",
                                 epilog="Arguments after -- go to bmon in the update step, e.g. -- --web --no-verify")
    ap.add_argument("registry")
    ap.add_argument("benchmark", help="benchmark id, or 'all'")
    ap.add_argument("--out", default="out/live", help="run folder (default out/live)")
    ap.add_argument("--steps", default="update,review", help=f"comma-separated, from {','.join(STEPS)} "
                    "(default update,review; rank runs after either)")
    ap.add_argument("--from", dest="from_", metavar="DIR", help="start --out as a copy of this run folder if it has "
                    "none yet; eval compares against it")
    ap.add_argument("--eval-out", default=str(ROOT / "evaluation/out"), metavar="DIR",
                    help="eval: write the scores to DIR/<benchmark>/ (default evaluation/out)")
    ap.add_argument("--max-papers", type=int, default=20, help="update: new papers per benchmark")
    ap.add_argument("--budget", type=float, default=5.0, help="USD for the whole invocation; review stops starting "
                    "new rows and update skips benchmarks once spent (cached calls are free)")
    ap.add_argument("--limit", type=int, help="review: at most this many rows per benchmark")
    ap.add_argument("--redo", action="store_true", help="review: revisit rows the agent already decided")
    ap.add_argument("--dry-run", action="store_true", help="review: decide and report, but write no decisions, "
                    "boards or reports (a --from copy is still made)")
    ap.add_argument("--max-turns", type=int, default=8, help="review: tool-calling turns per row")
    ap.add_argument("--workers", type=int, default=4, help="review: rows reviewed at once")
    ap.add_argument("--model", default=REVIEWER, help=f"review: model (default {REVIEWER}; Claude on the Anthropic API, others on OpenRouter)")
    ap.add_argument("--no-cache", action="store_true", help="always call the models")
    ap.add_argument("--quiet", action="store_true", help="no terminal summary; update's pipeline output hidden")
    ap.add_argument("--json", action="store_true", help="print the reports as JSON instead of the summary")
    a = ap.parse_args(argv)
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    if bad := [s for s in steps if s not in STEPS]:
        ap.error(f"unknown step(s) {bad}; choose from {STEPS}")
    if a.from_ and Path(a.from_).resolve() == Path(a.out).resolve():
        ap.error("--from and --out must be different for an independent comparison")
    if "eval" in steps and not a.from_:
        ap.error("eval compares the run with the one it started from: pass --from DIR")
    if a.from_ and "update" in steps:
        ap.error("--from fixes the paper set for a paired comparison, so it cannot be combined with update")
    if {"update", "review"} & set(steps) and "rank" not in steps:
        steps.insert(steps.index("eval") if "eval" in steps else len(steps), "rank")
    steps = [s for s in STEPS if s in steps]

    registry = Path(a.registry)
    reg = Registry.model_validate_json(registry.read_text())
    todo = reg.benchmarks if a.benchmark == "all" else [b for b in reg.benchmarks if b.id == a.benchmark]
    if not todo:
        raise SystemExit(f"no benchmark {a.benchmark!r} in {registry}")
    out_root = Path(a.out)
    load_dotenv()
    USAGE.reset()
    if "review" in steps and chat is None:
        chat = make_chat(a.model, cache=None if a.no_cache else CACHE)
    papers = papers or Papers()
    spent = {"update": 0.0, "agent": 0.0}
    over = lambda: spent["update"] + spent["agent"] + USAGE.summary()["total"]["cost_usd"] >= a.budget
    color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    reps = []
    for b in todo:
        USAGE.reset()
        out = out_root / b.id
        if a.from_ and seed(Path(a.from_) / b.id, out) and not a.quiet:
            print(f"{b.id}: started {out} from {Path(a.from_) / b.id}")
        before = snapshot(out)
        costs, results, ev = {}, None, None
        if "update" in steps:
            if over():
                if not a.quiet:
                    print(f"{b.id}: update skipped, budget ${a.budget:.2f} reached")
            else:
                costs["update"] = update(registry, b.id, out_root, ["--max-papers", str(a.max_papers),
                                                                    *(["--no-cache"] if a.no_cache else []), *extra],
                                         a.quiet)
                spent["update"] += costs["update"]
        if not (out / "claims.jsonl").exists():
            if not a.quiet:
                print(f"{b.id}: no {out}/claims.jsonl yet (run the update step, or start from a run with --from)")
            continue
        if "review" in steps:
            results = review(b, out, chat, papers, model=a.model, limit=a.limit, redo=a.redo, dry_run=a.dry_run,
                             workers=a.workers, max_turns=a.max_turns, over_budget=over)
            usage = USAGE.summary()
            costs["agent"] = usage["total"]["cost_usd"]
            spent["agent"] += costs["agent"]
            if not a.dry_run:
                f = out / "agent_usage.json"
                reviews.write_json(f, merge_usage(json.loads(f.read_text()) if f.exists() else None, usage))
        if "rank" in steps and not a.dry_run:
            cli.rerank(b, out)
        if "eval" in steps:
            ev = evaluate(b.id, Path(a.from_) / b.id, out, Path(a.eval_out))
            if ev is None and not a.quiet:
                print(f"{b.id}: no gold set, eval skipped")
        rep = report(b, out, before, steps, results, costs, ev, a.dry_run)
        reps.append(rep)
        if a.json:
            print(json.dumps(rep, indent=2))
        elif not a.quiet:
            print(render(b, rep, snapshot(out)["boards"], color))
    return reps


def main() -> None:
    run()


if __name__ == "__main__":
    main()
