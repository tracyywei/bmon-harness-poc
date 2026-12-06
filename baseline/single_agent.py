from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline import one_shot
from bmon.anthropic_api import anthropic_id, make_anthropic_chat
from bmon import dashboard, prompts
from bmon.agent import Chat, make_chat
from bmon.latex import load_source
from bmon.llm import CACHE, EXTRACTOR, Usage, stage, strict
from bmon.schemas import Benchmark, Paper, Record, Registry

READ_MAX_LINES = 250
LINE_MAX_CHARS = 2000
OUTPUT_MAX_CHARS = 24000
SEARCH_MAX_HITS = 60

RULES = one_shot.PROMPT[one_shot.PROMPT.index("1. reports_results"):]

SYSTEM = f"""You extract benchmark results from an ML paper for a leaderboard. The user message gives the target \
benchmark (its registry card) and the paper. You cannot see the paper directly: use the tools to read its LaTeX \
source, which is one file with numbered lines (\\input files flattened in, comments removed).

- search(pattern): lines matching a case-insensitive regex, with line numbers.
- read(start, end): lines start..end (at most {READ_MAX_LINES} per call).
- submit(...): your final, complete answer. It ends the task, so call it once, when you have found every score.

Work however you see fit: find where the benchmark is mentioned, read the tables, figures and text that report it, \
and read whatever else you need to name methods and settings correctly. Then submit. Your answer has two parts.

{RULES}"""


def inline(schema: dict) -> dict:
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[1]])
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": f"Lines of the paper's LaTeX matching a case-insensitive Python regex (a plain word works), "
                       f"as 'line_number: text'. At most {SEARCH_MAX_HITS} hits; context adds that many lines around "
                       f"each hit.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"},
            "context": {"type": "integer", "description": "0-3 lines around each hit (default 0)"}},
            "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "read",
        "description": f"Lines start..end (1-based, inclusive) of the paper's LaTeX, at most {READ_MAX_LINES} lines.",
        "parameters": {"type": "object", "properties": {
            "start": {"type": "integer"}, "end": {"type": "integer"}}, "required": ["start", "end"]}}},
    {"type": "function", "function": {
        "name": "submit",
        "description": "Your final answer: reports_results, reason, and every qualifying score. Ends the task.",
        "parameters": inline(strict(one_shot.Answer.model_json_schema()))}},
]
SUBMIT_ONLY = [t for t in TOOLS if t["function"]["name"] == "submit"]


class Source:
    def __init__(self, text: str):
        self.lines = text.splitlines()
        self.seen: set[int] = set()

    def _fmt(self, i: int, cut: bool = False) -> str:
        s = self.lines[i - 1]
        if cut and len(s) > LINE_MAX_CHARS:
            s = s[:LINE_MAX_CHARS] + f" [... {len(s) - LINE_MAX_CHARS} more chars; read line {i} for all of it]"
        return f"{i}: {s}"

    def read(self, start: int, end: int) -> str:
        n = len(self.lines)
        start, end = max(1, int(start)), min(n, int(end), max(1, int(start)) + READ_MAX_LINES - 1)
        if start > n:
            return f"The file has {n} lines."
        if end < start:
            return f"end ({end}) is before start ({start})."
        out, size = [], 0
        for i in range(start, end + 1):
            s = self._fmt(i)
            if size + len(s) > OUTPUT_MAX_CHARS and out:
                out.append(f"[output cut at line {i - 1}; read from {i} to continue]")
                break
            out.append(s)
            size += len(s) + 1
            self.seen.add(i)
        return "\n".join(out)

    def search(self, pattern: str, context: int = 0) -> str:
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)
        hits = [i for i, s in enumerate(self.lines, 1) if rx.search(s)]
        if not hits:
            return f"No line matches {pattern!r}."
        context = max(0, min(3, int(context or 0)))
        show: list[int] = []
        for i in hits[:SEARCH_MAX_HITS]:
            for j in range(max(1, i - context), min(len(self.lines), i + context) + 1):
                if not show or j > show[-1]:
                    show.append(j)
        out, size, prev = [f"{len(hits)} matching lines" + (f", first {SEARCH_MAX_HITS} shown"
                                                            if len(hits) > SEARCH_MAX_HITS else "")], 0, None
        for j in show:
            s = self._fmt(j, cut=True)
            if size + len(s) > OUTPUT_MAX_CHARS:
                out.append(f"[output cut before line {j}; narrow the pattern]")
                break
            if context and prev is not None and j > prev + 1:
                out.append("--")
            out.append(s)
            size += len(s) + 1
            self.seen.add(j)
            prev = j
        return "\n".join(out)


def brief(b: Benchmark, paper: Paper, src: Source) -> str:
    return (f"{prompts.card(b)}{prompts.extract_defaults(b)}\n\nPAPER: {paper.title or paper.paper_id}\n"
            f"The LaTeX source has {len(src.lines)} lines.")


def run_tool(name: str, args: dict, src: Source) -> str:
    try:
        if name == "search":
            return src.search(str(args.get("pattern") or ""), args.get("context") or 0)
        if name == "read":
            return src.read(args.get("start") or 1, args.get("end") or 1)
    except (TypeError, ValueError) as e:
        return f"Bad arguments for {name}: {e}"
    return f"Unknown tool {name!r}. Tools: search, read, submit."


def solve(b: Benchmark, paper: Paper, src: Source, chat: Chat, max_turns: int = 40) -> dict:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": brief(b, paper, src)}]
    used: Counter = Counter()
    for turn in range(1, max_turns + 1):
        last = turn == max_turns
        if last:
            messages.append({"role": "user", "content": "Turn budget reached: call submit now with everything you "
                                                        "have found."})
        msg = chat(messages, SUBMIT_ONLY if last else TOOLS)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if msg.get("truncated"):
            used["cut_off"] += 1
            for call in calls:
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": "Your reply hit the output limit and was cut off, so this call was not "
                                            "run. Call it again, keeping the reply shorter."})
            if not calls:
                messages.append({"role": "user", "content": "Your reply hit the output limit and was cut off. "
                                                            "Use a tool; call submit when you are done."})
            continue
        if not calls:
            messages.append({"role": "user", "content": "Use a tool; call submit when you are done."})
            continue
        answer = None
        for call in calls:
            name = call["function"]["name"]
            used[name] += 1
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError as e:
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": f"Arguments are not valid JSON ({e}); call {name} again."})
                continue
            if name == "submit" and answer is None:
                try:
                    answer = one_shot.Answer.model_validate(args)
                    result = "Submitted."
                except ValidationError as e:
                    result = f"submit rejected, fix and call submit again:\n{str(e)[:3000]}"
            elif name == "submit":
                result = "Already submitted."
            else:
                result = run_tool(name, args, src)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        if answer is not None:
            return {"answer": answer, "turns": turn, "tools": used, "messages": messages, "error": None}
    return {"answer": None, "turns": max_turns, "tools": used, "messages": messages,
            "error": f"no valid submit within {max_turns} turns"}


def trace_name(paper_id: str) -> str:
    return re.sub(r"[^\w.-]+", "_", paper_id) + ".json"


def run(b: Benchmark, papers: list[tuple[Paper, Path | None]], chat: Chat, out: Path, usage: Usage | None = None,
        workers: int = 4, max_turns: int = 40) -> list[Record]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)

    def one(item: tuple[Paper, Path | None]) -> tuple[list[Record], dict, list[str]]:
        paper, root = item
        row = {"paper_id": paper.paper_id, "title": paper.title}
        if root is None:
            return [], row | {"error": "no LaTeX source"}, [f"agent {paper.paper_id}: no LaTeX source, skipped"]
        try:
            src = Source(load_source(root))
            with stage("single_agent", paper.paper_id):
                ep = solve(b, paper, src, chat, max_turns)
        except Exception as e:  # noqa: BLE001
            return [], row | {"error": f"{type(e).__name__}: {e}"}, [f"agent {paper.paper_id}: error {e}"]
        (out / "traces" / trace_name(paper.paper_id)).write_text(json.dumps(ep["messages"], indent=1))
        stats = {"turns": ep["turns"], "tool_calls": dict(ep["tools"]), "lines_read": len(src.seen),
                 "lines_total": len(src.lines)}
        if ep["answer"] is None:
            return [], row | stats | {"error": ep["error"]}, [f"agent {paper.paper_id}: {ep['error']}"]
        ans = ep["answer"]
        recs = one_shot.to_records(b, paper, root, ans)
        log = [f"agent {paper.paper_id}: {len(recs)} claims; reports_results={ans.reports_results}; "
               f"{ep['turns']} turns, tools {dict(ep['tools'])}, read {len(src.seen)}/{len(src.lines)} lines"]
        if not ans.reports_results and recs:
            log.append(f"  {paper.paper_id}: reports_results=false but {len(recs)} results; results kept")
        return recs, row | {"reports_results": ans.reports_results, "reason": ans.reason, "n_claims": len(recs)} | stats, log

    with ThreadPoolExecutor(max(1, workers)) as ex:
        done = list(ex.map(one, papers))
    return one_shot.write_outputs(b, papers, done, out, usage)


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-agent baseline: one tool-calling LLM agent per paper, generic tools, no pipeline.")
    ap.add_argument("registry")
    ap.add_argument("benchmark", help="benchmark id, or 'all'")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--same-papers-as", metavar="DIR", type=Path,
                     help="the papers of a harness run: DIR/<benchmark>/seen.json (e.g. out/live)")
    src.add_argument("--local", nargs="+", metavar="DIR", type=Path,
                     help="local folders of <paper>/meta.json + LaTeX, as for `bmon --local`")
    ap.add_argument("--out", default="out/single_agent", type=Path)
    ap.add_argument("--provider", choices=("anthropic", "openrouter"), default="anthropic",
                    help="anthropic: the Anthropic API with ANTHROPIC_API_KEY (bmon.anthropic_api); "
                         "openrouter: OPENROUTER_API_KEY, the harness's own client")
    ap.add_argument("--model", default=EXTRACTOR, help=f"OpenRouter model id (default: the harness extractor, {EXTRACTOR}); "
                                                     "mapped to the Anthropic id for --provider anthropic")
    ap.add_argument("--max-turns", type=int, default=40, help="model calls per paper; the last one may only submit")
    ap.add_argument("--max-tokens", type=int, default=64000, help="output cap per turn (submit carries every result)")
    ap.add_argument("--max-papers", type=int, help="only the first N papers (smoke tests; seen.json then differs from "
                                                   "the harness run, so don't score it against one)")
    ap.add_argument("--workers", type=int, default=4, help="papers processed in parallel")
    ap.add_argument("--no-cache", action="store_true", help=f"always call the model (default: replay {CACHE})")
    a = ap.parse_args()
    load_dotenv()
    reg = Registry.model_validate_json(Path(a.registry).read_text())
    todo = reg.benchmarks if a.benchmark == "all" else [b for b in reg.benchmarks if b.id == a.benchmark]
    if not todo:
        sys.exit(f"no benchmark {a.benchmark!r} in {a.registry}")
    model = anthropic_id(a.model) if a.provider == "anthropic" else a.model
    cache = None if a.no_cache else CACHE
    for b in todo:
        usage = Usage()
        chat = (make_anthropic_chat(model, cache=cache, usage=usage, max_tokens=a.max_tokens) if a.provider == "anthropic"
                else make_chat(model, cache=cache, usage=usage, max_tokens=a.max_tokens, openrouter=True))
        papers = (one_shot.papers_seen(b, a.same_papers_as) if a.same_papers_as
                  else one_shot.papers_local(b, a.local))[:a.max_papers]
        out = a.out / b.id
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps({
            "system": "single_agent", "provider": a.provider, "model": model, "max_turns": a.max_turns,
            "max_tokens": a.max_tokens, "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest()[:12],
            "papers_from": str(a.same_papers_as or a.local), "max_papers": a.max_papers}, indent=2))
        records = run(b, papers, chat, out, usage=usage, workers=a.workers, max_turns=a.max_turns)
        t = usage.summary()["total"]
        print(f"{b.id}: {len(papers)} papers, {len(records)} claims, agent {model} ({a.provider}) -> {out}/\n"
              f"  LLM: {t['calls']} calls ({t['cache_hits']} cached), {t['prompt_tokens']} prompt + "
              f"{t['completion_tokens']} completion tokens, ${t['cost_usd']:.2f}"
              + (f"\n  {link}" if (link := dashboard.line(out)) else ""))


if __name__ == "__main__":
    main()
