from __future__ import annotations

import operator
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from bmon import metrics, stages
from bmon.latex import fetch_arxiv
from bmon.llm import LLM, stage
from bmon.schemas import Benchmark, Doc, Paper, Record


class State(TypedDict, total=False):
    benchmark: Benchmark
    exclude: list[str]
    prior: list[Record]
    seen: list[str]
    papers: list[Paper]
    docs: dict[str, Doc]
    records: list[Record]
    log: Annotated[list[str], operator.add]
    leaderboards: list[dict]


PaperStage = Callable[[Paper, Doc, list[Record], list[str]], object]


def build_graph(extractor: LLM, verifier: LLM, judge: LLM, identifier: LLM | None = None,
                fetch: Callable[[Paper], Doc] = lambda p: fetch_arxiv(p.arxiv_id),
                discover: Callable = stages.discover, max_papers: int = 20, triage: bool = False, workers: int = 8,
                provenance: bool = False, verify: bool = True):
    def each_paper(s: State, job: PaperStage) -> tuple[list, list[str]]:
        papers = [p for p in s["papers"] if p.paper_id in s["docs"]]
        mine = defaultdict(list)
        for r in s.get("records", []):
            mine[r.paper_id].append(r)

        def run(p: Paper) -> tuple[object, list[str]]:
            log: list[str] = []
            with stage(paper=p.paper_id):
                return job(p, s["docs"][p.paper_id], mine[p.paper_id], log), log

        with ThreadPoolExecutor(max(1, workers)) as ex:
            done = list(ex.map(run, papers))
        return [out for out, _ in done], [x for _, log in done for x in log]

    def per_paper(name: str, fn: Callable) -> Callable[[State], dict]:
        def node(s: State) -> dict:
            def job(p, doc, rs, log):
                try:
                    fn(s["benchmark"], p, doc, rs, log)
                except Exception as e:
                    log.append(f"{name} {p.paper_id}: {type(e).__name__}: {e}")

            _, log = each_paper(s, job)
            return {"records": s["records"], "log": log}
        return node

    def n_discover(s: State):
        with stage("discover"):
            papers = discover(s["benchmark"], set(s.get("exclude", [])))
        metrics.count("discover", "candidates", len(papers))
        return {"papers": papers, "log": [f"discover: {len(papers)} new candidate papers"]}

    def n_select(s: State):
        kept, docs, seen, log = stages.select(s["benchmark"], s["papers"], judge, fetch, max_papers, triage)
        return {"papers": kept, "docs": docs, "seen": s.get("exclude", []) + seen, "log": log}

    def n_extract(s: State):
        def job(p, doc, _, log):
            try:
                new = stages.extract(s["benchmark"], p, doc, extractor, log)
                log.append(f"extract {p.paper_id}: {len(new)} claims")
                return new
            except Exception as e:
                log.append(f"extract {p.paper_id}: {type(e).__name__}: {e}")
                return []

        outs, log = each_paper(s, job)
        return {"records": [r for new in outs for r in new], "log": log}

    g = StateGraph(State)

    def add(name: str, fn: Callable[[State], dict]) -> None:
        def node(s: State) -> dict:
            with metrics.timed(name):
                return fn(s)
        g.add_node(name, node)

    add("discover", n_discover)
    add("select", n_select)
    add("extract", n_extract)
    order = ["discover", "select", "extract"]
    if identifier is not None:
        add("identify", per_paper("identify", lambda b, p, d, rs, log: stages.identify(b, p, d, rs, identifier, log)))
        order.append("identify")
    add("check", per_paper("check", lambda b, p, d, rs, log: stages.check(b, d, rs)))
    if verify:
        add("verify", per_paper("verify", lambda b, p, d, rs, log: stages.verify(b, d, rs, verifier, log=log)))
    else:
        def n_skip_verify(s: State):
            stages.skip_verify(s["records"])
            return {"records": s["records"], "log": ["verify: skipped (--no-verify)"]}
        add("verify", n_skip_verify)
    order += ["check", "verify"]
    if provenance:
        add("provenance", per_paper("provenance", lambda b, p, d, rs, log: stages.provenance(b, p, d, rs, judge, log)))
        order.append("provenance")
    add("rank", lambda s: {"leaderboards": stages.rank(s["benchmark"], s.get("prior", []) + s["records"])})
    order.append("rank")
    for a, z in zip([START, *order], [*order, END]):
        g.add_edge(a, z)
    return g.compile()
