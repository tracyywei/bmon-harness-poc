from __future__ import annotations

import operator
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from bmon import stages
from bmon.latex import fetch_arxiv
from bmon.llm import LLM
from bmon.schemas import Benchmark, Doc, Paper, Record


class State(TypedDict, total=False):
    benchmark: Benchmark
    exclude: list[str]  # paper ids seen in earlier runs
    prior: list[Record]  # claims from earlier runs, re-ranked with the new ones
    seen: list[str]
    papers: list[Paper]
    docs: dict[str, Doc]
    records: list[Record]
    log: Annotated[list[str], operator.add]
    leaderboards: list[dict]


def build_graph(extractor: LLM, verifier: LLM, judge: LLM,
                fetch: Callable[[Paper], Doc] = lambda p: fetch_arxiv(p.arxiv_id),
                discover: Callable = stages.discover, max_papers: int = 20):

    def per_paper(s: State, name: str, fn: Callable[[Paper, Doc, list[Record]], None]) -> dict:
        log = []
        for p in s["papers"]:
            if p.paper_id in s["docs"]:
                try:
                    fn(p, s["docs"][p.paper_id], [r for r in s["records"] if r.paper_id == p.paper_id])
                except Exception as e:
                    log.append(f"{name} {p.paper_id}: {type(e).__name__}: {e}")
        return {"records": s["records"], "log": log}

    def n_discover(s: State):
        papers = discover(s["benchmark"], set(s.get("exclude", [])))
        return {"papers": papers, "log": [f"discover: {len(papers)} new candidate papers"]}

    def n_triage(s: State):
        kept, seen, log = stages.triage(s["benchmark"], s["papers"], judge, max_papers)
        return {"papers": kept, "seen": s.get("exclude", []) + seen, "log": log}

    def n_fetch(s: State):
        docs, log = {}, []
        for p in s["papers"]:
            try:
                docs[p.paper_id] = fetch(p)
            except Exception as e:
                log.append(f"fetch {p.paper_id}: {type(e).__name__}: {e}")
        return {"docs": docs, "log": log}

    def n_extract(s: State):
        records, log = [], []
        for p in s["papers"]:
            if p.paper_id in s["docs"]:
                try:
                    new = stages.extract(s["benchmark"], p, s["docs"][p.paper_id], extractor)
                    records += new
                    log.append(f"extract {p.paper_id}: {len(new)} claims")
                except Exception as e:
                    log.append(f"extract {p.paper_id}: {type(e).__name__}: {e}")
        return {"records": records, "log": log}

    b = lambda s: s["benchmark"]
    g = StateGraph(State)
    g.add_node("discover", n_discover)
    g.add_node("triage", n_triage)
    g.add_node("fetch", n_fetch)
    g.add_node("extract", n_extract)
    g.add_node("check", lambda s: per_paper(s, "check", lambda p, d, rs: stages.check(b(s), d, rs)))
    g.add_node("verify", lambda s: per_paper(s, "verify", lambda p, d, rs: stages.verify(b(s), d, rs, verifier)))
    g.add_node("provenance", lambda s: per_paper(s, "provenance", lambda p, d, rs: stages.provenance(b(s), p, d, rs, judge)))
    g.add_node("rank", lambda s: {"leaderboards": stages.rank(b(s), s.get("prior", []) + s["records"])})
    order = ["discover", "triage", "fetch", "extract", "check", "verify", "provenance", "rank"]
    for a, z in zip([START, *order], [*order, END]):
        g.add_edge(a, z)
    return g.compile()
