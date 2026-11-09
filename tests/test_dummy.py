"""Full pipeline on the dummy corpus (data/dummy) with scripted LLMs: no network, no keys.

The scripted answers are what a good extractor/verifier/judge should produce on these papers,
so this also documents the expected outcome for a real-LLM run (`bmon data/dummy/registry.json toyqa --local ...`).
"""

import re
from pathlib import Path

from bmon.dummy import dummy_corpus
from bmon.graph import build_graph
from bmon.schemas import (AgentType, Claim, Claims, ErrorType, Origin, Provenance, Provenances, Registry, Status,
                          Triage, TriageBatch, Verdict, Verdicts)

DUMMY = Path(__file__).parents[1] / "data/dummy"
REG = {b.id: b for b in Registry.model_validate_json((DUMMY / "registry.json").read_text()).benchmarks}
L3 = "Llama-3-8B"


def c(table, row, col, method, score, row_label, header, subset=None, backbone=L3, split="test", version="v2"):
    return Claim(method=method, backbone=backbone, agent_type=AgentType.STANDALONE_MODEL, setting=None,
                 version=version, split=split, subset=subset, metric="Accuracy", score=score, table_id=table,
                 row=row, col=col, row_label=row_label, column_header=header)


# per paper title prefix -> claims a good extractor returns for ToyQA
EXTRACTED = {
    "StepWise:": [
        c("T1", 0, 5, "Zero-shot", 41.2, "Zero-shot", "Avg.", "overall"),          # copied from ToyQA paper
        c("T1", 1, 5, "CoT", 47.9, "CoT (our run)", "Avg.", "overall"),            # rerun (beats registry 47.8)
        c("T1", 2, 5, "StepWise", 55.6, "StepWise (Ours)", "Avg.", "overall"),
        c("T1", 2, 2, "StepWise", 58.3, "StepWise", "Math", "Math"),
        c("T1", 2, 3, "StepWise", 99.0, "StepWise", "History", "History"),         # hallucinated: cell is 53.1
        c("T1", 4, 5, "StepWise", 58.2, "StepWise (Ours)", "Avg.", "overall", backbone="Qwen2.5-7B"),
        c("T2", 1, 1, "StepWise", 66.0, "StepWise (Ours)", "v1", "overall", version="v1"),
        c("T3", 1, 1, "StepWise", 49.3, "w/o self-verification", "Avg.", "overall"),  # ablation -> refuted
        c("T5", 1, 4, "StepWise", 56.4, "StepWise (Ours)", "Avg.", "overall", split="dev"),
    ],
    "Reasoning and Perception": [  # survey: everything copied
        c("T1", 0, 3, "StepWise", 55.6, "StepWise", "Score", "overall"),
        c("T1", 1, 3, "Zero-shot", 41.2, "Zero-shot", "Score", "overall"),
    ],
    "TinyThinker": [],  # results only in prose; the throughput table is not a score
    "StepWise++": [
        c("T1", 0, 1, "StepWise", 55.6, "StepWise", "Avg.", "overall"),           # copied from StepWise
        c("T1", 1, 1, "StepWise++", 60.1, "StepWise++ (Ours)", "Avg.", "overall"),
    ],
}
REFUTED = {"arxiv:2699.10001#T3.r1.c1"}
COPIED = {"arxiv:2699.10001#T1.r0.c5", "arxiv:2699.10002#T1.r0.c3", "arxiv:2699.10002#T1.r1.c3",
          "arxiv:2699.10008#T1.r0.c1"}
RERUN = {"arxiv:2699.10001#T1.r1.c5"}


def extractor(system, user, schema):
    title = re.search(r"PAPER: (.*)", user).group(1)
    tables = set(re.findall(r"^### (T\d+) \|", user, re.M))
    claims = next((v for k, v in sorted(EXTRACTED.items(), key=lambda kv: -len(kv[0])) if title.startswith(k)), [])
    return Claims(claims=[x for x in claims if x.table_id in tables])


def claim_ids(user):
    return re.findall(r"- claim_id: (\S+) \|", user)


def verifier(system, user, schema):
    return Verdicts(verdicts=[Verdict(claim_id=i, supported=i not in REFUTED, explanation="scripted",
                                      errors=[ErrorType.WRONG_METHOD] if i in REFUTED else [])
                              for i in claim_ids(user)])


def judge(system, user, schema):
    if schema is TriageBatch:
        titles = re.findall(r"^\[(\d+)\] (.*)", user, re.M)
        return TriageBatch(decisions=[Triage(index=int(j), keep="SqueezeKV" not in t, reason="scripted")
                                      for j, t in titles])
    return Provenances(items=[Provenance(claim_id=i, explanation="scripted",
                                         origin=Origin.COPIED if i in COPIED else
                                         Origin.RERUN if i in RERUN else Origin.NEW_RESULT)
                              for i in claim_ids(user)])


def run(*dirs, exclude=(), prior=()):
    discover, fetch = dummy_corpus(*(DUMMY / d for d in dirs))
    graph = build_graph(extractor, verifier, judge, fetch=fetch, discover=discover)
    return graph.invoke({"benchmark": REG["toyqa"], "exclude": list(exclude), "prior": list(prior)})


def board(s, **key):
    full = {"version": "v2", "split": "test", "subset": "overall", "metric": "Accuracy",
            "backbone": "llama-3-8b", "agent_type": "standalone_model", **key}
    return [(r["method"], r["score"], r["origin"]) for b in s["leaderboards"] if b["key"] == full for r in b["rows"]]


def test_dummy_week1():
    s = run("papers")
    status = {r.claim_id: r.status for r in s["records"]}
    assert status["arxiv:2699.10001#T1.r2.c3"] == Status.FAILED_CHECKS  # hallucinated 99.0
    assert status["arxiv:2699.10001#T3.r1.c1"] == Status.REFUTED       # ablation row
    assert not any(r.paper_id == "arxiv:2699.10003" for r in s["records"])  # triaged out
    assert any("skipped 1 papers without arXiv id" in line for line in s["log"])  # p6

    assert board(s) == [("StepWise", 55.6, "new_result"), ("CoT", 47.9, "rerun"), ("Zero-shot", 41.2, "registry")]
    assert board(s, subset="Math") == [("StepWise", 58.3, "new_result"), ("Zero-shot", 35.1, "registry")]
    assert board(s, version="v1") == [("StepWise", 66.0, "new_result"), ("Zero-shot", 52.3, "registry")]
    assert board(s, split="dev") == [("StepWise", 56.4, "new_result")]
    assert board(s, backbone="qwen2.5-7b") == [("StepWise", 58.2, "new_result")]


def test_dummy_week2_incremental():
    s1 = run("papers")
    s2 = run("papers", "papers_week2", exclude=s1["seen"], prior=s1["records"])
    assert {p.paper_id for p in s2["papers"]} == {"arxiv:2699.10008"}  # only the new paper is processed
    assert board(s2)[:2] == [("StepWise++", 60.1, "new_result"), ("StepWise", 55.6, "new_result")]


def test_dummy_registry_robustness():
    cl, wt = REG["chartlens"], REG["webtasker"]
    assert cl.arxiv_id is None and cl.s2_ref == "DOI:10.99999/dummy.chartlens"
    assert not (cl.splits or cl.subsets or cl.versions or cl.baselines)
    assert cl.metric("ER").higher_is_better is False
    assert wt.baselines[0].agent_type == AgentType.SINGLE_AGENT and not wt.splits
