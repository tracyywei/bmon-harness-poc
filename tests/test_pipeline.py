"""Offline end-to-end test: synthetic fixture paper + fake LLMs, no network."""

import re
from pathlib import Path

import pytest

from bmon.graph import build_graph
from bmon.latex import load_dir
from bmon.schemas import (AgentType, Baseline, Benchmark, Claim, Claims, ErrorType, Metric, Origin, Paper, Provenance,
                          Provenances, Status, TriageBatch, Verdict, Verdicts)
from bmon.stages import named_outside_related_work

FIXTURE = Path(__file__).parents[1] / "src/bmon/fixtures/demo_paper"
BENCH = Benchmark(id="bright", name="BRIGHT", arxiv_id="2407.12883", metrics=[Metric(name="nDCG@10")],
                  splits=["test"], subsets=["Biology", "Earth Science"],
                  baselines=[Baseline(method="BM25", score=14.5, metric="nDCG@10", agent_type="standalone_model")])
PAPER = Paper(paper_id="arxiv:demo", title="FooRetriever", date="2026-10-01", arxiv_id="demo")


def c(table, row, col, method, score, subset, row_label, header):
    return Claim(method=method, backbone=None, agent_type=AgentType.STANDALONE_MODEL, setting=None, version=None,
                 split=None, subset=subset, metric="nDCG@10", score=score, table_id=table, row=row, col=col,
                 row_label=row_label, column_header=header)


CLAIMS = [
    c("T1", 0, 3, "BM25", 22.0, "overall", "BM25", "Avg."),                           # copied -> not ranked
    c("T1", 1, 3, "Contriever", 11.5, "overall", "Contriever (our run)", "Avg."),     # rerun
    c("T1", 2, 3, "FooRetriever", 33.3, "overall", "FooRetriever (Ours)", "Avg."),    # new result, SOTA
    c("T1", 2, 1, "FooRetriever", 31.5, "Biology", "FooRetriever", "Biology"),       # unsure -> ranked, flagged
    c("T1", 1, 1, "Contriever", 12.0, "Biology", "Contriever", "Biology"),            # hallucinated (cell is 9.5)
    c("T2", 1, 1, "FooRetriever", 25.0, "overall", "w/o reasoning expansion", "Avg."),  # ablation as full method
]


def ids(user):
    return re.findall(r"- claim_id: (\S+) \| method=([^|]*) \|", user)


def fake_verifier(system, user, schema):
    assert schema is Verdicts
    def errors(i):
        return ([ErrorType.WRONG_METHOD] if "#T2." in i else
                [ErrorType.INSUFFICIENT_EVIDENCE] if i.endswith("T1.r2.c1") else [])
    return Verdicts(verdicts=[Verdict(claim_id=i, supported=not errors(i), explanation="fake", errors=errors(i))
                              for i, _ in ids(user)])


def fake_judge(system, user, schema):
    if schema is TriageBatch:
        return TriageBatch(decisions=[])
    return Provenances(items=[Provenance(claim_id=i, explanation="fake",
                                         origin=Origin.COPIED if m.strip() == "BM25" else Origin.NEW_RESULT)
                              for i, m in ids(user)])


def run(bench=BENCH, claims=CLAIMS):
    graph = build_graph(extractor=lambda s, u, schema: Claims(claims=claims), verifier=fake_verifier, judge=fake_judge,
                        fetch=lambda p: load_dir(FIXTURE), discover=lambda b, exclude: [PAPER])
    return graph.invoke({"benchmark": bench, "exclude": [], "prior": []})


def test_fixture_parses():
    doc = load_dir(FIXTURE)
    t1 = doc.tables[0]
    assert [t.id for t in doc.tables] == ["T1", "T2", "T3"] and t1.label == "tab:main"
    assert t1.col_header(1) == "StackExchange / Biology" and t1.rows[1][1] == "9.5"
    assert "99.9" not in doc.source  # commented-out number is gone
    assert doc.tables[2].rows[1][0] == "FooRetriever"  # multirow carried down


def test_pipeline():
    s = run()
    status = {r.claim_id.split("#")[1]: r.status for r in s["records"]}
    assert status["T1.r1.c1"] == Status.FAILED_CHECKS
    assert status["T2.r1.c1"] == Status.REFUTED
    assert status["T1.r2.c3"] == Status.ACCEPTED
    assert status["T1.r2.c1"] == Status.NEEDS_REVIEW
    bm25 = next(r for r in s["records"] if r.claim.method == "BM25")
    assert bm25.origin == Origin.COPIED and "cite" in bm25.excerpt

    rec = next(r for r in s["records"] if r.claim_id.endswith("T1.r1.c1"))
    assert rec.failed_checks == ["score_mismatch"]

    boards = {b["key"]["subset"]: b for b in s["leaderboards"]}
    assert boards["overall"]["key"]["split"] == "test"  # defaulted from the registry's single split
    # BM25's copied 22.0 is excluded; its registry baseline (from the benchmark's own paper) is ranked instead
    assert [(r["method"], r["score"], r["origin"]) for r in boards["overall"]["rows"]] == [
        ("FooRetriever", 33.3, Origin.NEW_RESULT), ("BM25", 14.5, "registry"), ("Contriever", 11.5, Origin.NEW_RESULT)]
    assert not any(r["needs_review"] for r in boards["overall"]["rows"]) and boards["overall"]["n_needs_review"] == 0
    # needs_review claims stay on the board, flagged for a human; refuted / failed_checks claims do not
    [bio] = boards["Biology"]["rows"]
    assert (bio["method"], bio["needs_review"], bio["review_reason"]) == ("FooRetriever", True, "verifier: fake")
    assert bio["origin"] == Origin.NEW_RESULT and boards["Biology"]["n_needs_review"] == 1
    assert s["seen"] == ["arxiv:demo"]


def test_only_in_related_work():
    doc = load_dir(FIXTURE)
    beir = Benchmark(id="beir", name="BEIR", arxiv_id="2104.08663", metrics=[Metric(name="nDCG@10")])
    assert not named_outside_related_work(beir, doc)
    assert named_outside_related_work(BENCH, doc)


def test_registry_contract():
    with pytest.raises(ValueError):  # no defining paper id
        Benchmark(id="x", name="X", metrics=[Metric(name="Acc")])
    acl = Benchmark(id="x", name="X", doi="10.18653/v1/2024.acl-long.1", metrics=[Metric(name="Acc")], venue="ACL")
    assert acl.s2_ref == "DOI:10.18653/v1/2024.acl-long.1" and acl.defining_paper_id.startswith("doi:")
    # no splits/subsets/versions/baselines: the pipeline still runs
    assert run(acl, claims=[])["leaderboards"] == []


REGISTRY = Path(__file__).parents[1] / "data/registry.json"


def test_registry_file():
    from bmon.prompts import card
    from bmon.schemas import Registry
    reg = {b.id: b for b in Registry.model_validate_json(REGISTRY.read_text()).benchmarks}
    assert set(reg) == {"culturalbench", "charxiv", "flex"}
    cb = reg["culturalbench"]
    assert [g.name for g in cb.subsets] == ["Question-Type", "Domain", "Region"]
    assert "Region: North Africa" in card(cb) and "GPT-4o" in card(reg["charxiv"])  # metric description shown


def test_reference_baselines():
    from bmon.schemas import BaselineKind, SubsetGroup
    bench = BENCH.model_copy(update={
        "subsets": [SubsetGroup(name="Domain", values=["Biology", "Earth Science"])],
        "baselines": BENCH.baselines + [
            Baseline(method="Human", kind=BaselineKind.HUMAN, agent_type="human", score=90.0, metric="nDCG@10"),
            Baseline(method="Random", kind=BaselineKind.RANDOM, score=1.0, metric="nDCG@10", subset="Earth Science")]})
    boards = {b["key"]["subset"]: b for b in run(bench)["leaderboards"]}
    # human is not ranked, but shown beside the standalone-model board for the same subset/metric
    assert "Human" not in [r["method"] for r in boards["overall"]["rows"]]
    assert [(r["method"], r["kind"]) for r in boards["overall"]["references"]] == [("Human", "human")]
    # a reference with no ranked rows still gets a board
    es = boards["Earth Science"]
    assert es["rows"] == [] and es["references"][0]["method"] == "Random" and es["key"]["agent_type"] is None


def test_subset_values_unique():
    from bmon.schemas import SubsetGroup
    with pytest.raises(ValueError, match="used by both"):
        Benchmark(id="x", name="X", arxiv_id="1", metrics=[Metric(name="Acc")],
                  subsets=[SubsetGroup(name="A", values=["v"]), SubsetGroup(name="B", values=["v"])])
    ok = Benchmark(id="x", name="X", arxiv_id="1", metrics=[Metric(name="Acc")],
                   subsets=["flat", SubsetGroup(name="A", values=["v"])])
    assert [(g.name, [t.name for t in g.values]) for g in ok.subsets] == [("", ["flat"]), ("A", ["v"])]


def test_aliases_canonicalize():
    from bmon.stages import ranking_key
    b = Benchmark(id="x", name="X", arxiv_id="1", metrics=[Metric(name="Accuracy", aliases=["Acc"])],
                  splits=[{"name": "validation", "aliases": ["val", "dev"]}, "test"],
                  versions=[{"name": "Hard", "aliases": ["X-Hard"]}, "Easy"],
                  subsets=[{"name": "Q", "values": [{"name": "Single-Mode", "aliases": ["Single-mode questions"]}]}])
    k = ranking_key(b, "x-hard", "Val", "single-mode questions", "Acc. (%)", None, "standalone_model")
    assert (k["version"], k["split"], k["subset"], k["metric"]) == ("Hard", "validation", "Single-Mode", "Accuracy")
    assert ranking_key(b, None, None, "Avg.", "Accuracy", None, "x")["subset"] == "overall"
    with pytest.raises(ValueError, match="used by both"):  # one spelling, two entries
        Benchmark(id="x", name="X", arxiv_id="1", metrics=[Metric(name="A")], splits=[{"name": "a", "aliases": ["b"]}, "b"])


def test_model_as_its_own_backbone():
    from bmon.stages import ranking_key
    assert ranking_key(BENCH, None, None, None, "nDCG@10", "GPT-4o", "standalone_model", "gpt-4o")["backbone"] is None
    assert ranking_key(BENCH, None, None, None, "nDCG@10", "GPT-4o", "single_agent", "ReAct")["backbone"] == "gpt-4o"


def test_label_as_table_id():
    # the extractor cites the table by its \label; the harness maps it back to the id so the cell check still runs
    claims = [c("tab:main", 2, 3, "FooRetriever", 33.3, "overall", "FooRetriever (Ours)", "Avg.")]
    [r] = run(claims=claims)["records"]
    assert r.claim.table_id == "T1" and r.claim_id.endswith("#T1.r2.c3") and r.status == Status.ACCEPTED


def test_fraction_tables_rescaled():
    from bmon.schemas import BaselineKind
    pct = BENCH.model_copy(update={"metrics": [Metric(name="nDCG@10", percent=True)], "baselines": [
        Baseline(method="Human", kind=BaselineKind.HUMAN, agent_type="human", score=90.0, metric="nDCG@10")]})
    frac = [c("T1", 2, 3, "FooRetriever", 0.333, "overall", "FooRetriever (Ours)", "Avg.")]
    s = run(pct, claims=frac)
    # the cell check rejects 0.333 (the cell says 33.3), so rank the record directly as if it had been accepted
    [r] = s["records"]
    r.status, r.origin = Status.ACCEPTED, Origin.NEW_RESULT
    from bmon.stages import rank
    [board] = [b for b in rank(pct, [r]) if b["rows"]]
    assert (board["rows"][0]["score"], board["rows"][0]["reported_score"]) == (33.3, 0.333)
    assert board["references"][0]["score"] == 90.0
