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


# ── split inference, default split, subset tree ──

def _split_bench(**update):
    from bmon.schemas import SubsetGroup
    b = Benchmark(id="cx", name="CX", arxiv_id="1", metrics=[Metric(name="Accuracy", percent=True)],
                  splits=[{"name": "validation", "aliases": ["val"]}, "test"],
                  subsets=[SubsetGroup(name="Type", values=["Reasoning"]),
                           SubsetGroup(name="Sub-Type", values=[{"name": "Counting", "parent": "Reasoning"}])],
                  baselines=[Baseline(method="GPT-4o", score=47.1, metric="Accuracy", split="validation",
                                      subset="Reasoning", agent_type="standalone_model"),
                             Baseline(method="GPT-4o", score=50.2, metric="Accuracy", split="test",
                                      subset="Reasoning", agent_type="standalone_model")])
    return b.model_copy(update=update)


def _rec(b, table, method, score, origin=Origin.RERUN, split=None, subset="Reasoning", paper="arxiv:p"):
    from bmon.schemas import Record
    from bmon.stages import ranking_key
    cl = Claim(method=method, backbone=None, agent_type=AgentType.STANDALONE_MODEL, setting=None, version=None,
               split=split, subset=subset, metric="Accuracy", score=score, table_id=table, row=0, col=0,
               row_label=method, column_header=subset)
    return Record(claim_id=f"{paper}#{table}.{method}.{subset}", paper_id=paper, paper_title="P", paper_date="2026-01-01",
                  claim=cl, key=ranking_key(b, None, split, subset, "Accuracy", None, "standalone_model", method),
                  origin=origin, status=Status.ACCEPTED)


def _row(boards, method, split):
    return next(r for bd in boards if bd["key"]["split"] == split for r in bd["rows"] if r["method"] == method)


def test_split_inferred_from_anchor():
    from bmon.stages import rank
    b = _split_bench()
    # T1 copies GPT-4o's validation number (copied rows are not ranked, but they still pin the split);
    # the paper's own method in the same table inherits it, on a different subset too
    recs = [_rec(b, "T1", "GPT-4o", 47.1, origin=Origin.COPIED), _rec(b, "T1", "Ours", 55.0, origin=Origin.NEW_RESULT),
            _rec(b, "T1", "Ours", 40.0, origin=Origin.NEW_RESULT, subset="Counting")]
    boards = rank(b, recs)
    ours = _row(boards, "Ours", "validation")
    assert ours["split_source"] == "inferred" and "GPT-4o" in ours["split_evidence"]
    assert _row(boards, "GPT-4o", "validation")["origin"] == "registry"  # the copied row itself stays unranked
    assert _row(boards, "Ours", "validation") and any(
        bd["key"]["subset"] == "Counting" and bd["key"]["split"] == "validation" for bd in boards)


def test_split_inference_needs_agreement_and_precision():
    from bmon.stages import rank
    b = _split_bench()
    from bmon.stages import infer_splits
    # T1: two anchors point at different splits -> unresolved.
    # T2: the anchor matches neither split (the authors' own re-run number) -> no evidence.
    disagree = [_rec(b, "T1", "GPT-4o", 47.1), _rec(b, "T1", "gpt-4o", 50.2),
                _rec(b, "T2", "GPT-4o", 49.0, paper="arxiv:q"), _rec(b, "T2", "Ours", 60.0, paper="arxiv:q")]
    assert infer_splits(b, disagree) == {}
    # printed precision: 47 (0 decimals) matches 47.1 within +-0.5, but so does nothing else -> validation
    assert infer_splits(b, [_rec(b, "T3", "GPT-4o", 47.0)])[("arxiv:p", "T3")][0] == "validation"
    # a fraction table is scaled before matching
    assert infer_splits(b, [_rec(b, "T4", "GPT-4o", 0.502)])[("arxiv:p", "T4")][0] == "test"
    # a single-split benchmark never needs it, and a stated split is left alone
    assert infer_splits(BENCH, [_rec(b, "T5", "GPT-4o", 47.1)]) == {}
    boards = rank(b, [_rec(b, "T6", "Ours", 60.0, split="test")])
    assert _row(boards, "Ours", "test")["split_source"] == "stated"


def test_default_split_assumed():
    from bmon.stages import rank
    b = _split_bench(default_split="validation")
    boards = rank(b, [_rec(b, "T1", "Ours", 60.0)])
    assert _row(boards, "Ours", "validation")["split_source"] == "assumed"
    unset = rank(_split_bench(), [_rec(b, "T1", "Ours", 60.0)])
    assert _row(unset, "Ours", None)["split_source"] is None
    single = next(r for bd in run()["leaderboards"] for r in bd["rows"] if r["method"] == "FooRetriever")
    assert single["split_source"] == "only_split"
    with pytest.raises(ValueError, match="default_split"):
        _split_bench().model_validate({**_split_bench().model_dump(), "default_split": "dev"})


def test_subset_tree_and_pass_through():
    from bmon.stages import rank
    b = _split_bench()
    boards = {bd["key"]["subset"]: bd for bd in rank(b, [_rec(b, "T1", "Ours", 60.0, subset="Counting"),
                                                         _rec(b, "T1", "Ours", 70.0, subset="Brazil")])}
    assert (boards["Counting"]["subset_group"], boards["Counting"]["subset_parent"]) == ("Sub-Type", "Reasoning")
    assert boards["Counting"]["registry_subset"] and boards["Reasoning"]["subset_parent"] is None
    assert boards["Brazil"]["registry_subset"] is False  # not in the registry: a paper's own breakdown
    with pytest.raises(ValueError, match="unknown parent"):
        _split_bench().model_validate({**_split_bench().model_dump(),
                                       "subsets": [{"name": "T", "values": [{"name": "A", "parent": "Z"}]}]})
