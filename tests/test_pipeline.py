import re
from pathlib import Path

import pytest

from bmon import stages
from bmon.graph import build_graph
from bmon.latex import load_dir, parse, parse_rows
from bmon.prompts import card
from bmon.schemas import (AgentType, Baseline, BaselineKind, Benchmark, Claim, ClaimRows, ErrorType, Metric, Origin, Paper,
                          Provenance, Provenances, Record, Registry, Status, SubsetGroup, Term, Triage, TriageBatch,
                          Verdict, Verdicts, WebHit, WebHits)
from bmon.stages import extract, has_overall, infer_splits, merge, named_outside_related_work, rank, ranking_key, select

FIXTURE = Path(__file__).parent / "fixtures/demo_paper"
BENCH = Benchmark(id="bright", name="BRIGHT", arxiv_id="2407.12883", metrics=[Metric(name="nDCG@10")],
                  splits=["test"], subsets=["Biology", "Earth Science"],
                  baselines=[Baseline(method="BM25", score=14.5, metric="nDCG@10", agent_type="standalone_model")])
PAPER = Paper(paper_id="arxiv:demo", title="FooRetriever", date="2026-10-01", arxiv_id="demo")


def c(table, row, col, method, score, subset, row_label, header):
    return Claim(method=method, backbone=None, agent_type=AgentType.STANDALONE_MODEL, setting=None, version=None,
                 split=None, subset=subset, metric="nDCG@10", score=score, table_id=table, row=row, col=col,
                 row_label=row_label, column_header=header)


CLAIMS = [
    c("T1", 0, 3, "BM25", 22.0, "overall", "BM25", "Avg."),
    c("T1", 1, 3, "Contriever", 11.5, "overall", "Contriever (our run)", "Avg."),
    c("T1", 2, 3, "FooRetriever", 33.3, "overall", "FooRetriever (Ours)", "Avg."),
    c("T1", 2, 1, "FooRetriever", 31.5, "Biology", "FooRetriever", "Biology"),
    c("T1", 1, 1, "Contriever", 12.0, "Biology", "Contriever", "Biology"),
    c("T2", 1, 1, "FooRetriever", 25.0, "overall", "w/o reasoning expansion", "Avg."),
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
    graph = build_graph(extractor=lambda s, u, schema: ClaimRows.of(claims), verifier=fake_verifier, judge=fake_judge,
                        fetch=lambda p: load_dir(FIXTURE), discover=lambda b, exclude: [PAPER], provenance=True)
    return graph.invoke({"benchmark": bench, "exclude": [], "prior": []})


def test_provenance_is_opt_in():
    def no_judge(system, user, schema):
        raise AssertionError("the judge is not called without triage or provenance")

    graph = build_graph(extractor=lambda s, u, schema: ClaimRows.of(CLAIMS), verifier=fake_verifier, judge=no_judge,
                        fetch=lambda p: load_dir(FIXTURE), discover=lambda b, exclude: [PAPER])
    s = graph.invoke({"benchmark": BENCH, "exclude": [], "prior": []})
    assert all(r.origin is None for r in s["records"]) and s["leaderboards"]
    rows = [row for bd in s["leaderboards"] for row in bd["rows"] if row["origin"] != "registry"]
    assert rows and all(row["origin"] is None for row in rows)


def test_extract_reads_nested_rows_and_fills_column_header():
    claims = [c("T1", 2, 3, "FooRetriever", 33.3, "overall", "FooRetriever (Ours)", "WRONG"),
              c("T1", 2, 1, "FooRetriever", 31.5, "Biology", "FooRetriever (Ours)", "")]
    answer = ClaimRows.of(claims)
    assert len(answer.rows) == 1 and len(answer.rows[0].cells) == 2
    recs = extract(BENCH, PAPER, load_dir(FIXTURE), lambda s, u, schema: answer, [])
    doc = load_dir(FIXTURE)
    by_col = {r.claim.col: r.claim.column_header for r in recs if r.claim.row == 2}
    assert by_col[1] == doc.tables[0].col_header(1) and by_col[3] == doc.tables[0].col_header(3)


def test_fixture_parses():
    doc = load_dir(FIXTURE)
    t1 = doc.tables[0]
    assert [t.id for t in doc.tables] == ["T1", "T2", "T3"] and t1.label == "tab:main"
    assert t1.col_header(1) == "StackExchange / Biology" and t1.rows[1][1] == "9.5"
    assert "99.9" not in doc.source
    assert doc.tables[2].rows[1][0] == "FooRetriever"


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
    assert boards["overall"]["key"]["split"] == "test"
    assert [(r["method"], r["score"], r["origin"], r["conflict"]) for r in boards["overall"]["rows"]] == [
        ("FooRetriever", 33.3, Origin.NEW_RESULT, False), ("BM25", 22.0, Origin.COPIED, True),
        ("BM25", 14.5, "registry", True), ("Contriever", 11.5, Origin.NEW_RESULT, False)]
    assert boards["overall"]["n_conflicts"] == 2
    assert not any(r["needs_review"] for r in boards["overall"]["rows"]) and boards["overall"]["n_needs_review"] == 0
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
    with pytest.raises(ValueError):
        Benchmark(id="x", name="X", metrics=[Metric(name="Acc")])
    acl = Benchmark(id="x", name="X", doi="10.18653/v1/2024.acl-long.1", metrics=[Metric(name="Acc")], venue="ACL")
    assert acl.s2_ref == "DOI:10.18653/v1/2024.acl-long.1" and acl.defining_paper_id.startswith("doi:")
    assert run(acl, claims=[])["leaderboards"] == []


REGISTRY = Path(__file__).parents[1] / "data/registry.json"


def test_registry_file():
    reg = {b.id: b for b in Registry.model_validate_json(REGISTRY.read_text()).benchmarks}
    assert set(reg) == {"culturalbench", "charxiv", "flex"}
    cb = reg["culturalbench"]
    assert [g.name for g in cb.subsets] == ["Question-Type", "Domain", "Region"]
    assert "Region: North Africa" in card(cb) and "GPT-4o" in card(reg["charxiv"])


def test_reference_baselines():
    bench = BENCH.model_copy(update={
        "subsets": [SubsetGroup(name="Domain", values=["Biology", "Earth Science"])],
        "baselines": BENCH.baselines + [
            Baseline(method="Human", kind=BaselineKind.HUMAN, agent_type="human", score=90.0, metric="nDCG@10"),
            Baseline(method="Random", kind=BaselineKind.RANDOM, score=1.0, metric="nDCG@10", subset="Earth Science")]})
    boards = {b["key"]["subset"]: b for b in run(bench)["leaderboards"]}
    assert "Human" not in [r["method"] for r in boards["overall"]["rows"]]
    assert [(r["method"], r["kind"]) for r in boards["overall"]["references"]] == [("Human", "human")]
    es = boards["Earth Science"]
    assert es["rows"] == [] and es["references"][0]["method"] == "Random" and es["key"]["agent_type"] is None


def test_subset_values_unique():
    with pytest.raises(ValueError, match="used by both"):
        Benchmark(id="x", name="X", arxiv_id="1", metrics=[Metric(name="Acc")],
                  subsets=[SubsetGroup(name="A", values=["v"]), SubsetGroup(name="B", values=["v"])])
    ok = Benchmark(id="x", name="X", arxiv_id="1", metrics=[Metric(name="Acc")],
                   subsets=["flat", SubsetGroup(name="A", values=["v"])])
    assert [(g.name, [t.name for t in g.values]) for g in ok.subsets] == [("", ["flat"]), ("A", ["v"])]


def test_aliases_canonicalize():
    b = Benchmark(id="x", name="X", arxiv_id="1", metrics=[Metric(name="Accuracy", aliases=["Acc"])],
                  splits=[{"name": "validation", "aliases": ["val", "dev"]}, "test"],
                  versions=[{"name": "Hard", "aliases": ["X-Hard"]}, "Easy"],
                  subsets=[{"name": "Q", "values": [{"name": "Single-Mode", "aliases": ["Single-mode questions"]}]}])
    k = ranking_key(b, "x-hard", "Val", "single-mode questions", "Acc. (%)", None, "standalone_model")
    assert (k["version"], k["split"], k["subset"], k["metric"]) == ("Hard", "validation", "Single-Mode", "Accuracy")
    assert ranking_key(b, None, None, "Avg.", "Accuracy", None, "x")["subset"] == "overall"
    with pytest.raises(ValueError, match="used by both"):
        Benchmark(id="x", name="X", arxiv_id="1", metrics=[Metric(name="A")], splits=[{"name": "a", "aliases": ["b"]}, "b"])


def test_model_as_its_own_backbone():
    assert ranking_key(BENCH, None, None, None, "nDCG@10", "GPT-4o", "standalone_model", "gpt-4o")["backbone"] is None
    assert ranking_key(BENCH, None, None, None, "nDCG@10", "GPT-4o", "single_agent", "ReAct")["backbone"] == "gpt-4o"


def test_label_as_table_id():
    claims = [c("tab:main", 2, 3, "FooRetriever", 33.3, "overall", "FooRetriever (Ours)", "Avg.")]
    [r] = run(claims=claims)["records"]
    assert r.claim.table_id == "T1" and r.claim_id.endswith("#T1.r2.c3") and r.status == Status.ACCEPTED


def test_fraction_tables_rescaled():
    pct = BENCH.model_copy(update={"metrics": [Metric(name="nDCG@10", percent=True)], "baselines": [
        Baseline(method="Human", kind=BaselineKind.HUMAN, agent_type="human", score=90.0, metric="nDCG@10")]})
    frac = [c("T1", 2, 3, "FooRetriever", 0.333, "overall", "FooRetriever (Ours)", "Avg.")]
    s = run(pct, claims=frac)
    [r] = s["records"]
    r.status, r.origin = Status.ACCEPTED, Origin.NEW_RESULT
    [board] = [b for b in rank(pct, [r]) if b["rows"]]
    assert (board["rows"][0]["score"], board["rows"][0]["reported_score"]) == (33.3, 0.333)
    assert board["references"][0]["score"] == 90.0


def _split_bench(**update):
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
    cl = Claim(method=method, backbone=None, agent_type=AgentType.STANDALONE_MODEL, setting=None, version=None,
               split=split, subset=subset, metric="Accuracy", score=score, table_id=table, row=0, col=0,
               row_label=method, column_header=subset or "Acc")
    return Record(claim_id=f"{paper}#{table}.{method}.{subset}", paper_id=paper, paper_title="P", paper_date="2026-01-01",
                  claim=cl, key=ranking_key(b, None, split, subset, "Accuracy", None, "standalone_model", method),
                  origin=origin, status=Status.ACCEPTED)


def _row(boards, method, split):
    return next(r for bd in boards if bd["key"]["split"] == split for r in bd["rows"] if r["method"] == method)


def test_split_inferred_from_anchor():
    b = _split_bench()
    recs = [_rec(b, "T1", "GPT-4o", 47.1, origin=Origin.COPIED), _rec(b, "T1", "Ours", 55.0, origin=Origin.NEW_RESULT),
            _rec(b, "T1", "Ours", 40.0, origin=Origin.NEW_RESULT, subset="Counting")]
    boards = rank(b, recs)
    ours = _row(boards, "Ours", "validation")
    assert ours["split_source"] == "inferred" and "GPT-4o" in ours["split_evidence"]
    assert _row(boards, "GPT-4o", "validation")["origin"] == "registry"
    assert _row(boards, "Ours", "validation") and any(
        bd["key"]["subset"] == "Counting" and bd["key"]["split"] == "validation" for bd in boards)


def test_split_inference_needs_agreement_and_precision():
    b = _split_bench()
    disagree = [_rec(b, "T1", "GPT-4o", 47.1), _rec(b, "T1", "gpt-4o", 50.2),
                _rec(b, "T2", "GPT-4o", 49.0, paper="arxiv:q"), _rec(b, "T2", "Ours", 60.0, paper="arxiv:q")]
    assert infer_splits(b, disagree) == {}
    assert infer_splits(b, [_rec(b, "T3", "GPT-4o", 47.0)])[("arxiv:p", "T3")][0] == "validation"
    assert infer_splits(b, [_rec(b, "T4", "GPT-4o", 0.502)])[("arxiv:p", "T4")][0] == "test"
    assert infer_splits(BENCH, [_rec(b, "T5", "GPT-4o", 47.1)]) == {}
    boards = rank(b, [_rec(b, "T6", "Ours", 60.0, split="test")])
    assert _row(boards, "Ours", "test")["split_source"] == "stated"


def test_default_split_assumed():
    b = _split_bench()
    assert _row(rank(b, [_rec(b, "T1", "Ours", 60.0)]), "Ours", "test")["split_source"] == "assumed"
    anchored = rank(b, [_rec(b, "T1", "GPT-4o", 47.1, origin=Origin.COPIED), _rec(b, "T1", "Ours", 60.0)])
    assert _row(anchored, "Ours", "validation")["split_source"] == "inferred"
    v = _split_bench(default_split="validation")
    assert _row(rank(v, [_rec(v, "T1", "Ours", 60.0)]), "Ours", "validation")["split_source"] == "assumed"
    shots = _split_bench(splits=[Term(name="Zero-shot"), Term(name="Few-shot")])
    assert _row(rank(shots, [_rec(shots, "T1", "Ours", 60.0)]), "Ours", None)["split_source"] is None
    assert Benchmark.model_validate({**b.model_dump(), "splits": ["val", {"name": "Test", "aliases": ["test set"]}]}
                                    ).assumed_split == "Test"
    single = next(r for bd in run()["leaderboards"] for r in bd["rows"] if r["method"] == "FooRetriever")
    assert single["split_source"] == "only_split"
    with pytest.raises(ValueError, match="default_split"):
        _split_bench().model_validate({**_split_bench().model_dump(), "default_split": "dev"})


def test_no_registry_splits_assumes_test():
    b = _split_bench(splits=[], baselines=[Baseline(method="GPT-4o", score=50.2, metric="Accuracy",
                                                    subset="Reasoning", agent_type="standalone_model")])
    boards = rank(b, [_rec(b, "T1", "Ours", 60.0), _rec(b, "T2", "Theirs", 55.0, split="Test", paper="arxiv:q")])
    assert {bd["key"]["split"] for bd in boards} == {"test"}
    assert [len(bd["rows"]) for bd in boards] == [3]
    assert _row(boards, "GPT-4o", "test")["split_source"] == "assumed"
    assert _row(boards, "Ours", "test")["split_source"] == "assumed"
    assert _row(boards, "Theirs", "test")["split_source"] == "stated"


def test_unstated_subset_is_overall():
    b = _split_bench()
    b = b.model_copy(update={"baselines": b.baselines + [Baseline(method="GPT-4o", score=48.0, metric="Accuracy",
                                                                   split="test", agent_type="standalone_model")]})
    boards = rank(b, [_rec(b, "T1", "Ours", 60.0, subset=None)])
    assert next(bd for bd in boards if any(r["method"] == "Ours" for r in bd["rows"]))["key"]["subset"] == "overall"


def test_subset_tree_and_pass_through():
    b = _split_bench()
    boards = {bd["key"]["subset"]: bd for bd in rank(b, [_rec(b, "T1", "Ours", 60.0, subset="Counting"),
                                                         _rec(b, "T1", "Ours", 70.0, subset="Brazil")])}
    assert (boards["Counting"]["subset_group"], boards["Counting"]["subset_parent"]) == ("Sub-Type", "Reasoning")
    assert boards["Counting"]["registry_subset"] and boards["Reasoning"]["subset_parent"] is None
    assert boards["Brazil"]["registry_subset"] is False
    with pytest.raises(ValueError, match="unknown parent"):
        _split_bench().model_validate({**_split_bench().model_dump(),
                                       "subsets": [{"name": "T", "values": [{"name": "A", "parent": "Z"}]}]})


LONGTABLE = r"""
\section{Results}
\begin{longtable}[c]{lcc}
\caption{Results on CharXiv \cite{charxiv}.}\label{tab:long} \\
\toprule
Model & Reasoning & Descriptive \\
\midrule
\endfirsthead
\multicolumn{3}{c}{Table \thetable{} -- continued} \\
Model & Reasoning & Descriptive \\
\midrule
\endhead
\midrule \multicolumn{3}{r}{Continued on next page} \\
\endfoot
\bottomrule
\endlastfoot
GPT-4o & 47.1 & 84.5 \\
FooVLM & 50.2 & 85.0 \\
\end{longtable}
"""


def test_longtable():
    (t,) = parse(LONGTABLE).tables
    assert t.label == "tab:long" and t.caption.startswith("Results on CharXiv")
    assert t.header == [["Model", "Reasoning", "Descriptive"]]
    assert t.rows == [["GPT-4o", "47.1", "84.5"], ["FooVLM", "50.2", "85.0"]]


def test_specialrule_ends_header():
    header, rows, _ = parse_rows(r"""\specialrule{.1em}{.05em}{.05em}
        Model & Avg \\ \specialrule{.05em}{.05em}{.05em}
        A & 1.0 \\ B & 2.0 \\ \specialrule{.1em}{.05em}{.05em}""")
    assert header == [["Model", "Avg"]] and rows == [["A", "1.0"], ["B", "2.0"]]
    header, rows, _ = parse_rows(r"Group & Model \\ Sub & Name \\ \specialrule{1pt}{0pt}{0pt} x & y \\")
    assert header == [["Group", "Model"], ["Sub", "Name"]] and rows == [["x", "y"]]


def test_select_needs_a_table_naming_the_benchmark():
    other = Benchmark(id="charxiv", name="CharXiv", arxiv_id="2406.18521", metrics=[Metric(name="Accuracy")])
    named = Paper(paper_id="arxiv:1", title="a", date="2026-02-01", arxiv_id="1")
    unnamed = Paper(paper_id="arxiv:2", title="b", date="2026-01-01", arxiv_id="2")
    docs = {"1": parse(LONGTABLE), "2": parse(r"We cite CharXiv in passing. \begin{tabular}{lc} M & MMMU \\ \midrule A & 1 \\ \end{tabular}")}
    kept, got, seen, log = select(other, [unnamed, named], fake_judge, lambda p: docs[p.arxiv_id], max_papers=5)
    assert [p.paper_id for p in kept] == ["arxiv:1"] and set(got) == {"arxiv:1"}
    assert seen == ["arxiv:1", "arxiv:2"]
    assert any("drop arxiv:2 (no table mentions CharXiv)" in x for x in log)
    kept, _, seen, _ = select(other, [unnamed, named], fake_judge, lambda p: docs[p.arxiv_id], max_papers=1)
    assert len(kept) == 1 and seen == ["arxiv:1"]


def test_web_discover(monkeypatch):
    calls = []

    def fake_arxiv(params):
        calls.append(params)
        if "id_list" in params:
            return [Paper(paper_id=f"arxiv:{i}", arxiv_id=i, title=f"P{i}") for i in params["id_list"].split(",")]
        return [Paper(paper_id="arxiv:2501.00003", arxiv_id="2501.00003", title="A Title, Exactly"),
                Paper(paper_id="arxiv:2501.00009", arxiv_id="2501.00009", title="A Title Exactly, v2")]

    monkeypatch.setattr(stages, "arxiv_entries", fake_arxiv)
    search = lambda system, user, schema: WebHits(papers=[
        WebHit(title="x", url="https://arxiv.org/abs/2501.00001v2"),
        WebHit(title="y", url="https://huggingface.co/papers/2501.00002"),
        WebHit(title="defining", url="https://arxiv.org/pdf/2407.12883"),
        WebHit(title="a title exactly", url="https://openreview.net/forum?id=abc"),
    ])
    got = stages.web_discover(BENCH, {"arxiv:2501.00002"}, search, queries=["q1", "q2"])
    assert [p.paper_id for p in got] == ["arxiv:2501.00001", "arxiv:2501.00003"]
    assert sum("id_list" in c for c in calls) == 1


def test_merge_keeps_first_copy():
    a = Paper(paper_id="arxiv:1", title="s2", contexts=["ctx"])
    assert merge([a], [Paper(paper_id="arxiv:1", title="web"), Paper(paper_id="arxiv:2", title="w")]) == \
        [a, Paper(paper_id="arxiv:2", title="w")]


def test_extract_retries_tables_one_at_a_time_when_output_is_cut_off():
    doc = load_dir(FIXTURE)
    calls = []

    def extractor(system, user, schema):
        n = len(re.findall(r"^### T\d+", user, re.M))
        calls.append(n)
        if n > 1 or "### T2" in user:
            return ClaimRows.model_validate_json('{"rows": [{"method": "x"')
        return ClaimRows.of([CLAIMS[0]])

    log = []
    recs = extract(BENCH, PAPER, doc, extractor, log)
    assert calls == [3, 1, 1, 1, 1, 1]
    assert [r.claim_id for r in recs] == ["arxiv:demo#T1.r0.c3"]
    assert len(log) == 2 and "T2 r0-r0: skipped" in log[0] and "T2 r1-r1: skipped" in log[1]


def test_triage_is_opt_in():
    cx = Benchmark(id="charxiv", name="CharXiv", arxiv_id="2406.18521", metrics=[Metric(name="Accuracy")])
    p = Paper(paper_id="arxiv:1", title="abstract never names it", date="2026-02-01", arxiv_id="1")
    calls = []

    def judge(system, user, schema):
        calls.append(schema)
        return TriageBatch(decisions=[Triage(index=0, keep=False, reason="no sign of CharXiv")])

    kept, _, _, _ = select(cx, [p], judge, lambda _: parse(LONGTABLE), max_papers=5)
    assert kept == [p] and calls == []
    kept, _, _, log = select(cx, [p], judge, lambda _: parse(LONGTABLE), max_papers=5, triage=True)
    assert kept == [] and "triage: drop arxiv:1 (no sign of CharXiv)" in log


def test_no_overall_means_default_category():
    b = _split_bench(unqualified_subset="Reasoning")
    assert not has_overall(b) and has_overall(BENCH)

    def bare(bench, method, score, header, subset=None, split="test"):
        r = _rec(bench, "T1", method, score, split=split, subset=subset)
        r.claim = r.claim.model_copy(update={"column_header": header, "subset": subset})
        r.key = ranking_key(bench, None, split, subset or "overall", "Accuracy", None, "standalone_model", method)
        return r

    recs = [bare(b, "Ours", 60.0, "CharXiv"), bare(b, "Mine", 55.0, "CharXiv", subset="overall"),
            bare(b, "Avg", 50.0, "Avg.", subset="overall")]
    boards = rank(b, recs)
    assert not any(bd["key"]["subset"] == "overall" for bd in boards)
    by = {r["method"]: (bd["key"]["subset"], r["subset_source"]) for bd in boards for r in bd["rows"] if r["origin"] != "registry"}
    assert by == {m: ("Reasoning", "assumed") for m in ("Ours", "Mine", "Avg")}
    plain = _split_bench()
    assert not [r for bd in rank(plain, [bare(plain, "Ours", 60.0, "CharXiv")]) for r in bd["rows"] if r["method"] == "Ours"]
    withov = b.model_copy(update={"baselines": b.baselines + [Baseline(method="GPT-4o", score=48.0, metric="Accuracy",
                                                                       split="test", agent_type="standalone_model")]})
    assert {bd["key"]["subset"] for bd in rank(withov, [bare(withov, "Ours", 60.0, "CharXiv")]) for r in bd["rows"]
            if r["method"] == "Ours"} == {"overall"}
    anchor = bare(b, "GPT-4o", 47.1, "CharXiv", split=None)
    assert infer_splits(b, [anchor])[("arxiv:p", "T1")][0] == "validation"
    with pytest.raises(ValueError, match="unqualified_subset"):
        _split_bench().model_validate({**_split_bench().model_dump(), "unqualified_subset": "Nope"})


def test_no_verify_skips_the_verifier():
    def no_verifier(system, user, schema):
        raise AssertionError("the verifier is not called with verify=False")

    graph = build_graph(extractor=lambda s, u, schema: ClaimRows.of(CLAIMS), verifier=no_verifier, judge=fake_judge,
                        fetch=lambda p: load_dir(FIXTURE), discover=lambda b, exclude: [PAPER], verify=False)
    s = graph.invoke({"benchmark": BENCH, "exclude": [], "prior": []})
    passed = [r for r in s["records"] if r.status != Status.FAILED_CHECKS]
    assert passed and s["leaderboards"]
    assert all(r.verify_skipped and r.verdict is None for r in passed)
    assert all(r.status in (Status.ACCEPTED, Status.NEEDS_REVIEW) for r in passed)
    assert not any(r.verify_skipped for r in s["records"] if r.status == Status.FAILED_CHECKS)
