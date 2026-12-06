import json
import re
import threading
import time
from pathlib import Path

import httpx
import pytest

from bmon import llm, net, stages
from bmon.graph import build_graph
from bmon.latex import load_dir, parse
from bmon.schemas import (AgentType, BackboneSource, Benchmark, Claim, ClaimRows, ErrorType, MethodInfo, MethodInfos,
                          Metric, Origin, Paper, Record, Registry, Status, SubsetGroup, TriageBatch, Verdict,
                          Verdicts)
from bmon.stages import (benchmark_cells, board_rows, claim_line, extract, generic_method, identify, rank,
                         verdict_status)
from test_pipeline import BENCH, CLAIMS, FIXTURE, PAPER, _rec, _split_bench, c, fake_judge, fake_verifier

REGISTRY = Path(__file__).parents[1] / "data/registry.json"


def test_charxiv_default_split_is_validation():
    cx = next(b for b in Registry.model_validate_json(REGISTRY.read_text()).benchmarks if b.id == "charxiv")
    assert cx.default_split == "validation" and cx.assumed_split == "validation"
    rec = _rec(cx, "T1", "FooVLM", 60.0, origin=Origin.NEW_RESULT)
    row = next(r for bd in rank(cx, [rec]) for r in bd["rows"] if r["method"] == "FooVLM")
    assert next(bd for bd in rank(cx, [rec]) if row in bd["rows"])["key"]["split"] == "validation"
    assert row["split_source"] == "assumed"


def test_extractor_sees_paper_context():
    seen = []

    def extractor(system, user, schema):
        seen.append(user)
        return ClaimRows.of([])

    extract(BENCH, PAPER, load_dir(FIXTURE), extractor, [])
    assert "PAPER CONTEXT" in seen[0] and "We introduce FooRetriever" in seen[0]
    assert "Retrieval for reasoning-heavy queries" in seen[0]


def test_generic_method_names():
    for name in ["Ours", "ours", "Ours (on Vision-R1-7B)", "Base", "Base (Start)", "Baseline", "Vanilla", "Our method",
                 "Proposed method", "Full model"]:
        assert generic_method(name), name
    for name in ["FooNet", "Qwen3.5-9B", "FooNet w/o X", "PRIOR - High", "Base-R1", "GPT-4o (base)"]:
        assert not generic_method(name), name


def test_generic_name_goes_to_review_even_if_verifier_accepts():
    claims = [c("T1", 2, 3, "Ours", 33.3, "overall", "FooRetriever (Ours)", "Avg.")]
    s = build_graph(extractor=lambda *_: ClaimRows.of(claims), verifier=fake_verifier, judge=fake_judge,
                    fetch=lambda p: load_dir(FIXTURE), discover=lambda b, ex: [PAPER]).invoke(
        {"benchmark": BENCH, "exclude": [], "prior": []})
    [r] = s["records"]
    assert r.verdict.supported and r.status == Status.NEEDS_REVIEW and r.review_flags == ["generic_method_name"]
    row = next(x for bd in s["leaderboards"] for x in bd["rows"] if x["method"] == "Ours")
    assert row["needs_review"] and "generic" in row["review_reason"] and "verifier" not in row["review_reason"]


WIDE = r"""
\begin{abstract}We present WideVLM.\end{abstract}
\section{Introduction}
WideVLM is a model.
\section{Results}
\begin{table}\caption{Results.}\label{tab:wide}
\begin{tabular}{lcccc}
\toprule
Model & MMMU & CharXiv & $\Delta$ CharXiv & Avg \\
\midrule
Qwen3.5-9B & 50.1 & 44.0 & +1.0 & 47.0 \\
WideVLM & 52.3 & 47.5 & +3.5 & 49.9 \\
\bottomrule
\end{tabular}
\end{table}
\begin{table}\caption{Per-benchmark results (models as columns).}\label{tab:t}
\begin{tabular}{lcc}
\toprule
Benchmark & Qwen3.5-9B & WideVLM \\
\midrule
MMMU & 50.1 & 52.3 \\
CharXiv (RQ) & 44.0 & 47.5 \\
\bottomrule
\end{tabular}
\end{table}
"""
CX = Benchmark(id="charxiv", name="CharXiv", arxiv_id="2406.18521", metrics=[Metric(name="Accuracy")])
WPAPER = Paper(paper_id="arxiv:w", title="WideVLM", date="2026-11-01", arxiv_id="w")


def cx(table, row, col, method, score):
    return Claim(method=method, backbone=None, agent_type=AgentType.STANDALONE_MODEL, setting=None, version=None,
                 split=None, subset=None, metric="Accuracy", score=score, table_id=table, row=row, col=col,
                 row_label=method, column_header="CharXiv")


def test_benchmark_cells():
    t1, t2 = parse(WIDE).tables
    assert benchmark_cells(CX, t1) == [(0, 2, 0), (1, 2, 0)]
    assert benchmark_cells(CX, t2) == [(1, 1, 0), (1, 2, 0)]
    cv = stages.cell_values
    assert cv("47.5†") == [47.5] and cv("47.5 ± 0.3") == [47.5] and cv("47.5 (+2.1)") == [47.5] and cv("47%") == [47]
    assert cv("76.8 70.4") == [76.8, 70.4] and cv("70.9/--") == [70.9, None] and cv("-- / 45.2") == [None, 45.2]
    assert cv("+1.0") is None and cv("Qwen3.5-9B") is None and cv("35B-A3B") is None and cv("--") is None
    assert stages.cell_score("76.8 70.4", 1) == 70.4 and stages.cell_score("76.8 70.4", 2) is None
    assert stages.cell_score("47.1 (best)", 0) == 47.1
    latency = parse(WIDE.replace(r"\caption{Results.}", r"\caption{Decoding latency.}")).tables[0]
    assert benchmark_cells(CX, latency) == []


def test_coverage_pass_recovers_missed_cells_only():
    calls = []

    def extractor(system, user, schema):
        calls.append((system, user))
        if "MISSING CELLS" not in user:
            return ClaimRows.of([cx("T1", 0, 2, "Qwen3.5-9B", 44.0)])
        if "### T1" in user:
            return ClaimRows.of([cx("T1", 1, 2, "WideVLM", 47.5), cx("T1", 1, 1, "WideVLM", 52.3)])
        return ClaimRows.of([cx("tab:t", 1, 2, "WideVLM", 47.5)])

    log = []
    recs = extract(CX, WPAPER, parse(WIDE), extractor, log)
    assert sorted(r.claim_id.split("#")[1] for r in recs) == ["T1.r0.c2", "T1.r1.c2", "T2.r1.c2"]
    missing = [u for s, u in calls if "MISSING CELLS" in u]
    assert len(missing) == 2 and "T1: r1.c2=47.5" in missing[0] and "r0.c2" not in missing[0].split("MISSING")[1]
    assert all(stages.prompts.EXTRACT_MISSING in s for s, u in calls if "MISSING CELLS" in u)
    assert any("coverage pass asked about 1 cells, recovered 1" in x for x in log)


MULTI = r"""
\section{Results}
\begin{table}\caption{General benchmarks. Results are thinking / non-thinking.}\label{tab:m}
\begin{tabular}{lcc}
\toprule
Benchmark & WideVLM & Qwen3.5 \\
\midrule
MMMU & 70.1 65.0 & 69.0 64.2 \\
CharXiv (RQ) & 76.8 70.4 & 77.8 69.9 \\
\bottomrule
\end{tabular}
\end{table}
"""


def test_cells_with_several_scores():
    def claim(col, part, score):
        method = "WideVLM" if col == 1 else "Qwen3.5"
        return cx("T1", 1, col, method, score).model_copy(update={"part": part, "row_label": "CharXiv (RQ)",
                                                                  "column_header": method})

    calls = []

    def extractor(system, user, schema):
        calls.append(user)
        if "MISSING CELLS" not in user:
            return ClaimRows.of([claim(1, 0, 76.8), claim(2, 0, 77.8)])
        assert "r1.c1 part 1 of '76.8 70.4'" in user and "r1.c2 part 1 of '77.8 69.9'" in user
        assert "part 0" not in user.split("MISSING CELLS")[1]
        return ClaimRows.of([claim(1, 1, 70.4), claim(2, 1, 69.9)])

    doc = parse(MULTI)
    recs = extract(CX, WPAPER, doc, extractor, [])
    assert sorted(r.claim_id.split("#")[1] for r in recs) == ["T1.r1.c1", "T1.r1.c1.p1", "T1.r1.c2", "T1.r1.c2.p1"]
    stages.check(CX, doc, recs)
    assert all(not r.failed_checks for r in recs)
    wrong = [r.model_copy(deep=True) for r in recs if r.claim_id.endswith("T1.r1.c1.p1")]
    wrong[0].claim.score = 76.8
    stages.check(CX, doc, wrong)
    assert wrong[0].failed_checks == ["score_mismatch"]
    p1 = next(r for r in recs if r.claim_id.endswith(".p1") and r.claim.col == 1)
    assert "cell=T1.r1.c1.p1" in claim_line(p1) and len(calls) == 2


def test_benchmarks_as_rows_tables():
    doc = parse(MULTI)

    def col_claim(col, **kw):
        return cx("T1", 1, col, "WideVLM" if col == 1 else "Qwen3.5", 76.8 if col == 1 else 77.8).model_copy(update=kw)

    ok = [Record(claim_id=f"arxiv:w#T1.r1.c{j}", paper_id="arxiv:w", paper_title="W", paper_date="2026-11-01",
                 claim=col_claim(j, row_label=lab)) for j, lab in ((1, "WideVLM"), (2, "CharXiv (RQ)"))]
    bad = Record(claim_id="arxiv:w#T1.r1.c2", paper_id="arxiv:w", paper_title="W", paper_date="2026-11-01",
                 claim=col_claim(2, row_label="WideVLM"))
    stages.check(CX, doc, ok + [bad])
    assert [r.failed_checks for r in ok] == [[], []] and bad.failed_checks == ["row_label_mismatch"]
    for name in ("CharXiv", "CharXiv (RQ)", "CharXiv - overall"):
        r = Record(claim_id="arxiv:w#T1.r1.c1", paper_id="arxiv:w", paper_title="W", paper_date="2026-11-01",
                   claim=col_claim(1, method=name, row_label="CharXiv (RQ)"))
        stages.check(CX, doc, [r])
        assert "method_is_benchmark" in r.failed_checks, name
    assert not stages.method_is_benchmark(CX, "WideVLM") and not stages.method_is_benchmark(CX, "CharXiv-tuned VLM")


def test_benchmark_named_methods_are_reasked_in_the_coverage_pass():
    calls, log = [], []

    def extractor(system, user, schema):
        calls.append(user)
        if "MISSING CELLS" not in user:
            return ClaimRows.of([cx("T1", 1, j, "CharXiv", v).model_copy(update={"row_label": "CharXiv (RQ)"})
                                 for j, v in ((1, 76.8), (2, 77.8))])
        return ClaimRows.of([cx("T1", 1, j, m, v).model_copy(update={"row_label": "CharXiv (RQ)"})
                             for j, m, v in ((1, "WideVLM", 76.8), (2, "Qwen3.5", 77.8))])

    doc = parse(MULTI)
    recs = extract(CX, WPAPER, doc, extractor, log)
    assert {r.claim.method for r in recs if r.claim.part == 0} == {"WideVLM", "Qwen3.5"}
    assert "row that names the benchmark" in calls[1].split("MISSING CELLS")[1]
    assert any("dropped 2 claims whose method is the benchmark's name" in x for x in log)
    assert "Benchmarks-as-rows" in stages.prompts.EXTRACT

def test_strict_schema_requires_part():
    schema = llm.strict(ClaimRows.model_json_schema())
    assert "part" in schema["$defs"]["ClaimCell"]["required"] and '"default"' not in json.dumps(schema)
    old = json.loads(cx("T1", 0, 0, "m", 1.0).model_dump_json())
    del old["part"]
    assert Claim.model_validate(old).part == 0


def test_no_coverage_pass_when_everything_is_claimed():
    calls = []

    def extractor(system, user, schema):
        calls.append(user)
        return ClaimRows.of([cx("T1", 0, 2, "Q", 44.0), cx("T1", 1, 2, "W", 47.5), cx("T2", 1, 1, "Q", 44.0),
                              cx("T2", 1, 2, "W", 47.5)])

    extract(CX, WPAPER, parse(WIDE), extractor, [])
    assert len(calls) == 1


SETUP_PAPER = r"""
\begin{abstract}We propose PRIOR, a reasoning recipe.\end{abstract}
\section{Introduction}
PRIOR trains chart reasoners.
\section{Method}
PRIOR is fine-tuned from Qwen2.5-VL-7B-Instruct with RL.
\section{Experimental Setup}
We compare against GPT-4o and a base model.
\section{Results}
\begin{table}\caption{CharXiv results.}\label{tab:r}
\begin{tabular}{lc}
\toprule
Model & CharXiv \\
\midrule
GPT-4o & 47.1 \\
Base & 40.0 \\
High & 50.0 \\
Mystery & 30.0 \\
\bottomrule
\end{tabular}
\end{table}
\begin{thebibliography}{1}\bibitem{x} Some Reference about OtherModel.\end{thebibliography}
"""


def setup_records():
    doc = parse(SETUP_PAPER)
    recs = [Record(claim_id=f"arxiv:s#T1.r{i}.c1", paper_id="arxiv:s", paper_title="PRIOR", paper_date="2026-11-01",
                   claim=cx("T1", i, 1, m, sc).model_copy(update={"backbone": "extractor-guess"}))
            for i, (m, sc) in enumerate([("GPT-4o", 47.1), ("Base", 40.0), ("High", 50.0), ("Mystery", 30.0)])]
    return doc, recs


def test_identify_tiers_and_blank_backbones():
    doc, recs = setup_records()
    calls = []

    def identifier(system, user, schema):
        assert schema is MethodInfos
        calls.append((system, user))
        idx = {m: int(i) for i, m in re.findall(r"^\[(\d+)\] method='([^']*)'", user, re.M)}
        if "FULL PAPER" not in user:
            assert "SETUP SECTIONS" in user and "We compare against GPT-4o" in user and "Some Reference" not in user
            return MethodInfos(methods=[
                MethodInfo(index=idx["GPT-4o"], name="GPT-4o", backbone="GPT-4o", source="knowledge",
                           evidence="an existing model evaluated as-is", is_paper_method=False),
                MethodInfo(index=idx["Base"], name="Qwen2.5-VL-7B-Instruct", backbone="Qwen2.5-VL-7B-Instruct",
                           source="setup_section", evidence="a base model", is_paper_method=False),
                MethodInfo(index=idx["High"], name="PRIOR - High", backbone=None, source="none", evidence="",
                           is_paper_method=True),
            ])
        assert "High" in user and "GPT-4o'" not in user
        assert "fine-tuned from Qwen2.5-VL-7B-Instruct" in user and "Some Reference" not in user
        return MethodInfos(methods=[MethodInfo(index=idx["High"], name="PRIOR - High",
                                               backbone="Qwen2.5-VL-7B-Instruct", source="paper",
                                               evidence="PRIOR is fine-tuned from Qwen2.5-VL-7B-Instruct",
                                               is_paper_method=True)])

    log = []
    identify(CX, WPAPER, doc, recs, identifier, log)
    assert len(calls) == 2 and calls[1][0].endswith(stages.prompts.IDENTIFY_FULL)
    got = {r.method_as_extracted: (r.claim.method, r.claim.backbone, r.backbone_source) for r in recs}
    assert got == {"GPT-4o": ("GPT-4o", "GPT-4o", BackboneSource.KNOWLEDGE),
                   "Base": ("Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B-Instruct", BackboneSource.SETUP_SECTION),
                   "High": ("PRIOR - High", "Qwen2.5-VL-7B-Instruct", BackboneSource.PAPER),
                   "Mystery": ("Mystery", None, None)}
    assert any("no answer for 1 of 4 methods" in x for x in log)
    line = claim_line(next(r for r in recs if r.method_as_extracted == "High"))
    assert "printed_as=High" in line and "backbone_from=paper: PRIOR is fine-tuned" in line


def test_identify_source_none_leaves_backbone_blank():
    doc, recs = setup_records()

    def identifier(system, user, schema):
        return MethodInfos(methods=[MethodInfo(index=int(i), name=m, backbone="Guess", source="none", evidence="",
                                               is_paper_method=False)
                                    for i, m in re.findall(r"^\[(\d+)\] method='([^']*)'", user, re.M)])

    identify(CX, WPAPER, doc, recs, identifier, [])
    assert all(r.claim.backbone is None and r.backbone_source == BackboneSource.NONE for r in recs)


def test_identify_runs_before_check_in_the_graph():
    order = []
    claims = [c("T1", 2, 3, "Ours", 33.3, "overall", "FooRetriever (Ours)", "Avg.")]

    def identifier(system, user, schema):
        order.append("identify")
        return MethodInfos(methods=[MethodInfo(index=0, name="FooRetriever", backbone="Contriever",
                                               source="setup_section", evidence="initialised from Contriever",
                                               is_paper_method=True)])

    def verifier(system, user, schema):
        order.append("verify")
        assert "method=FooRetriever" in user and "printed_as=Ours" in user
        return fake_verifier(system, user, schema)

    s = build_graph(extractor=lambda *_: ClaimRows.of(claims), verifier=verifier, judge=fake_judge,
                    identifier=identifier, fetch=lambda p: load_dir(FIXTURE),
                    discover=lambda b, ex: [PAPER]).invoke({"benchmark": BENCH, "exclude": [], "prior": []})
    [r] = s["records"]
    assert order == ["identify", "verify"]
    assert r.status == Status.ACCEPTED and not r.review_flags
    assert r.key["backbone"] == "contriever"
    row = next(x for bd in s["leaderboards"] for x in bd["rows"] if x["claim_id"] == r.claim_id)
    assert row["backbone_source"] == "setup_section"


def v(*errors, supported=False):
    return Verdict(claim_id="x", supported=supported, errors=list(errors), explanation="e")


def test_verifier_split_ignored_subset_refutes():
    assert verdict_status(v(ErrorType.WRONG_SPLIT)) == Status.ACCEPTED
    assert verdict_status(v(ErrorType.WRONG_SUBSET)) == Status.REFUTED
    assert verdict_status(v(ErrorType.WRONG_SPLIT, ErrorType.WRONG_SUBSET)) == Status.REFUTED
    assert verdict_status(v(ErrorType.WRONG_METHOD)) == Status.REFUTED
    assert verdict_status(v(ErrorType.INSUFFICIENT_EVIDENCE)) == Status.NEEDS_REVIEW
    assert verdict_status(v(ErrorType.WRONG_SPLIT, ErrorType.INSUFFICIENT_EVIDENCE)) == Status.NEEDS_REVIEW
    assert verdict_status(v(supported=True)) == Status.ACCEPTED
    assert verdict_status(v()) == Status.NEEDS_REVIEW
    assert verdict_status(None) == Status.NEEDS_REVIEW


def test_verifier_schema():
    offered = json.dumps(Verdicts.model_json_schema())
    assert "wrong_subset" in offered and "wrong_split" in offered and "wrong_split_or_subset" not in offered


def row(method, score, order, tol=0.05, cid=None, setting=None):
    return {"method": method, "setting": setting, "score": score, "paper_date": None,
            "claim_id": cid or f"{method}@{order}", "also_reported_by": [], "_order": order, "_tol": tol}


def test_provenance_rules():
    rows = board_rows([
        row("FooNet", 60.0, (1, "2026-03", "a")),
        row("GPT-4o", 47.1, (0, "", 0), cid="registry"),
        row("gpt-4o", 47.1, (1, "2026-01", "b")),
        row("GPT-4o", 47, (1, "2026-02", "c"), tol=0.5),
        row("GPT-4o", 49.0, (1, "2026-04", "d")),
    ], hib=True)
    assert [(r["method"], r["score"], r["conflict"]) for r in rows] == [
        ("FooNet", 60.0, False), ("GPT-4o", 49.0, True), ("GPT-4o", 47.1, True)]
    reg = next(r for r in rows if r["claim_id"] == "registry")
    assert reg["also_reported_by"] == ["gpt-4o@(1, '2026-01', 'b')", "GPT-4o@(1, '2026-02', 'c')"]
    assert not any(k.startswith("_") for r in rows for k in r)


def test_setting_is_part_of_the_entry():
    rows = board_rows([
        row("GPT-4o", 47.1, (0, "", 0), cid="registry"),
        row("GPT-4o", 52.0, (1, "2026-01", "a"), setting="5-shot CoT"),
        row("GPT-4o", 52.0, (1, "2026-02", "b"), setting="5-shot  cot"),
        row("GPT-4o", 55.0, (1, "2026-03", "c"), setting="5-Shot CoT"),
        row("GPT-4o", 47.1, (1, "2026-04", "d"), setting="zero-shot"),
    ], hib=True)
    got = {(r["setting"], r["score"]): (r["conflict"], r["also_reported_by"]) for r in rows}
    assert got == {(None, 47.1): (False, []), ("5-shot CoT", 52.0): (True, ["GPT-4o@(1, '2026-02', 'b')"]),
                   ("5-Shot CoT", 55.0): (True, []), ("zero-shot", 47.1): (False, [])}


def test_rank_rows_carry_setting():
    b = _split_bench()
    r = _rec(b, "T1", "GPT-4o", 49.0, split="validation")
    r.claim = r.claim.model_copy(update={"setting": "CoT"})
    rows = [x for bd in rank(b, [r]) for x in bd["rows"] if x["method"] == "GPT-4o" and x["origin"] != "registry"]
    assert [(x["setting"], x["conflict"]) for x in rows] == [("CoT", False)]


def test_provenance_earliest_paper_wins_and_rank_uses_it():
    b = _split_bench()
    a = _rec(b, "T1", "NewVLM", 55.0, origin=Origin.NEW_RESULT, paper="arxiv:a")
    a.paper_date = "2026-01-01"
    z = _rec(b, "T1", "NewVLM", 55.0, origin=Origin.NEW_RESULT, paper="arxiv:z")
    z.paper_date = "2026-06-01"
    gpt = _rec(b, "T2", "GPT-4o", 47.1, origin=Origin.RERUN, split="validation")
    boards = rank(b, [z, a, gpt])
    rows = [r for bd in boards for r in bd["rows"]]
    [new] = [r for r in rows if r["method"] == "NewVLM"]
    assert new["paper_id"] == "arxiv:a" and new["also_reported_by"] == [z.claim_id] and not new["conflict"]
    [g] = [r for r in rows if r["method"] == "GPT-4o" and r["score"] == 47.1]
    assert g["origin"] == "registry" and g["also_reported_by"] == [gpt.claim_id]
    cp = _rec(b, "T3", "Unseen", 10.0, origin=Origin.COPIED)
    assert any(r["method"] == "Unseen" for bd in rank(b, [cp]) for r in bd["rows"])


def test_conflict_needs_same_board():
    b = _split_bench()
    val = _rec(b, "T1", "GPT-4o", 49.0, split="validation")
    rows = [r for bd in rank(b, [val]) for r in bd["rows"] if r["method"] == "GPT-4o"]
    assert sorted((r["score"], r["conflict"]) for r in rows) == [(47.1, True), (49.0, True), (50.2, False)]


class FakeHTTP:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def __call__(self, method, url, **kw):
        self.calls += 1
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        status, content = step
        return httpx.Response(status, request=httpx.Request(method, url), json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.01}})


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(llm, "supported_parameters", lambda m: frozenset({"temperature"}))
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")


OK = (200, '{"decisions": []}')


def test_llm_retries_network_errors_and_tallies_usage(offline, monkeypatch, tmp_path):
    http = FakeHTTP([httpx.ReadTimeout("slow"), httpx.ConnectError("reset"), (503, ""), OK])
    monkeypatch.setattr(net.httpx, "request", http)
    usage = llm.Usage()
    out = llm.make_llm("m", cache=None, usage=usage)("sys", "user", TriageBatch)
    assert out == TriageBatch(decisions=[]) and http.calls == 4
    total = usage.summary()["total"]
    assert {k: total[k] for k in ("calls", "cache_hits", "prompt_tokens", "completion_tokens", "cost_usd")} == {
        "calls": 1, "cache_hits": 0, "prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.01}
    assert total["http_errors"] == 0 and total["parse_errors"] == 0 and total["seconds"] > 0


def test_llm_gives_up_after_attempts(offline, monkeypatch):
    monkeypatch.setattr(net.httpx, "request", FakeHTTP([httpx.ReadTimeout("slow")] * 5))
    with pytest.raises(httpx.ReadTimeout):
        llm.make_llm("m", cache=None, usage=llm.Usage())("s", "u", TriageBatch)


def test_llm_cache(offline, monkeypatch, tmp_path):
    http = FakeHTTP([(200, '{"decisions": [{"index"'), OK, OK])
    monkeypatch.setattr(net.httpx, "request", http)
    usage = llm.Usage()
    call = llm.make_llm("m", cache=tmp_path, usage=usage)
    with pytest.raises(Exception):
        call("s", "u", TriageBatch)
    assert not list(tmp_path.iterdir())
    call("s", "u", TriageBatch)
    call("s", "u", TriageBatch)
    assert http.calls == 2 and len(list(tmp_path.glob("*.json"))) == 1
    call("s", "different user prompt", TriageBatch)
    assert http.calls == 3
    t = usage.summary()["total"]
    assert (t["calls"], t["cache_hits"], t["prompt_tokens"]) == (4, 1, 30)
    monkeypatch.setattr(net.httpx, "request", FakeHTTP([OK]))
    llm.make_llm("other", cache=tmp_path, usage=usage)("s", "u", TriageBatch)
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_net_get_retries(monkeypatch):
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    script = [httpx.ConnectTimeout("x"), httpx.Response(429), httpx.Response(200, text="ok")]
    monkeypatch.setattr(net.httpx, "request", lambda method, url, **kw: (s := script.pop(0)) and (
        (_ for _ in ()).throw(s) if isinstance(s, Exception) else s))
    assert net.get("https://example.org").text == "ok" and not script


def test_parallel_matches_serial_and_isolates_failures():
    papers = [Paper(paper_id=f"arxiv:{i}", title=f"P{i}", date=f"2026-10-0{i}", arxiv_id=str(i)) for i in range(1, 5)]
    lock, live, peak = threading.Lock(), [0], [0]

    def extractor(system, user, schema):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        if "PAPER: P3" in user:
            raise RuntimeError("boom")
        return ClaimRows.of(CLAIMS)

    def go(workers):
        peak[0] = 0
        g = build_graph(extractor=extractor, verifier=fake_verifier, judge=fake_judge, workers=workers,
                        fetch=lambda p: load_dir(FIXTURE), discover=lambda b, ex: papers)
        return g.invoke({"benchmark": BENCH, "exclude": [], "prior": []}), peak[0]

    (serial, peak_serial), (par, peak_par) = go(1), go(4)
    assert peak_serial == 1 and peak_par > 1
    assert [r.model_dump() for r in par["records"]] == [r.model_dump() for r in serial["records"]]
    assert par["leaderboards"] == serial["leaderboards"] and par["log"] == serial["log"]
    assert {r.paper_id for r in par["records"]} == {"arxiv:1", "arxiv:2", "arxiv:4"}
    assert any(x.startswith("extract arxiv:3 T1: skipped, RuntimeError: boom") for x in par["log"])


def test_doc_sections():
    doc = parse(SETUP_PAPER)
    assert [t for _, _, t in doc.sections] == ["Introduction", "Method", "Experimental Setup", "Results"]
    start, end, _ = doc.sections[2]
    assert "We compare against GPT-4o" in doc.source[start:end]


def test_rerank_cli_on_saved_claims(tmp_path, monkeypatch):
    from bmon import cli
    out = tmp_path / "bright"
    out.mkdir()
    rec = _rec(BENCH, "T1", "FooRetriever", 33.3, origin=Origin.NEW_RESULT, subset=None)
    rec.claim = rec.claim.model_copy(update={"metric": "nDCG@10"})
    rec.key = stages.ranking_key(BENCH, None, None, None, "nDCG@10", None, "standalone_model", "FooRetriever")
    (out / "claims.jsonl").write_text(rec.model_dump_json() + "\n")
    reg = tmp_path / "reg.json"
    reg.write_text(Registry(benchmarks=[BENCH]).model_dump_json())
    monkeypatch.setattr("sys.argv", ["bmon", str(reg), "bright", "--out", str(tmp_path), "--rerank"])
    cli.main()
    boards = json.loads((out / "leaderboards.json").read_text())
    assert {r["method"] for bd in boards for r in bd["rows"]} == {"FooRetriever", "BM25"}
    assert all("conflict" in r for bd in boards for r in bd["rows"])


def test_pinned_papers(monkeypatch):
    found = [Paper(paper_id="arxiv:1", title="a", contexts=["ctx"]), Paper(paper_id="arxiv:2", title="b"),
             Paper(paper_id="s2:x", title="c")]
    looked_up = []

    def fake_arxiv(params):
        looked_up.append(params["id_list"])
        return [Paper(paper_id=f"arxiv:{i}", arxiv_id=i, title="from arXiv") for i in params["id_list"].split(",")]

    monkeypatch.setattr(stages, "arxiv_entries", fake_arxiv)
    got = stages.pinned(found, ["arxiv:2", "arxiv:9", "arxiv:1", "doi:gone"])
    assert [p.paper_id for p in got] == ["arxiv:2", "arxiv:9", "arxiv:1"]
    assert got[2].contexts == ["ctx"] and looked_up == ["9"]


def test_big_table_is_split_by_rows():
    calls = []

    def extractor(system, user, schema):
        rows = [int(i) for i in re.findall(r"^r(\d+):", user, re.M)]
        calls.append(rows)
        if len(rows) > 1:
            return ClaimRows.model_validate_json('{"rows": [{"method": "x"')
        i = rows[0]
        return ClaimRows.of([cx("T1", i, 1, m, s) for m, s in [(("Qwen3.5-9B", "WideVLM")[i], (44.0, 47.5)[i])]])

    doc = parse(MULTI.replace("CharXiv (RQ)", "Other").replace("General benchmarks.", "CharXiv and others."))
    t = doc.tables[0]
    log = []
    recs = extract(CX, WPAPER, doc, extractor, log)
    assert calls == [[0, 1], [0, 1], [0], [1]] and not log
    assert sorted(r.claim_id.split("#")[1] for r in recs) == ["T1.r0.c1", "T1.r1.c1"]
    from bmon.latex import render
    assert "showing rows r1-r1 of 2" in render(t, range(1, 2)) and "r0:" not in render(t, range(1, 2))
    assert render(t, range(0, 2)) == render(t)


def test_verifier_told_benchmark_defaults():
    reg = {b.id: b for b in Registry.model_validate_json(REGISTRY.read_text()).benchmarks}
    seen = []

    def verifier(system, user, schema):
        seen.append((system, user))
        return Verdicts(verdicts=[])

    doc = parse(WIDE)
    recs = [Record(claim_id="arxiv:w#T1.r0.c2", paper_id="arxiv:w", paper_title="W", paper_date=None,
                   claim=cx("T1", 0, 2, "Qwen3.5-9B", 44.0).model_copy(update={"subset": "Reasoning"}))]
    stages.check(reg["charxiv"], doc, recs)
    stages.verify(reg["charxiv"], doc, recs, verifier)
    system, user = seen[0]
    assert "DEFAULT SUBSET: CharXiv has no overall score" in user and "is a Reasoning score" in user
    assert "which achieves 47.1% accuracy" in user
    assert "DEFAULT SPLIT: a CharXiv score whose split the paper does not state is ranked as validation" in user
    assert "unless the\nDEFAULTS below" in system
    assert "DEFAULT SUBSET" not in stages.prompts.defaults_note(reg["culturalbench"])
    assert stages.prompts.defaults_note(reg["flex"]) == ""


def test_extract_keeps_first_pass_when_coverage_call_errors():
    def extractor(system, user, schema):
        if "MISSING CELLS" in user:
            raise httpx.HTTPStatusError("400", request=httpx.Request("POST", "u"), response=httpx.Response(400))
        return ClaimRows.of([cx("T1", 0, 2, "Qwen3.5-9B", 44.0)])

    log = []
    recs = extract(CX, WPAPER, parse(WIDE), extractor, log)
    assert [r.claim_id for r in recs] == ["arxiv:w#T1.r0.c2"]
    assert any("coverage pass failed (HTTPStatusError" in x for x in log)


def test_extract_non_parse_error_skips_only_that_table():
    def extractor(system, user, schema):
        if "### T2" in user:
            raise httpx.ReadTimeout("slow")
        return ClaimRows.of([cx("T1", 0, 2, "Qwen3.5-9B", 44.0), cx("T1", 1, 2, "WideVLM", 47.5)])

    log = []
    recs = extract(CX, WPAPER, parse(WIDE), extractor, log)
    assert {r.claim_id.split("#")[1] for r in recs} == {"T1.r0.c2", "T1.r1.c2"}
    assert any("T2: skipped, ReadTimeout" in x for x in log)


def test_identify_full_paper_failure_keeps_first_pass():
    doc, recs = setup_records()

    def identifier(system, user, schema):
        if "FULL PAPER" in user:
            raise httpx.ReadTimeout("slow")
        idx = {m: int(i) for i, m in re.findall(r"^\[(\d+)\] method='([^']*)'", user, re.M)}
        return MethodInfos(methods=[
            MethodInfo(index=idx["Base"], name="Qwen2.5-VL-7B-Instruct", backbone="Qwen2.5-VL-7B-Instruct",
                       source="setup_section", evidence="a base model", is_paper_method=False),
            MethodInfo(index=idx["High"], name="PRIOR - High", backbone=None, source="none", evidence="",
                       is_paper_method=True)])

    log = []
    identify(CX, WPAPER, doc, recs, identifier, log)
    got = {r.method_as_extracted: (r.claim.method, r.claim.backbone) for r in recs}
    assert got["Base"] == ("Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B-Instruct") and got["High"] == ("PRIOR - High", None)
    assert got["GPT-4o"] == ("GPT-4o", None)
    assert any("full-paper pass failed, ReadTimeout" in x for x in log)


BLOCKS = r"""
\section{Results}
\begin{table}\caption{CharXiv results by host model.}
\begin{tabular}{lc}
\toprule
Method & CharXiv \\
\midrule
\multicolumn{2}{l}{Qwen3-VL-4B} \\
Full cache & 40.0 \\
\multicolumn{2}{l}{Qwen3-VL-8B} \\
Full cache & 45.0 \\
\bottomrule
\end{tabular}
\end{table}
\bibliography{refs}
\appendix
\section{More}
All methods are evaluated with the R-KV host.
"""


def test_identify_is_per_row_and_reads_the_appendix():
    doc = parse(BLOCKS)
    recs = [Record(claim_id=f"arxiv:b#T1.r{i}.c1", paper_id="arxiv:b", paper_title="B", paper_date=None,
                   claim=cx("T1", i, 1, "Full cache", s)) for i, s in [(1, 40.0), (3, 45.0)]]
    users = []

    def identifier(system, user, schema):
        users.append(user)
        rows = re.findall(r"^\[(\d+)\] method='Full cache' \| table=T1 \| row=r(\d+)", user, re.M)
        if "FULL PAPER" not in user:
            assert len(rows) == 2
            return MethodInfos(methods=[MethodInfo(index=int(i), name="Full cache", backbone=None, source="none",
                                                   evidence="", is_paper_method=True) for i, _ in rows])
        assert "evaluated with the R-KV host" in user
        return MethodInfos(methods=[MethodInfo(index=int(i), name="Full cache",
                                               backbone="Qwen3-VL-4B" if r == "1" else "Qwen3-VL-8B", source="paper",
                                               evidence="block header", is_paper_method=True) for i, r in rows])

    identify(CX, WPAPER, doc, recs, identifier, [])
    assert [r.claim.backbone for r in recs] == ["Qwen3-VL-4B", "Qwen3-VL-8B"]
    assert "publicly released model evaluated as-is" in stages.prompts.IDENTIFY


def test_rerank_applies_new_registry_aliases():
    b = _split_bench()
    r = _rec(b, "T1", "Ours", 60.0, subset="RQ")
    assert r.key["subset"] == "RQ"
    b2 = b.model_copy(update={"subsets": [SubsetGroup(name="Type", values=[{"name": "Reasoning",
                                                                                   "aliases": ["RQ"]}])]})
    b2 = Benchmark.model_validate(b2.model_dump())
    subsets = {bd["key"]["subset"] for bd in rank(b2, [r]) for x in bd["rows"] if x["method"] == "Ours"}
    assert subsets == {"Reasoning"}


def test_cell_values_placeholders_and_latex_spreads():
    cv = stages.cell_values
    assert cv("N/A") is None and cv("45.2/n/a") == [45.2, None] and cv("N/A / 45.2") == [None, 45.2]
    assert cv("45.2 N/A") == [45.2, None] and stages.cell_score("N/A / 45.2", 1) == 45.2
    assert cv("47.1_ ± 0.3") == [47.1] and cv("47.1^*") == [47.1]


def test_coverage_filters_keep_real_score_columns():
    h = stages.NOT_SCORE_HEADER
    for keep in ["MS-COCO", "Second-order", "Std. Acc", "CharXiv / RQ"]:
        assert not h.search(keep), keep
    for skip in ["ms per step", "Latency (ms)", "Std", "# Tokens", "Peak (GB)", "Δ CharXiv", "sec"]:
        assert h.search(skip), skip
    c = stages.NOT_SCORE_CAPTION
    assert not c.search("Accuracy (%), gains in parentheses") and not c.search("A memory-augmented agent on CharXiv")
    assert c.search("Decoding peak memory and latency") and c.search("correct answers out of 640")


def test_extractor_sees_registry_defaults():
    reg = {b.id: b for b in Registry.model_validate_json(REGISTRY.read_text()).benchmarks}
    seen = []
    extract(reg["charxiv"], WPAPER, parse(WIDE), lambda s, u, schema: seen.append((s, u)) or ClaimRows.of([]), [])
    system, user = seen[0]
    assert "ranked as validation" in user and 'labelled only "CharXiv" (null subset) is ranked as Reasoning' in user
    assert "ranked as test" not in system
    assert stages.prompts.extract_defaults(reg["flex"]) == ""


def test_discover_dedupes(monkeypatch):
    page = {"data": [{"citingPaper": {"paperId": "a", "externalIds": {"ArXiv": "1"}, "title": "t"}},
                     {"citingPaper": {"paperId": "b", "externalIds": {"ArXiv": "1"}, "title": "t2"}}], "next": None}
    monkeypatch.setattr(stages, "s2_get", lambda url, params: page)
    assert [p.paper_id for p in stages.discover(BENCH, set())] == ["arxiv:1"]


def test_web_search_is_never_cached(monkeypatch, tmp_path):
    from bmon import cli
    made = []

    class Stop(Exception):
        pass

    monkeypatch.setattr(cli, "make_llm", lambda model, **kw: made.append((model, kw)) or (lambda *a: None))
    monkeypatch.setattr(cli, "build_graph", lambda *a, **kw: (_ for _ in ()).throw(Stop()))
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr("sys.argv", ["bmon", str(REGISTRY), "charxiv", "--web", "--out", str(tmp_path)])
    with pytest.raises(Stop):
        cli.main()
    web = [kw for m, kw in made if kw.get("web")]
    assert web == [{"web": True, "cache": None}] and all(kw["cache"] == llm.CACHE for m, kw in made if not kw.get("web"))


def test_a_failed_verifier_call_only_unsettles_its_table():
    doc, log = parse(WIDE), []
    recs = [Record(claim_id=f"arxiv:w#{t}.r0.c1", paper_id="arxiv:w", paper_title="W", paper_date=None,
                   claim=cx(t, 0, 1, "Qwen3.5-9B", 44.0)) for t in ("T1", "T2")]

    def verifier(system, user, schema):
        if "arxiv:w#T1" in user:
            raise ValueError("answer cut off")
        return Verdicts(verdicts=[Verdict(claim_id="arxiv:w#T2.r0.c1", supported=True, errors=[], explanation="ok")])

    stages.verify(CX, doc, recs, verifier, log=log)
    assert [r.status for r in recs] == [Status.NEEDS_REVIEW, Status.ACCEPTED]
    assert log == ["verify arxiv:w T1: ValueError: answer cut off"]


def test_transient_fetch_errors_leave_the_paper_unseen():
    papers = [WPAPER.model_copy(update={"paper_id": f"arxiv:{i}", "arxiv_id": str(i)}) for i in ("pdf", "net")]

    def fetch(p):
        if p.arxiv_id == "pdf":
            raise FileNotFoundError("arXiv has only a PDF for this paper")
        raise httpx.ConnectError("timed out")

    kept, _, seen, log = stages.select(CX, papers, None, fetch, max_papers=5)
    assert kept == [] and seen == ["arxiv:pdf"] and len([x for x in log if x.startswith("fetch")]) == 2


def test_merge_usage_adds_every_level():
    one = llm.Usage()
    with llm.stage("verify", "arxiv:a"):
        one.add("m", {"prompt_tokens": 10, "cost": 0.5}, cached=False)
    s = one.summary()
    m = llm.merge_usage(s, s)
    assert m["total"]["cost_usd"] == 1.0 and m["stages"]["verify"]["models"]["m"]["prompt_tokens"] == 20
    assert m["papers"]["arxiv:a"]["calls"] == 2 and llm.merge_usage(None, s) == s
