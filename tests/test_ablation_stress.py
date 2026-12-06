import json
import random
import re
from pathlib import Path

import pytest

from bmon import cli, llm, stages, stress
from bmon.graph import build_graph
from bmon.latex import load_dir, parse
from bmon.schemas import (AgentType, BackboneSource, Claim, ClaimRows, ErrorType, Record, Registry, Status, Verdict,
                          Verdicts)
from test_pipeline import BENCH, CLAIMS, FIXTURE, PAPER, fake_judge, run

REGISTRY = Path(__file__).parents[1] / "data/registry.json"
CXR = next(b for b in Registry.model_validate_json(REGISTRY.read_text()).benchmarks if b.id == "charxiv")


def test_no_verify_graph_never_calls_the_verifier():
    def verifier(system, user, schema):
        raise AssertionError("--no-verify must not call the verifier")

    graph = build_graph(extractor=lambda s, u, schema: ClaimRows.of(CLAIMS), verifier=verifier, judge=fake_judge,
                        fetch=lambda p: load_dir(FIXTURE), discover=lambda b, exclude: [PAPER], verify=False)
    s = graph.invoke({"benchmark": BENCH, "exclude": [], "prior": []})
    status = {r.claim_id.split("#")[1]: r for r in s["records"]}
    assert status["T1.r1.c1"].status == Status.FAILED_CHECKS and not status["T1.r1.c1"].verify_skipped
    assert status["T2.r1.c1"].status == Status.ACCEPTED
    assert all(r.verify_skipped and r.verdict is None for r in s["records"] if r.status != Status.FAILED_CHECKS)
    rows = [x for bd in s["leaderboards"] for x in bd["rows"] if x["origin"] != "registry"]
    assert rows and all(x["verify_skipped"] for x in rows)
    assert "verify: skipped (--no-verify)" in s["log"]


def test_without_verifier_copies_and_keeps_rule_flags():
    records = run()["records"]
    gen = next(r for r in records if r.status == Status.ACCEPTED).model_copy(deep=True)
    gen.review_flags = ["generic_method_name"]
    ablated = stages.without_verifier(records + [gen])
    by_id = {r.claim_id: r for r in records}
    for x in ablated:
        if x.status == Status.FAILED_CHECKS:
            assert x.failed_checks and not x.verify_skipped
        else:
            assert x.verify_skipped and x.verdict is None
    assert ablated[-1].status == Status.NEEDS_REVIEW and stages.review_reason(ablated[-1]).startswith("method name is")
    refuted = next(r for r in records if r.status == Status.REFUTED)
    assert next(x for x in ablated if x.claim_id == refuted.claim_id).status == Status.ACCEPTED
    assert by_id[refuted.claim_id].status == Status.REFUTED


def test_rerank_no_verify_writes_beside_the_run(tmp_path):
    s = run()
    out = tmp_path / BENCH.id
    m = cli.write_run(out, BENCH, s["records"], s["leaderboards"], llm.Usage().summary(), None)
    reg = tmp_path / "registry.json"
    reg.write_text(Registry(benchmarks=[BENCH]).model_dump_json())
    before = (out / "leaderboards.json").read_text()
    cli.main([str(reg), BENCH.id, "--rerank", "--no-verify", "--out", str(tmp_path)])
    assert (out / "leaderboards.json").read_text() == before
    nv = json.loads((out / "metrics.no_verify.json").read_text())
    cmp = nv["vs_verifier"]
    assert cmp["ranked_only_without"] == 1 and cmp["refuted_ranked_by_error"] == {"wrong_method": 1}
    assert cmp["claims_ranked_only_without"] == ["arxiv:demo#T2.r1.c1"]
    assert cmp["rows_without"] == cmp["rows_with"] + 1
    assert nv["verifier"]["claims_skipped"] == m["funnel"]["claims_passed_checks"]
    boards = json.loads((out / "leaderboards.no_verify.json").read_text())
    assert any(x["claim_id"] == "arxiv:demo#T2.r1.c1" for bd in boards for x in bd["rows"])

    from bmon import reviews
    kept = next(x["claim_id"] for bd in s["leaderboards"] for x in bd["rows"] if x["origin"] != "registry")
    reviews.save(out, {kept: {"decision": "reject", "by": "human"}})
    cli.main([str(reg), BENCH.id, "--rerank", "--no-verify", "--out", str(tmp_path)])
    again = json.loads((out / "metrics.no_verify.json").read_text())["vs_verifier"]
    assert again["claims_ranked_only_without"] == ["arxiv:demo#T2.r1.c1"] and again["rows_with"] == cmp["rows_with"]


STRESS = r"""
\section{Results}
We evaluate on CharXiv.
\begin{table}\caption{Results on several benchmarks.}
\begin{tabular}{lcc}
\toprule
Model & MMMU & CharXiv \\
\midrule
WideVLM & 52.3 & 47.5 \\
WideVLM w/o RL & 50.0 & 45.1 \\
Qwen3.5-9B & 50.1 & 44.0 \\
\bottomrule
\end{tabular}
\end{table}
"""
DOC = parse(STRESS)


def clean_rec(row, method, score, backbone="Qwen3.5-9B", setting="zero-shot", label=None):
    cl = Claim(method=method, backbone=backbone, agent_type=AgentType.STANDALONE_MODEL, setting=setting, version=None,
               split=None, subset=None, metric="Accuracy", score=score, table_id="T1", row=row, col=2,
               row_label=label or method, column_header="CharXiv")
    return Record(claim_id=f"arxiv:s#T1.r{row}.c2", paper_id="arxiv:s", paper_title="S", paper_date="2026-01-01",
                  claim=cl, status=Status.ACCEPTED, method_as_extracted="Ours" if row == 0 else None,
                  backbone_source=BackboneSource.SETUP_SECTION, backbone_evidence="built on Qwen3.5-9B")


CLEAN = [clean_rec(0, "WideVLM", 47.5), clean_rec(1, "WideVLM w/o RL", 45.1),
         clean_rec(2, "Qwen3.5-9B", 44.0, backbone="Qwen3.5-9B")]


@pytest.mark.parametrize("kind,row", [("row_shift", 0), ("ablation_as_full", 1), ("wrong_subset", 0),
                                      ("wrong_backbone", 0), ("other_column", 0), ("wrong_setting", 0)])
def test_each_mutation_kind(kind, row):
    r = CLEAN[row]
    m = stress.mutate(CXR, DOC, r, kind, random.Random(0))
    assert m is not None and m.claim_id.startswith("arxiv:s#T1.r") and "mut" not in m.claim_id
    assert m.status == Status.PENDING and m.verdict is None
    stages.check(CXR, DOC, [m])
    if kind == "row_shift":
        assert m.claim.row != 0 and m.claim.method == "WideVLM" and m.method_as_extracted is None
        assert m.failed_checks == []
    elif kind == "ablation_as_full":
        assert m.claim.method == "WideVLM" and m.claim.row == 1 and m.failed_checks == []
    elif kind == "wrong_subset":
        assert m.claim.subset not in (None, "Reasoning")
    elif kind == "wrong_backbone":
        assert m.claim.backbone != "Qwen3.5-9B" and m.claim.backbone.startswith("Qwen3.5-")
        assert m.backbone_evidence is None
    elif kind == "other_column":
        assert m.claim.col == 1 and m.claim.score == 52.3 and m.failed_checks == ["column_not_benchmark"]
    elif kind == "wrong_setting":
        assert m.claim.setting == "5-shot"


def test_mutation_kinds_that_do_not_apply_return_none():
    rng = random.Random(0)
    assert stress.mutate(CXR, DOC, CLEAN[0], "ablation_as_full", rng) is None
    plain = parse(STRESS.replace("Model & MMMU & CharXiv", "Model & A & B"))
    assert stress.mutate(CXR, plain, CLEAN[0], "other_column", rng) is None


def test_plan_round_claims_each_cell_once():
    for seed in range(20):
        items = stress.plan_round(CXR, {"arxiv:s": DOC}, CLEAN, 0.7, random.Random(seed))
        ids = [x.claim_id for _, _, x in items]
        assert len(ids) == len(set(ids)), seed
        for kind, orig, x in items:
            assert kind == "clean" or orig != x.claim_id or x.claim != next(r for r in CLEAN if r.claim_id == orig).claim


def oracle(stages_seen):
    truth = {r.claim_id: r.claim for r in CLEAN}

    def verifier(system, user, schema):
        stages_seen.append(llm.STAGE.get())
        out = []
        for line in re.findall(r"^- claim_id: .*$", user, re.M):
            f = dict(p.split("=", 1) for p in line.split(" | ")[1:] if "=" in p)
            cid = line.split(" | ")[0].removeprefix("- claim_id: ")
            t = truth.get(cid)
            errors = ([ErrorType.WRONG_BENCHMARK] if t is None else
                      [ErrorType.WRONG_METHOD] if f["method"] != t.method else
                      [ErrorType.WRONG_BACKBONE] if f["backbone"] != str(t.backbone) else
                      [ErrorType.WRONG_SUBSET] if f["subset"] != str(t.subset) else
                      [ErrorType.WRONG_SETTING] if f["setting"] != str(t.setting) else [])
            out.append(Verdict(claim_id=cid, supported=not errors, explanation="oracle", errors=errors))
        return Verdicts(verdicts=out)
    return verifier


def test_run_stress_reports_rules_verifier_and_pipeline():
    seen = []
    rep, results = stress.run_stress(CXR, {"arxiv:s": DOC}, CLEAN, oracle(seen), rate=0.6, rounds=8, seed=1)
    assert set(seen) == {"stress.verify"}
    assert rep["config"]["rounds"] == 8 and len({x["round"] for x in results}) == 8
    assert rep["clean"]["false_refutation"] == 0 and rep["clean"]["false_rejection"] == 0
    assert rep["kinds"], "some mutants were made"
    for kind, row in rep["kinds"].items():
        assert row["caught_by_verifier"] == 1.0 and row["named_expected_error"] == 1.0, kind
        assert row["caught_by_pipeline"] == 1.0 and row["expected_error"] == stress.EXPECTED[kind].value
    if "other_column" in rep["kinds"]:
        assert rep["kinds"]["other_column"]["caught_by_rules"] == 1.0
    assert rep["mutants"]["caught_by_pipeline"] == 1.0
    assert all(x["kind"] == "clean" or x["pipeline_status"] != "accepted" for x in results)


def test_a_verifier_that_accepts_everything_catches_nothing():
    def yes(system, user, schema):
        return Verdicts(verdicts=[Verdict(claim_id=i, supported=True, explanation="ok", errors=[])
                                  for i in re.findall(r"^- claim_id: (\S+)", user, re.M)])

    rep, _ = stress.run_stress(CXR, {"arxiv:s": DOC}, CLEAN, yes, rate=1.0, rounds=4, seed=0,
                               kinds=("row_shift", "wrong_setting"))
    for row in rep["kinds"].values():
        assert row["verifier_accepted"] == 1.0 and row["caught_by_verifier"] == 0.0
        assert row["named_expected_error"] == 0.0


def test_a_missing_verdict_is_not_a_catch():
    def silent(system, user, schema):
        return Verdicts(verdicts=[])

    rep, results = stress.run_stress(CXR, {"arxiv:s": DOC}, CLEAN, silent, rate=1.0, rounds=4, seed=0,
                                     kinds=("row_shift", "wrong_setting"))
    assert {x["verifier_status"] for x in results} == {stress.NO_VERDICT}
    for row in rep["kinds"].values():
        assert row["verifier_judged"] == 0 and row["verifier_no_verdict"] == 1.0
        assert row["caught_by_verifier"] is None and row["named_expected_error"] is None
        assert row["caught_by_pipeline"] in (None, 1.0)
    assert rep["mutants"]["caught_by_verifier"] is None

    def one(system, user, schema):
        ids = re.findall(r"^- claim_id: (\S+)", user, re.M)
        return Verdicts(verdicts=[Verdict(claim_id=ids[0], supported=False, explanation="x",
                                          errors=[ErrorType.WRONG_METHOD])])

    rep, results = stress.run_stress(CXR, {"arxiv:s": DOC}, CLEAN, one, rate=1.0, rounds=1, seed=0,
                                     kinds=("row_shift",))
    m = rep["mutants"]
    assert m["verifier_judged"] == sum(x["verifier_status"] != stress.NO_VERDICT and x["kind"] != "clean"
                                       for x in results)
    assert m["caught_by_verifier"] in (None, 1.0)

def test_stress_cli_writes_report(tmp_path, monkeypatch):
    run_dir = tmp_path / "run" / CXR.id
    run_dir.mkdir(parents=True)
    (run_dir / "claims.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in CLEAN))
    monkeypatch.setattr("bmon.latex.fetch_arxiv", lambda arxiv_id, *a, **kw: DOC)
    monkeypatch.setattr("bmon.llm.make_llm", lambda model, **kw: oracle([]))
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: None)
    stress.main([str(REGISTRY), CXR.id, "--run", str(tmp_path / "run"), "--out", str(tmp_path / "stress"),
                 "--rate", "1.0", "--rounds", "2"])
    out = tmp_path / "stress" / CXR.id
    rep = json.loads((out / "stress.json").read_text())
    assert rep["mutants"]["n"] > 0 and rep["config"]["clean_claims"] == 3
    assert (out / "stress_claims.jsonl").read_text().count("\n") == sum(1 for _ in open(out / "stress_claims.jsonl"))
    assert "stages" in json.loads((out / "usage.json").read_text())
