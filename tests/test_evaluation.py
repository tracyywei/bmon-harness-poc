import json
import math
from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")
pytest.importorskip("scipy")

import numpy as np  # noqa: E402

from baseline import one_shot  # noqa: E402
from evaluation import eval_bench as ev  # noqa: E402
from bmon.llm import Usage  # noqa: E402
from bmon.schemas import Origin  # noqa: E402
from test_baseline import corpus, result  # noqa: E402
from test_pipeline import BENCH  # noqa: E402


@pytest.mark.parametrize("h, g, equal", [
    ("61.99", "62.0", True),
    ("62.0", "62", True),
    ("0.806", "80.6", True),
    ("61.9", "62.0", False),
    ("80.6", "0.806", False),
    ("62.25", "62.3", True),
    ("0.6225", "62.3", True),
])
def test_score_equal(h, g, equal):
    assert ev.score_equal(h, g) is equal


def test_method_combined():
    ev.GOLD_METHOD_TOKENS.clear()
    ev.GOLD_METHOD_TOKENS["p"] = [ev.id_tokens(m) for m in
                                  ("Vision-R1-7B", "Retriever-Perceiver-Reasoner (Vision-R1-7B)", "Qwen3.8-27B + CoT")]
    row = lambda method, gold, backbone=None, setting=None, gold_backbone=None: SimpleNamespace(
        paper_id="p", method=method, method_g=gold, method_ref=ev.gold_method_ref(gold, gold_backbone),
        method_composed=ev.gold_composed(ev.gold_method_ref(gold, gold_backbone), gold_backbone),
        backbone=backbone, setting=setting)
    assert ev.method_combined_ok(row("Qwen3.5-9B", "Qwen3.5-9B-Thinking", setting="thinking"))
    assert ev.method_combined_ok(row("Qwen3.8-27B CoT", "Qwen3.8-27B + CoT"))
    assert not ev.method_combined_ok(row("CoT", "Qwen3.8-27B + CoT", backbone="Qwen3.8-27B"))
    assert not ev.method_combined_ok(row("Ours", "Qwen3.8-27B + CoT"))
    assert not ev.method_combined_ok(row("Retriever-Perceiver-Reasoner (Vision-R1-7B)", "Vision-R1-7B"))
    ev.GOLD_METHOD_TOKENS["p"] = [ev.id_tokens("Qwen 3.6 27B")]
    assert not ev.method_combined_ok(row("Base model (start)", "Qwen3-VL-30B-A3B-Instruct",
                                         backbone="Qwen3-VL-30B-A3B-Instruct"))
    assert not ev.method_combined_ok(row("Base", "Base", backbone="Qwen 3.6 27B", gold_backbone="Qwen 3.6 27B"))
    assert ev.method_combined_ok(row("Qwen 3.6 27B", "Base", gold_backbone="Qwen 3.6 27B"))


@pytest.mark.parametrize("name, placeholder", [
    ("Base", True), ("Baseline", True), ("Base model (start)", True), ("Ours", True), ("Full cache", True),
    ("Zero-shot", True), ("Zero-shot prompting", True), ("Zero-shot (Average)", True), ("5-shot", True),
    ("High (SFT+RL)", True), ("Base (untrained policy, LLM-Blender protocol)", True),
    ("Baseline (Qwen2.5-VL-7B)", False), ("BaseRSI", False), ("C-RL (ours)", False), ("Zhyper (Ours)", False),
    ("CoT", False), ("Qwen3.5-9B", False), ("Role-play", False), (None, False), ("", False),
])
def test_is_placeholder(name, placeholder):
    assert ev.is_placeholder(name) is placeholder


def test_gold_method_ref():
    assert ev.gold_method_ref("Base", "Qwen 3.6 27B") == "Qwen 3.6 27B"
    assert ev.gold_method_ref("Zero-shot (Average)", "Mistral-7B-Instruct-v0.2") == "Mistral-7B-Instruct-v0.2 zero-shot"
    assert ev.gold_method_ref("Zhyper (Ours)", "Mistral-7B-Instruct-v0.2") == "Zhyper (Ours)"
    assert ev.gold_method_ref("Base", None) == "Base"


def test_culturalbench_partition():
    assert ev.cb_part_gold("Seen Countries", "Overall") == ev.cb_part("Seen Countries")
    assert ev.cb_part("CulturalBench") == ev.cb_part("Avg.") == "overall"


def test_run_label():
    assert ev.run_label("out/live/charxiv") == "live"
    assert ev.run_label("out/final_results/harness/charxiv") == "final_results/harness"


def test_reads_one_shot_baseline_output(tmp_path):
    def fake_llm(system, user, schema):
        return one_shot.Answer(reports_results=True, reason="table 1", results=[
            result("FooRetriever", 33.3, "tab:main"),
            result("BM25", 22.0, None, origin=Origin.COPIED)])

    out = tmp_path / "out"
    one_shot.run(BENCH, corpus(tmp_path / "papers"), fake_llm, out, usage=Usage(), workers=1)
    claims, info = ev.load_run(out)
    assert info["kind"] == "one_shot"
    assert info["paper_flags"] == {"reports_results=True (model's relevance call)": {"arxiv:demo"}}
    assert claims.table.tolist() == ["T1", "loc:Table 1"]
    assert claims.row.isna().all() and claims.col.isna().all()
    assert claims.decision.tolist() == ["include", "include_conflict"]
    assert claims.score_str.tolist() == ["33.3", "22.0"]


@pytest.mark.parametrize("bench", ["charxiv", "culturalbench"])
def test_scores_saved_runs(bench, tmp_path, monkeypatch):
    ev.configure(bench)
    runs = ev.BENCH["runs"]
    if not all((ev.ROOT / r / "claims.jsonl").exists() for r in runs):
        pytest.skip(f"no saved runs {runs}")
    monkeypatch.setattr(ev, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(ev, "B", 200)
    ev.configure(bench)
    seen = sorted(json.load(open(ev.ROOT / runs[0] / "seen.json")))
    results, counts = zip(*[ev.evaluate(r, seen) for r in runs])
    ev.report(list(results), list(counts), seen)

    kinds = {"harness": "harness", "harness_agent": "harness", "baseline_single_agent": "single_agent",
             "baseline_one_shot": "one_shot"}
    for run, r in zip(runs, results):
        assert r["kind"] == kinds[run.split("/")[-2]]
        for f in ("summary.json", "matched_pairs.csv", "extraneous_claims.csv", "missed_or_wrong_gold.csv",
                  "per_paper.csv", "leaderboard_boards.csv", "leaderboard_entries.csv", "difficulty_by_paper.csv"):
            assert (tmp_path / bench / r["run"] / f).exists()
        lb = r["dim3_leaderboard"]
        assert lb["n_boards"] > 0 and 0 <= lb["at_rank"]["rate"] <= lb["found"]["rate"] <= 1
        assert "dim3_extraneous" not in r and "dim4_inclusion" not in r
        assert ev.DIFF_INDEX in r["dim4_difficulty"]["splits"]
        cell = next(d for d in r["dim2_detection"] if d["system"] == "accepted claims" and d["level"] == "cell")
        assert 0 < cell["tp"] <= min(cell["n_gold"], cell["n_pred"]) and not math.isnan(cell["F1"])
        assert cell["F1_ci"][0] <= cell["F1"] <= cell["F1_ci"][1]
    md = (tmp_path / bench / "comparison.md").read_text()
    assert all(name in md for name in ("Baseline one-shot", "Baseline single-agent", "Harness", "Benchmark Monitor"))
    assert "## 3. Leaderboard quality" in md and "## 4. Results by paper difficulty" in md
    for f in ("headline_table.tex", "leaderboard_table.tex", "difficulty_table.tex"):
        assert (tmp_path / bench / f).exists()


def lb_case():
    import pandas as pd
    gold = pd.DataFrame(dict(gid=["G0", "G1", "G2", "G3"], paper_id=["p1", "p1", "p1", "p2"],
                             score=["90", "90", "80", "70"], subset="Reasoning",
                             method_ref=["A", "A", "B", "C"], backbone="bb"))
    claims = pd.DataFrame(dict(
        claim_id=["cA", "cA2", "cC", "cX", "cN"], paper_id=["p1", "p1", "p2", "p2", "p2"], accepted=True,
        protocol_official=[True, True, True, True, False], method=["A", "A", "Cx", "X", "N"], backbone="bb",
        score=[90.0, 90.0, 70.0, 85.0, 99.0], subset_conv="Reasoning"))
    P = pd.DataFrame({"claim_id": ["cA", "cA2", "cC"], "gid": ["G0", "G1", "G3"], "ok:subset (convention)": True,
                      "ok:method (combined)": [True, True, False], "ok:backbone (normalized)": True})
    return claims, P, gold


def test_leaderboard_eval():
    ev.configure("charxiv")
    claims, P, gold = lb_case()
    idx = np.random.default_rng(0).integers(0, 2, size=(50, 2))
    out, vec, boards, entries = ev.leaderboard_eval(claims, P, gold, ["p1", "p2"], idx)
    assert (out["n_boards"], out["n_gold_entries"], out["n_gold_cells"], out["n_duplicate_rows"]) == (1, 3, 4, 1)
    assert out["at_rank"]["rate"] == pytest.approx(2 / 3) and out["found"]["rate"] == pytest.approx(2 / 3)
    assert out["at_rank_named"]["rate"] == pytest.approx(1 / 3)
    assert out["top_k"]["rate"] == pytest.approx(2 / 3) and out["mean_rank_shift"] == 0
    assert out["intruders_on_gold_boards"] == {"no gold cell": 1} and out["board_precision"]["k"] == 2
    assert out["leaders"]["k"] == 1 and out["boards_led_by_intruder"] == 0
    assert out["n_non_official"] == 1 and out["n_non_official_scored"] == 0
    assert vec["at_rank"].shape == (50,)
    g = entries[entries.entry == "gold"].set_index("gid")
    assert g.loc["G0", "system_rank"] == 1 and g.loc["G3", "system_rank"] == 3 and np.isnan(g.loc["G2", "system_rank"])
    assert boards.n_intruders.tolist() == [1]


def test_leaderboard_bootstrap_weights():
    W = ev.paper_weights(np.array([[0, 0]]), 2)
    assert W.tolist() == [[2.0, 0.0]]
    ev.configure("charxiv")
    claims, P, gold = lb_case()
    out, vec, _, _ = ev.leaderboard_eval(claims, P, gold, ["p1", "p2"], np.array([[0, 0], [1, 1]]))
    assert vec["at_rank"].tolist() == pytest.approx([0.5, 0.0])


def test_difficulty_eval():
    import pandas as pd
    F = pd.DataFrame({f: [1, 2, 3, 4] for f in ev.DIFFICULTY}, index=["a", "b", "c", "d"])
    F[ev.DIFF_INDEX] = F[ev.DIFFICULTY].rank(pct=True).mean(axis=1)
    cnt = np.array([[5, 5, 5], [4, 5, 5], [1, 5, 5], [0, 5, 5]])
    counts = {("accepted claims", "cell"): cnt, ("accepted claims", "cell+all fields (combined)"): cnt}
    d = ev.difficulty_eval(F, counts, ["a", "b", "c", "d"])
    s = d["splits"][ev.DIFF_INDEX]
    assert (s["easier"], s["harder"]) == (["a", "b"], ["c", "d"])
    assert s["halves"]["easier"]["cell"]["F1"] == pytest.approx(0.9) and s["halves"]["harder"]["cell"]["F1"] == pytest.approx(0.1)
    assert s["spearman"]["cell"]["rho"] == pytest.approx(-1.0)
    assert [x["F1 cell"] for x in d["per_paper"]] == pytest.approx([1.0, 0.8, 0.2, 0.0])


E2E = ev.ROOT / "out/final_results/harness/charxiv"
needs_e2e = pytest.mark.skipif(not (E2E / "claims.jsonl").exists(), reason=f"no saved run {E2E}")


@needs_e2e
def test_verdict_status_matches_stages():
    from bmon.reviews import load_records
    from bmon.stages import verdict_status
    ev.configure("charxiv")
    claims, _ = ev.load_run(E2E)
    want = {r.claim_id: (verdict_status(r.verdict).value if r.verdict else None) for r in load_records(E2E)}
    assert {c: None if ev.is_missing(v) else v for c, v in zip(claims.claim_id, claims.verdict_status)} == want


def review_run(tmp_path):
    import shutil
    from bmon.reviews import load_records
    run = tmp_path / "out" / "agent" / "charxiv"
    shutil.copytree(E2E, run)
    recs = load_records(run)
    pick = lambda s, k=0: [r for r in recs if r.status.value == s][k]
    revs = {pick("accepted").claim_id: {"decision": "reject", "by": "agent", "note": "x"},
            pick("needs_review").claim_id: {"decision": "accept", "by": "agent", "method": "Renamed-Method"},
            pick("refuted").claim_id: {"decision": "accept", "by": "agent"},
            pick("accepted", 1).claim_id: {"decision": "accept"}}
    (run / "reviews.json").write_text(json.dumps(revs))
    return run, recs, revs


@needs_e2e
def test_reviews_applied_like_bmon_reviews(tmp_path):
    from bmon import reviews
    ev.configure("charxiv")
    run, recs, revs = review_run(tmp_path)
    claims, info = ev.load_run(run)
    applied = {r.claim_id: r for r in reviews.apply(recs, revs)}
    for c in claims.itertuples():
        if c.claim_id in applied:
            assert (c.status, c.method) == (applied[c.claim_id].status.value, applied[c.claim_id].claim.method)
        else:
            assert c.status == ev.REJECTED and revs[c.claim_id]["decision"] == "reject" and not c.published
    assert info["reviews"] == {"agent:reject": 1, "agent:accept": 2, "human:accept": 1}
    renamed = claims[claims.review_renamed]
    assert renamed.method.tolist() == ["Renamed-Method"] and renamed.method_before_review.tolist() != ["Renamed-Method"]
    assert (claims.status_pipeline != claims.status).sum() == 3


@needs_e2e
def test_scores_review_run(tmp_path, monkeypatch):
    run, _, _ = review_run(tmp_path)
    monkeypatch.setattr(ev, "OUT_ROOT", tmp_path / "eval")
    monkeypatch.setattr(ev, "B", 100)
    ev.configure("charxiv")
    seen = sorted(json.load(open(E2E / "seen.json")))
    R0, c0 = ev.evaluate(E2E, seen)
    R1, c1 = ev.evaluate(run, seen)
    ev.report([R0, R1], [c0, c1], seen)
    d5 = R1["dim5_review"]
    assert d5["n"] == 4 and d5["accuracy"]["n"] == 4 and set(d5["by_reviewer"]) == {"agent", "human"}
    assert d5["workload"]["needs_review_after"] == d5["workload"]["needs_review_before"] - 1
    steps = {x["system"]: x for x in R1["pipeline_ladder"]}
    assert not steps["accepted claims"]["no_change"] and "delta cell" in steps["accepted claims"]
    assert R0["dim5_review"] is None and steps["verifier accepted"]["n"] == R0["n_accepted"]
    import csv
    out = tmp_path / "eval" / "charxiv"
    cols = next(csv.reader(open(out / R1["run"] / "matched_pairs.csv")))
    assert {"claim_id", "method", "method_g"} <= set(cols)
    assert "claim_id" in next(csv.reader(open(out / R1["run"] / "extraneous_claims.csv")))
    md = (out / "comparison.md").read_text()
    assert "## 5. Pipeline stages" in md and "## 6. Review decisions" in md
    assert "## 3. Leaderboard quality" in md and "## 4. Results by paper difficulty" in md
    assert (out / "leaderboard_table.tex").exists()
    assert (out / "pipeline_table.tex").exists()


@needs_e2e
def test_stage_audits_on_saved_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(ev, "B", 100)
    ev.configure("charxiv")
    R, _ = ev.evaluate(E2E, sorted(json.load(open(E2E / "seen.json"))))
    va = R["verifier_audit"]
    assert va["n_verified"] == va["n_extraneous"] + va["n_matched_wrong"] + va["n_matched_correct"]
    claims, _ = ev.load_run(E2E)
    assert va["flag"]["P"]["n"] == int((claims.verdict_status.notna() & (claims.verdict_status != "accepted")).sum())
    assert va["refute"]["P"]["n"] == R["status_counts_pipeline"]["refuted"]
    ca = R["checks_audit"]
    assert ca["n_failed"] == R["status_counts_pipeline"]["failed_checks"]
    ident = R["stage_attribution"]["all matched claims"]["identify"]["method (normalized)"]
    assert ident["fixed"] - ident["broken"] == round((ident["acc_after"] - ident["acc_before"]) * ident["n"])
    ladder = {x["system"]: x for x in R["pipeline_ladder"]}
    assert ladder["passed checks"]["n"] == R["n_claims"] - R["status_counts_pipeline"]["failed_checks"]
    assert R["dim6_cost"]["billed_usd"] > 0


def test_paired_prf_identity():
    cnt = np.array([[3, 4, 5], [1, 2, 2], [0, 1, 3]])
    idx = np.random.default_rng(0).integers(0, 3, size=(50, 3))
    d = ev.paired_prf(cnt, cnt, idx)
    assert all(d[k][0] == 0 and d[k][1] == (0.0, 0.0) for k in ("dP", "dR", "dF1"))


def test_usage_cost_estimates_cached_calls():
    u = {"total": {"calls": 6, "cache_hits": 3, "cost_usd": 0.3},
         "stages": {"extract": {"cost_usd": 0.3, "calls": 4, "cache_hits": 2, "models": {"m": {"calls": 4, "cache_hits": 2, "cost_usd": 0.3}}},
                    "verify": {"cost_usd": 0.0, "calls": 2, "cache_hits": 1, "models": {"v": {"calls": 2, "cache_hits": 2, "cost_usd": 0.0}}}}}
    c = ev.usage_cost(u)
    assert c["billed_usd"] == 0.3 and math.isclose(c["est_uncached_usd"], 0.6) and c["unpriced_cached_calls"] == 2
    assert ev.usage_cost(None) is None


def test_reads_single_agent_output(tmp_path):
    def fake_llm(system, user, schema):
        return one_shot.Answer(reports_results=True, reason="t", results=[result("FooRetriever", 33.3, "tab:main")])

    out = tmp_path / "out"
    one_shot.run(BENCH, corpus(tmp_path / "papers"), fake_llm, out, usage=Usage(), workers=1)
    rows = [json.loads(x) for x in (out / "papers.jsonl").read_text().splitlines()]
    rows[0].update(turns=7, tool_calls={"search": 3, "read": 3, "submit": 1}, lines_read=120, lines_total=400)
    (out / "papers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "traces").mkdir()
    claims, info = ev.load_run(out)
    assert info["kind"] == "single_agent" and info["verifier"] == "n/a"
    assert info["effort"]["arxiv:demo"] == {"turns": 7, "search": 3, "read": 3, "submit": 1, "cut_off": 0, "lines_read": 120,
                                            "lines_total": 400, "error": False}
    assert claims.passed_checks.all() and claims.verdict_status.isna().all() and claims.protocol_official.all()


def test_stress_report(tmp_path, monkeypatch):
    from evaluation import stress_report as sr
    item = lambda kind, fails, v, p, errs=(): {"kind": kind, "failed_checks": list(fails), "verifier_status": v,
                                               "pipeline_status": p, "errors": list(errs)}
    for b, items in {"a": [item("row_shift", [], "refuted", "refuted", ["wrong_method"]),
                           item("row_shift", [], "accepted", "accepted"),
                           item("clean", [], "accepted", "accepted")],
                     "b": [item("wrong_subset", ["x"], "needs_review", "failed_checks"),
                           item("clean", [], "refuted", "refuted", ["wrong_method"])]}.items():
        (tmp_path / b).mkdir()
        (tmp_path / b / "stress_claims.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    monkeypatch.setattr(sr, "OUT", tmp_path / "rep")
    sr.main([str(tmp_path)])
    S = json.loads((tmp_path / "rep" / "stress.json").read_text())
    rs = S["pooled"]["row_shift"]
    assert rs["n"] == 2 and rs["verifier"]["k"] == 1 and rs["named_expected"]["k"] == 1
    assert S["pooled"]["all mutants"]["pipeline"]["k"] == 2 and S["pooled"]["clean"]["false_refutation"]["k"] == 1
    assert (tmp_path / "rep" / "stress_table.tex").exists()


def test_effort_eval():
    seen = ["p1", "p2", "p3", "p4"]
    eff = {p: {"turns": t, "search": 1, "read": 2, "submit": 1, "cut_off": c, "lines_read": r, "lines_total": 100,
               "error": False} for p, t, c, r in zip(seen, (4, 6, 8, 10), (0, 0, 1, 2), (10, 20, 30, 40))}
    cnt = np.array([[1, 2, 4], [2, 2, 4], [3, 3, 4], [4, 4, 4]])
    e = ev.effort_eval({"effort": eff}, {("accepted claims", "cell"): cnt}, seen)
    assert e["turns_mean"] == 7 and e["cut_off_turns"] == 3 and math.isclose(e["frac_read_mean"], 0.25)
    assert math.isclose(e["spearman_frac_read_vs_recall"]["rho"], 1.0) and e["spearman_frac_read_vs_recall"]["n"] == 4
    assert ev.effort_eval({"effort": None}, {}, seen) is None


def test_accepted_alignment_ignores_rejected_duplicate(tmp_path, monkeypatch):
    ev.configure("charxiv")
    source = ev.ROOT / "out/final_results/harness/charxiv"
    if not source.exists():
        pytest.skip("requires saved cohort")
    run = tmp_path / "duplicate" / "charxiv"
    run.mkdir(parents=True)
    seen = json.loads((source / "seen.json").read_text())
    gold, _ = ev.load_gold(seen)
    g = gold.iloc[0]
    records = map(json.loads, (source / "claims.jsonl").read_text().splitlines())
    original = next(r for r in records if r["paper_id"] == g.paper_id)
    original["claim"].update(score=float(g.score), method=g.method)
    rejected = dict(original, claim_id="rejected", status="refuted")
    accepted = dict(original, claim_id="accepted", status="accepted",
                    claim=dict(original["claim"], method="different"))
    (run / "seen.json").write_text(json.dumps(seen))
    (run / "claims.jsonl").write_text("\n".join(map(json.dumps, [rejected, accepted])))
    (run / "leaderboards.json").write_text("[]")
    monkeypatch.setattr(ev, "OUT", tmp_path / "eval")
    monkeypatch.setattr(ev, "B", 20)
    _, counts = ev.evaluate(run, sorted(seen))
    assert counts[("accepted claims", "cell")][:, 0].sum() == 1
    assert ev.prf_from(np.array([[0, 0, 2]]))[2] == 0
