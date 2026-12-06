import json
import threading

import httpx
import pytest

from bmon import cli, llm, metrics, net, stages
from bmon.graph import build_graph
from bmon.latex import load_dir
from bmon.schemas import ClaimRows, MethodInfos, Provenances, Registry, TriageBatch, Verdicts
from test_pipeline import BENCH, CLAIMS, FIXTURE, PAPER, fake_judge, fake_verifier, run

SCHEMAS = {s.__name__: s for s in (ClaimRows, Verdicts, MethodInfos, Provenances, TriageBatch)}


def fake_identifier(system, user, schema):
    return MethodInfos(methods=[])


FAKES = {"ClaimRows": lambda s, u, schema: ClaimRows.of(CLAIMS), "Verdicts": fake_verifier,
         "MethodInfos": fake_identifier, "Provenances": fake_judge, "TriageBatch": fake_judge}


class RoutedHTTP:
    def __init__(self):
        self.calls, self.lock = 0, threading.Lock()

    def __call__(self, method, url, json=None, **kw):
        with self.lock:
            self.calls += 1
        name = json["response_format"]["json_schema"]["name"]
        system, user = (m["content"] for m in json["messages"])
        content = FAKES[name](system, user, SCHEMAS[name]).model_dump_json()
        return httpx.Response(200, request=httpx.Request(method, url), json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.002,
                      "completion_tokens_details": {"reasoning_tokens": 3}}})


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(llm, "supported_parameters", lambda m: frozenset({"temperature"}))
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    http = RoutedHTTP()
    monkeypatch.setattr(net.httpx, "request", http)
    return http


def test_llm_calls_are_attributed_to_stage_and_paper():
    seen = []

    def spy(fake):
        def call(system, user, schema):
            seen.append((schema.__name__, llm.STAGE.get(), llm.PAPER.get()))
            return fake(system, user, schema)
        return call

    graph = build_graph(extractor=spy(FAKES["ClaimRows"]), verifier=spy(fake_verifier), judge=spy(fake_judge),
                        identifier=spy(fake_identifier), fetch=lambda p: load_dir(FIXTURE),
                        discover=lambda b, exclude: [PAPER], provenance=True)
    graph.invoke({"benchmark": BENCH, "exclude": [], "prior": []})
    stage_of = {(name, st) for name, st, _ in seen}
    assert ("ClaimRows", "extract") in stage_of and ("MethodInfos", "identify") in stage_of
    assert ("Verdicts", "verify") in stage_of and ("Provenances", "provenance") in stage_of
    assert all(paper == PAPER.paper_id for *_, paper in seen)
    assert llm.STAGE.get() == "unattributed" and llm.PAPER.get() is None


def test_usage_by_stage_in_threads():
    u = llm.Usage()

    def work(name):
        with llm.stage(name, paper=f"p-{name}"):
            u.add("m", {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.5}, cached=False, seconds=1.0)
            u.add("m", None, cached=True)

    ts = [threading.Thread(target=work, args=(n,)) for n in ("extract", "verify", "extract.coverage")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    u.error("m", "parse")
    s = u.summary()
    assert set(s["stages"]) == {"extract", "verify", "extract.coverage", "unattributed"}
    assert s["stages"]["verify"]["calls"] == 2 and s["stages"]["verify"]["cache_hits"] == 1
    assert s["stages"]["verify"]["models"]["m"]["cost_usd"] == 0.5
    assert s["papers"]["p-extract"]["cost_usd"] == 0.5 and s["total"]["parse_errors"] == 1
    assert s["total"]["cost_usd"] == 1.5 and s["total"]["seconds"] == 3.0


def test_stage_view_sums_sub_steps():
    usage = {"stages": {"extract": dict(llm.zero(), calls=2, cost_usd=1.0),
                        "extract.coverage": dict(llm.zero(), calls=1, cost_usd=0.25), "verify": dict(llm.zero(), calls=1)}}
    counters = {"counts": {"extract": {"claims": 6}}, "seconds": {"extract": 1.5, "rank": 0.1}}
    v = metrics.stage_view(usage, counters)
    assert v["extract"]["llm"]["calls"] == 3 and v["extract"]["llm"]["cost_usd"] == 1.25
    assert set(v["extract"]["steps"]) == {"extract", "extract.coverage"}
    assert v["extract"]["counts"] == {"claims": 6} and v["extract"]["seconds"] == 1.5 and v["rank"] == {"seconds": 0.1}


def test_failed_requests_are_counted(monkeypatch):
    monkeypatch.setattr(llm, "supported_parameters", lambda m: frozenset())
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(net.httpx, "request", lambda *a, **kw: (_ for _ in ()).throw(httpx.ReadTimeout("slow")))
    u = llm.Usage()
    with pytest.raises(httpx.ReadTimeout), llm.stage("verify"):
        llm.make_llm("m", cache=None, usage=u)("s", "u", TriageBatch)
    assert u.summary()["stages"]["verify"]["http_errors"] == 1 and u.summary()["total"]["calls"] == 0


def test_counters_record_each_stage():
    metrics.COUNTERS.reset()
    run()
    snap = metrics.COUNTERS.snapshot()
    c = snap["counts"]
    assert c["discover"]["candidates"] == 1 and c["select"]["kept"] == 1 and c["select"]["relevant_tables"] >= 1
    assert c["extract"]["claims"] == 6 and c["extract"]["papers"] == 1 and c["extract"]["calls.extract"] >= 1
    assert c["check"]["claims"] == 6 and c["check"]["score_mismatch"] == 1 and c["check"]["passed"] == 5
    assert c["verify"]["claims"] == 5 and c["verify"]["refuted"] == 1 and c["verify"]["missing_verdicts"] == 0
    assert c["provenance"]["claims"] >= 1
    assert set(snap["seconds"]) >= {"discover", "select", "extract", "check", "verify", "provenance", "rank"}


def test_summarize_funnel_and_losses():
    s = run()
    m = metrics.summarize(BENCH, s["records"], s["leaderboards"])
    f = m["funnel"]
    assert (f["claims_extracted"], f["claims_passed_checks"], f["claims_verified"]) == (6, 5, 5)
    assert (f["claims_failed_checks"], f["claims_refuted"]) == (1, 1)
    assert f["claims_accepted"] + f["claims_needs_review"] + f["claims_refuted"] + f["claims_failed_checks"] == 6
    assert m["losses"]["failed_checks"] == {"score_mismatch": 1} and m["losses"]["refuted_by_error"] == {"wrong_method": 1}
    assert m["rates"]["pass_checks"] == round(5 / 6, 6) and m["verifier"]["needs_review_why"] == {"verifier_unsure": 1}
    assert m["per_paper"]["arxiv:demo"]["claims"] == 6 and m["per_paper"]["arxiv:demo"]["ranked_rows"] == f["ranked_rows"]
    assert "cost" not in m
    assert m["boards"]["n"] == len(s["leaderboards"]) and m["boards"]["registry_rows"] == 1


def test_run_info_records_what_produced_the_run():
    info = metrics.run_info(BENCH, ["bmon", "r.json", "bright"], "{}", {"max_papers": 3})
    assert info["models"]["EXTRACTOR"] == llm.EXTRACTOR and info["models"]["VERIFIER"] == llm.VERIFIER
    assert {"EXTRACT", "VERIFY", "IDENTIFY"} <= set(info["prompts"]) and len(info["prompts"]["EXTRACT"]) == 16
    assert info["registry_sha256"] == metrics._sha("{}") and info["flags"] == {"max_papers": 3}
    assert set(info["git"]) == {"commit", "dirty"}


@pytest.fixture
def cli_run(offline, monkeypatch, tmp_path):
    real = cli.build_graph
    monkeypatch.setattr(cli, "build_graph", lambda *a, **kw: real(
        *a, **{**kw, "fetch": lambda p: load_dir(FIXTURE), "discover": lambda b, ex: [PAPER]}))
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "make_llm", llm.make_openrouter_llm)
    reg = tmp_path / "registry.json"
    reg.write_text(Registry(benchmarks=[BENCH]).model_dump_json())
    return reg, tmp_path / "out"


def test_cli_writes_usage_metrics_and_run_manifest(cli_run, offline, capsys):
    reg, out = cli_run
    cli.main([str(reg), BENCH.id, "--out", str(out), "--no-cache", "--provenance"])
    d = out / BENCH.id
    usage = json.loads((d / "usage.json").read_text())
    assert usage["total"]["calls"] == offline.calls and usage["total"]["cost_usd"] == pytest.approx(0.002 * offline.calls)
    assert usage["total"]["reasoning_tokens"] == 3 * offline.calls
    assert {"extract", "identify", "verify", "provenance"} <= set(usage["stages"])
    assert set(usage["papers"]) == {PAPER.paper_id} and usage["papers"][PAPER.paper_id]["calls"] == offline.calls
    assert set(usage["stages"]["verify"]["models"]) == {llm.VERIFIER}
    m = json.loads((d / "metrics.json").read_text())
    assert m["funnel"]["claims_extracted"] == 6 and m["cost"]["llm_calls"] == offline.calls
    assert m["cost"]["usd_per_claim"] == pytest.approx(0.002 * offline.calls / 6, abs=1e-6)
    assert m["stages"]["extract"]["counts"]["claims"] == 6 and m["stages"]["verify"]["llm"]["calls"] >= 1
    assert "seconds" in m["stages"]["rank"] and m["per_paper"][PAPER.paper_id]["llm_calls"] == offline.calls
    info = json.loads((d / "run.json").read_text())
    assert info["argv"][:3] == ["bmon", str(reg), BENCH.id] and info["flags"]["provenance"] is True
    assert info["finished_at"] >= info["started_at"]
    assert "by stage: extract $" in capsys.readouterr().out

    first = m["stages"]["check"]["counts"]["claims"]
    cli.main([str(reg), BENCH.id, "--out", str(out), "--no-cache"])
    again = json.loads((d / "metrics.json").read_text())
    assert again["stages"]["check"]["counts"]["claims"] == first and "provenance" not in again["stages"]


def test_cli_no_verify_run(cli_run, offline):
    reg, out = cli_run
    cli.main([str(reg), BENCH.id, "--out", str(out), "--no-cache", "--no-verify"])
    d = out / BENCH.id
    usage = json.loads((d / "usage.json").read_text())
    assert "verify" not in usage["stages"]
    m = json.loads((d / "metrics.json").read_text())
    assert m["verifier"]["skipped"] and m["verifier"]["claims_skipped"] == 5 and m["funnel"]["claims_verified"] == 0
    assert m["stages"]["verify"]["counts"]["skipped"] == 5
    assert json.loads((d / "run.json").read_text())["flags"]["no_verify"] is True


def test_rerank_keeps_counters_and_posthoc_cli(cli_run, offline, capsys):
    reg, out = cli_run
    cli.main([str(reg), BENCH.id, "--out", str(out), "--no-cache"])
    d = out / BENCH.id
    before = json.loads((d / "metrics.json").read_text())
    cli.main([str(reg), BENCH.id, "--out", str(out), "--rerank"])
    after = json.loads((d / "metrics.json").read_text())
    assert after["stages"]["extract"]["counts"] == before["stages"]["extract"]["counts"]
    assert after["funnel"] == before["funnel"] and after["cost"] == before["cost"]
    metrics.main([str(reg), str(out), "all", "--write"])
    post = json.loads((d / "metrics.posthoc.json").read_text())
    assert post["funnel"] == before["funnel"] and post["stages"]["check"] == before["stages"]["check"]
    capsys.readouterr()
    metrics.main([str(reg), str(out), BENCH.id])
    assert json.loads(capsys.readouterr().out)["benchmark"] == BENCH.id


def test_baseline_rows_and_registry_vocabulary_unchanged_by_metrics():
    s = run()
    boards = stages.rank(BENCH, s["records"])
    assert boards == s["leaderboards"]
