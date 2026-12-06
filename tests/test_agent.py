import json
from pathlib import Path

import pytest

from bmon import agent, cli, reviews
from bmon.latex import load_dir
from bmon.schemas import Registry, Status
from tests.test_pipeline import BENCH, FIXTURE, run

UNSURE = "arxiv:demo#T1.r2.c1"
REFUTED = "arxiv:demo#T2.r1.c1"
CONFLICT = "arxiv:demo#T1.r0.c3"
OK = {"decision": "accept", "reason": "the cell matches"}


@pytest.fixture
def setup(tmp_path):
    records = run()["records"]
    out = tmp_path / "out" / BENCH.id
    out.mkdir(parents=True)
    (out / "claims.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    (out / "seen.json").write_text(json.dumps(["arxiv:demo"]))
    cli.rerank(BENCH, out)
    reg = tmp_path / "registry.json"
    reg.write_text(Registry(benchmarks=[BENCH]).model_dump_json())
    return reg, tmp_path / "out", out


def rows(out: Path) -> dict[str, dict]:
    return {r["claim_id"]: r for b in json.loads((out / "leaderboards.json").read_text()) for r in b["rows"]}


def scripted(decide: dict, log: list | None = None, other: dict = OK):
    def chat(messages, tools):
        if log is not None and UNSURE in messages[1]["content"]:
            log.append(list(messages))
        n = sum(m["role"] == "assistant" for m in messages)
        call = ("read_table", {}) if n == 0 else ("decide", decide if UNSURE in messages[1]["content"] else other)
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{n}", "type": "function", "function": {"name": call[0], "arguments": json.dumps(call[1])}}]}
    return chat


def papers():
    return agent.Papers(fetch=lambda pid: load_dir(FIXTURE))


def test_queue_holds_the_unsure_and_the_conflict_row(setup):
    _, _, out = setup
    queue = agent.build_queue(BENCH, reviews.load_records(out), {})
    assert [(i.kind, i.record.claim_id) for i in queue] == [("needs_review", UNSURE), ("conflict", CONFLICT)]
    assert [x["claim_id"] for x in queue[1].others] == ["registry:bright#0"]
    assert REFUTED not in rows(out)


def test_apply_reject_accept_rename(setup):
    _, _, out = setup
    reviews.save(out, {UNSURE: {"decision": "reject", "by": "human"}})
    cli.rerank(BENCH, out)
    assert UNSURE not in rows(out)

    reviews.save(out, {UNSURE: {"decision": "accept", "method": "FooRetriever-L", "by": "agent"},
                       REFUTED: {"decision": "accept"}})
    cli.rerank(BENCH, out)
    r = rows(out)
    assert not r[UNSURE]["needs_review"] and r[UNSURE]["method"] == "FooRetriever-L"
    assert r[UNSURE]["review"] == {"decision": "accept", "by": "agent", "renamed_from": "FooRetriever"}
    assert r[REFUTED]["review"]["by"] == "human"
    claims = {x.claim_id: x for x in reviews.load_records(out)}
    assert claims[UNSURE].claim.method == "FooRetriever" and claims[REFUTED].status == Status.REFUTED


def test_rerank_metrics_count_statuses_after_reviews(setup):
    _, _, out = setup
    old = json.loads((out / "metrics.json").read_text())
    before = old["funnel"]
    reviews.save(out, {UNSURE: {"decision": "accept", "by": "agent"}, REFUTED: {"decision": "reject", "by": "human"},
                       "arxiv:gone#T9.r0.c0": {"decision": "reject"}})
    cli.rerank(BENCH, out)
    m = json.loads((out / "metrics.json").read_text())
    f = m["funnel"]
    assert f["claims_extracted"] == before["claims_extracted"] and f["claims_verified"] == before["claims_verified"]
    assert f["claims_accepted"] == before["claims_accepted"] + 1
    assert f["claims_needs_review"] == before["claims_needs_review"] - 1
    assert f["claims_refuted"] == before["claims_refuted"] - 1 and f["claims_rejected_by_review"] == 1
    assert m["reviews"] == {"decisions": 2, "by": {"agent": 1, "human": 1}, "accepted": {"needs_review->accepted": 1},
                            "accepted_unchanged": 0, "rejected": {"refuted": 1}, "renamed": 0,
                            "not_in_claims": 1}
    assert m["per_paper"]["arxiv:demo"]["rejected_by_review"] == 1
    assert sum(m["losses"]["refuted_by_error"].values()) < sum(old["losses"]["refuted_by_error"].values())
    drop = lambda v: {k: x for k, x in v.items() if k != "needs_review_why"}  # noqa: E731
    assert drop(m["verifier"]) == drop(old["verifier"]) and m["verifier"]["needs_review_why"] == {}
    (out / reviews.FILE).unlink()
    cli.rerank(BENCH, out)
    assert json.loads((out / "metrics.json").read_text())["funnel"] == before

def test_review_step_applies_decisions_right_away(setup, capsys):
    reg, out_root, out = setup
    log = []
    chat = scripted({"decision": "rename", "method": "FooRetriever-L", "reason": "T1 row 2 is the large model."}, log)
    [rep] = agent.run([str(reg), BENCH.id, "--out", str(out_root), "--steps", "review"], chat=chat, papers=papers())
    assert rep["steps"] == ["review", "rank"] and (rep["review"]["rename"], rep["review"]["accept"]) == (1, 1)
    rv = reviews.load(out)[UNSURE]
    assert rv["by"] == "agent" and rv["decision"] == "accept" and rv["method"] == "FooRetriever-L"
    assert rows(out)[UNSURE]["method"] == "FooRetriever-L" and not rows(out)[UNSURE]["needs_review"]
    brief, tool = log[1][1]["content"], log[1][-1]
    assert UNSURE in brief and "Why this row is queued: needs_review" in brief
    assert tool["role"] == "tool" and "FooRetriever" in tool["content"]
    assert (out / "report.json").exists() and len((out / "agent_trace.jsonl").read_text().splitlines()) == 2
    assert rows(out)[CONFLICT]["conflict"] and rows(out)[CONFLICT]["review"]["by"] == "agent"
    assert "1 renamed" in capsys.readouterr().out
    [rep] = agent.run([str(reg), BENCH.id, "--out", str(out_root), "--steps", "review"], chat=chat, papers=papers())
    assert rep["review"]["items"] == 0


def test_reject_removes_row_and_defer_leaves_it(setup):
    reg, out_root, out = setup
    agent.run([str(reg), BENCH.id, "--out", str(out_root), "--steps", "review", "--quiet"],
               chat=scripted({"decision": "defer", "reason": "cannot tell"}), papers=papers())
    assert UNSURE not in reviews.load(out) and rows(out)[UNSURE]["needs_review"]
    agent.run([str(reg), BENCH.id, "--out", str(out_root), "--steps", "review", "--quiet"],
               chat=scripted({"decision": "reject", "reason": "not on BRIGHT"}), papers=papers())
    assert reviews.load(out)[UNSURE]["decision"] == "reject" and UNSURE not in rows(out)


def test_human_decisions_are_never_reviewed_and_redo_revisits_the_agents(setup):
    reg, out_root, out = setup
    args = [str(reg), BENCH.id, "--out", str(out_root), "--steps", "review", "--quiet"]
    reviews.save(out, {UNSURE: {"decision": "accept", "by": "human"}, CONFLICT: {"decision": "accept"}})
    [rep] = agent.run(args + ["--redo"], chat=scripted({"decision": "reject", "reason": "x"}), papers=papers())
    assert rep["review"]["items"] == 0 and reviews.load(out)[UNSURE]["by"] == "human"

    reviews.save(out, {UNSURE: {"decision": "accept", "by": "agent"}, CONFLICT: {"decision": "accept"}})
    [rep] = agent.run(args, chat=scripted({"decision": "reject", "reason": "x"}), papers=papers())
    assert rep["review"]["items"] == 0
    agent.run(args + ["--redo"], chat=scripted({"decision": "reject", "reason": "x"}), papers=papers())
    assert reviews.load(out)[UNSURE]["decision"] == "reject"


def test_dry_run_writes_nothing(setup):
    reg, out_root, out = setup
    before = {f.name: f.read_text() for f in out.iterdir()}
    [rep] = agent.run([str(reg), BENCH.id, "--out", str(out_root), "--steps", "review", "--dry-run", "--quiet"],
                       chat=scripted({"decision": "reject", "reason": "x"}), papers=papers())
    assert (rep["review"]["reject"], rep["review"]["accept"]) == (1, 1)
    assert {f.name: f.read_text() for f in out.iterdir()} == before


def test_rank_step_makes_no_llm_calls(setup):
    reg, out_root, out = setup
    reviews.save(out, {UNSURE: {"decision": "reject", "by": "human"}})
    [rep] = agent.run([str(reg), BENCH.id, "--out", str(out_root), "--steps", "rank", "--quiet"])
    assert UNSURE in rep["rows"]["removed"] and UNSURE not in rows(out)
    assert json.loads((out / "history.jsonl").read_text().splitlines()[-1])["steps"] == ["rank"]


def test_budget_skips_rows(setup):
    reg, out_root, out = setup
    [rep] = agent.run([str(reg), BENCH.id, "--out", str(out_root), "--steps", "review", "--budget", "0", "--quiet"],
                       chat=scripted({"decision": "reject", "reason": "x"}), papers=papers())
    assert rep["review"]["defer"] == 2 and all("budget" in d["reason"] for d in rep["review"]["decisions"])
    assert UNSURE not in reviews.load(out)


def test_redo_keeps_decisions_of_rows_it_could_not_review(setup):
    reg, out_root, out = setup
    args = [str(reg), BENCH.id, "--out", str(out_root), "--steps", "review", "--redo", "--quiet"]
    earlier = {UNSURE: {"decision": "reject", "by": "agent"}}
    reviews.save(out, earlier)
    agent.run(args + ["--budget", "0"], chat=scripted({"decision": "accept", "reason": "x"}), papers=papers())
    assert reviews.load(out)[UNSURE]["decision"] == "reject"

    def broken(messages, tools):
        raise RuntimeError("provider down")
    agent.run(args, chat=broken, papers=papers())
    assert reviews.load(out)[UNSURE]["decision"] == "reject"
    agent.run(args, chat=scripted({"decision": "defer", "reason": "unclear"}), papers=papers())
    assert UNSURE not in reviews.load(out)


def test_review_usage_is_per_benchmark_and_accumulates(setup):
    reg, out_root, out = setup
    args = [str(reg), BENCH.id, "--out", str(out_root), "--steps", "review", "--redo", "--quiet"]
    inner = scripted({"decision": "accept", "reason": "x"})

    def tallied(messages, tools):
        agent.USAGE.add("m", {"cost": 0.01}, cached=False)
        return inner(messages, tools)
    [rep] = agent.run(args, chat=tallied, papers=papers())
    assert (out / "agent_usage.json").exists() and not (out_root / "agent_usage.json").exists()
    first = json.loads((out / "agent_usage.json").read_text())["total"]
    assert first["calls"] == 4 and rep["cost_usd"]["agent"] == pytest.approx(0.04)
    agent.run(args, chat=tallied, papers=papers())
    assert json.loads((out / "agent_usage.json").read_text())["total"]["calls"] == 8


def test_from_seeds_a_copy(setup, tmp_path):
    reg, out_root, out = setup
    agent.run([str(reg), BENCH.id, "--from", str(out_root), "--out", str(tmp_path / "copy"), "--steps", "rank",
                "--quiet"])
    assert (tmp_path / "copy" / BENCH.id / "claims.jsonl").read_text() == (out / "claims.jsonl").read_text()


@pytest.mark.parametrize("args, msg", [(["--steps", "eval"], "--from"), (["--steps", "nope"], "unknown step"),
                                       (["--steps", "update", "--from", "x"], "cannot be combined")])
def test_bad_steps(setup, args, msg, capsys):
    reg, out_root, _ = setup
    with pytest.raises(SystemExit):
        agent.run([str(reg), BENCH.id, "--out", str(out_root), *args])
    assert msg in capsys.readouterr().err


def test_eval_decisions(tmp_path):
    (tmp_path / "matched_pairs.csv").write_text(
        "claim_id,method,method_g,ok:method (normalized),ok_before_review:method (normalized)\n"
        "a,FooNet,FooNet,True,False\nb,BarNet,BarNet,True,True\n")
    res = agent.eval_decisions(tmp_path, {
        "a": {"decision": "accept", "method": "FooNet", "by": "agent"},
        "b": {"decision": "reject", "by": "agent"},
        "c": {"decision": "reject", "by": "agent"},
        "d": {"decision": "accept", "by": "human"},
        "e": {"decision": "accept", "by": "agent"}}, non_official={"b", "e"})
    assert res["decisions"] == 4 and res["accuracy"] == pytest.approx(2 / 4)
    assert res["decisions_official"] == 3 and res["accuracy_official"] == pytest.approx(2 / 3)
    assert (res["renames"], res["renames_correct"], res["renames_correct_before"]) == (1, 1, 0)


def test_render_previews_the_board(setup):
    reg, out_root, out = setup
    [rep] = agent.run([str(reg), BENCH.id, "--out", str(out_root), "--steps", "rank", "--quiet"])
    text = agent.render(BENCH, rep, json.loads((out / "leaderboards.json").read_text()), color=False)
    assert "BRIGHT" in text and "FooRetriever" in text and "1 unsure" in text


def test_dashboard_link(tmp_path):
    from bmon import dashboard

    assert dashboard.link(dashboard.ROOT / "out/live/charxiv") == "http://localhost:5174/#b=live/charxiv&v=leaderboard"
    assert dashboard.link(dashboard.ROOT / "out/e2e/flex", "review").endswith("#b=e2e/flex&v=review")
    assert dashboard.link(tmp_path / "charxiv") is None and dashboard.line(tmp_path / "charxiv") is None


def test_from_rejects_stale_claims(setup, tmp_path):
    _, _, source = setup
    out = tmp_path / "old"
    out.mkdir()
    (out / "claims.jsonl").write_text("previous extraction")
    with pytest.raises(SystemExit, match="different claims"):
        agent.seed(source, out)
    assert (out / "claims.jsonl").read_text() == "previous extraction"
