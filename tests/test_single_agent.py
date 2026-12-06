import json

from baseline import single_agent
from bmon.schemas import Status
from test_baseline import corpus, result
from test_pipeline import BENCH


def call(i, name, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def answer(*results, reports=True):
    return {"reports_results": reports, "reason": "table 1", "results": [r.model_dump(mode="json") for r in results]}


def scripted(*turns):
    log = []

    def chat(messages, tools):
        log.append({"messages": list(messages), "tools": [t["function"]["name"] for t in tools]})
        return {"role": "assistant", "content": None, "tool_calls": turns[len(log) - 1]}

    return chat, log


def test_agent_reads_then_submits_in_harness_format(tmp_path):
    chat, log = scripted(
        [call(1, "search", pattern=r"\\begin\{table")],
        [call(2, "read", start=1, end=400)],
        [call(3, "submit", **answer(result("FooRetriever", 33.3, "tab:main"),
                                    result("FooRetriever", 31.5, "tab:main", subset="Biology")))])
    out = tmp_path / "out"
    recs = single_agent.run(BENCH, corpus(tmp_path / "papers"), chat, out, workers=1)

    assert len(log) == 3 and log[0]["tools"] == ["search", "read", "submit"]
    search_result = log[1]["messages"][-1]
    assert search_result["role"] == "tool" and "matching lines" in search_result["content"]
    read_result = log[2]["messages"][-1]["content"]
    assert read_result.startswith("1: ") and "\\begin{document}" in read_result
    assert [r.claim.table_id for r in recs] == ["T1", "T1"]
    assert all(r.status == Status.ACCEPTED for r in recs) and recs[1].key["subset"] == "Biology"
    row = json.loads((out / "papers.jsonl").read_text())
    assert row["turns"] == 3 and row["tool_calls"] == {"search": 1, "read": 1, "submit": 1}
    assert row["reports_results"] is True and 0 < row["lines_read"] <= row["lines_total"]
    for f in ("claims.jsonl", "leaderboards.json", "log.txt", "seen.json", "traces/arxiv_demo.json"):
        assert (out / f).exists()


def test_protocol_reaches_the_ranking_key(tmp_path):
    sub = result("FooRetriever", 30.0, "tab:main").model_copy(update={"protocol": single_agent.one_shot.Protocol(
        question_set="subsample", scorer="official", note="first 500 questions")})
    chat, _ = scripted([call(1, "submit", **answer(result("FooRetriever", 33.3, "tab:main"), sub))])
    recs = single_agent.run(BENCH, corpus(tmp_path / "papers"), chat, tmp_path / "out", workers=1)
    assert [r.key["protocol"] for r in recs] == [None, "subsample questions"]
    assert "- protocol:" in single_agent.SYSTEM


def test_bad_submit_is_returned_to_the_agent(tmp_path):
    chat, log = scripted(
        [call(1, "submit", reports_results=True, reason="x", results=[{"method": "FooRetriever"}])],
        [call(2, "submit", **answer(result("FooRetriever", 33.3, "tab:main")))])
    recs = single_agent.run(BENCH, corpus(tmp_path / "papers"), chat, tmp_path / "out", workers=1)
    assert "submit rejected" in log[1]["messages"][-1]["content"]
    assert len(recs) == 1


def test_turn_budget_forces_submit_then_fails_cleanly(tmp_path):
    chat, log = scripted(*[[call(i, "read", start=1, end=5)] for i in range(3)])
    recs = single_agent.run(BENCH, corpus(tmp_path / "papers"), chat, tmp_path / "out", workers=1, max_turns=3)
    assert log[-1]["tools"] == ["submit"] and "Turn budget" in log[-1]["messages"][-1]["content"]
    row = json.loads((tmp_path / "out" / "papers.jsonl").read_text())
    assert recs == [] and "no valid submit" in row["error"]


def test_source_tools():
    src = single_agent.Source("\n".join(f"line {i}" for i in range(1, 501)) + "\n" + "x" * 5000)
    assert src.read(1, 1000).count("\n") == single_agent.READ_MAX_LINES - 1
    assert src.read(501, 501) == "501: " + "x" * 5000
    assert "read line 501" in src.search("xxx")
    assert src.search("line 49[0-9]", context=1).splitlines()[0] == "10 matching lines"
    assert "No line matches" in src.search("(unbalanced")
    assert "3 lines" in single_agent.Source("a\nb\nc").read(9, 10)
    assert "before start" in single_agent.Source("a\nb\nc").read(3, 1)
