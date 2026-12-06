import json
from types import SimpleNamespace

import pytest

from baseline import single_agent
from bmon import agent, anthropic_api, llm
from bmon.llm import Usage
from test_baseline import corpus, result
from test_pipeline import BENCH


class Block(dict):
    type = property(lambda self: self["type"])
    text = property(lambda self: self["text"])

    def to_dict(self, mode="python"):
        return dict(self)


def response(*blocks, stop="tool_use", inp=100, out=50, cw=0, cr=0):
    return SimpleNamespace(content=[Block(b) for b in blocks], stop_reason=stop, stop_details=None,
                           usage=SimpleNamespace(input_tokens=inp, output_tokens=out, cache_creation_input_tokens=cw,
                                                 cache_read_input_tokens=cr))


class FakeClient:
    def __init__(self, *responses):
        self.responses, self.bodies = list(responses), []
        self.messages = self

    def stream(self, **body):
        self.bodies.append(json.loads(json.dumps(body)))
        resp = self.responses.pop(0)

        class S:
            def __enter__(s):
                return s

            def __exit__(s, *a):
                return False

            def get_final_message(s):
                return resp
        return S()


THINK = {"type": "thinking", "thinking": "", "signature": "sig1"}


def tool_use(i, name, **inp):
    return {"type": "tool_use", "id": f"tu{i}", "name": name, "input": inp}


def test_agent_loop_on_anthropic(tmp_path):
    submit = single_agent.one_shot.Answer(reports_results=True, reason="t", results=[
        result("FooRetriever", 33.3, "tab:main")]).model_dump(mode="json")
    client = FakeClient(response(THINK, tool_use(1, "search", pattern="table"), cw=900),
                        response(tool_use(2, "submit", **submit), cr=900))
    usage = Usage()
    chat = anthropic_api.make_anthropic_chat("claude-sonnet-5-5", cache=tmp_path / "cache", usage=usage,
                                              client=client)
    recs = single_agent.run(BENCH, corpus(tmp_path / "papers"), chat, tmp_path / "out", usage=usage, workers=1)

    assert [r.claim.score for r in recs] == [33.3]
    first, second = client.bodies
    assert first["system"] == single_agent.SYSTEM and first["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in first and "thinking" not in first and "tool_choice" not in first
    assert [t["name"] for t in first["tools"]] == ["search", "read", "submit"]
    assert second["messages"][1] == {"role": "assistant", "content": [THINK, tool_use(1, "search", pattern="table")]}
    results = second["messages"][2]
    assert results["role"] == "user" and results["content"][0]["tool_use_id"] == "tu1"
    t = usage.summary()["total"]
    assert t["prompt_tokens"] == 100 + 900 + 100 + 900 and t["cached_prompt_tokens"] == 900
    assert t["cost_usd"] == pytest.approx((200 * 2 + 100 * 10 + 900 * 2.5 + 900 * 0.10) / 1e6)

    again = FakeClient()
    chat2 = anthropic_api.make_anthropic_chat("claude-sonnet-5-5", cache=tmp_path / "cache", usage=Usage(),
                                               client=again)
    assert len(single_agent.run(BENCH, corpus(tmp_path / "p2"), chat2, tmp_path / "out2", workers=1)) == 1
    assert again.bodies == []


def test_cut_off_submit_is_refused_not_taken(tmp_path):
    partial = {"reports_results": True, "reason": "t", "results": []}
    full = single_agent.one_shot.Answer(reports_results=True, reason="t", results=[
        result("FooRetriever", 33.3, "tab:main")]).model_dump(mode="json")
    client = FakeClient(response(tool_use(1, "submit", **partial), stop="max_tokens"),
                        response(tool_use(2, "submit", **full)))
    chat = anthropic_api.make_anthropic_chat("claude-sonnet-5-5", cache=None, usage=Usage(), client=client)
    recs = single_agent.run(BENCH, corpus(tmp_path / "papers"), chat, tmp_path / "out", workers=1)
    assert len(recs) == 1
    assert "cut off" in client.bodies[1]["messages"][2]["content"][0]["content"]
    row = json.loads((tmp_path / "out" / "papers.jsonl").read_text())
    assert row["tool_calls"]["cut_off"] == 1


def test_refusal_is_a_paper_error(tmp_path):
    client = FakeClient(response({"type": "text", "text": ""}, stop="refusal"))
    chat = anthropic_api.make_anthropic_chat("claude-sonnet-5-5", cache=None, usage=Usage(), client=client)
    assert single_agent.run(BENCH, corpus(tmp_path / "papers"), chat, tmp_path / "out", workers=1) == []
    assert "refusal" in json.loads((tmp_path / "out" / "papers.jsonl").read_text())["error"]


def test_model_id_mapping():
    assert anthropic_api.anthropic_id("anthropic/claude-sonnet-5.5") == "claude-sonnet-5-5"
    assert anthropic_api.anthropic_id("claude-sonnet-5-5") == "claude-sonnet-5-5"


from bmon.schemas import TriageBatch  # noqa: E402

TRIAGE = {"decisions": []}


def test_structured_call_on_anthropic(tmp_path):
    client = FakeClient(response({"type": "text", "text": json.dumps(TRIAGE)}, stop="end_turn", inp=200, out=20))
    usage = Usage()
    call = anthropic_api.make_anthropic_llm("anthropic/claude-opus-5.5", cache=tmp_path, usage=usage, client=client)
    assert call("sys", "user", TriageBatch) == TriageBatch(**TRIAGE)
    (body,) = client.bodies
    assert body["model"] == "claude-opus-5-5" and body["system"] == "sys" and "tools" not in body
    assert body["messages"] == [{"role": "user", "content": "user"}]
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False
    assert "temperature" not in body and "thinking" not in body
    t = usage.summary()["models"]["anthropic/claude-opus-5.5"]
    assert t["cost_usd"] == pytest.approx((200 * 4 + 20 * 20) / 1e6)

    again = FakeClient()
    call2 = anthropic_api.make_anthropic_llm("anthropic/claude-opus-5.5", cache=tmp_path, usage=Usage(), client=again)
    assert call2("sys", "user", TriageBatch) == TriageBatch(**TRIAGE) and again.bodies == []


def test_web_search_call_resumes_a_pause_and_reads_the_final_text():
    search = [{"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "q"}},
              {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []}]
    paused = response({"type": "text", "text": "Searching."}, *search, stop="pause_turn")
    done = response({"type": "text", "text": "Let me search."}, *search, {"type": "text", "text": json.dumps(TRIAGE)},
                    stop="end_turn")
    done.usage.server_tool_use = SimpleNamespace(web_search_requests=2)
    client = FakeClient(paused, done)
    usage = Usage()
    call = anthropic_api.make_anthropic_llm("anthropic/claude-haiku-5.5", web=True, cache=None, usage=usage,
                                            client=client)
    assert call("sys", "user", TriageBatch) == TriageBatch(**TRIAGE)
    first, second = client.bodies
    assert first["tools"] == [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]
    assert second["messages"][-1]["role"] == "assistant"
    s = usage.summary()["total"]
    assert s["calls"] == 1 and s["cost_usd"] == pytest.approx((200 * 0.10 + 100 * 0.50) / 1e6 + 2 * 0.01)


def test_structured_refusal_and_bad_json_raise():
    refused = FakeClient(response({"type": "text", "text": ""}, stop="refusal"))
    with pytest.raises(RuntimeError, match="refusal"):
        anthropic_api.make_anthropic_llm("anthropic/claude-sonnet-5.5", cache=None, usage=Usage(),
                                         client=refused)("s", "u", TriageBatch)
    usage = Usage()
    cut = FakeClient(response({"type": "text", "text": '{"decisions": ['}, stop="max_tokens"))
    with pytest.raises(Exception):
        anthropic_api.make_anthropic_llm("anthropic/claude-sonnet-5.5", cache=None, usage=usage,
                                         client=cut)("s", "u", TriageBatch)
    assert usage.summary()["total"]["parse_errors"] == 1


def test_claude_models_route_to_anthropic(monkeypatch):
    made = []
    monkeypatch.setattr(anthropic_api, "make_anthropic_llm", lambda model, **kw: made.append(("llm", model)))
    monkeypatch.setattr(anthropic_api, "make_anthropic_chat", lambda model, **kw: made.append(("chat", model)))
    monkeypatch.setattr(llm, "supported_parameters", lambda m: frozenset())
    llm.make_llm("anthropic/claude-opus-5.5", cache=None)
    agent.make_chat("anthropic/claude-sonnet-5.5", cache=None)
    llm.make_llm("openai/gpt-6.2-sol", cache=None)
    agent.make_chat("anthropic/claude-sonnet-5.5", cache=None, openrouter=True)
    assert made == [("llm", "anthropic/claude-opus-5.5"), ("chat", "anthropic/claude-sonnet-5.5")]
