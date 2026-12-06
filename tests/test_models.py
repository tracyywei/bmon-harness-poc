import pytest

from bmon import models, stages
from bmon.models import canonical, contradicts, display_names, mentions, model_key, parse_model, same_model
from bmon.schemas import (AgentType, Baseline, Benchmark, Claim, Metric, Record, Registry, Status, Term)


def test_parse_model():
    m = parse_model("Qwen2.5-VL-7B-Instruct")
    assert (m.family, m.size, m.active, m.variant) == ("qwen2.5vl", "7b", None, "instruct")
    m = parse_model("Qwen/Qwen3.5-35B-A3B")
    assert (m.family, m.size, m.active, m.variant) == ("qwen3.5", "35b", "a3b", "")
    assert parse_model("Mixtral-8x7B").size == "8x7b" and parse_model("Qwen2.5-0.5B").size == "0.5b"
    assert parse_model("GPT-4o") == models.ModelName(family="gpt4o", size=None, active=None, variant="")
    assert parse_model("") is None and parse_model(None) is None


def test_model_key_ignores_case_separators_and_org():
    assert model_key("Qwen2.5 VL 7B") == model_key("qwen2.5-vl-7b") == model_key("Qwen/Qwen2.5-VL-7B")
    assert model_key("Qwen2.5-VL-7B") != model_key("Qwen2.5-VL-7B-Instruct")
    assert model_key("Llama_3_8B") == "llama38b"


def test_mentions_and_contradicts():
    assert [(m.family, m.size) for m in mentions("Qwen3-VL-8B-Thinking, R-KV host")] == [("qwen3vl", "8b")]
    assert mentions("8B model") == []
    assert contradicts("Qwen3-VL-8B-Thinking", "Qwen3-VL-4B-Thinking, R-KV host")
    assert not contradicts("Qwen3-VL-4B-Thinking", "Qwen3-VL-4B-Thinking, R-KV host")
    assert not contradicts("Qwen3-VL-8B", "Qwen3-VL-4B / with Qwen3-VL-8B judge")
    assert not contradicts("Qwen3-VL-8B", "Qwen3-VL-4B", row_label="Qwen3-VL-8B (ours)")
    assert not contradicts("GPT-4o", "Qwen3-VL-4B")
    assert not contradicts("Llama-3-8B", "Qwen3-VL-4B")
    assert not contradicts(None, "Qwen3-VL-4B")


def test_display_names_pick_one_spelling_per_model():
    names = display_names(["Qwen2.5 VL 7B", "Qwen2.5-VL-7B", "qwen2.5-vl-7b", "GPT-4o", None, " "])
    assert names[model_key("Qwen2.5-VL-7B")] == "qwen2.5-vl-7b"
    assert canonical("Qwen/Qwen2.5_VL_7B", names=names) == "qwen2.5-vl-7b"
    alias = [Term(name="Qwen2.5-VL-7B-Instruct", aliases=["Qwen2.5-VL-7B"])]
    assert canonical("qwen2.5 vl 7b", alias) == "qwen2.5-vl-7b-instruct"
    assert display_names(["Qwen2.5-VL-7B"], alias)[model_key("Qwen2.5-VL-7B")] == "qwen2.5-vl-7b-instruct"
    assert same_model("Qwen2.5-VL-7B", "Qwen2.5-VL-7B-Instruct", alias) and not same_model("Qwen2.5-VL-7B",
                                                                                           "Qwen2.5-VL-7B-Instruct")


def test_registry_models_are_shared_and_checked():
    b = {"id": "x", "name": "X", "arxiv_id": "1", "metrics": [{"name": "Acc"}]}
    reg = Registry.model_validate({"benchmarks": [b], "models": [{"name": "Qwen2.5-VL-7B-Instruct",
                                                                    "aliases": ["Qwen2.5-VL-7B"]}]})
    assert [t.name for t in reg.benchmarks[0].models] == ["Qwen2.5-VL-7B-Instruct"]
    with pytest.raises(ValueError, match="used by both"):
        Benchmark.model_validate({**b, "models": [{"name": "A-7B", "aliases": ["qwen 7b"]},
                                                  {"name": "B-7B", "aliases": ["Qwen-7B"]}]})


BENCH = Benchmark(id="b", name="B", arxiv_id="1", metrics=[Metric(name="Acc")],
                  models=[{"name": "Qwen2.5-VL-7B-Instruct", "aliases": ["Qwen2.5-VL-7B"]}],
                  baselines=[Baseline(method="GPT-4o", score=50.0, metric="Acc", agent_type="standalone_model")])


def rec(i, method, backbone, score=60.0):
    cl = Claim(method=method, backbone=backbone, agent_type=AgentType.STANDALONE_MODEL, setting=None, version=None,
               split=None, subset=None, metric="Acc", score=score, table_id="T1", row=i, col=1, row_label=method,
               column_header="Acc")
    return Record(claim_id=f"arxiv:{i}#T1.r{i}.c1", paper_id=f"arxiv:{i}", paper_title="P", paper_date="2026-01-01",
                  claim=cl, status=Status.ACCEPTED)


def test_one_board_per_backbone_across_spellings_and_aliases():
    rs = [rec(0, "FooNet", "Qwen2.5 VL 7B"), rec(1, "BarNet", "Qwen/Qwen2.5-VL-7B"),
          rec(2, "BazNet", "qwen2.5-vl-7b-instruct"), rec(3, "QuxNet", "Qwen2.5-VL-72B")]
    boards = stages.rank(BENCH, rs)
    by_bb = {bd["key"]["backbone"]: sorted(x["method"] for x in bd["rows"]) for bd in boards}
    assert by_bb["qwen2.5-vl-7b-instruct"] == ["BarNet", "BazNet", "FooNet"]
    assert by_bb["qwen2.5-vl-72b"] == ["QuxNet"]


def test_a_model_evaluated_as_is_lands_on_the_shared_board():
    rs = [rec(0, "Qwen2.5-VL-7B", "Qwen/Qwen2.5-VL-7B"),
          rec(1, "Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B")]
    for r in rs:
        k = stages.claim_key(BENCH, r)
        assert k["backbone"] is None, r.claim.method
