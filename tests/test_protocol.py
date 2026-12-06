import json

from bmon import llm, prompts, stages
from bmon.schemas import (AgentType, Baseline, BaselineKind, Benchmark, Claim, ClaimRows, Metric, Protocol, QuestionSet,
                          Record, Scorer, Status)

BENCH = Benchmark(id="b", name="B", arxiv_id="1", metrics=[Metric(name="Acc")],
                  baselines=[Baseline(method="GPT-4o", score=50.0, metric="Acc", agent_type="standalone_model"),
                             Baseline(method="Human", score=80.0, metric="Acc", agent_type="human",
                                      kind=BaselineKind.HUMAN)])
SUB = Protocol(question_set=QuestionSet.SUBSAMPLE, scorer=Scorer.OFFICIAL, note="500 sampled questions")
RULE = Protocol(question_set=QuestionSet.MODIFIED, scorer=Scorer.OTHER, note="follow-up questions, scored by rule")
OFFICIAL = Protocol(question_set=QuestionSet.OFFICIAL, scorer=Scorer.OFFICIAL, note="")


def claim(i, method, score, protocol=None, setting=None, header="Acc"):
    return Claim(method=method, backbone=None, agent_type=AgentType.STANDALONE_MODEL, setting=setting, version=None,
                 split=None, subset=None, metric="Acc", score=score, table_id="T1", row=i, col=1, row_label=method,
                 column_header=header, protocol=protocol)


def rec(i, method, score, **kw):
    return Record(claim_id=f"arxiv:{i}#T1.r{i}.c1", paper_id=f"arxiv:{i}", paper_title="P", paper_date="2026-01-01",
                  claim=claim(i, method, score, **kw), status=Status.ACCEPTED)


def test_protocol_label():
    assert OFFICIAL.official and OFFICIAL.label is None
    assert SUB.label == "subsample questions" and not SUB.official
    assert RULE.label == "modified questions + non-official scorer"
    assert Protocol(question_set="official", scorer="other", note="x").label == "non-official scorer"


def test_extractor_schema_asks_for_protocol_per_cell():
    schema = llm.strict(ClaimRows.model_json_schema())
    cell = schema["$defs"]["ClaimCell"]
    assert "protocol" in cell["required"]
    rows = ClaimRows.of([claim(0, "Foo", 1.0, protocol=SUB), claim(0, "Foo", 2.0)])
    back = rows.claims()
    assert back[0].protocol == SUB and back[1].protocol is None


def test_old_claims_without_protocol_still_load():
    d = json.loads(rec(0, "Foo", 1.0).model_dump_json())
    del d["claim"]["protocol"], d["row_block"], d["aggregate_of"], d["verify_skipped"]
    r = Record.model_validate(d)
    assert r.claim.protocol is None and r.aggregate_of == [] and not r.verify_skipped


def test_non_official_protocol_is_its_own_board_without_references():
    rs = [rec(0, "FooNet", 60.0), rec(1, "BarNet", 61.0, protocol=SUB), rec(2, "BazNet", 62.0, protocol=OFFICIAL)]
    boards = stages.rank(BENCH, rs)
    by_proto = {bd["key"]["protocol"]: bd for bd in boards}
    assert set(by_proto) == {None, "subsample questions"}
    official = by_proto[None]
    assert sorted(x["method"] for x in official["rows"]) == ["BazNet", "FooNet", "GPT-4o"]
    assert [x["method"] for x in official["references"]] == ["Human"]
    sub = by_proto["subsample questions"]
    assert [x["method"] for x in sub["rows"]] == ["BarNet"] and sub["references"] == []
    assert sub["rows"][0]["protocol"] == "subsample questions" and sub["rows"][0]["protocol_note"] == "500 sampled questions"
    assert all(x["protocol"] is None for x in official["rows"])


def test_references_stay_visible_when_only_non_official_rows_exist():
    boards = stages.rank(BENCH.model_copy(update={"baselines": BENCH.baselines[1:]}), [rec(0, "BarNet", 61.0, protocol=SUB)])
    ref_only = [bd for bd in boards if not bd["rows"]]
    assert len(ref_only) == 1 and ref_only[0]["key"]["protocol"] is None and ref_only[0]["references"]


def test_claim_line_shows_protocol_only_when_non_official():
    assert "protocol=" not in stages.claim_line(rec(0, "Foo", 1.0, protocol=OFFICIAL))
    assert "protocol=" not in stages.claim_line(rec(0, "Foo", 1.0))
    line = stages.claim_line(rec(0, "Foo", 1.0, protocol=RULE))
    assert "| protocol=modified questions + non-official scorer: follow-up questions, scored by rule" in line


def test_prompts_explain_protocol_and_row_blocks():
    assert "protocol: null when the number uses the benchmark's official evaluation" in prompts.EXTRACT
    assert "[block: X]" in prompts.EXTRACT and "[block heading]" in prompts.EXTRACT
    assert "protocol_fix" in prompts.VERIFY and "[block: X]" in prompts.VERIFY
    assert "row_block" in prompts.IDENTIFY


def test_rows_carry_setting_facets():
    rs = [rec(0, "FooNet", 60.0, setting="5-shot CoT"), rec(1, "BarNet", 61.0, header="Non-thinking")]
    rows = {x["method"]: x for bd in stages.rank(BENCH, rs) for x in bd["rows"]}
    assert (rows["FooNet"]["shots"], rows["FooNet"]["cot"], rows["FooNet"]["thinking"]) == (5, True, None)
    assert rows["BarNet"]["thinking"] is False and rows["BarNet"]["shots"] is None
    assert rows["GPT-4o"]["protocol"] is None and "shots" in rows["GPT-4o"]
