import json
import shutil

from baseline import one_shot
from bmon.llm import Usage
from bmon.schemas import AgentType, Origin, Status
from test_pipeline import BENCH, FIXTURE


def result(method, score, label, subset=None, origin=Origin.NEW_RESULT):
    return one_shot.Result(method=method, backbone=None, agent_type=AgentType.STANDALONE_MODEL, setting=None,
                           version=None, split=None, subset=subset, metric="nDCG@10", score=score,
                           location="Table 1", latex_label=label, origin=origin, protocol=None)


def corpus(tmp_path):
    shutil.copytree(FIXTURE, tmp_path / "demo")
    (tmp_path / "demo" / "meta.json").write_text(json.dumps(
        {"paper_id": "arxiv:demo", "title": "FooRetriever", "date": "2026-10-01", "cites": {"bright": ["ctx"]}}))
    return one_shot.papers_local(BENCH, [tmp_path])


def test_one_shot_writes_harness_format(tmp_path):
    seen = []

    def fake_llm(system, user, schema):
        seen.append(user)
        assert schema is one_shot.Answer and "LATEX SOURCE" in user and "\\begin{document}" in user
        return one_shot.Answer(reports_results=True, reason="table 1", results=[
            result("FooRetriever", 33.3, "tab:main"),
            result("FooRetriever", 31.5, "tab:main", subset="Biology"),
            result("BM25", 22.0, None, origin=Origin.COPIED)])

    papers = corpus(tmp_path / "papers")
    assert [p.paper_id for p, _ in papers] == ["arxiv:demo"]
    out = tmp_path / "out"
    recs = one_shot.run(BENCH, papers, fake_llm, out, usage=Usage(), workers=1)
    assert len(seen) == 1
    assert [r.claim.table_id for r in recs] == ["T1", "T1", "loc:Table 1"]
    assert all(r.status == Status.ACCEPTED and r.claim.row == -1 for r in recs)
    assert recs[2].origin == Origin.COPIED and recs[0].key["subset"] == "overall"
    for f in ("claims.jsonl", "leaderboards.json", "papers.jsonl", "log.txt", "seen.json", "usage.json"):
        assert (out / f).exists()
    boards = json.loads((out / "leaderboards.json").read_text())
    overall = next(bd for bd in boards if bd["key"]["subset"] == "overall" and bd["key"]["backbone"] is None)
    assert [r["method"] for r in overall["rows"]][:1] == ["FooRetriever"]


def test_one_shot_isolates_paper_failures(tmp_path):
    def broken(system, user, schema):
        raise RuntimeError("boom")

    papers = corpus(tmp_path / "papers") + [(one_shot.Paper(paper_id="arxiv:none", title="x"), None)]
    recs = one_shot.run(BENCH, papers, broken, tmp_path / "out", workers=2)
    rows = [json.loads(x) for x in (tmp_path / "out" / "papers.jsonl").read_text().splitlines()]
    assert recs == [] and [r["paper_id"] for r in rows] == ["arxiv:demo", "arxiv:none"]
    assert "boom" in rows[0]["error"] and rows[1]["error"] == "no LaTeX source"
