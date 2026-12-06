from pathlib import Path

from bmon import stages
from bmon.latex import parse
from bmon.schemas import (AgentType, Benchmark, Claim, Metric, Protocol, QuestionSet, Record, Registry, Scorer, Status,
                          Term, Verdict, Verdicts)
from bmon.structure import aggregate_of, cell_values, single_value

REG = {b.id: b for b in Registry.model_validate_json((Path(__file__).parents[1] / "data/registry.json").read_text())
       .benchmarks}
CB = REG["culturalbench"]
BENCH = Benchmark(id="b", name="BenchName", arxiv_id="1", metrics=[Metric(name="Acc")],
                  versions=[Term(name="Easy", aliases=["BenchName-Easy"]), Term(name="Hard", aliases=["BenchName-Hard"])])


def test_scores_printed_without_leading_zero():
    assert cell_values(".806") == [0.806] and cell_values(".843*") == [0.843]
    assert cell_values(".818 ± .012") == [0.818] and cell_values("-.5") == [-0.5]
    assert cell_values(".162 to .040") is None
    assert single_value(".806") == (0.806, 3) and single_value(".818 ± .012") == (0.818, 3)
    t = parse(r"\begin{table}\begin{tabular}{lcccc} M & A & B & C & D \\ Base & .818 & .613 & .144 & .806 \\"
              r"\end{tabular}\end{table}").tables[0]
    assert aggregate_of(t, 0, 4) is None


def tables(alias_header: str, named_table_header: str = "Other") -> str:
    tab = lambda label, head, row: (rf"\begin{{table}}\caption{{Results.}}\label{{{label}}}\begin{{tabular}}{{lccc}}"
                                    rf"\toprule Method & GPQA & MATH & {head} \\ \midrule {row} \\ \bottomrule"
                                    r"\end{tabular}\end{table}")
    return (r"\section{Results} We evaluate on BenchName-Hard (Table~\ref{tab:a})." + "\n"
            + tab("tab:a", alias_header, "Ours & .5 & .6 & .806") + tab("tab:b", alias_header, "Base & .4 & .5 & .7")
            + tab("tab:c", "BenchName", "Ours & 1 & 2 & 3") + tab("tab:d", "BenchName", "Ours & 1.1x & 2x & 3x")
            .replace("BenchName \\\\", f"{named_table_header} \\\\", 1))


def test_header_rule_finds_tables_with_an_abbreviated_benchmark():
    doc = parse(tables("Bench-H"))
    ids = [t.id for t in stages.relevant_tables(BENCH, doc)]
    assert "T1" in ids and "T2" in ids
    assert "T3" in ids and "T4" not in ids


def test_header_rule_needs_an_abbreviation():
    doc = parse(tables("Science"))
    assert [t.id for t in stages.relevant_tables(BENCH, doc)] == ["T1", "T3"]


def test_culture_h_alias():
    assert "Culture-H" in CB.names and stages.canon("Culture-H", CB.versions) == "Hard"


def claim(version=None, header_col=3, protocol=None):
    return Claim(method="Ours", backbone=None, agent_type=AgentType.STANDALONE_MODEL, setting=None, version=version,
                 split=None, subset=None, metric="Acc", score=0.806, table_id="T1", row=0, col=header_col,
                 row_label="Ours", column_header="", protocol=protocol)


def record(c):
    return Record(claim_id="arxiv:x#T1.r0.c3", paper_id="arxiv:x", paper_title="P", paper_date=None, claim=c)


def test_version_from_header_then_paper():
    doc = parse(tables("Bench-H"))
    t = doc.tables[0]
    hard = Term(name="Hard", aliases=["BenchName-Hard", "Bench-H"])
    bench = BENCH.model_copy(update={"versions": [BENCH.versions[0], hard]})
    assert stages.infer_version(bench, t, claim(), {}) == ("Hard", "column header / row label 'Bench-H | Ours'")
    assert stages.infer_version(BENCH, t, claim(), {"Hard": "q"}) == ("Hard", 'the paper names only the Hard version: "q"')
    assert stages.infer_version(BENCH, t, claim(), {"Easy": "q", "Hard": "q"}) is None
    assert stages.infer_version(BENCH, t, claim(version="Easy"), {"Hard": "q"}) is None
    assert list(stages.paper_versions(BENCH, doc)) == ["Hard"]


def test_check_fills_version_with_its_source():
    doc = parse(tables("Bench-H"))
    r = record(claim())
    stages.check(BENCH, doc, [r])
    assert r.claim.version == "Hard" and r.version_source.startswith("the paper names only")
    assert r.key["version"] == "Hard" and "version_from=" in stages.claim_line(r)


SUB = Protocol(question_set=QuestionSet.SUBSAMPLE, scorer=Scorer.OTHER, note="128 questions, rule-based grader")


def verify_with(fix, errors=()):
    doc = parse(tables("Bench-H"))
    r = record(claim(protocol=Protocol(question_set=QuestionSet.SUBSAMPLE, scorer=Scorer.OFFICIAL, note="128 q")))
    r.status = Status.PENDING
    verdict = Verdict(claim_id=r.claim_id, supported=not errors, errors=list(errors), explanation="x", protocol_fix=fix)
    stages.verify(BENCH, doc, [r], lambda s, u, schema: Verdicts(verdicts=[verdict]))
    return r


def test_protocol_fix_repairs_instead_of_refuting():
    r = verify_with(SUB)
    assert r.status == Status.ACCEPTED and r.protocol_fixed and r.claim.protocol == SUB
    assert r.protocol_as_extracted.scorer == Scorer.OFFICIAL and r.key["protocol"] == SUB.label


def test_protocol_fix_official_clears_the_protocol_and_refuted_claims_keep_theirs():
    official = Protocol(question_set=QuestionSet.OFFICIAL, scorer=Scorer.OFFICIAL, note="")
    r = verify_with(official)
    assert r.claim.protocol is None and r.key["protocol"] is None
    r = verify_with(SUB, errors=["wrong_method"])
    assert r.status == Status.REFUTED and not r.protocol_fixed and r.claim.protocol.scorer == Scorer.OFFICIAL
    assert not verify_with(None).protocol_fixed
