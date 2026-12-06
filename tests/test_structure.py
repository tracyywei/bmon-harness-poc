from pathlib import Path

from bmon import stages
from bmon.latex import parse, render, row_blocks
from bmon.schemas import AgentType, Benchmark, Claim, Metric, Record, Registry, Status
from bmon.structure import aggregate_of, benchmark_columns, column_scope, setting_facets, single_value, vocab_named

REGISTRY = Path(__file__).parents[1] / "data/registry.json"
REG = {b.id: b for b in Registry.model_validate_json(REGISTRY.read_text()).benchmarks}
CX = Benchmark(id="charxiv", name="CharXiv", arxiv_id="2406.18521", metrics=[Metric(name="Accuracy")])


def table(body: str, caption: str = "CharXiv results.", spec: str = "lccc"):
    return parse(rf"""
\section{{Results}}
\begin{{table}}\caption{{{caption}}}
\begin{{tabular}}{{{spec}}}
\toprule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def claim(table_id, row, col, method, score, subset=None, split=None, backbone=None, label=None, metric="Accuracy"):
    return Claim(method=method, backbone=backbone, agent_type=AgentType.STANDALONE_MODEL, setting=None, version=None,
                 split=split, subset=subset, metric=metric, score=score, table_id=table_id, row=row, col=col,
                 row_label=label or method, column_header="")


def rec(cl, paper="arxiv:s"):
    from bmon.stages import cell_id
    return Record(claim_id=f"{paper}#{cell_id(cl)}", paper_id=paper, paper_title="S", paper_date="2026-01-01", claim=cl)


NESTED = r"""
Method & Reas. & Desc. \\
\midrule
\multicolumn{3}{c}{\textbf{Open-source}} \\
\multicolumn{3}{l}{\textit{Qwen3-VL-4B}} \\
Full cache & 40.0 & 60.0 \\
\multicolumn{3}{l}{\textit{Qwen3-VL-8B}} \\
Full cache & 45.0 & 65.0 \\
\rowcolor{gray!10} \multicolumn{3}{c}{\textbf{Proprietary}} \\
GPT-4o & 47.1 & 84.5 \\
"""


def test_row_blocks_nest_by_look_and_reset_on_a_sibling():
    (t,) = table(NESTED, spec="lcc").tables
    paths, heads = row_blocks(t)
    assert heads == [True, True, False, True, False, True, False]
    assert paths[2] == "Open-source / Qwen3-VL-4B" and paths[4] == "Open-source / Qwen3-VL-8B"
    assert paths[6] == "Proprietary"
    assert paths[0] == "" and paths[1] == "Open-source"


def test_rowcolor_before_multicolumn_parses_as_a_spanning_cell():
    (t,) = table(NESTED, spec="lcc").tables
    assert t.rows[5] == ["Proprietary", "", ""]


def test_row_blocks_depth_is_capped():
    body = r"""Method & A & B \\
\midrule
\multicolumn{3}{c}{\textbf{L1}} \\
\multicolumn{3}{l}{\textit{L2}} \\
\multicolumn{3}{r}{L3} \\
x & 1.0 & 2.0 \\
"""
    (t,) = table(body, spec="lcc").tables
    assert row_blocks(t)[0][3] == "L1 / L3"


def test_render_tags_rows_only_in_tables_with_blocks():
    (t,) = table(NESTED, spec="lcc").tables
    out = render(t)
    assert "r1 [block heading]: c0=Qwen3-VL-4B" in out and "r2 [block: Open-source / Qwen3-VL-4B]: c0=Full cache" in out
    (plain,) = table("Method & Reas. & Desc. \\\\\n\\midrule\nGPT-4o & 47.1 & 84.5 \\\\", spec="lcc").tables
    assert "[block" not in render(plain) and "r0: c0=GPT-4o" in render(plain)


def test_a_numeric_first_cell_is_not_a_heading():
    (t,) = table("Size & A & B \\\\\n\\midrule\n7 & & \\\\\nFoo & 1.0 & 2.0 \\\\", spec="lcc").tables
    assert row_blocks(t) == (["", ""], [False, False])


FLEX_TABLE = r"""
 & \multicolumn{2}{c}{Zero-shot} & \multicolumn{2}{c}{Few-shot} & \\
Model & Acc. & Std. & Acc. & Std. & Avg. \\
\midrule
FooFew & 60.0 & 10.2 & 70.0 & 9.1 & 65.0 \\
BarFew & 55.5 & 8.0 & 66.5 & 7.0 & 61.0 \\
"""


def test_aggregate_finds_columns_sharing_a_header_around_std_columns():
    (t,) = table(FLEX_TABLE, caption="Results on FLEX.", spec="lccccc").tables
    assert aggregate_of(t, 0, 5, REG["flex"]) == [1, 3] and aggregate_of(t, 1, 5) == [1, 3]
    assert aggregate_of(t, 0, 1, REG["flex"]) is None


def test_aggregate_of_two_needs_an_average_header_or_registry_vocabulary():
    (t,) = table("Model & A & B & C \\\\\n\\midrule\nFoo & 40.0 & 50.0 & 45.0 \\\\", spec="lccc").tables
    assert aggregate_of(t, 0, 3) is None
    (t,) = table("Model & A & B & Avg \\\\\n\\midrule\nFoo & 40.0 & 50.0 & 45.0 \\\\", spec="lccc").tables
    assert aggregate_of(t, 0, 3) == [1, 2]
    (t,) = table("Model & Reas. & Desc. & Score \\\\\n\\midrule\nFoo & 40.0 & 50.0 & 45.0 \\\\", spec="lccc").tables
    assert aggregate_of(t, 0, 3) is None and aggregate_of(t, 0, 3, REG["charxiv"]) == [1, 2]


def test_aggregate_of_three_adjacent_and_printed_precision():
    (t,) = table("Model & A & B & C & D \\\\\n\\midrule\nFoo & 40.1 & 50.2 & 30.3 & 40.2 \\\\", spec="lcccc").tables
    assert aggregate_of(t, 0, 4) == [1, 2, 3]
    (t,) = table("Model & A & B & C & D \\\\\n\\midrule\nFoo & 40.1 & 50.2 & 30.3 & 40.5 \\\\", spec="lcccc").tables
    assert aggregate_of(t, 0, 4) is None
    assert single_value("52.5 ± 2.0") == (52.5, 1) and single_value("76.8 70.4") is None


WIDE = r"""Model & MMMU & CharXiv & Avg \\
\midrule
Qwen3.5-9B & 50.1 & 44.0 & 47.0 \\
"""


def test_column_scope():
    (t,) = table(WIDE, caption="Results.", spec="lccc").tables
    assert benchmark_columns(CX, t) == [2]
    assert column_scope(CX, t, 0, 2) and not column_scope(CX, t, 0, 1)
    assert not column_scope(CX, t, 0, 3, aggregate=[1, 2])
    (t2,) = table("Model & MathVista & CharXiv & DQ \\\\\n\\midrule\nFoo & 1.0 & 2.0 & 3.0 \\\\", spec="lccc").tables
    assert column_scope(REG["charxiv"], t2, 0, 3)
    assert not column_scope(REG["charxiv"], t2, 0, 1)
    (t3,) = table("Model & Reas. & Desc. \\\\\n\\midrule\nFoo & 1.0 & 2.0 \\\\", spec="lcc").tables
    assert column_scope(CX, t3, 0, 1)


def test_vocab_named_is_case_insensitive_and_word_bounded():
    flex = REG["flex"]
    assert vocab_named("Zero-shot / Acc.", flex.splits) == ["Zero-shot"]
    assert vocab_named("FEW-SHOT", flex.splits) == ["Few-shot"]
    assert vocab_named("Fewest", flex.splits) == []


def test_setting_facets():
    assert setting_facets("5-shot CoT") == {"shots": 5, "cot": True, "thinking": None}
    assert setting_facets("zero-shot", "w/o CoT") == {"shots": 0, "cot": False, "thinking": None}
    assert setting_facets("Non-thinking") == {"shots": None, "cot": None, "thinking": False}
    assert setting_facets("thinking mode") == {"shots": None, "cot": None, "thinking": True}
    assert setting_facets(None, "") == {"shots": None, "cot": None, "thinking": None}
    assert setting_facets("one-shot")["shots"] == 1


def test_cross_split_average_fails_but_split_scores_pass():
    flex = REG["flex"]
    doc = table(FLEX_TABLE, caption="Results on FLEX.", spec="lccccc")
    rs = [rec(claim("T1", 0, 5, "FooFew", 65.0, label="FooFew")),
          rec(claim("T1", 0, 1, "FooFew", 60.0, split="Zero-shot", label="FooFew"))]
    stages.check(flex, doc, rs)
    assert rs[0].failed_checks == ["cross_split_average"] and rs[0].aggregate_of == [1, 3]
    assert rs[1].failed_checks == [] and rs[1].status == Status.PENDING


def test_average_of_subsets_on_a_benchmark_without_overall():
    cxr = REG["charxiv"]
    doc = table("Model & Reas. & Desc. & Avg. \\\\\n\\midrule\nFoo & 40.0 & 60.0 & 50.0 \\\\")
    r = rec(claim("T1", 0, 3, "Foo", 50.0))
    stages.check(cxr, doc, [r])
    assert r.failed_checks == ["average_of_subsets"]
    flex = REG["flex"]
    doc2 = table("Model & Class & Domain & Avg. \\\\\n\\midrule\nFoo & 40.0 & 60.0 & 50.0 \\\\", caption="FLEX results.")
    r2 = rec(claim("T1", 0, 3, "Foo", 50.0))
    stages.check(flex, doc2, [r2])
    assert r2.failed_checks == [] and r2.aggregate_of == [1, 2]


def test_mean_of_sub_types_or_of_another_dimension_is_not_an_average_of_subsets():
    cxr = REG["charxiv"]
    doc = table("Model & TC & TG & NC & NG & All \\\\\n\\midrule\nFoo & 40.0 & 50.0 & 30.0 & 40.0 & 40.0 \\\\",
                spec="lccccc")
    r = rec(claim("T1", 0, 5, "Foo", 40.0))
    stages.check(cxr, doc, [r])
    assert r.aggregate_of == [1, 2, 3, 4] and r.failed_checks == []
    doc2 = table("Model & Physics & Math & CS & All \\\\\n\\midrule\nFoo & 40.0 & 50.0 & 30.0 & 40.0 \\\\", spec="lcccc")
    r2 = rec(claim("T1", 0, 4, "Foo", 40.0))
    stages.check(cxr, doc2, [r2])
    assert r2.failed_checks == []


def test_column_not_benchmark():
    doc = table(WIDE, caption="Results.", spec="lccc")
    rs = [rec(claim("T1", 0, 1, "Qwen3.5-9B", 50.1)), rec(claim("T1", 0, 2, "Qwen3.5-9B", 44.0)),
          rec(claim("T1", 0, 3, "Qwen3.5-9B", 47.0))]
    stages.check(CX, doc, rs)
    assert [r.failed_checks for r in rs] == [["column_not_benchmark"], [], ["column_not_benchmark"]]
    assert rs[2].aggregate_of == [1, 2]


BLOCK_TABLE = r"""Method & CharXiv \\
\midrule
\multicolumn{2}{l}{Qwen3-VL-4B-Thinking, R-KV host} \\
Full cache & 40.0 \\
\multicolumn{2}{l}{Qwen3-VL-8B-Thinking, R-KV host} \\
Full cache & 45.0 \\
"""


def test_backbone_contradicting_its_row_block_goes_to_review():
    doc = table(BLOCK_TABLE, caption="KV cache results.", spec="lc")
    rs = [rec(claim("T1", 1, 1, "Full cache", 40.0, backbone="Qwen3-VL-8B-Thinking")),
          rec(claim("T1", 3, 1, "Full cache", 45.0, backbone="Qwen3-VL-8B-Thinking"))]
    stages.check(CX, doc, rs)
    assert rs[0].row_block == "Qwen3-VL-4B-Thinking, R-KV host" and rs[1].row_block.startswith("Qwen3-VL-8B")
    assert rs[0].review_flags == ["backbone_contradicts_row_block"] and rs[1].review_flags == []
    assert rs[0].status == Status.PENDING
    rs[0].status = Status.NEEDS_REVIEW
    assert "block heading naming the backbone's model family at another size" in stages.review_reason(rs[0])
    assert "(block: Qwen3-VL-4B-Thinking, R-KV host)" in stages.review_reason(rs[0])


def test_claim_line_shows_averages_only_when_present():
    doc = table(WIDE, caption="Results.", spec="lccc")
    rs = [rec(claim("T1", 0, 2, "Qwen3.5-9B", 44.0)), rec(claim("T1", 0, 3, "Qwen3.5-9B", 47.0))]
    stages.check(CX, doc, rs)
    assert "averages=" not in stages.claim_line(rs[0]) and stages.claim_line(rs[1]).endswith("| averages=c1,c2")
