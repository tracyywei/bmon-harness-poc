import re
from types import SimpleNamespace

import pytest

from bmon import stages
from bmon.schemas import BackboneSource, MethodInfo, MethodInfos
from test_improvements import CX, WPAPER, setup_records

pytest.importorskip("pandas")
from evaluation import eval_bench as ev  # noqa: E402


def test_compose_method():
    c = stages.compose_method
    assert c("CoT", "Qwen3.8-27B", True) == "Qwen3.8-27B + CoT"
    assert c("CoT", "Qwen3.8-27B", False) == "CoT"
    assert c("CoT", None, True) == "CoT"
    assert c("Qwen3.8-27B + CoT", "Qwen3.8-27B", True) == "Qwen3.8-27B + CoT"
    assert c("LBS-27B (fine-tuned from qwen3.8 27b)", "Qwen3.8-27B", True).startswith("LBS")
    assert c("Base", "Qwen3.8-27B", True) == "Base"


def test_identify_composes_approaches_with_their_backbone():
    doc, recs = setup_records()

    def identifier(system, user, schema):
        assert "applied_to_backbone" in system
        idx = {m: int(i) for i, m in re.findall(r"^\[(\d+)\] method='([^']*)'", user, re.M)}
        info = lambda m, name, bb, applied: MethodInfo(index=idx[m], name=name, backbone=bb, source="setup_section",  # noqa: E731
                                                       evidence="q", is_paper_method=False, applied_to_backbone=applied)
        return MethodInfos(methods=[info("GPT-4o", "GPT-4o", "GPT-4o", False), info("Base", "CoT", "Qwen2.5-VL-7B", True),
                                    info("High", "PRIOR - High", "Qwen2.5-VL-7B", False),
                                    info("Mystery", "Self-Refine", None, True)])

    stages.identify(CX, WPAPER, doc, recs, identifier, [])
    got = {r.method_as_extracted: (r.claim.method, r.claim.backbone) for r in recs}
    assert got["Base"] == ("Qwen2.5-VL-7B + CoT", "Qwen2.5-VL-7B")
    assert got["GPT-4o"] == ("GPT-4o", "GPT-4o") and got["High"] == ("PRIOR - High", "Qwen2.5-VL-7B")
    assert got["Mystery"] == ("Self-Refine", None)
    r = next(r for r in recs if r.method_as_extracted == "Base")
    assert r.backbone_source == BackboneSource.SETUP_SECTION
    assert "method=Qwen2.5-VL-7B + CoT" in stages.claim_line(r) and "printed_as=Base" in stages.claim_line(r)
    assert stages.ranking_key(CX, None, None, None, "Accuracy", r.claim.backbone, "standalone_model",
                              r.claim.method)["backbone"] == "qwen2.5-vl-7b"


def row(method, score, claim_id, setting=None):
    return {"method": method, "setting": setting, "score": score, "claim_id": claim_id, "paper_date": None,
            "also_reported_by": [], "_order": (1, claim_id), "_tol": 0.05}


def test_board_entry_ignores_the_boards_backbone_prefix():
    assert stages.method_core("Qwen3.8-27B + CoT", "qwen3.8-27b") == "CoT"
    assert stages.method_core("Qwen/Qwen3.8-27B + CoT", "qwen3.8-27b") == "CoT"
    assert stages.method_core("StepWise + RAG", "qwen3.8-27b") == "StepWise + RAG"
    assert stages.method_core("Qwen3.8-27B + CoT", None) == "Qwen3.8-27B + CoT"
    rows = stages.board_rows([row("Qwen3.8-27B + CoT", 70.1, "a"), row("CoT", 70.1, "b")], True, "qwen3.8-27b")
    assert len(rows) == 1 and rows[0]["also_reported_by"] == ["b"]
    rows = stages.board_rows([row("Qwen3.8-27B + CoT", 70.1, "a"), row("CoT", 65.0, "b")], True, "qwen3.8-27b")
    assert len(rows) == 2 and all(x["conflict"] for x in rows)


def pair(method, method_g, backbone_g, backbone=None):
    ref = ev.gold_method_ref(method_g, backbone_g)
    return SimpleNamespace(method=method, method_ref=ref, method_composed=ev.gold_composed(ref, backbone_g),
                           backbone=backbone, setting=None, paper_id="p")


def test_evaluation_accepts_a_method_written_with_golds_backbone():
    ev.GOLD_METHOD_TOKENS.clear()
    norm, comb = ev.FIELD_DEFS["method (normalized)"], ev.method_combined_ok
    p = pair("Qwen 3.6 27B + GRPO-indiv", "GRPO-indiv", "Qwen 3.6 27B")
    assert norm(p) and comb(p) and ev.method_error(p).startswith("correct with gold's backbone")
    assert not ev.COMMON_FIELDS["method (strict)"](p)
    p = pair("Qwen3.8-27B + CoT", "Qwen3.8-27B + CoT", "Qwen3.8-27B")
    assert p.method_composed is None and norm(p) and comb(p)
    p = pair("CoT", "Qwen3.8-27B + CoT", "Qwen3.8-27B", backbone="Qwen3.8-27B")
    assert not norm(p) and not comb(p)
    assert ev.gold_composed("GPT-4o", "GPT-4o") is None
    assert ev.gold_composed(ev.gold_method_ref("Base", "Qwen 3.6 27B"), "Qwen 3.6 27B") is None
    assert not norm(pair("Llama-3-8B + GRPO-indiv", "GRPO-indiv", "Qwen 3.6 27B"))
