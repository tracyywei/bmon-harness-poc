from __future__ import annotations

from bmon.schemas import Benchmark, Term


def card(b: Benchmark) -> str:
    metrics = "; ".join(f"{m.name} ({'higher' if m.higher_is_better else 'lower'} is better"
                        + (f", {m.description}" if m.description else "") + ")" for m in b.metrics)
    subsets = "; ".join((f"{g.name}: " if g.name else "") + vocab(g.values) for g in b.subsets)
    return (f"TARGET BENCHMARK: {b.name} (aliases: {', '.join(b.aliases) or '-'})\n"
            f"metrics: {metrics}\nsplits: {vocab(b.splits) or '-'}\n"
            f"subsets: {subsets or '-'}\nversions: {vocab(b.versions) or '-'}")


def vocab(ts: list[Term]) -> str:
    return ", ".join(t.name + (f" (also written {' / '.join(t.aliases)})" if t.aliases else "") for t in ts)


TRIAGE = """You triage candidate papers for a benchmark leaderboard.
For each paper, set keep=true if it likely reports numeric results on the target benchmark, or if you are unsure.
Set keep=false only when it clearly just mentions the benchmark (related work, surveys, motivation).
A later stage reads the full paper, so missing a real result is worse than keeping an irrelevant paper.
Return one decision per input index."""

WEB_SEARCH = """You find papers for a benchmark leaderboard by searching the web.
List distinct papers that report their own numeric results on the target benchmark, e.g. a results table with a
column for it. Skip the paper that introduced the benchmark, surveys, and papers that only mention it.
Prefer arXiv links (arxiv.org/abs/<id>). Never invent a title or link: list only papers the search results show."""

EXTRACT = """You extract benchmark result claims from an ML paper's tables for a leaderboard where every number must be traceable.

A claim is one numeric score printed in a table cell, for one method, on the target benchmark, under one setting.
- Only scores on the target benchmark (or its subsets/splits). Ignore other benchmarks in the same table.
- Group claims by table row: one entry per row (table_id, row index N in rN, row_label, method, backbone,
  agent_type), with one cell per claimed score (column index N in cN, part, score, setting, version, split, subset,
  metric). Copy row_label from the row's label cell(s), verbatim. A row with two methods gets two entries.
- score is the number exactly as printed. Never rescale, round or compute. Skip deltas, std devs, ranks, costs, latency and counts.
- part: 0 for a cell with one number. A cell that prints several scores ("76.8 70.4" for thinking / non-thinking,
  "70.9/45.2" for DQ/RQ) gives one claim per score: part is the score's 0-based position in the cell, counting
  placeholders such as "--" ("--/45.2": 45.2 is part 1). Say in setting or subset what each position means.
- metric/split/subset/version: use the registry vocabulary when it clearly matches, otherwise the paper's term, or null if unstated. Never guess.
- split: null unless the paper names the split for this number (in the column, row, caption or text). A null split is ranked as the benchmark's default split (DEFAULTS, if given), so never fill in a split from the benchmark's usual practice.
- subset: null unless the cell is for a specific subcategory, a per-metric breakdown or a finer granularity than the whole benchmark (its column, row or caption names it). A null subset is ranked as the whole benchmark (overall), or as the benchmark's default subset when it has no overall (DEFAULTS); a column labelled only with the benchmark's name is null, not a subset. subset="overall" only for an explicit average or overall column.
- method: the system in that row, named so it is unambiguous outside this table. Use PAPER CONTEXT to resolve
  generic labels: "Ours" / "Our method" / "Proposed" -> the paper's name for its method; "Base" / "Baseline" /
  "Vanilla" / "Base model" -> the model it refers to (e.g. "Qwen3.5-9B"). Ablation rows ("w/o X") are separate
  methods named after the full method, e.g. "FooNet w/o X". Variant rows listed under a method (a group row, a
  \\multirow or a caption names the method and the rows are configurations such as "High", "LF25", "+ SFT") are named
  "<method> - <variant>", e.g. "PRIOR - LF25". A row that only names a configuration of a known model keeps the
  model in the name, e.g. "Qwen3-VL-30B + SFT".
- Benchmarks-as-rows tables: when the rows are benchmarks and the columns are systems (a "CharXiv" row under columns
  "Qwen3.5 4B", "Ours", ...), each cell's method is its column's system, read from its column header (and any
  spanning header above it: "Specialists / STEM" is the STEM specialist), never the benchmark. Give one entry per
  column of the row: row_label is still the row's own label cell verbatim (e.g. "CharXiv"), method is the column's
  system, and cells holds that column's cell(s).
- backbone: the underlying model (e.g. "GPT-4o"), or null. agent_type: standalone_model (answers directly, CoT included), single_agent (one model with tools/retrieval in a loop), multi_agent, human, unknown.
- setting: e.g. "zero-shot" or "5-shot CoT", or null.
- Row blocks: a row shown as "rN [block: X]" sits under the block heading X, a row spanning the table that names a
  model, host or setting for the rows below it ("Qwen3-VL-4B-Thinking, R-KV host"). Read the block like a \\multirow
  group label: it can give the row's method, backbone or setting. A row shown as "[block heading]" is the heading
  itself and has no claims.
- protocol: null when the number uses the benchmark's official evaluation (its full question set, scored the official
  way), which is the usual case. Otherwise {question_set, scorer, note}: question_set "subsample" (only part of the
  official questions), "modified" (changed, added or follow-up questions, another input format) or "official";
  scorer "other" (e.g. rule-based matching instead of the official judge, another judge model or prompt) or
  "official"; note says what differs, in the paper's words. Set it only when the table, caption or PAPER CONTEXT says so.
Extract every qualifying cell."""

EXTRACT_MISSING = """
COVERAGE PASS: an earlier pass over these tables returned no claim for the cells listed under MISSING CELLS, although
each sits in a row or column that names the target benchmark. Extract the ones that are scores on the target
benchmark, following every rule above. Skip any that are not (deltas, std devs, counts, costs, a different
benchmark); returning no claims is fine. Return claims only for the listed cells."""

IDENTIFY = """You identify the methods in an ML paper's results tables for a leaderboard: their full names and their
backbones. Each input line is one method label as printed in one table.

name: the method's full, unambiguous name. Keep the label unchanged when it already is one. Resolve generic labels
("Ours", "Base", "Baseline", "Vanilla", "Full model") and bare variant labels ("High", "LF25") using the paper: the
proposed method's name, the model a "Base" row refers to, "<method> - <variant>" for a variant of a named method.
Never put the backbone into name yourself; applied_to_backbone does that.

applied_to_backbone: true when name is an approach applied to the backbone rather than a model or system of its own,
so the name alone does not say which model produced the score: a prompting, decoding or test-time technique ("CoT",
"4-shot examples", "Self-consistency", "Self-Refine"), an agent framework, scaffold, harness or prompt optimizer run
on a model ("ReAct", "GEPA", "ZoomEye"), or a generic training recipe or label applied to a base model ("SFT", "+ SFT",
"GRPO", "DPO", "STEM specialist"). Give name as the approach alone ("CoT", "SFT"); the leaderboard shows it as
"<backbone> + <name>" ("Qwen3.8-27B + CoT"). False for a released model evaluated as-is, and for a named model or
system the paper or field calls by its own name, trained or not ("PRIOR-7B", "Vision-R1-7B", "Uni-MOPD", "UniFew"),
including its variants ("PRIOR - LF25"). False when the backbone is null.

backbone: the underlying model the method is built on, fine-tuned or trained from, or prompted (e.g. a method
fine-tuned from Qwen2.5-VL-7B-Instruct has backbone "Qwen2.5-VL-7B-Instruct"; an agent driving GPT-4o has "GPT-4o").
An existing, publicly released model evaluated as-is is its own backbone (backbone = its name). A checkpoint or
variant the paper itself trains or modifies (e.g. "Pre-cooldown", "Stage 2", "+ SFT") is not: its backbone is the
model it was trained from, or null if the paper does not say. Lines are per table row: the same label in different
row blocks of one table (e.g. under a "Qwen3-VL-4B" block and a "Qwen3-VL-8B" block) can have different backbones,
so read each row's block in the table (row_block, when a line has one, is the heading the row sits under). Find it
in this order and set source:
- setup_section: the experimental setup / implementation details / training section names it
- paper: elsewhere in the paper (method section, table rows or captions, appendix)
- knowledge: the paper does not say, but the method is a widely known public model or system whose base model you
  know with confidence (e.g. a released checkpoint that is documented as a fine-tune of a specific model)
- none: none of the above settles it. Then backbone must be null. Never guess a backbone.
Use the paper's exact model spelling, including size and variant ("Qwen3-VL-8B-Instruct", not "Qwen").
evidence: a short verbatim quote for setup_section / paper, a one-line reason for knowledge, empty for none.
is_paper_method: true for a method this paper proposes (including its ablations and variants), false for an
existing system it compares against.
Return one entry per input index."""

IDENTIFY_FULL = """
FULL PAPER PASS: the methods below are this paper's own, and the setup sections did not settle their backbones. You
now have the whole paper. Use source "paper" or "setup_section" for what it states, "knowledge" only as above, and
"none" (backbone null) when it still does not say."""

VERIFY = """You are an adversarial auditor for a benchmark leaderboard. Another system extracted the claims below from a paper; you see only the evidence, not how they were produced. Try to REFUTE each claim.
Check every field against the evidence. Errors:
- wrong_benchmark: the number is not on the target benchmark
- wrong_metric
- wrong_subset: wrong subset column, an average mislabelled as a subset, a subcategory number claimed as overall
- wrong_split: dev vs test (or another split) contradicts what the paper states
- wrong_version
- wrong_method: a different method or variant (e.g. an ablation claimed as the full method)
- wrong_backbone
- wrong_setting: the claim's setting conflicts with the evidence (e.g. a different shot count, CoT or thinking
  mode, model size or training data than the row reports). A setting that is incomplete but not contradicted is
  fine: leaving out a detail the paper gives (a data-selection threshold, a training recipe, a hyperparameter) is not
  an error, because the setting is a description, not a full spec. Use wrong_setting only when something the setting
  states is false for this number. A wrong or missing protocol is not wrong_setting (see protocol_fix). A claim
  whose "protocol=" states the non-official evaluation the evidence describes is correct on this point:
  non-official results are ranked on their own boards, so being non-official is not an error
- not_a_score: a delta, std, rank, cost, count or latency
- insufficient_evidence: use only when you genuinely cannot tell
A cell id ending in .pN (e.g. T5.r28.c1.p1) means the N-th number (0-based) of a cell that prints several.
A row shown as "rN [block: X]" sits under the block heading X (a row spanning the table): its method, backbone and
setting must agree with that block. "averages=cA,cB" means the cell equals the mean of those columns of its row: the
claim's split and subset must describe that average.
supported=true only if no error applies. A null field is fine when the paper doesn't specify it.
protocol_fix: null, unless the claim's protocol is wrong: a claim with no protocol whose evidence says the number used
a subsample, modified questions or a non-official scorer, or a protocol whose question_set or scorer the evidence
contradicts. Then give the protocol the evidence describes ({question_set, scorer, note}; question_set and scorer
"official" when the evidence says the official evaluation was used) and judge the claim's other fields as usual: the
harness corrects the protocol, so a score that is right apart from its protocol is supported. An incomplete note is
not a wrong protocol.
A null split means the benchmark's default split and a null subset means the whole benchmark (overall), unless the
DEFAULTS below say otherwise. For a null split or subset,
use wrong_split only when the paper states a different split, and wrong_subset only when the number is for a specific
subcategory, metric breakdown or finer granularity; the paper not naming a split or subset is not insufficient_evidence.
method and backbone may have been resolved from elsewhere in the paper: "printed_as" is the label in the table and
"backbone_from" quotes where the backbone was found. A method named "<backbone> + <printed label>" ("Qwen3.8-27B +
CoT" for a row printed "CoT") is the printed approach applied to that backbone; judge the backbone part as you judge
the backbone. Likewise "version_from" says where a version the table does not
print was read (a header abbreviation, or a quote from elsewhere in the paper). Accept them when that quote and the
table are consistent with the claim; refute only when the evidence contradicts them.
The registry vocabulary is not exhaustive: a split, subset or version it does not list (e.g. a per-country column) is
fine when the claim uses the paper's own term for that column. Refute only when the claim mislabels the column.
Keep explanations brief and quote the text you relied on. Return one verdict per claim_id."""


def single_metric_note(b: Benchmark) -> str:
    if len(b.metrics) != 1:
        return ""
    m = b.metrics[0]
    return (f"\nMETRIC RULE: {b.name} has one official metric, {m.name}. A score reported on {b.name} counts as "
            f"{m.name} even when the table or caption does not name the metric, so do not mark wrong_metric or "
            f"insufficient_evidence for a missing metric label. Refute the metric only when the evidence shows the "
            f"number is something else (a different named metric, a count, a cost or a latency).")


def extract_defaults(b: Benchmark) -> str:
    out = []
    if b.assumed_split:
        out.append(f"- a score whose split the paper does not state is ranked as {b.assumed_split}")
    if b.unqualified_subset:
        out.append(f"- {b.name} has no overall score: a score labelled only \"{b.name}\" (null subset) is ranked as "
                   f"{b.unqualified_subset}")
    return ("\nDEFAULTS\n" + "\n".join(out)) if out else ""


def defaults_note(b: Benchmark) -> str:
    out = []
    if b.assumed_split:
        out.append(f"DEFAULT SPLIT: a {b.name} score whose split the paper does not state is ranked as "
                   f"{b.assumed_split}. Split errors are not counted against a claim, so never use "
                   f"insufficient_evidence (or wrong_split) only because the paper does not name the split.")
    if b.unqualified_subset:
        why = f" The defining paper's own unqualified headline number is its {b.unqualified_subset} score: " \
              f"{b.unqualified_subset_evidence}" if b.unqualified_subset_evidence else ""
        out.append(f"DEFAULT SUBSET: {b.name} has no overall score. A score labelled only \"{b.name}\" (no subset named "
                   f"in its column, row or caption) is a {b.unqualified_subset} score.{why} So a claim with "
                   f"subset={b.unqualified_subset} or a null subset for such a cell is correct: do not mark it "
                   f"wrong_subset or insufficient_evidence. Use wrong_subset only when the evidence names a different "
                   f"subset for the number.")
    return "".join("\n" + x for x in out)


PROVENANCE = """Decide where each score in this paper's table came from:
- new_result: produced in this paper by a method it proposes
- rerun: an existing method that this paper's authors ran or re-evaluated themselves
- copied: taken from another paper. Signals: a [cite:...] on the row, a †/* marker explained in the caption, or text saying "reported in", "taken from" or "from the original paper"
- unknown: the evidence doesn't say
Return one judgment per claim_id."""
