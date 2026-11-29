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
- Cite the cell exactly: table_id, row index (N in rN), column index (N in cN). Copy row_label from the row's label cell(s) and column_header from the Columns line, verbatim.
- score is the number exactly as printed. Never rescale, round or compute. Skip deltas, std devs, ranks, costs, latency and counts.
- metric/split/subset/version: use the registry vocabulary when it clearly matches, otherwise the paper's term, or null if unstated. Never guess.
- split: null unless the paper names the split for this number (in the column, row, caption or text). A null split is ranked as test, so never fill in "validation"/"val"/"dev" from the benchmark's usual practice.
- subset: null unless the cell is for a specific subcategory, a per-metric breakdown or a finer granularity than the whole benchmark (its column, row or caption names it). A null subset is ranked as the whole benchmark (overall); a column labelled only with the benchmark's name is null, not a subset. subset="overall" only for an explicit average or overall column.
- method: the system in that row (if it says "Ours", use the paper's name for its method). Ablation rows ("w/o X") are separate methods, e.g. "FooNet w/o X".
- backbone: the underlying model (e.g. "GPT-4o"), or null. agent_type: standalone_model (answers directly, CoT included), single_agent (one model with tools/retrieval in a loop), multi_agent, human, unknown.
- setting: e.g. "zero-shot" or "5-shot CoT", or null.
Extract every qualifying cell."""

VERIFY = """You are an adversarial auditor for a benchmark leaderboard. Another system extracted the claims below from a paper; you see only the evidence, not how they were produced. Try to REFUTE each claim.
Check every field against the evidence. Errors:
- wrong_benchmark: the number is not on the target benchmark
- wrong_metric
- wrong_split_or_subset: dev vs test, wrong subset column, an average mislabelled as a subset
- wrong_version
- wrong_method: a different method or variant (e.g. an ablation claimed as the full method)
- wrong_backbone
- wrong_setting
- not_a_score: a delta, std, rank, cost, count or latency
- insufficient_evidence: use only when you genuinely cannot tell
supported=true only if no error applies. A null field is fine when the paper doesn't specify it.
A null split means the test split and a null subset means the whole benchmark (overall). For a null split or subset,
use wrong_split_or_subset only when the paper states a different split, or the number is for a specific subcategory,
metric breakdown or finer granularity; the paper not naming a split or subset is not insufficient_evidence.
The registry vocabulary is not exhaustive: a split, subset or version it does not list (e.g. a per-country column) is
fine when the claim uses the paper's own term for that column. Refute only when the claim mislabels the column.
Keep explanations brief and quote the text you relied on. Return one verdict per claim_id."""


def single_metric_note(b: Benchmark) -> str:
    """Verifier rule for benchmarks with one official metric: papers often print the score without naming it."""
    if len(b.metrics) != 1:
        return ""
    m = b.metrics[0]
    return (f"\nMETRIC RULE: {b.name} has one official metric, {m.name}. A score reported on {b.name} counts as "
            f"{m.name} even when the table or caption does not name the metric, so do not mark wrong_metric or "
            f"insufficient_evidence for a missing metric label. Refute the metric only when the evidence shows the "
            f"number is something else (a different named metric, a count, a cost or a latency).")

PROVENANCE = """Decide where each score in this paper's table came from:
- new_result: produced in this paper by a method it proposes
- rerun: an existing method that this paper's authors ran or re-evaluated themselves
- copied: taken from another paper. Signals: a [cite:...] on the row, a †/* marker explained in the caption, or text saying "reported in", "taken from" or "from the original paper"
- unknown: the evidence doesn't say
Return one judgment per claim_id."""
