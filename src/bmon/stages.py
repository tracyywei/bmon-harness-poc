"""Stages 1-6 (Stage 0, the registry, is the corpus side's). Each LLM stage takes (benchmark, doc, records of one paper, llm) and fills in records."""

from __future__ import annotations

import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Callable

import httpx
from pydantic import ValidationError

from bmon import prompts
from bmon.latex import arxiv_wait, clean, names_re, number, render
from bmon.llm import LLM
from bmon.schemas import (BaselineKind, Benchmark, Claims, Doc, ErrorType, Origin, Paper, Provenances, Record, Status,
                          Table, Term, Triage, TriageBatch, Verdicts, WebHits, norm, norm_label)

# ── 1a. discover: Semantic Scholar citations of the defining paper (with citation contexts) ──
# The defining paper itself is not processed: its baselines come from the registry (corpus side).

S2 = "https://api.semanticscholar.org/graph/v1"


def s2_get(url: str, params: dict) -> dict:
    headers = {"x-api-key": k} if (k := os.environ.get("S2_API_KEY")) else {}
    for attempt in range(6):
        r = httpx.get(url, params=params, headers=headers, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(2 ** attempt * 2)
    return r.raise_for_status().json()


def discover(b: Benchmark, exclude: set[str]) -> list[Paper]:
    papers: list[Paper] = []
    url, offset = f"{S2}/paper/{b.s2_ref}/citations", 0
    while offset is not None:
        page = s2_get(url, {"fields": "contexts,title,abstract,publicationDate,externalIds", "limit": 1000, "offset": offset})
        for item in page.get("data", []):
            p = item.get("citingPaper") or {}
            arxiv = (p.get("externalIds") or {}).get("ArXiv")
            if not (p.get("paperId") or arxiv):
                continue
            papers.append(Paper(paper_id=f"arxiv:{arxiv}" if arxiv else f"s2:{p['paperId']}", title=p.get("title") or "",
                                abstract=p.get("abstract"), date=p.get("publicationDate"), arxiv_id=arxiv,
                                contexts=item.get("contexts") or []))
        offset = page.get("next")
    return [p for p in papers if p.paper_id not in exclude | {b.defining_paper_id}]


# ── 1a'. --web discover: web search for papers reporting results, resolved to arXiv entries ──
# Same approach as the corpus side's web_discover.py. Catches papers Semantic Scholar has not linked to the defining
# paper. These papers carry no citation contexts.

WEB_QUERIES = ["papers that report results on the {name} benchmark",
               "new models evaluated on {name}: results tables",
               "{name} benchmark scores state of the art"]
ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_URL = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)|huggingface\.co/papers|alphaxiv\.org(?:/abs)?)/(\d{4}\.\d{4,5})")


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def arxiv_entries(params: dict) -> list[Paper]:
    for attempt in range(4):  # the arXiv API often times out or returns 503 under load
        arxiv_wait()
        try:
            r = httpx.get(ARXIV_API, params=params, timeout=120)
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except httpx.TransportError:
            if attempt == 3:
                raise
        time.sleep(2 ** attempt * 5)
    feed = ET.fromstring(r.raise_for_status().content)
    out = []
    for e in feed.findall("a:entry", ATOM):
        aid = re.sub(r"v\d+$", "", e.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1])
        if re.fullmatch(r"\d{4}\.\d{4,5}", aid):  # error entries have no abs id
            out.append(Paper(paper_id=f"arxiv:{aid}", arxiv_id=aid, title=" ".join(e.findtext("a:title", "", ATOM).split()),
                             abstract=" ".join(e.findtext("a:summary", "", ATOM).split()) or None,
                             date=e.findtext("a:published", "", ATOM)[:10] or None))
    return out


def resolve_arxiv(hits: list) -> list[Paper]:
    """Web hits -> arXiv papers: by id when the link has one, else by exact (normalized) title."""
    ids = list(dict.fromkeys(m.group(1) for h in hits if (m := ARXIV_URL.search(h.url))))
    papers = []
    for i in range(0, len(ids), 100):
        papers += arxiv_entries({"id_list": ",".join(ids[i : i + 100]), "max_results": 100})
    for h in hits:
        if ARXIV_URL.search(h.url) or not (words := re.sub(r"[^A-Za-z0-9]+", " ", h.title).strip()):
            continue
        try:
            found = arxiv_entries({"search_query": f'ti:"{words}"', "max_results": 5})
        except httpx.HTTPError:
            found = []
        match = [p for p in found if norm_title(p.title) == norm_title(h.title)]
        papers += match[:1]
        if not match:
            print(f"web discover: no arXiv match for {h.title!r} ({h.url})", file=sys.stderr)
    return papers


def web_discover(b: Benchmark, exclude: set[str], search: LLM, queries: list[str] = WEB_QUERIES) -> list[Paper]:
    hits = []
    for q in queries:
        user = (prompts.card(b) + f"\nDefining paper (skip it): {b.title} ({b.defining_paper_id})\n\n"
                f"Search for: {q.format(name=b.name)}")
        try:
            hits += search(prompts.WEB_SEARCH, user, WebHits).papers
        except Exception as e:  # one failed query should not sink the others
            print(f"web discover {b.id}: query {q!r} failed: {type(e).__name__}: {e}", file=sys.stderr)
    try:
        papers = resolve_arxiv(hits)
    except (httpx.HTTPError, ET.ParseError) as e:  # keep the run going on the Semantic Scholar papers alone
        print(f"web discover {b.id}: arXiv lookup failed, no web papers: {type(e).__name__}: {e}", file=sys.stderr)
        return []
    return [p for p in merge(papers) if p.paper_id not in exclude | {b.defining_paper_id}]


def merge(*lists: list[Paper]) -> list[Paper]:
    """Concatenate, dropping repeats of a paper id (the first copy wins, so list Semantic Scholar first: it has
    citation contexts)."""
    out: dict[str, Paper] = {}
    for ps in lists:
        for p in ps:
            out.setdefault(p.paper_id, p)
    return list(out.values())


# ── 1b. select: newest first, until max_papers pass: fetch LaTeX -> some table mentions the benchmark ──
# Triage (an LLM reading title/abstract/citation contexts) is off by default: fetching LaTeX is free and the table
# check is the stronger filter. Triage dropped papers whose abstracts never name the benchmark but whose results
# tables do (CulturalBench: 2504.08820, 2609.39076). Turn it on (--triage) to reproduce earlier runs.


def triage_batch(b: Benchmark, batch: list[Paper], judge: LLM) -> dict[int, Triage]:
    user = prompts.card(b) + "\n\n" + "\n\n".join(
        f"[{j}] {p.title} ({p.date})\nAbstract: {(p.abstract or '')[:1500]}\n"
        f"Citation contexts: {' | '.join(p.contexts[:5]) or '-'}" for j, p in enumerate(batch))
    return {d.index: d for d in judge(prompts.TRIAGE, user, TriageBatch).decisions}


def select(b: Benchmark, papers: list[Paper], judge: LLM, fetch: Callable[[Paper], Doc],
           max_papers: int, triage: bool = False) -> tuple[list[Paper], dict[str, Doc], list[str], list[str]]:
    """-> (kept papers, their parsed docs, ids to mark as seen, log lines).
    The table check uses relevant_tables, the same test extract uses, so a kept paper always has tables to extract
    from: a table that names the benchmark, or one \\ref'd from a paragraph that does."""
    kept, docs, seen = [], {}, []
    cands = sorted((p for p in papers if p.arxiv_id), key=lambda p: p.date or "", reverse=True)
    log = [f"select: skipped {sum(not p.arxiv_id for p in papers)} papers without arXiv id (no LaTeX)"]
    for i in range(0, len(cands), 10):
        if len(kept) >= max_papers:
            break
        batch = cands[i : i + 10]
        decisions = triage_batch(b, batch, judge) if triage else {}
        for j, p in enumerate(batch):
            if len(kept) >= max_papers:  # papers not reached stay unseen, for the next --incremental run
                break
            seen.append(p.paper_id)
            if (d := decisions.get(j)) is not None and not d.keep:  # missing decision = unsure = keep
                log.append(f"triage: drop {p.paper_id} ({d.reason})")
                continue
            try:
                doc = fetch(p)
            except Exception as e:
                log.append(f"fetch {p.paper_id}: {type(e).__name__}: {e}")
                continue
            if not relevant_tables(b, doc):
                log.append(f"select: drop {p.paper_id} (no table mentions {b.name})")
                continue
            kept.append(p)
            docs[p.paper_id] = doc
    log.append(f"select: kept {len(kept)}: {', '.join(p.paper_id for p in kept)}")
    return kept, docs, seen, log


# ── 2. extract ──


def relevant_tables(b: Benchmark, doc: Doc) -> list[Table]:
    rx = names_re(b.names)
    refd = {lab for para in doc.paragraphs if rx.search(para) for lab in re.findall(r"\\(?:auto|c)?ref\{([^}]*)\}", para)}
    return [t for t in doc.tables if rx.search(t.text()) or t.label in refd]


def extract(b: Benchmark, paper: Paper, doc: Doc, extractor: LLM, log: list[str] | None = None) -> list[Record]:
    """5 tables per call. A batch whose output fails to parse (usually cut off at the output-token cap on big tables)
    is retried one table at a time; a table that still fails is logged and skipped, not the whole paper."""
    tables, out, log = relevant_tables(b, doc), {}, ([] if log is None else log)
    by_label = {t.label: t.id for t in doc.tables if t.label}

    def call(batch: list[Table]) -> list:
        user = f"{prompts.card(b)}\n\nPAPER: {paper.title}\n\n" + "\n\n".join(render(t) for t in batch)
        return extractor(prompts.EXTRACT, user, Claims).claims

    claims = []
    for i in range(0, len(tables), 5):
        batch = tables[i : i + 5]
        try:
            claims += call(batch)
            continue
        except ValidationError:
            pass
        for t in batch:  # retry one table at a time (a lone table's retry is a fresh sample, worth one more try)
            try:
                claims += call([t])
            except ValidationError as e:
                log.append(f"extract {paper.paper_id} {t.id}: skipped, output did not parse ({str(e).splitlines()[0]})")
    for c in claims:
        c.table_id = by_label.get(c.table_id, c.table_id)  # LLMs sometimes cite the \label instead of the id
        cid = f"{paper.paper_id}#{c.table_id}.r{c.row}.c{c.col}"
        out.setdefault(cid, Record(claim_id=cid, paper_id=paper.paper_id, paper_title=paper.title,
                                   paper_date=paper.date, claim=c))
    return list(out.values())


# ── 3. deterministic checks + canonical ranking key ──


def named_outside_related_work(b: Benchmark, doc: Doc) -> bool:
    return any(not any(a <= m.start() < e for a, e in doc.related_spans) for m in names_re(b.names).finditer(doc.source))


def matches(claimed: str, actual: str) -> bool:
    return norm(claimed) in norm(actual) if norm(actual) else not norm(claimed)


OVERALL = Term(name="overall", aliases=["average", "avg", "all", "total"])
# the split vocabulary of a benchmark whose registry lists none, so a stated "Test" meets the assumed "test" board
TEST = Term(name="test", aliases=["test set"])


def canon(value: str | None, vocab: list[Term]) -> str | None:
    """The registry name for a paper's spelling (unknown spellings pass through); None defaults to a lone entry."""
    if value is None:
        return vocab[0].name if len(vocab) == 1 else None
    return next((t.name for t in vocab if norm_label(value) in map(norm_label, t.spellings)), value)


def ranking_key(b: Benchmark, version, split, subset, metric, backbone, agent_type, method=None) -> dict[str, str | None]:
    """Claims are comparable only under the same key. A model evaluated directly (method "GPT-4o", backbone "GPT-4o")
    has no separate backbone, so it lands on the shared board instead of one of its own."""
    m = b.metric(metric)
    if backbone and method and method_key(backbone) == method_key(method):
        backbone = None
    split = canon(split, b.splits) if b.splits else canon(split, [TEST]) if split else None
    return {"version": canon(version, b.versions), "split": split,
            # no subset named = the whole benchmark (overall), as for registry baselines
            "subset": canon(subset or OVERALL.name, b.subset_terms + [OVERALL]), "metric": m.name if m else metric,
            "backbone": backbone.casefold() if backbone else None, "agent_type": agent_type}


def check(b: Benchmark, doc: Doc, records: list[Record]) -> None:
    tables = {t.id: t for t in doc.tables}
    named = named_outside_related_work(b, doc)
    for r in records:
        c, fails = r.claim, []
        t = tables.get(c.table_id)
        if t is None or not (0 <= c.row < len(t.rows)) or not (0 <= c.col < len(t.rows[c.row])):
            fails.append("cell_missing")
        else:
            r.excerpt = t.raw_rows[c.row]
            if number(t.rows[c.row][c.col]) != c.score:
                fails.append("score_mismatch")
            if not matches(c.row_label, " ".join(t.rows[c.row][: c.col])):
                fails.append("row_label_mismatch")
            if not matches(c.column_header, t.col_header(c.col)):
                fails.append("column_header_mismatch")
        if not named:
            fails.append("only_in_related_work")
        metric = b.metric(c.metric)
        if metric is None:
            fails.append("unofficial_metric")
        r.key = ranking_key(b, c.version, c.split, c.subset or "overall", c.metric, c.backbone, c.agent_type.value,
                            c.method)  # no subset named = the whole benchmark, as for registry baselines
        r.failed_checks = fails
        r.status = Status.FAILED_CHECKS if fails else Status.PENDING


# ── 4. verify (blind, adversarial, different model family) and 5. provenance ──


def evidence(doc: Doc, t: Table) -> str:
    ref = re.compile(r"\\(?:auto|c)?ref\{" + re.escape(t.label) + r"\}") if t.label else None
    paras = [clean(p)[:2000] for p in doc.paragraphs if ref and ref.search(p)][:6]
    return render(t) + "\n\nParagraphs that reference this table:\n" + ("\n\n".join(paras) or "(none)")


def claim_line(r: Record) -> str:
    c = r.claim
    return (f"- claim_id: {r.claim_id} | method={c.method} | backbone={c.backbone} | agent_type={c.agent_type.value} | "
            f"setting={c.setting} | version={c.version} | split={c.split} | subset={c.subset} | metric={c.metric} | "
            f"score={c.score} | cell={c.table_id}.r{c.row}.c{c.col}")


def by_table(records: list[Record], *statuses: Status) -> dict[str, list[Record]]:
    groups = defaultdict(list)
    for r in records:
        if r.status in statuses:
            groups[r.claim.table_id].append(r)
    return groups


def verify(b: Benchmark, doc: Doc, records: list[Record], verifier: LLM) -> None:
    tables = {t.id: t for t in doc.tables}
    for tid, rs in by_table(records, Status.PENDING).items():
        user = (f"{prompts.card(b)}{prompts.single_metric_note(b)}\n\nEVIDENCE\n{evidence(doc, tables[tid])}\n\n"
                f"CLAIMS\n" + "\n".join(map(claim_line, rs)))
        verdicts = {v.claim_id: v for v in verifier(prompts.VERIFY, user, Verdicts).verdicts}
        for r in rs:
            r.verdict = v = verdicts.get(r.claim_id)
            errors = set(v.errors) - {ErrorType.INSUFFICIENT_EVIDENCE} if v else set()
            if errors:
                r.status = Status.REFUTED
            elif v and v.supported and not v.errors:
                r.status = Status.ACCEPTED
            else:
                r.status = Status.NEEDS_REVIEW


def provenance(b: Benchmark, paper: Paper, doc: Doc, records: list[Record], judge: LLM) -> None:
    tables = {t.id: t for t in doc.tables}
    # needs_review claims are ranked too (flagged), so they need provenance to keep copied numbers off the boards
    for tid, rs in by_table(records, Status.ACCEPTED, Status.NEEDS_REVIEW).items():
        user = (f"{prompts.card(b)}\n\nPAPER: {paper.title}\n\n"
                f"{evidence(doc, tables[tid])}\n\nCLAIMS\n" + "\n".join(map(claim_line, rs)))
        origins = {p.claim_id: p.origin for p in judge(prompts.PROVENANCE, user, Provenances).items}
        for r in rs:
            r.origin = origins.get(r.claim_id, Origin.UNKNOWN)


# ── 6. rank: registry baselines + accepted and needs_review non-copied rows, one board per comparability key ──
# Human review happens only here: needs_review rows are shown on the board with needs_review=true and the
# verifier's reason, for someone to confirm or reject. failed_checks and refuted claims are not ranked.

KEY = ("version", "split", "subset", "metric", "backbone", "agent_type")


def method_key(name: str) -> str:
    """Identity of a method for best-per-method. Gentler than norm(): 'StepWise++' must not merge with 'StepWise'."""
    return re.sub(r"[\s_-]+", "", name.casefold())


def review_reason(r: Record) -> str | None:
    if r.status != Status.NEEDS_REVIEW:
        return None
    return f"verifier: {r.verdict.explanation}" if r.verdict else "verifier returned no verdict"


def fraction_tables_of(b: Benchmark, records: list[Record]) -> set[tuple[str, str]]:
    """(paper, table) pairs that print a percent metric as fractions (every claimed score <= 1, e.g. 0.873 for
    87.3%). Decided per table, not per cell, so one low score is never rescaled on its own."""
    scores = defaultdict(list)
    for r in records:
        m = b.metric(r.claim.metric)
        if m and m.percent:
            scores[(r.paper_id, r.claim.table_id)].append(r.claim.score)
    return {k for k, v in scores.items() if all(0 <= s <= 1 for s in v)}


def decimals(x: float) -> int:
    """Decimal places as printed (the extractor keeps the printed value): 47.1 -> 1, 0.5764 -> 4, 48 -> 0."""
    r = repr(float(x))
    return 0 if "e" in r else len(r.split(".")[1].rstrip("0"))


def has_overall(b: Benchmark) -> bool:
    """The benchmark has an overall score: its registry lists "overall" as a subset value, or its defining paper
    computes one (a baseline recorded with no subset). CulturalBench and FLEX do; CharXiv does not."""
    spellings = set(map(norm_label, OVERALL.spellings))
    return any(spellings & set(map(norm_label, t.spellings)) for t in b.subset_terms) or any(
        x.subset is None or norm_label(x.subset) in spellings for x in b.baselines)


def base_key(b: Benchmark, r: Record) -> tuple[dict | None, str | None]:
    """r.key as ranked -> (key, subset_source), or (None, None) when the claim cannot be ranked. A benchmark with no
    overall never gets an overall board: a claim keyed overall (a bare "CharXiv" number, or a paper's own average)
    goes to the registry's unqualified_subset, else it is not ranked. Done at rank time, not in check(), so
    `--rerank` applies registry changes to saved claims."""
    key = dict(r.key)
    if key.get("subset") == OVERALL.name and not has_overall(b):
        if not b.unqualified_subset:
            return None, None
        key["subset"] = b.unqualified_subset
        return key, "assumed"
    return key, "stated" if r.claim.subset else None


def infer_splits(b: Benchmark, records: list[Record]) -> dict[tuple[str, str], tuple[str, str]]:
    """(paper, table) -> (split, evidence) for tables whose claims name no split, read off re-run anchors.

    A table that also reports a model from the defining paper (re-run, or copied: both are evidence) on the same
    version/subset/metric pins the split when that score matches exactly one of the registry's per-split scores, to
    the printed precision. Every anchor in the table must agree; a mismatch (the authors' own re-run number) is
    no evidence either way. Deterministic, no LLM. Only for benchmarks with more than one split."""
    if len(b.splits) < 2:
        return {}
    base: dict[tuple, dict[str, float]] = defaultdict(dict)  # (version, subset, metric, method) -> {split: score}
    for x in b.baselines:
        if x.kind != BaselineKind.MODEL:
            continue
        k = ranking_key(b, x.version, x.split, x.subset or "overall", x.metric, x.backbone, x.agent_type.value,
                        x.method)
        if k["split"]:
            base[(k["version"], k["subset"], k["metric"], method_key(x.method))][k["split"]] = x.score
    anchors = [r for r in records if r.status in (Status.ACCEPTED, Status.NEEDS_REVIEW) and r.key.get("split") is None]
    fraction_tables = fraction_tables_of(b, anchors)
    votes: dict[tuple[str, str], set[str]] = defaultdict(set)
    why: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in anchors:
        k, _ = base_key(b, r)  # a bare "CharXiv" GPT-4o re-run anchors against the Reasoning baselines
        if k is None:
            continue
        scores = base.get((k.get("version"), k.get("subset"), k.get("metric"), method_key(r.claim.method)))
        if not scores:
            continue
        t = (r.paper_id, r.claim.table_id)
        scale = 100 if t in fraction_tables else 1
        tol = 0.5 * 10 ** -decimals(r.claim.score) * scale + 1e-9
        hits = [sp for sp, v in scores.items() if abs(v - r.claim.score * scale) <= tol]
        if len(hits) == 1:
            votes[t].add(hits[0])
            why[t].append(f"{r.claim.method} {k.get('subset')} {r.claim.score} = {hits[0]} {scores[hits[0]]}")
    return {t: (next(iter(v)), "; ".join(why[t])) for t, v in votes.items() if len(v) == 1}


def subset_info(b: Benchmark, subset: str | None) -> dict:
    """Where a board's subset sits in the registry: its dimension, the coarser value it breaks down, and whether the
    registry knows it at all (unknown spellings pass through canon(), e.g. a paper's own per-country breakdown)."""
    if subset is None or subset == OVERALL.name:
        return {"subset_group": None, "subset_parent": None, "registry_subset": True}
    for g in b.subsets:
        for t in g.values:
            if t.name == subset:
                return {"subset_group": g.name or None, "subset_parent": t.parent, "registry_subset": True}
    return {"subset_group": None, "subset_parent": None, "registry_subset": False}


def rank(b: Benchmark, records: list[Record]) -> list[dict]:
    """Registry baselines (the benchmark's own paper, trusted as recorded) + accepted and needs_review (flagged)
    non-copied claims. Human/random/heuristic baselines are not ranked: each board lists the ones that share its
    (version, split, subset, metric) under `references`, whatever the board's backbone and agent_type."""
    entries, refs = [], defaultdict(list)
    for i, x in enumerate(b.baselines):
        key = ranking_key(b, x.version, x.split, x.subset or "overall", x.metric, x.backbone, x.agent_type.value,
                          x.method)
        split_source = "stated" if key["split"] else None
        if key["split"] is None and b.assumed_split:  # same default as citing papers, so both share a board
            key["split"], split_source = b.assumed_split, "assumed"
        row = {"method": x.method, "score": x.score, "paper_id": b.defining_paper_id, "paper_title": b.title or b.name,
               "paper_date": b.date, "claim_id": f"registry:{b.id}#{i}", "origin": "registry", "excerpt": "",
               "needs_review": False, "review_reason": None, "source": x.source, "split_source": split_source}
        if x.kind == BaselineKind.MODEL:
            entries.append((key, row))
        else:
            refs[tuple(key[k] for k in KEY[:4])].append({**row, "kind": x.kind.value})
    ranked = [r for r in records if r.status in (Status.ACCEPTED, Status.NEEDS_REVIEW) and r.origin != Origin.COPIED]
    fraction_tables = fraction_tables_of(b, ranked)
    inferred = infer_splits(b, records)
    for r in ranked:
        t = (r.paper_id, r.claim.table_id)
        scale = 100 if t in fraction_tables else 1
        # split_source: stated by the paper | the registry's only split | inferred from anchors | assumed (test)
        (key, subset_source), split_evidence = base_key(b, r), None
        if key is None:  # keyed overall on a benchmark with no overall and no unqualified_subset
            continue
        if key.get("split") is not None:
            split_source = "stated" if r.claim.split else "only_split"
        elif t in inferred:
            (key["split"], split_evidence), split_source = inferred[t], "inferred"
        elif b.assumed_split:  # unstated means test, unless the registry sets another default_split
            key["split"], split_source = b.assumed_split, "assumed"
        else:
            split_source = None
        entries.append((key, {"method": r.claim.method, "score": round(r.claim.score * scale, 6),
                                "reported_score": r.claim.score, "paper_id": r.paper_id, "paper_title": r.paper_title,
                                "paper_date": r.paper_date, "claim_id": r.claim_id,
                                "origin": r.origin and r.origin.value, "excerpt": r.excerpt,
                                "needs_review": r.status == Status.NEEDS_REVIEW, "review_reason": review_reason(r),
                                "split_source": split_source, "split_evidence": split_evidence,
                                "subset_source": subset_source}))
    groups = defaultdict(list)
    for key, row in entries:
        groups[tuple(key.get(k) for k in KEY)].append(row)
    for ref_key in set(refs) - {k[:4] for k in groups}:  # no ranked rows yet: keep the references visible
        groups[(*ref_key, None, None)] = []
    boards = []
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        metric = b.metric(key[3])
        hib = metric.higher_is_better if metric else True
        best: dict[str, dict] = {}  # best score per method
        for row in sorted(rows, key=lambda x: (-x["score"] if hib else x["score"], x["paper_date"] or "")):
            best.setdefault(method_key(row["method"]), row)
        rows = list(best.values())
        boards.append({"key": dict(zip(KEY, key)), **subset_info(b, key[2]), "higher_is_better": hib,
                       "n_needs_review": sum(x["needs_review"] for x in rows), "rows": rows,
                       "references": refs.get(key[:4], [])})
    return boards
