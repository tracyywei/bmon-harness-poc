from __future__ import annotations

import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Callable

import httpx
from pydantic import ValidationError

from bmon import metrics, models, net, prompts
from bmon.latex import arxiv_wait, clean, names_re, render, row_blocks
from bmon.llm import LLM, stage
from bmon.schemas import (BackboneSource, BaselineKind, Benchmark, ClaimRows, Doc, ErrorType, MethodInfos, Origin, Paper,
                          Protocol, Provenances, Record, Status, Table, Term, Triage, TriageBatch, Verdict, Verdicts,
                          WebHits, norm, norm_label)
from bmon.structure import aggregate_of, cell_score, cell_values, column_scope, setting_facets, vocab_named


S2 = "https://api.semanticscholar.org/graph/v1"


def s2_get(url: str, params: dict) -> dict:
    headers = {"x-api-key": k} if (k := os.environ.get("S2_API_KEY")) else {}
    return net.get(url, attempts=6, wait=2, params=params, headers=headers, timeout=60).raise_for_status().json()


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
    return [p for p in merge(papers) if p.paper_id not in exclude | {b.defining_paper_id}]


WEB_QUERIES = ["papers that report results on the {name} benchmark",
               "new models evaluated on {name}: results tables",
               "{name} benchmark scores state of the art"]
ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_URL = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)|huggingface\.co/papers|alphaxiv\.org(?:/abs)?)/(\d{4}\.\d{4,5})")


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def arxiv_entries(params: dict) -> list[Paper]:
    arxiv_wait()
    feed = ET.fromstring(net.get(ARXIV_API, params=params, timeout=120).raise_for_status().content)
    out = []
    for e in feed.findall("a:entry", ATOM):
        aid = re.sub(r"v\d+$", "", e.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1])
        if re.fullmatch(r"\d{4}\.\d{4,5}", aid):
            out.append(Paper(paper_id=f"arxiv:{aid}", arxiv_id=aid, title=" ".join(e.findtext("a:title", "", ATOM).split()),
                             abstract=" ".join(e.findtext("a:summary", "", ATOM).split()) or None,
                             date=e.findtext("a:published", "", ATOM)[:10] or None))
    return out


def resolve_arxiv(hits: list) -> list[Paper]:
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
            with stage("discover.web"):
                hits += search(prompts.WEB_SEARCH, user, WebHits).papers
        except Exception as e:
            metrics.count("discover", "web_query_errors")
            print(f"web discover {b.id}: query {q!r} failed: {type(e).__name__}: {e}", file=sys.stderr)
    metrics.count("discover", "web_queries", len(queries))
    metrics.count("discover", "web_hits", len(hits))
    try:
        papers = resolve_arxiv(hits)
    except (httpx.HTTPError, ET.ParseError) as e:
        print(f"web discover {b.id}: arXiv lookup failed, no web papers: {type(e).__name__}: {e}", file=sys.stderr)
        return []
    out = [p for p in merge(papers) if p.paper_id not in exclude | {b.defining_paper_id}]
    metrics.count("discover", "web_papers", len(out))
    return out


def pinned(found: list[Paper], ids: list[str]) -> list[Paper]:
    keep = {p.paper_id: p for p in found if p.paper_id in set(ids)}
    lost = [i.removeprefix("arxiv:") for i in ids if i not in keep and i.startswith("arxiv:")]
    for k in range(0, len(lost), 100):
        keep |= {p.paper_id: p for p in arxiv_entries({"id_list": ",".join(lost[k : k + 100]), "max_results": 100})}
    if missing := [i for i in ids if i not in keep]:
        print(f"pinned papers not found: {', '.join(missing)}", file=sys.stderr)
    return [keep[i] for i in ids if i in keep]


def merge(*lists: list[Paper]) -> list[Paper]:
    out: dict[str, Paper] = {}
    for ps in lists:
        for p in ps:
            out.setdefault(p.paper_id, p)
    return list(out.values())


def triage_batch(b: Benchmark, batch: list[Paper], judge: LLM) -> dict[int, Triage]:
    user = prompts.card(b) + "\n\n" + "\n\n".join(
        f"[{j}] {p.title} ({p.date})\nAbstract: {(p.abstract or '')[:1500]}\n"
        f"Citation contexts: {' | '.join(p.contexts[:5]) or '-'}" for j, p in enumerate(batch))
    return {d.index: d for d in judge(prompts.TRIAGE, user, TriageBatch).decisions}


def select(b: Benchmark, papers: list[Paper], judge: LLM, fetch: Callable[[Paper], Doc],
           max_papers: int, triage: bool = False) -> tuple[list[Paper], dict[str, Doc], list[str], list[str]]:
    kept, docs, seen, processed = [], {}, [], 0
    cands = sorted((p for p in papers if p.arxiv_id), key=lambda p: p.date or "", reverse=True)
    log = [f"select: skipped {sum(not p.arxiv_id for p in papers)} papers without arXiv id (no LaTeX)"]
    n = lambda name, k=1: metrics.count("select", name, k)  # noqa: E731
    n("candidates", len(papers))
    n("no_arxiv_id", len(papers) - len(cands))
    for i in range(0, len(cands), 10):
        if len(kept) >= max_papers:
            break
        batch = cands[i : i + 10]
        with stage("select.triage"):
            decisions = triage_batch(b, batch, judge) if triage else {}
        for j, p in enumerate(batch):
            if len(kept) >= max_papers:
                break
            seen.append(p.paper_id)
            processed += 1
            n("processed")
            if (d := decisions.get(j)) is not None and not d.keep:
                log.append(f"triage: drop {p.paper_id} ({d.reason})")
                n("triage_dropped")
                continue
            try:
                doc = fetch(p)
            except Exception as e:
                log.append(f"fetch {p.paper_id}: {type(e).__name__}: {e}")
                n("fetch_errors")
                if isinstance(e, httpx.HTTPError):
                    seen.pop()
                    n("fetch_retry_later")
                continue
            n("tables_parsed", len(doc.tables))
            if not (rel := relevant_tables(b, doc)):
                log.append(f"select: drop {p.paper_id} (no table mentions {b.name})")
                n("no_relevant_table")
                continue
            n("kept")
            n("relevant_tables", len(rel))
            kept.append(p)
            docs[p.paper_id] = doc
    n("not_reached", len(cands) - processed)
    log.append(f"select: kept {len(kept)}: {', '.join(p.paper_id for p in kept)}")
    return kept, docs, seen, log


def relevant_tables(b: Benchmark, doc: Doc) -> list[Table]:
    rx = names_re(b.names)
    refd = {lab for para in doc.paragraphs if rx.search(para) for lab in re.findall(r"\\(?:auto|c)?ref\{([^}]*)\}", para)}
    named = [t for t in doc.tables if rx.search(t.text())]
    via_ref = [t for t in doc.tables if t.label in refd and t not in named]
    heads = {h for t in via_ref if (h := header_row(t)) and any(abbreviates(b, x) for x in h)}
    return [t for t in doc.tables if t in named or t in via_ref or header_row(t) in heads]


def header_row(t: Table) -> tuple[str, ...] | None:
    h = tuple(t.col_header(j) for j in range(max(map(len, t.rows), default=0)))
    return h if sum(bool(x.strip()) for x in h) >= 3 else None


def abbreviates(b: Benchmark, header: str) -> bool:
    words = re.findall(r"[A-Za-z][\w-]*", header.lower())
    return any(len(os.path.commonprefix([w, n.lower()])) >= 5 for w in words for n in b.names)


def section_text(doc: Doc, title: re.Pattern, limit: int) -> str:
    out, n = [], 0
    for start, end, t in doc.sections:
        if title.search(t) and n < limit:
            out.append(f"## {t}\n{clean(doc.source[start:end])[: limit - n]}")
            n += len(out[-1])
    return "\n\n".join(out)


INTRO = re.compile(r"intro", re.I)


def paper_context(paper: Paper, doc: Doc) -> str:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", doc.source, re.S)
    abstract = clean(m.group(1)) if m else (paper.abstract or "")
    intro = section_text(doc, INTRO, 3000) or (section_text(doc, re.compile(""), 3000) if doc.sections else "")
    return (f"PAPER CONTEXT (for resolving method names only; extract numbers from the tables below)\n"
            f"Abstract: {abstract[:2000] or '-'}\n{intro}").strip()


NOT_SCORE_HEADER = re.compile(r"Δ|\bdelta\b|\bgain\b|\bstd\b(?!\.?\s*acc)|\brank\b|#|\bcount\b|\blatency\b|\bcost\b|"
                              r"\btokens?\b|(?<![\w-])ms(?![\w-])|per step|\bGB\b|\bmemory\b|throughput|\bspeed\b|"
                              r"\bsec(?:s|onds)?\b", re.I)
NOT_SCORE_CAPTION = re.compile(r"latency|peak memory|memory usage|memory \(|throughput|tokens per|per token|tokens/s|"
                               r"first token|correct answers out of|\bcounts?\b|\bminus\b|seconds|wall-clock", re.I)


def benchmark_cells(b: Benchmark, t: Table) -> list[tuple[int, int, int]]:
    if NOT_SCORE_CAPTION.search(t.caption):
        return []
    rx, out = names_re(b.names), []
    for i, row in enumerate(t.rows):
        first = next((j for j, c in enumerate(row) if cell_values(c)), len(row))
        row_named = bool(rx.search(" ".join(row[:first])))
        for j in range(first, len(row)):
            header = t.col_header(j)
            if NOT_SCORE_HEADER.search(header) or not (row_named or rx.search(header)):
                continue
            out += [(i, j, k) for k, v in enumerate(cell_values(row[j]) or []) if v is not None and v >= 0]
    return out


def cell_id(c) -> str:
    return f"{c.table_id}.r{c.row}.c{c.col}" + (f".p{c.part}" if c.part else "")


def extract(b: Benchmark, paper: Paper, doc: Doc, extractor: LLM, log: list[str]) -> list[Record]:
    tables, out = relevant_tables(b, doc), {}
    by_label = {t.label: t.id for t in doc.tables if t.label}
    by_id = {t.id: t for t in doc.tables}
    context = paper_context(paper, doc)

    def call(batch: list[Table], missing: str = "", rows: range | None = None, step: str = "extract") -> list:
        user = (f"{prompts.card(b)}{prompts.extract_defaults(b)}\n\nPAPER: {paper.title}\n{context}\n\n"
                + "\n\n".join(render(t, rows) for t in batch))
        metrics.count("extract", f"calls.{step}")
        with stage(step):
            if missing:
                return extractor(prompts.EXTRACT + prompts.EXTRACT_MISSING, f"{user}\n\nMISSING CELLS\n{missing}",
                                 ClaimRows).claims()
            return extractor(prompts.EXTRACT, user, ClaimRows).claims()

    def fix_table_id(cs: list) -> list:
        for c in cs:
            c.table_id = by_label.get(c.table_id, c.table_id)
            t = by_id.get(c.table_id)
            c.column_header = t.col_header(c.col) if t is not None and c.col >= 0 else ""
        return cs

    def by_rows(t: Table, rows: range, depth: int = 0) -> list:
        try:
            return fix_table_id(call([t], rows=rows if depth else None, step="extract.retry"))
        except Exception as e:  # noqa: BLE001
            if not isinstance(e, ValidationError):
                log.append(f"extract {paper.paper_id} {t.id}: skipped, {type(e).__name__}: {e}")
                metrics.count("extract", "tables_skipped")
                return []
            if depth == 3 or len(rows) < 2:
                where = f" r{rows.start}-r{rows.stop - 1}" if depth else ""
                log.append(f"extract {paper.paper_id} {t.id}{where}: skipped, output did not parse "
                           f"({str(e).splitlines()[0]})")
                metrics.count("extract", "row_slices_skipped" if depth else "tables_skipped")
                return []
        metrics.count("extract", "row_splits")
        mid = rows.start + len(rows) // 2
        return by_rows(t, range(rows.start, mid), depth + 1) + by_rows(t, range(mid, rows.stop), depth + 1)

    metrics.count("extract", "papers")
    metrics.count("extract", "tables", len(tables))
    claims = []
    for i in range(0, len(tables), 5):
        batch = tables[i : i + 5]
        try:
            claims += fix_table_id(call(batch))
            continue
        except Exception:  # noqa: BLE001
            metrics.count("extract", "batch_fallbacks")
        for t in batch:
            claims += by_rows(t, range(len(t.rows)))
    metrics.count("extract", "first_pass_claims", len(claims))
    bad = [c for c in claims if method_is_benchmark(b, c.method)]
    if bad:
        claims = [c for c in claims if not method_is_benchmark(b, c.method)]
        metrics.count("extract", "method_is_benchmark_dropped", len(bad))
        log.append(f"extract {paper.paper_id}: dropped {len(bad)} claims whose method is the benchmark's name "
                   f"({', '.join(sorted({c.table_id for c in bad}))}), re-asked in the coverage pass")

    claimed = {(c.table_id, c.row, c.col, c.part) for c in claims}
    for t in tables:
        missing = [(i, j, k) for i, j, k in benchmark_cells(b, t) if (t.id, i, j, k) not in claimed]
        if not missing:
            continue
        if len(missing) > 300:
            log.append(f"extract {paper.paper_id} {t.id}: coverage pass lists the first 300 of {len(missing)} cells")
            missing = missing[:300]
        cells = ", ".join(f"r{i}.c{j}" + (f" part {k} of '{t.rows[i][j]}'" if len(cell_values(t.rows[i][j])) > 1
                                          else f"={t.rows[i][j]}") for i, j, k in missing)
        if any(benchmark_row(b, t, i, j) for i, j, _ in missing):
            cells += ("\nSome of these cells sit in a row that names the benchmark: in that row the benchmark is the "
                      "row, and each cell's method is its column's system (see the benchmarks-as-rows rule).")
        wanted = {(t.id, i, j, k) for i, j, k in missing}
        metrics.count("extract", "coverage_tables")
        metrics.count("extract", "coverage_cells_asked", len(missing))
        try:
            got = [c for c in fix_table_id(call([t], f"{t.id}: {cells}", step="extract.coverage"))
                   if (c.table_id, c.row, c.col, c.part) in wanted]
        except Exception as e:  # noqa: BLE001
            log.append(f"extract {paper.paper_id} {t.id}: coverage pass failed ({type(e).__name__}: "
                       f"{str(e).splitlines()[0] if str(e) else ''})")
            metrics.count("extract", "coverage_failures")
            continue
        claims += got
        metrics.count("extract", "coverage_recovered", len(got))
        log.append(f"extract {paper.paper_id} {t.id}: coverage pass asked about {len(missing)} cells, recovered {len(got)}")

    for c in claims:
        cid = f"{paper.paper_id}#{cell_id(c)}"
        out.setdefault(cid, Record(claim_id=cid, paper_id=paper.paper_id, paper_title=paper.title,
                                   paper_date=paper.date, claim=c.model_copy()))
    metrics.count("extract", "claims", len(out))
    metrics.count("extract", "duplicate_claims", len(claims) - len(out))
    return list(out.values())


SETUP = re.compile(r"experiment|setup|set-up|implementation|training|details|baseline|evaluation|model", re.I)
BIBLIOGRAPHY = re.compile(r"\\begin\{thebibliography\}.*?(?:\\end\{thebibliography\}|$)", re.S)


def method_groups(records: list[Record]) -> list[tuple[tuple[str, str, int], list[Record]]]:
    groups: dict[tuple[str, str, int], list[Record]] = {}
    for r in records:
        groups.setdefault((r.claim.method, r.claim.table_id, r.claim.row), []).append(r)
    return list(groups.items())


def method_line(i: int, key: tuple[str, str, int], rs: list[Record], block: str = "") -> str:
    return (f"[{i}] method={key[0]!r} | table={key[1]} | row=r{key[2]} | row_label={rs[0].claim.row_label!r} | "
            f"extractor_backbone={rs[0].claim.backbone!r}" + (f" | row_block={block!r}" if block else ""))


def block_paths(doc: Doc) -> dict[str, list[str]]:
    return {t.id: row_blocks(t)[0] for t in doc.tables}


def block_of(paths: dict[str, list[str]], table_id: str, row: int) -> str:
    p = paths.get(table_id) or []
    return p[row] if 0 <= row < len(p) else ""


def identify(b: Benchmark, paper: Paper, doc: Doc, records: list[Record], identifier: LLM, log: list[str]) -> None:
    groups = method_groups(records)
    if not groups:
        return
    n = lambda name, k=1: metrics.count("identify", name, k)  # noqa: E731
    n("papers")
    n("methods", len(groups))
    tables = {t.id: t for t in doc.tables}
    paths = block_paths(doc)
    line = lambda i: method_line(i, *groups[i], block=block_of(paths, groups[i][0][1], groups[i][0][2]))  # noqa: E731
    shown = "\n\n".join(render(tables[tid])[:6000] for tid in dict.fromkeys(k[1] for k, _ in groups) if tid in tables)
    head = f"{prompts.card(b)}\n\nPAPER: {paper.title}\n{paper_context(paper, doc)}\n\n"
    infos: dict[int, object] = {}
    setup = section_text(doc, SETUP, 30000) or "(no setup section found)"
    for k in range(0, len(groups), 40):
        lines = "\n".join(line(i) for i in range(k, min(k + 40, len(groups))))
        user = f"{head}SETUP SECTIONS\n{setup}\n\nTABLES\n{shown}\n\nMETHODS\n{lines}"
        n("calls.identify")
        try:
            with stage("identify"):
                got = identifier(prompts.IDENTIFY, user, MethodInfos).methods
            infos |= {m.index: m for m in got if k <= m.index < k + 40}
        except Exception as e:  # noqa: BLE001
            n("batch_failures")
            log.append(f"identify {paper.paper_id} methods {k}-{min(k + 40, len(groups)) - 1}: {type(e).__name__}: {e}")

    todo = [i for i, m in infos.items() if m.is_paper_method and (m.backbone is None or m.source == BackboneSource.NONE)]
    if todo:
        full = clean(BIBLIOGRAPHY.sub(" ", doc.source))[:150000]
        lines = "\n".join(map(line, todo))
        user = f"{head}FULL PAPER\n{full}\n\nMETHODS\n{lines}"
        n("calls.identify.full_paper")
        n("full_paper_methods", len(todo))
        try:
            with stage("identify.full_paper"):
                got = identifier(prompts.IDENTIFY + prompts.IDENTIFY_FULL, user, MethodInfos).methods
            infos |= {m.index: m for m in got if m.index in todo}
            n("full_paper_resolved", sum(1 for m in got if m.index in todo and m.backbone
                                         and m.source != BackboneSource.NONE))
        except Exception as e:  # noqa: BLE001
            n("full_paper_failures")
            log.append(f"identify {paper.paper_id}: full-paper pass failed, {type(e).__name__}: {e}")

    blank = 0
    for i, (_, rs) in enumerate(groups):
        m = infos.get(i)
        for r in rs:
            r.method_as_extracted = r.claim.method
            if m is None:
                r.claim.backbone, r.backbone_source, r.backbone_evidence = None, None, None
                continue
            known = m.source != BackboneSource.NONE and bool(m.backbone and m.backbone.strip())
            r.claim.backbone = m.backbone.strip() if known else None
            r.claim.method = compose_method(m.name.strip() or r.claim.method, r.claim.backbone, m.applied_to_backbone)
            r.backbone_source, r.backbone_evidence = (m.source if known else BackboneSource.NONE), (m.evidence or None)
        blank += m is None
        if m is not None:
            n("renamed", rs[0].claim.method != groups[i][0][0])
            n("composed_with_backbone", rs[0].claim.method != (m.name.strip() or groups[i][0][0]))
            n(f"backbone_source.{m.source.value if m.source != BackboneSource.NONE and m.backbone else 'none'}")
    n("no_answer", blank)
    if blank:
        log.append(f"identify {paper.paper_id}: no answer for {blank} of {len(groups)} methods, backbone left blank")


def names_model(name: str, model: str) -> bool:
    return models.same_model(name, model) or models.model_key(model) in models.model_key(name)


def compose_method(name: str, backbone: str | None, applied: bool) -> str:
    if not (applied and backbone) or names_model(name, backbone) or generic_method(name):
        return name
    return f"{backbone} + {name}"


def method_core(method: str, backbone: str | None) -> str:
    head, sep, tail = method.partition(" + ")
    return tail if sep and backbone and tail.strip() and models.same_model(head, backbone) else method


def named_outside_related_work(b: Benchmark, doc: Doc) -> bool:
    return any(not any(a <= m.start() < e for a, e in doc.related_spans) for m in names_re(b.names).finditer(doc.source))


def matches(claimed: str, actual: str) -> bool:
    return norm(claimed) in norm(actual) if norm(actual) else not norm(claimed)


OVERALL = Term(name="overall", aliases=["average", "avg", "all", "total"])
TEST = Term(name="test", aliases=["test set"])


def canon(value: str | None, vocab: list[Term]) -> str | None:
    if value is None:
        return vocab[0].name if len(vocab) == 1 else None
    return next((t.name for t in vocab if norm_label(value) in map(norm_label, t.spellings)), value)


def ranking_key(b: Benchmark, version, split, subset, metric, backbone, agent_type, method=None,
                protocol: Protocol | None = None, names: dict[str, str] | None = None) -> dict[str, str | None]:
    m = b.metric(metric)
    if backbone and method and (method_key(backbone) == method_key(method) or models.same_model(backbone, method, b.models)):
        backbone = None
    split = canon(split, b.splits) if b.splits else canon(split, [TEST]) if split else None
    return {"version": canon(version, b.versions), "split": split,
            "subset": canon(subset or OVERALL.name, b.subset_terms + [OVERALL]), "metric": m.name if m else metric,
            "protocol": protocol.label if protocol else None,
            "backbone": models.canonical(backbone, b.models, names) if backbone and backbone.strip() else None,
            "agent_type": agent_type}


GENERIC_METHOD = re.compile(r"(?:ours?|our (?:method|model|approach)|(?:the )?proposed(?: method| model)?|base(?: model)?|"
                            r"baseline|vanilla|default|full(?: model| method)?|model|method|start)", re.I)


def generic_method(name: str) -> bool:
    return bool(GENERIC_METHOD.fullmatch(re.sub(r"\([^)]*\)", " ", name).strip(" -:*†‡")))


def method_is_benchmark(b: Benchmark, name: str | None) -> bool:
    rx = names_re(b.names)
    if not name or not rx.search(name):
        return False
    rest = rx.sub(" ", re.sub(r"\([^)]*\)", " ", name))
    for t in b.subset_terms + b.splits + b.versions + [OVERALL]:
        rest = re.sub(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, t.spellings)) + r")(?![A-Za-z0-9])", " ", rest,
                      flags=re.I)
    return not re.sub(r"[^A-Za-z0-9]", "", rest)


def benchmark_row(b: Benchmark, t: Table, row: int, col: int) -> bool:
    return bool(names_re(b.names).search(" ".join(t.rows[row][:col])))


def subset_root(terms: list[Term], name: str) -> str:
    parent, seen = {x.name: x.parent for x in terms}, set()
    while parent.get(name) and name not in seen:
        seen.add(name)
        name = parent[name]
    return name


def mixes(t: Table, cols: list[int], terms: list[Term]) -> bool:
    return len({subset_root(terms, x) for j in cols for x in vocab_named(t.col_header(j), terms)}) >= 2


def unqualified_dimension(b: Benchmark) -> list[Term]:
    group = next((g for g in b.subsets if any(v.name == b.unqualified_subset for v in g.values)), None)
    if group is None:
        return []
    roots = {v.name for v in group.values}
    return [x for x in b.subset_terms if subset_root(b.subset_terms, x.name) in roots]


def paper_versions(b: Benchmark, doc: Doc) -> dict[str, str]:
    rx, text = names_re(b.names), BIBLIOGRAPHY.sub(" ", doc.source)
    out = {}
    for t in b.versions:
        own = [s for s in t.spellings if rx.search(s)]
        if own and (m := re.search(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, own)) + r")(?![A-Za-z0-9])", text)):
            out[t.name] = " ".join(clean(text[max(0, m.start() - 150):m.end() + 150]).split())
    return out


def infer_version(b: Benchmark, t: Table | None, c, in_paper: dict[str, str]) -> tuple[str, str] | None:
    if c.version or len(b.versions) < 2:
        return None
    if t is not None and 0 <= c.row < len(t.rows) and 0 <= c.col < len(t.rows[c.row]):
        row = t.rows[c.row]
        label = row[:min(c.col, next((j for j, x in enumerate(row) if cell_values(x)), len(row)))]
        where = f"{t.col_header(c.col)} | {' '.join(label)}"
        if len(here := vocab_named(where, b.versions)) == 1:
            return here[0], f"column header / row label '{where.strip(' |')}'"
    if len(in_paper) == 1:
        [(v, quote)] = in_paper.items()
        return v, f'the paper names only the {v} version: "{quote}"'
    return None


def check(b: Benchmark, doc: Doc, records: list[Record]) -> None:
    tables = {t.id: t for t in doc.tables}
    paths = block_paths(doc)
    named = named_outside_related_work(b, doc)
    overall = has_overall(b)
    in_paper = paper_versions(b, doc) if len(b.versions) >= 2 else {}
    n = lambda name, k=1: metrics.count("check", name, k)  # noqa: E731
    for r in records:
        c, fails, flags = r.claim, [], []
        t = tables.get(c.table_id)
        r.row_block = block_of(paths, c.table_id, c.row)
        r.aggregate_of = []
        if t is None or not (0 <= c.row < len(t.rows)) or not (0 <= c.col < len(t.rows[c.row])):
            fails.append("cell_missing")
        else:
            r.excerpt = t.raw_rows[c.row]
            if cell_score(t.rows[c.row][c.col], c.part) != c.score:
                fails.append("score_mismatch")
            if not (matches(c.row_label, " ".join(t.rows[c.row][: c.col]))
                    or (benchmark_row(b, t, c.row, c.col) and matches(c.row_label, t.col_header(c.col)))):
                fails.append("row_label_mismatch")
            if c.part == 0:
                r.aggregate_of = aggregate_of(t, c.row, c.col, b) or []
            if not column_scope(b, t, c.row, c.col, r.row_block, r.aggregate_of):
                fails.append("column_not_benchmark")
            own = t.col_header(c.col)
            if (r.aggregate_of and len(b.splits) >= 2 and not vocab_named(own, b.splits)
                    and mixes(t, r.aggregate_of, b.splits)):
                fails.append("cross_split_average")
            keyed_overall = canon(c.subset or OVERALL.name, b.subset_terms + [OVERALL]) == OVERALL.name
            if (r.aggregate_of and not overall and keyed_overall and not vocab_named(own, b.subset_terms)
                    and mixes(t, r.aggregate_of, unqualified_dimension(b))):
                fails.append("average_of_subsets")
        if not named:
            fails.append("only_in_related_work")
        if b.metric(c.metric) is None:
            fails.append("unofficial_metric")
        if method_is_benchmark(b, c.method):
            fails.append("method_is_benchmark")
        if generic_method(c.method):
            flags.append("generic_method_name")
        if r.row_block and models.contradicts(c.backbone, r.row_block, c.row_label):
            flags.append("backbone_contradicts_row_block")
        if (v := infer_version(b, t, c, in_paper)) is not None:
            c.version, r.version_source = v
            n("version_inferred")
        r.key = ranking_key(b, c.version, c.split, c.subset, c.metric, c.backbone, c.agent_type.value, c.method,
                            c.protocol)
        r.failed_checks = fails
        r.review_flags = flags
        r.status = Status.FAILED_CHECKS if fails else Status.PENDING
        n("claims")
        n("passed", not fails)
        for f in fails + flags:
            n(f)
        n("aggregate_cells", bool(r.aggregate_of))
        n("in_row_block", bool(r.row_block))


def evidence(doc: Doc, t: Table) -> str:
    ref = re.compile(r"\\(?:auto|c)?ref\{" + re.escape(t.label) + r"\}") if t.label else None
    paras = [clean(p)[:2000] for p in doc.paragraphs if ref and ref.search(p)][:6]
    return render(t) + "\n\nParagraphs that reference this table:\n" + ("\n\n".join(paras) or "(none)")


def claim_line(r: Record) -> str:
    c = r.claim
    printed = f" | printed_as={r.method_as_extracted}" if r.method_as_extracted not in (None, c.method) else ""
    origin = (f" | backbone_from={r.backbone_source.value}: {r.backbone_evidence}"
              if c.backbone and r.backbone_source and r.backbone_evidence else "")
    protocol = (f" | protocol={c.protocol.label}: {c.protocol.note}" if c.protocol and not c.protocol.official else "")
    averages = f" | averages={','.join(f'c{j}' for j in r.aggregate_of)}" if r.aggregate_of else ""
    version = f" | version_from={r.version_source}" if r.version_source else ""
    return (f"- claim_id: {r.claim_id} | method={c.method} | backbone={c.backbone} | agent_type={c.agent_type.value} | "
            f"setting={c.setting} | version={c.version} | split={c.split} | subset={c.subset} | metric={c.metric} | "
            f"score={c.score} | cell={cell_id(c)}{printed}{origin}{protocol}{averages}{version}")


def by_table(records: list[Record], *statuses: Status) -> dict[str, list[Record]]:
    groups = defaultdict(list)
    for r in records:
        if r.status in statuses:
            groups[r.claim.table_id].append(r)
    return groups


IGNORED_ERRORS = {ErrorType.WRONG_SPLIT}
REVIEW_ERRORS = {ErrorType.INSUFFICIENT_EVIDENCE}


def verdict_status(v: Verdict | None) -> Status:
    errors = set(v.errors) if v else set()
    if errors - IGNORED_ERRORS - REVIEW_ERRORS:
        return Status.REFUTED
    if v and not errors - IGNORED_ERRORS and (v.supported or errors):
        return Status.ACCEPTED
    return Status.NEEDS_REVIEW


def verify(b: Benchmark, doc: Doc, records: list[Record], verifier: LLM, step: str = "verify",
           log: list[str] | None = None) -> None:
    tables = {t.id: t for t in doc.tables}
    n = lambda name, k=1: metrics.count("verify", name, k)  # noqa: E731
    for tid, rs in by_table(records, Status.PENDING).items():
        user = (f"{prompts.card(b)}{prompts.single_metric_note(b)}{prompts.defaults_note(b)}\n\n"
                f"EVIDENCE\n{evidence(doc, tables[tid])}\n\n"
                f"CLAIMS\n" + "\n".join(map(claim_line, rs)))
        n("calls")
        n("claims", len(rs))
        try:
            with stage(step):
                verdicts = {v.claim_id: v for v in verifier(prompts.VERIFY, user, Verdicts).verdicts}
        except Exception as e:  # noqa: BLE001
            n("call_failures")
            (log if log is not None else []).append(f"verify {rs[0].paper_id} {tid}: {type(e).__name__}: {e}")
            verdicts = {}
        n("missing_verdicts", sum(r.claim_id not in verdicts for r in rs))
        for r in rs:
            r.verdict = verdicts.get(r.claim_id)
            r.verify_skipped = False
            r.status = verdict_status(r.verdict)
            if r.status != Status.REFUTED and fix_protocol(b, r):
                n("protocol_fixed")
            if r.status == Status.ACCEPTED and r.review_flags:
                r.status = Status.NEEDS_REVIEW
            n(r.status.value)


def fix_protocol(b: Benchmark, r: Record) -> bool:
    fix = r.verdict.protocol_fix if r.verdict else None
    new = None if fix is None or fix.official else fix
    if fix is None or (new and new.model_dump()) == (r.claim.protocol and r.claim.protocol.model_dump()):
        return False
    if not r.protocol_fixed:
        r.protocol_as_extracted = r.claim.protocol
    r.claim.protocol, r.protocol_fixed = new, True
    r.key = claim_key(b, r)
    return True


def unverified_status(r: Record) -> Status:
    return Status.NEEDS_REVIEW if r.review_flags else Status.ACCEPTED


def skip_verify(records: list[Record]) -> None:
    for r in records:
        if r.status == Status.PENDING:
            r.verdict, r.verify_skipped, r.status = None, True, unverified_status(r)
            metrics.count("verify", "skipped")


def without_verifier(records: list[Record]) -> list[Record]:
    out = []
    for r in records:
        if r.status == Status.FAILED_CHECKS:
            out.append(r)
            continue
        x = r.model_copy(deep=True)
        x.verdict, x.verify_skipped, x.status = None, True, unverified_status(x)
        out.append(x)
    return out


def provenance(b: Benchmark, paper: Paper, doc: Doc, records: list[Record], judge: LLM,
               log: list[str] | None = None) -> None:
    tables = {t.id: t for t in doc.tables}
    for tid, rs in by_table(records, Status.ACCEPTED, Status.NEEDS_REVIEW).items():
        user = (f"{prompts.card(b)}\n\nPAPER: {paper.title}\n\n"
                f"{evidence(doc, tables[tid])}\n\nCLAIMS\n" + "\n".join(map(claim_line, rs)))
        metrics.count("provenance", "calls")
        metrics.count("provenance", "claims", len(rs))
        try:
            with stage("provenance"):
                origins = {p.claim_id: p.origin for p in judge(prompts.PROVENANCE, user, Provenances).items}
        except Exception as e:  # noqa: BLE001
            metrics.count("provenance", "call_failures")
            (log if log is not None else []).append(f"provenance {paper.paper_id} {tid}: {type(e).__name__}: {e}")
            origins = {}
        for r in rs:
            r.origin = origins.get(r.claim_id, Origin.UNKNOWN)
            metrics.count("provenance", f"origin.{r.origin.value}")


KEY = ("version", "split", "subset", "metric", "protocol", "backbone", "agent_type")


def method_key(name: str) -> str:
    return re.sub(r"[\s_-]+", "", name.casefold())


FLAG_REASONS = {"generic_method_name": "method name is generic (e.g. Ours / Base): check which system this row is",
                "backbone_contradicts_row_block": "the row sits under a block heading naming the backbone's model "
                                                  "family at another size: check the backbone"}


def review_reason(r: Record) -> str | None:
    if r.status != Status.NEEDS_REVIEW:
        return None
    reasons = [] if r.verify_skipped or verdict_status(r.verdict) == Status.ACCEPTED else [
        f"verifier: {r.verdict.explanation}" if r.verdict else "verifier returned no verdict"]
    flags = [FLAG_REASONS.get(f, f) for f in r.review_flags]
    if "backbone_contradicts_row_block" in r.review_flags and r.row_block:
        flags = [x + f" (block: {r.row_block})" if x == FLAG_REASONS["backbone_contradicts_row_block"] else x
                 for x in flags]
    return "; ".join(reasons + flags) or None


def fraction_tables_of(b: Benchmark, records: list[Record]) -> set[tuple[str, str]]:
    scores = defaultdict(list)
    for r in records:
        m = b.metric(r.claim.metric)
        if m and m.percent:
            scores[(r.paper_id, r.claim.table_id)].append(r.claim.score)
    return {k for k, v in scores.items() if all(0 <= s <= 1 for s in v)}


def decimals(x: float) -> int:
    r = repr(float(x))
    return 0 if "e" in r else len(r.split(".")[1].rstrip("0"))


def has_overall(b: Benchmark) -> bool:
    spellings = set(map(norm_label, OVERALL.spellings))
    return any(spellings & set(map(norm_label, t.spellings)) for t in b.subset_terms) or any(
        x.subset is None or norm_label(x.subset) in spellings for x in b.baselines)


def claim_key(b: Benchmark, r: Record, names: dict[str, str] | None = None) -> dict[str, str | None]:
    c = r.claim
    return ranking_key(b, c.version, c.split, c.subset, c.metric, c.backbone, c.agent_type.value, c.method,
                       c.protocol, names)


def base_key(b: Benchmark, r: Record, names: dict[str, str] | None = None) -> tuple[dict | None, str | None]:
    key = claim_key(b, r, names)
    if key.get("subset") == OVERALL.name and not has_overall(b):
        if not b.unqualified_subset:
            return None, None
        key["subset"] = b.unqualified_subset
        return key, "assumed"
    return key, "stated" if r.claim.subset else None


def infer_splits(b: Benchmark, records: list[Record]) -> dict[tuple[str, str], tuple[str, str]]:
    if len(b.splits) < 2:
        return {}
    base: dict[tuple, dict[str, float]] = defaultdict(dict)
    for x in b.baselines:
        if x.kind != BaselineKind.MODEL:
            continue
        k = ranking_key(b, x.version, x.split, x.subset, x.metric, x.backbone, x.agent_type.value, x.method)
        if k["split"]:
            base[(k["version"], k["subset"], k["metric"], method_key(x.method))][k["split"]] = x.score
    anchors = [r for r in records if r.status in (Status.ACCEPTED, Status.NEEDS_REVIEW)
               and claim_key(b, r).get("split") is None]
    fraction_tables = fraction_tables_of(b, anchors)
    votes: dict[tuple[str, str], set[str]] = defaultdict(set)
    why: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in anchors:
        k, _ = base_key(b, r)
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
    if subset is None or subset == OVERALL.name:
        return {"subset_group": None, "subset_parent": None, "registry_subset": True}
    for g in b.subsets:
        for t in g.values:
            if t.name == subset:
                return {"subset_group": g.name or None, "subset_parent": t.parent, "registry_subset": True}
    return {"subset_group": None, "subset_parent": None, "registry_subset": False}


def same_score(a: dict, z: dict) -> bool:
    return abs(a["score"] - z["score"]) <= max(a["_tol"], z["_tol"]) + 1e-9


def entry_key(row: dict, backbone: str | None = None) -> tuple[str, str]:
    return method_key(method_core(row["method"], backbone)), norm(row.get("setting"))


def board_rows(rows: list[dict], hib: bool, backbone: str | None = None) -> list[dict]:
    kept: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in sorted(rows, key=lambda x: x["_order"]):
        mine = kept[entry_key(row, backbone)]
        if (first := next((k for k in mine if same_score(k, row)), None)) is not None:
            first["also_reported_by"].append(row["claim_id"])
            continue
        mine.append(row)
    out = []
    for mine in kept.values():
        for row in mine:
            row["conflict"] = len(mine) > 1
            out.append({k: v for k, v in row.items() if not k.startswith("_")})
    return sorted(out, key=lambda x: (-x["score"] if hib else x["score"], x["paper_date"] or "", x["claim_id"]))


def rank(b: Benchmark, records: list[Record]) -> list[dict]:
    entries, refs = [], defaultdict(list)
    ranked = [r for r in records if r.status in (Status.ACCEPTED, Status.NEEDS_REVIEW)]
    names = models.display_names([r.claim.backbone for r in ranked] + [x.backbone for x in b.baselines], b.models)
    for i, x in enumerate(b.baselines):
        key = ranking_key(b, x.version, x.split, x.subset, x.metric, x.backbone, x.agent_type.value, x.method,
                          names=names)
        split_source = "stated" if key["split"] else None
        if key["split"] is None and b.assumed_split:
            key["split"], split_source = b.assumed_split, "assumed"
        setting = getattr(x, "setting", None)
        row = {"method": x.method, "setting": setting, **setting_facets(setting), "protocol": None,
               "protocol_note": None, "score": x.score, "paper_id": b.defining_paper_id, "paper_title": b.title or b.name,
               "paper_date": b.date, "claim_id": f"registry:{b.id}#{i}", "origin": "registry", "excerpt": "",
               "needs_review": False, "review_reason": None, "source": x.source, "split_source": split_source,
               "also_reported_by": [], "_order": (0, "", i), "_tol": 0.5 * 10 ** -decimals(x.score)}
        if x.kind == BaselineKind.MODEL:
            entries.append((key, row))
        else:
            refs[tuple(key[k] for k in KEY[:4])].append(
                {k: v for k, v in row.items() if not k.startswith("_") and k != "also_reported_by"} | {"kind": x.kind.value})
    fraction_tables = fraction_tables_of(b, ranked)
    inferred = infer_splits(b, records)
    for r in ranked:
        t = (r.paper_id, r.claim.table_id)
        scale = 100 if t in fraction_tables else 1
        (key, subset_source), split_evidence = base_key(b, r, names), None
        if key is None:
            continue
        if key.get("split") is not None:
            split_source = "stated" if r.claim.split else "only_split"
        elif t in inferred:
            (key["split"], split_evidence), split_source = inferred[t], "inferred"
        elif b.assumed_split:
            key["split"], split_source = b.assumed_split, "assumed"
        else:
            split_source = None
        p = r.claim.protocol if r.claim.protocol and not r.claim.protocol.official else None
        entries.append((key, {"method": r.claim.method, "setting": r.claim.setting,
                                **setting_facets(r.claim.setting, r.claim.column_header),
                                "protocol": p and p.label, "protocol_note": p and p.note,
                                "row_block": r.row_block or None, "averages": r.aggregate_of or None,
                                "verify_skipped": r.verify_skipped,
                                "score": round(r.claim.score * scale, 6),
                                "reported_score": r.claim.score, "paper_id": r.paper_id, "paper_title": r.paper_title,
                                "paper_date": r.paper_date, "claim_id": r.claim_id,
                                "origin": r.origin and r.origin.value, "excerpt": r.excerpt,
                                "backbone_source": r.backbone_source and r.backbone_source.value,
                                "needs_review": r.status == Status.NEEDS_REVIEW, "review_reason": review_reason(r),
                                "split_source": split_source, "split_evidence": split_evidence,
                                "subset_source": subset_source, "also_reported_by": [],
                                "_order": (1, r.paper_date or "9999", r.claim_id),
                                "_tol": 0.5 * 10 ** -decimals(r.claim.score) * scale}))
    groups = defaultdict(list)
    for key, row in entries:
        groups[tuple(key.get(k) for k in KEY)].append(row)
    official = {k[:4] for k in groups if k[4] is None}
    for ref_key in set(refs) - official:
        groups[(*ref_key, None, None, None)] = []
    boards = []
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        metric = b.metric(key[3])
        hib = metric.higher_is_better if metric else True
        named = dict(zip(KEY, key))
        rows = board_rows(rows, hib, named["backbone"])
        boards.append({"key": named, **subset_info(b, key[2]), "higher_is_better": hib,
                       "n_needs_review": sum(x["needs_review"] for x in rows),
                       "n_conflicts": sum(x["conflict"] for x in rows), "rows": rows,
                       "references": refs.get(key[:4], []) if key[4] is None else []})
    return boards
