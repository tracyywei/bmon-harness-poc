from __future__ import annotations

import re
from itertools import combinations

from bmon.latex import names_re, number
from bmon.schemas import Benchmark, Table, Term

NUMBER = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)%?")
PLACEHOLDER = re.compile(r"-{1,3}|[–—]|na|x|×", re.I)


def cell_values(text: str) -> list[float | None] | None:
    s = re.sub(r"[†‡*↑↓_^]", " ", text or "")
    s = re.sub(r"\bn/a\b", " na ", s, flags=re.I)
    s = re.sub(r"±\s*(?:\d+(?:\.\d+)?|\.\d+)|\(\s*[-+±]?(?:\d+(?:\.\d+)?|\.\d+)\s*%?\s*\)", " ", s)
    pieces = [x for x in re.split(r"\s*/\s*|\s+", s.strip()) if x]
    if not pieces or not all(NUMBER.fullmatch(x) or PLACEHOLDER.fullmatch(x) for x in pieces):
        return None
    vals = [float(x.rstrip("%")) if NUMBER.fullmatch(x) else None for x in pieces]
    return vals if any(v is not None for v in vals) else None


def cell_score(text: str, part: int) -> float | None:
    vals = cell_values(text)
    if vals is None:
        return number(text) if part == 0 else None
    return vals[part] if 0 <= part < len(vals) else None


def single_value(text: str) -> tuple[float, int] | None:
    vals = cell_values(text)
    if not vals or len(vals) != 1 or vals[0] is None:
        return None
    s = re.sub(r"±\s*(?:\d+(?:\.\d+)?|\.\d+)", " ", text)
    m = re.search(r"\d*\.(\d+)|\d+", s)
    return vals[0], len(m.group(1) or "") if m else 0


def vocab_named(text: str, terms: list[Term]) -> list[str]:
    out = []
    for t in terms:
        rx = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, t.spellings)) + r")(?![A-Za-z0-9])", re.I)
        if rx.search(text or ""):
            out.append(t.name)
    return out


AVG_HEADER = re.compile(r"(?<![A-Za-z])(?:avg|average|mean|overall|all|total)(?![A-Za-z])", re.I)


def _bottom_header(t: Table, j: int) -> str:
    for h in reversed(t.header):
        if j < len(h) and h[j].strip():
            return h[j].strip()
    return ""


def aggregate_of(t: Table, row: int, col: int, b: Benchmark | None = None) -> list[int] | None:
    cells = t.rows[row]
    if not (0 <= col < len(cells)) or (target := single_value(cells[col])) is None:
        return None
    value, d = target
    nums = {j: sv for j, x in enumerate(cells) if j != col and (sv := single_value(x)) is not None}
    if len(nums) < 2:
        return None
    avg_header = bool(AVG_HEADER.search(t.col_header(col)))
    order = sorted(nums)
    cands: list[tuple[tuple[int, ...], bool]] = []
    runs, cur = [], [order[0]]
    for j in order[1:]:
        if j == cur[-1] + 1:
            cur.append(j)
        else:
            runs.append(cur)
            cur = [j]
    runs.append(cur)
    for run in runs:
        for a, z in combinations(range(len(run) + 1), 2):
            if z - a >= 2:
                cands.append((tuple(run[a:z]), False))
    groups: dict[str, list[int]] = {}
    for j in order:
        if h := _bottom_header(t, j):
            groups.setdefault(h, []).append(j)
    cands += [(tuple(js), False) for js in groups.values() if len(js) >= 2]
    if b is not None:
        dims = [b.splits, b.versions] + [g.values for g in b.subsets]
        for terms in dims:
            by_term: dict[str, list[int]] = {}
            for j in order:
                named = vocab_named(t.col_header(j), terms)
                if len(named) == 1:
                    by_term.setdefault(named[0], []).append(j)
            if len(by_term) >= 2 and all(len(js) == 1 for js in by_term.values()):
                cands.append((tuple(sorted(js[0] for js in by_term.values())), True))
    best = None
    for js, vocab in cands:
        if len(js) == 2 and not (avg_header or vocab):
            continue
        mean = sum(nums[j][0] for j in js) / len(js)
        tol = 0.5 * 10 ** -d + max(0.5 * 10 ** -nums[j][1] for j in js) + 1e-9
        if abs(mean - value) <= tol and (best is None or (len(js), vocab) > (len(best[0]), best[1])):
            best = (js, vocab)
    return list(best[0]) if best else None


def benchmark_columns(b: Benchmark, t: Table) -> list[int]:
    rx, width = names_re(b.names), max(map(len, t.header + t.rows), default=0)
    return [j for j in range(width) if rx.search(t.col_header(j))]


def column_scope(b: Benchmark, t: Table, row: int, col: int, block: str = "", aggregate: list[int] | None = None) -> bool:
    named = benchmark_columns(b, t)
    if not named or col in named:
        return True
    rx = names_re(b.names)
    if rx.search(" ".join(t.rows[row][:col])) or rx.search(block):
        return True
    if vocab_named(t.col_header(col), b.subset_terms + b.splits + b.versions):
        return True
    return bool(aggregate) and all(j in named for j in aggregate)


SHOTS = re.compile(r"(?<![\w.])(\d+)[- ]?shots?\b", re.I)
ZERO_SHOT = re.compile(r"\bzero[- ]?shot\b", re.I)
ONE_SHOT = re.compile(r"\bone[- ]?shot\b", re.I)
NO_COT = re.compile(r"\bw/?o\.?\s*cot\b|\bno[- ]?cot\b|\bwithout\s+(?:cot|chain[- ]of[- ]thought)|\bdirect(?:\s+answer)?\b",
                    re.I)
COT = re.compile(r"\bcot\b|chain[- ]of[- ]thought", re.I)
NO_THINK = re.compile(r"\bnon[- ]?thinking\b|\bno[- ]?think(?:ing)?\b|\bthinking\s*(?:[:=]\s*)?(?:off|disabled)\b|"
                      r"\bw/?o\.?\s*thinking\b|\bwithout\s+thinking\b|\binstruct mode\b", re.I)
THINK = re.compile(r"\bthinking\b|\bthink mode\b|\breasoning mode\b|\bextended thinking\b", re.I)


def setting_facets(*texts: str | None) -> dict[str, int | bool | None]:
    s = " ".join(x for x in texts if x)
    shots = 0 if ZERO_SHOT.search(s) else 1 if ONE_SHOT.search(s) else int(m.group(1)) if (m := SHOTS.search(s)) else None
    cot = False if NO_COT.search(s) else True if COT.search(s) else None
    thinking = False if NO_THINK.search(s) else True if THINK.search(s) else None
    return {"shots": shots, "cot": cot, "thinking": thinking}
