import json, re, sys, difflib
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "evaluation" / "out"
OUT = OUT_ROOT
ALIAS_CSV = ROOT / "evaluation" / "alias_table.csv"
B = 10_000
SEED = 0

def is_missing(x):
    return x is None or x is pd.NA or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == ""

def norm(x):
    return "" if is_missing(x) else re.sub(r"\s+", " ", str(x)).strip().lower()

def alnum(x):
    return re.sub(r"[^a-z0-9.]", "", norm(x))

ALIASES = {}
if ALIAS_CSV.exists():
    _a = pd.read_csv(ALIAS_CSV)
    ALIASES = {alnum(s): alnum(c) for s, c in zip(_a.surface_name, _a.canonical_checkpoint)}

def canon_name(x):
    s = norm(x)
    s = re.sub(r"\((ours|base|baseline|reported|average)\)", "", s)
    s = re.sub(r"[-_ ](instruct|it|chat)\b", "", s)
    s = alnum(s)
    return ALIASES.get(s, s)

DECOR = {"ours", "base", "baseline", "reported", "average", "instruct", "it", "chat"}

def id_tokens(*xs):
    toks = set()
    for x in xs:
        toks |= set(re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", norm(x)))
    return toks - DECOR

SELF_REF_WORDS = {"base", "baseline", "baselines", "ours", "our", "proposed", "method", "approach", "model", "models",
                  "system", "untrained", "pretrained", "policy", "vanilla", "original", "default", "standard", "plain",
                  "naive", "reference", "backbone", "initial", "start", "variant", "checkpoint", "the", "a", "an", "of",
                  "reported", "average", "avg", "instruct", "it", "chat"}
SETTING_WORDS = {"zero", "one", "few", "shot", "prompting", "prompt", "direct", "greedy", "decoding", "sampling",
                 "inference", "full", "cache", "tool", "tools", "on", "off", "no", "none", "w", "o", "with", "without",
                 "only", "low", "medium", "high", "and", "setting"}
PLACEHOLDER_WORDS = SELF_REF_WORDS | SETTING_WORDS
_PAREN = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_TOK = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")

def is_placeholder(x):
    if is_missing(x):
        return False
    s = norm(x)
    main = _TOK.findall(_PAREN.sub(" ", s)) or _TOK.findall(s)
    if not main:
        return False
    if any(re.search(r"[a-z]", t) and re.search(r"\d", t) for p in _PAREN.findall(s) for t in _TOK.findall(p)):
        return False
    return all(t in PLACEHOLDER_WORDS or (t.isdigit() and "shot" in main) for t in main)

def gold_method_ref(method, backbone):
    if not is_placeholder(method) or is_missing(backbone) or is_placeholder(backbone):
        return method
    q = re.sub(r"\b(?:%s)\b" % "|".join(sorted(SELF_REF_WORDS, key=len, reverse=True)), " ", _PAREN.sub(" ", norm(method)))
    q = re.sub(r"\s+", " ", re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", q.strip())).strip()
    return f"{backbone} {q}".strip()

def gold_composed(method_ref, backbone):
    if is_missing(method_ref) or is_missing(backbone) or is_placeholder(backbone):
        return None
    if canon_name(backbone) in canon_name(method_ref):
        return None
    return f"{backbone} + {method_ref}"

def method_name_ok(r):
    if is_placeholder(r.method):
        return False
    return canon_name(r.method) in {canon_name(r.method_ref), canon_name(r.method_composed)} - {""}

GOLD_METHOD_TOKENS = {}

def _combined_tokens_ok(r, use_backbone):
    g = id_tokens(r.method_ref)
    if not g:
        return False
    h = id_tokens(r.method, r.backbone, r.setting) if use_backbone else id_tokens(r.method, r.setting)
    if not g <= h:
        return False
    return not any(g < o <= h for o in GOLD_METHOD_TOKENS.get(r.paper_id, ()))

def method_combined_ok(r):
    if is_placeholder(r.method):
        return False
    if method_name_ok(r):
        return True
    return _combined_tokens_ok(r, use_backbone=False)

def sim(a, b):
    return difflib.SequenceMatcher(None, alnum(a), alnum(b)).ratio()

def name_sim(method, g):
    s = sim(method, g.method)
    if not is_missing(g.method_composed) and canon_name(g.backbone) in canon_name(method):
        s = max(s, sim(method, g.method_composed))
    return s

def norm_subset(x):
    s = norm(x)
    if s in ("", "overall", "charxiv", "all"):
        return "overall"
    if re.search(r"\brq\b|reason", s):
        return "Reasoning"
    if re.search(r"\bdq\b|descri", s):
        return "Descriptive"
    return s

OVERALL_WORDS = ("", "overall", "avg", "avg.", "average", "full", "all", "all countries", "culturalbench")

def cb_part(x):
    s = norm(x)
    s = re.sub(r"\bn\. ", "north ", s); s = re.sub(r"\bs\. ", "south ", s)
    return "overall" if s in OVERALL_WORDS else alnum(s)

def cb_part_gold(split, subset):
    sub = cb_part(subset)
    return cb_part(split) if sub == "overall" else sub

def cb_version(x):
    return norm(x).replace("culturalbench-", "").replace("culturalbench ", "")

@lru_cache(maxsize=65536)
def score_equal(h_str, g_str):
    try:
        h, g = Decimal(str(h_str).strip()), Decimal(str(g_str).strip())
    except Exception:
        return False
    if not (h.is_finite() and g.is_finite()):
        return False
    dh, dg = max(0, -h.as_tuple().exponent), max(0, -g.as_tuple().exponent)
    for k, dk in ((1, 0), (100, 2)):
        hv, d = h * k, min(max(dh - dk, 0), dg)
        q = Decimal(1).scaleb(-d)
        if k == 100 and not 0 <= h <= 1:
            continue
        if hv.quantize(q, ROUND_HALF_UP) == g.quantize(q, ROUND_HALF_UP):
            return True
    return False

def float_str(x):
    return "" if is_missing(x) else repr(float(x))

def show(x):
    return "None" if not isinstance(x, str) and is_missing(x) else str(x)

def prep_gold_charxiv(g):
    g["paper_id"] = g.paper_id.replace({"arxiv:2611.41629": "arxiv:2610.41629"})
    return g

CB_MISTAGGED_ROWS = 902
def prep_gold_culturalbench(g):
    bad, first_good = g.iloc[:CB_MISTAGGED_ROWS], g.iloc[CB_MISTAGGED_ROWS]
    assert (bad.paper_id == "arxiv:2610.17456").all()
    assert not bad.setting.fillna("").str.match(r"Collaboration protocol|Individual mode").any()
    assert (first_good.paper_id, first_good.method, first_good.backbone) == ("arxiv:2610.17456", "Base", "Qwen 3.6 27B")
    g = g.iloc[CB_MISTAGGED_ROWS:].reset_index(drop=True)
    g["keep_or_drop"] = "keep"
    g["row"] = np.nan; g["col"] = np.nan
    return g

def load_gold(seen):
    g = pd.read_csv(ROOT / BENCH["gold_csv"], dtype={"score": str})
    for c in g.columns:
        if pd.api.types.is_object_dtype(g[c]) or pd.api.types.is_string_dtype(g[c]):
            g[c] = g[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    g = BENCH["prep_gold"](g)
    if missing := set(g.paper_id) - set(seen):
        raise ValueError(f"gold papers missing from seen.json: {sorted(missing)}")
    keep_papers = set(g.loc[g.keep_or_drop == "keep", "paper_id"])
    cells = g[g.keep_or_drop == "keep"].reset_index(drop=True)
    cells["gid"] = [f"G{i:04d}" for i in range(len(cells))]
    cells["appendix"] = cells.location.str.contains("appendix", na=False)
    cells["method_ref"] = [gold_method_ref(m, b) for m, b in zip(cells.method, cells.backbone)]
    cells["method_composed"] = [gold_composed(m, b) for m, b in zip(cells.method_ref, cells.backbone)]
    return cells, keep_papers

def run_label(run_dir):
    p = (ROOT / run_dir).resolve()
    base = next((b for b in (ROOT / "out", ROOT) if p.is_relative_to(b)), p.parent.parent)
    parts = p.relative_to(base).parts
    return "/".join(parts[:-1]) or parts[-1]

def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if path.exists() else []

def reports_results(run_dir):
    return {r["paper_id"] for r in read_jsonl(run_dir / "papers.jsonl") if r.get("reports_results")}

def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value

def read_json(path, default=None):
    return json.load(open(path)) if path.exists() else default

def effort(run_dir, seen):
    rows = {r["paper_id"]: r for r in read_jsonl(run_dir / "papers.jsonl")}
    out = {}
    for p in seen:
        r = rows.get(p, {})
        tc = r.get("tool_calls") or {}
        out[p] = {"turns": r.get("turns"), "search": tc.get("search"), "read": tc.get("read"),
                  "submit": tc.get("submit"), "cut_off": tc.get("cut_off", 0) if r else None,
                  "lines_read": r.get("lines_read"), "lines_total": r.get("lines_total"),
                  "error": bool(r.get("error"))}
    return out

REVIEW_FILE = "reviews.json"
OVERTURNABLE = ("needs_review", "refuted")
REJECTED = "rejected_by_review"

def apply_reviews(std, revs):
    std["method_before_review"] = std.method
    std["review_decision"] = std.claim_id.map(lambda c: revs.get(c, {}).get("decision"))
    std["review_by"] = std.claim_id.map(lambda c: (revs[c].get("by") or "human") if c in revs else None)
    new = std.claim_id.map(lambda c: revs.get(c, {}).get("method") if revs.get(c, {}).get("decision") == "accept" else None)
    renamed = new.notna() & (new.astype(object) != std.method)
    std["review_renamed"] = renamed
    std.loc[renamed, "method"] = new[renamed]
    acc = (std.review_decision == "accept") & std.status.isin(OVERTURNABLE)
    std.loc[acc, "status"] = "accepted"
    std.loc[std.review_decision == "reject", "status"] = REJECTED
    std["accepted"] = std.status == "accepted"
    return std

def protocol_label(qs, scorer):
    qs = None if is_missing(qs) else str(qs); scorer = None if is_missing(scorer) else str(scorer)
    parts = ([f"{qs} questions"] if qs not in (None, "official") else []) + \
            (["non-official scorer"] if scorer not in (None, "official") else [])
    return " + ".join(parts) or None

def verdict_status(supported, errors):
    if is_missing(supported):
        return None
    errs = set(errors) if isinstance(errors, list) else set()
    e = errs - {"wrong_split"}
    if e - {"insufficient_evidence"}:
        return "refuted"
    if not e and (bool(supported) or errs):
        return "accepted"
    return "needs_review"

def load_run(run_dir):
    run_dir = ROOT / run_dir
    seen = json.load(open(run_dir / "seen.json"))
    df = pd.json_normalize(read_jsonl(run_dir / "claims.jsonl"))
    if len(seen) != len(set(seen)):
        raise ValueError(f"{run_dir}: duplicate paper IDs in seen.json")
    if df.empty:
        df = pd.DataFrame(columns=["claim_id", "paper_id", "status", "claim.score", "claim.row", "claim.col"])
    if df.claim_id.duplicated().any() or not set(df.paper_id) <= set(seen):
        raise ValueError(f"{run_dir}: duplicate claim ID or claim outside seen.json")
    rp = run_dir.resolve()
    info = {"name": run_label(run_dir), "path": str(rp.relative_to(ROOT) if rp.is_relative_to(ROOT) else rp),
            "seen": seen, "paper_flags": {}, "usage": read_json(run_dir / "usage.json"),
            "agent_usage": read_json(run_dir / "agent_usage.json"), "effort": None,
            "manifest": read_json(run_dir / "run.json")}
    relevance_flag = "reports_results=True (model's relevance call)"
    if (run_dir / "papers.jsonl").exists():
        single = (run_dir / "traces").is_dir() or any("turns" in r for r in read_jsonl(run_dir / "papers.jsonl"))
        info["kind"] = "single_agent" if single else "one_shot"
        info["paper_flags"][relevance_flag] = reports_results(run_dir)
        if single:
            info["effort"] = effort(run_dir, seen)
    else:
        info["kind"] = "harness"
        log = (run_dir / "log.txt").read_text() if (run_dir / "log.txt").exists() else ""
        kept = re.findall(r"select: kept \d+: (.*)", log)
        if kept:
            info["paper_flags"][f"passed select (table mentions {BENCH['title']})"] = {
                p for line in kept for p in line.split(", ") if p}
    L = json.load(open(run_dir / "leaderboards.json"))
    lb = {r["claim_id"]: r for b in L for r in b["rows"] if r.get("origin") != "registry"}
    df["score_str"] = [float_str(s) for s in df["claim.score"]]
    df["decision"] = ["include_conflict" if c in lb and lb[c].get("conflict") else "include" if c in lb else "exclude"
                      for c in df.claim_id]
    row = df["claim.row"].astype(float).where(lambda s: s >= 0)
    col = df["claim.col"].astype(float).where(lambda s: s >= 0)

    get = lambda c: df[c] if c in df else pd.Series([None] * len(df), index=df.index)
    std = pd.DataFrame({
        "claim_id": df.claim_id, "paper_id": df.paper_id, "status": df.status,
        "accepted": df.status == "accepted",
        "method": get("claim.method"), "backbone": get("claim.backbone"), "setting": get("claim.setting"),
        "subset_raw": get("claim.subset"), "version": get("claim.version"),
        "metric": get("claim.metric"), "agent_type": get("claim.agent_type"),
        "score": df["claim.score"].astype(float), "score_str": df.score_str.astype(str),
        "table": get("claim.table_id").astype(str), "row": row, "col": col,
        "origin": get("origin"), "excerpt": get("excerpt"), "decision": df.decision,
    })
    std["subset_norm"] = std.subset_raw.map(norm_subset)
    std["subset_conv"] = std.subset_norm.replace({"overall": "Reasoning"})

    lst = lambda c: get(c).map(lambda v: list(v) if isinstance(v, (list, tuple, np.ndarray)) else [])
    std["status_pipeline"] = std.status
    std["passed_checks"] = std.status != "failed_checks"
    std["failed_checks"] = lst("failed_checks")
    std["review_flags"] = lst("review_flags")
    std["verify_skipped"] = get("verify_skipped").fillna(False).astype(bool)
    std["verdict_errors"] = lst("verdict.errors")
    std["verdict_status"] = [verdict_status(s, e) for s, e in zip(get("verdict.supported"), std.verdict_errors)]
    std["backbone_source"] = get("backbone_source").fillna("∅" if info["kind"] == "harness" else "n/a").astype(str)
    std["method_extracted"] = get("method_as_extracted").where(lambda s: s.notna(), std.method)
    std["is_aggregate"] = lst("aggregate_of").map(bool)
    std["part"] = get("claim.part").fillna(0).astype(int)
    std["protocol"] = [protocol_label(q, s) for q, s in zip(get("claim.protocol.question_set"),
                                                            get("claim.protocol.scorer"))]
    std["protocol_official"] = std.protocol.isna()
    std["row_block"] = get("row_block").fillna("").astype(str)
    info["verifier"] = ("n/a" if info["kind"] != "harness" else
                        "skipped (--no-verify)" if std.verify_skipped[std.passed_checks].all() and std.passed_checks.any()
                        else "ran")

    revs = read_json(run_dir / REVIEW_FILE, {})
    std = apply_reviews(std, revs)
    trace = {t["claim_id"]: t.get("kind") for t in read_jsonl(run_dir / "agent_trace.jsonl")}
    std["review_queue"] = std.claim_id.map(trace)
    info["reviews"] = dict(Counter(f"{v.get('by') or 'human'}:{v['decision']}" for v in revs.values()
                                   if v.get("decision"))) if revs else {}
    std["published"] = std.status.isin(["accepted", "needs_review"])
    std["published_pipeline"] = std.status_pipeline.isin(["accepted", "needs_review"])
    return std, info

def match(claims, gold, seen):
    rows = []
    for p in seen:
        G = gold[gold.paper_id == p]; H = claims[claims.paper_id == p]
        if G.empty or H.empty:
            continue
        cand = np.array([[score_equal(h, g) for g in G.score] for h in H.score_str])
        tvote, ovote = defaultdict(Counter), defaultdict(Counter)
        for i, j in zip(*np.nonzero(cand)):
            h, g = H.iloc[i], G.iloc[j]
            tvote[h.table][g.printed_label] += 1
            if not np.isnan(h.row):
                ovote[(h.table, g.printed_label)][(g.row - h.row, g.col - h.col)] += 1
        tmap = {t: v.most_common(1)[0][0] for t, v in tvote.items()}
        if len(tvote) > 1:
            ts, ls = list(tvote), sorted({l for v in tvote.values() for l in v}, key=str)
            V = np.array([[tvote[t][l] for l in ls] for t in ts], float)
            for i, j in zip(*linear_sum_assignment(-V)):
                if V[i, j] > 0:
                    tmap[ts[i]] = ls[j]
        omap = {k: v.most_common(1)[0][0] for k, v in ovote.items()}
        BIG = 1e6
        C = np.full(cand.shape, BIG)
        cell_ok = {}
        for i, j in zip(*np.nonzero(cand)):
            h, g = H.iloc[i], G.iloc[j]
            off = omap.get((h.table, g.printed_label))
            ok = (np.nan if np.isnan(h.row) or pd.isna(g.row) else
                  bool(tmap.get(h.table) == g.printed_label and off is not None and (g.row - h.row, g.col - h.col) == off))
            cell_ok[(i, j)] = ok
            C[i, j] = (1 + (tmap.get(h.table) != g.printed_label) + 0.5 * (ok is False)
                       + 0.5 * (1 - name_sim(h.method, g)) + 0.25 * BENCH["key_mismatch"](h, g))
        ri, ci_ = linear_sum_assignment(C)
        for i, j in zip(ri, ci_):
            if C[i, j] >= BIG:
                continue
            h, g = H.iloc[i], G.iloc[j]
            rows.append(dict(claim_id=h.claim_id, gid=g.gid,
                             ambiguous=bool(cand[i].sum() > 1 or cand[:, j].sum() > 1),
                             loc_table=tmap.get(h.table) == g.printed_label, loc_cell=cell_ok[(i, j)]))
    M = pd.DataFrame(rows, columns=["claim_id", "gid", "ambiguous", "loc_table", "loc_cell"])
    return M.merge(claims, on="claim_id").merge(gold, on="gid", suffixes=("", "_g"))

COMMON_FIELDS = {
    "score":                 lambda r: True,
    "method (strict)":       lambda r: not is_placeholder(r.method) and norm(r.method) == norm(r.method_ref),
    "method (normalized)":   method_name_ok,
    "method (combined)":     method_combined_ok,
    "backbone (strict)":     lambda r: norm(r.backbone) == norm(r.backbone_g),
    "backbone (normalized)": lambda r: canon_name(r.backbone) == canon_name(r.backbone_g),
    "location (table)":      lambda r: bool(r.loc_table),
    "location (cell)":       lambda r: np.nan if pd.isna(r.loc_cell) else bool(r.loc_cell),
}
FIELD_DEFS = dict(COMMON_FIELDS)
DIAG_FIELDS = {
    "metric":     lambda r: norm(r.metric) == norm(r.metric_g),
    "agent_type": lambda r: norm(r.agent_type) == norm(r.agent_type_g),
    "origin":     lambda r: np.nan if is_missing(r.origin_g) else norm(r.origin) == norm(r.origin_g),
    "method (fuzzy>=0.8)": lambda r: sim(r.method, r.method_g) >= 0.8,
}

def add_fields(P):
    for f, fn in {**FIELD_DEFS, **DIAG_FIELDS}.items():
        P[f"ok:{f}"] = pd.Series([fn(r) for r in P.itertuples()], index=P.index, dtype=object)
    b = lambda f: P[f"ok:{f}"].astype(bool)
    joints = {"strict": BENCH["joint_strict"], "normalized": BENCH["joint_normalized"],
              "combined": [{"method (normalized)": "method (combined)"}.get(f, f) for f in BENCH["joint_normalized"]]}
    for j, fs in joints.items():
        P[f"ok:joint ({j})"] = np.logical_and.reduce([b(f) for f in fs]) if len(P) else pd.Series(dtype=bool)
    return P

JOINTS = ["joint (strict)", "joint (normalized)", "joint (combined)"]

def name_error(h, g):
    if is_missing(h) and is_missing(g): return "correct (both empty)"
    if norm(h) == norm(g): return "correct (exact)"
    if canon_name(h) == canon_name(g): return "correct after normalization (case/punct/-Instruct)"
    if is_missing(h): return "missing in harness"
    if is_missing(g): return "harness filled, gold empty"
    a, b = canon_name(h), canon_name(g)
    if a in b: return "under-specified (harness ⊂ gold)"
    if b in a: return "over-specified (gold ⊂ harness)"
    if sim(h, g) >= 0.8: return "near-miss (similarity ≥0.8)"
    return "different"

def method_error(r):
    if is_placeholder(r.method):
        return "placeholder name in harness ('Base', 'Baseline', 'Zero-shot', ...)"
    e = name_error(r.method, r.method_ref)
    if e.startswith("correct"):
        return e
    if method_name_ok(r):
        return "correct with gold's backbone (method '<backbone> + <gold method>')"
    if method_combined_ok(r):
        return "split across method/setting (correct when combined)"
    if _combined_tokens_ok(r, use_backbone=True):
        return "model named only in backbone (method is the approach/setting alone)"
    return e

def subset_error(r):
    if r.subset_norm == r.subset: return "correct"
    if r.subset_norm == "overall": return "unlabeled 'CharXiv' (convention → Reasoning)"
    if r.subset_norm in ("Reasoning", "Descriptive"): return f"swapped ({r.subset} → {r.subset_norm})"
    return "non-standard subset/protocol"

def location_error(r):
    if not r.loc_table: return "wrong table"
    if pd.isna(r.loc_cell): return "correct table (no cell position to check)"
    return "correct (table + cell)" if r.loc_cell else "table correct, cell offset inconsistent"

def cb_subset_error(r):
    h, g = cb_part(r.subset_raw), cb_part_gold(r.split, r.subset)
    if h == g: return "correct"
    if h != "overall" and g != "overall" and (h in g or g in h): return "correct (lenient: one name contains the other)"
    if h == "overall": return "harness overall/empty, gold names a partition"
    if g == "overall": return "harness names a partition, gold overall"
    return "different partition"

def cb_version_error(r):
    h, g = cb_version(r.version), cb_version(r.version_g)
    if h == g: return "correct"
    return "missing in harness" if h == "" else f"swapped ({g} → {h})"

def cb_subset_ok(r, lenient):
    h, g = cb_part(r.subset_raw), cb_part_gold(r.split, r.subset)
    return h == g or (lenient and h != "overall" and g != "overall" and (h in g or g in h))

BREAKDOWN = {}
CORRECT_PREFIX = ("correct",)

def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0, c - h)), float(min(1, c + h)))

def prf_from(cnt):
    tp, pr, gd = cnt.sum(0)
    P = tp / pr if pr else np.nan; R = tp / gd if gd else np.nan
    return P, R, (2 * tp / (pr + gd) if gd else np.nan)

def prf_boot(cnt, idx):
    s = cnt[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = s[:, 0] / s[:, 1]; R = s[:, 0] / s[:, 2]; F = np.where(P + R > 0, 2 * P * R / (P + R), 0.0)
    F = np.where(s[:, 2] > 0, F, np.nan)
    return P, R, F

def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)

def ratio_boot(num, den, idx):
    with np.errstate(invalid="ignore", divide="ignore"):
        return num[idx].sum(1) / den[idx].sum(1)

def paired_prf(c1, c2, idx):
    out = {}
    for i, k in enumerate(("P", "R", "F1")):
        d = prf_boot(c1, idx)[i] - prf_boot(c2, idx)[i]; d = d[~np.isnan(d)]
        obs = prf_from(c1)[i] - prf_from(c2)[i]
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
        out[f"d{k}"] = (float(obs) if obs == obs else np.nan, ci(d), float(p))
    return out

OFFICIAL = "accepted, non-official extras out"
SYSTEMS = ["all claims", "passed checks", "verifier published", "verifier accepted", "published claims",
           "accepted claims", OFFICIAL]

def systems_of(claims, matched=frozenset()):
    return {"all claims": claims, "passed checks": claims[claims.passed_checks],
            "verifier published": claims[claims.published_pipeline],
            "verifier accepted": claims[claims.status_pipeline == "accepted"],
            "published claims": claims[claims.published], "accepted claims": claims[claims.accepted],
            OFFICIAL: claims[claims.accepted & (claims.protocol_official | claims.claim_id.isin(matched))]}

LADDER = [("all claims", None, "extract (harness: + identify)"),
          ("passed checks", "all claims", "rule checks"),
          ("verifier published", "passed checks", "verifier (ablation: off → on)"),
          ("verifier accepted", "verifier published", "drop needs_review rows"),
          ("published claims", "verifier published", "review (published rows)"),
          ("accepted claims", "verifier accepted", "review (accepted rows)")]
LADDER_LEVELS = ["cell", "cell+all fields (combined)"]

def err_fields():
    m = {"wrong_method": "method (combined)", "wrong_backbone": "backbone (normalized)",
         "wrong_subset": BENCH["subset_field"]}
    if "version" in BENCH["key_fields"]:
        m["wrong_version"] = "version"
    return m

def rate_ci(k, n):
    return {"k": int(k), "n": int(n), "rate": k / n if n else np.nan, "ci": wilson(int(k), int(n))}

LEVELS = {}

FINAL_RUNS = ("harness_agent", "harness", "baseline_single_agent", "baseline_one_shot")
BENCHES = {
    "charxiv": dict(
        title="CharXiv", gold_csv="data/gold-charxiv.csv",
        runs=[f"out/final_results/{r}/charxiv" for r in FINAL_RUNS], prep_gold=prep_gold_charxiv,
        key_fields={
            "subset (strict)":     lambda r: r.subset_norm == r.subset,
            "subset (convention)": lambda r: r.subset_conv == r.subset,
        },
        key_mismatch=lambda h, g: h.subset_conv != g.subset,
        joint_strict=["method (strict)", "backbone (strict)", "location (table)", "subset (strict)"],
        joint_normalized=["method (normalized)", "backbone (normalized)", "location (table)", "subset (convention)"],
        levels=["location (cell)", "subset (strict)", "subset (convention)"],
        headline=[("cell+location (cell)", "+ location (cell)"), ("cell+subset (convention)", "+ subset")],
        breakdown={"subset": (subset_error, "subset_raw", "subset")},
        stratify=["is_ablation", "origin", "appendix", "subset", "agent_type"],
        subset_field="subset (convention)",
        scope_subsets=("Reasoning", "Descriptive", "overall"), extra_gold_cols=[],
        joint_desc="method ∧ backbone ∧ location(table) ∧ subset",
        board_fields=["subset (convention)"],
        board_of_gold=lambda g: (g.subset,), board_of_claim=lambda c: (c.subset_conv,),
    ),
    "culturalbench": dict(
        title="CulturalBench", gold_csv="data/gold-culturalbench.csv",
        runs=[f"out/final_results/{r}/culturalbench" for r in FINAL_RUNS], prep_gold=prep_gold_culturalbench,
        key_fields={
            "version":          lambda r: cb_version(r.version) == cb_version(r.version_g),
            "subset (strict)":  lambda r: cb_subset_ok(r, lenient=False),
            "subset (lenient)": lambda r: cb_subset_ok(r, lenient=True),
        },
        key_mismatch=lambda h, g: (cb_version(h.version) != cb_version(g.version))
                                  + (cb_part(h.subset_raw) != cb_part_gold(g.split, g.subset)),
        joint_strict=["method (strict)", "backbone (strict)", "location (table)", "version", "subset (strict)"],
        joint_normalized=["method (normalized)", "backbone (normalized)", "location (table)", "version",
                          "subset (lenient)"],
        levels=["location (table)", "version", "subset (strict)", "subset (lenient)"],
        headline=[("cell+location (table)", "+ location (table)"), ("cell+version", "+ version (Easy/Hard)"),
                  ("cell+subset (lenient)", "+ subset")],
        breakdown={"version": (cb_version_error, "version", "version_g"),
                   "subset": (cb_subset_error, "subset_raw", "subset")},
        stratify=["is_ablation", "version", "location", "metric", "agent_type"],
        subset_field="subset (lenient)",
        scope_subsets=None, extra_gold_cols=["setting", "version", "split"],
        joint_desc="method ∧ backbone ∧ location(table) ∧ version ∧ subset",
        board_fields=["version", "subset (lenient)"],
        board_of_gold=lambda g: (cb_version(g.version), cb_part_gold(g.split, g.subset)),
        board_of_claim=lambda c: (cb_version(c.version), cb_part(c.subset_raw)),
    ),
}
BENCH = BENCHES["charxiv"]

def configure(name):
    global BENCH, OUT
    BENCH = BENCHES[name]; OUT = OUT_ROOT / name
    FIELD_DEFS.clear(); FIELD_DEFS.update(COMMON_FIELDS); FIELD_DEFS.update(BENCH["key_fields"])
    LEVELS.clear(); LEVELS.update({"cell": "score", "cell+method (normalized)": "method (normalized)",
                                   "cell+method (combined)": "method (combined)",
                                   "cell+backbone (normalized)": "backbone (normalized)"})
    LEVELS.update({f"cell+{f}": f for f in BENCH["levels"]})
    LEVELS.update({"cell+all fields (strict)": "joint (strict)", "cell+all fields (normalized)": "joint (normalized)",
                   "cell+all fields (combined)": "joint (combined)"})
    BREAKDOWN.clear()
    BREAKDOWN.update({"method": (method_error, "method", "method_ref"),
                      "backbone": (lambda r: name_error(r.backbone, r.backbone_g), "backbone", "backbone_g")})
    BREAKDOWN.update(BENCH["breakdown"])
    BREAKDOWN["location"] = (location_error, None, None)

def ok_with(P, col, field):
    fn = FIELD_DEFS[field]
    Q = P.assign(method=P[col])
    return pd.Series([bool(fn(r)) for r in Q.itertuples()], index=P.index, dtype=bool)

def transition(P, before, after, field):
    if P.empty:
        return dict(n=0)
    a, b = ok_with(P, before, field), ok_with(P, after, field)
    changed = P[before].map(norm) != P[after].map(norm)
    ex = lambda m: P.loc[m, [before, after, "method_g"]].astype(str).drop_duplicates().head(3).values.tolist()
    return dict(n=len(P), changed=int(changed.sum()), acc_before=float(a.mean()), acc_after=float(b.mean()),
                fixed=int((~a & b).sum()), broken=int((a & ~b).sum()),
                changed_still_wrong=int((changed & ~a & ~b).sum()), changed_still_right=int((changed & a & b).sum()),
                fixed_examples=ex(~a & b), broken_examples=ex(a & ~b))

def stage_attribution(P, accepted_pairs=None):
    out = {}
    fields = ("method (normalized)", "method (combined)")
    for name, Q in (("all matched claims", P), ("matched accepted claims", P[P.accepted] if accepted_pairs is None else accepted_pairs)):
        out[name] = {"identify": {f: transition(Q, "method_extracted", "method_before_review", f) for f in fields}}
        if Q.review_renamed.any():
            Rn = Q[Q.review_renamed]
            out[name]["review renames"] = {f: transition(Rn, "method_before_review", "method", f) for f in fields}
    return out

def verifier_audit(claims, P):
    V = claims[claims.verdict_status.notna()]
    if V.empty:
        return None
    ok = P.set_index("claim_id")
    matched = V.claim_id.isin(ok.index)
    correct = matched & V.claim_id.map(ok["ok:joint (combined)"]).fillna(False).astype(bool)
    bad, flagged, refuted = ~correct, V.verdict_status != "accepted", V.verdict_status == "refuted"
    out = dict(n_verified=len(V), n_extraneous=int((~matched).sum()), n_matched_wrong=int((matched & ~correct).sum()),
               n_matched_correct=int(correct.sum()),
               flag=dict(P=rate_ci((flagged & bad).sum(), flagged.sum()), R=rate_ci((flagged & bad).sum(), bad.sum())),
               refute=dict(P=rate_ci((refuted & bad).sum(), refuted.sum()), R=rate_ci((refuted & bad).sum(), bad.sum())),
               flag_rate={"extraneous": rate_ci((flagged & ~matched).sum(), (~matched).sum()),
                          "matched, some field wrong": rate_ci((flagged & matched & ~correct).sum(), (matched & ~correct).sum()),
                          "matched, all fields correct (false flag)": rate_ci((flagged & correct).sum(), correct.sum())})
    by = {}
    Vm = V[matched]
    for e in sorted({x for l in V.verdict_errors for x in l}):
        named = V.verdict_errors.map(lambda l, e=e: e in l)
        row = dict(named=int(named.sum()), on_extraneous=int((named & ~matched).sum()),
                   on_matched_correct=int((named & correct).sum()))
        f = err_fields().get(e)
        if f:
            wrong = ~Vm.claim_id.map(ok[f"ok:{f}"]).fillna(True).astype(bool)
            nm = named[matched]
            row.update(field=f, precision_vs_gold=rate_ci((nm & wrong).sum(), nm.sum()),
                       recall_vs_gold=rate_ci((nm & wrong).sum(), wrong.sum()))
        by[e] = row
    for e, f in err_fields().items():
        if e not in by:
            wrong = ~Vm.claim_id.map(ok[f"ok:{f}"]).fillna(True).astype(bool)
            by[e] = dict(named=0, field=f, recall_vs_gold=rate_ci(0, wrong.sum()))
    out["by_error"] = by
    return out

def checks_audit(claims, P):
    F = claims[~claims.passed_checks]
    if F.empty:
        return None
    m_ids = set(P.claim_id)
    by = {}
    for name in sorted({c for l in F.failed_checks for c in l}):
        g = F[F.failed_checks.map(lambda l, n=name: n in l)]
        k = int(g.claim_id.isin(m_ids).sum())
        by[name] = dict(n=len(g), valid_cells=k, extraneous=len(g) - k, precision=(len(g) - k) / len(g))
    k = int(F.claim_id.isin(m_ids).sum())
    return dict(n_failed=len(F), valid_cells=k, precision=rate_ci(len(F) - k, len(F)), by_check=by)

CLAIM_STRATA = {"backbone source (identify)": "backbone_source", "aggregate cell": "is_aggregate",
                "official protocol": "protocol_official", "multi-score cell (part > 0)": "multi_score",
                "under a row block": "in_row_block", "verifier": "verifier_seen"}

def claim_strata(A, P):
    if A.empty:
        return {}
    ok = P.set_index("claim_id")
    A = A.assign(multi_score=A.part > 0, in_row_block=A.row_block != "", matched=A.claim_id.isin(ok.index),
                 verifier_seen=np.where(A.verify_skipped, "skipped", np.where(A.verdict_status.notna(), "verified", "none")))
    out = {}
    for lab, c in CLAIM_STRATA.items():
        if A[c].nunique(dropna=False) < 2:
            continue
        rows = []
        for v, g in A.groupby(c, dropna=False):
            m = g[g.matched]
            acc = lambda f: float(ok.loc[m.claim_id, f"ok:{f}"].astype(bool).mean()) if len(m) else np.nan
            rows.append({"value": str(v), "n": len(g), "n_matched": len(m), "precision_cell": float(g.matched.mean()),
                         "method (combined)": acc("method (combined)"), "backbone (normalized)": acc("backbone (normalized)"),
                         "joint (combined)": acc("joint (combined)")})
        out[lab] = rows
    return out

def review_eval(claims, P):
    Rv = claims[claims.review_decision.notna()].copy()
    m_ids = set(P.claim_id)
    Rv["truth"] = np.where(Rv.claim_id.isin(m_ids), "keep (matches gold)", "drop (extraneous)")
    Rv["correct"] = (Rv.review_decision == "accept") == Rv.claim_id.isin(m_ids)
    def by(col):
        return {str(k): dict(n=len(g), accuracy=rate_ci(g.correct.sum(), len(g)),
                             decisions=g.review_decision.value_counts().to_dict())
                for k, g in Rv.groupby(Rv[col].astype(object).where(Rv[col].notna(), "?"))}
    jc = P.set_index("claim_id")["ok:joint (combined)"].astype(bool)
    acc_keep = Rv[(Rv.review_decision == "accept") & Rv.claim_id.isin(m_ids)]
    scope = Rv[Rv.protocol_official | Rv.claim_id.isin(m_ids)]
    return dict(
        n=len(Rv), accuracy=rate_ci(Rv.correct.sum(), len(Rv)),
        official=dict(n=len(scope), accuracy=rate_ci(scope.correct.sum(), len(scope)), out_of_scope=len(Rv) - len(scope)),
        confusion=pd.crosstab(Rv.truth, Rv.review_decision).to_dict(),
        valid_cells_rejected=int(((Rv.review_decision == "reject") & Rv.claim_id.isin(m_ids)).sum()),
        extraneous_accepted=int(((Rv.review_decision == "accept") & ~Rv.claim_id.isin(m_ids)).sum()),
        accepted_valid_all_fields_correct=rate_ci(acc_keep.claim_id.map(jc).fillna(False).sum(), len(acc_keep)),
        renames=int(Rv.review_renamed.sum()),
        by_reviewer=by("review_by"), by_queue=by("review_queue"), by_pipeline_status=by("status_pipeline"),
        workload=dict(needs_review_before=int((claims.status_pipeline == "needs_review").sum()),
                      needs_review_after=int((claims.status == "needs_review").sum())))

def usage_cost(u):
    if not u:
        return None
    t = u.get("total") or {}
    groups = [x for s in (u.get("stages") or {}).values() for x in (s.get("models") or {}).values()] \
        or list((u.get("models") or {}).values())
    est, unpriced = 0.0, 0
    for x in groups:
        hits, paid = x.get("cache_hits", 0), x.get("calls", 0) - x.get("cache_hits", 0)
        est += x.get("cost_usd", 0.0)
        if hits and paid > 0:
            est += x.get("cost_usd", 0.0) / paid * hits
        elif hits:
            unpriced += hits
    stages = {k: dict(cost_usd=s.get("cost_usd", 0.0), calls=s.get("calls", 0), cache_hits=s.get("cache_hits", 0),
                      tokens=s.get("prompt_tokens", 0) + s.get("completion_tokens", 0))
              for k, s in (u.get("stages") or {}).items()}
    return dict(billed_usd=t.get("cost_usd", 0.0), calls=t.get("calls", 0), cache_hits=t.get("cache_hits", 0),
                prompt_tokens=t.get("prompt_tokens", 0), completion_tokens=t.get("completion_tokens", 0),
                est_uncached_usd=est, unpriced_cached_calls=unpriced, stages=stages)

def cost_eval(info, counts, seen):
    pipe = usage_cost(info["usage"])
    review = usage_cost(info["agent_usage"])
    if pipe is None and review is None:
        return None
    parts = [x for x in (pipe, review) if x]
    billed = sum(x["billed_usd"] for x in parts); est = sum(x["est_uncached_usd"] for x in parts)
    tp = lambda s, lv: int(counts[(s, lv)][:, 0].sum()) if counts.get((s, lv)) is not None else 0
    out = dict(pipeline=pipe, review=review, billed_usd=billed, est_uncached_usd=est,
               lower_bound=any(x["unpriced_cached_calls"] for x in parts),
               tp_cell=tp("accepted claims", "cell"), tp_all_fields=tp("accepted claims", "cell+all fields (combined)"),
               tp_published_all_fields=tp("published claims", "cell+all fields (combined)"))
    for k, v in (("per_paper", len(seen)), ("per_correct_cell", out["tp_cell"]),
                 ("per_fully_correct_claim", out["tp_all_fields"])):
        out[f"usd_{k}"] = est / v if v else np.nan
    return out

def effort_eval(info, counts, seen):
    E = info["effort"]
    if not E:
        return None
    df = pd.DataFrame.from_dict(E, orient="index").reindex(seen)
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    frac = num("lines_read") / num("lines_total")
    cnt = counts[("accepted claims", "cell")]
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = pd.Series(np.where(cnt[:, 2] > 0, cnt[:, 0] / cnt[:, 2], np.nan), index=seen)
    ok = frac.notna() & rec.notna()
    rho = spearmanr(frac[ok], rec[ok]) if ok.sum() >= 3 else None
    return dict(papers=len(df), errors=int(df.error.fillna(False).sum()),
                turns_mean=float(num("turns").mean()), turns_median=float(num("turns").median()),
                search_mean=float(num("search").mean()), read_mean=float(num("read").mean()),
                cut_off_turns=int(num("cut_off").fillna(0).sum()),
                frac_read_mean=float(frac.mean()), frac_read_median=float(frac.median()),
                spearman_frac_read_vs_recall=None if rho is None else
                dict(rho=float(rho[0]), p=float(rho[1]), n=int(ok.sum())))

LB_TOPK = 5
LB_METRICS = {
    "at_rank": "Gold entries shown at their true rank",
    "at_rank_named": "↳ and correctly named (method ∧ backbone)",
    "top_k": f"Gold top-{LB_TOPK} entries in the system's top {LB_TOPK}",
    "found": "Gold entries on the right board (any rank)",
}
CORRECT = "correct"
NON_OFFICIAL = "non-official protocol (own board)"

def truthy(x):
    return not is_missing(x) and bool(x)

def board_label(t):
    return " / ".join("–" if is_missing(x) else str(x) for x in t)

def paper_weights(idx, n):
    W = np.zeros((len(idx), n))
    np.add.at(W, (np.repeat(np.arange(len(idx)), idx.shape[1]), idx.ravel()), 1)
    return W

def board_ranks(bd, W):
    Wg = W[:, bd["gp"]]
    grank = 1 + Wg @ bd["g_above"].T
    srank_sys = 1 + W[:, bd["sp"]] @ bd["s_above"].T
    j = bd["j"]
    srank = (np.where(j >= 0, srank_sys[:, np.maximum(j, 0)], np.inf) if srank_sys.shape[1]
             else np.full(grank.shape, np.inf))
    return Wg, grank, srank, srank_sys

def board_parts(bd, W):
    Wg, grank, srank, _ = board_ranks(bd, W)
    shown, hit, top = bd["j"] >= 0, srank == grank, grank <= LB_TOPK
    return {"at_rank": ((Wg * hit).sum(1), Wg.sum(1)),
            "at_rank_named": ((Wg * (hit & bd["named"])).sum(1), Wg.sum(1)),
            "top_k": ((Wg * (top & (srank <= LB_TOPK))).sum(1), (Wg * top).sum(1)),
            "found": ((Wg * shown).sum(1), Wg.sum(1)),
            "rank_shift": ((Wg * np.where(shown, np.abs(np.where(shown, srank, 0) - grank), 0)).sum(1),
                           (Wg * shown).sum(1))}

def leaderboard_eval(claims, P, gold, seen, idx):
    pidx = {p: i for i, p in enumerate(seen)}
    gold = gold.assign(board=[board_label(BENCH["board_of_gold"](g)) for g in gold.itertuples()],
                       s=pd.to_numeric(gold.score, errors="coerce"),
                       m_=gold.method_ref.map(canon_name), b_=gold.backbone.map(canon_name))
    gold["rep"] = gold.groupby(["board", "paper_id", "m_", "b_", "s"], dropna=False).gid.transform("first")
    n_cells = len(gold)
    rep = dict(zip(gold.gid, gold.rep))
    gold = gold[gold.gid == gold.rep]
    g_board = dict(zip(gold.gid, gold.board))
    ok = P.set_index("claim_id")
    scores = claims.score
    if "table" in claims:
        published = claims[claims.published]
        fraction_tables = published.score.between(0, 1).groupby([published.paper_id, published.table]).all()
        scales = [100 if fraction_tables.get(key, False) else 1 for key in zip(claims.paper_id, claims.table)]
        scores = scores * scales
    accepted = claims.assign(board_score=scores).loc[claims.accepted]
    rows = []
    for c in accepted.itertuples():
        gid = rep[ok.at[c.claim_id, "gid"]] if c.claim_id in ok.index else None
        row = dict(claim_id=c.claim_id, paper_id=c.paper_id, gid=gid, method=c.method, backbone=c.backbone,
                   score=c.board_score, named=False, non_official=not c.protocol_official)
        if gid is not None and all(truthy(ok.at[c.claim_id, f"ok:{f}"]) for f in BENCH["board_fields"]):
            row.update(kind=CORRECT, board=g_board[gid],
                       named=truthy(ok.at[c.claim_id, "ok:method (combined)"])
                             and truthy(ok.at[c.claim_id, "ok:backbone (normalized)"]))
        elif not c.protocol_official:
            row.update(kind=NON_OFFICIAL, board=None)
        else:
            row.update(kind="misfiled (gold cell of another board)" if gid is not None else "no gold cell",
                       board=board_label(BENCH["board_of_claim"](c)))
        rows.append(row)
    S = pd.DataFrame(rows, columns=["claim_id", "paper_id", "gid", "method", "backbone", "score", "named", "non_official",
                                    "kind", "board"])
    dup = (S.kind == CORRECT) & S.duplicated(["kind", "gid"])
    n_dup = int(dup.sum())
    S = S[~dup].reset_index(drop=True)
    boards = sorted(set(gold.board))
    on_gold = S.board.isin(boards)
    W1, Wb = np.ones((1, len(seen))), paper_weights(idx, len(seen))
    obs, boot = defaultdict(lambda: [0.0, 0.0]), defaultdict(lambda: [np.zeros(len(idx)), np.zeros(len(idx))])
    brows, erows = [], []
    for b in boards:
        g, s = gold[gold.board == b], S[S.board == b]
        pos = {x: k for k, (x, kind) in enumerate(zip(s.gid, s.kind)) if kind == CORRECT}
        j = np.array([pos.get(x, -1) for x in g.gid])
        gs, ss = g.s.to_numpy(float), s.score.to_numpy(float)
        bd = dict(gp=g.paper_id.map(pidx).to_numpy(), sp=s.paper_id.map(pidx).to_numpy(dtype=int),
                  g_above=(gs[None, :] > gs[:, None]).astype(float), s_above=(ss[None, :] > ss[:, None]).astype(float),
                  j=j, named=np.array([bool(s.named.iloc[k]) if k >= 0 else False for k in j]))
        for k, (num, den) in board_parts(bd, W1).items():
            obs[k][0] += num[0]; obs[k][1] += den[0]
        for k, (num, den) in board_parts(bd, Wb).items():
            boot[k][0] += num; boot[k][1] += den
        _, grank, srank, srank_sys = (x[0] for x in board_ranks(bd, W1))
        g_rank = dict(zip(g.gid, grank))
        top = np.flatnonzero(srank_sys == 1) if len(s) else []
        leader_ok = len(top) > 0 and all(s.kind.iloc[k] == CORRECT and g_rank[s.gid.iloc[k]] == 1 for k in top)
        n_intr = int((s.kind != CORRECT).sum())
        brows.append(dict(board=b, n_gold=len(g), n_system=len(s), n_correct=len(pos), n_intruders=n_intr,
                          at_rank=float((srank == grank).mean()), leader_correct=bool(leader_ok),
                          led_by_intruder=any(s.kind.iloc[k] != CORRECT for k in top)))
        for i, gr in enumerate(g.itertuples()):
            k = j[i]
            erows.append(dict(board=b, entry="gold", gid=gr.gid, claim_id=s.claim_id.iloc[k] if k >= 0 else None,
                              paper_id=gr.paper_id, method=gr.method_ref, backbone=gr.backbone, score=gs[i],
                              gold_rank=int(grank[i]), system_rank=int(srank[i]) if k >= 0 else None,
                              named=bool(bd["named"][i])))
        for k in np.flatnonzero(s.kind.to_numpy() != CORRECT):
            x = s.iloc[k]
            erows.append(dict(board=b, entry=x.kind, gid=x.gid, claim_id=x.claim_id, paper_id=x.paper_id,
                              method=x.method, backbone=x.backbone, score=x.score, gold_rank=None,
                              system_rank=int(srank_sys[k]), named=False))
    BR = pd.DataFrame(brows, columns=["board", "n_gold", "n_system", "n_correct", "n_intruders", "at_rank",
                                      "leader_correct", "led_by_intruder"])
    with np.errstate(invalid="ignore", divide="ignore"):
        vec = {k: boot[k][0] / boot[k][1] for k in boot}
    rate = lambda k: obs[k][0] / obs[k][1] if obs[k][1] else np.nan
    off = S[S.kind != NON_OFFICIAL]
    n_correct = int((off.kind == CORRECT).sum())
    intr = off[(off.kind != CORRECT) & on_gold[off.index]]
    out = dict(
        n_boards=len(boards), n_gold_entries=len(gold), n_gold_cells=n_cells, n_accepted=len(S) + n_dup,
        n_duplicate_rows=n_dup,
        n_non_official=int((S.kind == NON_OFFICIAL).sum()),
        n_non_official_scored=int((S.non_official & (S.kind == CORRECT)).sum()),
        n_on_gold_boards=int(on_gold.sum()), n_correct=n_correct,
        intruders_on_gold_boards=intr.kind.value_counts().to_dict(),
        board_precision=rate_ci(n_correct, n_correct + len(intr)),
        n_on_boards_gold_lacks=int(((off.kind != CORRECT) & ~on_gold[off.index]).sum()),
        n_boards_gold_lacks=int(off[~on_gold[off.index]].board.nunique()),
        **{k: dict(rate=rate(k), ci=ci(vec[k])) for k in LB_METRICS},
        mean_rank_shift=rate("rank_shift"),
        leaders=rate_ci(int(BR.leader_correct.sum()), len(BR)),
        boards_led_by_intruder=int(BR.led_by_intruder.sum()),
        boards_without_entries=int((BR.n_system == 0).sum()))
    return out, {k: vec[k] for k in LB_METRICS}, BR, pd.DataFrame(erows)

DIFFICULTY = ["gold result cells", "result tables (gold)", "tables in the paper", "paper length (source lines)"]
DIFF_INDEX = "difficulty index"
_SOURCE_STATS = {}

def source_stats(paper_id):
    if paper_id not in _SOURCE_STATS:
        stats = (np.nan, np.nan)
        try:
            from bmon.latex import ARXIV_CACHE, load_source
            d = ROOT / ARXIV_CACHE / paper_id.split(":", 1)[-1].replace("/", "_")
            if d.exists():
                src = load_source(d)
                stats = (len(re.findall(r"\\begin\{(?:sideways|wrap)?table\*?\}", src)), len(src.splitlines()))
        except Exception:  # noqa: BLE001
            pass
        _SOURCE_STATS[paper_id] = stats
    return _SOURCE_STATS[paper_id]

def paper_features(gold, keep):
    rows = []
    for p in sorted(keep):
        g = gold[gold.paper_id == p]
        n_tab, n_lines = source_stats(p)
        rows.append({"paper_id": p, "gold result cells": len(g), "result tables (gold)": int(g.printed_label.nunique()),
                     "tables in the paper": n_tab, "paper length (source lines)": n_lines})
    F = pd.DataFrame(rows, columns=["paper_id", *DIFFICULTY]).set_index("paper_id")
    F[DIFF_INDEX] = F[DIFFICULTY].rank(pct=True).mean(axis=1)
    return F

DIFF_LEVELS = {"cell": "cell", "all fields (combined)": "cell+all fields (combined)"}

def difficulty_eval(F, counts, seen):
    pidx = {p: i for i, p in enumerate(seen)}
    rows = np.array([pidx[p] for p in F.index], int)
    C = {k: counts[("accepted claims", lv)][rows] for k, lv in DIFF_LEVELS.items()}
    pp = F.copy()
    for k, c in C.items():
        pp[f"F1 {k}"] = np.where(c[:, 1] + c[:, 2] > 0, 2 * c[:, 0] / np.maximum(c[:, 1] + c[:, 2], 1), np.nan)
    splits = {}
    for feat in [DIFF_INDEX, *DIFFICULTY]:
        x = F[feat].to_numpy(float)
        has = ~np.isnan(x)
        if has.sum() < 2:
            continue
        med = float(np.median(x[has]))
        easy, hard = has & (x <= med), has & (x > med)
        if not easy.any() or not hard.any():
            continue
        d = dict(median=med, easier=list(F.index[easy]), harder=list(F.index[hard]), halves={}, spearman={})
        for half, m in (("easier", easy), ("harder", hard)):
            d["halves"][half] = {k: dict(zip(("P", "R", "F1"), prf_from(c[m]))) for k, c in C.items()}
        for k in C:
            y = pp[f"F1 {k}"].to_numpy(float); okm = has & ~np.isnan(y)
            r = spearmanr(x[okm], y[okm]) if okm.sum() >= 3 and np.ptp(x[okm]) and np.ptp(y[okm]) else None
            d["spearman"][k] = None if r is None else dict(rho=float(r[0]), p=float(r[1]), n=int(okm.sum()))
        splits[feat] = d
    return dict(features=DIFFICULTY, per_paper=pp.reset_index().to_dict("records"), splits=splits)

def per_paper_cols():
    return ["method (normalized)", "method (combined)", "backbone (normalized)", "location (table)", "location (cell)",
            *BENCH["key_fields"], "joint (normalized)", "joint (combined)"]

def evaluate(run_dir, seen):
    claims, info = load_run(run_dir)
    gold, keep_papers = load_gold(seen)
    GOLD_METHOD_TOKENS.clear()
    GOLD_METHOD_TOKENS.update({p: [id_tokens(m) for m in ms] for p, ms in gold.groupby("paper_id").method_ref})
    cache = {}
    def pairs(frame):
        key = tuple(zip(frame.claim_id, frame.method))
        if key not in cache:
            cache[key] = add_fields(match(frame, gold, seen))
        return cache[key]

    P = pairs(claims)
    accepted_pairs = pairs(claims[claims.accepted])
    systems = systems_of(claims, set(accepted_pairs.claim_id))
    stage_pairs = {}
    for name, frame in systems.items():
        if name == OFFICIAL:
            stage_pairs[name] = accepted_pairs
            continue
        if name in ("all claims", "passed checks", "verifier accepted", "verifier published"):
            frame = systems[name] = frame.assign(method=frame.method_before_review)
        stage_pairs[name] = pairs(frame)
    def same_predictions(a, b):
        return systems[a][["claim_id", "method"]].equals(systems[b][["claim_id", "method"]])

    idx = np.random.default_rng(SEED).integers(0, len(seen), size=(B, len(seen)))
    out = OUT / info["name"]; out.mkdir(parents=True, exist_ok=True)
    R = {"run": info["name"], "run_dir": info["path"], "kind": info["kind"], "n_papers": len(seen), "n_gold_cells": len(gold),
         "n_claims": len(claims), "n_accepted": int(claims.accepted.sum()), "n_published": int(claims.published.sum()),
         "status_counts": claims.status.value_counts().to_dict(),
         "status_counts_pipeline": claims.status_pipeline.value_counts().to_dict(),
         "verifier": info["verifier"], "reviews": info["reviews"], "manifest": info["manifest"]}
    pidx = {p: i for i, p in enumerate(seen)}
    n_gold_pp = np.bincount(gold.paper_id.map(pidx), minlength=len(seen))

    def per_paper(ids, S):
        tp = np.bincount(S[S.claim_id.isin(ids)].paper_id.map(pidx), minlength=len(seen))
        pr = np.bincount(S.paper_id.map(pidx), minlength=len(seen))
        return np.c_[tp, pr, n_gold_pp]

    y = np.array([p in keep_papers for p in seen])
    preds = {">=1 claim": set(claims.paper_id), ">=1 accepted claim": set(claims[claims.accepted].paper_id),
             ">=1 published claim": set(claims[claims.published].paper_id), **info["paper_flags"]}
    d1 = {}
    for name, pos in preds.items():
        yhat = np.array([p in pos for p in seen])
        tp, fp, fn, tn = (y & yhat).sum(), (~y & yhat).sum(), (y & ~yhat).sum(), (~y & ~yhat).sum()
        Pp = tp / (tp + fp) if tp + fp else np.nan; Rp = tp / (tp + fn)
        n_keep, n_drop = int(y.sum()), int((~y).sum())
        Pd = tn / (tn + fn) if tn + fn else np.nan; Rd = tn / n_drop if n_drop else np.nan
        Fk = 2 * tp / (2 * tp + fp + fn) if n_keep else np.nan
        Fd = 2 * tn / (2 * tn + fn + fp) if n_drop else np.nan
        d1[name] = dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), P=Pp, R=Rp,
                        keep_acc=tp / n_keep, keep_ci=wilson(int(tp), n_keep), n_keep=n_keep,
                        drop_acc=tn / n_drop if n_drop else np.nan, drop_ci=wilson(int(tn), n_drop), n_drop=n_drop,
                        acc_ci=wilson(int(tp + tn), len(seen)),
                        drop_P=Pd, drop_R=Rd, drop_F1=Fd, macro_F1=(Fk + Fd) / 2,
                        balanced_acc=(tp / n_keep + (tn / n_drop if n_drop else np.nan)) / 2,
                        F1=Fk, acc=float((y == yhat).mean()),
                        false_keep=[p for p in seen if p in pos and p not in keep_papers],
                        false_drop=[p for p in seen if p in keep_papers and p not in pos])
    R["dim1_paper_relevance"] = d1
    R["dim1_keep_papers"] = sorted(keep_papers)

    R["systems"] = {s: dict(n=len(S), same_as=next((t for t in SYSTEMS[:i] if same_predictions(t, s)),
                                                   None)) for i, (s, S) in enumerate(systems.items())}
    det, counts = [], {}
    for sname, S in systems.items():
        available = stage_pairs[sname]
        for lname, f in LEVELS.items():
            if f == "location (cell)" and (info["kind"] != "harness" or gold.row.isna().all()):
                det.append(dict(system=sname, level=lname, na=True)); counts[(sname, lname)] = None; continue
            ids = set(available.loc[available[f"ok:{f}"].fillna(False).astype(bool), "claim_id"])
            cnt = per_paper(ids, S); counts[(sname, lname)] = cnt
            p_, r_, f_ = prf_from(cnt); bP, bR, bF = prf_boot(cnt, idx)
            m = cnt[:, 2] > 0
            with np.errstate(invalid="ignore", divide="ignore"):
                mp = np.where(cnt[m, 1] > 0, cnt[m, 0] / np.maximum(cnt[m, 1], 1), 0.0); mr = cnt[m, 0] / cnt[m, 2]
            mf = float(np.where(mp + mr > 0, 2 * mp * mr / np.maximum(mp + mr, 1e-12), 0).mean())
            lopo = {p: prf_from(np.delete(cnt, k, 0))[2] for k, p in enumerate(seen) if cnt[k, 1] or cnt[k, 2]}
            infl = {p: round(100 * (v - f_), 1) for p, v in lopo.items() if abs(v - f_) > 0.05}
            det.append(dict(system=sname, level=lname, n_pred=int(cnt[:, 1].sum()), tp=int(cnt[:, 0].sum()),
                            n_gold=int(cnt[:, 2].sum()), P=p_, P_ci=ci(bP), R=r_, R_ci=ci(bR), F1=f_, F1_ci=ci(bF),
                            macro_F1=mf, lopo_F1_range=(min(lopo.values()), max(lopo.values())),
                            influential_papers=infl, na=False))
    R["dim2_detection"] = det

    ladder = []
    for s, ref, step in LADDER:
        same = ref is not None and same_predictions(s, ref)
        row = {"system": s, "compared_with": ref, "step": step, "n": len(systems[s]), "no_change": same}
        for lv in LADDER_LEVELS:
            c = counts[(s, lv)]
            if c is None:
                continue
            row[lv] = dict(zip(("P", "R", "F1"), prf_from(c)))
            if ref is not None and counts[(ref, lv)] is not None and not same:
                row[f"delta {lv}"] = paired_prf(c, counts[(ref, lv)], idx)
        ladder.append(row)
    R["pipeline_ladder"] = ladder

    fields = []
    for sname in systems:
        PS = stage_pairs[sname]
        for f in list(FIELD_DEFS) + JOINTS + list(DIAG_FIELDS):
            v = PS[f"ok:{f}"]; valid = v.notna()
            if valid.sum() == 0:
                fields.append(dict(system=sname, field=f, n=0, acc=np.nan, ci=(np.nan, np.nan),
                                   diagnostic=f in DIAG_FIELDS)); continue
            pi = PS[valid].paper_id.map(pidx)
            num = np.bincount(pi, weights=v[valid].astype(float), minlength=len(seen))
            den = np.bincount(pi, minlength=len(seen)).astype(float)
            fields.append(dict(system=sname, field=f, n=int(den.sum()), acc=num.sum() / den.sum(),
                               ci=ci(ratio_boot(num, den, idx)), diagnostic=f in DIAG_FIELDS))
    R["dim2_fields"] = fields
    R["match_diagnostics"] = dict(n_pairs=len(P), ambiguous=int(P.ambiguous.sum()),
                                  alias_table=str(ALIAS_CSV) if ALIASES else None)
    PA = accepted_pairs.copy()
    R["subset_confusion_accepted"] = pd.crosstab(PA.subset, PA.subset_raw.fillna("∅")).to_dict()

    gid2c = dict(zip(P.gid, P.claim_id))
    gold["found_accepted"] = gold.gid.isin(PA.gid)
    gold["found_accepted_joint"] = gold.gid.isin(PA.loc[PA["ok:joint (normalized)"].astype(bool), "gid"])
    R["dim2_stratified_recall_accepted"] = {
        col: gold.groupby(col, dropna=False).agg(n=("gid", "size"), recall_cell=("found_accepted", "mean"),
                                                 recall_joint=("found_accepted_joint", "mean"))
                 .reset_index().astype({col: str}).to_dict("records")
        for col in BENCH["stratify"]}
    cidx = claims.set_index("claim_id")
    def fate(g):
        if g.found_accepted:
            return "accepted, all fields correct" if g.found_accepted_joint else "accepted, some field wrong"
        cid = gid2c.get(g.gid)
        if cid is None:
            return "not extracted" + ("" if (claims.paper_id == g.paper_id).any() else " (paper has 0 claims)")
        c = cidx.loc[cid]
        if not c.accepted:
            return f"extracted, {c.status}"
        return "unmatched among accepted claims"
    gold["fate"] = gold.apply(fate, axis=1)
    R["gold_fate"] = gold.fate.value_counts().to_dict()

    bd, pp_rows = {}, []
    for f, (fn, hcol, gcol) in BREAKDOWN.items():
        P[f"err:{f}"] = [fn(r) for r in P.itertuples()]
        PA[f"err:{f}"] = [fn(r) for r in PA.itertuples()]
        vc = PA[f"err:{f}"].value_counts()
        bd[f] = {"n": len(PA), "categories": vc.to_dict(),
                 "examples": {cat: [[show(v) for v in ex] for ex in PA.loc[PA[f"err:{f}"] == cat, [hcol, gcol]]
                                    .drop_duplicates().head(3).values.tolist()]
                              for cat in vc.index if not cat.startswith(CORRECT_PREFIX) and hcol}}
    R["dim2_field_breakdown"] = bd
    okcols = per_paper_cols()
    for pid, grp in PA.groupby("paper_id"):
        row = {"paper_id": pid, "n": len(grp)}
        for c in okcols:
            v = grp[f"ok:{c}"].dropna()
            row[c] = float(v.astype(bool).mean()) if len(v) else np.nan
        pp_rows.append(row)
    R["dim2_field_by_paper"] = pp_rows

    R["dim3_leaderboard"], lb_vec, lb_boards, lb_entries = leaderboard_eval(claims, PA, gold, seen, idx)
    counts.update({("leaderboard", k): v for k, v in lb_vec.items()})

    R["dim4_difficulty"] = difficulty_eval(paper_features(gold, keep_papers), counts, seen)

    R["stage_attribution"] = stage_attribution(P, PA)

    R["verifier_audit"] = verifier_audit(claims, stage_pairs["all claims"])
    R["checks_audit"] = checks_audit(claims, stage_pairs["all claims"])

    R["claim_strata_accepted"] = claim_strata(claims[claims.accepted], PA)

    R["dim5_review"] = review_eval(claims, P) if claims.review_decision.notna().any() else None

    R["dim6_cost"] = cost_eval(info, counts, seen)
    R["effort"] = effort_eval(info, counts, seen)

    cols = ["paper_id", "claim_id", "gid", "status", "ambiguous", "score_str", "score_g", "method", "method_g",
            "method_ref", "backbone", "backbone_g", "version", "version_g", "table", "printed_label", "row", "row_g", "col", "col_g",
            "subset_raw", "subset_norm", "subset", "split", "agent_type", "agent_type_g", "origin", "origin_g",
            "decision",
            "status_pipeline", "method_extracted", "method_before_review", "review_decision", "review_by",
            "verdict_status", "verdict_errors", "backbone_source", "protocol", "is_aggregate", "part", "row_block"] \
        + [c for c in P.columns if c.startswith("ok:")] + [c for c in P.columns if c.startswith("err:")]
    if "version" not in BREAKDOWN:
        cols = [c for c in cols if c not in ("version", "version_g", "split")]
    if len(P):
        P["ok_before_review:method (normalized)"] = ok_with(P, "method_before_review", "method (normalized)")
        cols.append("ok_before_review:method (normalized)")
    P[[c for c in cols if c in P.columns]].to_csv(out / "matched_pairs.csv", index=False)
    PA[[c for c in cols if c in PA]].to_csv(out / "accepted_pairs.csv", index=False)
    claims[~claims.claim_id.isin(P.claim_id)][[
        "paper_id", "claim_id", "status", "decision", "method", "score_str", "subset_raw", "metric", "table", "excerpt",
        "status_pipeline", "verdict_status", "verdict_errors", "failed_checks", "protocol", "is_aggregate",
        "review_decision"]].to_csv(out / "extraneous_claims.csv", index=False)
    lb_boards.to_csv(out / "leaderboard_boards.csv", index=False)
    lb_entries.to_csv(out / "leaderboard_entries.csv", index=False)
    pd.DataFrame(R["dim4_difficulty"]["per_paper"]).to_csv(out / "difficulty_by_paper.csv", index=False)
    gold[gold.fate != "accepted, all fields correct"][["paper_id", "printed_label", "row", "col", "method", "backbone",
        *BENCH["extra_gold_cols"], "score", "subset", "origin", "is_ablation", "fate"]].to_csv(out / "missed_or_wrong_gold.csv", index=False)
    acc_by_paper = (pd.DataFrame(pp_rows, columns=["paper_id", "n", *okcols]).drop(columns="n")
                    .rename(columns={c: f"acc:{c}" for c in okcols}))
    pp = pd.DataFrame({"paper_id": seen, "gold_keep": y, "n_gold": n_gold_pp,
                       "n_claims": np.bincount(claims.paper_id.map(pidx), minlength=len(seen)),
                       "n_accepted": counts[("accepted claims", "cell")][:, 1],
                       "tp_cell_accepted": counts[("accepted claims", "cell")][:, 0],
                       "tp_joint_norm_accepted": counts[("accepted claims", "cell+all fields (normalized)")][:, 0],
                       "tp_joint_comb_accepted": counts[("accepted claims", "cell+all fields (combined)")][:, 0]})
    papers_usage = defaultdict(Counter)
    for usage in (info["usage"], info["agent_usage"]):
        for pid, tally in ((usage or {}).get("papers") or {}).items():
            if pid in pidx:
                papers_usage[pid].update(tally)
    if papers_usage:
        pp["cost_usd_billed"] = [papers_usage.get(p, {}).get("cost_usd", 0.0) for p in seen]
        pp["llm_calls"] = [papers_usage.get(p, {}).get("calls", 0) for p in seen]
    if info["effort"]:
        ef = pd.DataFrame.from_dict(info["effort"], orient="index").add_prefix("agent_")
        pp = pp.merge(ef, left_on="paper_id", right_index=True, how="left")
    pp.merge(acc_by_paper, on="paper_id", how="left").to_csv(out / "per_paper.csv", index=False)
    for stale in ("dim2_field_errors.csv", "dim4_decisions.csv"):
        (out / stale).unlink(missing_ok=True)
    (out / "summary.json").write_text(json.dumps(json_ready(R), indent=2, allow_nan=False) + "\n")
    return R, counts

def paired(c1, c2, n):
    idx = np.random.default_rng(SEED + 1).integers(0, n, size=(B, n))
    d = prf_boot(c1, idx)[2] - prf_boot(c2, idx)[2]
    d = d[~np.isnan(d)]
    obs = prf_from(c1)[2] - prf_from(c2)[2]
    return obs, ci(d), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))

def paired_vec(v1, v2, obs1, obs2):
    d = np.asarray(v1) - np.asarray(v2); d = d[~np.isnan(d)]
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
    return obs1 - obs2, ci(d), p

def fmt_delta(obs, c, p):
    return "–" if obs != obs else f"{100 * obs:+.1f} [{100 * c[0]:+.1f}, {100 * c[1]:+.1f}], p={p:.2f}"

def pct(x): return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"
def pci(c): return f"[{pct(c[0])}, {pct(c[1])}]"
def short(p): return p.split(":")[1]

def report(results, counts, seen):
    labels = {"final_results/harness_agent": "Benchmark Monitor", "final_results/harness": "Harness",
              "final_results/baseline_one_shot": "Baseline one-shot",
              "final_results/baseline_single_agent": "Baseline single-agent"}
    results = [dict(r, run=labels.get(r["run"], r["run"])) for r in results]
    names = [r["run"] for r in results]; r0 = results[0]
    esc = lambda s: str(s).replace("|", r"\|")
    def table(header, rows):
        return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
               ["| " + " | ".join(esc(c) for c in row) + " |" for row in rows]
    def det(r, level, system="accepted claims"):
        return next(d for d in r["dim2_detection"] if d["system"] == system and d["level"] == level)
    def fld(r, f):
        return next(x for x in r["dim2_fields"] if x["system"] == "accepted claims" and x["field"] == f)
    def frac(k, n): return f"{100 * k / n:.1f}% ({k}/{n})" if n else "–"
    def ids(ps): return ", ".join(map(short, ps))
    def prf3(x): return "N/A" if x.get("na") else f"{pct(x['P'])} / {pct(x['R'])} / {pct(x['F1'])}"

    L = [f"# {BENCH['title']} evaluation", "",
         f"{len(seen)} papers ({len(r0['dim1_keep_papers'])} keep), {r0['n_gold_cells']} gold cells. "
         f"Accepted claims unless noted. [Brackets]: 95% CI, paper-level cluster bootstrap (B={B:,}). "
         "Definitions: `evaluation/METRICS_SPEC.md`. Per-run detail: `<run>/summary.json` and CSVs.", ""]
    status = lambda r: ", ".join(f"{k} {v}" for k, v in r["status_counts"].items() if k != "accepted") or "–"
    L += table(["", *names], [["Kind", *[r["kind"] for r in results]],
                              ["Claims", *[r["n_claims"] for r in results]],
                              ["Accepted", *[r["n_accepted"] for r in results]],
                              ["Published (accepted + needs_review)", *[r["n_published"] for r in results]],
                              ["Not accepted", *[status(r) for r in results]],
                              ["Verifier", *[r["verifier"] for r in results]],
                              ["Review decisions (reviews.json)",
                               *[", ".join(f"{k} {v}" for k, v in r["reviews"].items()) or "–" for r in results]]])

    L += ["", "## 1. Paper relevance", ""]
    RULE = {">=1 accepted claim": "≥1 accepted claim (primary)", ">=1 claim": "≥1 claim"}
    rules = list(dict.fromkeys([">=1 accepted claim", *[k for r in results for k in r["dim1_paper_relevance"]]]))
    def d1(r, k):
        v = r["dim1_paper_relevance"].get(k)
        if v is None: return "–"
        s = f"{v['tp'] + v['tn']}/{v['n_keep'] + v['n_drop']} (keep {v['tp']}/{v['n_keep']}, drop {v['tn']}/{v['n_drop']})"
        errs = ([f"wrongly kept {ids(v['false_keep'])}"] if v["false_keep"] else []) + \
               ([f"wrongly dropped {ids(v['false_drop'])}"] if v["false_drop"] else [])
        return s + ("; " + "; ".join(errs) if errs else "")
    L += table(["Rule", *names], [[RULE.get(k, k), *[d1(r, k) for r in results]] for k in rules])
    L += ["", "Primary rule, keep P / R / F1: " + "; ".join(
        f"{r['run']} {pct(v['P'])} / {pct(v['R'])} / {pct(v['F1'])}"
        for r in results for v in [r["dim1_paper_relevance"][">=1 accepted claim"]]) + "."]

    L += ["", "## 2. Extraction", "", "**Detection**: P / R / F1 over gold cells. A TP is a matched claim with the "
          "level's field correct.", ""]
    def lab(level):
        if level == "cell": return "Cell (score)"
        s = level.replace("cell+", "")
        return s[0].upper() + s[1:] if s.startswith("all fields") else "+ " + s
    def prf(x):
        return "N/A" if x.get("na") else f"{pct(x['P'])} / {pct(x['R'])} / **{pct(x['F1'])}** {pci(x['F1_ci'])}"
    rows = []
    for lv in LEVELS:
        row = [lab(lv), *[prf(det(r, lv)) for r in results]]
        for k in range(1, len(results)):
            a, b = counts[0][("accepted claims", lv)], counts[k][("accepted claims", lv)]
            if a is None or b is None:
                row.append("–")
            else:
                obs, c, p = paired(a, b, len(seen))
                row.append(f"{100 * obs:+.1f} [{100 * c[0]:+.1f}, {100 * c[1]:+.1f}], p={p:.2f}")
        rows.append(row)
    L += table(["Level", *names] + [f"ΔF1 {names[0]} − {n} (paired)" for n in names[1:]], rows)
    ends = ["cell", "cell+all fields (combined)"]
    L += ["",
          "- Combined method matching credits identity tokens in the method and setting. A model named only in the "
          "backbone receives no method credit. Placeholder names also receive no method credit. "
          "All fields (combined) uses it in place of method (normalized).",
          "- All claims (before verification), F1 cell / all fields (combined): " + "; ".join(
              f"{r['run']} {' / '.join(pct(det(r, l, 'all claims')['F1']) for l in ends)}" for r in results) + ".",
          "- Non-official extras out of scope (an accepted non-official-protocol claim that matches no gold cell ranks "
          "on a board of its own, which gold leaves out, so it is dropped instead of counted extraneous; recall is "
          "unchanged), P / R / F1 cell; all fields (combined): " + "; ".join(
              f"{r['run']} {' ; '.join(prf3(det(r, l, OFFICIAL)) for l in ends)} "
              f"({r['systems'][OFFICIAL]['n']} of {r['n_accepted']} accepted)" for r in results) + ".",
          "- Macro-F1 cell / all fields (combined): " + "; ".join(
              f"{r['run']} {' / '.join(pct(det(r, l)['macro_F1']) for l in ends)}" for r in results) + ".",
          "- Leave-one-paper-out F1 (cell): " + "; ".join(
              f"{r['run']} {pct(x['lopo_F1_range'][0])}–{pct(x['lopo_F1_range'][1])}"
              + (f" (influential: {', '.join(f'{short(k)} {v:+.1f}' for k, v in x['influential_papers'].items())})"
                 if x["influential_papers"] else "")
              for r in results for x in [det(r, "cell")]) + "."]

    groups = defaultdict(list)
    for f in [f for f in FIELD_DEFS if f != "score"] + JOINTS:
        base, _, var = f.partition(" (")
        groups[base].append((var.rstrip(")"), f))
    def acc(r, f):
        x = fld(r, f); return "–" if x["n"] == 0 else pct(x["acc"])
    rows = [[base + (f" ({' / '.join(v for v, _ in vs)})" if vs[0][0] else ""),
             *[" / ".join(acc(r, f) for _, f in vs) for r in results]] for base, vs in groups.items()]
    rows += [[f"*{f}* (diagnostic)", *[acc(r, f) for r in results]] for f in DIAG_FIELDS]
    L += ["", "**Field accuracy** (%) on matched accepted claims. Score is correct by construction (it is the "
          "matching key), so score errors show up as lost recall.", ""]
    L += table(["Field", *[f"{r['run']} (n={fld(r, 'score')['n']})" for r in results]], rows)

    rows = []
    for f in BREAKDOWN:
        bds = [r["dim2_field_breakdown"][f] for r in results]
        cats = Counter()
        for b in bds:
            cats.update({k: n for k, n in b["categories"].items() if not k.startswith(CORRECT_PREFIX)})
        for i, (k, _) in enumerate(cats.most_common()):
            ex = next((b["examples"][k][0] for b in bds if b["examples"].get(k)), None)
            rows.append([f if i == 0 else "", k,
                         *[f"{b['categories'][k]} ({100 * b['categories'][k] / b['n']:.0f}%)" if b["categories"].get(k)
                           else "–" for b in bds],
                         f"`{ex[0]}` → `{ex[1]}`" if ex else ""])
    L += ["", "**Field errors** on matched accepted claims (all pairs with categories: `<run>/matched_pairs.csv`).", ""]
    L += table(["Field", "Error", *names, "Example (harness → gold)"], rows)

    strata = [(r["run"], lab, row) for r in results for lab, rows_ in r["claim_strata_accepted"].items() for row in rows_]
    if strata:
        L += ["", "**Accepted claims by claim attribute**: precision = share matching a gold cell; field accuracy on "
              "the matched ones (%).", ""]
        L += table(["Run", "Attribute", "Value", "n", "Precision", "Method (comb.)", "Backbone (norm.)", "All fields (comb.)"],
                   [[run if i == 0 or strata[i - 1][0] != run else "", lab, x["value"], x["n"], pct(x["precision_cell"]),
                     pct(x["method (combined)"]), pct(x["backbone (normalized)"]), pct(x["joint (combined)"])]
                    for i, (run, lab, x) in enumerate(strata)])

    ORDER = ["accepted, all fields correct", "accepted, some field wrong"]
    fates = sorted({k for r in results for k in r["gold_fate"]}, key=lambda k: (k not in ORDER, ORDER.index(k) if k in ORDER else 0, k))
    L += ["", "**Gold-cell fate** (all fields = normalized):", ""]
    L += table(["Fate", *names], [[k, *[r["gold_fate"].get(k, 0) for r in results]] for k in fates])

    lb = lambda r: r["dim3_leaderboard"]
    L += ["", "## 3. Leaderboard quality", "",
          f"The official leaderboards rebuilt from gold and from each run's accepted claims: one board per "
          f"{' × '.join(BENCH['board_fields'])} (gold's partitions), entries ranked by score with competition ranks. "
          "A system entry is correct when its claim matches a gold cell and the board fields are right; any other "
          "accepted official-protocol claim is an intruder on the board its own fields name. *True rank*: the gold entry "
          "is on the system's board at the rank it has on gold's, so a missing entry above it or an intruder above it "
          "both count against it. Identical entries (same paper, method, backbone and score: a row a paper repeats "
          "across tables) collapse to one. Gold has no protocol facet and transcribes some non-official cells "
          "(subsamples, a substitute judge), so a claim matching a gold cell stands for it whatever its protocol label; "
          "a non-official-protocol claim that matches none ranks on a board of its own and is not scored. "
          f"Δ: paired difference {names[0]} − run (cluster bootstrap over papers). Per board: "
          "`<run>/leaderboard_boards.csv`; per entry: `<run>/leaderboard_entries.csv`.", ""]
    rows = [["Boards (gold) / without any system entry",
             *[f"{lb(r)['n_boards']} / {lb(r)['boards_without_entries']}" for r in results]],
            ["Gold entries (gold cells) / accepted claims on official boards",
             *[f"{lb(r)['n_gold_entries']} ({lb(r)['n_gold_cells']}) / {lb(r)['n_accepted'] - lb(r)['n_non_official']}"
               for r in results]],
            ["Non-official-protocol claims: matching a gold cell (scored on its board) / not scored",
             *[f"{lb(r)['n_non_official_scored']} / {lb(r)['n_non_official']}" for r in results]]]
    deltas = []
    for k, lab_ in LB_METRICS.items():
        rows.append([lab_, *[f"{pct(lb(r)[k]['rate'])} {pci(lb(r)[k]['ci'])}" for r in results]])
        deltas.append([lab_, *[fmt_delta(*paired_vec(counts[0][("leaderboard", k)], counts[i][("leaderboard", k)],
                                                     lb(results[0])[k]["rate"], lb(results[i])[k]["rate"]))
                               for i in range(1, len(results))]])
    rows += [["Mean rank shift of the gold entries shown (places)",
              *[f"{lb(r)['mean_rank_shift']:.2f}" if lb(r)["mean_rank_shift"] == lb(r)["mean_rank_shift"] else "–"
                for r in results]],
             ["Boards whose leader is right (Wilson CI)", *[wci(lb(r)["leaders"]) for r in results]],
             ["Boards led by an intruder", *[lb(r)["boards_led_by_intruder"] for r in results]],
             ["Entries on gold boards that are correct", *[wci(lb(r)["board_precision"]) for r in results]]]
    kinds = list(dict.fromkeys(k for r in results for k in lb(r)["intruders_on_gold_boards"]))
    rows += [[f"↳ intruders: {k}", *[lb(r)["intruders_on_gold_boards"].get(k, 0) for r in results]] for k in kinds]
    rows += [["Entries on boards gold does not have (boards)",
              *[f"{lb(r)['n_on_boards_gold_lacks']} ({lb(r)['n_boards_gold_lacks']})" for r in results]]]
    L += table(["", *names], rows)
    if len(results) > 1:
        L += ["", f"Paired Δ, {names[0]} − run:", ""]
        L += table(["Metric", *names[1:]], deltas)

    dd = lambda r: r["dim4_difficulty"]
    sp0 = dd(r0)["splits"]
    L += ["", "## 4. Results by paper difficulty", "",
          f"Keep papers only ({len(dd(r0)['per_paper'])}). Features per paper: gold result cells and the printed tables "
          "they come from (how much there is to extract); `table` environments and source lines in the paper's LaTeX "
          "(how much paper it hides in). The difficulty index is the mean of a paper's percentile ranks on the four. "
          "Each feature splits the papers at its median (easier ≤ median < harder); P / R / F1 is pooled within each "
          "half. Cells: F1 cell / F1 all fields (combined). Per paper: `<run>/difficulty_by_paper.csv`.", ""]
    def half(r, feat, h):
        x = dd(r)["splits"].get(feat, {}).get("halves", {}).get(h)
        return "–" if not x else " / ".join(pct(x[k]["F1"]) for k in DIFF_LEVELS)
    rows = []
    for feat, d in sp0.items():
        for h in ("easier", "harder"):
            rows.append([feat if h == "easier" else "", f"{h} ({len(d[h])})" + (f", ≤ {d['median']:.3g}" if h == "easier" else ""),
                         *[half(r, feat, h) for r in results]])
    L += table(["Feature", "Half (papers)", *names], rows)
    if len(results) > 1 and DIFF_INDEX in sp0:
        rows = []
        for h in ("easier", "harder"):
            m = np.array([p in set(sp0[DIFF_INDEX][h]) for p in seen])
            for k, lv in DIFF_LEVELS.items():
                rows.append([f"{h} half, {k}",
                             *[fmt_delta(*paired(counts[0][("accepted claims", lv)][m], counts[i][("accepted claims", lv)][m],
                                                 int(m.sum()))) for i in range(1, len(results))]])
        L += ["", f"Paired ΔF1 by half of the difficulty index, {names[0]} − run (cluster bootstrap over the half's papers):", ""]
        L += table(["Half, level", *names[1:]], rows)
    rho = lambda x: "–" if not x else f"{x['rho']:+.2f}"
    rows = [[feat, *[" / ".join(rho(dd(r)["splits"].get(feat, {}).get("spearman", {}).get(k)) for k in DIFF_LEVELS)
                     for r in results]] for feat in sp0]
    L += ["", "Spearman ρ of the feature with per-paper F1 (cell / all fields); negative = the run does worse on "
          f"harder papers. n = {len(dd(r0)['per_paper'])} papers, so read the sign, not the p-value (in summary.json).", ""]
    L += table(["Feature", *names], rows)
    fcols = [*DIFFICULTY, DIFF_INDEX]
    pps = [{x["paper_id"]: x for x in dd(r)["per_paper"]} for r in results]
    num = lambda v: "–" if v is None or v != v else (f"{v:.2f}" if isinstance(v, float) and not float(v).is_integer() else f"{int(v)}")
    order = sorted(pps[0], key=lambda p: -(pps[0][p][DIFF_INDEX] if pps[0][p][DIFF_INDEX] == pps[0][p][DIFF_INDEX] else -1))
    rows = [[short(p), *[num(pps[0][p][f]) for f in fcols],
             *[" / ".join(pct(pp[p][f"F1 {k}"]) for k in DIFF_LEVELS) for pp in pps]] for p in order]
    L += ["", "Per paper, hardest first (F1 cell / all fields):", ""]
    L += table(["Paper", *fcols, *names], rows)
    L += stage_sections(results, table)
    (OUT / "comparison.md").write_text("\n".join(L) + "\n")
    latex_tables(results)
    (OUT / "tables.tex").unlink(missing_ok=True)

def usd(x, small=False):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "–"
    return f"${x:.4f}" if small else f"${x:.2f}"

def wci(x):
    return "–" if not x or not x["n"] else f"{pct(x['rate'])}% ({x['k']}/{x['n']}) {pci(x['ci'])}"

def stage_sections(results, table):
    L = ["", "## 5. Pipeline stages", "",
         "What each step changes, on the run's own claims: detection after each step, and the paired difference to "
         "the system it is compared with (cluster bootstrap over papers). `passed checks` is what would be ranked with "
         "no verifier, so its row against `verifier published` is the verifier ablation, for free. Steps that change "
         "nothing are left out.", ""]
    def prf3(x): return "–" if not x else f"{pct(x['P'])} / {pct(x['R'])} / {pct(x['F1'])}"
    def dlt(x, k):
        if not x: return ""
        o, (lo, hi), p = x[k]
        return f"{100 * o:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] p={p:.2f}"
    rows = []
    for r in results:
        for x in r["pipeline_ladder"]:
            if x["no_change"]:
                continue
            dc, dj = x.get("delta cell"), x.get("delta cell+all fields (combined)")
            rows.append([r["run"], x["system"],
                         f"{x['step']}" + (f" (vs {x['compared_with']})" if x["compared_with"] else ""), x["n"],
                         prf3(x.get("cell")), prf3(x.get("cell+all fields (combined)")),
                         dlt(dc, "dP"), dlt(dc, "dR"), dlt(dj, "dF1")])
    for i in range(len(rows) - 1, 0, -1):
        if rows[i][0] == rows[i - 1][0]:
            rows[i][0] = ""
    L += table(["Run", "System", "Step", "n", "Cell P / R / F1", "All fields (comb.) P / R / F1", "ΔP cell", "ΔR cell",
                "ΔF1 all fields (comb.)"], rows)

    rows = []
    for r in results:
        sa = r["stage_attribution"]["matched accepted claims"]
        for step, t in sa.items():
            n, c = t["method (normalized)"], t["method (combined)"]
            if not n.get("changed"):
                continue
            rows.append([r["run"], step, n["n"], n["changed"],
                         f"{pct(n['acc_before'])} → {pct(n['acc_after'])}", f"{pct(c['acc_before'])} → {pct(c['acc_after'])}",
                         f"{n['fixed']} / {n['broken']}", f"{c['fixed']} / {c['broken']}",
                         "; ".join([f"fixed `{b}` → `{a}`" for b, a, _ in n["fixed_examples"][:1]]
                                   + [f"broken `{b}` → `{a}` (gold `{g}`)" for b, a, g in n["broken_examples"][:2]])])
    if rows:
        L += ["", "**Renaming steps** on matched accepted claims: method accuracy before → after the step (identify: the "
              "extractor's label → identify's name; review renames: the pipeline's name → the reviewer's). A placeholder "
              "('Base', 'Baseline', 'Zero-shot') is wrong at every level, so renaming one to the real model counts as "
              "fixed.", ""]
        L += table(["Run", "Step", "n", "Renamed", "Method (norm.) %", "Method (comb.) %", "Fixed / broken (norm.)",
                    "Fixed / broken (comb.)", "Examples (before → after; gold)"], rows)
        L += ["", "Gold transcribes the printed label, so a rename that expands an abbreviation ('Het. Swarms' → "
              "'Heterogeneous Swarms') counts as broken until the alias table exists; check the examples before reading "
              "a drop as a regression."]

    va = [(r["run"], r["verifier_audit"]) for r in results if r.get("verifier_audit")]
    if va:
        L += ["", "**Verifier against gold**: every claim the verifier judged. *Bad* = matches no gold cell, or has a "
              "field wrong (all fields, combined). *Flagged* = refuted or needs_review by the verdict.", ""]
        L += table(["", *[n for n, _ in va]], [
            ["Claims judged (extraneous / field wrong / correct)",
             *[f"{a['n_verified']} ({a['n_extraneous']} / {a['n_matched_wrong']} / {a['n_matched_correct']})" for _, a in va]],
            ["Flag precision (flagged that are bad)", *[wci(a["flag"]["P"]) for _, a in va]],
            ["Flag recall (bad that are flagged)", *[wci(a["flag"]["R"]) for _, a in va]],
            ["Refute precision / recall", *[f"{pct(a['refute']['P']['rate'])} / {pct(a['refute']['R']['rate'])}" for _, a in va]],
            *[[f"Flag rate: {k}", *[wci(a["flag_rate"][k]) for _, a in va]] for k in va[0][1]["flag_rate"]]])
        rows = []
        for run, a in va:
            for e, x in a["by_error"].items():
                rows.append([run, e, x["named"], x.get("on_extraneous", "–"), x.get("on_matched_correct", "–"),
                             x.get("field", "–"), wci(x.get("precision_vs_gold")), wci(x.get("recall_vs_gold"))])
        for i in range(len(rows) - 1, 0, -1):
            if rows[i][0] == rows[i - 1][0]:
                rows[i][0] = ""
        L += ["", "Per error type: precision = gold agrees the field is wrong when the verifier names it (matched claims); "
              "recall = the verifier names it when gold says the field is wrong. `wrong_split` never refutes.", ""]
        L += table(["Run", "Error named", "n", "on extraneous", "on correct claims", "Gold field", "Precision vs gold",
                    "Recall vs gold"], rows)

    ca = [(r["run"], r["checks_audit"]) for r in results if r.get("checks_audit")]
    if ca:
        rows = [[run, k, x["n"], x["extraneous"], x["valid_cells"]] for run, a in ca for k, x in a["by_check"].items()]
        L += ["", "**Rule checks against gold**: claims each check failed that were extraneous (right call) or matched "
              "a gold cell (valid cell lost). A claim can fail several checks.", ""]
        L += table(["Run", "Check", "Failed", "Extraneous", "Valid cells lost"], rows)

    rv = [(r["run"], r["dim5_review"], r["stage_attribution"]["all matched claims"].get("review renames"))
          for r in results if r.get("dim5_review")]
    if rv:
        L += ["", "## 6. Review decisions (reviews.json)", "",
              "Accepting a claim that matches a gold cell, or rejecting one that matches none, is correct. [Brackets]: "
              "Wilson 95% CI.", ""]
        rows = [["Decisions", *[d["n"] for _, d, _ in rv]],
                ["Correct", *[wci(d["accuracy"]) for _, d, _ in rv]],
                ["↳ non-official extras out of scope (decisions on unmatched non-official-protocol claims left out)",
                 *[wci(d["official"]["accuracy"]) for _, d, _ in rv]],
                ["Valid cells rejected", *[d["valid_cells_rejected"] for _, d, _ in rv]],
                ["Extraneous claims accepted", *[d["extraneous_accepted"] for _, d, _ in rv]],
                ["Accepted valid cells with all fields correct", *[wci(d["accepted_valid_all_fields_correct"]) for _, d, _ in rv]],
                ["Renames: method (comb.) before → after, fixed / broken",
                 *[f"{d['renames']}: " + (f"{pct(t['method (combined)']['acc_before'])} → {pct(t['method (combined)']['acc_after'])}, "
                                          f"{t['method (combined)']['fixed']} / {t['method (combined)']['broken']}"
                                          if t and t["method (combined)"].get("n") else "–") for _, d, t in rv]],
                ["needs_review rows left for a human (before → after)",
                 *[f"{d['workload']['needs_review_before']} → {d['workload']['needs_review_after']}" for _, d, _ in rv]]]
        for key, lab in (("by_reviewer", "reviewer"), ("by_queue", "queue"), ("by_pipeline_status", "pipeline status")):
            ks = list(dict.fromkeys(k for _, d, _ in rv for k in d[key]))
            rows += [[f"↳ {lab}: {k}", *[wci(d[key][k]["accuracy"]) if k in d[key] else "–" for _, d, _ in rv]] for k in ks]
        L += table(["", *[n for n, _, _ in rv]], rows)

    cs = [(r["run"], r["dim6_cost"], r.get("effort")) for r in results]
    if any(c for _, c, _ in cs):
        L += ["", "## 7. Cost and effort", "",
              "Billed = what this run paid (a cached answer costs nothing again). *Est. uncached* prices each cached call "
              "at the mean cost of the uncached calls of the same stage and model; ≥ marks a lower bound (some cached "
              "calls had no uncached call to price them by). Per-output costs use est. uncached and accepted claims.", ""]
        c_ = lambda c, k, f=lambda v: v: "–" if not c else f(c.get(k))
        rows = [["Billed", *[c_(c, "billed_usd", usd) for _, c, _ in cs]],
                ["Est. uncached", *[c_(c, "est_uncached_usd", lambda v, c=c: ("≥ " if c["lower_bound"] else "") + usd(v))
                                    for _, c, _ in cs]],
                ["Pipeline or baseline calls (cached)", *[c_(c, "pipeline", lambda p: f"{p['calls']} ({p['cache_hits']})" if p else "–")
                                         for _, c, _ in cs]],
                ["Pipeline or baseline tokens (prompt + completion, uncached)",
                 *[c_(c, "pipeline", lambda p: f"{p['prompt_tokens']:,} + {p['completion_tokens']:,}" if p else "–") for _, c, _ in cs]],
                ["Review step (bmon-agent)", *[c_(c, "review", lambda v: f"{usd(v['est_uncached_usd'])} ({v['calls']} calls)"
                                                   if v else "–") for _, c, _ in cs]],
                *[[lab, *[c_(c, k, lambda v, c=c: ("≥ " if c["lower_bound"] else "") + usd(v, True)) for _, c, _ in cs]]
                  for lab, k in (("$ per paper", "usd_per_paper"), ("$ per correct cell", "usd_per_correct_cell"),
                                 ("$ per fully correct claim (all fields, comb.)", "usd_per_fully_correct_claim"))]]
        stages = list(dict.fromkeys(s for _, c, _ in cs if c and c["pipeline"] for s in c["pipeline"]["stages"]))
        rows += [[f"↳ stage {s} (billed, calls)",
                  *[c_(c, "pipeline", lambda p, s=s: f"{usd(p['stages'][s]['cost_usd'])}, {p['stages'][s]['calls']}"
                       if p and s in p["stages"] else "–") for _, c, _ in cs]] for s in stages]
        if any(e for _, _, e in cs):
            e_ = lambda e, f: "–" if not e else f(e)
            rows += [["Agent turns per paper (mean / median)",
                      *[e_(e, lambda e: f"{e['turns_mean']:.1f} / {e['turns_median']:.0f}") for _, _, e in cs]],
                     ["Agent search / read calls per paper",
                      *[e_(e, lambda e: f"{e['search_mean']:.1f} / {e['read_mean']:.1f}") for _, _, e in cs]],
                     ["Share of the paper's lines read (mean / median)",
                      *[e_(e, lambda e: f"{pct(e['frac_read_mean'])}% / {pct(e['frac_read_median'])}%") for _, _, e in cs]],
                     ["Papers with no valid submission", *[e_(e, lambda e: e["errors"]) for _, _, e in cs]],
                     ["Turns cut off at max_tokens", *[e_(e, lambda e: e["cut_off_turns"]) for _, _, e in cs]],
                     ["Spearman ρ, share read vs cell recall",
                      *[e_(e, lambda e: "–" if not e["spearman_frac_read_vs_recall"] else
                           "ρ={rho:.2f}, p={p:.2f}, n={n}".format(**e["spearman_frac_read_vs_recall"])) for _, _, e in cs]]]
        L += table(["", *[n for n, _, _ in cs]], rows)
    return L

def latex_tables(results):
    names = [r["run"].replace("_", r"\_") for r in results]
    def det(r, level):
        return next(d for d in r["dim2_detection"] if d["system"] == "accepted claims" and d["level"] == level)
    d1 = lambda r: r["dim1_paper_relevance"][">=1 accepted claim"]
    rows = [("1. Paper keep/drop", "Paper relevance", [(d1(r)["P"], d1(r)["R"], d1(r)["F1"], None) for r in results])]
    for i, (lvl, lab) in enumerate([("cell", "Cell detection (score)"), ("cell+method (normalized)", "+ method"),
                                    ("cell+method (combined)", "+ method (combined)"),
                                    ("cell+backbone (normalized)", "+ backbone"), *BENCH["headline"],
                                    ("cell+all fields (normalized)", "All fields correct"),
                                    ("cell+all fields (combined)", "All fields (combined method)")]):
        vals = [None if det(r, lvl).get("na") else tuple(det(r, lvl)[k] for k in ("P", "R", "F1", "F1_ci")) for r in results]
        rows.append(("2. Extraction accuracy" if i == 0 else "", lab, vals))
    def cell(v):
        if v is None: return r"\multicolumn{3}{c}{N/A}"
        P_, R_, F_, c = v
        return f"{pct(P_)} & {pct(R_)} & \\textbf{{{pct(F_)}}}" + (f" {{\\scriptsize[{pct(c[0])}, {pct(c[1])}]}}" if c else "")
    tex = ["% generated by evaluation/eval_bench.py -- accepted claims", r"\begin{tabular}{ll" + "rrr" * len(names) + "}", r"\toprule",
           " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{n}}}" for n in names) + r" \\",
           " & ".join(["Dimension", "Task"] + ["P", "R", "F1"] * len(names)) + r" \\", r"\midrule"]
    for i, (dim, m, vals) in enumerate(rows):
        if dim and i: tex.append(r"\midrule")
        tex.append(f"{dim} & {m} & " + " & ".join(cell(v) for v in vals) + r" \\")
    (OUT / "headline_table.tex").write_text("\n".join(tex + [r"\bottomrule", r"\end{tabular}"]) + "\n")

    lb = lambda r: r["dim3_leaderboard"]
    tci = lambda x: f"{pct(x['rate'])} {{\\scriptsize[{pct(x['ci'][0])}, {pct(x['ci'][1])}]}}"
    lrows = [(lab.replace("↳", r"$\hookrightarrow$").replace("∧", r"$\wedge$") + r" $\uparrow$", lambda r, k=k: tci(lb(r)[k]))
             for k, lab in LB_METRICS.items()]
    lrows += [(r"Mean rank shift of shown gold entries $\downarrow$",
               lambda r: "–" if lb(r)["mean_rank_shift"] != lb(r)["mean_rank_shift"] else f"{lb(r)['mean_rank_shift']:.2f}"),
              (r"Boards whose leader is right $\uparrow$", lambda r: tci(lb(r)["leaders"]) + f" ({lb(r)['leaders']['k']}/{lb(r)['leaders']['n']})"),
              (r"Entries on gold boards that are correct $\uparrow$", lambda r: tci(lb(r)["board_precision"]))]
    tex2 = ["% generated by evaluation/eval_bench.py -- Dim 3, accepted official-protocol claims; [95% CI]",
            r"\begin{tabular}{l" + "r" * len(names) + "}", r"\toprule", "Metric & " + " & ".join(names) + r" \\", r"\midrule"]
    tex2 += [f"{lab} & " + " & ".join(fn(r) for r in results) + r" \\" for lab, fn in lrows]
    (OUT / "leaderboard_table.tex").write_text("\n".join(tex2 + [r"\bottomrule", r"\end{tabular}"]) + "\n")

    sp = lambda r: r["dim4_difficulty"]["splits"].get(DIFF_INDEX)
    (OUT / "difficulty_table.tex").unlink(missing_ok=True)
    if sp(results[0]):
        tex5 = ["% generated by evaluation/eval_bench.py -- Dim 4, accepted claims on keep papers split at the median "
                "difficulty index", r"\begin{tabular}{ll" + "r" * len(names) + "}", r"\toprule",
                "Papers & F1 & " + " & ".join(names) + r" \\", r"\midrule"]
        for h in ("easier", "harder"):
            if h == "harder": tex5.append(r"\midrule")
            for i, (k, _) in enumerate(DIFF_LEVELS.items()):
                tex5.append((f"{h.capitalize()} half ({len(sp(results[0])[h])})" if i == 0 else "") + f" & {k} & "
                            + " & ".join(pct(sp(r)["halves"][h][k]["F1"]) if sp(r) else "–" for r in results) + r" \\")
        (OUT / "difficulty_table.tex").write_text("\n".join(tex5 + [r"\bottomrule", r"\end{tabular}"]) + "\n")

    tex3 = ["% generated by evaluation/eval_bench.py -- detection after each pipeline step; Delta = paired bootstrap vs "
            "the compared system", r"\begin{tabular}{lllrrrrr}", r"\toprule",
            r"Run & Stage & Step & $n$ & P & R & F1 & F1 (all fields) \\", r"\midrule"]
    blocks = [(n, [x for x in r["pipeline_ladder"] if not x["no_change"]]) for n, r in zip(names, results)]
    blocks = [(n, xs) for n, xs in blocks if len(xs) > 1]
    for k, (n, xs) in enumerate(blocks):
        if k: tex3.append(r"\midrule")
        for i, x in enumerate(xs):
            c, j = x.get("cell") or {}, x.get("cell+all fields (combined)") or {}
            d = x.get("delta cell+all fields (combined)")
            dF = f" ({100 * d['dF1'][0]:+.1f})" if d else ""
            step = x["step"].replace("→", r"$\to$")
            tex3.append(f"{n if i == 0 else ''} & {x['system']} & {step} & {x['n']} & {pct(c.get('P'))} & "
                        f"{pct(c.get('R'))} & {pct(c.get('F1'))} & {pct(j.get('F1'))}{dF}" + r" \\")
    (OUT / "pipeline_table.tex").unlink(missing_ok=True)
    if blocks:
        (OUT / "pipeline_table.tex").write_text("\n".join(tex3 + [r"\bottomrule", r"\end{tabular}"]) + "\n")

    rows = [(n, r) for n, r in zip(names, results) if r.get("dim6_cost")]
    (OUT / "cost_table.tex").unlink(missing_ok=True)
    if rows:
        tex4 = ["% generated by evaluation/eval_bench.py -- est. uncached cost (>= : lower bound), accepted claims",
                r"\begin{tabular}{lrrrrr}", r"\toprule",
                r"Run & F1 (cell) & F1 (all fields) & Cost (\$) & \$/paper & \$/fully correct claim \\", r"\midrule"]
        for n, r in rows:
            c = r["dim6_cost"]; ge = r"$\geq$" if c["lower_bound"] else ""
            tex4.append(f"{n} & {pct(det(r, 'cell')['F1'])} & {pct(det(r, 'cell+all fields (combined)')['F1'])} & "
                        f"{ge}{c['est_uncached_usd']:.2f} & {ge}{c['usd_per_paper']:.3f} & "
                        f"{ge}{c['usd_per_fully_correct_claim']:.4f}" + r" \\")
        (OUT / "cost_table.tex").write_text("\n".join(tex4 + [r"\bottomrule", r"\end{tabular}"]) + "\n")

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--out" in args:
        i = args.index("--out"); OUT_ROOT = ROOT / args[i + 1]; del args[i:i + 2]
    name = args.pop(0) if args and args[0] in BENCHES else "charxiv"
    configure(name)
    runs = args or BENCH["runs"]
    for r in runs:
        if not (ROOT / r / "claims.jsonl").exists() or not (ROOT / r / "seen.json").exists():
            sys.exit(f"{r}: not a run folder (needs claims.jsonl and seen.json; paths are relative to {ROOT})")
    labels = [run_label(r) for r in runs]
    if len(set(labels)) < len(labels):
        sys.exit(f"runs {runs} share an output name {labels}; they would overwrite each other's files")
    OUT.mkdir(parents=True, exist_ok=True)
    seens = [set(json.load(open(ROOT / r / "seen.json"))) for r in runs]
    if not all(s == seens[0] for s in seens):
        sys.exit("runs must cover the same seen papers for a paired comparison")
    seen = sorted(seens[0])
    results, counts = zip(*[evaluate(r, seen) for r in runs])
    report(list(results), list(counts), seen)
    print((OUT / "comparison.md").read_text())
    print(f"Wrote {OUT}/: comparison.md, headline_table.tex, leaderboard_table.tex, difficulty_table.tex, "
          f"and per run summary.json, matched_pairs.csv, extraneous_claims.csv, missed_or_wrong_gold.csv, per_paper.csv, "
          f"leaderboard_boards.csv, leaderboard_entries.csv, difficulty_by_paper.csv")
