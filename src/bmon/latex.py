# arXiv LaTeX source -> Doc

from __future__ import annotations

import gzip
import io
import re
import tarfile
import time
from pathlib import Path

import httpx

from bmon.schemas import Doc, Table

# ── brace helpers ──

def group(s: str, i: int, o: str = "{", c: str = "}") -> tuple[str, int] | None:
    """Balanced group starting at s[i] (after whitespace) -> (inner, end)."""
    while i < len(s) and s[i] in " \t\n":
        i += 1
    if i >= len(s) or s[i] != o:
        return None
    depth, k = 0, i
    while k < len(s):
        if s[k] == "\\":
            k += 2
            continue
        depth += (s[k] == o) - (s[k] == c)
        if depth == 0:
            return s[i + 1 : k], k + 1
        k += 1
    return None


def args(s: str, i: int, n: int) -> tuple[list[str], int] | None:
    """n required {..} args, skipping optional [..] args."""
    out = []
    for _ in range(n):
        while (g := group(s, i, "[", "]")) is not None:
            i = g[1]
        if (g := group(s, i)) is None:
            return None
        out.append(g[0])
        i = g[1]
    return out, i


def env_end(s: str, pos: int, env: str) -> tuple[int, int] | None:
    depth = 1
    for m in re.finditer(r"\\(begin|end)\{" + re.escape(env) + r"\}", s[pos:]):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return pos + m.start(), pos + m.end()
    return None


def split_top(s: str, sep: str) -> list[str]:
    """Split on `\\\\` or `&` at brace depth 0, outside nested environments."""
    parts, start, depth, envs, i = [], 0, 0, 0, 0
    while i < len(s):
        if s[i] == "\\":
            if s.startswith("\\begin{", i):
                envs += 1
            elif s.startswith("\\end{", i):
                envs -= 1
            elif sep == "\\\\" and s.startswith("\\\\", i) and depth == 0 and envs == 0:
                parts.append(s[start:i])
                start = i + 2
            i += 2
            continue
        depth += (s[i] == "{") - (s[i] == "}")
        if s[i] == "&" and sep == "&" and depth == 0 and envs == 0:
            parts.append(s[start:i])
            start = i + 1
        i += 1
    return parts + [s[start:]]


# ── text cleaning ──

SYMBOLS = {"pm": "±", "dagger": "†", "ddagger": "‡", "star": "*", "times": "×", "uparrow": "↑", "downarrow": "↓"}
DROP = r"cellcolor|color|rowcolor|textcolor|hspace|vspace|label|footnotemark|resizebox|scalebox|rule"
FORMAT = set("textbf textit textsc texttt textrm emph underline uline mathbf mathrm text bm boldsymbol makecell "
             "bf it small footnotesize scriptsize tiny large centering quad qquad hfill xspace bfseries".split())


def clean(raw: str) -> str:
    """LaTeX fragment -> plain text. Citations stay visible as [cite:key] (a provenance signal)."""
    s = re.sub(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", lambda m: f" [cite:{m.group(1)}]", raw)
    s = re.sub(r"\\(?:auto|c)?ref\{([^}]*)\}", r"[ref:\1]", s)
    s = re.sub(r"\\(?:" + DROP + r")\*?(?:\[[^\]]*\])?\{[^{}]*\}", " ", s)  # textcolor keeps its 2nd arg
    s = re.sub(r"\\([%&_#$])", r"\1", s)
    s = re.sub(r"\\\\|\\[,;:! ]", " ", s)

    def cmd(m: re.Match) -> str:
        name, brace = m.group(1), m.group(2) or ""
        if name in SYMBOLS:
            return SYMBOLS[name] + brace
        return brace if (name in FORMAT or brace) else name  # unknown bare macro: keep its name

    s = re.sub(r"\\([A-Za-z]+)\*?(\s*\{)?", cmd, s)
    s = re.sub(r"[{}$^~]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def number(text: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?|-?\.\d+", text or "")
    return float(m.group()) if m else None


# ── tables ──

TABULAR = {"tabular": 1, "tabular*": 2, "tabularx": 2, "longtable": 1, "longtable*": 1}
SEPARATOR = re.compile(r"\\(?:midrule|hline|specialrule)\b")  # a rule that can end the header
RULES = re.compile(r"\\(?:toprule|midrule|bottomrule|hline|cmidrule|cline|addlinespace|specialrule)"
                   r"(?:\([^)]*\))?(?:\[[^\]]*\])?(?:\{[^{}]*\})*")


def parse_rows(body: str) -> tuple[list[list[str]], list[list[str]], list[str]]:
    """-> (header rows, body rows, raw body rows). Header = rows before the first \\midrule/\\hline/\\specialrule."""
    rows: list[tuple[list[str], str, bool]] = []
    carry: dict[int, list] = {}  # \multirow carry-down: col -> [text, rows left]
    sep = False
    for chunk in split_top(body, "\\\\"):
        chunk = re.sub(r"^\s*\[[^\]]*\]", "", chunk)
        sep = sep or bool(SEPARATOR.search(chunk))
        content = RULES.sub(" ", chunk).strip()
        if not content:
            continue
        in_header = not (sep and rows) and not any(r[2] for r in rows)
        cells, spans = [], {}
        for raw in split_top(content, "&"):
            raw, n = raw.strip(), 1
            if raw.startswith("\\multicolumn") and (a := args(raw, len("\\multicolumn"), 3)):
                (k, _, inner), end = a
                n, raw = (int(k) if k.strip().isdigit() else 1), inner + raw[end:]
            if (m := re.search(r"\\multirow", raw)) and (a := args(raw, m.end(), 3)):
                (k, _, inner), end = a
                if k.strip().isdigit():
                    spans[len(cells)] = int(k)
                raw = raw[: m.start()] + inner + raw[end:]
            text = clean(raw)
            cells += [text] + [text if in_header else ""] * (n - 1)
        for j in list(carry):
            if j < len(cells) and not cells[j]:
                cells[j] = carry[j][0]
            carry[j][1] -= 1
            if carry[j][1] <= 0:
                del carry[j]
        carry.update({j: [cells[j], k - 1] for j, k in spans.items() if k > 1})
        rows.append((cells, re.sub(r"\s+", " ", content), sep and bool(rows)))
        sep = False
    first = [c for c in rows[0][0] if c] if rows else []
    looks_like_header = sum(number(c) is None for c in first) > len(first) / 2
    cut = next((i for i, r in enumerate(rows) if r[2]), 1 if looks_like_header else 0)
    return [r[0] for r in rows[:cut]], [r[0] for r in rows[cut:]], [r[1] for r in rows[cut:]]


LT_PART = re.compile(r"\\end(firsthead|head|foot|lastfoot)\b")


def longtable(inner: str) -> tuple[str, str | None, str | None]:
    """longtable body -> (rows for parse_rows, caption, label). A longtable is not inside a table float, so its
    \\caption and \\label sit among the rows. Keeps the first-page header (\\endfirsthead, else \\endhead) and drops
    the repeated header and the footers (\\endfoot, \\endlastfoot), which hold no results."""
    cap = None
    if (c := re.search(r"\\caption\*?\s*(?:\[[^\]]*\])?(?=\s*\{)", inner)) and (g := group(inner, c.end())):
        cap, inner = clean(g[0]), inner[: c.start()] + inner[g[1] :]
    lab = m.group(1) if (m := re.search(r"\\label\{([^}]+)\}", inner)) else None
    inner = re.sub(r"\\label\{[^}]*\}", " ", inner)
    parts, pos = {}, 0
    for m in LT_PART.finditer(inner):  # each marker ends the part before it
        parts[m.group(1)], pos = inner[pos : m.start()], m.end()
    head, body = parts.get("firsthead", parts.get("head", "")), inner[pos:]
    return (head + "\n\\midrule\n" + body if head.strip() else body), cap, lab


# ── document ──

RELATED = re.compile(r"related\s+work|prior\s+work|background|literature", re.I)


def parse(body: str) -> Doc:
    app = (m.start() if (m := re.search(r"\\appendix\b", body)) else len(body))
    heads = [(m.start(), clean(g[0])) for m in re.finditer(r"\\section\*?\s*(?=\{)", body) if (g := group(body, m.end()))]
    sections = [(start, heads[i + 1][0] if i + 1 < len(heads) else len(body), title) for i, (start, title) in enumerate(heads)]
    related = [(a, b) for a, b, t in sections if RELATED.search(t)]
    related += [(m.start(), len(body)) for m in re.finditer(r"\\begin\{thebibliography\}", body)]

    floats = []
    for m in re.finditer(r"\\begin\{(table\*?|figure\*?)\}", body):
        if e := env_end(body, m.end(), m.group(1)):
            span = body[m.start() : e[1]]
            cap = (g[0] if (c := re.search(r"\\caption\s*(?:\[[^\]]*\])?", span)) and (g := group(span, c.end())) else "")
            lab = re.search(r"\\label\{([^}]+)\}", span)
            floats.append((m.start(), e[1], clean(cap), lab.group(1) if lab else None))

    tables, last = [], -1
    for m in re.finditer(r"\\begin\{(tabular\*?|tabularx|longtable\*?)\}", body):
        if m.start() < last or not (e := env_end(body, m.end(), m.group(1))):
            continue
        last = e[1]
        a = args(body, m.end(), TABULAR[m.group(1)])
        inner, cap, lab = body[a[1] if a else m.end() : e[0]], None, None
        if m.group(1).startswith("longtable"):
            inner, cap, lab = longtable(inner)
        header, rows, raw = parse_rows(inner)
        if not rows:
            continue
        fl = next((f for f in floats if f[0] <= m.start() < f[1]), (0, 0, "", None))
        sec = next((t for s, end, t in sections if s <= m.start() < end), "")
        tables.append(Table(id=f"T{len(tables) + 1}", label=lab or fl[3], caption=fl[2] if cap is None else cap,
                            header=header, rows=rows, raw_rows=raw, section=sec, in_appendix=m.start() > app))

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    return Doc(source=body, related_spans=related, paragraphs=paragraphs, tables=tables)


def render(t: Table) -> str:
    """Table with explicit coordinates for LLM prompts."""
    return "\n".join([
        f"### {t.id} | label: {t.label} | section: {t.section} | appendix: {t.in_appendix}",
        f"Caption: {t.caption}",
        "Columns: " + " | ".join(f"c{j}={t.col_header(j)}" for j in range(max(map(len, t.header + t.rows)))),
        *(f"r{i}: " + " | ".join(f"c{j}={c}" for j, c in enumerate(row)) for i, row in enumerate(t.rows)),
    ])


def names_re(names: list[str]) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, names)) + r")(?![A-Za-z0-9])")


# ── source loading ──


def strip_comments(t: str) -> str:
    t = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}|\\iffalse\b.*?\\fi\b", "", t, flags=re.S)
    return re.sub(r"(?<!\\)%.*", "", t)


def read(p: Path) -> str:
    return p.read_bytes().decode("utf-8", errors="replace")


def flatten(root: Path, path: Path, depth: int = 0) -> str:
    def include(m: re.Match) -> str:
        name = (m.group(1) or m.group(2)).strip()
        for cand in (path.parent / name, path.parent / f"{name}.tex", root / name, root / f"{name}.tex"):
            cand = cand.resolve()
            if cand.is_file() and cand.is_relative_to(root.resolve()) and depth < 8:
                return flatten(root, cand, depth + 1)
        return ""

    return re.sub(r"\\(?:input|include)\s*\{([^}]+)\}|\\input\s+([^\s{}\\]+)", include, strip_comments(read(path)))


def expand_macros(t: str) -> str:
    """Expand zero-argument \\newcommand{\\ours}{FooNet} so tables show the method's real name."""
    body = r"\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"
    macros = {m.group(1): m.group(2) for m in re.finditer(r"\\(?:re)?newcommand\*?\s*\{?\\([A-Za-z]+)\}?\s*" + body, t)
              if "#1" not in m.group(2)}
    if macros:
        pat = re.compile(r"\\(" + "|".join(sorted(macros, key=len, reverse=True)) + r")(?![A-Za-z])(\{\})?")
        for _ in range(3):
            t = pat.sub(lambda m: macros[m.group(1)], t)
    return t


def load_dir(root: Path) -> Doc:
    mains = [p for p in root.rglob("*.tex") if "\\begin{document}" in read(p)]
    if not mains:
        raise FileNotFoundError(f"no main .tex under {root}")
    full = expand_macros(flatten(root, max(mains, key=lambda p: len(read(p)))))
    m = re.search(r"\\begin\{document\}(.*?)(\\end\{document\}|$)", full, re.S)
    return parse(m.group(1))


_last_fetch = 0.0


def arxiv_wait() -> None:
    """arXiv asks for <= 1 request / 3 s, across its source downloads and its API."""
    global _last_fetch
    time.sleep(max(0.0, 3 - (time.time() - _last_fetch)))
    _last_fetch = time.time()


def fetch_arxiv(arxiv_id: str, cache: Path = Path(".cache/arxiv")) -> Doc:
    """Download and extract arXiv source (untrusted: tarfile 'data' filter blocks path escapes)."""
    dest = cache / arxiv_id.replace("/", "_")
    if not dest.exists():
        arxiv_wait()
        data = httpx.get(f"https://arxiv.org/e-print/{arxiv_id}", follow_redirects=True, timeout=60).raise_for_status().content
        if data[:4] == b"%PDF":
            raise FileNotFoundError("arXiv has only a PDF for this paper")
        dest.mkdir(parents=True)
        try:
            with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                tf.extractall(dest, filter="data")
        except tarfile.ReadError:
            (dest / "main.tex").write_bytes(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    return load_dir(dest)
