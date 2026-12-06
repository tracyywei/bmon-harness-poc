from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from bmon.schemas import Term

REPO_ID = re.compile(r"[\w.-]{2,}/([\w.-]+)")
SEP = re.compile(r"[\s_\-]+")
SIZE = re.compile(r"(\d+(?:\.\d+)?)([bmkt])", re.I)
MOE = re.compile(r"(\d+)x(\d+(?:\.\d+)?)([bm])", re.I)
ACTIVE = re.compile(r"a(\d+(?:\.\d+)?)b", re.I)


@dataclass(frozen=True)
class ModelName:
    family: str
    size: str | None
    active: str | None
    variant: str


def strip_org(name: str) -> str:
    s = (name or "").strip()
    return m.group(1) if (m := REPO_ID.fullmatch(s)) else s


def model_key(name: str | None) -> str:
    return SEP.sub("", strip_org(name or "").casefold())


def _size(tok: str) -> str | None:
    if m := MOE.fullmatch(tok):
        return f"{m.group(1)}x{float(m.group(2)):g}{m.group(3).lower()}"
    if m := SIZE.fullmatch(tok):
        return f"{float(m.group(1)):g}{m.group(2).lower()}"
    return None


def parse_model(name: str | None) -> ModelName | None:
    toks = [t for t in SEP.split(strip_org(name or "").casefold()) if t]
    if not toks:
        return None
    i = next((k for k, t in enumerate(toks) if not ACTIVE.fullmatch(t) and _size(t)), None)
    if i is None:
        return ModelName(family="".join(toks), size=None, active=None, variant="")
    rest = toks[i + 1:]
    active = next((t for t in rest if ACTIVE.fullmatch(t)), None)
    return ModelName(family="".join(toks[:i]), size=_size(toks[i]), active=active,
                     variant="".join(t for t in rest if t != active))


def mentions(text: str) -> list[ModelName]:
    out = []
    for phrase in re.split(r"[,;()\[\]]|\s/\s|\bvs\.?\b|\band\b", text or ""):
        m = parse_model(phrase)
        if m and m.size and m.family:
            out.append(m)
    return out


def same_family(a: str, z: str) -> bool:
    return len(a) >= 3 and len(z) >= 3 and (a.endswith(z) or z.endswith(a))


def contradicts(backbone: str | None, block: str, row_label: str = "") -> bool:
    bb = parse_model(backbone)
    if not (bb and bb.size and bb.family):
        return False
    named = [m for m in mentions(block) if same_family(m.family, bb.family)]
    if not named or any(m.size == bb.size for m in named):
        return False
    return not any(m.size == bb.size for m in mentions(row_label) if same_family(m.family, bb.family))


def normal_spelling(name: str) -> str:
    return re.sub(r"-{2,}", "-", re.sub(r"[\s_]+", "-", strip_org(name).strip().casefold()))


def alias_index(models: Iterable[Term]) -> dict[str, str]:
    return {model_key(sp): t.name for t in models for sp in t.spellings}


def display_names(names: Iterable[str | None], models: Iterable[Term] = ()) -> dict[str, str]:
    aliases = alias_index(models)
    seen: dict[str, Counter] = {}
    for n in names:
        if n and n.strip():
            seen.setdefault(model_key(n), Counter())[normal_spelling(n)] += 1
    out = {k: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] for k, c in seen.items()}
    for n in names:
        if n and (k := model_key(n)) in aliases:
            out[k] = normal_spelling(aliases[k])
    return out


def same_model(a: str | None, z: str | None, models: Iterable[Term] = ()) -> bool:
    if not (a and z):
        return False
    aliases = alias_index(models)
    ka, kz = model_key(a), model_key(z)
    return ka == kz or (ka in aliases and aliases.get(kz) == aliases[ka])


def canonical(name: str, models: Iterable[Term] = (), names: dict[str, str] | None = None) -> str:
    aliases = alias_index(models)
    if (k := model_key(name)) in aliases:
        return normal_spelling(aliases[k])
    return (names or {}).get(k) or normal_spelling(name)
