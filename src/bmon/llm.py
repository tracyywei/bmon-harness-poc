from __future__ import annotations

import functools
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from pydantic import BaseModel

from bmon import net

LLM = Callable[[str, str, type[BaseModel]], BaseModel]

EXTRACTOR = "anthropic/claude-opus-5.5"
IDENTIFIER = "anthropic/claude-sonnet-5.5"
VERIFIER = "openai/gpt-6.2-sol"
JUDGE = "anthropic/claude-haiku-5.5"
SEARCHER = "anthropic/claude-haiku-5.5"

OPENROUTER = "https://openrouter.ai/api/v1"
CACHE = Path(".cache/llm")

STAGE: ContextVar[str] = ContextVar("bmon_stage", default="unattributed")
PAPER: ContextVar[str | None] = ContextVar("bmon_paper", default=None)


@contextmanager
def stage(name: str | None = None, paper: str | None = None):
    tokens = ([(STAGE, STAGE.set(name))] if name is not None else []) + (
        [(PAPER, PAPER.set(paper))] if paper is not None else [])
    try:
        yield
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)


FIELDS = ("calls", "cache_hits", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_prompt_tokens",
          "cost_usd", "seconds", "http_errors", "parse_errors")


def zero() -> dict[str, float]:
    return dict.fromkeys(FIELDS, 0) | {"cost_usd": 0.0, "seconds": 0.0}


class Usage:
    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.by_model: dict[str, dict[str, float]] = {}
            self.by_stage: dict[str, dict] = {}
            self.by_paper: dict[str, dict[str, float]] = {}

    def _record(self, model: str, delta: dict[str, float]) -> None:
        name, paper = STAGE.get(), PAPER.get()
        with self._lock:
            st = self.by_stage.setdefault(name, zero() | {"models": {}})
            buckets = [self.by_model.setdefault(model, zero()), st, st["models"].setdefault(model, zero())]
            if paper is not None:
                buckets.append(self.by_paper.setdefault(paper, zero()))
            for bucket in buckets:
                for f, v in delta.items():
                    bucket[f] += v

    def add(self, model: str, usage: dict | None, cached: bool, seconds: float = 0.0) -> None:
        u = usage or {}
        if cached:
            self._record(model, {"calls": 1, "cache_hits": 1})
            return
        self._record(model, {
            "calls": 1, "prompt_tokens": u.get("prompt_tokens") or 0, "completion_tokens": u.get("completion_tokens") or 0,
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
            "cached_prompt_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "cost_usd": u.get("cost") or 0.0, "seconds": seconds})

    def error(self, model: str, kind: str) -> None:
        self._record(model, {f"{kind}_errors": 1})

    def summary(self) -> dict:
        with self._lock:
            models = {k: dict(v) for k, v in self.by_model.items()}
            stages = {k: {**{f: v[f] for f in FIELDS}, "models": {m: dict(x) for m, x in v["models"].items()}}
                      for k, v in sorted(self.by_stage.items())}
            papers = {k: dict(v) for k, v in sorted(self.by_paper.items())}
        total = {f: sum(m[f] for m in models.values()) for f in FIELDS}
        return {"models": models, "stages": stages, "papers": papers, "total": total}


USAGE = Usage()


def merge_usage(a: dict | None, b: dict) -> dict:
    if not a:
        return b
    add = lambda x, y: {f: (x or {}).get(f, 0) + (y or {}).get(f, 0) for f in FIELDS}  # noqa: E731
    both = lambda x, y: {k: add(x.get(k), y.get(k)) for k in sorted(set(x) | set(y))}  # noqa: E731
    sa, sb = a.get("stages") or {}, b.get("stages") or {}
    return {"models": both(a.get("models") or {}, b.get("models") or {}),
            "stages": {k: add(sa.get(k), sb.get(k)) | {"models": both((sa.get(k) or {}).get("models") or {},
                                                                      (sb.get(k) or {}).get("models") or {})}
                       for k in sorted(set(sa) | set(sb))},
            "papers": both(a.get("papers") or {}, b.get("papers") or {}),
            "total": add(a.get("total"), b.get("total"))}


def strict(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            node["additionalProperties"] = False
            if "properties" in node:
                node["required"] = list(node["properties"])
        node.pop("default", None)
        for v in node.values():
            strict(v)
    elif isinstance(node, list):
        for v in node:
            strict(v)
    return node


@functools.cache
def supported_parameters(model: str) -> frozenset[str]:
    r = net.request("GET", f"{OPENROUTER}/models", timeout=60)
    for m in r.raise_for_status().json()["data"]:
        if m["id"] == model:
            return frozenset(m.get("supported_parameters", []))
    raise ValueError(f"unknown OpenRouter model {model!r}")


def cache_key(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def store(path: Path | None, hit: dict) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(hit))
        tmp.replace(path)


def make_llm(model: str, web: bool = False, max_tokens: int = 16000, cache: Path | None = CACHE,
             usage: Usage = USAGE) -> LLM:
    if model.startswith("anthropic/"):
        from bmon.anthropic_api import make_anthropic_llm

        return make_anthropic_llm(model, web=web, max_tokens=max_tokens, cache=cache, usage=usage)
    return make_openrouter_llm(model, web=web, max_tokens=max_tokens, cache=cache, usage=usage)


def make_openrouter_llm(model: str, web: bool = False, max_tokens: int = 16000, cache: Path | None = CACHE,
                        usage: Usage = USAGE) -> LLM:
    sampling = {"temperature": 0} if "temperature" in supported_parameters(model) else {}

    def call_openrouter(system, user, schema):
        body = {"model": model, **sampling, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": schema.__name__, "strict": True, "schema": strict(schema.model_json_schema())}},
                "provider": {"require_parameters": True},
                **({"plugins": [{"id": "web", "max_results": 10}]} if web else {})}
        path = cache / f"{cache_key(body)}.json" if cache else None
        if path and path.exists():
            hit = json.loads(path.read_text())
            out = parse(hit["content"], schema)
            usage.add(model, hit.get("usage"), cached=True)
            return out
        start = time.monotonic()
        try:
            r = net.request("POST", f"{OPENROUTER}/chat/completions", json={**body, "usage": {"include": True}},
                            timeout=max(300, max_tokens / 40),
                            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
            data = r.raise_for_status().json()
        except Exception:
            usage.error(model, "http")
            raise
        content = data["choices"][0]["message"]["content"] or ""
        usage.add(model, data.get("usage"), cached=False, seconds=time.monotonic() - start)
        try:
            out = parse(content, schema)
        except Exception:
            usage.error(model, "parse")
            raise
        store(path, {"model": model, "content": content, "usage": data.get("usage")})
        return out

    return call_openrouter


def parse(content: str, schema: type[BaseModel]) -> BaseModel:
    return schema.model_validate_json(content.strip().removeprefix("```json").removesuffix("```"))
