from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from bmon.llm import CACHE, LLM, USAGE, Usage, cache_key, parse, store, strict

Chat = Callable[[list[dict], list[dict]], dict]

PRICES = {"claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.10), "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
          "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01)}
TOKENS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
WEB_SEARCH_USD = 0.01
WEB_MAX_USES = 5
PAUSE_LIMIT = 5


def anthropic_id(model: str) -> str:
    return model.removeprefix("anthropic/").replace(".", "-")


def make_client():
    import anthropic

    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("Claude models run on the Anthropic API: set ANTHROPIC_API_KEY (in .env)")
    return anthropic.Anthropic(api_key=key, max_retries=5)


def cost(model: str, u: dict) -> float:
    p = PRICES.get(model)
    if p is None:
        return 0.0
    return (u["input_tokens"] * p[0] + u["output_tokens"] * p[1] + u["cache_creation_input_tokens"] * p[2]
            + u["cache_read_input_tokens"] * p[3]) / 1e6 + u.get("web_search_requests", 0) * WEB_SEARCH_USD


def tally(model: str, resps: list) -> dict:
    u = dict.fromkeys((*TOKENS, "web_search_requests"), 0)
    for r in resps:
        for k in TOKENS:
            u[k] += getattr(r.usage, k, 0) or 0
        u["web_search_requests"] += getattr(getattr(r.usage, "server_tool_use", None), "web_search_requests", 0) or 0
    return {"prompt_tokens": u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"],
            "completion_tokens": u["output_tokens"], "cost": cost(model, u),
            "prompt_tokens_details": {"cached_tokens": u["cache_read_input_tokens"]}, "anthropic": u}


def check_refusal(resp) -> None:
    if resp.stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        raise RuntimeError(f"refusal ({getattr(details, 'category', None)})")


def web_search_tool(model: str) -> dict:
    kind = "web_search_20250305" if "haiku" in model else "web_search_20260209"
    return {"type": kind, "name": "web_search", "max_uses": WEB_MAX_USES}


def answer_text(blocks: list) -> str:
    last = max((i for i, b in enumerate(blocks) if b.type.endswith("_tool_result")), default=-1)
    return "".join(b.text for b in blocks[last + 1:] if b.type == "text")


def make_anthropic_llm(model: str, web: bool = False, max_tokens: int = 16000, cache: Path | None = CACHE,
                       usage: Usage = USAGE, client=None) -> LLM:
    mid = anthropic_id(model)
    client = client or make_client()
    if mid not in PRICES:
        print(f"warning: no price for {mid}; usage.json will show cost 0")

    def call_anthropic(system: str, user: str, schema: type[BaseModel]) -> BaseModel:
        from anthropic import transform_schema

        body = {"model": mid, "max_tokens": max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}],
                "output_config": {"format": {"type": "json_schema",
                                             "schema": transform_schema(strict(schema.model_json_schema()))}},
                **({"tools": [web_search_tool(mid)]} if web else {})}
        path = cache / f"anthropic-{cache_key(body)}.json" if cache else None
        if path and path.exists():
            hit = json.loads(path.read_text())
            out = parse(hit["content"], schema)
            usage.add(model, hit.get("usage"), cached=True)
            return out
        start, resps, messages = time.monotonic(), [], body["messages"]
        try:
            while True:
                with client.messages.stream(**{**body, "messages": messages}) as stream:
                    resp = stream.get_final_message()
                resps.append(resp)
                if resp.stop_reason != "pause_turn" or len(resps) > PAUSE_LIMIT:
                    break
                messages = [*body["messages"], {"role": "assistant",
                                                "content": [b.to_dict(mode="json") for b in resp.content]}]
        except Exception:
            usage.error(model, "http")
            raise
        u = tally(mid, resps)
        usage.add(model, u, cached=False, seconds=time.monotonic() - start)
        check_refusal(resp)
        content = answer_text(resp.content)
        try:
            out = parse(content, schema)
        except Exception:
            usage.error(model, "parse")
            raise
        store(path, {"model": model, "content": content, "usage": u})
        return out

    return call_anthropic


def to_anthropic(messages: list[dict], tools: list[dict]) -> dict:
    out: list[dict] = []

    def user_block(block: dict) -> None:
        if out and out[-1]["role"] == "user":
            out[-1]["content"].append(block)
        else:
            out.append({"role": "user", "content": [block]})

    system = ""
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": m["_blocks"]})
        elif m["role"] == "tool":
            user_block({"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]})
        else:
            user_block({"type": "text", "text": m["content"]})
    defs = [{"name": t["function"]["name"], "description": t["function"]["description"],
             "input_schema": t["function"]["parameters"], "eager_input_streaming": True} for t in tools]
    return {"system": system, "messages": out, "tools": defs}


def make_anthropic_chat(model: str, cache: Path | None = CACHE, usage: Usage = USAGE, max_tokens: int = 64000,
                        client=None) -> Chat:
    mid = anthropic_id(model)
    client = client or make_client()
    if mid not in PRICES:
        print(f"warning: no price for {mid}; usage.json will show cost 0")

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        body = {"model": mid, "max_tokens": max_tokens, "cache_control": {"type": "ephemeral"},
                **to_anthropic(messages, tools)}
        path = cache / f"anthropic-{cache_key(body)}.json" if cache else None
        if path and path.exists():
            hit = json.loads(path.read_text())
            usage.add(model, hit["usage"], cached=True)
            return reply(hit)
        start = time.monotonic()
        try:
            with client.messages.stream(**body) as stream:
                resp = stream.get_final_message()
        except Exception:
            usage.error(model, "http")
            raise
        u = tally(mid, [resp])
        usage.add(model, u, cached=False, seconds=time.monotonic() - start)
        check_refusal(resp)
        hit = {"model": model, "stop_reason": resp.stop_reason, "usage": u,
               "content": [b.to_dict(mode="json") for b in resp.content]}
        store(path, hit)
        return reply(hit)

    return chat


def reply(hit: dict) -> dict:
    blocks = hit["content"]
    text = "\n".join(b["text"] for b in blocks if b["type"] == "text").strip()
    calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
             for b in blocks if b["type"] == "tool_use"]
    return {"role": "assistant", "content": text or None, "tool_calls": calls, "_blocks": blocks,
            "truncated": hit["stop_reason"] == "max_tokens"}
