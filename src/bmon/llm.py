from __future__ import annotations

import os
import time
from typing import Callable

import httpx
from pydantic import BaseModel

LLM = Callable[[str, str, type[BaseModel]], BaseModel]

EXTRACTOR = "anthropic/claude-sonnet-5.5"  # hardest step: LaTeX tables -> structured claims
VERIFIER = "openai/gpt-5.6-terra"          # blind adversarial check; must be a different family from EXTRACTOR
JUDGE = "anthropic/claude-haiku-5.5"       # triage + provenance: many short calls, cheap
SEARCHER = "anthropic/claude-haiku-5.5"    # --web discovery: OpenRouter web search plugin + structured output

def strict(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            node["additionalProperties"] = False
        for v in node.values():
            strict(v)
    elif isinstance(node, list):
        for v in node:
            strict(v)
    return node

def supported_parameters(model: str) -> set[str]:
    for m in httpx.get("https://openrouter.ai/api/v1/models", timeout=60).raise_for_status().json()["data"]:
        if m["id"] == model:
            return set(m.get("supported_parameters", []))
    raise ValueError(f"unknown OpenRouter model {model!r}")

def make_llm(model: str, web: bool = False) -> LLM:
    """An OpenRouter model (provider/model id). web=True adds OpenRouter's web search plugin (paid per search) so the
    model can cite live search results."""
    # newer reasoning models reject temperature; with require_parameters, sending it would match no provider
    sampling = {"temperature": 0} if "temperature" in supported_parameters(model) else {}

    def call_openrouter(system, user, schema):
        body = {"model": model, **sampling, "max_tokens": 16000,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": schema.__name__, "strict": True, "schema": strict(schema.model_json_schema())}},
                "provider": {"require_parameters": True},
                **({"plugins": [{"id": "web", "max_results": 10}]} if web else {})}
        for attempt in range(5):
            r = httpx.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=300,
                           headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
            if r.status_code not in (429, 500, 502, 503, 504):
                break
            time.sleep(2 ** attempt * 2)
        content = r.raise_for_status().json()["choices"][0]["message"]["content"] or ""
        return schema.model_validate_json(content.strip().removeprefix("```json").removesuffix("```"))

    return call_openrouter
