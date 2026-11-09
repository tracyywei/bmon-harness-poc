from __future__ import annotations

import os
import time
from typing import Callable

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel

LLM = Callable[[str, str, type[BaseModel]], BaseModel]

EXTRACTOR = "gemini-3.5-flash"
JUDGE = "gemini-3.5-flash-lite"
VERIFIER = "deepseek/deepseek-v4.1-flash"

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

def make_llm(model: str) -> LLM:
    if "/" in model:  # OpenRouter
        def call_openrouter(system, user, schema):
            body = {"model": model, "temperature": 0, "max_tokens": 16000,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": schema.__name__, "strict": True, "schema": strict(schema.model_json_schema())}},
                    "provider": {"require_parameters": True}}
            for attempt in range(5):
                r = httpx.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=300,
                               headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
                time.sleep(2 ** attempt * 2)
            content = r.raise_for_status().json()["choices"][0]["message"]["content"] or ""
            return schema.model_validate_json(content.strip().removeprefix("```json").removesuffix("```"))

        return call_openrouter

    if model.startswith("gemini"):
        client = genai.Client()
        gap = 60 / 8  # stay under free-tier RPM
        last = [0.0]

        def call_gemini(system, user, schema):
            time.sleep(max(0.0, gap - (time.time() - last[0])))
            last[0] = time.time()
            resp = client.models.generate_content(model=model, contents=user, config=types.GenerateContentConfig(
                system_instruction=system, response_mime_type="application/json", response_schema=schema,
                temperature=0, http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=5))))
            return schema.model_validate_json(resp.text)

        return call_gemini

    raise ValueError(f"unsupported model {model!r}")
