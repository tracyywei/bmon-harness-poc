"""Screen corpus titles and abstracts for benchmark papers with an LLM judge.

Reads data/corpus.jsonl and data/corpus_web.jsonl and appends one decision
per paper to data/screened.jsonl. Papers already in the output are skipped.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from string import Template

import litellm
from pydantic import ValidationError

from schema import ScreenDecision

DATA_DIR = Path(__file__).parent / "data"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
WEB_CORPUS_PATH = DATA_DIR / "corpus_web.jsonl"
SCREENED_PATH = DATA_DIR / "screened.jsonl"

SCREEN_PROMPT = Template("""\
You are screening conference papers for a registry of LLM benchmarks.

Include the paper only if all of the following hold:
1. It introduces a new benchmark or a significant modification of an \
existing benchmark. Papers that only evaluate on existing benchmarks do \
not qualify.
2. The benchmark evaluates large language models or vision-language models.
3. The benchmark's inputs are text (including code) or images with text. \
Exclude benchmarks centred on video, audio, speech or other modalities.

Title: $title

Abstract: $abstract

Respond with only a JSON object of the form:
{"include": true or false, "modality": "text" or "image-text" or null, \
"reason": "<one sentence>"}""")

litellm.drop_params = True


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_corpus():
    return read_jsonl(CORPUS_PATH) + read_jsonl(WEB_CORPUS_PATH)


def ask_json(model, prompt, schema):
    """Sends a prompt and validates the JSON object in the reply against a
    pydantic model."""
    response = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    return schema.model_validate_json(match.group(0) if match else content)


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True,
                        help="litellm model string, e.g. anthropic/<model-id>")
    parser.add_argument("--limit", type=int, default=None,
                        help="maximum number of papers to process this run")
    return parser.parse_args()


def main():
    args = parse_args(__doc__)
    done = {r["id"] for r in read_jsonl(SCREENED_PATH)}
    pending = [r for r in read_corpus() if r["id"] not in done]
    pending = pending[:args.limit]

    with SCREENED_PATH.open("a") as out:
        for i, paper in enumerate(pending, start=1):
            prompt = SCREEN_PROMPT.substitute(
                title=paper["title"] or "", abstract=paper["abstract"] or ""
            )
            try:
                decision = ask_json(args.model, prompt, ScreenDecision)
            except ValidationError as e:
                print(f"{paper['id']}: unparseable reply: {e}",
                      file=sys.stderr)
                continue
            out.write(json.dumps({"id": paper["id"],
                                  **decision.model_dump()}) + "\n")
            out.flush()
            print(f"[{i}/{len(pending)}] {paper['id']}: "
                  f"include={decision.include}")


if __name__ == "__main__":
    main()
