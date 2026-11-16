# --local: read papers from folders of <paper>/meta.json + LaTeX instead of Semantic Scholar + arXiv

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from bmon.latex import load_dir
from bmon.schemas import Benchmark, Doc, Paper


def local_corpus(*roots: Path) -> tuple[Callable[[Benchmark, set[str]], list[Paper]], Callable[[Paper], Doc]]:
    """-> (discover, fetch) for build_graph."""
    papers: dict[str, tuple[Path, dict]] = {}
    for root in roots:
        for meta in sorted(Path(root).glob("*/meta.json")):
            d = json.loads(meta.read_text())
            if d["paper_id"] in papers:
                raise ValueError(f"duplicate paper_id {d['paper_id']!r} in {meta}")
            papers[d["paper_id"]] = (meta.parent, d)

    def discover(b: Benchmark, exclude: set[str]) -> list[Paper]:
        skip = exclude | {b.defining_paper_id}
        return [Paper(**{k: v for k, v in d.items() if k != "cites"}, contexts=d["cites"][b.id])
                for pid, (_, d) in papers.items() if b.id in d.get("cites", {}) and pid not in skip]

    def fetch(p: Paper) -> Doc:
        return load_dir(papers[p.paper_id][0])

    return discover, fetch
