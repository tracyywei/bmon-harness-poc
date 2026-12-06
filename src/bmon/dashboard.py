from __future__ import annotations

import os
import socket
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
URL = os.environ.get("BMON_DASHBOARD", "http://localhost:5174").rstrip("/")
START = "cd dashboard && npm run dev"


def link(out: Path, view: str = "leaderboard") -> str | None:
    try:
        rel = Path(out).resolve().relative_to(ROOT / "out")
    except ValueError:
        return None
    return f"{URL}/#b={rel.as_posix()}&v={view}"


def running(timeout: float = 0.2) -> bool:
    u = urlsplit(URL)
    try:
        with socket.create_connection((u.hostname or "localhost", u.port or 80), timeout=timeout):
            return True
    except OSError:
        return False


def line(out: Path, view: str = "leaderboard") -> str | None:
    url = link(out, view)
    if url is None:
        return None
    return f"dashboard {url}" + ("" if running() else f"  (not running: {START})")
