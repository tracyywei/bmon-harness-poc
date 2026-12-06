from __future__ import annotations

import time

import httpx

RETRY_STATUS = (429, 500, 502, 503, 504)


def request(method: str, url: str, attempts: int = 5, wait: float = 2, **kw) -> httpx.Response:
    for attempt in range(attempts):
        try:
            r = httpx.request(method, url, **kw)
            if r.status_code not in RETRY_STATUS or attempt == attempts - 1:
                return r
        except httpx.TransportError:
            if attempt == attempts - 1:
                raise
        time.sleep(2 ** attempt * wait)
    raise AssertionError("unreachable")


def get(url: str, attempts: int = 4, wait: float = 5, **kw) -> httpx.Response:
    return request("GET", url, attempts=attempts, wait=wait, **kw)
