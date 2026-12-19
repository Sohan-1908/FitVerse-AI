"""A small in-memory limit on login attempts (the site is online: password guessing is slowed)."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from .config import get_settings

_lock = threading.Lock()
_fails: dict[str, deque[float]] = defaultdict(deque)


def client_ip(request: Request) -> str:
    """The visitor's address: Cloudflare's tunnel passes it on (the server listens on this machine
    only, so the header comes from the tunnel, not from the visitor)."""
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")


def _recent(key: str, now: float) -> deque[float]:
    q = _fails[key]
    window = get_settings().login_window_min * 60
    while q and now - q[0] > window:
        q.popleft()
    return q


def check(*keys: str) -> None:
    """Refuse (429) while any key has used up its attempts."""
    s = get_settings()
    now = time.monotonic()
    with _lock:
        for k in keys:
            q = _recent(k, now)
            if len(q) >= s.login_attempts:
                wait = int(s.login_window_min * 60 - (now - q[0])) + 1
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                    f"Too many attempts. Try again in {max(1, wait // 60)} min.",
                                    headers={"Retry-After": str(wait)})


def failed(*keys: str) -> None:
    now = time.monotonic()
    with _lock:
        for k in keys:
            _recent(k, now).append(now)


def reset() -> None:
    with _lock:
        _fails.clear()
