from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque

from twilio.request_validator import RequestValidator


class SlidingWindowRateLimiter:
    """In-memory per-key sliding window rate limiter (caller phone or IP)."""

    def __init__(self, max_requests: int = 10, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> bool:
        ts = now if now is not None else time.monotonic()
        bucket = self._hits[key]
        cutoff = ts - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(ts)
        return True


class ConcurrencyGate:
    """Tracks global and per-tenant active call counts."""

    def __init__(self, max_global: int = 50) -> None:
        self.max_global = max_global
        self._active_global = 0
        self._active_tenant: dict[str, int] = defaultdict(int)
        self._lock = asyncio.Lock()

    async def acquire(self, tenant_id: str, max_tenant: int = 20) -> bool:
        async with self._lock:
            if self._active_global >= self.max_global:
                return False
            if self._active_tenant[tenant_id] >= max_tenant:
                return False
            self._active_global += 1
            self._active_tenant[tenant_id] += 1
            return True

    async def release(self, tenant_id: str) -> None:
        async with self._lock:
            if self._active_global > 0:
                self._active_global -= 1
            if self._active_tenant[tenant_id] > 0:
                self._active_tenant[tenant_id] -= 1

    @property
    def active_count(self) -> int:
        return self._active_global


def verify_twilio_signature(
    *,
    auth_token: str,
    url: str,
    params: dict[str, str],
    signature: str | None,
) -> bool:
    """Validate X-Twilio-Signature using Twilio's official HMAC-SHA1 validator."""
    if not auth_token or not signature:
        return False
    validator = RequestValidator(auth_token)
    return bool(validator.validate(url, params, signature))
