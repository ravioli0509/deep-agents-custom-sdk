"""A cache for data that's safe to re-fetch.

The MCP tool catalog, fiscal terms, a chart of accounts. Never
records users change, credentials, or checkpoints.
"""

# redis is an optional runtime extra; the Valkey client is imported lazily.
# pyright: reportMissingImports=false

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Protocol

from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)


class Cache(Protocol):
    """Get/set with expiry."""

    async def get(self, key: str) -> str | None:
        """Read a value, or ``None`` if absent or expired."""
        ...

    async def set(self, key: str, value: str, *, ttl_seconds: int) -> None:
        """Write a value with a lifetime."""
        ...


class InMemoryCache:
    """Process-local. Default when no cache URL is configured."""

    def __init__(self) -> None:
        """Start empty."""
        self._values: dict[str, tuple[str, float]] = {}

    async def get(self, key: str) -> str | None:
        """Read a value, or ``None`` if absent or expired."""
        hit = self._values.get(key)
        if hit is None:
            return None
        value, expires_at = hit
        if time.monotonic() >= expires_at:
            del self._values[key]
            return None
        return value

    async def set(self, key: str, value: str, *, ttl_seconds: int) -> None:
        """Write a value with a lifetime."""
        self._values[key] = (value, time.monotonic() + ttl_seconds)


class _RedisLike(Protocol):
    """What a redis-py or valkey-py async client gives us."""

    async def get(self, name: str) -> bytes | str | None:
        """Read a raw value, or ``None`` if absent."""
        ...

    async def set(self, name: str, value: str, *, ex: int) -> object:
        """Write a value with an expiry in seconds."""
        ...


class ValkeyCache:
    """Backed by a Redis-protocol client; Valkey speaks the same protocol."""

    def __init__(self, client: _RedisLike) -> None:
        """Wrap an existing client."""
        self._client = client

    @classmethod
    def from_url(cls, url: str) -> ValkeyCache:
        """Connect lazily — ``redis`` is only needed once this is actually used."""
        # pylint: disable=import-error,import-outside-toplevel
        from redis.asyncio import from_url as redis_from_url  # noqa: PLC0415

        return cls(redis_from_url(url))  # type: ignore[arg-type]

    async def get(self, key: str) -> str | None:
        """Read a value, or ``None`` if absent."""
        value = await self._client.get(key)
        if value is None:
            return None
        return value.decode() if isinstance(value, bytes) else value

    async def set(self, key: str, value: str, *, ttl_seconds: int) -> None:
        """Write a value with a lifetime."""
        await self._client.set(key, value, ex=ttl_seconds)


_STATE = SimpleNamespace(cache=None, ttl_seconds=600)


def configure_cache(url: str | None, ttl_seconds: int = 600) -> None:
    """Set the process-wide cache: Valkey at *url*, or in-memory when ``None``."""
    _STATE.cache = ValkeyCache.from_url(url) if url else InMemoryCache()
    _STATE.ttl_seconds = ttl_seconds
    logger.info("Cache configured: %s, ttl=%ds", "valkey" if url else "in-memory", ttl_seconds)


def cache() -> Cache:
    """Return the process-wide cache, in-memory until configured."""
    if _STATE.cache is None:
        _STATE.cache = InMemoryCache()
    return _STATE.cache


def default_ttl_seconds() -> int:
    """The configured entry lifetime, for a call site with no reason to differ."""
    return int(_STATE.ttl_seconds)


def reset_cache() -> None:
    """Drop the cache. Intended for tests."""
    _STATE.cache = None
    _STATE.ttl_seconds = 600
