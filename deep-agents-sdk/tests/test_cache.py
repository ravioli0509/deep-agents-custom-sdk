"""The cache abstraction: in-memory, and a Valkey client wrapper against a fake."""

from __future__ import annotations

import sys
import types

import pytest

from deep_agents_sdk.cache import (
    InMemoryCache,
    ValkeyCache,
    cache,
    configure_cache,
    default_ttl_seconds,
    reset_cache,
)


class _FakeRedis:
    """Enough of redis-py's async client to exercise ValkeyCache."""

    def __init__(self) -> None:
        self.values: dict[str, tuple[bytes, int]] = {}

    async def get(self, name: str) -> bytes | None:
        hit = self.values.get(name)
        return hit[0] if hit else None

    async def set(self, name: str, value: str, *, ex: int) -> None:
        self.values[name] = (value.encode(), ex)


@pytest.fixture(autouse=True)
def _reset():
    reset_cache()
    yield
    reset_cache()


class TestInMemoryCache:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_miss_is_none(self):
        assert await InMemoryCache().get("x") is None

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_set_value_is_read_back(self):
        store = InMemoryCache()
        await store.set("x", "1", ttl_seconds=60)
        assert await store.get("x") == "1"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_an_expired_entry_is_a_miss(self):
        # monotonic time never goes backwards, so a zero ttl is already gone.
        store = InMemoryCache()
        await store.set("x", "1", ttl_seconds=0)
        assert await store.get("x") is None


class TestValkeyCache:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_set_value_is_read_back_through_the_client(self):
        store = ValkeyCache(_FakeRedis())
        await store.set("x", "1", ttl_seconds=60)
        assert await store.get("x") == "1"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_the_ttl_reaches_the_client_as_ex(self):
        redis = _FakeRedis()
        await ValkeyCache(redis).set("x", "1", ttl_seconds=60)
        assert redis.values["x"] == (b"1", 60)

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_a_miss_is_none(self):
        assert await ValkeyCache(_FakeRedis()).get("x") is None


class TestProcessCache:
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_unconfigured_is_in_memory(self):
        assert isinstance(cache(), InMemoryCache)

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_no_url_configures_in_memory(self):
        configure_cache(None)
        assert isinstance(cache(), InMemoryCache)

    @pytest.mark.unit
    def test_a_url_configures_valkey(self, monkeypatch):
        # redis isn't a dependency yet (see the plan); fake the module it
        # would come from so from_url's lazy import resolves.
        fake = types.ModuleType("redis.asyncio")
        fake.from_url = lambda url: _FakeRedis()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "redis.asyncio", fake)

        configure_cache("redis://localhost:6379")
        assert isinstance(cache(), ValkeyCache)

    @pytest.mark.unit
    def test_the_ttl_is_configurable_and_defaults_to_600(self):
        assert default_ttl_seconds() == 600
        configure_cache(None, ttl_seconds=30)
        assert default_ttl_seconds() == 30
