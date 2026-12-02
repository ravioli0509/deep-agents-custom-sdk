"""Download attachment bytes from retrieval URLs."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

import httpx2

from deep_agents_sdk.config.file_processing import FileProcessingSettings
from deep_agents_sdk.models.file_processing import (
    ExtractionErrorCode,
    FetchedFile,
    FileReference,
)
from deep_agents_sdk.utils.logger import get_logger

logger = get_logger(__name__)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})
_METADATA_HOSTS = frozenset({"metadata.google.internal"})
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})


def is_blocked_host(host: str, *, allow_loopback: bool) -> bool:
    """Check whether a host must never be fetched, allowlist or not."""
    if host in _METADATA_HOSTS:
        return True
    if host == "localhost":
        return not allow_loopback
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if address.is_loopback:
        return not allow_loopback
    return bool(
        address.is_private
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    )


def is_safe_redirect_url(url: str, settings: FileProcessingSettings) -> bool:
    """Check a redirect target, which is not required to be allowlisted."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host or parsed.username or parsed.password:
        return False
    if parsed.scheme == "https":
        return not is_blocked_host(host, allow_loopback=settings.allow_loopback)
    if parsed.scheme == "http" and not settings.require_https:
        return not is_blocked_host(host, allow_loopback=settings.allow_loopback)
    return False


class FileFetchError(Exception):
    """An attachment could not be retrieved."""

    def __init__(self, message: str, *, code: ExtractionErrorCode) -> None:
        """Record the failure and its closed-taxonomy code."""
        super().__init__(message)
        self.message = message
        self.code = code


def is_allowed_url(url: str, settings: FileProcessingSettings) -> bool:
    """Check a retrieval URL against the configured scheme and host rules."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if parsed.scheme == "https":
        pass
    elif parsed.scheme == "http":
        if settings.require_https and not (settings.allow_loopback and host in _LOOPBACK_HOSTS):
            return False
    else:
        return False
    if settings.allow_loopback and host in _LOOPBACK_HOSTS:
        return True
    return host in {allowed.lower() for allowed in settings.allowed_hosts}


class FileFetcher:
    """Retrieves attachment bytes within the configured limits."""

    def __init__(
        self, settings: FileProcessingSettings, headers: dict[str, str] | None = None
    ) -> None:
        """Bind the fetcher to *settings*."""
        self._settings = settings
        self._headers = dict(headers or {})

    async def _follow_once(
        self, client: httpx2.AsyncClient, response: httpx2.Response
    ) -> httpx2.Response:
        """Follow exactly one redirect hop, without forwarding credentials."""
        location = response.headers.get("location")
        if not location:
            msg = "redirect response carried no Location header"
            raise FileFetchError(msg, code=ExtractionErrorCode.FETCH_FAILED)
        try:
            target = str(response.url.join(location))
        except httpx2.InvalidURL as exc:
            msg = "redirect Location is not a usable URL"
            raise FileFetchError(msg, code=ExtractionErrorCode.FETCH_FAILED) from exc
        if not is_safe_redirect_url(target, self._settings):
            logger.warning("Rejected attachment redirect to %s", urlparse(target).hostname or "?")
            msg = "redirect target is not a safe origin"
            raise FileFetchError(msg, code=ExtractionErrorCode.FETCH_FAILED)
        # A redirect often goes to object storage. Do not forward extra headers.
        return await client.get(target)

    def _inline(self, reference: FileReference) -> FetchedFile:
        """Accept bytes that arrived inside the message, within the size limit."""
        content = reference.inline_content or b""
        if len(content) > self._settings.max_file_bytes:
            msg = f"{reference.filename} is {len(content)} bytes, over the limit"
            raise FileFetchError(msg, code=ExtractionErrorCode.FILE_TOO_LARGE)
        return FetchedFile(reference=reference, content=content)

    async def fetch(self, reference: FileReference) -> FetchedFile:
        """Download one attachment, or take its bytes as sent inline."""
        settings = self._settings
        if reference.inline_content is not None:
            return self._inline(reference)
        if not is_allowed_url(reference.retrieval_url, settings):
            host = urlparse(reference.retrieval_url).hostname or "?"
            logger.warning("Rejected attachment retrieval host: %s", host)
            msg = "retrieval URL host or scheme is not allowlisted"
            raise FileFetchError(msg, code=ExtractionErrorCode.FETCH_FAILED)

        try:
            async with httpx2.AsyncClient(
                timeout=settings.fetch_timeout_seconds, follow_redirects=False
            ) as client:
                response = await client.get(reference.retrieval_url, headers=self._headers)
                if response.status_code in _REDIRECT_CODES:
                    response = await self._follow_once(client, response)
                response.raise_for_status()
                content = response.content
        except httpx2.HTTPError as exc:
            logger.warning("Attachment download failed: %s — %s", reference.filename, exc)
            msg = f"could not download {reference.filename}"
            raise FileFetchError(msg, code=ExtractionErrorCode.FETCH_FAILED) from exc

        if len(content) > settings.max_file_bytes:
            msg = f"{reference.filename} is {len(content)} bytes, over the limit"
            raise FileFetchError(msg, code=ExtractionErrorCode.FILE_TOO_LARGE)
        return FetchedFile(reference=reference, content=content)
