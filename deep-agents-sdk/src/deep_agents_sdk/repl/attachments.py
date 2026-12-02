r"""Files dropped onto the terminal, found in a message and sent inline.

Dropping a file on a terminal types its path. Terminals differ in how:
``'/home/me/My File.pdf'`` (GNOME, Konsole), ``/Users/me/My\ File.pdf``
(macOS), ``file:///home/me/a.pdf`` (kitty), or ``"C:\Users\me\a.pdf"``
(Windows Terminal, including WSL tabs). Any of those that names an existing
file is lifted out of the message and attached as an A2A raw part. A message
that is nothing but one existing path, spaces and all, is that file.
"""

from __future__ import annotations

import mimetypes
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

from a2a.types import Part

MAX_FILE_BYTES = 32 * 1024 * 1024
"""Matches the agent's default ``files.max_file_bytes``; larger files are not sent."""

_CANDIDATE = re.compile(
    r"""
    (?<!\S)
    (?:
        '(?P<single>[^'\n]+)'
      | "(?P<double>[^"\n]+)"
      | (?P<uri>file://\S+)
      | (?P<windows>[A-Za-z]:\\\S+)
      | (?P<posix>~?/(?:\\.|\S)+)
    )
    """,
    re.VERBOSE,
)
_WINDOWS_PATH = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_ESCAPE = re.compile(r"\\(.)")
_SPACES = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class DroppedFile:
    """One file found in a message."""

    path: Path
    size: int

    @property
    def too_large(self) -> bool:
        """Whether the agent would refuse it."""
        return self.size > MAX_FILE_BYTES

    def label(self) -> str:
        """Name and size, for the transcript."""
        return f"{self.path.name} ({_human_size(self.size)})"


def find_dropped_files(text: str) -> tuple[str, list[DroppedFile]]:
    """Return *text* without the file paths in it, and the files they name."""
    whole = _whole_path(text)
    if whole is not None:
        return "", [DroppedFile(path=whole, size=whole.stat().st_size)]
    files: list[DroppedFile] = []
    seen: set[Path] = set()
    kept: list[str] = []
    last = 0
    for match in _CANDIDATE.finditer(text):
        path = _resolve(match)
        if path is None:
            continue
        kept.append(text[last : match.start()])
        last = match.end()
        if path not in seen:
            seen.add(path)
            files.append(DroppedFile(path=path, size=path.stat().st_size))
    kept.append(text[last:])
    remaining = _SPACES.sub(" ", "".join(kept)).strip()
    return remaining, files


def starts_with_file(text: str) -> bool:
    """Whether *text* opens with a dropped path, so it is not a slash command."""
    if _whole_path(text) is not None:
        return True
    match = _CANDIDATE.match(text)
    return match is not None and _resolve(match) is not None


def file_part(file: DroppedFile) -> Part:
    """Build the A2A raw part that carries *file*'s bytes."""
    media_type = mimetypes.guess_type(file.path.name)[0] or "application/octet-stream"
    return Part(raw=file.path.read_bytes(), filename=file.path.name, media_type=media_type)


def _whole_path(text: str) -> Path | None:
    """The file *text* names when it is a single unquoted path, spaces included."""
    path = _to_local_path(text.strip())
    try:
        return path.resolve() if path is not None and path.is_file() else None
    except OSError:
        return None


def _resolve(match: re.Match[str]) -> Path | None:
    """Turn one candidate into an existing file, or ``None``."""
    groups = match.groupdict()
    quoted = groups["single"] or groups["double"]
    if quoted is not None:
        raw = quoted
    elif groups["posix"] is not None:
        raw = _ESCAPE.sub(r"\1", groups["posix"])
    else:
        raw = groups["uri"] or groups["windows"] or ""
    path = _to_local_path(raw.strip())
    if path is None:
        return None
    try:
        return path.resolve() if path.is_file() else None
    except OSError:
        return None


def _to_local_path(raw: str) -> Path | None:
    """Map a file URI or a Windows path to a path this process can open."""
    if raw.startswith("file://"):
        parsed = urlparse(raw)
        raw = unquote(parsed.path)
        # file:///C:/Users/... carries the drive after the leading slash.
        if re.match(r"^/[A-Za-z]:/", raw):
            raw = raw[1:]
    drive = _WINDOWS_PATH.match(raw)
    if drive is not None and os.name != "nt":
        letter, rest = drive.groups()
        return Path("/mnt") / letter.lower() / rest.replace("\\", "/")
    if not raw:
        return None
    return Path(raw).expanduser()


def _human_size(size: int) -> str:
    """Format a byte count for people."""
    value = float(size)
    for unit in ("B", "KB", "MB"):
        if value < 1024:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"
