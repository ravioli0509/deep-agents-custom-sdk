"""Files dropped on the chat REPL, and inline file parts on the agent side."""

from __future__ import annotations

from pathlib import Path

import pytest
from a2a.types import Part

from deep_agents_sdk.config.file_processing import FileProcessingSettings
from deep_agents_sdk.core.file_ingress import (
    FileParseError,
    MalformedFilePartReason,
    parse_file_references,
)
from deep_agents_sdk.integrations.file.fetcher import FileFetcher, FileFetchError
from deep_agents_sdk.models.file_processing import ExtractionErrorCode, FileReference
from deep_agents_sdk.repl import attachments
from deep_agents_sdk.repl.attachments import file_part, find_dropped_files, starts_with_file


@pytest.fixture
def spaced(tmp_path: Path) -> Path:
    path = tmp_path / "My Report.pdf"
    path.write_bytes(b"%PDF-1.4 test")
    return path


class TestFindDroppedFiles:
    @pytest.mark.unit
    def test_single_quoted_path_from_gnome(self, spaced: Path):
        text, files = find_dropped_files(f"'{spaced}' summarize this")

        assert text == "summarize this"
        assert [file.path for file in files] == [spaced.resolve()]

    @pytest.mark.unit
    def test_backslash_escaped_path_from_macos(self, spaced: Path):
        escaped = str(spaced).replace(" ", "\\ ")

        text, files = find_dropped_files(f"what is in {escaped} ?")

        assert text == "what is in ?"
        assert [file.path for file in files] == [spaced.resolve()]

    @pytest.mark.unit
    def test_file_uri_from_kitty(self, spaced: Path):
        uri = spaced.resolve().as_uri()

        text, files = find_dropped_files(f"{uri} read it")

        assert text == "read it"
        assert [file.path for file in files] == [spaced.resolve()]

    @pytest.mark.unit
    def test_double_quoted_path_and_duplicates(self, spaced: Path):
        text, files = find_dropped_files(f'"{spaced}" and "{spaced}" again')

        assert text == "and again"
        assert len(files) == 1

    @pytest.mark.unit
    def test_windows_path_maps_to_the_wsl_mount(self):
        assert attachments._to_local_path(r"C:\Users\me\a b.pdf") == Path("/mnt/c/Users/me/a b.pdf")
        assert attachments._to_local_path("file:///D:/data/x.csv") == Path("/mnt/d/data/x.csv")

    @pytest.mark.unit
    def test_text_without_files_is_left_alone(self):
        message = "compare /missing/path.pdf with 'not a file' please"

        assert find_dropped_files(message) == (message, [])

    @pytest.mark.unit
    def test_a_leading_path_is_not_a_slash_command(self, spaced: Path):
        assert starts_with_file(f"'{spaced}' hi")
        assert starts_with_file(str(spaced))
        assert not starts_with_file("/help")

    @pytest.mark.unit
    def test_file_part_carries_bytes_name_and_type(self, spaced: Path):
        _, (file,) = find_dropped_files(str(spaced).replace(" ", "\\ "))

        part = file_part(file)

        assert part.raw == b"%PDF-1.4 test"
        assert part.filename == "My Report.pdf"
        assert part.media_type == "application/pdf"


class TestInlineParts:
    settings = FileProcessingSettings()

    @pytest.mark.unit
    def test_a_raw_part_becomes_an_inline_reference(self):
        parts = [Part(text="hi"), Part(raw=b"a,b\n", filename="t.csv")]

        (reference,) = parse_file_references(parts, self.settings)

        assert reference.inline_content == b"a,b\n"
        assert reference.retrieval_url == ""
        assert reference.mime_type == "text/csv"
        assert reference.index == 1

    @pytest.mark.unit
    def test_a_raw_part_needs_a_filename(self):
        with pytest.raises(FileParseError) as caught:
            parse_file_references([Part(raw=b"x")], self.settings)

        assert caught.value.parts[0].reason is MalformedFilePartReason.MISSING_FILENAME

    @pytest.mark.unit
    def test_inline_bytes_are_never_persisted(self):
        reference = FileReference(file_id="f", filename="a.txt", inline_content=b"x", index=1)

        assert "inline_content" not in reference.model_dump()

    @pytest.mark.unit
    def test_a_reference_needs_a_source(self):
        with pytest.raises(ValueError, match="retrieval_url or inline_content"):
            FileReference(file_id="f", filename="a.txt", index=1)

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_inline_bytes_skip_the_download(self):
        reference = FileReference(file_id="f", filename="a.txt", inline_content=b"hello", index=1)

        fetched = await FileFetcher(self.settings).fetch(reference)

        assert fetched.content == b"hello"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_inline_bytes_keep_the_size_limit(self):
        settings = FileProcessingSettings(max_file_bytes=3)
        reference = FileReference(file_id="f", filename="a.txt", inline_content=b"hello", index=1)

        with pytest.raises(FileFetchError) as caught:
            await FileFetcher(settings).fetch(reference)

        assert caught.value.code is ExtractionErrorCode.FILE_TOO_LARGE
