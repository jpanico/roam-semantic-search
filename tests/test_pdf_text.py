"""Tests for roam_semantic_search.pdf_text."""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# Rationale: pypdfium2 (rendering a test image) ships no type stubs, as in pdf_text.py itself.

import io
import sqlite3
import stat
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Final

import pypdfium2
import pytest
import requests
from guffin.roam.asset import RoamAsset
from guffin.roam.graph_source import DatalogQuery, DatalogRows, GraphSource
from pydantic import ConfigDict, Field, HttpUrl

from roam_semantic_search import pdf_text
from roam_semantic_search.caption import CAPTION_VERSION, Caption, CaptionOutcome
from roam_semantic_search.ocr import OCR_VERSION, ocr_available
from roam_semantic_search.pdf_text import (
    CONSECUTIVE_CAPTION_FAILURE_LIMIT,
    CONSECUTIVE_FETCH_FAILURE_LIMIT,
    FETCH_TIMEOUT_SECONDS,
    ExtractedText,
    ExtractionSummary,
    Media,
    PdfEmbed,
    PdfFetchBudget,
    PdfStatus,
    PdfText,
    cached_pdf_texts,
    extract_pdf_texts,
    extracted_raster_text,
    extracted_svg_text,
    extracted_text,
    pdf_embeds,
    raster_embeds,
    svg_embeds,
    url_key,
)

FIXTURES: Final[Path] = Path(__file__).parent / "fixtures"

_URL_PREFIX: Final[str] = "https://firebasestorage.googleapis.com/v0/b/test.appspot.com/o/imgs%2Fapp%2Ftest%2F"
_URL_QUERY: Final[str] = "?alt=media&token=abc123"

_LINE_ONE: Final[str] = "Invoice for the garden shed, paid in full"
_LINE_TWO: Final[str] = "Warranty covers the roof panels for ten years"


def pdf_bytes(page_texts: Sequence[str]) -> bytes:
    """A minimal valid PDF: one Helvetica line per page, a page with ``""`` left blank.

    Texts must be plain ASCII without parentheses or backslashes (no string escaping).
    """
    page_count: Final[int] = len(page_texts)
    kids: Final[str] = " ".join(f"{4 + 2 * index} 0 R" for index in range(page_count))
    bodies: Final[list[bytes]] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for index, text in enumerate(page_texts):
        content: bytes = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode() if text else b""
        bodies.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
            f" /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * index} 0 R >>".encode()
        )
        bodies.append(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream")
    out: Final[bytearray] = bytearray(b"%PDF-1.4\n")
    offsets: Final[list[int]] = []
    for number, body in enumerate(bodies, start=1):
        offsets.append(len(out))
        out.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref_offset: Final[int] = len(out)
    out.extend(f"xref\n0 {len(bodies) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        out.extend(f"{offset:010d} 00000 n \n".encode())
    out.extend(f"trailer\n<< /Size {len(bodies) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode())
    return bytes(out)


def url(name: str) -> str:
    return f"{_URL_PREFIX}{name}{_URL_QUERY}"


class FakeSource(GraphSource):
    """A graph source serving PDFs from memory, recording every fetch and its timeout.

    A ``hanging`` URL never answers: its fetch times out, whatever the timeout.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    files: Mapping[str, bytes]
    failing: frozenset[str] = frozenset()
    hanging: frozenset[str] = frozenset()
    unreachable: bool = False
    fetched: list[str] = Field(default_factory=list[str])
    timeouts: list[float | None] = Field(default_factory=list[float | None])

    @property
    def graph_name(self) -> str:
        return "test"

    def query(self, query: DatalogQuery) -> DatalogRows:
        raise NotImplementedError

    def fetch_file(self, url: HttpUrl, timeout: float | None = None) -> RoamAsset:
        self.fetched.append(str(url))
        self.timeouts.append(timeout)
        if self.unreachable:
            raise requests.exceptions.ConnectionError("Local API unreachable")
        if str(url) in self.hanging:
            raise requests.exceptions.ReadTimeout(f"Read timed out. (read timeout={timeout})")
        if str(url) in self.failing:
            raise requests.exceptions.HTTPError("Status Code: 500, Unable to get file metadata")
        return RoamAsset(
            file_name="stored.pdf.enc",
            last_modified=datetime.now(),
            media_type=None,
            contents=self.files[str(url)],
            original_file_name="upload.pdf",
        )


def embeds(*urls: str) -> list[PdfEmbed]:
    return [PdfEmbed(host_uid=f"host{index:05d}", url=pdf_url) for index, pdf_url in enumerate(urls)]


class TestPdfEmbeds:
    def test_both_component_forms_and_every_occurrence(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            {"uid": "aaaaaaaaa", "string": f"manual: {{{{pdf: {url('a.pdf')}}}}}"},
            {"uid": "bbbbbbbbb", "string": f"{{{{[[pdf]]: {url('b.pdf.enc')}}}}} and {{{{pdf: {url('c.pdf')}}}}}"},
        ]
        assert pdf_embeds(rows) == [
            PdfEmbed(host_uid="aaaaaaaaa", url=url("a.pdf")),
            PdfEmbed(host_uid="bbbbbbbbb", url=url("b.pdf.enc")),
            PdfEmbed(host_uid="bbbbbbbbb", url=url("c.pdf")),
        ]

    def test_upload_names_with_unescaped_punctuation(self) -> None:
        odd: Final[str] = url("Ab3dE.%20It's%20(final)%20v2!.pdf.enc")
        assert pdf_embeds([{"uid": "aaaaaaaaa", "string": f"{{{{[[pdf]]: {odd}}}}}"}]) == [
            PdfEmbed(host_uid="aaaaaaaaa", url=odd)
        ]

    def test_ignores_pages_other_hosts_and_plain_text(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            {"uid": "ppppppppp", "title": "A page"},
            {"uid": "aaaaaaaaa", "string": "{{pdf: https://example.com/paper.pdf}}"},
            {"uid": "bbbbbbbbb", "string": "no attachment here"},
        ]
        assert pdf_embeds(rows) == []


class TestExtractedText:
    def test_text_layer_per_page(self) -> None:
        status, pages, error, _ = extracted_text(pdf_bytes([_LINE_ONE, _LINE_TWO]))
        assert status is PdfStatus.OK
        assert pages == (_LINE_ONE, _LINE_TWO)
        assert error is None

    def test_short_or_blank_page_counts_as_no_text(self) -> None:
        status, pages, _, _ = extracted_text(pdf_bytes([_LINE_ONE, "", "p. 3"]))
        assert status is PdfStatus.OK
        assert pages == (_LINE_ONE, "", "")

    def test_scan_without_any_text_layer(self) -> None:
        status, pages, error, _ = extracted_text(pdf_bytes(["", ""]))
        assert status is PdfStatus.NO_TEXT
        assert pages == ("", "")
        assert error is None

    def test_password_protected(self) -> None:
        status, pages, error, _ = extracted_text((FIXTURES / "password-protected.pdf").read_bytes())
        assert status is PdfStatus.PASSWORD
        assert pages == ()
        assert error is not None and "password" in error.lower()

    def test_unreadable_bytes(self) -> None:
        status, pages, error, _ = extracted_text(b"not a pdf at all")
        assert status is PdfStatus.PARSE_FAILED
        assert pages == ()
        assert error is not None


class TestExtractPdfTexts:
    def test_caches_each_distinct_pdf_owner_only(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        source: Final[FakeSource] = FakeSource(
            files={url("a.pdf"): pdf_bytes([_LINE_ONE]), url("b.pdf"): pdf_bytes(["", ""])}
        )
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, embeds(url("a.pdf"), url("b.pdf"), url("a.pdf")), source
        )
        assert summary.distinct_count == 2
        assert summary.outcomes == {PdfStatus.OK: 1, PdfStatus.NO_TEXT: 1}
        assert source.fetched == [url("a.pdf"), url("b.pdf")]
        assert stat.S_IMODE(cache.stat().st_mode) == 0o600
        cached: Final[dict[str, PdfText]] = cached_pdf_texts(cache)
        assert cached[url_key(url("a.pdf"))].page_texts == (_LINE_ONE,)
        assert cached[url_key(url("a.pdf"))].upload_name == "upload.pdf"
        assert cached[url_key(url("b.pdf"))].status is PdfStatus.NO_TEXT

    def test_never_stores_the_url(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        extract_pdf_texts(cache, embeds(url("a.pdf")), FakeSource(files={url("a.pdf"): pdf_bytes([_LINE_ONE])}))
        assert b"abc123" not in cache.read_bytes()

    def test_second_run_fetches_nothing(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        files: Final[dict[str, bytes]] = {url("a.pdf"): pdf_bytes([_LINE_ONE])}
        extract_pdf_texts(cache, embeds(url("a.pdf")), FakeSource(files=files))
        again: Final[FakeSource] = FakeSource(files=files)
        summary: Final[ExtractionSummary] = extract_pdf_texts(cache, embeds(url("a.pdf")), again)
        assert again.fetched == []
        assert summary.current_count == 1
        assert summary.extracted_count == 0

    def test_fetch_failure_is_cached_and_retried_only_on_request(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        files: Final[dict[str, bytes]] = {url("a.pdf"): pdf_bytes([_LINE_ONE]), url("gone.pdf"): b""}
        extract_pdf_texts(
            cache, embeds(url("gone.pdf"), url("a.pdf")), FakeSource(files=files, failing=frozenset({url("gone.pdf")}))
        )
        assert cached_pdf_texts(cache)[url_key(url("gone.pdf"))].status is PdfStatus.FETCH_FAILED

        plain: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embeds(url("gone.pdf"), url("a.pdf")), plain)
        assert plain.fetched == []

        retrying: Final[FakeSource] = FakeSource(files={**files, url("gone.pdf"): pdf_bytes([_LINE_TWO])})
        extract_pdf_texts(cache, embeds(url("gone.pdf"), url("a.pdf")), retrying, retry_failed=True)
        assert retrying.fetched == [url("gone.pdf")]
        assert cached_pdf_texts(cache)[url_key(url("gone.pdf"))].status is PdfStatus.OK

    def test_password_protected_is_never_refetched(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        files: Final[dict[str, bytes]] = {url("locked.pdf"): (FIXTURES / "password-protected.pdf").read_bytes()}
        extract_pdf_texts(cache, embeds(url("locked.pdf")), FakeSource(files=files))
        assert cached_pdf_texts(cache)[url_key(url("locked.pdf"))].status is PdfStatus.PASSWORD
        again: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embeds(url("locked.pdf")), again, retry_failed=True)
        assert again.fetched == []

    def test_newer_extractor_reextracts(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        files: Final[dict[str, bytes]] = {url("a.pdf"): pdf_bytes([_LINE_ONE])}
        extract_pdf_texts(cache, embeds(url("a.pdf")), FakeSource(files=files))
        monkeypatch.setattr(pdf_text, "EXTRACTOR_VERSION", pdf_text.EXTRACTOR_VERSION + 1)
        again: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embeds(url("a.pdf")), again)
        assert again.fetched == [url("a.pdf")]
        assert cached_pdf_texts(cache)[url_key(url("a.pdf"))].extractor_version == pdf_text.EXTRACTOR_VERSION

    def test_limit_leaves_the_rest_pending(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        names: Final[list[str]] = ["a.pdf", "b.pdf", "c.pdf"]
        source: Final[FakeSource] = FakeSource(files={url(name): pdf_bytes([_LINE_ONE]) for name in names})
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, embeds(*(url(name) for name in names)), source, budget=PdfFetchBudget(max_pdfs=2)
        )
        assert source.fetched == [url("a.pdf"), url("b.pdf")]
        assert summary.pending_count == 1

    def test_a_run_of_fetch_failures_aborts_without_caching_them(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        names: Final[list[str]] = ["ok.pdf"] + [f"f{index}.pdf" for index in range(CONSECUTIVE_FETCH_FAILURE_LIMIT)]
        source: Final[FakeSource] = FakeSource(
            files={url("ok.pdf"): pdf_bytes([_LINE_ONE])},
            failing=frozenset(url(name) for name in names[1:]),
        )
        with pytest.raises(RuntimeError, match="in a row"):
            extract_pdf_texts(cache, embeds(*(url(name) for name in names)), source)
        assert set(cached_pdf_texts(cache)) == {url_key(url("ok.pdf"))}

    def test_isolated_fetch_failures_below_the_limit_are_cached(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        failing: Final[list[str]] = [f"f{index}.pdf" for index in range(CONSECUTIVE_FETCH_FAILURE_LIMIT - 1)]
        source: Final[FakeSource] = FakeSource(files={}, failing=frozenset(url(name) for name in failing))
        summary: Final[ExtractionSummary] = extract_pdf_texts(cache, embeds(*(url(name) for name in failing)), source)
        assert summary.outcomes == {PdfStatus.FETCH_FAILED: len(failing)}

    def test_unreachable_local_api_propagates(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        source: Final[FakeSource] = FakeSource(files={}, unreachable=True)
        with pytest.raises(requests.exceptions.ConnectionError):
            extract_pdf_texts(cache, embeds(url("a.pdf")), source)
        assert cached_pdf_texts(cache) == {}

    def test_existing_world_readable_cache_is_tightened(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        extract_pdf_texts(cache, [], FakeSource(files={}))
        cache.chmod(0o644)
        extract_pdf_texts(cache, [], FakeSource(files={}))
        assert stat.S_IMODE(cache.stat().st_mode) == 0o600


class TestFetchBudget:
    def test_byte_budget_stops_after_the_crossing_fetch(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        names: Final[list[str]] = ["a.pdf", "b.pdf", "c.pdf"]
        files: Final[dict[str, bytes]] = {url(name): pdf_bytes([_LINE_ONE]) for name in names}
        one_file: Final[int] = len(files[url("a.pdf")])
        source: Final[FakeSource] = FakeSource(files=files)
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, embeds(*(url(name) for name in names)), source, budget=PdfFetchBudget(max_bytes=one_file + 1)
        )
        assert source.fetched == [url("a.pdf"), url("b.pdf")]
        assert summary.fetched_bytes == 2 * one_file
        assert summary.pending_count == 1

    def test_spent_time_budget_fetches_nothing(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        source: Final[FakeSource] = FakeSource(files={url("a.pdf"): pdf_bytes([_LINE_ONE])})
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, embeds(url("a.pdf")), source, budget=PdfFetchBudget(max_seconds=0)
        )
        assert source.fetched == []
        assert summary.pending_count == 1

    def test_exhausted_checks_each_bound(self) -> None:
        assert not PdfFetchBudget().exhausted(10_000, 10**12, 10**6)
        assert PdfFetchBudget(max_pdfs=3).exhausted(3, 0, 0)
        assert not PdfFetchBudget(max_pdfs=3).exhausted(2, 0, 0)
        assert PdfFetchBudget(max_bytes=100).exhausted(1, 100, 0)
        assert PdfFetchBudget(max_seconds=5).exhausted(1, 0, 5.0)

    def test_fetch_timeout_is_the_fixed_one_or_the_time_left(self) -> None:
        assert PdfFetchBudget().fetch_timeout(10**6) == FETCH_TIMEOUT_SECONDS
        assert PdfFetchBudget(max_seconds=FETCH_TIMEOUT_SECONDS * 2).fetch_timeout(1.0) == FETCH_TIMEOUT_SECONDS
        assert PdfFetchBudget(max_seconds=15).fetch_timeout(11.5) == 3.5


class TestFetchTimeout:
    def test_every_fetch_waits_at_most_the_fixed_timeout(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        files: Final[dict[str, bytes]] = {url(name): pdf_bytes([_LINE_ONE]) for name in ("a.pdf", "b.pdf")}
        source: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embeds(url("a.pdf"), url("b.pdf")), source)
        assert source.timeouts == [FETCH_TIMEOUT_SECONDS, FETCH_TIMEOUT_SECONDS]

    def test_an_unanswered_fetch_is_cached_as_failed_and_the_run_goes_on(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        source: Final[FakeSource] = FakeSource(
            files={url("b.pdf"): pdf_bytes([_LINE_ONE])}, hanging=frozenset({url("a.pdf")})
        )
        summary: Final[ExtractionSummary] = extract_pdf_texts(cache, embeds(url("a.pdf"), url("b.pdf")), source)
        assert summary.outcomes == {PdfStatus.FETCH_FAILED: 1, PdfStatus.OK: 1}
        assert summary.pending_count == 0
        failed: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("a.pdf"))]
        assert failed.status is PdfStatus.FETCH_FAILED
        assert failed.error is not None and failed.error.startswith("Timeout: no answer from Roam Desktop")

    def test_a_wait_the_time_budget_cuts_short_leaves_the_attachment_pending(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        source: Final[FakeSource] = FakeSource(
            files={url("b.pdf"): pdf_bytes([_LINE_ONE])}, hanging=frozenset({url("a.pdf")})
        )
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, embeds(url("a.pdf"), url("b.pdf")), source, budget=PdfFetchBudget(max_seconds=15)
        )
        assert source.fetched == [url("a.pdf")]
        timeout: Final[float | None] = source.timeouts[0]
        assert timeout is not None and 0 < timeout <= 15
        assert summary.outcomes == {}
        assert summary.pending_count == 2
        assert cached_pdf_texts(cache) == {}

    def test_unanswered_fetches_count_toward_the_failure_limit(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        names: Final[list[str]] = [f"{index}.pdf" for index in range(CONSECUTIVE_FETCH_FAILURE_LIMIT)]
        source: Final[FakeSource] = FakeSource(files={}, hanging=frozenset(url(name) for name in names))
        with pytest.raises(RuntimeError, match="failed in a row"):
            extract_pdf_texts(cache, embeds(*(url(name) for name in names)), source)
        assert cached_pdf_texts(cache) == {}


_SCANNED: Final[str] = "Receipt for the garden shed paint, total 42 dollars"
"""The text rendered into fixtures/scanned.pdf, an image-only PDF (no text layer)."""


def stub_ocr(monkeypatch: pytest.MonkeyPatch, text: str = "Text recognized from the scanned page image") -> list[int]:
    """Make OCR available and canned; return the list each OCR'd page appends to."""
    calls: Final[list[int]] = []

    def recognized_page_text(page: object) -> str:
        calls.append(1)
        return text

    monkeypatch.setattr(pdf_text, "ocr_available", lambda: True)
    monkeypatch.setattr(pdf_text, "recognized_page_text", recognized_page_text)
    return calls


class TestOcr:
    def test_a_scan_has_no_text_layer_without_ocr(self) -> None:
        found: Final[ExtractedText] = extracted_text((FIXTURES / "scanned.pdf").read_bytes())
        assert (found.status, found.page_texts, found.ocr_page_count) == (PdfStatus.NO_TEXT, ("",), 0)

    @pytest.mark.skipif(not ocr_available(), reason="on-device OCR (macOS Vision via pyobjc) is unavailable")
    def test_vision_reads_a_scanned_page(self) -> None:
        found: Final[ExtractedText] = extracted_text((FIXTURES / "scanned.pdf").read_bytes(), ocr=True)
        assert found.status is PdfStatus.OK
        assert found.page_texts == (_SCANNED,)
        assert found.ocr_page_count == 1

    def test_ocr_reads_only_pages_without_a_text_layer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: Final[list[int]] = stub_ocr(monkeypatch)
        found: Final[ExtractedText] = extracted_text(pdf_bytes([_LINE_ONE, ""]), ocr=True)
        assert found.page_texts == (_LINE_ONE, "Text recognized from the scanned page image")
        assert (len(calls), found.ocr_page_count) == (1, 1)

    def test_ocr_that_finds_too_little_leaves_the_page_blank(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_ocr(monkeypatch, text="p. 3")
        found: Final[ExtractedText] = extracted_text(pdf_bytes(["", ""]), ocr=True)
        assert (found.status, found.page_texts, found.ocr_page_count) == (PdfStatus.NO_TEXT, ("", ""), 0)

    def test_an_ocr_run_refetches_unread_scans_once(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        files: Final[dict[str, bytes]] = {url("scan.pdf"): pdf_bytes([""]), url("text.pdf"): pdf_bytes([_LINE_ONE])}
        extract_pdf_texts(cache, embeds(url("scan.pdf"), url("text.pdf")), FakeSource(files=files))
        assert cached_pdf_texts(cache)[url_key(url("scan.pdf"))].status is PdfStatus.NO_TEXT

        plain: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embeds(url("scan.pdf"), url("text.pdf")), plain)
        assert plain.fetched == []  # without OCR, a scan is not worth refetching

        stub_ocr(monkeypatch)
        reading: Final[FakeSource] = FakeSource(files=files)
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, embeds(url("scan.pdf"), url("text.pdf")), reading, ocr=True
        )
        assert reading.fetched == [url("scan.pdf")]  # the fully texted PDF needs no OCR
        assert summary.ocr_page_count == 1
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("scan.pdf"))]
        assert (entry.status, entry.ocr_version, entry.ocr_page_count) == (PdfStatus.OK, OCR_VERSION, 1)

        again: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embeds(url("scan.pdf"), url("text.pdf")), again, ocr=True)
        assert again.fetched == []

    def test_a_scan_ocr_could_not_read_is_not_refetched(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        files: Final[dict[str, bytes]] = {url("blank.pdf"): pdf_bytes([""])}
        stub_ocr(monkeypatch, text="")
        extract_pdf_texts(cache, embeds(url("blank.pdf")), FakeSource(files=files), ocr=True)
        again: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embeds(url("blank.pdf")), again, ocr=True)
        assert again.fetched == []

    def test_ocr_asked_for_but_unavailable_changes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        files: Final[dict[str, bytes]] = {url("scan.pdf"): pdf_bytes([""])}
        extract_pdf_texts(cache, embeds(url("scan.pdf")), FakeSource(files=files))
        monkeypatch.setattr(pdf_text, "ocr_available", lambda: False)
        again: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embeds(url("scan.pdf")), again, ocr=True)
        assert again.fetched == []


class TestCacheSchemaUpgrade:
    def test_a_v1_cache_upgrades_to_current_keeping_its_entries(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        connection: Final[sqlite3.Connection] = sqlite3.connect(cache)
        with connection:
            connection.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            connection.execute(
                "CREATE TABLE pdf_texts (url_key TEXT PRIMARY KEY, status TEXT NOT NULL,"
                " extractor_version INTEGER NOT NULL, upload_name TEXT, byte_count INTEGER,"
                " page_texts TEXT NOT NULL, error TEXT, extracted_at TEXT NOT NULL)"
            )
            connection.execute("INSERT INTO meta VALUES ('schema_version', '1')")
            connection.execute(
                "INSERT INTO pdf_texts VALUES (?, 'no-text', 1, 'scan.pdf', 10, '[\"\"]', NULL, '2026-11-13')",
                (url_key(url("scan.pdf")),),
            )
        connection.close()
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("scan.pdf"))]
        assert (entry.status, entry.ocr_version, entry.ocr_page_count, entry.media) == (
            PdfStatus.NO_TEXT,
            0,
            0,
            Media.PDF,
        )
        assert (entry.caption, entry.caption_version, entry.caption_model) == (None, 0, None)
        check: Final[sqlite3.Connection] = sqlite3.connect(cache)
        assert check.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == "4"
        check.close()

    def test_a_v3_cache_gains_empty_caption_columns(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        connection: Final[sqlite3.Connection] = sqlite3.connect(cache)
        with connection:
            connection.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            connection.execute(
                "CREATE TABLE pdf_texts (url_key TEXT PRIMARY KEY, status TEXT NOT NULL,"
                " extractor_version INTEGER NOT NULL, upload_name TEXT, byte_count INTEGER,"
                " page_texts TEXT NOT NULL, error TEXT, extracted_at TEXT NOT NULL,"
                " ocr_version INTEGER NOT NULL DEFAULT 0, ocr_page_count INTEGER NOT NULL DEFAULT 0,"
                " media TEXT NOT NULL DEFAULT 'pdf')"
            )
            connection.execute("INSERT INTO meta VALUES ('schema_version', '3')")
            connection.execute(
                "INSERT INTO pdf_texts VALUES"
                " (?, 'ok', 1, 'IMG_1.jpeg', 10, '[\"Paint receipt total due\"]', NULL, '2026-11-14', 1, 1, 'raster')",
                (url_key(url("IMG_1.jpeg")),),
            )
        connection.close()
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("IMG_1.jpeg"))]
        assert (entry.media, entry.page_texts, entry.ocr_version) == (Media.RASTER, ("Paint receipt total due",), 1)
        assert (entry.caption, entry.caption_version, entry.caption_model) == (None, 0, None)


_DIAGRAM_SVG: Final[bytes] = b"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">
  <title>Request pipeline</title>
  <desc>How a query flows from the client to the index</desc>
  <style>.label { font: 12px sans-serif; }</style>
  <script>console.log("never indexed")</script>
  <metadata>generator notes, never indexed</metadata>
  <rect x="10" y="10" width="100" height="40"/>
  <text x="20" y="35">Client <tspan font-weight="bold">sends</tspan> a query</text>
  <g><text x="200" y="35">Embedding server</text></g>
  <foreignObject x="10" y="100" width="200" height="40">
    <div xmlns="http://www.w3.org/1999/xhtml">Hybrid ranking with RRF</div>
  </foreignObject>
</svg>
"""


class TestSvgEmbeds:
    def test_image_embeds_and_bare_urls_of_svg_uploads(self) -> None:
        enc: Final[str] = url("Ab3dE.svg.enc")
        plain: Final[str] = url("Xy9Zq.SVG")
        rows: Final[list[dict[str, object]]] = [
            {"uid": "aaaaaaaaa", "string": f"![]({enc})"},
            {"uid": "bbbbbbbbb", "string": f"diagram at {plain} and a photo ![]({url('photo.png')})"},
            {"uid": "ccccccccc", "string": "no attachments, though it mentions .svg files"},
        ]
        assert svg_embeds(rows) == [
            PdfEmbed(host_uid="aaaaaaaaa", url=enc, media=Media.SVG),
            PdfEmbed(host_uid="bbbbbbbbb", url=plain, media=Media.SVG),
        ]

    def test_pdfs_are_not_svgs(self) -> None:
        assert svg_embeds([{"uid": "aaaaaaaaa", "string": f"{{{{pdf: {url('paper.pdf')}}}}}"}]) == []


class TestExtractedSvgText:
    def test_reads_titles_text_runs_and_foreign_objects_in_document_order(self) -> None:
        found: Final[ExtractedText] = extracted_svg_text(_DIAGRAM_SVG)
        assert found.status is PdfStatus.OK
        assert found.page_texts == (
            "Request pipeline How a query flows from the client to the index Client sends a query"
            " Embedding server Hybrid ranking with RRF",
        )
        assert found.error is None

    def test_shapes_without_words_have_no_text(self) -> None:
        shapes: Final[bytes] = b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="5" height="5"/></svg>'
        assert extracted_svg_text(shapes) == ExtractedText(PdfStatus.NO_TEXT, ("",), None)

    def test_malformed_xml_fails_to_parse(self) -> None:
        found: Final[ExtractedText] = extracted_svg_text(b"<svg><text>unclosed</svg>")
        assert (found.status, found.page_texts) == (PdfStatus.PARSE_FAILED, ())
        assert found.error is not None

    def test_external_entities_are_not_resolved(self) -> None:
        hostile: Final[bytes] = (
            b'<?xml version="1.0"?><!DOCTYPE svg [<!ENTITY secret SYSTEM "file:///etc/passwd">]>'
            b'<svg xmlns="http://www.w3.org/2000/svg"><text>before &secret; after the entity text</text></svg>'
        )
        found: Final[ExtractedText] = extracted_svg_text(hostile)
        assert "root:" not in " ".join(found.page_texts)


class TestSvgExtraction:
    def test_an_svg_is_cached_as_a_one_page_svg_entry(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        svg: Final[str] = url("diagram.svg.enc")
        source: Final[FakeSource] = FakeSource(files={svg: _DIAGRAM_SVG})
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, [PdfEmbed(host_uid="aaaaaaaaa", url=svg, media=Media.SVG)], source
        )
        assert summary.outcomes == {PdfStatus.OK: 1}
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(svg)]
        assert (entry.media, len(entry.page_texts), entry.ocr_version) == (Media.SVG, 1, 0)
        assert "Hybrid ranking with RRF" in entry.page_texts[0]

    def test_an_ocr_run_never_refetches_an_svg(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        svg: Final[str] = url("shapes.svg")
        files: Final[dict[str, bytes]] = {svg: b'<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>'}
        embed: Final[list[PdfEmbed]] = [PdfEmbed(host_uid="aaaaaaaaa", url=svg, media=Media.SVG)]
        extract_pdf_texts(cache, embed, FakeSource(files=files))
        assert cached_pdf_texts(cache)[url_key(svg)].status is PdfStatus.NO_TEXT
        stub_ocr(monkeypatch)
        again: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embed, again, ocr=True)
        assert again.fetched == []


def png_of(text: str) -> bytes:
    """A PNG image of *text*, rendered from a one-page PDF (no text layer survives rendering)."""
    page = pypdfium2.PdfDocument(pdf_bytes([text]))[0]
    buffer: Final[io.BytesIO] = io.BytesIO()
    page.render(scale=2).to_pil().save(buffer, format="PNG")
    return buffer.getvalue()


def stub_image_ocr(monkeypatch: pytest.MonkeyPatch, text: str) -> list[int]:
    """Make OCR available and have every image read as *text*; return the list each read appends to."""
    calls: Final[list[int]] = []

    def readable_image_text(image: bytes) -> str:
        calls.append(1)
        return text

    monkeypatch.setattr(pdf_text, "ocr_available", lambda: True)
    monkeypatch.setattr(pdf_text, "readable_image_text", readable_image_text)
    return calls


class TestRasterEmbeds:
    def test_raster_uploads_embedded_linked_or_bare(self) -> None:
        jpeg: Final[str] = url("Ab3dE.jpeg.enc")
        png: Final[str] = url("Xy9Zq.PNG")
        webp: Final[str] = url("Kk2Lm.webp")
        rows: Final[list[dict[str, object]]] = [
            {"uid": "aaaaaaaaa", "string": f"![receipt]({jpeg}) and a diagram ![]({url('d.svg')})"},
            {"uid": "bbbbbbbbb", "string": f"screenshot {png} and [the photo]({webp})"},
            {"uid": "ccccccccc", "string": f"{{{{pdf: {url('paper.pdf')}}}}}"},
        ]
        assert raster_embeds(rows) == [
            PdfEmbed(host_uid="aaaaaaaaa", url=jpeg, media=Media.RASTER),
            PdfEmbed(host_uid="bbbbbbbbb", url=png, media=Media.RASTER),
            PdfEmbed(host_uid="bbbbbbbbb", url=webp, media=Media.RASTER),
        ]


class TestExtractedRasterText:
    @pytest.mark.skipif(not ocr_available(), reason="on-device OCR (macOS Vision via pyobjc) is unavailable")
    def test_vision_reads_an_image(self) -> None:
        found: Final[ExtractedText] = extracted_raster_text(png_of("Warranty covers the roof panels for ten years"))
        assert (found.status, found.ocr_page_count) == (PdfStatus.OK, 1)
        assert found.page_texts == ("Warranty covers the roof panels for ten years",)

    @pytest.mark.skipif(not ocr_available(), reason="on-device OCR (macOS Vision via pyobjc) is unavailable")
    def test_a_blank_image_has_no_text(self) -> None:
        assert extracted_raster_text(png_of("")) == ExtractedText(PdfStatus.NO_TEXT, ("",), None, 0)


class TestRasterExtraction:
    def test_only_an_ocr_run_fetches_a_raster_image(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        photo: Final[str] = url("receipt.jpeg")
        embed: Final[list[PdfEmbed]] = [PdfEmbed(host_uid="aaaaaaaaa", url=photo, media=Media.RASTER)]
        files: Final[dict[str, bytes]] = {photo: b"jpeg bytes"}
        plain: Final[FakeSource] = FakeSource(files=files)
        summary: Final[ExtractionSummary] = extract_pdf_texts(cache, embed, plain)
        assert (plain.fetched, summary.pending_count) == ([], 0)

        calls: Final[list[int]] = stub_image_ocr(monkeypatch, "Receipt for the garden shed paint, total due")
        reading: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embed, reading, ocr=True)
        assert (reading.fetched, len(calls)) == ([photo], 1)
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(photo)]
        assert (entry.media, entry.status, entry.ocr_version, entry.ocr_page_count) == (
            Media.RASTER,
            PdfStatus.OK,
            OCR_VERSION,
            1,
        )

    def test_a_read_image_comes_back_only_for_newer_ocr(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        photo: Final[str] = url("landscape.jpeg")
        embed: Final[list[PdfEmbed]] = [PdfEmbed(host_uid="aaaaaaaaa", url=photo, media=Media.RASTER)]
        files: Final[dict[str, bytes]] = {photo: b"jpeg bytes"}
        stub_image_ocr(monkeypatch, "")
        extract_pdf_texts(cache, embed, FakeSource(files=files), ocr=True)
        assert cached_pdf_texts(cache)[url_key(photo)].status is PdfStatus.NO_TEXT
        again: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embed, again, ocr=True)
        assert again.fetched == []
        monkeypatch.setattr(pdf_text, "OCR_VERSION", OCR_VERSION + 1)
        newer: Final[FakeSource] = FakeSource(files=files)
        extract_pdf_texts(cache, embed, newer, ocr=True)
        assert newer.fetched == [photo]


_SHED_CAPTION: Final[str] = "A photo of a gray garden shed with a red door beside a raised vegetable bed."


class FakeCaptioner:
    """A captioner that answers from memory, recording each image it is asked about."""

    def __init__(
        self,
        answer: Caption = Caption(CaptionOutcome.CAPTIONED, text=_SHED_CAPTION),
        available: bool = True,
    ) -> None:
        self.answer = answer
        self.is_available = available
        self.asked: list[bytes] = []

    @property
    def model(self) -> str:
        return "fake-vl:1b"

    def available(self) -> bool:
        return self.is_available

    def __call__(self, image: bytes) -> Caption:
        self.asked.append(image)
        return self.answer


def raster(*names: str) -> list[PdfEmbed]:
    return [
        PdfEmbed(host_uid=f"host{index:05d}", url=url(name), media=Media.RASTER) for index, name in enumerate(names)
    ]


def image_files(*names: str) -> dict[str, bytes]:
    return {url(name): f"bytes of {name}".encode() for name in names}


class TestCaptions:
    def test_a_captioning_run_fetches_and_captions_an_image_without_ocr(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        captioner: Final[FakeCaptioner] = FakeCaptioner()
        source: Final[FakeSource] = FakeSource(files=image_files("shed.jpeg"))
        summary: Final[ExtractionSummary] = extract_pdf_texts(cache, raster("shed.jpeg"), source, captioner=captioner)
        assert (source.fetched, captioner.asked) == ([url("shed.jpeg")], [b"bytes of shed.jpeg"])
        assert summary.captions == {CaptionOutcome.CAPTIONED: 1}
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("shed.jpeg"))]
        assert (entry.caption, entry.caption_version, entry.caption_model) == (
            _SHED_CAPTION,
            CAPTION_VERSION,
            "fake-vl:1b",
        )
        assert (entry.status, entry.page_texts, entry.ocr_version) == (PdfStatus.NO_TEXT, ("",), 0)

        again: Final[FakeSource] = FakeSource(files=image_files("shed.jpeg"))
        extract_pdf_texts(cache, raster("shed.jpeg"), again, captioner=FakeCaptioner())
        assert again.fetched == []

    def test_an_ocr_run_reads_and_captions_from_one_fetch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        stub_image_ocr(monkeypatch, "Shed paint receipt total due")
        source: Final[FakeSource] = FakeSource(files=image_files("receipt.jpeg"))
        extract_pdf_texts(cache, raster("receipt.jpeg"), source, ocr=True, captioner=FakeCaptioner())
        assert source.fetched == [url("receipt.jpeg")]
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("receipt.jpeg"))]
        assert (entry.status, entry.page_texts, entry.caption) == (
            PdfStatus.OK,
            ("Shed paint receipt total due",),
            _SHED_CAPTION,
        )

    def test_an_image_read_before_is_fetched_once_for_its_caption_keeping_its_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        stub_image_ocr(monkeypatch, "Shed paint receipt total due")
        extract_pdf_texts(cache, raster("receipt.jpeg"), FakeSource(files=image_files("receipt.jpeg")), ocr=True)
        captioning: Final[FakeSource] = FakeSource(files=image_files("receipt.jpeg"))
        extract_pdf_texts(cache, raster("receipt.jpeg"), captioning, captioner=FakeCaptioner())
        assert captioning.fetched == [url("receipt.jpeg")]
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("receipt.jpeg"))]
        assert (entry.status, entry.page_texts, entry.ocr_version, entry.ocr_page_count) == (
            PdfStatus.OK,
            ("Shed paint receipt total due",),
            OCR_VERSION,
            1,
        )
        assert entry.caption == _SHED_CAPTION

    def test_newer_ocr_keeps_the_caption_without_asking_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        stub_image_ocr(monkeypatch, "")
        extract_pdf_texts(
            cache, raster("shed.jpeg"), FakeSource(files=image_files("shed.jpeg")), ocr=True, captioner=FakeCaptioner()
        )
        monkeypatch.setattr(pdf_text, "OCR_VERSION", OCR_VERSION + 1)
        captioner: Final[FakeCaptioner] = FakeCaptioner()
        rereading: Final[FakeSource] = FakeSource(files=image_files("shed.jpeg"))
        extract_pdf_texts(cache, raster("shed.jpeg"), rereading, ocr=True, captioner=captioner)
        assert (rereading.fetched, captioner.asked) == ([url("shed.jpeg")], [])
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("shed.jpeg"))]
        assert (entry.ocr_version, entry.caption, entry.caption_version) == (
            OCR_VERSION + 1,
            _SHED_CAPTION,
            CAPTION_VERSION,
        )

    def test_a_newer_captioning_captions_again(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        extract_pdf_texts(
            cache, raster("shed.jpeg"), FakeSource(files=image_files("shed.jpeg")), captioner=FakeCaptioner()
        )
        monkeypatch.setattr(pdf_text, "CAPTION_VERSION", CAPTION_VERSION + 1)
        newer: Final[FakeSource] = FakeSource(files=image_files("shed.jpeg"))
        extract_pdf_texts(cache, raster("shed.jpeg"), newer, captioner=FakeCaptioner())
        assert newer.fetched == [url("shed.jpeg")]
        assert cached_pdf_texts(cache)[url_key(url("shed.jpeg"))].caption_version == CAPTION_VERSION + 1

    def test_a_declined_image_is_recorded_and_not_asked_again(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        declining: Final[FakeCaptioner] = FakeCaptioner(Caption(CaptionOutcome.DECLINED, error="refusal: I'm sorry"))
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, raster("skeleton.png"), FakeSource(files=image_files("skeleton.png")), captioner=declining
        )
        assert summary.captions == {CaptionOutcome.DECLINED: 1}
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("skeleton.png"))]
        assert (entry.caption, entry.caption_version, entry.caption_model) == (None, CAPTION_VERSION, "fake-vl:1b")
        again: Final[FakeSource] = FakeSource(files=image_files("skeleton.png"))
        extract_pdf_texts(cache, raster("skeleton.png"), again, captioner=FakeCaptioner())
        assert again.fetched == []

    def test_a_failed_caption_keeps_the_text_and_is_retried(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        stub_image_ocr(monkeypatch, "Shed paint receipt total due")
        failing: Final[FakeCaptioner] = FakeCaptioner(Caption(CaptionOutcome.FAILED, error="ConnectionError"))
        summary: Final[ExtractionSummary] = extract_pdf_texts(
            cache, raster("receipt.jpeg"), FakeSource(files=image_files("receipt.jpeg")), ocr=True, captioner=failing
        )
        assert summary.captions == {CaptionOutcome.FAILED: 1}
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("receipt.jpeg"))]
        assert (entry.status, entry.caption, entry.caption_version) == (PdfStatus.OK, None, 0)
        retry: Final[FakeSource] = FakeSource(files=image_files("receipt.jpeg"))
        extract_pdf_texts(cache, raster("receipt.jpeg"), retry, ocr=True, captioner=FakeCaptioner())
        assert retry.fetched == [url("receipt.jpeg")]
        assert cached_pdf_texts(cache)[url_key(url("receipt.jpeg"))].caption == _SHED_CAPTION

    def test_a_failed_recaption_keeps_the_older_caption(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        extract_pdf_texts(
            cache, raster("shed.jpeg"), FakeSource(files=image_files("shed.jpeg")), captioner=FakeCaptioner()
        )
        monkeypatch.setattr(pdf_text, "CAPTION_VERSION", CAPTION_VERSION + 1)
        extract_pdf_texts(
            cache,
            raster("shed.jpeg"),
            FakeSource(files=image_files("shed.jpeg")),
            captioner=FakeCaptioner(Caption(CaptionOutcome.FAILED, error="ReadTimeout")),
        )
        entry: Final[PdfText] = cached_pdf_texts(cache)[url_key(url("shed.jpeg"))]
        assert (entry.caption, entry.caption_version) == (_SHED_CAPTION, CAPTION_VERSION)

    def test_failures_in_a_row_stop_captioning_for_the_run(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        names: Final[list[str]] = [f"photo{index}.jpeg" for index in range(CONSECUTIVE_CAPTION_FAILURE_LIMIT + 2)]
        failing: Final[FakeCaptioner] = FakeCaptioner(Caption(CaptionOutcome.FAILED, error="ConnectionError"))
        source: Final[FakeSource] = FakeSource(files=image_files(*names))
        summary: Final[ExtractionSummary] = extract_pdf_texts(cache, raster(*names), source, captioner=failing)
        assert len(failing.asked) == CONSECUTIVE_CAPTION_FAILURE_LIMIT
        assert source.fetched == [url(name) for name in names[:CONSECUTIVE_CAPTION_FAILURE_LIMIT]]
        assert summary.pending_count == 2

    def test_a_success_resets_the_failure_run(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        names: Final[list[str]] = [f"photo{index}.jpeg" for index in range(2 * CONSECUTIVE_CAPTION_FAILURE_LIMIT)]

        class Flaky(FakeCaptioner):
            def __call__(self, image: bytes) -> Caption:
                self.asked.append(image)
                if len(self.asked) % CONSECUTIVE_CAPTION_FAILURE_LIMIT == 0:
                    return Caption(CaptionOutcome.CAPTIONED, text=_SHED_CAPTION)
                return Caption(CaptionOutcome.FAILED, error="ReadTimeout")

        flaky: Final[Flaky] = Flaky()
        extract_pdf_texts(cache, raster(*names), FakeSource(files=image_files(*names)), captioner=flaky)
        assert len(flaky.asked) == len(names)

    def test_an_unavailable_captioner_fetches_nothing_for_captions(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        captioner: Final[FakeCaptioner] = FakeCaptioner(available=False)
        source: Final[FakeSource] = FakeSource(files=image_files("shed.jpeg"))
        summary: Final[ExtractionSummary] = extract_pdf_texts(cache, raster("shed.jpeg"), source, captioner=captioner)
        assert (source.fetched, captioner.asked, summary.pending_count) == ([], [], 0)

    def test_pdfs_and_svgs_are_never_captioned(self, tmp_path: Path) -> None:
        cache: Final[Path] = tmp_path / "test.pdf-text.db"
        svg: Final[str] = url("layout.svg")
        files: Final[dict[str, bytes]] = {url("shed.pdf"): pdf_bytes([_LINE_ONE]), svg: _DIAGRAM_SVG}
        captioner: Final[FakeCaptioner] = FakeCaptioner()
        extract_pdf_texts(
            cache,
            [*embeds(url("shed.pdf")), PdfEmbed(host_uid="aaaaaaaaa", url=svg, media=Media.SVG)],
            FakeSource(files=files),
            captioner=captioner,
        )
        assert captioner.asked == []
        assert {entry.caption_version for entry in cached_pdf_texts(cache).values()} == {0}
