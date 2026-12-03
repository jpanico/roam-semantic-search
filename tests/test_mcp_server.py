"""Tests for the MCP server's staleness judgment."""

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pytest

from roam_semantic_search import mcp_server
from roam_semantic_search.graph_registry import RegisteredGraph
from roam_semantic_search.graph_windows import WindowState
from roam_semantic_search.mcp_server import AutoRefresh, RefreshOutcome, _require_open_window, index_age_seconds
from roam_semantic_search.refresh import INTERACTIVE_MAX_PDF_EMBEDS, INTERACTIVE_PDF_FETCH_BUDGET, RefreshSummary
from roam_semantic_search.store import StoreMeta

NOW: Final[datetime] = datetime(2026, 8, 7, 18, 0, 0, tzinfo=UTC)


def meta_with(built_at: str, refreshed_at: str | None) -> StoreMeta:
    """A StoreMeta whose non-timestamp fields are irrelevant boilerplate."""
    return StoreMeta(
        graph_name="G",
        embed_model="m",
        dimension=8,
        built_at=built_at,
        record_count=1,
        refreshed_at=refreshed_at,
    )


class TestIndexAgeSeconds:
    """index_age_seconds: the store's capture age, judged at a supplied moment."""

    def test_refresh_moment_wins_over_build_moment(self) -> None:
        """A refreshed store is as old as its refresh, not its build."""
        meta: Final[StoreMeta] = meta_with("2026-08-01T00:00:00+00:00", "2026-08-07T17:30:00+00:00")
        assert index_age_seconds(meta, NOW) == pytest.approx(1800.0)

    def test_never_refreshed_store_ages_from_its_build(self) -> None:
        """With no refresh recorded, the build moment is the capture moment."""
        meta: Final[StoreMeta] = meta_with("2026-08-07T16:00:00+00:00", None)
        assert index_age_seconds(meta, NOW) == pytest.approx(7200.0)

    def test_naive_timestamp_is_taken_as_utc(self) -> None:
        """A stored timestamp without an offset is interpreted as UTC, not local time."""
        meta: Final[StoreMeta] = meta_with("2026-08-07T17:00:00", None)
        assert index_age_seconds(meta, NOW) == pytest.approx(3600.0)

    def test_future_capture_is_negative_age(self) -> None:
        """A capture claiming to postdate now yields a negative age rather than an error."""
        meta: Final[StoreMeta] = meta_with("2026-08-07T19:00:00+00:00", None)
        assert index_age_seconds(meta, NOW) == pytest.approx(-3600.0)

    def test_unparseable_timestamp_is_none(self) -> None:
        """A garbage capture moment reports as unknown (None), which callers treat as stale."""
        meta: Final[StoreMeta] = meta_with("not-a-moment", None)
        assert index_age_seconds(meta, NOW) is None

    def test_unparseable_refresh_falls_back_to_nothing_not_build(self) -> None:
        """The refresh moment, once present, is authoritative — a broken one is not silently
        replaced by the older build moment, which would understate staleness."""
        meta: Final[StoreMeta] = meta_with("2026-08-07T16:00:00+00:00", "garbage")
        assert index_age_seconds(meta, NOW) is None


class TestRequireOpenWindow:
    """_require_open_window: the environment's open-window requirement, read truthily."""

    @pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", " on "])
    def test_truthy_spellings_require_an_open_window(self, raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """The documented truthy spellings all turn the requirement on."""
        monkeypatch.setenv("ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW", raw)
        assert _require_open_window() is True

    @pytest.mark.parametrize("raw", ["0", "false", "no", "off", ""])
    def test_other_values_leave_it_off(self, raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """Anything else leaves auto-refresh ungated, as it was before the flag existed."""
        monkeypatch.setenv("ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW", raw)
        assert _require_open_window() is False

    def test_unset_leaves_it_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unset variable preserves the behaviour that predates the flag."""
        monkeypatch.delenv("ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW", raising=False)
        assert _require_open_window() is False


def stub_auto_refresh(monkeypatch: pytest.MonkeyPatch, state: WindowState, required: bool) -> list[str]:
    """Stand a stale store in front of a recording refresh; report the graphs it reached.

    Args:
        monkeypatch: The patcher to install the stubs through.
        state: The window state the graph should appear to be in.
        required: Whether the environment demands an open window.

    Returns:
        The list a stubbed refresh appends each reached graph name to.
    """
    reached: Final[list[str]] = []

    def read_meta(db_path: Path) -> StoreMeta:
        return meta_with("2020-01-01T00:00:00+00:00", None)

    def resolve_graph(selector: str) -> RegisteredGraph:
        return RegisteredGraph(name=selector)

    def window_state_for(graph_name: str) -> WindowState:
        return state

    def api_endpoint_for(graph: RegisteredGraph) -> str:
        return graph.name

    def refresh_store(db_path: Path, endpoint: str, **kwargs: object) -> None:
        reached.append(endpoint)

    monkeypatch.setenv("ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW", "1" if required else "0")
    monkeypatch.setattr(mcp_server, "read_meta", read_meta)
    monkeypatch.setattr(mcp_server, "resolve_graph", resolve_graph)
    monkeypatch.setattr(mcp_server, "window_state_for", window_state_for)
    monkeypatch.setattr(mcp_server, "api_endpoint_for", api_endpoint_for)
    monkeypatch.setattr(mcp_server, "refresh_store", refresh_store)
    return reached


class TestEnsuredFreshWindowGate:
    """_ensured_fresh: whether a stale index is refreshed when its graph has no open window."""

    def test_closed_window_skips_the_refresh(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The whole point: an automatic refresh skips a graph Roam cannot serve."""
        reached: Final[list[str]] = stub_auto_refresh(monkeypatch, WindowState.CLOSED, required=True)
        outcome: Final[AutoRefresh] = mcp_server._ensured_fresh("SCFH", Path("ignored.db"))
        assert outcome.outcome is RefreshOutcome.WINDOW_CLOSED
        assert reached == []

    def test_unknown_window_state_also_skips(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An unreadable list is not a listing, so it cannot satisfy the requirement."""
        reached: Final[list[str]] = stub_auto_refresh(monkeypatch, WindowState.UNKNOWN, required=True)
        outcome: Final[AutoRefresh] = mcp_server._ensured_fresh("SCFH", Path("ignored.db"))
        assert outcome.outcome is RefreshOutcome.WINDOW_CLOSED
        assert reached == []

    def test_open_window_refreshes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An open graph is refreshed exactly as before."""
        reached: Final[list[str]] = stub_auto_refresh(monkeypatch, WindowState.OPEN, required=True)
        outcome: Final[AutoRefresh] = mcp_server._ensured_fresh("hippo", Path("ignored.db"))
        assert outcome.outcome is RefreshOutcome.REFRESHED
        assert reached == ["hippo"]

    def test_requirement_off_refreshes_a_closed_graph(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without the requirement the window state is not consulted at all."""
        reached: Final[list[str]] = stub_auto_refresh(monkeypatch, WindowState.CLOSED, required=False)
        outcome: Final[AutoRefresh] = mcp_server._ensured_fresh("SCFH", Path("ignored.db"))
        assert outcome.outcome is RefreshOutcome.REFRESHED
        assert reached == ["SCFH"]


class TestSearchReportsGraphWindow:
    """semantic_search says whether Roam has the graph open, so a hit's block can be opened there safely."""

    @pytest.mark.parametrize("state", list(WindowState))
    def test_the_window_state_rides_with_the_hits(self, monkeypatch: pytest.MonkeyPatch, state: WindowState) -> None:
        asked: Final[list[str]] = []

        def ensure_current_code() -> None:
            return None

        def store_for(graph: str) -> Path:
            return Path("ignored.db")

        def ensured_fresh(graph: str, db_path: Path) -> AutoRefresh:
            return AutoRefresh(outcome=RefreshOutcome.FRESH, age_seconds=1.0, threshold_seconds=3600)

        def search_store(db_path: Path, query: str, **kwargs: object) -> list[object]:
            return []

        def read_meta(db_path: Path) -> StoreMeta:
            return meta_with("2026-08-07T17:00:00+00:00", None)

        def resolve_graph(selector: str) -> RegisteredGraph:
            return RegisteredGraph(name="hippo")

        def window_state_for(graph_name: str) -> WindowState:
            asked.append(graph_name)
            return state

        monkeypatch.setattr(mcp_server, "ensure_current_code", ensure_current_code)
        monkeypatch.setattr(mcp_server, "_store_for", store_for)
        monkeypatch.setattr(mcp_server, "_ensured_fresh", ensured_fresh)
        monkeypatch.setattr(mcp_server, "search_store", search_store)
        monkeypatch.setattr(mcp_server, "read_meta", read_meta)
        monkeypatch.setattr(mcp_server, "resolve_graph", resolve_graph)
        monkeypatch.setattr(mcp_server, "window_state_for", window_state_for)
        assert mcp_server.semantic_search("brain", "anything").graph_window is state
        assert asked == ["hippo"]


class TestInteractivePdfBudget:
    """Every refresh the server runs carries the interactive PDF budget, and reports what it left."""

    def test_auto_refresh_is_budgeted_and_reports_the_remainder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub_auto_refresh(monkeypatch, WindowState.OPEN, required=True)
        received: Final[dict[str, object]] = {}
        leftover: Final[RefreshSummary] = RefreshSummary(
            embedded_count=250,
            deleted_count=0,
            unchanged_count=10,
            record_count=260,
            pdf_fetched_count=10,
            pdf_pending_count=40,
            embed_deferred_count=900,
        )

        def refresh_store(db_path: Path, endpoint: str, **kwargs: object) -> RefreshSummary:
            received.update(kwargs)
            return leftover

        monkeypatch.setattr(mcp_server, "refresh_store", refresh_store)
        outcome: Final[AutoRefresh] = mcp_server._ensured_fresh("hippo", Path("ignored.db"))
        assert received["pdf_fetch_budget"] == INTERACTIVE_PDF_FETCH_BUDGET
        assert received["max_pdf_embeds"] == INTERACTIVE_MAX_PDF_EMBEDS
        assert not received.get("ocr", False)  # OCR is a second a page: never in a call someone waits on
        assert outcome.summary == leftover


def _recorded(path: Path) -> dict[str, mcp_server.SourceFingerprint]:
    status = path.stat()
    digest: Final[str] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {str(path): mcp_server.SourceFingerprint(status.st_mtime_ns, status.st_size, digest)}


def _bump_mtime(path: Path) -> None:
    status = path.stat()
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000_000))


class TestStaleCodeGuard:
    """A server whose code changed on disk after it started refuses to serve, and says to restart it."""

    def test_unchanged_sources_pass(self, tmp_path: Path) -> None:
        source: Final[Path] = tmp_path / "module.py"
        source.write_text("x = 1\n")
        assert mcp_server.changed_sources(_recorded(source)) == []

    def test_an_edited_or_removed_source_is_reported(self, tmp_path: Path) -> None:
        source: Final[Path] = tmp_path / "module.py"
        source.write_text("x = 1\n")
        baseline: Final[dict[str, mcp_server.SourceFingerprint]] = _recorded(source)
        source.write_text("x = 2  # edited\n")
        assert mcp_server.changed_sources(baseline) == [str(source)]
        source.unlink()
        assert mcp_server.changed_sources(baseline) == [str(source)]

    def test_a_rewrite_with_identical_content_is_not_a_change(self, tmp_path: Path) -> None:
        """A git branch switch or fast-forward rewrites files unchanged, with a new modification time."""
        source: Final[Path] = tmp_path / "module.py"
        source.write_text("x = 1\n")
        baseline: Final[dict[str, mcp_server.SourceFingerprint]] = _recorded(source)
        source.write_text("x = 1\n")
        _bump_mtime(source)
        assert mcp_server.changed_sources(baseline) == []

    def test_a_same_size_edit_is_caught_by_content(self, tmp_path: Path) -> None:
        source: Final[Path] = tmp_path / "module.py"
        source.write_text("x = 1\n")
        baseline: Final[dict[str, mcp_server.SourceFingerprint]] = _recorded(source)
        source.write_text("x = 2\n")
        _bump_mtime(source)
        assert mcp_server.changed_sources(baseline) == [str(source)]

    def test_a_stale_server_refuses_every_tool(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source: Final[Path] = tmp_path / "query.py"
        source.write_text("x = 1\n")
        monkeypatch.setattr(mcp_server, "_STARTUP_SOURCES", _recorded(source))
        source.write_text("x = 2  # edited after the server started\n")
        with pytest.raises(RuntimeError, match=r"query\.py.*Restart the server"):
            mcp_server.list_indexes()
        with pytest.raises(RuntimeError, match="Restart the server"):
            mcp_server.semantic_search("brain", "anything")
        with pytest.raises(RuntimeError, match="Restart the server"):
            mcp_server.refresh_index("brain")
        with pytest.raises(RuntimeError, match="Restart the server"):
            mcp_server.index_stats("brain")

    def test_the_baseline_covers_this_package_and_guffin(self) -> None:
        watched: Final[set[str]] = set(mcp_server._STARTUP_SOURCES)
        assert mcp_server.__file__ in watched
        assert any("/guffin/" in path for path in watched)
        assert mcp_server.changed_sources(mcp_server._STARTUP_SOURCES) == []
