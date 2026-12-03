"""The MCP server front end: the index's tools over stdio.

Exposes the index to MCP clients as four tools — ``list_indexes`` (the graphs that can be
searched), ``semantic_search`` (hybrid retrieval over a store), ``refresh_index`` (the
incremental refresh), and ``index_stats`` (a store's meta).

Every graph-touching tool takes a required ``graph`` argument, naming a graph by the
nickname it was connected under.  Requiring it is deliberate: several graphs are typically
connected at once, and a server-wide default would silently answer from whichever graph the
process happened to be configured for — a wrong answer that reads exactly like a right one.
``list_indexes`` exists so a caller can discover the legal values rather than guess.

Graph identity, the shared Local API port, and per-graph tokens all come from Roam's own
config files (see :mod:`roam_semantic_search.graph_registry`), so this server needs no
graph configuration of its own.  The remaining environment variables are:

- ``ROAM_SEMANTIC_SEARCH_OLLAMA_URL`` — the local embedding server, when not the default.
- ``ROAM_SEMANTIC_SEARCH_MAX_STALENESS`` — the auto-refresh staleness threshold, in
  seconds (default 3600); a negative value disables auto-refresh entirely.
- ``ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW`` — when truthy, an auto-refresh runs only
  for a graph Roam Desktop reports open.  A Local API request naming a graph Roam does
  not have open makes Roam open a window for it, which for an encrypted graph is an
  unlock prompt; skipping the graphs Roam certainly cannot serve avoids that, though an
  open encrypted graph may still be locked and prompt anyway (see
  :mod:`roam_semantic_search.graph_windows`).  An explicit ``refresh_index`` call is
  never gated — asking for it is deliberate.

Every refresh this server runs — automatic or ``refresh_index`` — carries the interactive
PDF budget (:data:`~roam_semantic_search.refresh.INTERACTIVE_PDF_FETCH_BUDGET` and
:data:`~roam_semantic_search.refresh.INTERACTIVE_MAX_PDF_EMBEDS`): it fetches and embeds a
bounded slice of any PDF backlog and reports the remainder, so no call waits on minutes of
PDF work.  The CLI's ``refresh`` and ``extract-pdfs`` work a backlog through.

A running server keeps the code it started with, and the app that launched it keeps
reporting it healthy, so a server outliving a change to this project — or to guffin —
would go on answering from old code, at best failing opaquely against an index or cache
the new code wrote.  The server therefore fingerprints the source files it loaded at
startup and checks them before every tool call: once any file's *content* has changed on
disk, every call fails with a message saying to restart the server
(:func:`ensure_current_code`).  A rewrite with identical content — a git branch switch,
say — does not count.

A search answers from the index — a snapshot — never from the live graph.  To bound how
stale an answer can be, ``semantic_search`` first auto-refreshes the index when its last
capture is older than the staleness threshold; a failed refresh (most commonly Roam
Desktop not running) degrades gracefully to the existing snapshot, and every response
reports what happened in its ``refresh`` field so staleness is visible, never silent.

Tool functions are wired by the MCP server framework (their signatures become the
tool schemas), so they carry no ``@validate_call`` — the framework validates arguments.
"""

import enum
import hashlib
import logging
import os
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, NamedTuple

from mcp.server import MCPServer
from pydantic import BaseModel, ConfigDict, validate_call

from roam_semantic_search.embed import DEFAULT_OLLAMA_URL
from roam_semantic_search.graph_registry import RegisteredGraph, api_endpoint_for, registered_graphs, resolve_graph
from roam_semantic_search.graph_windows import WindowState, window_state_for
from roam_semantic_search.query import SearchHit, search_store
from roam_semantic_search.refresh import (
    INTERACTIVE_MAX_PDF_EMBEDS,
    INTERACTIVE_PDF_FETCH_BUDGET,
    RefreshSummary,
    refresh_store,
)
from roam_semantic_search.store import StoreMeta, default_db_path, read_meta

logger = logging.getLogger(__name__)

server: Final[MCPServer] = MCPServer(
    "roam-semantic-search",
    instructions=(
        "Fully local semantic search over the user's Roam Research graphs. Several graphs may be"
        " connected, so every tool requires a graph argument (its nickname) — call list_indexes"
        " first to see which graphs are connected and which have a searchable index. Results carry"
        " Roam uids — reference a hit as ((uid)) in Roam contexts. A hit of kind 'pdf' is a passage"
        " of a PDF attached in the graph, and one of kind 'image' is text read from an attached image"
        " (an SVG's XML, or a photo or screenshot by OCR): its uid is the block carrying the attachment,"
        " attachment_name names it, and"
        " attachment_page gives a PDF's page. An image hit's attachment_caption, when present, is what a"
        " local vision model says the image shows — a machine description, not the user's words — and its"
        " text is what the image itself says, possibly nothing. A hit carries no image: to let the user"
        " see an attachment, offer to open the hit's block in Roam Desktop's right sidebar (the Roam MCP"
        " server's open_sidebar, with the hit's uid), where Roam shows it and nothing leaves the machine —"
        " but only when the search response's graph_window is 'open'. Otherwise say the graph must first"
        " be open in Roam Desktop: a request naming a graph Roam does not have open makes Roam open it,"
        " and an encrypted graph then asks for its password. An index is a snapshot of its"
        " graph: call refresh_index first when freshness matters (needs Roam Desktop running)."
    ),
)


DEFAULT_MAX_STALENESS_SECONDS: Final[int] = 3600

_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})


class RefreshOutcome(enum.StrEnum):
    """What the pre-search staleness check did."""

    FRESH = "fresh"
    REFRESHED = "refreshed"
    REFRESH_FAILED = "refresh-failed"
    DISABLED = "disabled"
    WINDOW_CLOSED = "window-closed"


class AutoRefresh(BaseModel):
    """The pre-search staleness check's outcome, reported so staleness is never silent.

    Attributes:
        outcome: What the check did.
        age_seconds: How old the index's last capture was when checked, or ``None``
            when the store carries no parseable capture moment (treated as stale).
        threshold_seconds: The staleness threshold the age was judged against.
        error: Why a refresh failed, when one did — most commonly Roam Desktop not
            running; the search then answered from the existing snapshot.
        summary: What a refresh that ran did, including any PDF work it left pending
            (``pdf_pending_count``, ``embed_deferred_count``) for a later refresh.
    """

    model_config = ConfigDict(frozen=True)

    outcome: RefreshOutcome
    age_seconds: float | None
    threshold_seconds: int
    error: str | None = None
    summary: RefreshSummary | None = None


class SearchResponse(BaseModel):
    """A ``semantic_search`` answer: the ranked hits plus the index's identity.

    Attributes:
        hits: The ranked search hits, best first.
        index: The store's provenance and embedding-model facts (including
            ``refreshed_at``, so a caller can judge staleness).
        refresh: What the pre-search staleness check did — whether these hits come
            from a just-refreshed index or an aging snapshot.
        graph_window: Whether Roam Desktop reports the graph open, asked without naming
            it to Roam — so whether a hit's block can be opened in Roam without making
            Roam open the graph.
    """

    model_config = ConfigDict(frozen=True)

    hits: tuple[SearchHit, ...]
    index: StoreMeta
    refresh: AutoRefresh
    graph_window: WindowState


class IndexSummary(BaseModel):
    """One connected graph and the state of its index.

    Attributes:
        nickname: The label to pass as a tool's ``graph`` argument.
        name: The canonical Roam graph name.
        graph_type: Whether the graph's storage is cloud-hosted or local-only.
        indexed: Whether a built index exists for the graph.
        db_path: Where that index lives, whether or not it exists yet.
    """

    model_config = ConfigDict(frozen=True)

    nickname: str
    name: str
    graph_type: str
    indexed: bool
    db_path: str


_WATCHED_PACKAGES: Final[frozenset[str]] = frozenset({"roam_semantic_search", "guffin"})
"""Top-level packages whose loaded source files the stale-code check watches."""


class SourceFingerprint(NamedTuple):
    """One loaded source file as it was at startup.

    Attributes:
        mtime_ns: Its modification time, in nanoseconds.
        size: Its size in bytes.
        digest: The SHA-256 hex digest of its content.
    """

    mtime_ns: int
    size: int
    digest: str


def _digest(path: str) -> str:
    """The SHA-256 hex digest of a file's content."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loaded_source_fingerprints(packages: frozenset[str] = _WATCHED_PACKAGES) -> dict[str, SourceFingerprint]:
    """The fingerprint of every loaded source file of *packages*, by path.

    Args:
        packages: Top-level package names whose loaded modules are fingerprinted.

    Returns:
        A :class:`SourceFingerprint` per ``.py`` file of a module of *packages* currently in
        :data:`sys.modules`.
    """
    fingerprints: Final[dict[str, SourceFingerprint]] = {}
    for name, module in list(sys.modules.items()):
        path: object = getattr(module, "__file__", None)
        if name.partition(".")[0] not in packages or not isinstance(path, str) or not path.endswith(".py"):
            continue
        try:
            status: os.stat_result = os.stat(path)
            fingerprints[path] = SourceFingerprint(status.st_mtime_ns, status.st_size, _digest(path))
        except OSError:
            continue
    return fingerprints


def changed_sources(baseline: Mapping[str, SourceFingerprint]) -> list[str]:
    """The files of *baseline* whose content has changed, or that vanished.

    A file whose modification time and size are as recorded is taken as unchanged without
    being read.  One whose time or size moved is read and its content compared: a git
    branch switch, a fast-forward, or a stash round trip rewrites files with identical
    content and a new time, and that must not count as a change.

    Args:
        baseline: The fingerprints :func:`loaded_source_fingerprints` recorded, by path.

    Returns:
        The changed paths, sorted.
    """
    changed: Final[list[str]] = []
    for path, recorded in baseline.items():
        try:
            status: os.stat_result = os.stat(path)
            if (status.st_mtime_ns, status.st_size) == (recorded.mtime_ns, recorded.size):
                continue
            if status.st_size == recorded.size and _digest(path) == recorded.digest:
                continue
        except OSError:
            pass
        changed.append(path)
    return sorted(changed)


def ensure_current_code() -> None:
    """Refuse to serve once the code this server loaded has changed on disk.

    Raises:
        RuntimeError: If any source file loaded at startup changed since — naming one,
            and saying how to restart the server.
    """
    changed: Final[list[str]] = changed_sources(_STARTUP_SOURCES)
    if not changed:
        return
    logger.warning("source changed since startup; refusing to serve: %s", changed)
    raise RuntimeError(
        f"roam-semantic-search's code changed after this MCP server started ({len(changed)} file(s), e.g."
        f" {Path(changed[0]).name}), so it is still running the old code and may misread the index."
        " Restart the server: quit and reopen the Claude app (⌘Q), or restart the terminal `claude` session."
    )


def _ollama_url() -> str:
    """The local embedding server's base URL, from the environment."""
    return os.environ.get("ROAM_SEMANTIC_SEARCH_OLLAMA_URL") or DEFAULT_OLLAMA_URL


def _max_staleness_seconds() -> int:
    """The auto-refresh staleness threshold, from the environment; negative disables."""
    raw: Final[str | None] = os.environ.get("ROAM_SEMANTIC_SEARCH_MAX_STALENESS")
    if not raw:
        return DEFAULT_MAX_STALENESS_SECONDS
    try:
        return int(raw)
    except ValueError:
        logger.warning("ignoring non-integer ROAM_SEMANTIC_SEARCH_MAX_STALENESS=%r", raw)
        return DEFAULT_MAX_STALENESS_SECONDS


def _require_open_window() -> bool:
    """Whether an auto-refresh may run only for a graph with an open Roam Desktop window."""
    raw: Final[str | None] = os.environ.get("ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW")
    return raw is not None and raw.strip().casefold() in _TRUTHY


@validate_call
def index_age_seconds(meta: StoreMeta, now: datetime) -> float | None:
    """How old a store's last capture is, judged at *now*.

    The capture moment is the latest refresh when one has run, else the build.  A naive
    stored timestamp is taken as UTC.

    Args:
        meta: The store's meta facts.
        now: The moment to judge age at; must be timezone-aware.

    Returns:
        The age in seconds (negative if the capture claims to be in the future), or
        ``None`` when the store carries no parseable capture moment.
    """
    stamp: Final[str | None] = meta.refreshed_at or meta.built_at
    if not stamp:
        return None
    try:
        captured: datetime = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if captured.tzinfo is None:
        captured = captured.replace(tzinfo=UTC)
    return (now - captured).total_seconds()


def _ensured_fresh(graph: str, db_path: Path) -> AutoRefresh:
    """Refresh *graph*'s store when its snapshot is older than the staleness threshold.

    A failed refresh is an outcome, not an error: search must keep answering from the
    existing snapshot when Roam Desktop is closed, so the failure is reported in the
    returned outcome rather than raised.  Under
    ``ROAM_SEMANTIC_SEARCH_REQUIRE_OPEN_WINDOW`` a graph Roam Desktop does not report open
    is not refreshed at all, since the attempt would make Roam open a window.
    """
    threshold: Final[int] = _max_staleness_seconds()
    if threshold < 0:
        return AutoRefresh(outcome=RefreshOutcome.DISABLED, age_seconds=None, threshold_seconds=threshold)

    age: Final[float | None] = index_age_seconds(read_meta(db_path), datetime.now(UTC))
    if age is not None and age <= threshold:
        return AutoRefresh(outcome=RefreshOutcome.FRESH, age_seconds=age, threshold_seconds=threshold)

    resolved: Final[RegisteredGraph] = resolve_graph(graph)
    if _require_open_window() and window_state_for(resolved.name) is not WindowState.OPEN:
        logger.info("skipping auto-refresh of %r: no Roam Desktop window open on it", graph)
        return AutoRefresh(outcome=RefreshOutcome.WINDOW_CLOSED, age_seconds=age, threshold_seconds=threshold)

    try:
        summary: Final[RefreshSummary | None] = _interactive_refresh(db_path, resolved)
    except Exception as exc:  # noqa: BLE001 — degrade to the snapshot, whatever the cause
        logger.warning("auto-refresh of %r failed; answering from the snapshot: %s", graph, exc)
        return AutoRefresh(
            outcome=RefreshOutcome.REFRESH_FAILED, age_seconds=age, threshold_seconds=threshold, error=str(exc)
        )
    return AutoRefresh(outcome=RefreshOutcome.REFRESHED, age_seconds=age, threshold_seconds=threshold, summary=summary)


def _interactive_refresh(db_path: Path, graph: RegisteredGraph) -> RefreshSummary:
    """Refresh *graph*'s store under the interactive PDF budget."""
    return refresh_store(
        db_path,
        api_endpoint_for(graph),
        ollama_url=_ollama_url(),
        pdf_fetch_budget=INTERACTIVE_PDF_FETCH_BUDGET,
        max_pdf_embeds=INTERACTIVE_MAX_PDF_EMBEDS,
    )


def _store_for(graph: str) -> Path:
    """The index store of the graph *graph* names.

    Args:
        graph: A connected graph's nickname or canonical name.

    Returns:
        The store's path.

    Raises:
        RuntimeError: If no such graph is connected, or it has no built index.
    """
    resolved: Final[RegisteredGraph] = resolve_graph(graph)
    db_path: Final[Path] = default_db_path(resolved.name)
    if not db_path.exists():
        raise RuntimeError(
            f"graph {graph!r} has no index at {db_path} — build one with "
            f"`roam-semantic-search build --graph {resolved.name}`"
        )
    return db_path


_STARTUP_SOURCES: Final[dict[str, SourceFingerprint]] = loaded_source_fingerprints()
"""The source files this server loaded, as they were at startup (every import above is done)."""


@server.tool()
def list_indexes() -> tuple[IndexSummary, ...]:
    """The graphs connected on this machine, and which of them can be searched.

    Call this before the other tools: they each require a ``graph`` argument, and this
    reports the nicknames that are legal values along with whether each graph has been
    indexed yet.

    Returns:
        One summary per connected graph, in registry order.
    """
    ensure_current_code()
    return tuple(
        IndexSummary(
            nickname=graph.nickname or graph.name,
            name=graph.name,
            graph_type=str(graph.graph_type),
            indexed=default_db_path(graph.name).exists(),
            db_path=str(default_db_path(graph.name)),
        )
        for graph in registered_graphs()
    )


@server.tool()
def semantic_search(graph: str, query: str, k: int = 10) -> SearchResponse:
    """Search one Roam graph's local semantic index by meaning.

    Hybrid retrieval: the query is embedded locally and ranked against every
    record's vector, fused (reciprocal rank fusion) with a BM25 keyword ranking.
    Each hit carries the Roam uid — reference it as ``((uid))`` — plus its page,
    breadcrumb context path, and plain text.  Its ``kind`` is ``page``, ``block``, ``pdf``
    (a passage of a PDF attached in the graph), or ``image`` (text read from an attached
    image — an SVG's, or a raster image's by OCR).  An attachment hit's ``uid`` is the block that carries the
    attachment, ``attachment_name`` names it, and ``attachment_page`` gives a PDF's page;
    each attachment appears at most once, as its best-matching passage.  An ``image`` hit's
    ``attachment_caption``, when present, is what a local vision model says the image shows
    (a machine description, not the user's words); its ``text`` is then what the image
    itself says, possibly nothing.

    The index is a snapshot, but staleness is bounded: when the last capture is older
    than the staleness threshold (``ROAM_SEMANTIC_SEARCH_MAX_STALENESS``, default one
    hour) the index is refreshed before searching.  A failed refresh — most commonly
    Roam Desktop not running — degrades gracefully to the snapshot, as does a graph
    Roam Desktop does not report open when the deployment forbids opening one;
    the response's ``refresh`` field says which of these happened, so check it when
    currency matters.

    A hit carries no image or file.  The response's ``graph_window`` is ``open`` when
    Roam Desktop reports the graph open, ``closed`` when it does not, and ``unknown`` when
    Roam gives no answer.  Only when it is ``open`` can a hit's block be opened in Roam —
    the Roam MCP server's ``open_sidebar`` with the hit's ``uid`` — for the user to see an
    attachment without Roam opening the graph (an encrypted graph would ask for its
    password).

    Args:
        graph: Which graph to search, by nickname — see ``list_indexes``.
        query: Natural-language query — paraphrase works; exact terms also rank.
        k: Maximum hits returned (default 10).

    Returns:
        The ranked hits, the index's identity and freshness facts, and what the
        pre-search staleness check did.
    """
    ensure_current_code()
    db_path: Final[Path] = _store_for(graph)
    refresh: Final[AutoRefresh] = _ensured_fresh(graph, db_path)
    hits: Final[list[SearchHit]] = search_store(db_path, query, k=k, ollama_url=_ollama_url())
    return SearchResponse(
        hits=tuple(hits),
        index=read_meta(db_path),
        refresh=refresh,
        graph_window=window_state_for(resolve_graph(graph).name),
    )


@server.tool()
def refresh_index(graph: str) -> RefreshSummary:
    """Incrementally refresh one graph's index from the live Roam graph.

    Fetches the whole graph through the Roam Local API (Roam Desktop must be
    running), re-embeds only records whose content changed, and deletes records
    whose entities vanished.  New attached PDFs are fetched and embedded within a
    bounded budget (about ten PDFs and 250 passages per call); the summary's
    ``pdf_pending_count`` and ``embed_deferred_count`` report what is left, which a
    later call — or the CLI's ``refresh`` — picks up.  Typically answers in a few
    seconds; the no-change case is around two.

    Args:
        graph: Which graph to refresh, by nickname — see ``list_indexes``.

    Returns:
        Counts of what the refresh embedded, deleted, and left untouched.
    """
    ensure_current_code()
    return _interactive_refresh(_store_for(graph), resolve_graph(graph))


@server.tool()
def index_stats(graph: str) -> StoreMeta:
    """One index's provenance: graph, embedding model, record count, build/refresh moments.

    Args:
        graph: Which graph's index to report on, by nickname — see ``list_indexes``.

    Returns:
        The store's meta facts.
    """
    ensure_current_code()
    return read_meta(_store_for(graph))


def main() -> None:
    """Run the MCP server over stdio."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    server.run()


if __name__ == "__main__":
    main()
