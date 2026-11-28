"""Which graphs Roam Desktop has open, as Roam Desktop itself reports them.

Roam Desktop's Local API answers ``GET /api/graphs/open`` with the graphs it has open:

.. code-block:: json

    {"success": true,
     "result": [{"name": "SCFH", "type": "hosted"}, {"name": "hippo", "type": "hosted"}]}

The route names no graph and takes no bearer token, so asking it can never make Roam open a
window.  A request *addressed* to a graph (``/api/<name>``) is different: for a graph Roam
does not have open, the request itself makes Roam open a window for it, which for an
encrypted graph is an unlock prompt awaiting a human.  A caller that must not provoke that
asks this route first.  (roam-mcp's ``connect`` asks it too.)

The answer is Roam's live state.  An earlier version of this module read Roam's
window-restore list (``user-config.edn``) instead, on the belief that the Local API had no
graph-agnostic route.  Roam writes that file on its own schedule: on 2026-11-28 it still
listed only the window Roam had been launched with three days earlier, so a graph opened
since was reported closed and its refresh skipped, while this route listed it at once.

**What "open" does and does not prove.**  The reply names each graph and its type, nothing
more.  It does not say whether an encrypted graph behind a window is unlocked, and whether a
graph listed while it awaits its password is served without a prompt is unverified.  So
:data:`WindowState.OPEN` clears a caller to try; it does not promise the request is served.

**Only hosted graphs count.**  This project reaches a graph through ``/api/<name>``, which
addresses the hosted graph of that name (an offline one takes ``?type=offline``), so an open
offline graph must not vouch for a hosted graph that shares its name.

:data:`WindowState.UNKNOWN` stays distinct from :data:`WindowState.CLOSED`: no answer — Roam
Desktop not running, its Local API off, or a reply this module does not recognize — says
nothing about the graph, and a caller gating a side effect on the answer will usually want
to treat the two differently.

Public symbols:

- :data:`OPEN_GRAPHS_TIMEOUT_SECONDS` — how long to wait for Roam Desktop's answer.
- :class:`WindowState` — whether a graph is open, is not, or cannot be told.
- :class:`OpenGraph` — one graph Roam Desktop reports open: its name and type.
- :func:`open_graphs` — the graphs Roam Desktop reports open, or ``None`` without an answer.
- :func:`open_graph_names` — the open hosted graphs' names, or ``None`` without an answer.
- :func:`window_state_for` — one hosted graph's state.
"""

import enum
import logging
from typing import Final

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, validate_call

from roam_semantic_search.graph_registry import GraphType, local_api_port

logger = logging.getLogger(__name__)

OPEN_GRAPHS_TIMEOUT_SECONDS: Final[float] = 5.0
"""How long to wait for Roam Desktop's list of open graphs; it answers from memory, at once."""

_OPEN_GRAPHS_PATH: Final[str] = "/api/graphs/open"


class WindowState(enum.StrEnum):
    """Whether Roam Desktop reports a graph open.

    ``OPEN`` means only that Roam lists the graph.  It does not establish that an encrypted
    graph is unlocked, so it never promises that a Local API request will be served without
    raising an unlock prompt.  ``CLOSED`` is conclusive in its own direction: Roam answered,
    and the graph is not among those it has open.

    ``UNKNOWN`` is deliberately distinct from ``CLOSED``: Roam gave no answer, which says
    nothing about the graph.
    """

    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class OpenGraph(BaseModel):
    """One graph Roam Desktop reports open.

    Attributes:
        name: The graph's name, as Roam spells it.
        type: Its kind as Roam reports it — ``hosted`` or ``offline``.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    type: str


class _OpenGraphsReply(BaseModel):
    """Roam Desktop's answer to ``GET /api/graphs/open``."""

    success: bool
    result: tuple[OpenGraph, ...] = ()


@validate_call
def open_graphs() -> tuple[OpenGraph, ...] | None:
    """The graphs Roam Desktop reports open, asked of its Local API.

    Returns:
        The graphs in the order Roam lists them — an empty tuple when it has none open — or
        ``None`` when there is no answer: no Local API port configured, Roam Desktop not
        answering within :data:`OPEN_GRAPHS_TIMEOUT_SECONDS`, an error status, or a reply
        that is not a successful list of graphs.
    """
    try:
        port: Final[int] = local_api_port()
    except RuntimeError as error:
        logger.debug("cannot ask Roam Desktop for its open graphs: %s", error)
        return None
    url: Final[str] = f"http://127.0.0.1:{port}{_OPEN_GRAPHS_PATH}"
    try:
        response: Final[requests.Response] = requests.get(url, timeout=OPEN_GRAPHS_TIMEOUT_SECONDS)
    except requests.exceptions.RequestException as error:
        logger.debug("Roam Desktop did not answer %s: %s", url, error)
        return None
    if response.status_code != 200:
        logger.debug("Roam Desktop answered %s with status %d", url, response.status_code)
        return None
    try:
        reply: Final[_OpenGraphsReply] = _OpenGraphsReply.model_validate_json(response.text)
    except ValidationError as error:
        logger.debug("Roam Desktop's answer to %s is not a list of graphs: %s", url, error)
        return None
    if not reply.success:
        logger.debug("Roam Desktop reported failure for %s", url)
        return None
    return reply.result


@validate_call
def open_graph_names() -> tuple[str, ...] | None:
    """The names of the hosted graphs Roam Desktop reports open.

    Returns:
        The names in the order Roam lists them, an empty tuple when it has none open, and
        ``None`` when there is no answer (:func:`open_graphs`).
    """
    graphs: Final[tuple[OpenGraph, ...] | None] = open_graphs()
    if graphs is None:
        return None
    return tuple(graph.name for graph in graphs if graph.type == GraphType.HOSTED)


@validate_call
def window_state_for(graph_name: str) -> WindowState:
    """Whether Roam Desktop reports the hosted graph *graph_name* open.

    Args:
        graph_name: A graph's canonical Roam name, matched case-insensitively — the same
            spelling that addresses it in a Local API path.

    Returns:
        ``OPEN`` when Roam lists the hosted graph open — which does not establish that it
        can be served without a prompt — ``CLOSED`` when Roam answers without it, and
        ``UNKNOWN`` when Roam gives no answer.
    """
    names: Final[tuple[str, ...] | None] = open_graph_names()
    if names is None:
        return WindowState.UNKNOWN
    folded: Final[str] = graph_name.strip().casefold()
    return WindowState.OPEN if any(name.casefold() == folded for name in names) else WindowState.CLOSED
