"""Tests for roam_semantic_search.graph_windows."""

import json
from collections.abc import Callable
from typing import Final

import pytest
import requests

from roam_semantic_search import graph_windows
from roam_semantic_search.graph_windows import (
    OPEN_GRAPHS_TIMEOUT_SECONDS,
    OpenGraph,
    WindowState,
    open_graph_names,
    open_graphs,
    window_state_for,
)

_PORT: Final[int] = 3333

_BOTH_OPEN: Final[str] = json.dumps(
    {"success": True, "result": [{"name": "SCFH", "type": "hosted"}, {"name": "hippo", "type": "hosted"}]}
)


class FakeResponse:
    """The two members of a requests.Response the module reads."""

    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code


def answer_with(
    monkeypatch: pytest.MonkeyPatch, reply: FakeResponse | Exception, port: int | Exception = _PORT
) -> list[tuple[str, dict[str, object]]]:
    """Make Roam Desktop answer every request with *reply*; return the requests made."""
    calls: Final[list[tuple[str, dict[str, object]]]] = []

    def get(url: str, **kwargs: object) -> FakeResponse:
        calls.append((url, kwargs))
        if isinstance(reply, Exception):
            raise reply
        return reply

    def local_api_port() -> int:
        if isinstance(port, Exception):
            raise port
        return port

    monkeypatch.setattr(graph_windows.requests, "get", get)
    monkeypatch.setattr(graph_windows, "local_api_port", local_api_port)
    return calls


class TestOpenGraphs:
    def test_asks_the_graph_agnostic_route_without_a_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: Final[list[tuple[str, dict[str, object]]]] = answer_with(monkeypatch, FakeResponse(_BOTH_OPEN))
        open_graphs()
        assert calls == [(f"http://127.0.0.1:{_PORT}/api/graphs/open", {"timeout": OPEN_GRAPHS_TIMEOUT_SECONDS})]

    def test_reads_every_open_graph_in_reply_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer_with(monkeypatch, FakeResponse(_BOTH_OPEN))
        assert open_graphs() == (OpenGraph(name="SCFH", type="hosted"), OpenGraph(name="hippo", type="hosted"))

    def test_none_open_is_an_empty_tuple(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer_with(monkeypatch, FakeResponse('{"success": true, "result": []}'))
        assert open_graphs() == ()

    @pytest.mark.parametrize(
        "make_reply",
        [
            lambda: requests.exceptions.ConnectionError("Connection refused"),
            lambda: requests.exceptions.ReadTimeout("Read timed out"),
            lambda: FakeResponse("Not Found", status_code=404),
            lambda: FakeResponse('{"success": false, "error": "nope"}'),
            lambda: FakeResponse("not json"),
            lambda: FakeResponse('{"success": true, "result": [{"name": "hippo"}]}'),
        ],
        ids=["roam-not-running", "no-answer-in-time", "error-status", "reported-failure", "not-json", "no-type"],
    )
    def test_no_usable_answer_is_none(
        self, monkeypatch: pytest.MonkeyPatch, make_reply: Callable[[], FakeResponse | Exception]
    ) -> None:
        answer_with(monkeypatch, make_reply())
        assert open_graphs() is None

    def test_no_configured_port_is_none_and_asks_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: Final[list[tuple[str, dict[str, object]]]] = answer_with(
            monkeypatch, FakeResponse(_BOTH_OPEN), port=RuntimeError("no usable port")
        )
        assert open_graphs() is None
        assert calls == []


class TestOpenGraphNames:
    def test_names_the_hosted_graphs_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        reply: Final[str] = json.dumps(
            {"success": True, "result": [{"name": "Apple", "type": "offline"}, {"name": "hippo", "type": "hosted"}]}
        )
        answer_with(monkeypatch, FakeResponse(reply))
        assert open_graph_names() == ("hippo",)

    def test_no_answer_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer_with(monkeypatch, requests.exceptions.ConnectionError("Connection refused"))
        assert open_graph_names() is None


class TestWindowStateFor:
    def test_an_open_graph_is_open(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer_with(monkeypatch, FakeResponse(_BOTH_OPEN))
        assert window_state_for("SCFH") is WindowState.OPEN

    def test_graph_name_matches_case_insensitively(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer_with(monkeypatch, FakeResponse(_BOTH_OPEN))
        assert window_state_for("scfh") is WindowState.OPEN

    def test_a_graph_roam_does_not_list_is_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer_with(monkeypatch, FakeResponse('{"success": true, "result": [{"name": "hippo", "type": "hosted"}]}'))
        assert window_state_for("SCFH") is WindowState.CLOSED

    def test_an_open_offline_graph_does_not_vouch_for_the_hosted_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer_with(monkeypatch, FakeResponse('{"success": true, "result": [{"name": "SCFH", "type": "offline"}]}'))
        assert window_state_for("SCFH") is WindowState.CLOSED

    def test_no_answer_is_unknown_not_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        answer_with(monkeypatch, requests.exceptions.ConnectionError("Connection refused"))
        assert window_state_for("SCFH") is WindowState.UNKNOWN
