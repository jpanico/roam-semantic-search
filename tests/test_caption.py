"""Tests for roam_semantic_search.caption.

No model runs here: Ollama's answers are faked at ``requests.post``.  Only the JPEG
conversion touches ImageIO, and those tests skip where it is unavailable.
"""

import base64
import io
from typing import Final

import pytest
import requests
from PIL import Image

from roam_semantic_search import caption
from roam_semantic_search.caption import (
    CAPTION_MAX_CHARS,
    CAPTION_MAX_TOKENS,
    CAPTION_PROMPT,
    CAPTION_REQUEST,
    Caption,
    Captioner,
    CaptionOutcome,
    OllamaCaptioner,
    imageio_available,
    jpeg_image,
    judged_reply,
)

_SHED: Final[str] = "A photo of a gray garden shed with a red door beside a raised vegetable bed."


class FakeResponse:
    """The members of a requests.Response the captioner reads."""

    def __init__(self, body: object = None, status_code: int = 200, text: str | None = None) -> None:
        self._body = body
        self.status_code = status_code
        self.text = text if text is not None else repr(body)

    def json(self) -> object:
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


def chat_reply(content: object, finish_reason: str = "stop") -> dict[str, object]:
    """A Chat Completions response whose assistant message says *content*, ended for *finish_reason*."""
    return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}]
    }


def answer_with(
    monkeypatch: pytest.MonkeyPatch, reply: FakeResponse | Exception
) -> list[tuple[str, dict[str, object]]]:
    """Make every POST answer *reply* (or raise it); return the requests made."""
    calls: Final[list[tuple[str, dict[str, object]]]] = []

    def post(url: str, **kwargs: object) -> FakeResponse:
        calls.append((url, kwargs))
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(caption.requests, "post", post)
    return calls


def decode_images_to(monkeypatch: pytest.MonkeyPatch, jpeg: bytes | None) -> None:
    """Make every image decode to *jpeg* (``None``: no image decodes)."""

    def jpeg_image(image: bytes) -> bytes | None:
        return jpeg

    monkeypatch.setattr(caption, "jpeg_image", jpeg_image)


def readable_images(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every image decode, to the JPEG bytes ``b"jpeg"``."""
    decode_images_to(monkeypatch, b"jpeg")


def png_image(width: int, height: int) -> bytes:
    buffer: Final[io.BytesIO] = io.BytesIO()
    Image.new("RGB", (width, height), (40, 120, 60)).save(buffer, format="PNG")
    return buffer.getvalue()


class TestJudgedReply:
    def test_a_description_is_kept_whitespace_collapsed(self) -> None:
        assert judged_reply(f"  {_SHED}\n\n") == Caption(CaptionOutcome.CAPTIONED, text=_SHED)

    def test_a_leaked_think_block_is_dropped(self) -> None:
        assert judged_reply(f"<think>It shows a shed.</think>\n{_SHED}").text == _SHED

    def test_an_unclosed_think_block_leaves_nothing(self) -> None:
        assert judged_reply("<think>It shows a shed, so").outcome is CaptionOutcome.DECLINED

    def test_an_empty_reply_is_declined(self) -> None:
        assert judged_reply("  \n").outcome is CaptionOutcome.DECLINED

    @pytest.mark.parametrize(
        "reply",
        [
            "I'm sorry, but I can't help with that.",
            "Sorry — this image cannot be described.",
            "I cannot describe images of people.",
            "Unfortunately the image is too dark to make out.",
            "As an AI, I do not identify individuals.",
            "The image shows a document. I can't provide details of medical records.",
        ],
    )
    def test_a_refusal_or_apology_is_declined(self, reply: str) -> None:
        declined: Final[Caption] = judged_reply(reply)
        assert (declined.outcome, declined.text) == (CaptionOutcome.DECLINED, None)
        assert declined.error is not None and declined.error.startswith("refusal:")

    def test_a_runaway_reply_is_cut_at_a_word(self) -> None:
        words: Final[str] = " ".join(["vegetable"] * 300)
        kept: Final[str | None] = judged_reply(words).text
        assert kept is not None and len(kept) <= CAPTION_MAX_CHARS
        assert kept.split(" ")[-1] == "vegetable"


@pytest.mark.skipif(not imageio_available(), reason="ImageIO (pyobjc's Quartz) is unavailable")
class TestJpegImage:
    def test_a_large_image_becomes_a_jpeg_no_longer_than_the_bound(self) -> None:
        jpeg: Final[bytes | None] = jpeg_image(png_image(3000, 1200), max_pixels=600)
        assert jpeg is not None and jpeg.startswith(b"\xff\xd8")
        assert max(Image.open(io.BytesIO(jpeg)).size) == 600

    def test_bytes_that_are_no_image_give_none(self) -> None:
        assert jpeg_image(b"not an image") is None


class TestOllamaCaptioner:
    def test_satisfies_the_captioner_protocol(self) -> None:
        assert isinstance(OllamaCaptioner(), Captioner)

    def test_refuses_a_server_off_loopback(self) -> None:
        with pytest.raises(ValueError, match="loopback"):
            OllamaCaptioner(base_url="http://192.168.1.20:11434")

    def test_asks_chat_completions_for_the_model_with_the_image_inline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        readable_images(monkeypatch)
        calls: Final[list[tuple[str, dict[str, object]]]] = answer_with(monkeypatch, FakeResponse(chat_reply(_SHED)))
        captioner: Final[OllamaCaptioner] = OllamaCaptioner(model="qwen3-vl:8b", timeout=42.0)
        assert captioner(b"heic bytes") == Caption(CaptionOutcome.CAPTIONED, text=_SHED)
        [(url, kwargs)] = calls
        assert url == "http://127.0.0.1:11434/v1/chat/completions"
        assert kwargs["timeout"] == 42.0
        assert kwargs["json"] == {
            "model": "qwen3-vl:8b",
            "stream": False,
            "temperature": 0,
            "max_tokens": CAPTION_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": CAPTION_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": CAPTION_REQUEST},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(b'jpeg').decode()}"},
                        },
                    ],
                },
            ],
        }

    def test_an_image_imageio_cannot_read_is_declined_without_asking(self, monkeypatch: pytest.MonkeyPatch) -> None:
        decode_images_to(monkeypatch, None)
        calls: Final[list[tuple[str, dict[str, object]]]] = answer_with(monkeypatch, FakeResponse(chat_reply(_SHED)))
        assert OllamaCaptioner()(b"garbage").outcome is CaptionOutcome.DECLINED
        assert calls == []

    def test_a_refusal_is_declined(self, monkeypatch: pytest.MonkeyPatch) -> None:
        readable_images(monkeypatch)
        answer_with(monkeypatch, FakeResponse(chat_reply("I'm sorry, I can't describe this image.")))
        assert OllamaCaptioner()(b"image").outcome is CaptionOutcome.DECLINED

    def test_a_null_content_is_declined_as_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        readable_images(monkeypatch)
        answer_with(monkeypatch, FakeResponse(chat_reply(None)))
        assert OllamaCaptioner()(b"image") == Caption(CaptionOutcome.DECLINED, error="empty reply")

    @pytest.mark.parametrize("content", ["", None, "<think>The pattern repeats, so the pattern"])
    def test_a_reply_cut_off_before_any_answer_is_declined(
        self, monkeypatch: pytest.MonkeyPatch, content: str | None
    ) -> None:
        readable_images(monkeypatch)
        answer_with(monkeypatch, FakeResponse(chat_reply(content, finish_reason="length")))
        assert OllamaCaptioner()(b"image") == Caption(
            CaptionOutcome.DECLINED, error=f"cut off at {CAPTION_MAX_TOKENS} tokens before any answer"
        )

    def test_a_reply_cut_off_mid_answer_keeps_what_it_said(self, monkeypatch: pytest.MonkeyPatch) -> None:
        readable_images(monkeypatch)
        answer_with(monkeypatch, FakeResponse(chat_reply(_SHED, finish_reason="length")))
        assert OllamaCaptioner()(b"image") == Caption(CaptionOutcome.CAPTIONED, text=_SHED)

    @pytest.mark.parametrize(
        "reply",
        [
            requests.exceptions.ConnectionError("Connection refused"),
            requests.exceptions.ReadTimeout("Read timed out"),
            FakeResponse({"error": "model runner crashed"}, status_code=500),
            FakeResponse(None, text="<html>not json</html>"),
            FakeResponse({"choices": []}),
            FakeResponse(chat_reply(["not", "text"])),
        ],
        ids=["unreachable", "timeout", "server-error", "not-json", "no-choices", "content-not-text"],
    )
    def test_no_usable_answer_fails_for_a_retry(
        self, monkeypatch: pytest.MonkeyPatch, reply: FakeResponse | Exception
    ) -> None:
        readable_images(monkeypatch)
        answer_with(monkeypatch, reply)
        failed: Final[Caption] = OllamaCaptioner()(b"image")
        assert (failed.outcome, failed.text) == (CaptionOutcome.FAILED, None)
        assert failed.error


class TestAvailable:
    def test_a_pulled_vision_model_is_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(caption, "imageio_available", lambda: True)
        calls: Final[list[tuple[str, dict[str, object]]]] = answer_with(
            monkeypatch, FakeResponse({"capabilities": ["completion", "vision", "thinking"]})
        )
        assert OllamaCaptioner(model="qwen3-vl:8b").available() is True
        assert [(url, kwargs["json"]) for url, kwargs in calls] == [
            ("http://127.0.0.1:11434/api/show", {"model": "qwen3-vl:8b"})
        ]

    @pytest.mark.parametrize(
        "reply",
        [
            requests.exceptions.ConnectionError("Connection refused"),
            FakeResponse({"error": "model 'qwen3-vl:8b' not found"}, status_code=404),
            FakeResponse({"error": "busy"}, status_code=503),
            FakeResponse(None, text="not json"),
            FakeResponse({"capabilities": ["embedding"]}),
        ],
        ids=["ollama-down", "not-pulled", "server-error", "not-json", "cannot-see"],
    )
    def test_anything_else_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch, reply: FakeResponse | Exception
    ) -> None:
        monkeypatch.setattr(caption, "imageio_available", lambda: True)
        answer_with(monkeypatch, reply)
        assert OllamaCaptioner().available() is False

    def test_without_imageio_ollama_is_not_asked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(caption, "imageio_available", lambda: False)
        calls: Final[list[tuple[str, dict[str, object]]]] = answer_with(
            monkeypatch, FakeResponse({"capabilities": ["vision"]})
        )
        assert OllamaCaptioner().available() is False
        assert calls == []
