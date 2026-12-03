"""Image captions: a short description of what a raster image shows, by a local vision model.

OCR (:mod:`roam_semantic_search.ocr`) reads an image's words, but a photo usually has
none, and a screenshot's words do not say what kind of thing it is.  A caption fills that
gap: one or two sentences from a vision-language model served by the local Ollama server,
the one that already embeds the index.  Phase 7a chose qwen3-vl 8B: Joe rated its captions
useful on 19 of 20 images, where Apple's on-device model's were generic or wrong.

The client speaks Ollama's Chat Completions endpoint (``/v1/chat/completions``), the
endpoint 7a's rated captions came from.  Like the embedding client it refuses any server
that is not on loopback, so no image leaves the machine.  Ollama cannot decode HEIC,
TIFF, or AVIF, so each image goes to it as a JPEG that macOS's ImageIO makes in memory,
reached through pyobjc's Quartz binding.  Nothing is written to disk.

A refusal or apology must never be indexed as a description, so every reply is judged
(:func:`judged_reply`), and every image ends one of three ways (:class:`CaptionOutcome`):

- **Captioned.** A usable caption.
- **Declined.** The model answered with nothing usable, reasoned to the token cap
  (:data:`CAPTION_MAX_TOKENS`) without answering, or the image could not be decoded.  The
  same image would get the same answer, so it is not asked again.
- **Failed.** No answer: Ollama unreachable, an HTTP error, or a timeout.  Worth retrying.

Public symbols:

- :data:`CAPTION_VERSION` — the captioning's version; a bump re-captions every image.
- :data:`DEFAULT_CAPTION_MODEL` — the default Ollama vision model.
- :data:`CAPTION_PROMPT` / :data:`CAPTION_REQUEST` — the system prompt and the user turn.
- :data:`CAPTION_TIMEOUT_SECONDS` — the longest one caption waits for the model.
- :data:`CAPTION_IMAGE_MAX_PIXELS` — the longest side, in pixels, of the image sent.
- :data:`CAPTION_MAX_TOKENS` — the most tokens a reply may run to, reasoning included.
- :data:`CAPTION_MAX_CHARS` — the length a caption is cut to, at a word.
- :data:`REFUSAL_RE` — a reply that refuses or apologizes rather than describes.
- :class:`CaptionOutcome` — captioned, declined, or failed.
- :class:`Caption` — one image's caption attempt: outcome, text, error.
- :class:`Captioner` — what captions an image: a model name, availability, and the call.
- :class:`OllamaCaptioner` — the Ollama Chat Completions captioner.
- :func:`imageio_available` — whether ImageIO (pyobjc's Quartz) can run here.
- :func:`jpeg_image` — image bytes in any format ImageIO reads → a downsized JPEG.
- :func:`judged_reply` — a model's reply text → the caption it yields.
"""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false
# Rationale: pyobjc's Quartz/Foundation bindings ship no type stubs, so their symbols are
# Unknown to pyright; these rules fire only on that propagation (as in ocr.py).

import base64
import enum
import importlib.util
import logging
from typing import Final, NamedTuple, Protocol, runtime_checkable

import regex
import requests
from pydantic import validate_call

from roam_semantic_search.embed import DEFAULT_OLLAMA_URL, verified_loopback_url
from roam_semantic_search.json_narrowing import is_json_object

logger = logging.getLogger(__name__)

CAPTION_VERSION: Final[int] = 1
"""The captioning's version — prompt and default model; a cached caption from an older one is redone."""

DEFAULT_CAPTION_MODEL: Final[str] = "qwen3-vl:8b"
"""The default Ollama vision model.

The reasoning tag, not ``qwen3-vl:8b-instruct``: the instruct tag is about twice as fast
but ignored the prompt's "one or two plain sentences" (design plan, Phase 7)."""

CAPTION_PROMPT: Final[str] = (
    "Describe this image for a search index in one or two plain sentences: what it shows, any notable"
    " objects, setting, and the kind of image (photo, screenshot, diagram, scan). State only what is"
    " visible. If something is drawn on the image to point at part of it (a box, arrow, circle, or"
    " highlight), say what it marks. Name things specifically when you can tell what they are, such as a"
    " plant's species, a product's brand, or a document's issuer; otherwise describe them plainly."
)
"""The system prompt: 7a's prompt b, the one Joe rated."""

CAPTION_REQUEST: Final[str] = "Describe the image."
"""The user turn's text, sent with the image."""

CAPTION_TIMEOUT_SECONDS: Final[float] = 120.0
"""The longest one caption waits for the model; 7a's p90 was 12.9 s, a cold model load a few more."""

CAPTION_IMAGE_MAX_PIXELS: Final[int] = 1536
"""The longest side, in pixels, of the JPEG sent to the model (7a's size)."""

CAPTION_MAX_TOKENS: Final[int] = 2048
"""The most tokens a reply may run to, reasoning included (Ollama counts both).

On a rare image qwen3-vl reasons without end — 2 of 1,744 in 7c's backfill — and a reply
that never answers would time out on every run.  The cap stops it in about 50 s, and a
reply cut off before any answer is declined.  Ordinary replies stay far below it: the two
looping images took 538 and 940 tokens when they did answer, through ``/api/chat``.  Under
greedy decoding a cap leaves every reply that ends before it unchanged."""

CAPTION_MAX_CHARS: Final[int] = 1000
"""The length a caption is cut to, at a word: twice the longest 7a saw (476 chars), so only a runaway reply is cut."""

_JPEG_QUALITY: Final[float] = 0.75
_SHOW_TIMEOUT_SECONDS: Final[float] = 10.0
_ERROR_MAX_CHARS: Final[int] = 300
_VISION_CAPABILITY: Final[str] = "vision"
_EMPTY_REPLY: Final[str] = "empty reply"
_CUT_OFF: Final[str] = "length"
"""The Chat Completions ``finish_reason`` of a reply stopped by ``max_tokens``."""

REFUSAL_RE: Final[regex.Pattern[str]] = regex.compile(
    r"^\s*(?:I'?m sorry|I am sorry|sorry\b|I (?:can(?:no|')t|am unable|'m unable|won'?t)|unfortunately\b|as an AI)"
    r"|\bI (?:can(?:no|')t|am unable to|'m unable to) (?:help|assist|describe|identify|provide|process)",
    regex.IGNORECASE,
)
"""A reply that opens with, or states, a refusal or apology: never a description (7a's pattern)."""

_THINK_BLOCK_RE: Final[regex.Pattern[str]] = regex.compile(r"<think>.*?(?:</think>|$)", regex.DOTALL)
_WHITESPACE_RUN_RE: Final[regex.Pattern[str]] = regex.compile(r"\s+")


class CaptionOutcome(enum.StrEnum):
    """How one image's caption attempt ended."""

    CAPTIONED = "captioned"
    """The model described the image."""

    DECLINED = "declined"
    """The model answered with nothing usable (empty, or a refusal), or the image could not be decoded.

    Final for this :data:`CAPTION_VERSION`: asking again would get the same answer."""

    FAILED = "failed"
    """No answer: the server unreachable, an HTTP error, or a timeout.  Worth retrying."""


class Caption(NamedTuple):
    """One image's caption attempt.

    Attributes:
        outcome: How the attempt ended.
        text: The caption, for :attr:`CaptionOutcome.CAPTIONED`; else ``None``.
        error: Why there is no caption, for the other outcomes.
    """

    outcome: CaptionOutcome
    text: str | None = None
    error: str | None = None


@runtime_checkable
class Captioner(Protocol):
    """What captions an image: the model it names, whether it can run, and the call itself.

    Runtime-checkable, so a validated signature can accept any object with these three members.
    """

    @property
    def model(self) -> str:
        """The model's name, recorded beside each caption it writes."""
        ...

    def available(self) -> bool:
        """Whether captioning can run here now (a run asks once, before its first image)."""
        ...

    def __call__(self, image: bytes) -> Caption:
        """Caption one image, given its bytes in any format ImageIO reads."""
        ...


def imageio_available() -> bool:
    """Whether macOS's ImageIO, through pyobjc's Quartz binding, can run here."""
    return importlib.util.find_spec("Quartz") is not None and importlib.util.find_spec("Foundation") is not None


def jpeg_image(image: bytes, max_pixels: int = CAPTION_IMAGE_MAX_PIXELS) -> bytes | None:
    """*image* re-encoded as a JPEG at most *max_pixels* on its longer side, in memory, by ImageIO.

    The image's orientation is applied, so a phone photo arrives upright.

    Args:
        image: The image's bytes, in any format ImageIO reads (PNG, JPEG, HEIC, TIFF, …).
        max_pixels: The longest side of the result, in pixels.

    Returns:
        The JPEG's bytes, or ``None`` when ImageIO is unavailable or cannot read the image.
    """
    try:
        # Imported here, not at module level: a machine without pyobjc must still import this module.
        import Quartz
        from Foundation import NSData, NSMutableData
    except ImportError:
        return None
    source = Quartz.CGImageSourceCreateWithData(NSData.dataWithBytes_length_(image, len(image)), None)
    if source is None:
        return None
    thumbnail = Quartz.CGImageSourceCreateThumbnailAtIndex(
        source,
        0,
        {
            Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,
            Quartz.kCGImageSourceThumbnailMaxPixelSize: max_pixels,
            Quartz.kCGImageSourceCreateThumbnailWithTransform: True,
        },
    )
    if thumbnail is None:
        return None
    output = NSMutableData.data()
    destination = Quartz.CGImageDestinationCreateWithData(output, "public.jpeg", 1, None)
    if destination is None:
        return None
    Quartz.CGImageDestinationAddImage(
        destination, thumbnail, {Quartz.kCGImageDestinationLossyCompressionQuality: _JPEG_QUALITY}
    )
    return bytes(output) if Quartz.CGImageDestinationFinalize(destination) else None


def _cut_at_word(text: str, max_chars: int) -> str:
    """*text* cut to at most *max_chars*, at the last space when there is one in the second half."""
    if len(text) <= max_chars:
        return text
    space: Final[int] = text.rfind(" ", max_chars // 2, max_chars + 1)
    return text[: space if space != -1 else max_chars].rstrip()


@validate_call
def judged_reply(reply: str) -> Caption:
    """The caption a model's reply yields: captioned, or declined when there is nothing usable.

    A ``<think>`` block that leaks into the reply is dropped, whitespace runs collapse, and
    a reply over :data:`CAPTION_MAX_CHARS` is cut at a word.  What remains is declined
    when empty or when it refuses or apologizes (:data:`REFUSAL_RE`).

    Args:
        reply: The model's reply text.

    Returns:
        A :attr:`~CaptionOutcome.CAPTIONED` caption, or a :attr:`~CaptionOutcome.DECLINED` one.
    """
    text: Final[str] = _cut_at_word(
        _WHITESPACE_RUN_RE.sub(" ", _THINK_BLOCK_RE.sub(" ", reply)).strip(), CAPTION_MAX_CHARS
    )
    if not text:
        return Caption(CaptionOutcome.DECLINED, error=_EMPTY_REPLY)
    if REFUSAL_RE.search(text):
        return Caption(CaptionOutcome.DECLINED, error=f"refusal: {text[:_ERROR_MAX_CHARS]}")
    return Caption(CaptionOutcome.CAPTIONED, text=text)


def _first_choice(body: object) -> dict[str, object] | None:
    """The first choice of a Chat Completions response, or ``None`` when it has none."""
    if not is_json_object(body):
        return None
    choices: Final[object] = body.get("choices")
    if not isinstance(choices, list) or not choices or not is_json_object(choices[0]):
        return None
    return choices[0]


def _reply_text(body: object) -> str | None:
    """The assistant message's text in a Chat Completions response, or ``None`` when it has none."""
    choice: Final[dict[str, object] | None] = _first_choice(body)
    if choice is None:
        return None
    message: Final[object] = choice.get("message")
    if not is_json_object(message):
        return None
    content: Final[object] = message.get("content")
    if content is None:
        return ""
    return content if isinstance(content, str) else None


def _cut_off(body: object) -> bool:
    """Whether a Chat Completions response stopped at ``max_tokens`` rather than ending."""
    choice: Final[dict[str, object] | None] = _first_choice(body)
    return choice is not None and choice.get("finish_reason") == _CUT_OFF


class OllamaCaptioner:
    """Captions images with a vision model on the local Ollama server's Chat Completions endpoint."""

    @validate_call
    def __init__(
        self,
        model: str = DEFAULT_CAPTION_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = CAPTION_TIMEOUT_SECONDS,
    ) -> None:
        """Address *model* on the Ollama server at *base_url*.

        Args:
            model: The Ollama vision model to caption with.
            base_url: The Ollama base URL; must point at a loopback interface.
            timeout: The longest one caption waits for the model, in seconds.

        Raises:
            ValueError: If *base_url* is not a loopback URL.
        """
        self._model: Final[str] = model
        self._base_url: Final[str] = verified_loopback_url(base_url).rstrip("/")
        self._timeout: Final[float] = timeout

    @property
    def model(self) -> str:
        """The Ollama model's name, as given."""
        return self._model

    def available(self) -> bool:
        """Whether ImageIO can run and Ollama answers with the model pulled and able to see images.

        Every reason it cannot is logged as a warning, so a run that goes on without
        captions says why.
        """
        if not imageio_available():
            logger.warning("captions off: ImageIO (pyobjc's Quartz) is not available here")
            return False
        try:
            response: Final[requests.Response] = requests.post(
                f"{self._base_url}/api/show", json={"model": self._model}, timeout=_SHOW_TIMEOUT_SECONDS
            )
        except requests.exceptions.RequestException as error:
            logger.warning("captions off: Ollama is not answering at %s: %s", self._base_url, error)
            return False
        if response.status_code == 404:
            logger.warning("captions off: Ollama has no model %r (`ollama pull %s`)", self._model, self._model)
            return False
        if response.status_code != 200:
            logger.warning("captions off: Ollama answered HTTP %d about %r", response.status_code, self._model)
            return False
        try:
            body: Final[object] = response.json()
        except ValueError:
            logger.warning("captions off: Ollama's answer about %r is not JSON", self._model)
            return False
        capabilities: Final[object] = body.get("capabilities") if is_json_object(body) else None
        if isinstance(capabilities, list) and _VISION_CAPABILITY not in capabilities:
            logger.warning("captions off: Ollama's %r cannot see images (capabilities %s)", self._model, capabilities)
            return False
        return True

    def __call__(self, image: bytes) -> Caption:
        """Caption one image: re-encode it as a JPEG, ask the model, and judge the reply.

        Args:
            image: The image's bytes, in any format ImageIO reads.

        Returns:
            The caption attempt: declined for an image ImageIO cannot read, a reply with
            nothing usable, or one cut off at :data:`CAPTION_MAX_TOKENS` before it answered;
            failed when Ollama gives no usable answer.
        """
        jpeg: Final[bytes | None] = jpeg_image(image)
        if jpeg is None:
            return Caption(CaptionOutcome.DECLINED, error="ImageIO could not read the image")
        data_url: Final[str] = f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"
        request: Final[dict[str, object]] = {
            "model": self._model,
            "stream": False,
            "temperature": 0,
            "max_tokens": CAPTION_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": CAPTION_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": CAPTION_REQUEST},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }
        try:
            response: Final[requests.Response] = requests.post(
                f"{self._base_url}/v1/chat/completions", json=request, timeout=self._timeout
            )
        except requests.exceptions.RequestException as error:
            return Caption(CaptionOutcome.FAILED, error=f"{type(error).__name__}: {error}"[:_ERROR_MAX_CHARS])
        if response.status_code != 200:
            return Caption(
                CaptionOutcome.FAILED, error=f"HTTP {response.status_code}: {response.text}"[:_ERROR_MAX_CHARS]
            )
        body: object
        try:
            body = response.json()
        except ValueError:
            body = None
        reply: Final[str | None] = _reply_text(body)
        if reply is None:
            return Caption(CaptionOutcome.FAILED, error=f"unreadable reply: {response.text}"[:_ERROR_MAX_CHARS])
        judged: Final[Caption] = judged_reply(reply)
        if judged.error == _EMPTY_REPLY and _cut_off(body):
            return Caption(CaptionOutcome.DECLINED, error=f"cut off at {CAPTION_MAX_TOKENS} tokens before any answer")
        return judged
