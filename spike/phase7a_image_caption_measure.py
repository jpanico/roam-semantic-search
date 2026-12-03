"""Phase 7a spike: measure what local vision-language captions would add to image records.

Settles the unknowns of docs/design-plan.md, *Image captions*, before building them (7b).
On an evenly spaced sample of a graph's raster images — half that OCR found text in, half
it found none in — each image is fetched once and captioned by:

- ``apple-a``: Apple's on-device model (``fm serve``, model ``system``), the feasibility
  test's prompt;
- ``apple-b``: the same model, a prompt that also asks for anything drawn on the image and
  for specific names where the model can tell;
- ``qwen``: an Ollama vision model (``--ollama-model``), prompt b, through Ollama's Chat
  Completions endpoint — the same request shape as Apple's.

``caption`` records per image and captioner the time, caption length, and any refusal or
error.  ``review`` builds a local page for Joe's spot check: each image's thumbnail, a box
for the search he would type to find it, and its captions, blind and shuffled, to rate.
``answers`` saves the page's ratings and queries, read from the browser.  ``search`` is the
search check: it ranks Joe's queries against copies of the graph's store — the store as it
is, then with each captioner's captions leading the sampled images' records, built by the
index's own record code — and reports where each query's image lands and how many other
captioned images crowd its top ten.

Privacy: images are fetched decrypted through the Local API ``file.get`` action, held in
memory, and sent only to on-device models — ``fm serve`` on a Unix socket in a fresh
owner-only directory, Ollama on 127.0.0.1.  Every Apple request names model ``system``,
never ``pcc`` (Private Cloud Compute).  The numbers file (``numbers.jsonl``) holds no
caption text, titles, or URLs.  Captions, page titles, and small JPEG thumbnails go to
``private.jsonl``, and the review page embeds them; both are owner-only, in an owner-only
work directory, and are deleted when 7a ends.

Refuses to run unless Roam Desktop reports the graph open.  Resumable: work already in
the work directory is skipped.  Run with the project venv:

    .venv/bin/python spike/phase7a_image_caption_measure.py caption --graph brain --ollama-model qwen3-vl:8b
    .venv/bin/python spike/phase7a_image_caption_measure.py review --graph brain --graph scfh
    .venv/bin/python spike/phase7a_image_caption_measure.py answers <answers.json>
    .venv/bin/python spike/phase7a_image_caption_measure.py search --graph brain
    .venv/bin/python spike/phase7a_image_caption_measure.py summary --graph brain

The crowding test asks what the search check could not: whether captions on *every* image
crowd other results out.  ``caption-all`` captions every raster image OCR has seen with
Apple's model (prompt b) — the fast stand-in, since in the search check its captions
found images as often as qwen3-vl's — and ``crowd`` ranks Joe's image searches, and any
ordinary searches in ``ordinary.txt`` (one per line, owner-only, in the work directory),
against the store as it is, with the 50 sampled images captioned, and with every image
captioned:

    .venv/bin/python spike/phase7a_image_caption_measure.py caption-all --graph brain
    .venv/bin/python spike/phase7a_image_caption_measure.py crowd --graph brain
"""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false

import argparse
import base64
import hashlib
import html
import http.client
import json
import os
import shutil
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import Quartz
import regex
from Foundation import NSData, NSMutableData
from guffin.roam.local_api_source import LocalApiGraphSource
from pydantic import HttpUrl

from roam_semantic_search.embed import embed_texts
from roam_semantic_search.fetch import fetch_graph
from roam_semantic_search.graph_registry import api_endpoint_for, resolve_graph
from roam_semantic_search.graph_windows import WindowState, window_state_for
from roam_semantic_search.normalize import RecordKind, attachment_records
from roam_semantic_search.pdf_text import (
    FETCH_TIMEOUT_SECONDS,
    PdfStatus,
    cached_pdf_texts,
    default_pdf_cache_path,
    raster_embeds,
    url_key,
)
from roam_semantic_search.query import search_store
from roam_semantic_search.store import default_db_path, delete_records, upsert_records

WORK_ROOT: Final[Path] = Path.home() / ".cache" / "roam-semantic-search" / "phase7a"
APPLE_MODEL: Final[str] = "system"
"""The on-device model.  Never ``pcc``: that would send the image to Private Cloud Compute."""
OLLAMA_URL: Final[str] = "http://127.0.0.1:11434/v1/chat/completions"
CAPTION_TIMEOUT_SECONDS: Final[float] = 300.0
FM_START_SECONDS: Final[float] = 30.0
THUMBNAIL_PIXELS: Final[int] = 480
OLLAMA_IMAGE_PIXELS: Final[int] = 1536
"""Longest side of the JPEG sent to Ollama, which cannot decode HEIC, TIFF, or AVIF."""
REVIEW_PER_GRAPH: Final[int] = 20

_BASE: Final[str] = (
    "Describe this image for a search index in one or two plain sentences: what it shows, any notable"
    " objects, setting, and the kind of image (photo, screenshot, diagram, scan). State only what is visible."
)
PROMPTS: Final[dict[str, str]] = {
    "a": _BASE,
    "b": _BASE + " If something is drawn on the image to point at part of it (a box, arrow, circle, or highlight), say"
    " what it marks. Name things specifically when you can tell what they are, such as a plant's species,"
    " a product's brand, or a document's issuer; otherwise describe them plainly.",
}
USER_TEXT: Final[str] = "Describe the image."

REFUSAL_RE: Final[regex.Pattern[str]] = regex.compile(
    r"^\s*(?:I'?m sorry|I am sorry|sorry\b|I (?:can(?:no|')t|am unable|'m unable|won'?t)|unfortunately\b|as an AI)"
    r"|\bI (?:can(?:no|')t|am unable to|'m unable to) (?:help|assist|describe|identify|provide|process)",
    regex.IGNORECASE,
)
"""A reply that opens with, or states, a refusal or apology: never a description."""


class Caption(NamedTuple):
    """One captioner's answer for one image."""

    text: str | None
    outcome: str
    """``ok``, ``refused-pattern``, ``empty``, or ``error``."""
    error: str | None
    seconds: float


# -- images ------------------------------------------------------------------------------


def jpeg_of(data: bytes, max_pixels: int) -> bytes | None:
    """*data*'s image as a JPEG at most *max_pixels* on its longer side, made in memory by ImageIO."""
    source = Quartz.CGImageSourceCreateWithData(NSData.dataWithBytes_length_(data, len(data)), None)
    if source is None:
        return None
    options: Final[dict[object, object]] = {
        Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,
        Quartz.kCGImageSourceThumbnailMaxPixelSize: max_pixels,
        Quartz.kCGImageSourceCreateThumbnailWithTransform: True,
    }
    image = Quartz.CGImageSourceCreateThumbnailAtIndex(source, 0, options)
    if image is None:
        return None
    out = NSMutableData.data()
    destination = Quartz.CGImageDestinationCreateWithData(out, "public.jpeg", 1, None)
    Quartz.CGImageDestinationAddImage(destination, image, {Quartz.kCGImageDestinationLossyCompressionQuality: 0.75})
    return bytes(out) if Quartz.CGImageDestinationFinalize(destination) else None


def pixel_count(data: bytes) -> int | None:
    """The image's width × height, read by ImageIO without decoding it."""
    source = Quartz.CGImageSourceCreateWithData(NSData.dataWithBytes_length_(data, len(data)), None)
    properties = Quartz.CGImageSourceCopyPropertiesAtIndex(source, 0, None) if source is not None else None
    if not properties:
        return None
    width, height = properties.get("PixelWidth"), properties.get("PixelHeight")
    return int(width) * int(height) if width and height else None


# -- captioners --------------------------------------------------------------------------


class UnixHTTPConnection(http.client.HTTPConnection):
    """An HTTP connection over a Unix domain socket."""

    def __init__(self, socket_path: str, timeout: float) -> None:
        """Connect to the server listening on *socket_path*."""
        super().__init__("localhost", timeout=timeout)
        self._socket_path: Final[str] = socket_path

    def connect(self) -> None:
        """Open the socket."""
        connection: Final[socket.socket] = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(self.timeout)
        connection.connect(self._socket_path)
        self.sock = connection


def chat_body(model: str, prompt: str, image: bytes, media_type: str) -> dict[str, object]:
    """A Chat Completions request: the prompt as instructions, the image inline as a data URL."""
    data_url: Final[str] = f"data:{media_type};base64,{base64.b64encode(image).decode()}"
    return {
        "model": model,
        "stream": False,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [{"type": "text", "text": USER_TEXT}, {"type": "image_url", "image_url": {"url": data_url}}],
            },
        ],
    }


def judged(status: int, raw: str, seconds: float) -> Caption:
    """Classify a Chat Completions reply as a caption, a refusal, an empty reply, or an error."""
    if status != 200:
        return Caption(None, "error", f"HTTP {status}: {raw[:200]}", seconds)
    try:
        text: str = str(json.loads(raw)["choices"][0]["message"]["content"] or "").strip()
    except (ValueError, KeyError, IndexError, TypeError) as error:
        return Caption(None, "error", f"unreadable reply: {error}", seconds)
    if not text:
        return Caption(None, "empty", None, seconds)
    if REFUSAL_RE.search(text):
        return Caption(text, "refused-pattern", None, seconds)
    return Caption(text, "ok", None, seconds)


@contextmanager
def fm_server() -> Generator[str]:
    """Run ``fm serve`` on a socket in a fresh owner-only directory; yield the socket path."""
    directory: Final[str] = tempfile.mkdtemp(prefix="rss-fm-")
    socket_path: Final[str] = os.path.join(directory, "fm.sock")
    if len(socket_path.encode()) >= 104:
        sys.exit(f"socket path too long for macOS ({len(socket_path)} chars): {socket_path}")
    process: Final[subprocess.Popen[bytes]] = subprocess.Popen(
        ["fm", "serve", "--socket", socket_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        deadline: Final[float] = time.monotonic() + FM_START_SECONDS
        while True:
            try:
                connection = UnixHTTPConnection(socket_path, timeout=5)
                connection.request("GET", "/v1/models")
                models: str = connection.getresponse().read().decode()
                break
            except OSError:
                if process.poll() is not None or time.monotonic() > deadline:
                    sys.exit("fm serve did not start")
                time.sleep(0.25)
        if f'"{APPLE_MODEL}"' not in models:
            sys.exit(f"fm serve does not offer model {APPLE_MODEL!r}: {models[:300]}")
        yield socket_path
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        shutil.rmtree(directory, ignore_errors=True)


def apple_captioner(socket_path: str, prompt: str) -> Callable[[bytes, str], Caption]:
    """A captioner asking Apple's on-device model through ``fm serve``."""

    def caption(image: bytes, media_type: str) -> Caption:
        body: Final[dict[str, object]] = chat_body(APPLE_MODEL, prompt, image, media_type)
        assert body["model"] == APPLE_MODEL  # never pcc
        started: Final[float] = time.monotonic()
        try:
            connection = UnixHTTPConnection(socket_path, timeout=CAPTION_TIMEOUT_SECONDS)
            connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            return judged(response.status, response.read().decode(), time.monotonic() - started)
        except OSError as error:
            return Caption(None, "error", f"{type(error).__name__}: {error}", time.monotonic() - started)

    return caption


def ollama_captioner(model: str, prompt: str) -> Callable[[bytes, str], Caption]:
    """A captioner asking an Ollama vision model; the image goes as a JPEG made in memory."""

    def caption(image: bytes, media_type: str) -> Caption:
        jpeg: Final[bytes | None] = jpeg_of(image, OLLAMA_IMAGE_PIXELS)
        if jpeg is None:
            return Caption(None, "error", "ImageIO could not read the image", 0.0)
        body: Final[bytes] = json.dumps(chat_body(model, prompt, jpeg, "image/jpeg")).encode()
        started: Final[float] = time.monotonic()
        try:
            connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=CAPTION_TIMEOUT_SECONDS)
            connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            return judged(response.status, response.read().decode(), time.monotonic() - started)
        except OSError as error:
            return Caption(None, "error", f"{type(error).__name__}: {error}", time.monotonic() - started)

    return caption


# -- work files --------------------------------------------------------------------------


def work_dir(graph_name: str) -> Path:
    """The graph's owner-only work directory."""
    directory: Final[Path] = WORK_ROOT / graph_name
    directory.mkdir(parents=True, exist_ok=True)
    for path in (WORK_ROOT, directory):
        path.chmod(0o700)
    return directory


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Every record of a JSON Lines file (none when it is missing)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict[str, object]) -> None:
    """Append *record* to an owner-only JSON Lines file."""
    descriptor: Final[int] = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as out:
        out.write(json.dumps(record) + "\n")


# -- sampling ----------------------------------------------------------------------------


def evenly_spaced(items: Sequence[str], count: int) -> list[str]:
    """*count* items spread evenly across *items* (all of them when there are fewer)."""
    if count >= len(items):
        return list(items)
    step: Final[float] = len(items) / count
    return [items[int(index * step)] for index in range(count)]


def page_titles_by_block(rows: Sequence[dict[str, object]]) -> dict[str, str]:
    """Each block uid's page title."""
    title_by_dbid: Final[dict[int, str]] = {
        row_id: str(row["title"]) for row in rows if "title" in row and isinstance(row_id := row.get("id"), int)
    }
    titles: Final[dict[str, str]] = {}
    for row in rows:
        page: object = row.get("page")
        uid: object = row.get("uid")
        page_id: object = page.get("id") if isinstance(page, dict) else None
        if isinstance(uid, str) and isinstance(page_id, int) and page_id in title_by_dbid:
            titles[uid] = title_by_dbid[page_id]
    return titles


# -- caption -----------------------------------------------------------------------------


def caption_command(args: argparse.Namespace) -> None:
    """Caption the sample with every captioner, skipping work already recorded."""
    graph = resolve_graph(args.graph)
    if window_state_for(graph.name) is not WindowState.OPEN:
        sys.exit(f"Roam Desktop does not report {graph.name} open — refusing to make Roam open it")
    directory: Final[Path] = work_dir(graph.name)
    numbers_path: Final[Path] = directory / "numbers.jsonl"
    private_path: Final[Path] = directory / "private.jsonl"

    endpoint = api_endpoint_for(graph)
    rows: Final[list[dict[str, object]]] = fetch_graph(endpoint)
    titles: Final[dict[str, str]] = page_titles_by_block(rows)
    host_by_url: Final[dict[str, str]] = {}
    for embed in raster_embeds(rows):
        host_by_url.setdefault(embed.url, embed.host_uid)
    cache = cached_pdf_texts(default_pdf_cache_path(graph.name))
    by_status: Final[dict[PdfStatus, list[str]]] = defaultdict(list)
    for url in host_by_url:
        entry = cache.get(url_key(url))
        if entry is not None and entry.status in (PdfStatus.OK, PdfStatus.NO_TEXT):
            by_status[entry.status].append(url)
    half: Final[int] = args.sample // 2
    targets: Final[list[str]] = [
        *evenly_spaced(sorted(by_status[PdfStatus.OK], key=url_key), half),
        *evenly_spaced(sorted(by_status[PdfStatus.NO_TEXT], key=url_key), args.sample - half),
    ]
    print(
        f"graph {graph.name}: {len(host_by_url)} raster images, {len(by_status[PdfStatus.OK])} with OCR text,"
        f" {len(by_status[PdfStatus.NO_TEXT])} without; sampling {len(targets)}",
        flush=True,
    )

    numbers: Final[list[dict[str, object]]] = read_jsonl(numbers_path)
    done: Final[set[tuple[str, str]]] = {
        (str(r["key"]), str(r["captioner"])) for r in numbers if not (r["captioner"] == "fetch" and "bytes" not in r)
    }
    names: Final[list[str]] = ["apple-a", "apple-b", *(["qwen"] if args.ollama_model else [])]
    pending: Final[list[str]] = [url for url in targets if any((url_key(url)[:16], n) not in done for n in names)]
    print(f"{len(pending)} images with captions still to make", flush=True)
    if not pending:
        return

    source: Final[LocalApiGraphSource] = LocalApiGraphSource(api_endpoint=endpoint)
    with fm_server() as socket_path:
        captioners: Final[dict[str, Callable[[bytes, str], Caption]]] = {
            "apple-a": apple_captioner(socket_path, PROMPTS["a"]),
            "apple-b": apple_captioner(socket_path, PROMPTS["b"]),
        }
        if args.ollama_model:
            captioners["qwen"] = ollama_captioner(args.ollama_model, PROMPTS["b"])
        for position, url in enumerate(pending, start=1):
            key: str = url_key(url)[:16]
            ocr_status: str = str(cache[url_key(url)].status)
            started: float = time.monotonic()
            try:
                asset = source.fetch_file(HttpUrl(url), timeout=FETCH_TIMEOUT_SECONDS)
            except Exception as error:  # noqa: BLE001 — a spike records every failure kind
                append_jsonl(
                    numbers_path, {"key": key, "captioner": "fetch", "outcome": "error", "error": str(error)[:200]}
                )
                continue
            fetch_seconds: float = round(time.monotonic() - started, 3)
            data: bytes = asset.contents
            media_type: str = asset.media_type or "image/jpeg"
            if (key, "fetch") not in done:
                append_jsonl(
                    numbers_path,
                    {
                        "key": key,
                        "captioner": "fetch",
                        "host_uid": host_by_url[url],
                        "ocr": ocr_status,
                        "media_type": media_type,
                        "bytes": len(data),
                        "pixels": pixel_count(data),
                        "fetch_s": fetch_seconds,
                    },
                )
                thumbnail: bytes | None = jpeg_of(data, THUMBNAIL_PIXELS)
                append_jsonl(
                    private_path,
                    {
                        "key": key,
                        "kind": "image",
                        "host_uid": host_by_url[url],
                        "page_title": titles.get(host_by_url[url], ""),
                        "ocr": ocr_status,
                        "thumbnail": base64.b64encode(thumbnail).decode() if thumbnail else None,
                    },
                )
                done.add((key, "fetch"))
            for name, captioner in captioners.items():
                if (key, name) in done:
                    continue
                result: Caption = captioner(data, media_type)
                append_jsonl(
                    numbers_path,
                    {
                        "key": key,
                        "captioner": name,
                        "ocr": ocr_status,
                        "outcome": result.outcome,
                        "error": result.error,
                        "seconds": round(result.seconds, 3),
                        "chars": len(result.text or ""),
                        "words": len((result.text or "").split()),
                    },
                )
                append_jsonl(private_path, {"key": key, "kind": "caption", "captioner": name, "text": result.text})
                done.add((key, name))
            del data
            print(f"  {position}/{len(pending)}", flush=True)
    summarize(graph.name)


# -- summary -----------------------------------------------------------------------------


def percentile(values: Sequence[float], fraction: float) -> float:
    """The *fraction* percentile of *values* (nearest rank)."""
    ordered: Final[list[float]] = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def summarize(graph_name: str) -> None:
    """Print the graph's caption measurements: per captioner, time, length, and outcomes."""
    numbers: Final[list[dict[str, object]]] = read_jsonl(WORK_ROOT / graph_name / "numbers.jsonl")
    fetches: Final[list[dict[str, object]]] = [r for r in numbers if r["captioner"] == "fetch" and "bytes" in r]
    print(f"\n=== {graph_name}: {len(fetches)} images ===")
    if fetches:
        sizes: list[float] = [float(str(r["bytes"])) / 1e6 for r in fetches]
        print(
            f"size median {statistics.median(sizes):.2f} MB, max {max(sizes):.2f} MB;"
            f" fetch median {statistics.median(float(str(r['fetch_s'])) for r in fetches):.2f} s;"
            f" types {dict(Counter(str(r['media_type']) for r in fetches))}"
        )
    for name in ("apple-a", "apple-b", "qwen"):
        rows: list[dict[str, object]] = [r for r in numbers if r["captioner"] == name]
        if not rows:
            continue
        seconds: list[float] = [float(str(r["seconds"])) for r in rows if r["outcome"] in ("ok", "refused-pattern")]
        words: list[float] = [float(str(r["words"])) for r in rows if r["outcome"] == "ok"]
        print(
            f"{name:8} n={len(rows):3}  outcomes {dict(Counter(str(r['outcome']) for r in rows))}"
            + (
                f"  time median {statistics.median(seconds):.1f} s p90 {percentile(seconds, 0.9):.1f} s"
                if seconds
                else ""
            )
            + (
                f"  words median {statistics.median(words):.0f} (min {min(words):.0f}, max {max(words):.0f})"
                if words
                else ""
            )
        )
        for ocr in ("ok", "no-text"):
            subset: list[dict[str, object]] = [r for r in rows if r["ocr"] == ocr]
            bad: int = sum(1 for r in subset if r["outcome"] != "ok")
            if subset:
                print(f"           OCR {ocr:8}: {len(subset)} images, {bad} without a caption")
        errors: Counter[str] = Counter(str(r["error"])[:120] for r in rows if r["outcome"] == "error")
        for error, count in errors.most_common(5):
            print(f"           error x{count}: {error}")


def summary_command(args: argparse.Namespace) -> None:
    """Print each named graph's measurements."""
    for graph in args.graph:
        summarize(resolve_graph(graph).name)


# -- review ------------------------------------------------------------------------------

_REVIEW_STYLE: Final[str] = """
body { font: 14px/1.45 -apple-system, sans-serif; margin: 0 auto; max-width: 980px; padding: 16px; color: #222; }
header button { float: right; font-size: 14px; padding: 4px 12px; }
header { position: sticky; top: 0; background: #fff; border-bottom: 1px solid #ddd; padding: 8px 0; z-index: 1; }
.card { display: grid; grid-template-columns: 300px 1fr; gap: 16px; border-bottom: 1px solid #eee; padding: 16px 0; }
.card img { max-width: 300px; max-height: 300px; border: 1px solid #ccc; }
.meta { color: #666; font-size: 12px; }
.ocr { color: #555; font-size: 12px; background: #f6f6f6; padding: 4px 6px; margin: 6px 0;
       max-height: 4.5em; overflow: hidden; }
input[type=text] { width: 100%; padding: 6px; font-size: 14px; box-sizing: border-box; }
.caption { margin: 10px 0; padding: 8px; background: #fafafa; border-left: 3px solid #bbb; }
.caption .text { margin-bottom: 4px; }
.caption label { margin-right: 12px; font-size: 13px; white-space: nowrap; }
.none { color: #a33; font-style: italic; }
summary { cursor: pointer; color: #246; margin-top: 10px; }
"""

_REVIEW_SCRIPT: Final[str] = """
const STORE = 'phase7a-review';
const saved = JSON.parse(localStorage.getItem(STORE) || '{}');
function collect() {
  const out = {ratings: {}, queries: {}};
  document.querySelectorAll('input[type=radio]:checked').forEach(r => { out.ratings[r.name] = r.value; });
  document.querySelectorAll('input[type=text]').forEach(t => {
    if (t.value.trim()) out.queries[t.name] = t.value.trim();
  });
  return out;
}
function refresh() {
  const state = collect();
  localStorage.setItem(STORE, JSON.stringify(state));
  const total = document.querySelectorAll('.caption.rateable').length;
  const rated = Object.keys(state.ratings).length, written = Object.keys(state.queries).length;
  document.getElementById('progress').textContent =
    `${rated} of ${total} captions rated, ${written} searches written`;
}
document.querySelectorAll('input[type=radio]').forEach(r => {
  if (saved.ratings && saved.ratings[r.name] === r.value) r.checked = true;
});
document.querySelectorAll('input[type=text]').forEach(t => {
  if (saved.queries && saved.queries[t.name]) t.value = saved.queries[t.name];
});
document.getElementById('save').onclick = () => {
  const blob = new Blob([JSON.stringify(collect(), null, 1)], {type: 'application/json'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'phase7a-answers.json';
  link.click();
};
document.addEventListener('change', refresh);
document.addEventListener('input', refresh);
refresh();
"""

RATINGS: Final[tuple[tuple[str, str], ...]] = (
    ("useful", "right and useful"),
    ("generic", "right but generic"),
    ("wrong", "wrong or invented"),
)


def review_command(args: argparse.Namespace) -> None:
    """Write the owner-only review page for the named graphs' samples."""
    cards: Final[list[str]] = []
    for graph_arg in args.graph:
        graph = resolve_graph(graph_arg)
        records: list[dict[str, object]] = read_jsonl(WORK_ROOT / graph.name / "private.jsonl")
        images: dict[str, dict[str, object]] = {str(r["key"]): r for r in records if r["kind"] == "image"}
        captions: dict[str, dict[str, str | None]] = defaultdict(dict)
        for record in records:
            if record["kind"] == "caption":
                captions[str(record["key"])][str(record["captioner"])] = record["text"]  # type: ignore[assignment]
        cache = cached_pdf_texts(default_pdf_cache_path(graph.name))
        ocr_text_by_key: dict[str, str] = {key[:16]: " ".join(entry.page_texts)[:300] for key, entry in cache.items()}
        chosen: list[str] = []
        for ocr in ("ok", "no-text"):
            keys = sorted(key for key, image in images.items() if image["ocr"] == ocr)
            chosen.extend(evenly_spaced(keys, REVIEW_PER_GRAPH // 2))
        for key in chosen:
            image = images[key]
            card_id = f"{graph.name}:{key}"
            thumbnail = image.get("thumbnail")
            picture = (
                f'<img src="data:image/jpeg;base64,{thumbnail}">' if thumbnail else '<p class="none">no thumbnail</p>'
            )
            ocr_html = (
                f'<div class="ocr">OCR text: {html.escape(ocr_text_by_key.get(key, ""))}</div>'
                if image["ocr"] == "ok"
                else ""
            )
            order = sorted(captions[key], key=lambda name: hashlib.sha256(f"{key}{name}".encode()).hexdigest())
            blocks: list[str] = []
            for number, name in enumerate(order, start=1):
                text = captions[key][name]
                field = f"{card_id}:{name}"
                if text:
                    radios = "".join(
                        f'<label><input type="radio" name="{field}" value="{value}"> {label}</label>'
                        for value, label in RATINGS
                    )
                    blocks.append(
                        '<div class="caption rateable">'
                        f'<div class="text"><b>{number}.</b> {html.escape(text)}</div>{radios}</div>'
                    )
                else:
                    blocks.append(f'<div class="caption"><b>{number}.</b> <span class="none">no caption</span></div>')
            meta = f"{html.escape(graph.name)} · {html.escape(str(image['page_title']))} · (({image['host_uid']}))"
            cards.append(
                f'<div class="card"><div>{picture}<div class="meta">{meta}</div>{ocr_html}</div>'
                "<div><p>What would you search for to find this image?"
                " <i>(optional; write it before opening the captions)</i></p>"
                f'<input type="text" name="{card_id}" autocomplete="off">'
                f"<details><summary>Captions ({len(order)}), in random order</summary>"
                f"{''.join(blocks)}</details></div></div>"
            )
    page: Final[str] = (
        '<!DOCTYPE html><html><head><meta charset="utf-8"><title>Phase 7a caption review</title>'
        f'<style>{_REVIEW_STYLE}</style></head><body><header><button id="save">Save answers</button>'
        "<b>Phase 7a caption review</b> — "
        '<span id="progress"></span><br><span class="meta">Rate each caption against the image. '
        "Where you would want to find an image again, first write the search you would type, then open its captions. "
        "When you are done, click Save answers: it downloads phase7a-answers.json.</span></header>"
        f"{''.join(cards)}<script>{_REVIEW_SCRIPT}</script></body></html>"
    )
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.chmod(0o700)
    out_path: Final[Path] = WORK_ROOT / "review.html"
    descriptor: Final[int] = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as out:
        out.write(page)
    print(f"{len(cards)} images to review: {out_path}")


def answers_command(args: argparse.Namespace) -> None:
    """Merge the review page's saved answers into the owner-only work directory's, then delete the download."""
    saved: Final[dict[str, dict[str, str]]] = json.loads(Path(args.json).read_text(encoding="utf-8"))
    out_path: Final[Path] = WORK_ROOT / "answers.json"
    answers: Final[dict[str, dict[str, str]]] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"ratings": {}, "queries": {}}
    )
    for part in ("ratings", "queries"):
        answers.setdefault(part, {}).update(saved.get(part, {}))
    descriptor: Final[int] = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as out:
        json.dump(answers, out, indent=1)
    Path(args.json).unlink()
    ratings: Final[dict[str, str]] = answers.get("ratings", {})  # type: ignore[assignment]
    tally: Final[dict[str, Counter[str]]] = defaultdict(Counter)
    for field, value in ratings.items():
        graph_name, _, captioner = field.split(":")
        tally[f"{graph_name}/{captioner}"][value] += 1
    for name, counts in sorted(tally.items()):
        print(f"{name:16} {dict(counts)}")
    print(f"{len(answers.get('queries', {}))} searches written")  # type: ignore[arg-type]


# -- search ------------------------------------------------------------------------------

SEARCH_K: Final[int] = 10


def captioned_store(
    base: Path, out: Path, rows: list[dict[str, object]], captions: dict[str, str], cache: dict[str, object]
) -> None:
    """Copy the store *base* to *out*, then rebuild the captioned images' records with their captions leading.

    Each captioned image's cache entry gets the caption ahead of its OCR text as its one
    page of text — the 7b design's record text — and status OK, and
    :func:`attachment_records` builds its records exactly as the index does.  The image's
    old records go first, since a longer text can yield a different number of chunks.

    Args:
        base: The graph's store.
        out: Where the copy goes.
        rows: The graph's pull-block rows.
        captions: Caption by full cache key.
        cache: The graph's cached attachment texts by full cache key.
    """
    shutil.copyfile(base, out)
    out.chmod(0o600)
    entries: Final[dict[str, object]] = {}
    for key, caption in captions.items():
        entry = cache[key]
        ocr_text: str = " ".join(entry.page_texts).strip()  # type: ignore[attr-defined]
        text: str = f"{caption}\n{ocr_text}" if ocr_text else caption
        entries[key] = entry.model_copy(update={"status": PdfStatus.OK, "page_texts": (text,)})  # type: ignore[attr-defined]
    records = attachment_records(rows, entries)  # type: ignore[arg-type]
    prefixes: Final[set[str]] = {f"{record.uid}/img/{record.pdf.key}/" for record in records if record.pdf}
    with closing(sqlite3.connect(out)) as connection:
        stale: list[str] = [
            record_id
            for (record_id,) in connection.execute("SELECT record_id FROM records WHERE record_id LIKE '%/img/%'")
            if any(record_id.startswith(prefix) for prefix in prefixes)
        ]
    delete_records(out, stale)
    vectors: Final[list[list[float]]] = embed_texts([record.embed_input for record in records])
    upsert_records(out, records, np.asarray(vectors, dtype=np.float32))


def search_command(args: argparse.Namespace) -> None:
    """Rank Joe's queries against the store as it is and with each captioner's captions."""
    graph = resolve_graph(args.graph)
    if window_state_for(graph.name) is not WindowState.OPEN:
        sys.exit(f"Roam Desktop does not report {graph.name} open — refusing to make Roam open it")
    directory: Final[Path] = work_dir(graph.name)
    answers: Final[dict[str, dict[str, str]]] = json.loads((WORK_ROOT / "answers.json").read_text(encoding="utf-8"))
    records: Final[list[dict[str, object]]] = read_jsonl(directory / "private.jsonl")
    images: Final[dict[str, dict[str, object]]] = {str(r["key"]): r for r in records if r["kind"] == "image"}
    queries: Final[dict[str, str]] = {
        field.split(":")[1]: text for field, text in answers["queries"].items() if field.split(":")[0] == graph.name
    }
    if not queries:
        sys.exit(f"no queries for {graph.name} in {WORK_ROOT / 'answers.json'}")
    cache: Final[dict[str, object]] = dict(cached_pdf_texts(default_pdf_cache_path(graph.name)))
    full_key: Final[dict[str, str]] = {key[:16]: key for key in cache}
    rows: Final[list[dict[str, object]]] = fetch_graph(api_endpoint_for(graph))
    captioned_hosts: Final[set[str]] = {str(image["host_uid"]) for image in images.values()}

    variants: Final[dict[str, Path]] = {"baseline": directory / "store-baseline.db"}
    shutil.copyfile(default_db_path(graph.name), variants["baseline"])
    variants["baseline"].chmod(0o600)
    for name in ("apple-a", "apple-b", "qwen"):
        captions: dict[str, str] = {
            full_key[str(r["key"])]: str(r["text"])
            for r in records
            if r["kind"] == "caption" and r["captioner"] == name and r["text"]
        }
        if captions:
            variants[name] = directory / f"store-{name}.db"
            captioned_store(default_db_path(graph.name), variants[name], rows, captions, cache)
            print(f"{name}: {len(captions)} captioned images in its store copy", flush=True)

    results: Final[list[dict[str, object]]] = []
    for key, query in queries.items():
        host: str = str(images[key]["host_uid"])
        for name, path in variants.items():
            hits = search_store(path, query, k=SEARCH_K)
            image_rank = next((n for n, h in enumerate(hits, 1) if h.uid == host and h.kind is RecordKind.IMAGE), None)
            host_rank = next((n for n, h in enumerate(hits, 1) if h.uid == host), None)
            crowding = sum(1 for h in hits if h.kind is RecordKind.IMAGE and h.uid in captioned_hosts and h.uid != host)
            results.append(
                {"key": key, "variant": name, "image_rank": image_rank, "host_rank": host_rank, "crowding": crowding}
            )
    descriptor: Final[int] = os.open(directory / "search.jsonl", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as out:
        out.writelines(json.dumps(result) + "\n" for result in results)
    for path in variants.values():
        path.unlink(missing_ok=True)

    print(f"\n=== {graph.name}: {len(queries)} queries, top {SEARCH_K} ===")
    for name in variants:
        mine: list[dict[str, object]] = [r for r in results if r["variant"] == name]
        image_ranks: list[int] = [int(str(r["image_rank"])) for r in mine if r["image_rank"] is not None]
        host_ranks: list[int] = [int(str(r["host_rank"])) for r in mine if r["host_rank"] is not None]
        mrr: float = sum(1 / rank for rank in host_ranks) / len(mine)
        print(
            f"{name:9} image record in top {SEARCH_K}: {len(image_ranks):2}/{len(mine)}"
            f"   image or its block: {len(host_ranks):2}/{len(mine)} (MRR {mrr:.2f})"
            f"   other captioned images in top {SEARCH_K}: {sum(int(str(r['crowding'])) for r in mine)}"
        )
    print("per query (rank of the image or its block; - = not in top ten):")
    for key in queries:
        ranks = "  ".join(f"{r['variant']}={r['host_rank'] or '-'}" for r in results if r["key"] == key)
        print(f"  {key[:8]}  {ranks}")


# -- crowding ----------------------------------------------------------------------------

CROWD_CAPTIONER: Final[str] = "apple-b"
"""The captioner the crowding test uses for every image."""
FETCH_FAILURE_LIMIT: Final[int] = 5
"""Consecutive fetch failures after which ``caption-all`` stops: Roam Desktop is likely down."""


def sample_captions(directory: Path, captioner: str) -> dict[str, str]:
    """The sampled images' captions by *captioner*, by 16-char key."""
    return {
        str(r["key"]): str(r["text"])
        for r in read_jsonl(directory / "private.jsonl")
        if r["kind"] == "caption" and r["captioner"] == captioner and r["text"]
    }


def all_captions(directory: Path) -> dict[str, str]:
    """Every image's caption for the crowding test, by 16-char key: the sample's, then caption-all's."""
    captions: Final[dict[str, str]] = sample_captions(directory, CROWD_CAPTIONER)
    for record in read_jsonl(directory / "private-all.jsonl"):
        if record["text"]:
            captions[str(record["key"])] = str(record["text"])
    return captions


def caption_all_command(args: argparse.Namespace) -> None:
    """Caption every raster image OCR has seen with Apple's model, skipping images already captioned."""
    graph = resolve_graph(args.graph)
    if window_state_for(graph.name) is not WindowState.OPEN:
        sys.exit(f"Roam Desktop does not report {graph.name} open — refusing to make Roam open it")
    directory: Final[Path] = work_dir(graph.name)
    numbers_path: Final[Path] = directory / "numbers-all.jsonl"
    private_path: Final[Path] = directory / "private-all.jsonl"
    endpoint = api_endpoint_for(graph)
    host_by_url: Final[dict[str, str]] = {}
    for embed in raster_embeds(fetch_graph(endpoint)):
        host_by_url.setdefault(embed.url, embed.host_uid)
    cache = cached_pdf_texts(default_pdf_cache_path(graph.name))
    targets: Final[list[str]] = sorted(
        (
            url
            for url in host_by_url
            if (entry := cache.get(url_key(url))) is not None and entry.status in (PdfStatus.OK, PdfStatus.NO_TEXT)
        ),
        key=url_key,
    )
    done: Final[set[str]] = set(sample_captions(directory, CROWD_CAPTIONER)) | {
        str(r["key"]) for r in read_jsonl(numbers_path) if r["outcome"] != "fetch-failed"
    }
    pending: Final[list[str]] = [url for url in targets if url_key(url)[:16] not in done]
    print(f"graph {graph.name}: {len(targets)} images OCR has seen; {len(pending)} to caption", flush=True)
    source: Final[LocalApiGraphSource] = LocalApiGraphSource(api_endpoint=endpoint)
    started_run: Final[float] = time.monotonic()
    fetched_bytes: int = 0
    failures: int = 0
    with fm_server() as socket_path:
        captioner: Final[Callable[[bytes, str], Caption]] = apple_captioner(socket_path, PROMPTS["b"])
        for position, url in enumerate(pending, start=1):
            key: str = url_key(url)[:16]
            started: float = time.monotonic()
            try:
                asset = source.fetch_file(HttpUrl(url), timeout=FETCH_TIMEOUT_SECONDS)
            except Exception as error:  # noqa: BLE001 — a spike records every failure kind
                append_jsonl(numbers_path, {"key": key, "outcome": "fetch-failed", "error": str(error)[:200]})
                failures += 1
                if failures >= FETCH_FAILURE_LIMIT:
                    sys.exit(f"{failures} fetches failed in a row — is Roam Desktop still running? Rerun to resume.")
                continue
            failures = 0
            fetch_seconds: float = time.monotonic() - started
            fetched_bytes += len(asset.contents)
            result: Caption = captioner(asset.contents, asset.media_type or "image/jpeg")
            append_jsonl(
                numbers_path,
                {
                    "key": key,
                    "outcome": result.outcome,
                    "error": result.error,
                    "bytes": len(asset.contents),
                    "fetch_s": round(fetch_seconds, 3),
                    "seconds": round(result.seconds, 3),
                    "words": len((result.text or "").split()),
                },
            )
            append_jsonl(private_path, {"key": key, "text": result.text})
            if position % 50 == 0 or position == len(pending):
                elapsed: float = time.monotonic() - started_run
                print(
                    f"  {position}/{len(pending)}  {fetched_bytes / 1e6:.0f} MB fetched,"
                    f" {elapsed / 60:.1f} min, ~{elapsed / position * (len(pending) - position) / 60:.0f} min left",
                    flush=True,
                )
    numbers: Final[list[dict[str, object]]] = read_jsonl(numbers_path)
    print(f"outcomes: {dict(Counter(str(r['outcome']) for r in numbers))}")
    for error, count in Counter(str(r["error"])[:120] for r in numbers if r.get("error")).most_common(5):
        print(f"  error x{count}: {error}")


def hit_identity(hit: object) -> tuple[object, ...]:
    """What tells one search hit from another: its uid, kind, and attachment."""
    return (hit.uid, hit.kind, hit.attachment_name, hit.attachment_page)  # type: ignore[attr-defined]


def crowd_command(args: argparse.Namespace) -> None:
    """Rank Joe's searches against the store as it is, with the sample captioned, and with every image captioned."""
    graph = resolve_graph(args.graph)
    if window_state_for(graph.name) is not WindowState.OPEN:
        sys.exit(f"Roam Desktop does not report {graph.name} open — refusing to make Roam open it")
    directory: Final[Path] = work_dir(graph.name)
    answers: Final[dict[str, dict[str, str]]] = json.loads((WORK_ROOT / "answers.json").read_text(encoding="utf-8"))
    images: Final[dict[str, dict[str, object]]] = {
        str(r["key"]): r for r in read_jsonl(directory / "private.jsonl") if r["kind"] == "image"
    }
    image_queries: Final[list[tuple[str, str | None]]] = [
        (text, str(images[field.split(":")[1]]["host_uid"]))
        for field, text in answers["queries"].items()
        if field.split(":")[0] == graph.name
    ]
    ordinary_path: Final[Path] = directory / "ordinary.txt"
    ordinary_queries: Final[list[tuple[str, str | None]]] = (
        [(line.strip(), None) for line in ordinary_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ordinary_path.exists()
        else []
    )
    cache: Final[dict[str, object]] = dict(cached_pdf_texts(default_pdf_cache_path(graph.name)))
    full_key: Final[dict[str, str]] = {key[:16]: key for key in cache}
    rows: Final[list[dict[str, object]]] = fetch_graph(api_endpoint_for(graph))
    base: Final[Path] = default_db_path(graph.name)

    variants: Final[dict[str, Path]] = {"as it is": directory / "crowd-baseline.db"}
    shutil.copyfile(base, variants["as it is"])
    variants["as it is"].chmod(0o600)
    for name, captions in (
        ("50 captioned", sample_captions(directory, CROWD_CAPTIONER)),
        ("all captioned", all_captions(directory)),
    ):
        variants[name] = directory / f"crowd-{name.split()[0]}.db"
        captioned_store(base, variants[name], rows, {full_key[k]: text for k, text in captions.items()}, cache)
        print(f"{name}: {len(captions)} images carry a caption", flush=True)

    results: Final[list[dict[str, object]]] = []
    for kind, queries in (("image", image_queries), ("ordinary", ordinary_queries)):
        for number, (query, host) in enumerate(queries):
            baseline_ids: set[tuple[object, ...]] = set()
            for name, path in variants.items():
                hits = search_store(path, query, k=SEARCH_K)
                ids = {hit_identity(h) for h in hits if not (h.kind is RecordKind.IMAGE or h.uid == host)}
                if name == "as it is":
                    baseline_ids = ids
                results.append(
                    {
                        "query": f"{kind}-{number}",
                        "kind": kind,
                        "variant": name,
                        "target_rank": next((n for n, h in enumerate(hits, 1) if h.uid == host), None)
                        if host
                        else None,
                        "other_images": sum(1 for h in hits if h.kind is RecordKind.IMAGE and h.uid != host),
                        "kept": len(ids & baseline_ids),
                        "baseline_other": len(baseline_ids),
                    }
                )
    descriptor: Final[int] = os.open(directory / "crowd.jsonl", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as out:
        out.writelines(json.dumps(result) + "\n" for result in results)
    for path in variants.values():
        path.unlink(missing_ok=True)

    for kind, count in (("image", len(image_queries)), ("ordinary", len(ordinary_queries))):
        if not count:
            continue
        print(f"\n=== {graph.name}: {count} {kind} searches, top {SEARCH_K} ===")
        for name in variants:
            mine: list[dict[str, object]] = [r for r in results if r["kind"] == kind and r["variant"] == name]
            others: float = statistics.fmean(int(str(r["other_images"])) for r in mine)
            kept: int = sum(int(str(r["kept"])) for r in mine)
            had: int = sum(int(str(r["baseline_other"])) for r in mine)
            line: str = f"{name:14} other image hits per search {others:4.1f}   non-image results kept {kept}/{had}"
            if kind == "image":
                ranks: list[int] = [int(str(r["target_rank"])) for r in mine if r["target_rank"] is not None]
                line += f"   found {len(ranks):2}/{len(mine)}  MRR {sum(1 / x for x in ranks) / len(mine):.2f}"
            print(line)


def main() -> None:
    """Dispatch to the subcommand."""
    parser: Final[argparse.ArgumentParser] = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    caption = commands.add_parser("caption", help="caption the sample")
    caption.add_argument("--graph", required=True, help="nickname or canonical name")
    caption.add_argument("--sample", type=int, default=50, help="images, half with OCR text, half without")
    caption.add_argument("--ollama-model", help="an Ollama vision model to compare, e.g. qwen3-vl:8b")
    caption.set_defaults(run=caption_command)
    review = commands.add_parser("review", help="write the review page")
    review.add_argument("--graph", action="append", required=True)
    review.set_defaults(run=review_command)
    answers = commands.add_parser("answers", help="save the review page's answers")
    answers.add_argument("json", help="a file holding the page's collect() output")
    answers.set_defaults(run=answers_command)
    search = commands.add_parser("search", help="rank Joe's queries with and without captions")
    search.add_argument("--graph", required=True)
    search.set_defaults(run=search_command)
    caption_all = commands.add_parser("caption-all", help="caption every image with Apple's model")
    caption_all.add_argument("--graph", required=True)
    caption_all.set_defaults(run=caption_all_command)
    crowd = commands.add_parser("crowd", help="the crowding test")
    crowd.add_argument("--graph", required=True)
    crowd.set_defaults(run=crowd_command)
    summary = commands.add_parser("summary", help="print the measurements")
    summary.add_argument("--graph", action="append", required=True)
    summary.set_defaults(run=summary_command)
    args: Final[argparse.Namespace] = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
