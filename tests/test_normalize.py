"""Tests for roam_semantic_search.normalize."""

from typing import Final

from roam_semantic_search.normalize import (
    PDF_CHUNK_MAX_CHARS,
    PDF_CHUNK_OVERLAP_CHARS,
    IndexRecord,
    RecordKind,
    _chunked,
    _page_ref_names,
    _plain_text,
    attachment_records,
    indexable_attachment_embeds,
    normalized_records,
)
from roam_semantic_search.pdf_text import Media, PdfStatus, PdfText, url_key


class TestPlainText:
    def test_page_refs_unwrap_nested(self) -> None:
        assert _plain_text("see [[AI as a [[Ghost]] figure]] now", {}) == "see AI as a Ghost figure now"

    def test_hashtag_forms_unwrap(self) -> None:
        assert _plain_text("#tag and #[[long tag]]", {}) == "tag and long tag"

    def test_color_tag_drops(self) -> None:
        assert _plain_text("#c:red important", {}) == "important"

    def test_todo_marker_drops(self) -> None:
        assert _plain_text("{{[[TODO]]}} buy milk", {}) == "buy milk"

    def test_widget_drops(self) -> None:
        assert _plain_text("{{[[table]]}} after", {}) == "after"

    def test_image_keeps_alt(self) -> None:
        assert _plain_text("![a hippo](https://example.com/x.png)", {}) == "a hippo"

    def test_link_keeps_display(self) -> None:
        assert _plain_text("[the docs](https://example.com)", {}) == "the docs"

    def test_block_ref_resolves_through_map(self) -> None:
        assert _plain_text("as ((abcdefghi)) says", {"abcdefghi": "the target"}) == "as the target says"

    def test_block_ref_without_target_drops(self) -> None:
        assert _plain_text("as ((abcdefghi)) says", {}) == "as says"

    def test_embed_resolves_as_reference(self) -> None:
        raw: Final[str] = "{{[[embed]]: ((abcdefghi))}}"
        assert _plain_text(raw, {"abcdefghi": "embedded text"}) == "embedded text"

    def test_styling_delimiters_drop(self) -> None:
        assert _plain_text("**bold** __italic__ ^^mark^^ ~~gone~~", {}) == "bold italic mark gone"

    def test_attribute_head_becomes_colon(self) -> None:
        assert _plain_text("status:: draft", {}) == "status: draft"

    def test_code_fence_drops_keeping_code(self) -> None:
        assert _plain_text("```python\nx = 1\n```", {}) == "x = 1"

    def test_whitespace_collapses(self) -> None:
        assert _plain_text("a\n\n  b\tc", {}) == "a b c"


def _page_row(dbid: int, uid: str, title: str, child_ids: list[int] | None = None) -> dict[str, object]:
    row: Final[dict[str, object]] = {"id": dbid, "uid": uid, "title": title, "time": 1000}
    if child_ids is not None:
        row["children"] = [{"id": cid} for cid in child_ids]
    return row


def _block_row(
    dbid: int,
    uid: str,
    string: str,
    page_id: int,
    parent_ids: list[int],
    child_ids: list[int] | None = None,
    order: int = 0,
) -> dict[str, object]:
    row: Final[dict[str, object]] = {
        "id": dbid,
        "uid": uid,
        "string": string,
        "page": {"id": page_id},
        "parents": [{"id": pid} for pid in parent_ids],
        "order": order,
        "time": 2000,
        "edit-time": 3000,
    }
    if child_ids is not None:
        row["children"] = [{"id": cid} for cid in child_ids]
    return row


class TestNormalizedRecords:
    def test_page_and_block_records(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "My Page"),
            _block_row(2, "block0001", "top level", 1, [1]),
            _block_row(3, "block0002", "a child", 1, [1, 2]),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        by_uid: Final[dict[str, IndexRecord]] = {record.uid: record for record in records}
        assert by_uid["page00001"].is_page
        assert by_uid["block0001"].breadcrumb == "My Page"
        assert by_uid["block0001"].embed_input == "My Page › top level"
        assert by_uid["block0002"].breadcrumb == "My Page › top level"
        assert by_uid["block0002"].edited_at == 3000

    def test_page_title_markup_cleaned_for_embedding_kept_for_display(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "The new [[Programmer]] and [[AI]]"),
            _block_row(2, "block0001", "a claim", 1, [1]),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        by_uid: Final[dict[str, IndexRecord]] = {record.uid: record for record in records}
        assert by_uid["page00001"].page_title == "The new [[Programmer]] and [[AI]]"
        assert by_uid["page00001"].embed_input == "The new Programmer and AI | concepts: Programmer · AI"
        assert by_uid["block0001"].embed_input == "The new Programmer and AI › a claim"

    def test_breadcrumb_orders_ancestors_root_first(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "P"),
            _block_row(2, "block0001", "grandparent", 1, [1]),
            _block_row(3, "block0002", "parent", 1, [1, 2]),
            # Stub order deliberately scrambled: depth ordering must not rely on wire order.
            _block_row(4, "block0003", "leaf", 1, [3, 1, 2]),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        leaf: Final[IndexRecord] = next(record for record in records if record.uid == "block0003")
        assert leaf.breadcrumb == "P › grandparent · parent"

    def test_roam_system_pages_skipped_with_blocks(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "roam/css"),
            _block_row(2, "block0001", "some css", 1, [1]),
        ]
        assert normalized_records(rows) == []

    def test_daily_notes_included_by_default_skipped_on_request(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "08-04-2026", "August 4th, 2026"),
            _block_row(2, "block0001", "journal entry", 1, [1]),
        ]
        included: Final[list[IndexRecord]] = normalized_records(rows)
        assert {record.uid for record in included} == {"08-04-2026", "block0001"}
        assert normalized_records(rows, include_daily_notes=False) == []

    def test_empty_after_cleanup_skipped(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "P"),
            _block_row(2, "block0001", "{{[[table]]}}", 1, [1]),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        assert [record.uid for record in records] == ["page00001"]

    def test_block_ref_resolves_one_level(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "P"),
            _block_row(2, "block0001", "the source claim", 1, [1]),
            _block_row(3, "block0002", "see ((block0001))", 1, [1]),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        referring: Final[IndexRecord] = next(record for record in records if record.uid == "block0002")
        assert referring.text == "see the source claim"


class TestPageRefNames:
    def test_nested_reference_yields_every_level_innermost_first(self) -> None:
        assert _page_ref_names("see [[[[Illustration]] Brief]]", {}) == ("Illustration", "Illustration Brief")

    def test_hashtag_spellings_count_as_references(self) -> None:
        assert _page_ref_names("#Emi and #[[Hedge Maze]]", {}) == ("Hedge Maze", "Emi")

    def test_attribute_head_and_color_tags_are_not_references(self) -> None:
        assert _page_ref_names("tags:: #c:red #Illustration", {}) == ("Illustration",)

    def test_names_deduplicate_preserving_order(self) -> None:
        assert _page_ref_names("[[A]] then [[B]] then [[A]] then #A", {}) == ("A", "B")

    def test_plain_text_yields_no_names(self) -> None:
        assert _page_ref_names("no references here", {}) == ()


class TestRetrievalEmphasis:
    def test_tags_child_folds_into_parent(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "P", child_ids=[2]),
            _block_row(2, "block0001", "sketches from [[Emi]]", 1, [1], child_ids=[3, 4]),
            _block_row(3, "block0002", "a regular child", 1, [1, 2], order=0),
            _block_row(4, "block0003", "tags:: #Illustration", 1, [1, 2], order=1),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        parent: Final[IndexRecord] = next(record for record in records if record.uid == "block0001")
        assert parent.concepts == ("Emi",)
        assert parent.tags == ("Illustration",)
        assert parent.descendant_text == "a regular child · tags: Illustration"
        assert parent.embed_input == (
            "P › sketches from Emi | concepts: Emi | tags: Illustration | a regular child · tags: Illustration"
        )

    def test_tags_plain_values_fall_back_to_comma_split(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "P", child_ids=[2]),
            _block_row(2, "block0001", "a parent", 1, [1], child_ids=[3]),
            _block_row(3, "block0002", "tags:: alpha, beta", 1, [1, 2]),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        parent: Final[IndexRecord] = next(record for record in records if record.uid == "block0001")
        assert parent.tags == ("alpha", "beta")

    def test_descendant_text_is_depth_first_in_document_order(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "P", child_ids=[2]),
            # Children stub order deliberately scrambled: document order comes from each child's order field.
            _block_row(2, "block0001", "root", 1, [1], child_ids=[4, 3], order=0),
            _block_row(3, "block0002", "second child", 1, [1, 2], child_ids=[5], order=1),
            _block_row(4, "block0003", "first child", 1, [1, 2], order=0),
            _block_row(5, "block0004", "grandchild", 1, [1, 2, 3], order=0),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        root: Final[IndexRecord] = next(record for record in records if record.uid == "block0001")
        assert root.descendant_text == "first child · second child · grandchild"

    def test_page_record_carries_content_and_classification(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "[[Illustration]] thumbnails", child_ids=[2, 3]),
            _block_row(2, "block0001", "tags:: #Illustration", 1, [1], order=0),
            _block_row(3, "block0002", "sketch 1", 1, [1], order=1),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        page: Final[IndexRecord] = next(record for record in records if record.uid == "page00001")
        assert page.concepts == ("Illustration",)
        assert page.tags == ("Illustration",)
        assert page.descendant_text == "tags: Illustration · sketch 1"

    def test_embed_cap_cuts_descendants_before_emphasis(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "P", child_ids=[2]),
            _block_row(2, "block0001", "about [[Emi]]", 1, [1], child_ids=[3]),
            _block_row(3, "block0002", "x" * 9000, 1, [1, 2]),
        ]
        records: Final[list[IndexRecord]] = normalized_records(rows)
        parent: Final[IndexRecord] = next(record for record in records if record.uid == "block0001")
        assert len(parent.embed_input) == 8000
        assert "concepts: Emi" in parent.embed_input


_PDF_URL: Final[str] = (
    "https://firebasestorage.googleapis.com/v0/b/test.appspot.com/o/imgs%2Fapp%2Ftest%2FAb3dE.pdf.enc"
    "?alt=media&token=abc123"
)


def _words(count: int) -> str:
    return " ".join(f"w{index:05d}" for index in range(count))


def _pdf_text(*page_texts: str, status: PdfStatus = PdfStatus.OK) -> PdfText:
    return PdfText(
        status=status,
        extractor_version=1,
        upload_name="shed.pdf",
        page_texts=page_texts,
        extracted_at="2026-11-13T00:00:00+00:00",
    )


class TestChunked:
    def test_short_text_is_one_chunk(self) -> None:
        assert _chunked("a short page") == ["a short page"]

    def test_long_text_splits_at_words_with_overlap(self) -> None:
        text: Final[str] = _words(1000)  # 6,999 chars
        chunks: Final[list[str]] = _chunked(text)
        words: Final[set[str]] = set(text.split())
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= PDF_CHUNK_MAX_CHARS
            assert set(chunk.split()) <= words  # never cut inside a word
        for previous, following in zip(chunks, chunks[1:], strict=False):
            assert following.split()[0] in previous.split()  # consecutive chunks share text
            assert len(set(previous.split()) & set(following.split())) * 7 <= PDF_CHUNK_OVERLAP_CHARS + 7
        assert set(" ".join(chunks).split()) == words  # nothing lost

    def test_spaceless_run_is_cut_at_the_cap(self) -> None:
        chunks: Final[list[str]] = _chunked("x" * (PDF_CHUNK_MAX_CHARS * 2 + 10))
        assert len(chunks[0]) == PDF_CHUNK_MAX_CHARS
        assert "".join(chunks).count("x") >= PDF_CHUNK_MAX_CHARS * 2 + 10


class TestPdfChunkRecords:
    def _rows(self, string: str, page_uid: str = "page00001") -> list[dict[str, object]]:
        return [_page_row(1, page_uid, "Garden"), _block_row(2, "blk000001", string, 1, [1])]

    def test_one_record_per_chunk_of_each_text_page(self) -> None:
        long_page: Final[str] = _words(600)
        records: Final[list[IndexRecord]] = attachment_records(
            self._rows(f"manual: {{{{pdf: {_PDF_URL}}}}}"),
            {url_key(_PDF_URL): _pdf_text("Invoice for the garden shed", "", long_page)},
        )
        assert {record.uid for record in records} == {"blk000001"}
        assert {record.kind for record in records} == {RecordKind.PDF}
        assert [(record.pdf.page, record.pdf.chunk) for record in records if record.pdf] == [
            (1, 1),
            *((3, chunk) for chunk in range(1, len(_chunked(long_page)) + 1)),
        ]
        assert len({record.record_id for record in records}) == len(records)
        first: Final[IndexRecord] = records[0]
        assert first.record_id == f"blk000001/pdf/{url_key(_PDF_URL)[:8]}/1.1"
        assert first.breadcrumb == 'Garden › manual: › PDF "shed.pdf"'
        assert first.text == "Invoice for the garden shed"
        assert first.embed_input == 'Garden › manual: › PDF "shed.pdf" p. 1 › Invoice for the garden shed'
        assert first.descendant_text == ""

    def test_pdf_without_usable_text_yields_nothing(self) -> None:
        rows: Final[list[dict[str, object]]] = self._rows(f"{{{{[[pdf]]: {_PDF_URL}}}}}")
        assert attachment_records(rows, {}) == []
        assert attachment_records(rows, {"another-key": _pdf_text("text")}) == []
        assert attachment_records(rows, {url_key(_PDF_URL): _pdf_text("", "", status=PdfStatus.NO_TEXT)}) == []

    def test_a_pdf_embedded_twice_in_one_block_is_chunked_once(self) -> None:
        records: Final[list[IndexRecord]] = attachment_records(
            self._rows(f"{{{{pdf: {_PDF_URL}}}}} again {{{{pdf: {_PDF_URL}}}}}"),
            {url_key(_PDF_URL): _pdf_text("Invoice for the garden shed")},
        )
        assert len(records) == 1

    def test_daily_note_pdfs_follow_the_daily_notes_switch(self) -> None:
        rows: Final[list[dict[str, object]]] = self._rows(f"{{{{pdf: {_PDF_URL}}}}}", page_uid="11-13-2026")
        texts: Final[dict[str, PdfText]] = {url_key(_PDF_URL): _pdf_text("Invoice for the garden shed")}
        assert len(attachment_records(rows, texts)) == 1
        assert attachment_records(rows, texts, include_daily_notes=False) == []

    def test_block_records_are_unaffected_by_pdfs(self) -> None:
        rows: Final[list[dict[str, object]]] = self._rows(f"{{{{pdf: {_PDF_URL}}}}}")
        assert [record.uid for record in normalized_records(rows)] == ["page00001"]  # the bare embed has no text


_SVG_URL: Final[str] = (
    "https://firebasestorage.googleapis.com/v0/b/test.appspot.com/o/imgs%2Fapp%2Ftest%2FQr7Tw.svg.enc"
    "?alt=media&token=abc123"
)


class TestImageRecords:
    def _rows(self, string: str) -> list[dict[str, object]]:
        return [_page_row(1, "page00001", "Garden"), _block_row(2, "blk000001", string, 1, [1])]

    def _svg_text(self, text: str, status: PdfStatus = PdfStatus.OK) -> PdfText:
        return PdfText(
            status=status,
            extractor_version=1,
            upload_name="layout.svg",
            page_texts=(text,),
            extracted_at="2026-11-14T00:00:00+00:00",
            media=Media.SVG,
        )

    def test_an_svg_yields_image_records(self) -> None:
        records: Final[list[IndexRecord]] = attachment_records(
            self._rows(f"![]({_SVG_URL})"), {url_key(_SVG_URL): self._svg_text("Raised bed layout north side")}
        )
        assert [record.kind for record in records] == [RecordKind.IMAGE]
        image: Final[IndexRecord] = records[0]
        assert image.uid == "blk000001"
        assert image.record_id == f"blk000001/img/{url_key(_SVG_URL)[:8]}/1.1"
        assert image.breadcrumb == 'Garden › SVG "layout.svg"'
        assert image.embed_input == 'Garden › SVG "layout.svg" › Raised bed layout north side'

    def test_an_svg_without_text_yields_nothing(self) -> None:
        rows: Final[list[dict[str, object]]] = self._rows(f"![]({_SVG_URL})")
        assert attachment_records(rows, {url_key(_SVG_URL): self._svg_text("", PdfStatus.NO_TEXT)}) == []

    def test_indexable_attachments_include_pdfs_and_svgs(self) -> None:
        rows: Final[list[dict[str, object]]] = self._rows(f"{{{{pdf: {_PDF_URL}}}}} and ![]({_SVG_URL})")
        assert [embed.media for embed in indexable_attachment_embeds(rows)] == [Media.PDF, Media.SVG]


class TestBareStorageUrls:
    def test_a_bare_firebase_url_is_stripped(self) -> None:
        assert _plain_text(f"see {_SVG_URL} for the layout", {}) == "see for the layout"

    def test_a_block_holding_only_a_bare_url_yields_no_record(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "Garden"),
            _block_row(2, "blk000001", _SVG_URL, 1, [1]),
        ]
        assert [record.uid for record in normalized_records(rows)] == ["page00001"]


_JPEG_URL: Final[str] = (
    "https://firebasestorage.googleapis.com/v0/b/test.appspot.com/o/imgs%2Fapp%2Ftest%2FPp4Ss.jpeg.enc"
    "?alt=media&token=abc123"
)


class TestRasterImageRecords:
    def test_a_raster_image_yields_an_image_record_labelled_image(self) -> None:
        rows: Final[list[dict[str, object]]] = [
            _page_row(1, "page00001", "Garden"),
            _block_row(2, "blk000001", f"receipt ![]({_JPEG_URL})", 1, [1]),
        ]
        text: Final[PdfText] = PdfText(
            status=PdfStatus.OK,
            extractor_version=1,
            upload_name="IMG_2041.jpeg",
            page_texts=("Receipt for the garden shed paint",),
            extracted_at="2026-11-14T00:00:00+00:00",
            media=Media.RASTER,
        )
        records: Final[list[IndexRecord]] = attachment_records(rows, {url_key(_JPEG_URL): text})
        assert [(record.kind, record.breadcrumb) for record in records] == [
            (RecordKind.IMAGE, 'Garden › receipt › Image "IMG_2041.jpeg"')
        ]
        assert records[0].record_id.startswith("blk000001/img/")
        assert [embed.media for embed in indexable_attachment_embeds(rows)] == [Media.RASTER]


_SHED_CAPTION: Final[str] = "A photo of a gray garden shed with a red door."


def _photo(page_text: str, caption: str | None, status: PdfStatus = PdfStatus.OK) -> PdfText:
    return PdfText(
        status=status,
        extractor_version=1,
        upload_name="IMG_2041.jpeg",
        page_texts=(page_text,),
        extracted_at="2026-12-02T00:00:00+00:00",
        media=Media.RASTER,
        caption=caption,
        caption_version=1 if caption else 0,
        caption_model="qwen3-vl:8b" if caption else None,
    )


class TestCaptionedImageRecords:
    def _rows(self) -> list[dict[str, object]]:
        return [_page_row(1, "page00001", "Garden"), _block_row(2, "blk000001", f"the shed ![]({_JPEG_URL})", 1, [1])]

    def test_the_caption_leads_the_embed_input_and_the_text_stays_the_images_words(self) -> None:
        records: Final[list[IndexRecord]] = attachment_records(
            self._rows(), {url_key(_JPEG_URL): _photo("Shed paint receipt total due", _SHED_CAPTION)}
        )
        [image] = records
        assert image.text == "Shed paint receipt total due"
        assert image.pdf is not None and image.pdf.caption == _SHED_CAPTION
        assert image.embed_input == (
            f'Garden › the shed › Image "IMG_2041.jpeg" › {_SHED_CAPTION} › Shed paint receipt total due'
        )
        assert image.breadcrumb == 'Garden › the shed › Image "IMG_2041.jpeg"'

    def test_a_captioned_image_without_words_yields_one_record_with_empty_text(self) -> None:
        records: Final[list[IndexRecord]] = attachment_records(
            self._rows(), {url_key(_JPEG_URL): _photo("", _SHED_CAPTION, PdfStatus.NO_TEXT)}
        )
        [image] = records
        assert (image.kind, image.text, image.record_id) == (
            RecordKind.IMAGE,
            "",
            f"blk000001/img/{url_key(_JPEG_URL)[:8]}/1.1",
        )
        assert image.embed_input == f'Garden › the shed › Image "IMG_2041.jpeg" › {_SHED_CAPTION}'

    def test_an_image_without_words_or_caption_yields_nothing(self) -> None:
        assert attachment_records(self._rows(), {url_key(_JPEG_URL): _photo("", None, PdfStatus.NO_TEXT)}) == []

    def test_every_chunk_of_a_long_image_text_carries_the_caption(self) -> None:
        records: Final[list[IndexRecord]] = attachment_records(
            self._rows(), {url_key(_JPEG_URL): _photo(_words(600), _SHED_CAPTION)}
        )
        assert len(records) > 1
        assert all(record.pdf is not None and record.pdf.caption == _SHED_CAPTION for record in records)
        assert all(f"› {_SHED_CAPTION} › w" in record.embed_input for record in records)

    def test_a_new_caption_changes_the_content_hash(self) -> None:
        before: Final[list[IndexRecord]] = attachment_records(
            self._rows(), {url_key(_JPEG_URL): _photo("Shed paint receipt total due", None)}
        )
        after: Final[list[IndexRecord]] = attachment_records(
            self._rows(), {url_key(_JPEG_URL): _photo("Shed paint receipt total due", _SHED_CAPTION)}
        )
        assert [record.record_id for record in before] == [record.record_id for record in after]
        assert before[0].content_hash != after[0].content_hash
