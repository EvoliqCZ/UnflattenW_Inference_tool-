"""Header and footer pictures of a multi-page document are told apart by their pixels, with a
tolerance: a scanned logo is never twice the same bytes. All pictures are invented."""

from __future__ import annotations

import io
import random
import zipfile

import pytest
from lxml import etree
from PIL import Image, ImageDraw

from tests.eval.builder_chain import test_layout_expert_merge as tl
from tests.eval.builder_chain.story_pages import box, edge_page, tokens_per_run
from tests.eval.builder_chain.test_story_content_loss import (
    _ast_stories,
    _capture_output,
    _run,
    _unjoined,
)
from unflatten.eval.builder_chain import run
from unflatten.eval.builder_chain.story_pictures import picture_keys
from unflatten.model.resource_binder import RecoveredResource

_LOGO_TOP, _BODY_TOP = 20_000, 400_000
_WORDS = ("Amber.", "Birch.", "Cedar.", "Damson.", "Elder.", "Fir.")


def _raster(*, ink=tl.INK, inset=0, top=_LOGO_TOP) -> bytes:
    """A 400 x 600 px page at 300 DPI with a logo in the box at `top`."""
    image = Image.new("RGB", (400, 600), "white")
    x0 = tl.X0 * 400 // 1_000_000 + inset
    y0 = top * 600 // 1_000_000
    y1 = box(top)[3] * 600 // 1_000_000
    draw = ImageDraw.Draw(image)
    draw.rectangle((x0, y0, x0 + 40, y1), fill=ink)
    draw.rectangle((x0 + 60, y0 + 6, x0 + 100, y1), fill=ink)
    buffer = io.BytesIO()
    image.save(buffer, "PNG", dpi=(300, 300))
    return buffer.getvalue()


def _pages(count: int, *, widen=lambda k: 0):
    """`count` pages with a picture in the header. `widen(k)`: page k's picture box is that many
    ppm wider and taller, so its crop is a pixel or two larger."""
    pages = []
    for k in range(count):
        hypothesis, boxes = edge_page(
            k, body=[(_WORDS[k], _BODY_TOP)], header_image_top=_LOGO_TOP,
        )
        x0, y0, x1, y1 = box(_LOGO_TOP)
        for node_id, at in boxes.items():
            if at == box(_LOGO_TOP):
                boxes[node_id] = (x0, y0, x1 + widen(k), y1 + widen(k) // 2)
        pages.append((hypothesis, boxes))
    return pages


def _headers(monkeypatch, pages, rasters):
    tokens_per_run(monkeypatch, 5)
    seen = _capture_output(monkeypatch)
    row, *_ = _run(monkeypatch, pages, rasters=rasters)
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    return _ast_stories(seen[-1][1], "headers")


@pytest.mark.parametrize("count", [3, 4, 6])
def test_process_model_pages_logo_one_colour_level_off_per_page_gives_one_header(
    monkeypatch, count: int,
) -> None:
    rasters = [_raster(ink=(20 + k, 20 + k, 20 + k)) for k in range(count)]

    headers = _headers(monkeypatch, _pages(count), rasters)

    assert [(kind, pictures) for kind, _, pictures in headers] == [("default", 1)]


@pytest.mark.parametrize("count", [3, 4, 6])
def test_process_model_pages_logo_crop_a_pixel_or_two_off_gives_one_header(
    monkeypatch, count: int,
) -> None:
    pages = _pages(count, widen=lambda k: (k % 3) * 2_500)

    headers = _headers(monkeypatch, pages, [_raster()] * count)

    assert [(kind, pictures) for kind, _, pictures in headers] == [("default", 1)]


def test_process_model_pages_red_and_blue_logo_stay_two_headers(monkeypatch) -> None:
    rasters = [_raster(ink=(220, 20, 20)), _raster(ink=(20, 20, 220))]

    headers = _headers(monkeypatch, _pages(2), rasters)

    assert sorted(kind for kind, _, _ in headers) == ["default", "first"]


@pytest.mark.parametrize("count", [4, 6])
def test_process_model_pages_a_different_picture_on_every_page_still_gives_a_word(
    monkeypatch, count: int,
) -> None:
    rng = random.Random(7)
    rasters = [
        _raster(ink=tuple(rng.randrange(256) for _ in range(3)), inset=17 * k)
        for k in range(count)
    ]

    headers = _headers(monkeypatch, _pages(count), rasters)

    assert [(kind, pictures) for kind, _, pictures in headers] == [("default", 1)]


def test_process_model_pages_story_set_left_to_the_assembler_is_counted(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 5)
    rng = random.Random(7)
    rasters = [
        _raster(ink=tuple(rng.randrange(256) for _ in range(3)), inset=17 * k)
        for k in range(4)
    ]

    row, *_ = _run(monkeypatch, _pages(4), rasters=rasters, recovered_image_materialization=True)

    assert row.recovered_image_counts["recovered_image:story_set_not_refreshed"] == 1


_FOOT_TOP, _FOOT_LOGO_TOP, _TITLE_TOP = 910_000, 950_000, 70_000
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_COVER = ((220, 20, 20), (20, 20, 220), (20, 20, 220), (20, 20, 220), (20, 20, 220))
_ALL_DIFFERENT = ((220, 20, 20), (20, 20, 220), (20, 160, 20), (20, 20, 20), (200, 160, 0))


def _word(path):
    """What the file tells Word: (evenAndOddHeaders, one dict per section with `titlePg` and,
    per (side, kind) it references, (text, number of pictures))."""
    with zipfile.ZipFile(path) as docx:
        rels = {
            r.get("Id"): r.get("Target")
            for r in etree.fromstring(docx.read("word/_rels/document.xml.rels"))
        }
        settings = etree.fromstring(docx.read("word/settings.xml"))
        sections = []
        for sect in etree.fromstring(docx.read("word/document.xml")).iter(f"{_W}sectPr"):
            found = {"titlePg": sect.find(f"{_W}titlePg") is not None}
            for side in ("header", "footer"):
                for ref in sect.findall(f"{_W}{side}Reference"):
                    part = etree.fromstring(docx.read("word/" + rels[ref.get(f"{_R}id")]))
                    found[side, ref.get(f"{_W}type")] = (
                        "".join(t.text for t in part.iter(f"{_W}t")),
                        sum(1 for e in part.iter() if e.tag.endswith("}blip")),
                    )
            sections.append(found)
    return settings.find(f"{_W}evenAndOddHeaders") is not None, sections


def _shown(path, count, side):
    """What Word draws in `side` on each of `count` pages of a one-section document."""
    even_and_odd, (section,) = _word(path)
    out = []
    for page in range(count):
        kind = "default"
        if page == 0 and section["titlePg"]:
            kind = "first"
        elif even_and_odd and page % 2 == 1:
            kind = "even"
        out.append(section.get((side, kind)))
    return out


def _built(monkeypatch, tmp_path, pages, rasters):
    tokens_per_run(monkeypatch, 5)
    row, *_ = _run(monkeypatch, pages, rasters=rasters, render_dir=tmp_path)
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    return tmp_path / "doc.docx"


def _pages_with(count, **page):
    return [edge_page(k, body=[(_WORDS[k], _BODY_TOP)], **page) for k in range(count)]


@pytest.mark.parametrize("count", [3, 4, 5])
@pytest.mark.parametrize("inks", [_COVER, _ALL_DIFFERENT], ids=["cover", "all-different"])
def test_process_model_pages_differing_header_logo_keeps_the_common_footer(
    monkeypatch, tmp_path, count: int, inks,
) -> None:
    pages = _pages_with(
        count, header_image_top=_LOGO_TOP, footer=[("Confidential.", _FOOT_TOP)],
    )

    path = _built(monkeypatch, tmp_path, pages, [_raster(ink=i) for i in inks[:count]])

    assert _shown(path, count, "footer") == [("Confidential.", 0)] * count
    assert all(shown and shown[1] == 1 for shown in _shown(path, count, "header"))


@pytest.mark.parametrize("count", [3, 4, 5])
@pytest.mark.parametrize("inks", [_COVER, _ALL_DIFFERENT], ids=["cover", "all-different"])
def test_process_model_pages_differing_footer_logo_keeps_the_common_header(
    monkeypatch, tmp_path, count: int, inks,
) -> None:
    pages = _pages_with(
        count, header=[("Amber lantern.", _TITLE_TOP)], footer_image_top=_FOOT_LOGO_TOP,
    )
    rasters = [_raster(ink=i, top=_FOOT_LOGO_TOP) for i in inks[:count]]

    path = _built(monkeypatch, tmp_path, pages, rasters)

    assert _shown(path, count, "header") == [("Amber lantern.", 0)] * count
    assert all(shown and shown[1] == 1 for shown in _shown(path, count, "footer"))


def test_process_model_pages_side_without_content_stays_without_one(
    monkeypatch, tmp_path,
) -> None:
    pages = _pages_with(3, header_image_top=_LOGO_TOP)

    path = _built(monkeypatch, tmp_path, pages, [_raster(ink=i) for i in _ALL_DIFFERENT[:3]])

    _, (section,) = _word(path)
    assert section["titlePg"]
    assert not any(key[0] == "footer" for key in section if key != "titlePg")


def test_process_model_pages_inherited_footer_that_would_go_blank_keeps_the_assemblers_sets(
    monkeypatch, tmp_path,
) -> None:
    """Page 0 is a section of its own with the footer; the other section has none and shows the
    one before. A `first` header there would leave its first page without a footer."""
    own = _unjoined(
        edge_page(0, body=[(_WORDS[0], _BODY_TOP)], footer=[("Confidential.", _FOOT_TOP)]), 0,
    )
    rest = [
        edge_page(k, body=[(_WORDS[k], _BODY_TOP)], header_image_top=_LOGO_TOP)
        for k in (1, 2, 3)
    ]
    rasters = [_raster(ink=i) for i in (_COVER[0], *_COVER[:3])]
    tokens_per_run(monkeypatch, 5)

    row, *_ = _run(
        monkeypatch, [own, *rest], rasters=rasters, render_dir=tmp_path,
        recovered_image_materialization=True,
    )

    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    _, sections = _word(tmp_path / "doc.docx")
    assert len(sections) == 2
    assert not sections[1]["titlePg"]
    assert row.recovered_image_counts["recovered_image:story_set_not_refreshed"] == 1


def _resource(slot: str, data: bytes) -> RecoveredResource:
    return RecoveredResource.resolved(
        slot, mime_type="image/png", data=data, pixel_width=1, pixel_height=1,
    )


def test_picture_keys_picture_that_cannot_be_decoded_is_distinct() -> None:
    whole = _raster()
    recovered = {
        "a": _resource("a", b"not a picture"),
        "b": _resource("b", b"not a picture"),
        "c": _resource("c", whole[: len(whole) // 2]),
        "d": _resource("d", whole),
    }

    keys = picture_keys(recovered, recovered.keys())

    assert keys == {"a": "a", "b": "b", "c": "c", "d": "d"}


def test_picture_keys_only_the_pictures_asked_for_are_read() -> None:
    recovered = {"body": _resource("body", b"never read"), "head": _resource("head", _raster())}

    assert picture_keys(recovered, {"head"}) == {"head": "head"}


def test_process_model_pages_body_pictures_are_not_compared(monkeypatch) -> None:
    asked: list[set[str]] = []
    real = run.story_pictures.picture_keys
    monkeypatch.setattr(
        run.story_pictures, "picture_keys",
        lambda recovered, slots: asked.append(set(slots)) or real(recovered, slots),
    )
    tokens_per_run(monkeypatch, 5)
    pages = [
        edge_page(0, body=[(_WORDS[0], _BODY_TOP)], header_image_top=_LOGO_TOP),
        edge_page(1, body=[(_WORDS[1], _BODY_TOP)], body_image_top=_LOGO_TOP),
    ]

    row, *_ = _run(monkeypatch, pages, rasters=[_raster()] * 2)

    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert [len(slots) for slots in asked] == [1]
