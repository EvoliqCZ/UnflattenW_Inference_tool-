"""The loss guard of the header/footer rules in the multi-page chain (RFC004-ERRATA-021): the
assembler shows one page's header for all headers that are equal but for digits and pixels, and
Word draws `first` and `even` pages with the header AND the footer of that kind, so a moved block
must not make another page's text, number or logo disappear. All text is invented."""

from __future__ import annotations

import dataclasses
import io
import random
import re
from collections import Counter
from functools import cache

import pytest
from PIL import Image, ImageDraw

from tests.eval.builder_chain import test_layout_expert_merge as tl
from tests.eval.builder_chain.story_pages import (
    PAGE_FIELD,
    box,
    edge_page,
    fail_builds,
    tokens_per_run,
)
from tests.eval.builder_chain.test_run_multipage import _both_rescues_run, _le_multi
from unflatten.assembly.hypothesis import PageNode
from unflatten.eval.builder_chain import oversized_story_to_body as osb
from unflatten.eval.builder_chain import run
from unflatten.eval.builder_chain import story_blocks as sb
from unflatten.eval.builder_chain import story_from_repetition as sfr

_OSB, _SFR = "oversized_story:", "story_repetition:"
_LOST = "fallback_content_lost"
_RULES_ON = {"oversized_story_to_body": True, "story_from_repetition": True}
_LOGO_TOP, _TITLE_TOP, _NUMBER_TOP, _MID_TOP = 20_000, 70_000, 120_000, 400_000
_COLOPHON_TOP, _FOOT_TOP, _FOOT_LOGO_TOP = 860_000, 910_000, 950_000
_TITLE = ("Amber lantern.", _TITLE_TOP)
_WORDS = ("Delta orchard.", "Quiet harbour.", "Copper meadow.", "Silver birch.")


def _run(monkeypatch, pages, *, rasters=None, **kwargs):
    rasters = [tl._raster()] * len(pages) if rasters is None else rasters
    return _le_multi(
        monkeypatch, [h for h, _ in pages], [b for _, b in pages], rasters, None, **kwargs
    )


def _capture_output(monkeypatch) -> list:
    """The (document, result) `promotion.promote` got: the build the row carries."""
    built: dict[int, object] = {}
    seen: list = []
    real_build, real_promote = run.ab.build_strict, run.promotion.promote

    def build(document, **kwargs):
        result = real_build(document, **kwargs)
        built[id(result)] = document
        return result

    def promote(result, **kwargs):
        seen.append((built[id(result)], result))
        return real_promote(result, **kwargs)

    monkeypatch.setattr(run.ab, "build_strict", build)
    monkeypatch.setattr(run.promotion, "promote", promote)
    return seen


def _nodes(node):
    yield node
    for child in node["children"] if "children" in node else ():
        yield from _nodes(child)


def _ast_stories(result, key: str) -> list[tuple[str, list[str], int]]:
    """(kind, texts, pictures) of every header or footer of the built AST."""
    out = []
    for section in result.ast["sections"]:
        for story in section.get(key, []):
            nodes = list(_nodes(story))
            out.append((
                story["kind"],
                [n["text"] for n in nodes if n["type"] == "run"],
                sum(n["type"] == "inline_image" for n in nodes),
            ))
    return out


def _numbered_pages(count: int, *, side: str = "header"):
    """Page 0 has the title and its number in `side`; the others only the number there, the
    title in the body. Off: pages 1 and 2 show their own numbers."""
    top = side == "header"
    title = ("Amber lantern.", _TITLE_TOP if top else _COLOPHON_TOP)

    def number(k):
        return (f"Page {k + 1}", _NUMBER_TOP if top else _FOOT_TOP)

    first = edge_page(0, body=[(_WORDS[0], _MID_TOP)], **{side: [title, number(0)]})
    rest = [
        edge_page(k, body=[title, (_WORDS[k], _MID_TOP)], **{side: [number(k)]})
        for k in range(1, count)
    ]
    return [first, *rest]


@pytest.mark.parametrize(
    ("count", "side"), [(2, "header"), (3, "header"), (2, "footer"), (3, "footer")]
)
def test_process_model_pages_move_that_hides_a_page_number_returns_the_off_row(
    monkeypatch, count: int, side: str,
) -> None:
    tokens_per_run(monkeypatch, 5)
    seen = _capture_output(monkeypatch)
    off, *_ = _run(monkeypatch, _numbered_pages(count, side=side))
    on, *_ = _run(monkeypatch, _numbered_pages(count, side=side), **_RULES_ON)

    texts = [t for _, story, _ in _ast_stories(seen[-1][1], f"{side}s") for t in story]
    # of 3 pages the last shows page 2's story without the rules too
    assert "Page 1" in texts and "Page 2" in texts
    assert on.envelope.ast.ast_hash == off.envelope.ast.ast_hash
    assert on.story_repetition_counts[_SFR + _LOST] == 1
    assert _SFR + "moved_a_" + side in on.story_repetition_counts
    assert not any(_LOST in k for k in on.oversized_story_counts)


_CONFIDENTIAL = ("Confidential.", _NUMBER_TOP)


def _footered_pages(*, title_in_body: tuple[int, ...], field: bool = False):
    """3 pages with a numbered footer (`field`: only a page number field); the title and
    "Confidential." in the header, except on `title_in_body`, where the title is all there is at
    the top."""
    return [
        edge_page(
            k,
            header=[] if k in title_in_body else [_TITLE, _CONFIDENTIAL],
            body=([_TITLE] if k in title_in_body else []) + [(_WORDS[k], _MID_TOP)],
            footer=[(PAGE_FIELD if field else f"Page {k + 1}", _FOOT_TOP)],
        )
        for k in range(3)
    ]


@pytest.mark.parametrize(
    ("title_in_body", "empty_page"),
    [((0,), 0), ((1,), 1)],
    ids=["first-page", "even-page"],
)
@pytest.mark.parametrize("field", [False, True], ids=["number", "page-field"])
def test_process_model_pages_move_that_empties_a_footer_in_word_returns_the_off_row(
    monkeypatch, title_in_body: tuple[int, ...], empty_page: int, field: bool,
) -> None:
    """A header of the kind `first` or `even` makes Word take the footer of that kind too, and
    there is none."""
    tokens_per_run(monkeypatch, 5)
    pages = _footered_pages(title_in_body=title_in_body, field=field)
    off, *_ = _run(monkeypatch, pages)
    on, *_ = _run(monkeypatch, pages, **_RULES_ON)

    assert off.envelope.axes.ast_status == "strict_valid", off.envelope.ast.failure_report
    assert on.envelope.ast.ast_hash == off.envelope.ast.ast_hash, f"page {empty_page}"
    assert on.story_repetition_counts[_SFR + _LOST] == 1


def test_process_model_pages_move_that_drops_a_footer_logo_returns_the_off_row(
    monkeypatch,
) -> None:
    """Picture-only footers with the logos 0, 1, 1, 0 follow no header/footer pattern, so every
    page shows page 1's logo; the even header the rules make leaves pages 2 and 4 no footer at
    all."""
    tokens_per_run(monkeypatch, 5)
    seen = _capture_output(monkeypatch)
    pages = [
        edge_page(
            k,
            header=[] if k in (1, 3) else [_TITLE, _CONFIDENTIAL],
            body=([_TITLE] if k in (1, 3) else []) + [(_WORDS[k], _MID_TOP)],
            footer_image_top=_FOOT_LOGO_TOP,
        )
        for k in range(4)
    ]
    rasters = [_small_raster(_logo_ink(k, _FOOT_LOGO_TOP)) for k in (0, 1, 1, 0)]
    off, *_ = _run(monkeypatch, pages, rasters=rasters)
    on, *_ = _run(monkeypatch, pages, rasters=rasters, **_RULES_ON)

    assert _ast_stories(seen[-1][1], "footers") == [("default", [], 1)]
    assert on.envelope.ast.ast_hash == off.envelope.ast.ast_hash
    assert on.story_repetition_counts[_SFR + _LOST] == 1


def _unjoined(page, k: int):
    """`page` with margins of its own, so its section joins no other."""
    hypothesis, boxes = page
    section = hypothesis.sections[0]
    section = dataclasses.replace(
        section, typed={**section.typed, "/margins/left_mpt": 72_000 + 9_000 * (k + 1)}
    )
    return dataclasses.replace(hypothesis, sections=(section,)), boxes


def test_process_model_pages_footer_inherited_from_the_previous_section_is_no_loss(
    monkeypatch,
) -> None:
    """The rules give page 2 the footer "Confidential.", which makes the document's first even
    story. Page 4, an even page in a section of its own, then draws the even footer it inherits
    from that section, not its own default one: the same words, so nothing is lost."""
    tokens_per_run(monkeypatch, 5)
    seen = _capture_output(monkeypatch)
    colophon, confidential = ("Shared colophon.", _FOOT_TOP), ("Confidential.", _FOOT_TOP)
    pages = [
        edge_page(0, body=[(_WORDS[0], _MID_TOP)], footer=[colophon]),
        edge_page(1, body=[(_WORDS[1], _MID_TOP), confidential]),
        edge_page(2, body=[(_WORDS[2], _MID_TOP)], footer=[colophon]),
        _unjoined(edge_page(3, body=[(_WORDS[3], _MID_TOP)], footer=[confidential]), 3),
    ]
    row, calls, *_ = _run(monkeypatch, pages, **_RULES_ON)

    assert calls == 1
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert [kind for kind, _, _ in _ast_stories(seen[-1][1], "footers")] == [
        "default", "even", "default",
    ]
    assert not any(_LOST in k for k in row.story_repetition_counts)


def test_story_content_markers_survive_normalise_and_every_leaf_but_a_tab_has_one() -> None:
    """No list of types: a leaf nobody knows is content too."""
    def leaf(node_type, **typed):
        return PageNode(f"x-{node_type}", node_type, (), None, typed)

    kinds = ["line_break", "page_break", "column_break", "note_ref", "something_new"]
    paragraph = PageNode("p", "paragraph", (
        PageNode("r", "run", (), "Page 7 ", {}), leaf("tab"),
        leaf("field", **{"/field_type": "num_pages"}), *[leaf(k) for k in kinds],
        leaf("inline_image"),
    ), None, {})
    header = PageNode("h", "header", (
        paragraph, PageNode("e", "paragraph", (), None, {}), leaf("something_outside"),
    ), None, {})

    (first, second) = run.sl._texts([header]).elements()

    marks = ["field:num_pages", *kinds]
    assert first == "Page7" + "".join(f"\x00{mark}\x00" for mark in marks)
    assert second == "\x00something_outside\x00"
    assert run.sl._shapes(Counter([first])) == Counter([first.replace("7", "#")])


def _letterhead_pages():
    """Off: four different header sequences the assembler cannot resolve. The rules make pages 2
    to 4 alike."""
    pages = [
        edge_page(0, header=[("Suite 3 letterhead.", _TITLE_TOP)], body=[(_WORDS[0], _MID_TOP)]),
        edge_page(1, header=[_TITLE, ("Page 2", _NUMBER_TOP)], body=[(_WORDS[1], _MID_TOP)]),
    ]
    pages += [
        edge_page(k, header=[(f"Page {k + 1}", _NUMBER_TOP)],
                  body=[_TITLE, (_WORDS[k], _MID_TOP)])
        for k in (2, 3)
    ]
    return pages


def test_process_model_pages_built_result_is_not_replaced_by_an_unresolved_off_run(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    off, *_ = _run(monkeypatch, _letterhead_pages())
    on, *_ = _run(monkeypatch, _letterhead_pages(), **_RULES_ON)

    assert off.envelope.axes.ast_status == "failed"
    assert on.envelope.axes.ast_status == "strict_valid", on.envelope.ast.failure_report
    assert not any("fallback" in k for k in on.story_repetition_counts)


@pytest.mark.parametrize("guard_raises", [False, True], ids=["loss", "guard-raises"])
def test_process_model_pages_built_result_is_not_replaced_by_an_off_run_that_fails(
    monkeypatch, guard_raises: bool,
) -> None:
    tokens_per_run(monkeypatch, 5)
    if guard_raises:
        def broken(document, sources):
            raise ValueError("copper meadow")

        monkeypatch.setattr(run.sl, "unshown", broken)
    calls = fail_builds(monkeypatch, calls_to_fail={2})  # the run without the rules
    row, *_ = _run(monkeypatch, _numbered_pages(2), **_RULES_ON)

    assert len(calls) == 2
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert row.story_repetition_counts[_SFR + "story_extended_header"] == 1
    assert not any("fallback" in k for k in row.story_repetition_counts)


def test_process_model_pages_built_result_is_kept_when_other_rescue_would_not_build(
    monkeypatch,
) -> None:
    """With the rules no rescue fires and the build succeeds; without them the snapped and the
    unsnapped build both fail."""
    tokens_per_run(monkeypatch, 5)
    monkeypatch.setattr(run.sgs, "apply", lambda pages: (
        list(pages), Counter({run.sgs.COUNT_PREFIX + "applied": 1})
    ))
    calls = fail_builds(monkeypatch, calls_to_fail={2, 3})
    row, *_ = _run(monkeypatch, _numbered_pages(2), section_geometry_snap=True, **_RULES_ON)

    assert len(calls) == 3
    assert row.envelope.axes.ast_status == "strict_valid", row.envelope.ast.failure_report
    assert not any("fallback" in k for k in row.story_repetition_counts)


def _logo_pages():
    """Different logos in the headers of pages 0 and 1; the title is in the body on page 1."""
    pages = [
        edge_page(0, header=[_TITLE], body=[(_WORDS[0], _MID_TOP)], header_image_top=_LOGO_TOP),
        edge_page(1, body=[_TITLE, (_WORDS[1], _MID_TOP)], header_image_top=_LOGO_TOP),
    ]
    rasters = [_small_raster(_logo_ink(k, _LOGO_TOP)) for k in range(2)]
    return pages, rasters


def test_process_model_pages_move_beside_two_different_logos_keeps_both(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 5)
    seen = _capture_output(monkeypatch)
    pages, rasters = _logo_pages()
    on, *_ = _run(monkeypatch, pages, rasters=rasters, **_RULES_ON)

    assert sum(n for _, _, n in _ast_stories(seen[-1][1], "headers")) == 2
    assert on.story_repetition_counts[_SFR + "story_extended_header"] == 1
    assert not any(_LOST in k for k in on.story_repetition_counts)


def test_process_model_pages_same_logo_on_every_page_is_no_loss(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 5)
    pages, _ = _logo_pages()
    rasters = [_small_raster(_logo_ink(0, _LOGO_TOP))] * 2
    row, calls, *_ = _run(monkeypatch, pages, rasters=rasters, **_RULES_ON)

    assert calls == 1
    assert row.story_repetition_counts[_SFR + "story_extended_header"] == 1
    assert not any(_LOST in k for k in row.story_repetition_counts)


def test_process_model_pages_move_without_loss_makes_no_extra_build(monkeypatch) -> None:
    tokens_per_run(monkeypatch, 5)
    pages = [
        edge_page(0, header=[_TITLE], body=[(_WORDS[0], _MID_TOP)]),
        edge_page(1, body=[_TITLE, (_WORDS[1], _MID_TOP)]),
    ]
    row, calls, *_ = _run(monkeypatch, pages, **_RULES_ON)

    assert calls == 1
    assert row.story_repetition_counts[_SFR + "story_created_header"] == 1
    assert not any(_LOST in k for k in row.story_repetition_counts)


def _already_losing_pages():
    """Off: both headers are equal but for the number, so page 1 shows "Page 1". The rules move
    the footer line of page 1 out of its body, which hides nothing further."""
    foot = ("Shared colophon.", _FOOT_TOP)
    return [
        edge_page(0, header=[("Page 1", _NUMBER_TOP)], body=[(_WORDS[0], _MID_TOP)],
                  footer=[foot]),
        edge_page(1, header=[("Page 2", _NUMBER_TOP)], body=[(_WORDS[1], _MID_TOP), foot]),
    ]


def test_process_model_pages_loss_that_happens_without_the_rules_too_keeps_the_rules_result(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    seen = _capture_output(monkeypatch)
    off, *_ = _run(monkeypatch, _already_losing_pages())
    row, calls, *_ = _run(monkeypatch, _already_losing_pages(), **_RULES_ON)

    assert calls == 2  # the rules' build and the run without them
    assert row.envelope.ast.ast_hash != off.envelope.ast.ast_hash
    assert _ast_stories(seen[-1][1], "footers") == [("default", ["Shared colophon."], 0)]
    assert not any(_LOST in k for k in row.story_repetition_counts)


def test_process_model_pages_guard_without_an_off_document_keeps_the_rules_result(
    monkeypatch,
) -> None:
    """A run without the rules that raises in the assembler shows nothing at all."""
    tokens_per_run(monkeypatch, 5)
    real = run.assemble
    calls: list[int] = []

    def second_call_violates(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise run.AssemblyInvariantViolation("text", "invented")
        return real(*args, **kwargs)

    monkeypatch.setattr(run, "assemble", second_call_violates)
    row, builds, *_ = _run(monkeypatch, _already_losing_pages(), **_RULES_ON)

    assert len(calls) == 2 and builds == 1
    assert row.page_outcome == "terminated" and row.envelope.axes.ast_status == "strict_valid"
    assert not any(_LOST in k for k in row.story_repetition_counts)


@pytest.mark.parametrize("error", [KeyError, ValueError, TypeError, AttributeError])
def test_process_model_pages_guard_that_raises_returns_the_off_row_and_logs_only_the_type(
    monkeypatch, caplog: pytest.LogCaptureFixture, error: type[Exception],
) -> None:
    tokens_per_run(monkeypatch, 5)
    pages = lambda: [  # noqa: E731
        edge_page(0, header=[_TITLE], body=[(_WORDS[0], _MID_TOP)]),
        edge_page(1, body=[_TITLE, (_WORDS[1], _MID_TOP)]),
    ]
    off, *_ = _run(monkeypatch, pages())

    def broken(*args, **kwargs):
        raise error("copper meadow")

    monkeypatch.setattr(run.sl, "unshown", broken)
    with caplog.at_level("WARNING", logger=run.__name__):
        row, calls, *_ = _run(monkeypatch, pages(), **_RULES_ON)

    assert calls == 2
    assert row.envelope.ast.ast_hash == off.envelope.ast.ast_hash
    assert row.story_repetition_counts[_SFR + _LOST] == 1
    (record,) = [r for r in caplog.records if r.name == run.__name__]
    assert error.__name__ in record.getMessage()
    assert "copper" not in record.getMessage() and record.exc_info is None


def test_process_model_pages_guard_that_raises_on_the_off_run_returns_the_off_row(
    monkeypatch,
) -> None:
    tokens_per_run(monkeypatch, 5)
    off, *_ = _run(monkeypatch, _already_losing_pages())
    real = run.sl.unshown
    measured: list[int] = []

    def second_call_raises(document, sources):
        measured.append(1)
        if len(measured) == 2:
            raise ValueError("copper meadow")
        return real(document, sources)

    monkeypatch.setattr(run.sl, "unshown", second_call_raises)
    row, calls, *_ = _run(monkeypatch, _already_losing_pages(), **_RULES_ON)

    assert calls == 2 and len(measured) == 2
    assert row.envelope.ast.ast_hash == off.envelope.ast.ast_hash
    assert row.story_repetition_counts[_SFR + _LOST] == 1


def test_process_model_pages_loss_after_both_rescues_builds_six_times_and_no_more(
    monkeypatch,
) -> None:
    """Story and snap rescue fire with the rules and without them, then the guard finds a loss:
    it reuses the run without the rules."""
    run_pages = _both_rescues_run(monkeypatch)
    calls = fail_builds(monkeypatch, calls_to_fail={1, 2, 4, 5})
    measured: list[int] = []

    def lost_with_the_rules(document, sources):
        measured.append(1)
        lost = run.sl.Unshown(Counter({"7": 1}), Counter(), frozenset(), 0)
        return {0: lost} if len(measured) == 1 else {}

    monkeypatch.setattr(run.sl, "unshown", lost_with_the_rules)
    row, *_ = run_pages()

    assert len(calls) == 6 and len(measured) == 2
    assert row.story_repetition_counts[_SFR + _LOST] == 1
    assert row.layout_expert_counts["layout_expert:story_fallback"] == 1
    assert row.section_geometry_snap_counts[
        run.sgs.COUNT_PREFIX + "fallback_strict_failed"
    ] == 1


def test_process_model_pages_story_rules_off_never_calls_the_guard(monkeypatch) -> None:
    called: list[int] = []
    monkeypatch.setattr(run.sl, "unshown", lambda *a: called.append(1))
    row, calls, *_ = _run(monkeypatch, _numbered_pages(3))

    assert called == [] and calls == 1
    assert row.oversized_story_counts is None and row.story_repetition_counts is None


def test_fallback_counter_names_are_defined_once() -> None:
    assert (
        sb.FALLBACK_STRICT_FAILED, sb.FALLBACK_ASSEMBLY_INVARIANT, sb.FALLBACK_OTHER_RESCUE,
        sb.FALLBACK_CONTENT_LOST,
    ) == (
        "fallback_strict_failed", "fallback_assembly_invariant", "fallback_other_rescue",
        "fallback_content_lost",
    )
    for module in (osb, sfr):
        assert not [name for name in vars(module) if name.startswith("FALLBACK_")]


# --- invented documents: titles, page numbers and logos in random places -------------------


@cache
def _small_raster(*inks) -> bytes:
    """A 400 x 600 px page at 300 DPI with a dark rectangle at every ppm box."""
    image = Image.new("RGB", (400, 600), "white")
    for x0, y0, x1, y1 in inks:
        ImageDraw.Draw(image).rectangle(
            (x0 * 400 // 1_000_000, y0 * 600 // 1_000_000,
             x1 * 400 // 1_000_000, y1 * 600 // 1_000_000),
            fill=tl.INK,
        )
    buffer = io.BytesIO()
    image.save(buffer, "PNG", dpi=(300, 300))
    return buffer.getvalue()


def _logo_ink(kind: int, top: int) -> tuple[int, int, int, int]:
    """Logo `kind` inks its own third of the box every logo at `top` shares."""
    left = tl.X0 + kind * 200_000
    return (left, top, left + 150_000, box(top)[3])


def _invented_document(rng: random.Random):
    """(pages, rasters, logos) of 1 to 4 pages that mostly follow one layout; in some documents
    the pages' margins differ, so their sections do not join. `logos`: (page, parser id) ->
    (logo kind, its top)."""
    count = rng.choice([1, 2, 3, 3, 4, 4])
    # a header or footer that holds a number and something else is what a move can complete
    places = {
        "title": rng.choice(["header", "header", "body", None]),
        "note": rng.choice(["header", "header", "footer", None, None]),
        "number": rng.choice(["header", "footer", "footer", "footer", "low", None]),
        "logo": rng.choice(["header", "footer", "body", None, None]),
        "colophon": rng.choice(["footer", "low", None]),
    }
    alternatives = {
        "title": ["header", "body", "body", None],
        "note": ["header", "footer", None],
        "number": ["header", "footer", "high", "low", None],
        "logo": ["header", "footer", "body", None],
        "colophon": ["footer", "low", None],
    }
    unjoined = rng.random() < 0.3
    by_field = rng.random() < 0.4  # a document numbers its pages one way
    if by_field:  # mostly as real ones do it: the field alone in the footer, a title at the top
        places.update(number="footer", colophon=None, title="header", note="header")
    main_logo = rng.randrange(3)
    pages, rasters, logos = [], [], {}
    for k in range(count):
        here = {
            name: rng.choice(alternatives[name]) if rng.random() < 0.3 else place
            for name, place in places.items()
        }
        if by_field and here["title"] == "body" and rng.random() < 0.7:
            here["note"] = None  # a page whose only header line the model left in the body
        header, body, footer = [], [(_WORDS[k], _MID_TOP)], []
        if here["title"]:
            (header if here["title"] == "header" else body).append(_TITLE)
        if here["note"]:
            top = _NUMBER_TOP if here["note"] == "header" else _COLOPHON_TOP
            (header if here["note"] == "header" else footer).append(("Confidential.", top))
        number = f"Page {k + 1}" if rng.random() < 0.8 else "Page 7"
        if by_field and rng.random() < 0.9:
            number = PAGE_FIELD
        if here["number"] == "header":
            header.append((number, _NUMBER_TOP + 50_000))
        elif here["number"] == "high":
            body.append((number, _NUMBER_TOP + 50_000))
        elif here["number"]:
            (footer if here["number"] == "footer" else body).append((number, _FOOT_TOP))
        if here["colophon"]:
            (footer if here["colophon"] == "footer" else body).append(
                ("Shared colophon.", _COLOPHON_TOP)
            )
        image: dict[str, int] = {}
        inks: tuple = ()
        if here["logo"]:
            top = _FOOT_LOGO_TOP if here["logo"] == "footer" else _LOGO_TOP
            image[f"{here['logo']}_image_top"] = top
            kind = rng.randrange(3) if rng.random() < 0.3 else main_logo
            inks = (_logo_ink(kind, top),)
        page = edge_page(k, header=header, body=body, footer=footer, **image)
        hypothesis, boxes = _unjoined(page, k) if unjoined and rng.random() < 0.6 else page
        if here["logo"]:
            (image_id,) = [
                n.local_id for s in hypothesis.sections for n in tl._walk(s)
                if n.node_type == "inline_image"
            ]
            logos[(k, image_id)] = (kind, top)
        pages.append((hypothesis, boxes))
        rasters.append(_small_raster(*inks))
    return pages, rasters, logos


def _walk_assembled(node):
    yield node
    for child in node.children:
        yield from _walk_assembled(child)


def _text(paragraph) -> str:
    """What an input or assembled paragraph holds, pictures and tabs aside: the run text without
    white space and every other leaf by name, a field also by its kind."""
    out = []
    for node in _walk_assembled(paragraph):
        if node is paragraph or node.node_type in ("tab", "inline_image", "floating_image"):
            continue
        if node.node_type == "run":
            out.append("".join((node.text or "").split()))
        elif not node.children:
            kind = node.typed.get("/field_type", "")
            out.append(f"<{node.node_type} {kind}>")
    return "".join(out)


def _pictures(root) -> int:
    return sum(n.node_type == "inline_image" for n in _walk_assembled(root))


def _word_reading(document):
    """(page, the header and footer stories Word draws there) for every page of every section.
    The renderer's rules, written here a second time: a section has `w:titlePg` when either side
    has a `first` story, the document has `w:evenAndOddHeaders` when any story is `even`, and a
    section that declares no story of a kind has the previous section's."""
    declared = {
        (story_set.section_id, story_set.story_type): {s.kind: s for s in story_set.stories}
        for story_set in document.story_sets
    }
    even_and_odd = any("even" in kinds for kinds in declared.values())
    in_force: dict = {}  # (side, kind) -> story, carried from section to section
    for section in document.sections:
        title_page = False
        for side in ("header", "footer"):
            for kind, story in declared[(section.assembled_id, side)].items():
                in_force[(side, kind)] = story
                title_page = title_page or kind == "first"
        pages = sorted({page for page, _ in section.sources})
        for page in pages:
            if title_page and page == pages[0]:
                kind = "first"
            elif even_and_odd and (page + 1) % 2 == 0:
                kind = "even"
            else:
                kind = "default"
            yield page, [
                in_force[(side, kind)] for side in ("header", "footer") if (side, kind) in in_force
            ]


def _assert_rendered(document, result) -> None:
    """The AST the renderer gets declares the kinds `_word_reading` read."""
    for section, built in zip(document.sections, result.ast["sections"], strict=True):
        for story_set in document.story_sets:
            if story_set.section_id == section.assembled_id:
                kinds = [s["kind"] for s in built.get(f"{story_set.story_type}s", [])]
                assert kinds == [s.kind for s in story_set.stories]


def _lost_per_page(pages, logos, document) -> list[tuple[Counter, Counter, set, Counter]]:
    """Per page, what the page held that Word does not show on it: the paragraphs, the same with
    digit runs as `#`, the logos and the number of pictures. A body paragraph is shown where its
    page is."""
    inputs = [
        {n.local_id: n for s in hypothesis.sections for n in tl._walk(s)}
        for hypothesis, _ in pages
    ]
    shown = [Counter() for _ in pages]
    shown_logos: list[set] = [set() for _ in pages]
    pictures = [0 for _ in pages]
    for root in document.sections:
        for node in _walk_assembled(root):
            for page, ref in node.sources:
                if node.node_type == "paragraph":
                    shown[page][_text(inputs[page][ref])] += 1
                if (page, ref) in logos:
                    shown_logos[page].add(logos[(page, ref)])
                    pictures[page] += 1
    for page, stories in _word_reading(document):
        pictures[page] += sum(_pictures(r) for story in stories for r in story.nodes)
        for node in (n for story in stories for r in story.nodes for n in _walk_assembled(r)):
            if node.node_type == "paragraph":
                shown[page][_text(node)] += 1
            shown_logos[page].update(logos[ref] for ref in node.sources if ref in logos)

    def shapes(texts: Counter) -> Counter:
        out: Counter = Counter()
        for text, count in texts.items():
            out[re.sub(r"[0-9]+", "#", text)] += count
        return out

    lost = []
    for page, by_id in enumerate(inputs):
        held = Counter(_text(n) for n in by_id.values() if n.node_type == "paragraph")
        del held[""]  # an empty paragraph, or one that only holds a picture
        held_logos = {logo for ref, logo in logos.items() if ref[0] == page}
        held_pictures = sum(ref[0] == page for ref in logos)
        lost.append((
            held - shown[page], shapes(held) - shapes(shown[page]), held_logos - shown_logos[page],
            Counter(pictures=held_pictures) - Counter(pictures=pictures[page]),
        ))
    return lost


def test_process_model_pages_invented_documents_never_lose_more_with_the_rules_on(
    monkeypatch,
) -> None:
    rng = random.Random(20261222)
    worse: list[int] = []
    moved: Counter = Counter()  # documents whose rules moved something and stayed, per rule
    fell_back = unbuilt_off = unjoined = field_footers = picture_footers = 0
    for trial in range(500):
        # every third document has stories big enough for the first rule to move them
        pages, rasters, logos = _invented_document(rng)
        with monkeypatch.context() as patched:  # `_le_multi` wraps the builder on every call
            tokens_per_run(patched, 200 if trial % 3 == 0 else 5)
            seen = _capture_output(patched)
            off_row, *_ = _run(patched, pages, rasters=rasters)
            off_document = seen[-1][0]
            row, *_ = _run(patched, pages, rasters=rasters, **_RULES_ON)
            on_document, on_result = seen[-1]
        unjoined += len(off_document.sections) > 1
        footers = [
            n for hypothesis, _ in pages for s in hypothesis.sections for n in s.children
            if n.node_type == "footer"
        ]
        field_footers += any(_text(p).startswith("<field") for f in footers for p in f.children)
        picture_footers += any(not _text(p) and _pictures(p) for f in footers for p in f.children)
        if on_result.status == "built":
            _assert_rendered(on_document, on_result)
        if off_row.envelope.axes.ast_status != "strict_valid":
            unbuilt_off += 1  # nothing to compare with: a result that built stays
            continue
        assert row.envelope.axes.ast_status == "strict_valid", trial
        off = _lost_per_page(pages, logos, off_document)
        on = _lost_per_page(pages, logos, on_document)
        if any(
            a - b
            for page_on, page_off in zip(on, off, strict=True)
            for a, b in zip(page_on, page_off, strict=True)
        ):
            worse.append(trial)
        counts = (row.oversized_story_counts, row.story_repetition_counts)
        if any(prefix + _LOST in c for prefix, c in zip((_OSB, _SFR), counts, strict=True)):
            fell_back += 1
        else:
            moved.update(run._rules_that_moved(*counts))

    assert worse == [], f"{len(worse)} documents lose more with the rules on"
    # the documents do reach both ends of the guard, with either rule, joined or not
    assert fell_back >= 20 and moved[sfr.POLICY_ID] >= 80 and moved[osb.POLICY_ID] >= 10
    assert unjoined >= 50 and unbuilt_off < 150  # most documents can be compared
    assert field_footers >= 50 and picture_footers >= 30
