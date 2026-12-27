"""`builder_chain.oversized_story_to_body` (`oversized-story-to-body.v0`). Trees are built by hand
from invented words; token counts are given per run, so each threshold is hit exactly."""

from __future__ import annotations

import hashlib
from collections import Counter
from types import MappingProxyType

import pytest

from unflatten.assembly import hypothesis as hy
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import oversized_story_to_body as osb
from unflatten.eval.builder_chain import story_blocks as sb

_POLICY_RECORD_SHA256 = "b39ba8854f7d6a861f6b5f9578fee751940af90b616682bfebae37af4322a8b8"

PAGE_INPUT = hy.PageInput(page_ordinal=0, width_px=2480, height_px=3508)
TOP = (100_000, 50_000, 300_000, 70_000)
BOTTOM = (100_000, 900_000, 300_000, 920_000)
BREAK_BEFORE = "/layout/pagination/page_break_before"


class _Tokenizer:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))


def _node(local_id, node_type, *children, text=None, typed=None):
    return hy.PageNode(
        local_id, node_type, tuple(children), text, MappingProxyType(dict(typed or {}))
    )


class _Page:
    """Collects the run token counts and boxes of the paragraphs it builds."""

    def __init__(self) -> None:
        self.tokens: dict[str, int] = {}
        self.boxes: dict[str, tuple[int, int, int, int]] = {}
        self.hypothesis = None

    def p(self, local_id, tokens, *, text=None, box=None, typed=None, extra=()):
        run = _node(f"{local_id}.r", "run", text=text or f"word {local_id}")
        self.tokens[run.local_id] = tokens
        if box is not None:
            self.boxes[local_id] = box
        return _node(local_id, "paragraph", run, *extra, typed=typed)

    def of(self, *sections):
        built = tuple(_node(f"s{i}", "section", *c) for i, c in enumerate(sections))
        self.hypothesis = hy.PageHypothesis(input=PAGE_INPUT, sections=built, notes=())
        return self

    @property
    def source(self):
        return sb.PageSource(self.boxes, self.tokens)


def _header(*children, local_id="h"):
    return _node(local_id, "header", *children, typed={"/kind": "default"})


def _footer(*children, local_id="f"):
    return _node(local_id, "footer", *children, typed={"/kind": "default"})


def _apply(*pages, sources=None):
    return osb.apply(
        [p.hypothesis for p in pages],
        [p.source for p in pages] if sources is None else sources,
        tokenizer=_Tokenizer(),
    )


def _counts(**counts):
    return Counter({f"oversized_story:{k}": v for k, v in counts.items()})


def _ids(section):
    return [c.local_id for c in section.children]


def _simple(story, body, *, side="header"):
    page = _Page()
    wrap = _header if side == "header" else _footer
    return page.of([wrap(page.p("a", story)), page.p("b", body)])


# --- thresholds --------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["header", "footer"])
def test_apply_story_of_130_tokens_is_kept(side):
    page = _simple(130, 0, side=side)

    (out,), counts = _apply(page)

    assert out is page.hypothesis
    assert counts == _counts(**{f"kept_small_{side}": 1})


@pytest.mark.parametrize("side", ["header", "footer"])
def test_apply_story_of_131_tokens_is_moved(side):
    page = _simple(131, 10, side=side)

    (out,), counts = _apply(page)

    assert sorted(_ids(out.sections[0])) == ["a", "b"]
    assert counts == _counts(**{
        f"moved_{side}": 1, f"blocks_moved_{side}": 1, f"tokens_moved_{side}": 131,
    })


def test_apply_share_just_under_half_is_kept():
    page = _simple(200, 201)

    (out,), counts = _apply(page)

    assert out is page.hypothesis
    assert counts == _counts(kept_minor_share_header=1)


def test_apply_share_of_exactly_half_is_moved():
    _, counts = _apply(_simple(200, 200))

    assert counts["oversized_story:moved_header"] == 1


def _repeating(first, second):
    """Page 0: a header of `first` + `second` tokens; only the first block is on page 1 too."""
    one, two = _Page(), _Page()
    one.of([_header(one.p("a", first, text="amber lantern", box=TOP),
                    one.p("b", second, text="birch grove",
                          box=(100_000, 200_000, 300_000, 220_000)))])
    two.of([_header(two.p("c", 50, text="amber lantern", box=TOP))])
    return one, two


def test_apply_repeated_share_of_exactly_half_is_kept():
    one, two = _repeating(100, 100)

    (out, other), counts = _apply(one, two)

    assert (out, other) == (one.hypothesis, two.hypothesis)
    assert out is one.hypothesis and other is two.hypothesis
    assert counts == _counts(kept_repeated_header=1, kept_small_header=1)


def test_apply_repeated_share_just_under_half_is_moved():
    one, two = _repeating(99, 101)

    (out, _), counts = _apply(one, two)

    assert _ids(out.sections[0]) == ["a", "b"]
    assert counts["oversized_story:moved_header"] == 1


def test_apply_repeated_ignores_digits():
    one, two = _Page(), _Page()
    one.of([_header(one.p("a", 200, text="Sheet 1 of the amber report", box=TOP))])
    two.of([_header(two.p("c", 200, text="Sheet 2 of the amber report", box=TOP))])

    (out, other), counts = _apply(one, two)

    assert out is one.hypothesis and other is two.hypothesis
    assert counts == _counts(kept_repeated_header=2)


def test_apply_repeated_footer_compares_the_bottom_edge():
    one, two = _Page(), _Page()
    one.of([_footer(one.p("a", 200, text="amber lantern", box=BOTTOM))])
    two.of([_footer(two.p("c", 200, text="amber lantern",
                          box=(100_000, 850_000, 300_000, 920_000)))])

    _, counts = _apply(one, two)

    assert counts == _counts(kept_repeated_footer=2)


def test_apply_header_and_footer_of_one_page_both_move():
    page = _Page()
    page.of([_header(page.p("h1", 200)), _footer(page.p("f1", 200)), page.p("b", 0)])

    (out,), counts = _apply(page)

    assert _ids(out.sections[0]) == ["h1", "b", "f1"]
    assert counts == _counts(
        moved_header=1, blocks_moved_header=1, tokens_moved_header=200,
        moved_footer=1, blocks_moved_footer=1, tokens_moved_footer=200,
    )


def test_apply_minor_share_is_reported_before_repeated():
    one, two = _Page(), _Page()
    one.of([_header(one.p("a", 200, text="amber lantern", box=TOP)), one.p("b", 201)])
    two.of([_header(two.p("c", 50, text="amber lantern", box=TOP))])

    _, counts = _apply(one, two)

    assert counts["oversized_story:kept_minor_share_header"] == 1
    assert counts["oversized_story:kept_repeated_header"] == 0


def test_apply_repeated_is_reported_before_note_ref():
    one, two = _Page(), _Page()
    ref = _node("x", "note_ref")
    one.of([_header(one.p("a", 200, text="amber lantern", box=TOP, extra=(ref,)))])
    two.of([_header(two.p("c", 50, text="amber lantern", box=TOP))])

    _, counts = _apply(one, two)

    assert counts["oversized_story:kept_repeated_header"] == 1
    assert counts["oversized_story:refused_note_ref_header"] == 0


def test_apply_one_page_alone_moves_although_its_blocks_match_each_other():
    page = _Page()
    page.of([
        _header(page.p("a", 100, text="amber", box=TOP), local_id="h0"),
        _header(page.p("b", 100, text="amber", box=TOP), local_id="h1"),
    ])

    _, counts = _apply(page)

    assert counts["oversized_story:moved_header"] == 1


def test_apply_text_in_the_other_kind_of_story_does_not_count_as_repeated():
    one, two = _Page(), _Page()
    one.of([_header(one.p("a", 200, text="amber lantern", box=TOP))])
    two.of([_footer(two.p("c", 50, text="amber lantern", box=TOP))])

    _, counts = _apply(one, two)

    assert counts["oversized_story:moved_header"] == 1


def test_apply_repetition_reads_the_stories_as_the_model_wrote_them():
    one, two = _Page(), _Page()
    one.of([_header(one.p("a", 100, text="amber lantern", box=TOP),
                    one.p("b", 200, text="birch grove",
                          box=(100_000, 200_000, 300_000, 220_000)))])
    two.of([_header(two.p("c", 150, text="amber lantern", box=TOP))])

    (_, other), counts = _apply(one, two)

    assert other is two.hypothesis
    assert counts["oversized_story:moved_header"] == 1
    assert counts["oversized_story:kept_repeated_header"] == 1


# --- placement ---------------------------------------------------------------------------


def test_apply_header_goes_before_the_first_body_block_footer_after_the_last_child():
    page = _Page()
    page.of(
        [page.p("b0", 5)],
        [_header(page.p("h1", 100), page.p("h2", 100)), page.p("b1", 5)],
        [_footer(page.p("f1", 400), page.p("f2", 400)), page.p("b2", 5)],
    )

    (out,), counts = _apply(page)

    # footer: 800 of 1015 tokens; header: 200, under half
    assert counts["oversized_story:kept_minor_share_header"] == 1
    assert [_ids(s) for s in out.sections] == [["b0"], ["h", "b1"], ["b2", "f1", "f2"]]


def test_apply_two_headers_are_judged_together_and_both_move():
    page = _Page()
    page.of(
        [_header(page.p("h1", 70), local_id="h0"), page.p("b0", 5), page.p("b1", 5)],
        [_header(page.p("h2", 70), page.p("h3", 0), local_id="h9"), page.p("b2", 5)],
    )
    before = {n.local_id: n for s in page.hypothesis.sections for c in s.children
              for n in (c, *c.children)}

    (out,), counts = _apply(page)

    assert [_ids(s) for s in out.sections] == [["h1", "h2", "h3", "b0", "b1"], ["b2"]]
    assert all(c is before[c.local_id] for s in out.sections for c in s.children)
    assert counts == _counts(moved_header=1, blocks_moved_header=3, tokens_moved_header=140)


def test_apply_header_without_any_body_block_lands_after_the_kept_footer():
    page = _Page()
    page.of([_header(page.p("h1", 200)), _footer(page.p("f1", 5))])

    (out,), _ = _apply(page)

    assert _ids(out.sections[0]) == ["f", "h1"]


def test_apply_moved_node_keeps_id_text_and_typed_and_counts_page_breaks():
    page = _Page()
    broken = page.p("a", 200, typed={BREAK_BEFORE: True, "/alignment": "left"})
    plain = page.p("c", 0, typed={BREAK_BEFORE: False})
    page.of([_header(broken, plain), page.p("b", 5)])

    (out,), counts = _apply(page)

    assert out.sections[0].children[0] is broken
    assert out.sections[0].children[1] is plain
    assert counts["oversized_story:moved_with_page_break_before"] == 1


# --- refusals and pages that did not parse -----------------------------------------------


def test_apply_story_with_a_note_ref_stays():
    page = _Page()
    ref = _node("x", "note_ref")
    page.of([_header(page.p("a", 200), page.p("c", 0, extra=(ref,))), page.p("b", 5)])

    (out,), counts = _apply(page)

    assert out is page.hypothesis
    assert counts == _counts(refused_note_ref_header=1)


def test_apply_page_without_a_source_is_untouched_and_gives_no_outcome():
    one, two = _simple(200, 5), _Page()
    two.of([_header(two.p("c", 200, text="word a"))])

    (out, other), counts = _apply(one, two, sources=[None, two.source])

    assert out is one.hypothesis
    assert _ids(other.sections[0]) == ["c"]
    assert counts == _counts(moved_header=1, blocks_moved_header=1, tokens_moved_header=200)


def test_apply_one_outcome_per_page_and_side_with_a_story():
    pages = [_Page(), _Page(), _Page()]
    pages[0].of([_header(pages[0].p("a", 200)), _footer(pages[0].p("b", 5))])
    pages[1].of([_header(pages[1].p("c", 5), local_id="h0"),
                 _header(pages[1].p("d", 5), local_id="h1")])
    pages[2].of([pages[2].p("e", 5)])

    _, counts = _apply(*pages)

    outcomes = {k: v for k, v in counts.items() if "blocks_" not in k and "tokens_" not in k}
    assert outcomes == _counts(moved_header=1, kept_small_footer=1, kept_small_header=1)


def test_apply_again_on_the_result_changes_nothing():
    page = _simple(200, 5)
    (out,), _ = _apply(page)

    (again,), counts = osb.apply([out], [page.source], tokenizer=_Tokenizer())

    assert again is out
    assert counts == Counter()


# --- record ------------------------------------------------------------------------------


def test_policy_status_is_ratified():
    assert osb.POLICY_ID == "oversized-story-to-body.v0"
    assert osb.POLICY_STATUS == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    record = osb.policy_record()

    assert record["same_block"] == sb.constants_record()
    assert hashlib.sha256(to_canonical_json(record)).hexdigest() == _POLICY_RECORD_SHA256
