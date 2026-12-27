"""Tests for `unflatten.assembly.stories` (assembler design §5.8, task T3).

Every document is assembled from literal pages by the real `assemble`, so
the story derivation sees exactly the lifted per-page stories. Expected
story sets are hand-derived from the page sequence -- one line per
(section, story type): pages, pattern, derived stories as
`kind=p<source page>'<text>'`, misrepresented pages, issue.
"""

from __future__ import annotations

from collections.abc import Sequence

from tests.assembly.test_assemble import PROFILE, N, P, R, S, page
from unflatten.assembly import assemble as asm
from unflatten.assembly import hypothesis as hy
from unflatten.assembly import policy as pol
from unflatten.assembly import stories as st

LANDSCAPE = {"width": 3508, "height": 2480}


def story(story_type: str, text: str | None, kind: str | None = None) -> tuple[N, ...]:
    if text is None:
        return ()
    return (N(story_type, (P(R(text)),), typed={"/kind": kind} if kind else {}),)


def document(
    headers: Sequence[str | None],
    footers: Sequence[str | None] | None = None,
    *,
    kinds: Sequence[str | None] | None = None,
    landscape_first: bool = False,
) -> asm.AssembledDocumentHypothesis:
    """One portrait section over `len(headers)` pages; with
    `landscape_first`, page 0 is a landscape section of its own without
    stories and the portrait pages start at ordinal 1 (physical page 2)."""
    footers = footers or [None] * len(headers)
    kinds = kinds or [None] * len(headers)
    pages: list[hy.PageHypothesis] = []
    if landscape_first:
        pages.append(page(0, S(P(R("cover"))), **LANDSCAPE))
    start = len(pages)
    for i, (head, foot, kind) in enumerate(zip(headers, footers, kinds, strict=True)):
        stories = story("header", head, kind) + story("footer", foot)
        pages.append(page(start + i, S(*stories, P(R(f"b{i}")))))
    return asm.assemble(pages, pol.POLICY_B0, profile=PROFILE)


def _text(nodes: Sequence[asm.AssembledNode]) -> str:
    return "".join((item.text or "") + _text(item.children) for item in nodes)


def sets(doc: asm.AssembledDocumentHypothesis) -> list[str]:
    lines = []
    for s in doc.story_sets:
        derived = " ".join(f"{d.kind}=p{d.source_page}{_text(d.nodes)!r}" for d in s.stories)
        issue = f" {s.issue}" if s.issue else ""
        lines.append(
            f"{s.section_id} {s.story_type} pages={list(s.pages)} {s.pattern} [{derived}] "
            f"misrepresented={list(s.misrepresented_pages)}{issue}"
        )
    return lines


def headers_only(doc: asm.AssembledDocumentHypothesis) -> list[str]:
    return [line for line in sets(doc) if " header " in line]


# ---------------------------------------------------------------------------
# The four kind patterns and the irregular sequence
# ---------------------------------------------------------------------------


def test_derive_story_sets_all_equal_gives_one_default() -> None:
    doc = document(["Head", "Head", "Head"])

    assert sets(doc) == [
        "a0 header pages=[0, 1, 2] all_equal [default=p0'Head'] misrepresented=[]",
        "a0 footer pages=[0, 1, 2] all_equal [] misrepresented=[]",
    ]


def test_derive_story_sets_first_different_gives_first_and_default() -> None:
    doc = document(["Title", "Head", "Head"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2] first_different [default=p1'Head' first=p0'Title'] "
        "misrepresented=[]",
    ]


def test_derive_story_sets_odd_even_gives_default_and_even() -> None:
    doc = document(["Odd", "Even", "Odd", "Even"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2, 3] odd_even [default=p0'Odd' even=p1'Even'] misrepresented=[]",
    ]


def test_derive_story_sets_even_and_first_gives_three_stories() -> None:
    doc = document(["Title", "Even", "Odd", "Even", "Odd"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2, 3, 4] even_first "
        "[default=p2'Odd' first=p0'Title' even=p1'Even'] misrepresented=[]",
    ]


def test_derive_story_sets_irregular_is_unresolved_and_lists_misrepresented_pages() -> None:
    doc = document(["A", "B", "B", "A", "C"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2, 3, 4] unresolved [default=p0'A'] "
        "misrepresented=[1, 2, 4] STORY_UNRESOLVED",
    ]


def test_derive_story_sets_parity_is_the_physical_page_number() -> None:
    # The portrait section starts on physical page 2 (ordinal 1): its
    # first page is EVEN, so 'Even' is the even story, not the default.
    doc = document(["Even", "Odd", "Even", "Odd"], landscape_first=True)

    assert headers_only(doc) == [
        "a0 header pages=[0] all_equal [] misrepresented=[]",
        "a3 header pages=[1, 2, 3, 4] odd_even [default=p2'Odd' even=p1'Even'] misrepresented=[]",
    ]


def test_resolve_page_even_first_follows_word_kind_order() -> None:
    (header, _footer) = document(["Title", "Even", "Odd", "Even", "Odd"]).story_sets

    resolved = [st.resolve_page(header, ordinal) for ordinal in range(5)]

    assert [(d.kind, d.source_page) if d else None for d in resolved] == [
        ("first", 0),
        ("even", 1),
        ("default", 2),
        ("even", 1),
        ("default", 2),
    ]


# ---------------------------------------------------------------------------
# Absent stories (∅)
# ---------------------------------------------------------------------------


def test_derive_story_sets_all_absent_gives_no_story() -> None:
    doc = document([None, None])

    assert headers_only(doc) == ["a0 header pages=[0, 1] all_equal [] misrepresented=[]"]


def test_derive_story_sets_absent_first_page_gives_no_first_story() -> None:
    # ∅ never becomes an empty story; with no `first` story Word shows the
    # default on page 0, which the sequence did not show.
    doc = document([None, "Head", "Head"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2] first_different [default=p1'Head'] misrepresented=[0]",
    ]


def test_derive_story_sets_absent_odd_pages_give_only_an_even_story() -> None:
    doc = document([None, "Even", None, "Even"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2, 3] odd_even [even=p1'Even'] misrepresented=[]",
    ]


def test_derive_story_sets_absent_even_pages_misrepresent_them() -> None:
    doc = document(["Odd", None, "Odd", None])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2, 3] odd_even [default=p0'Odd'] misrepresented=[1, 3]",
    ]


def test_resolve_page_absent_story_resolves_to_none() -> None:
    (header, _footer) = document([None, "Even", None, "Even"]).story_sets

    assert st.resolve_page(header, 0) is None
    assert st.resolve_page(header, 2) is None


# ---------------------------------------------------------------------------
# Footers independent; one set per section and story type
# ---------------------------------------------------------------------------


def test_derive_story_sets_footers_are_derived_independently() -> None:
    doc = document(["Title", "Head", "Head"], ["Foot", "Foot", "Foot"])

    assert sets(doc) == [
        "a0 header pages=[0, 1, 2] first_different [default=p1'Head' first=p0'Title'] "
        "misrepresented=[]",
        "a0 footer pages=[0, 1, 2] all_equal [default=p0'Foot'] misrepresented=[]",
    ]


def test_derive_story_sets_one_set_per_section() -> None:
    pages = [
        page(0, S(*story("header", "Head"), P(R("a")))),
        page(1, S(*story("header", "Head"), P(R("b")))),
        page(2, S(*story("header", "Other"), P(R("c"))), **LANDSCAPE),
    ]
    doc = asm.assemble(pages, pol.POLICY_B0, profile=PROFILE)

    assert headers_only(doc) == [
        "a0 header pages=[0, 1] all_equal [default=p0'Head'] misrepresented=[]",
        "a5 header pages=[2] all_equal [default=p2'Other'] misrepresented=[]",
    ]


def test_derive_story_sets_references_the_lifted_story_nodes() -> None:
    doc = document(["Title", "Head", "Head"])
    (header, _footer) = doc.story_sets
    lifted = {s.page_ordinal: s.node for s in doc.stories}

    assert [d.nodes for d in header.stories] == [(lifted[1],), (lifted[0],)]


# ---------------------------------------------------------------------------
# The predicted /kind is never read
# ---------------------------------------------------------------------------


def test_derive_story_sets_ignores_predicted_kind() -> None:
    doc = document(["Head", "Head", "Head"], kinds=["first", "even", "default"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2] all_equal [default=p0'Head'] misrepresented=[]",
    ]


def test_derive_story_sets_predicted_kind_does_not_create_a_first_story() -> None:
    doc = document(["Title", "Head", "Head"], kinds=["default", "first", "first"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2] first_different [default=p1'Head' first=p0'Title'] "
        "misrepresented=[]",
    ]


def test_derive_story_sets_counts_predicted_kind_agreement() -> None:
    # Derived: all pages resolve to `default`; only page 2 predicted it.
    doc = document(["Head", "Head", "Head"], kinds=["first", None, "default"])
    (header, footer) = doc.story_sets

    assert (header.kind_predicted_known, header.kind_predicted_agrees) == (2, 1)
    assert (footer.kind_predicted_known, footer.kind_predicted_agrees) == (0, 0)


# ---------------------------------------------------------------------------
# Digit runs: normalized for comparison only, and counted
# ---------------------------------------------------------------------------


def test_derive_story_sets_spelled_page_numbers_compare_equal() -> None:
    doc = document(["Page 1 of 3", "Page 2 of 3", "Page 3 of 3"])
    (header, footer) = doc.story_sets

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2] all_equal [default=p0'Page 1 of 3'] misrepresented=[]",
    ]
    assert header.story_digit_runs_normalized == 6
    assert footer.story_digit_runs_normalized == 0


def test_derive_story_sets_digit_normalization_never_rewrites_content() -> None:
    doc = document(["Page 1", "Page 2"])
    (header, _footer) = doc.story_sets

    (default,) = header.stories
    assert _text(default.nodes) == "Page 1"
    assert [_text([s.node]) for s in doc.stories] == ["Page 1", "Page 2"]


def test_derive_story_sets_different_words_around_digits_still_differ() -> None:
    doc = document(["Page 1", "Seite 2", "Seite 3"])

    assert headers_only(doc) == [
        "a0 header pages=[0, 1, 2] first_different [default=p1'Seite 2' first=p0'Page 1'] "
        "misrepresented=[]",
    ]
    assert doc.story_sets[0].story_digit_runs_normalized == 3
