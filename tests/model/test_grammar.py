"""RFC004 §18.4–§18.5 Grammar Controller tests."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from unflatten.ast import semantic_validator as sv
from unflatten.ast.canonicalizer import _NOTE_KEYS, _child_lists, canonicalize
from unflatten.model import events_vocab as ev
from unflatten.model.grammar import (
    GrammarViolation,
    allowed_events,
    fresh,
    step,
)


def run_tokens(tokens, profile="word-core-v0"):
    state = fresh(profile)
    for token in tokens:
        state = step(state, token)
    return state


VISUAL_V1_CORPUS = (
    Path(__file__).resolve().parents[2] / "tests/data/corpus/visual_v1/valid"
)


def _emit_preorder(doc):
    """Token stream in the canonicalizer's preorder — the same walk
    `canonicalizer._preorder` uses for `n1..nN` renumbering."""
    tokens = [ev.OPEN_TOKEN["document"]]
    for section in doc.get("sections", []):
        tokens += _emit_node(section)
    for key in _NOTE_KEYS:
        for note in doc.get(key) or []:
            tokens += _emit_node(note)
    return tokens + [ev.CLOSE_TOKEN["document"], "END_DOCUMENT"]


def _emit_node(node):
    node_type = node["type"]
    if node_type in ev.LEAF_TOKEN:
        return [ev.LEAF_TOKEN[node_type]]
    tokens = [ev.OPEN_TOKEN[node_type]]
    if node_type == "run" and node.get("text"):
        tokens += ["TEXT_BEGIN", "TEXT_END"]
    for key in _child_lists(node):
        for child in node[key]:
            tokens += _emit_node(child)
    return tokens + [ev.CLOSE_TOKEN[node_type]]


_V1_TYPES = (
    "header", "footer", "footnote", "endnote", "floating_image",
    "note_ref", "hyperlink", "field",
)

#: Node types the grammar attaches beyond the §15 matrix, because the AST
#: holds them in their own keys (`section.headers/footers`,
#: `document.footnotes/endnotes`) rather than in `children`.
_STORY_ATTACHMENTS = {
    "section": {"header", "footer"},
    "document": {"footnote", "endnote"},
}

MINIMAL_DOC = [
    "DOCUMENT_OPEN",
    "SECTION_OPEN",
    "PARAGRAPH_OPEN",
    "RUN_OPEN",
    "TEXT_BEGIN",
    "TEXT_END",
    "RUN_CLOSE",
    "PARAGRAPH_CLOSE",
    "SECTION_CLOSE",
    "DOCUMENT_CLOSE",
    "END_DOCUMENT",
]


class TestSyncWithSemanticValidator:
    """Pin the validator tables the grammar imports, so silent edits to
    either side surface here instead of drifting apart."""

    def test_parent_child_matrix_pinned(self):
        assert sv._PARENT_CHILD == {
            "document": {"section"},
            "section": "block",
            "paragraph": "inline",
            "list_item": "block",
            "cell": "block",
            "hyperlink": "hyperlink",
            "list": {"list_item"},
            "table": {"row"},
            "row": {"cell"},
            # word-visual-v1 stories (DEC-003): no V0 token, so the grammar
            # drops them — see test_v1_node_types_have_no_grammar_presence.
            "header": "story_block",
            "footer": "story_block",
            "footnote": "story_block",
            "endnote": "story_block",
            "text_frame": "story_block",
        }

    def test_taxonomies_pinned(self):
        assert sv._BLOCK_TYPES == {
            "paragraph",
            "list",
            "table",
            "text_frame",
            "page_break",
            "column_break",
        }
        assert sv._INLINE_TYPES == {
            "run", "hyperlink", "tab", "line_break", "inline_image",
            "floating_image", "note_ref", "field",
        }
        assert sv._STORY_BLOCK_TYPES == {"paragraph", "list", "table", "text_frame"}

    @pytest.mark.parametrize("profile", ["word-core-v0", "word-visual-v1"])
    def test_grammar_child_types_derive_from_validator_matrix(self, profile):
        from unflatten.model.grammar import child_types

        eligible = ev.node_types(profile)
        table = child_types(profile)
        for parent, rule in sv._PARENT_CHILD.items():
            if parent not in eligible:
                assert parent not in table  # not eligible under this profile
                continue
            if rule == "block":
                expected = set(sv._BLOCK_TYPES)
            elif rule == "story_block":
                expected = set(sv._STORY_BLOCK_TYPES)
            elif rule == "inline":
                expected = set(sv._INLINE_TYPES)
            elif rule == "hyperlink":
                expected = set(sv._HYPERLINK_CHILD_TYPES)
            else:
                expected = set(rule)
            # Stories are not §15 children — they hang off their own AST
            # keys — so the grammar adds exactly them on top of the matrix.
            expected |= _STORY_ATTACHMENTS.get(parent, set())
            assert table[parent] == frozenset(expected & eligible)

    def test_v1_node_types_have_no_v0_grammar_presence(self):
        """RFC004 §18.5: under `word-core-v0` the v1 types are masked out
        of every mask — they now have tokens (DEC-003 §1), so absence from
        the alphabet can no longer carry this."""
        from unflatten.model.grammar import child_types

        table = child_types("word-core-v0")
        for node_type in _V1_TYPES:
            assert node_type not in ev.node_types("word-core-v0")
            assert node_type not in table
            assert all(node_type not in children for children in table.values())

    def test_v1_node_types_are_reachable_under_v1(self):
        from unflatten.model.grammar import child_types

        table = child_types("word-visual-v1")
        reachable = set().union(*table.values())
        for node_type in _V1_TYPES:
            assert node_type in reachable, node_type

    def test_text_frame_is_reachable_only_under_v1_1(self):
        from unflatten.model.grammar import child_types

        assert "text_frame" not in set().union(*child_types("word-visual-v1").values())
        assert "text_frame" in set().union(*child_types("word-visual-v1.1").values())


class TestBasics:
    def test_fresh_rejects_unknown_profile(self):
        with pytest.raises(ValueError):
            fresh("word-extended-v2")

    def test_fresh_accepts_all_profiles(self):
        assert fresh("word-core-v0").profile == "word-core-v0"
        assert fresh("word-visual-v1").profile == "word-visual-v1"
        assert fresh("word-visual-v1.1").profile == "word-visual-v1.1"

    def test_nested_text_frame_is_masked(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "TEXT_FRAME_OPEN"],
            profile="word-visual-v1.1",
        )
        assert "TEXT_FRAME_OPEN" not in allowed_events(state)

    def test_initial_allowed(self):
        assert allowed_events(fresh("word-core-v0")) == frozenset(
            {"DOCUMENT_OPEN", "FRAGMENT_BEGIN"}
        )

    def test_minimal_document_accepted_and_terminal(self):
        state = run_tokens(MINIMAL_DOC)
        assert allowed_events(state) == frozenset()

    def test_states_are_immutable(self):
        state = fresh("word-core-v0")
        with pytest.raises(dataclasses.FrozenInstanceError):
            state.phase = "hacked"
        before = state
        step(state, "DOCUMENT_OPEN")
        assert state == before

    def test_disallowed_token_raises_grammar_violation(self):
        state = fresh("word-core-v0")
        with pytest.raises(GrammarViolation):
            step(state, "SECTION_OPEN")

    def test_unknown_token_raises(self):
        with pytest.raises(GrammarViolation):
            step(fresh("word-core-v0"), "PAGE_OPEN")

    def test_nothing_allowed_after_end_document(self):
        state = run_tokens(MINIMAL_DOC)
        with pytest.raises(GrammarViolation):
            step(state, "DOCUMENT_OPEN")

    def test_allowed_events_always_subset_of_alphabet(self):
        state = fresh("word-core-v0")
        for token in MINIMAL_DOC:
            assert allowed_events(state) <= ev.TOKENS
            state = step(state, token)


class TestStructuralRules:
    def test_document_only_contains_sections(self):
        state = run_tokens(["DOCUMENT_OPEN"])
        assert allowed_events(state) == frozenset({"SECTION_OPEN", "DOCUMENT_CLOSE"})

    def test_end_document_only_after_document_close(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "SECTION_CLOSE"])
        with pytest.raises(GrammarViolation):
            step(state, "END_DOCUMENT")
        state = step(state, "DOCUMENT_CLOSE")
        assert allowed_events(state) == frozenset({"END_DOCUMENT"})

    def test_paragraph_in_paragraph_rejected(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN"])
        with pytest.raises(GrammarViolation):
            step(state, "PARAGRAPH_OPEN")

    def test_section_allows_blocks_only(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN"])
        assert allowed_events(state) == frozenset(
            {
                "PARAGRAPH_OPEN",
                "LIST_OPEN",
                "TABLE_OPEN",
                "PAGE_BREAK",
                "COLUMN_BREAK",
                "SECTION_CLOSE",
            }
        )

    def test_paragraph_allows_inline_only(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN"])
        assert allowed_events(state) == frozenset(
            {"RUN_OPEN", "TAB", "LINE_BREAK", "INLINE_IMAGE", "PARAGRAPH_CLOSE"}
        )

    def test_list_requires_list_items_and_nested_list_allowed(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "LIST_OPEN"])
        assert allowed_events(state) == frozenset({"LIST_ITEM_OPEN", "LIST_CLOSE"})
        state = step(state, "LIST_ITEM_OPEN")
        # list_item -> block, which includes nested list (word-core-v0 corpus has one)
        assert "LIST_OPEN" in allowed_events(state)

    def test_table_row_cell_chain(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "TABLE_OPEN"])
        assert allowed_events(state) == frozenset({"ROW_OPEN", "TABLE_CLOSE"})
        state = step(state, "ROW_OPEN")
        assert allowed_events(state) == frozenset({"CELL_OPEN", "ROW_CLOSE"})

    def test_nested_table_rejected(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "TABLE_OPEN", "ROW_OPEN", "CELL_OPEN"])
        assert "TABLE_OPEN" not in allowed_events(state)
        with pytest.raises(GrammarViolation):
            step(state, "TABLE_OPEN")

    def test_cell_close_requires_at_least_one_paragraph(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "TABLE_OPEN", "ROW_OPEN", "CELL_OPEN"])
        with pytest.raises(GrammarViolation):
            step(state, "CELL_CLOSE")

    def test_cell_close_requires_last_child_paragraph(self):
        state = run_tokens(
            [
                "DOCUMENT_OPEN",
                "SECTION_OPEN",
                "TABLE_OPEN",
                "ROW_OPEN",
                "CELL_OPEN",
                "PARAGRAPH_OPEN",
                "PARAGRAPH_CLOSE",
                "PAGE_BREAK",
            ]
        )
        with pytest.raises(GrammarViolation):
            step(state, "CELL_CLOSE")
        state = run_tokens(
            [
                "DOCUMENT_OPEN",
                "SECTION_OPEN",
                "TABLE_OPEN",
                "ROW_OPEN",
                "CELL_OPEN",
                "PARAGRAPH_OPEN",
                "PARAGRAPH_CLOSE",
            ]
        )
        state = step(state, "CELL_CLOSE")
        assert "ROW_CLOSE" in allowed_events(state)


class TestTextRules:
    def test_text_begin_only_inside_run(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN"])
        with pytest.raises(GrammarViolation):
            step(state, "TEXT_BEGIN")

    def test_text_end_only_after_text_begin(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN", "RUN_OPEN"])
        with pytest.raises(GrammarViolation):
            step(state, "TEXT_END")

    def test_open_text_span_must_close_before_run_close(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN", "RUN_OPEN", "TEXT_BEGIN"]
        )
        assert allowed_events(state) == frozenset({"TEXT_END"})

    def test_at_most_one_text_span_per_run(self):
        state = run_tokens(
            [
                "DOCUMENT_OPEN",
                "SECTION_OPEN",
                "PARAGRAPH_OPEN",
                "RUN_OPEN",
                "TEXT_BEGIN",
                "TEXT_END",
            ]
        )
        assert allowed_events(state) == frozenset({"RUN_CLOSE"})
        with pytest.raises(GrammarViolation):
            step(state, "TEXT_BEGIN")

    def test_empty_run_may_close(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN", "RUN_OPEN"])
        step(state, "RUN_CLOSE")  # no violation


class TestFragmentProtocol:
    def test_happy_path_resume_content_suspend(self):
        state = run_tokens(
            [
                "FRAGMENT_BEGIN",
                "RESUME_NODE(document)",
                "RESUME_NODE(section)",
                "RESUME_NODE(paragraph)",
                "RUN_OPEN",
                "TEXT_BEGIN",
                "TEXT_END",
                "RUN_CLOSE",
                "SUSPEND_NODE(paragraph)",
                "SUSPEND_NODE(section)",
                "SUSPEND_NODE(document)",
                "END_FRAGMENT",
            ]
        )
        assert allowed_events(state) == frozenset()

    def test_resume_order_enforced_by_matrix(self):
        state = run_tokens(
            ["FRAGMENT_BEGIN", "RESUME_NODE(document)", "RESUME_NODE(section)"]
        )
        # section children are blocks: cannot resume a document inside it
        with pytest.raises(GrammarViolation):
            step(state, "RESUME_NODE(document)")

    def test_resume_only_before_content(self):
        state = run_tokens(
            [
                "FRAGMENT_BEGIN",
                "RESUME_NODE(document)",
                "RESUME_NODE(section)",
                "PARAGRAPH_OPEN",
                "PARAGRAPH_CLOSE",
            ]
        )
        with pytest.raises(GrammarViolation):
            step(state, "RESUME_NODE(paragraph)")

    def test_suspend_without_resume_prefix_rejected(self):
        state = run_tokens(["FRAGMENT_BEGIN", "SECTION_OPEN"])
        with pytest.raises(GrammarViolation):
            step(state, "SUSPEND_NODE(section)")

    def test_suspend_must_match_stack_top(self):
        state = run_tokens(
            [
                "FRAGMENT_BEGIN",
                "RESUME_NODE(document)",
                "RESUME_NODE(section)",
                "RESUME_NODE(paragraph)",
            ]
        )
        with pytest.raises(GrammarViolation):
            step(state, "SUSPEND_NODE(section)")

    def test_end_fragment_unbalanced_rejected(self):
        state = run_tokens(["FRAGMENT_BEGIN", "RESUME_NODE(document)"])
        with pytest.raises(GrammarViolation):
            step(state, "END_FRAGMENT")
        state = run_tokens(["FRAGMENT_BEGIN", "SECTION_OPEN"])
        with pytest.raises(GrammarViolation):
            step(state, "END_FRAGMENT")

    def test_no_content_after_first_suspend(self):
        state = run_tokens(
            [
                "FRAGMENT_BEGIN",
                "RESUME_NODE(document)",
                "RESUME_NODE(section)",
                "RESUME_NODE(paragraph)",
                "SUSPEND_NODE(paragraph)",
            ]
        )
        assert allowed_events(state) == frozenset({"SUSPEND_NODE(section)"})

    def test_resumed_node_may_close_normally(self):
        state = run_tokens(
            [
                "FRAGMENT_BEGIN",
                "RESUME_NODE(document)",
                "RESUME_NODE(section)",
                "RESUME_NODE(paragraph)",
                "PARAGRAPH_CLOSE",
                "PARAGRAPH_OPEN",
                "PARAGRAPH_CLOSE",
                "SECTION_CLOSE",
                "SUSPEND_NODE(document)",
                "END_FRAGMENT",
            ]
        )
        assert allowed_events(state) == frozenset()

    def test_end_document_forbidden_in_fragment_mode(self):
        state = run_tokens(["FRAGMENT_BEGIN", "SECTION_OPEN", "SECTION_CLOSE"])
        with pytest.raises(GrammarViolation):
            step(state, "END_DOCUMENT")

    def test_resumed_run_accepts_new_text_span(self):
        state = run_tokens(
            [
                "FRAGMENT_BEGIN",
                "RESUME_NODE(document)",
                "RESUME_NODE(section)",
                "RESUME_NODE(paragraph)",
                "RESUME_NODE(run)",
                "TEXT_BEGIN",
            ]
        )
        # open text span blocks suspension until TEXT_END
        assert allowed_events(state) == frozenset({"TEXT_END"})

    def test_nested_table_forbidden_across_resume(self):
        state = run_tokens(
            [
                "FRAGMENT_BEGIN",
                "RESUME_NODE(document)",
                "RESUME_NODE(section)",
                "RESUME_NODE(table)",
                "RESUME_NODE(row)",
                "RESUME_NODE(cell)",
            ]
        )
        assert "TABLE_OPEN" not in allowed_events(state)
        with pytest.raises(GrammarViolation):
            step(state, "TABLE_OPEN")


class TestFragmentAnchoringAndTermination:
    """A1 must_fix pins: resume chains anchor at document; END_DOCUMENT is
    never legal in fragment mode; after the resumed document frame closes
    or suspends the only terminal is END_FRAGMENT."""

    def test_resume_at_empty_stack_only_document(self):
        state = run_tokens(["FRAGMENT_BEGIN"])
        allowed = allowed_events(state)
        resume_allowed = {t for t in allowed if t.startswith("RESUME_NODE(")}
        assert resume_allowed == {"RESUME_NODE(document)"}

    @pytest.mark.parametrize(
        "token",
        ["RESUME_NODE(cell)", "RESUME_NODE(row)", "RESUME_NODE(table)", "RESUME_NODE(section)"],
    )
    def test_unanchored_resume_rejected(self, token):
        state = run_tokens(["FRAGMENT_BEGIN"])
        with pytest.raises(GrammarViolation):
            step(state, token)

    def test_fragment_root_opens_still_allowed(self):
        # documented A2 decision: a window starting at a boundary may open
        # a section or block directly (never DOCUMENT_OPEN)
        state = run_tokens(["FRAGMENT_BEGIN"])
        allowed = allowed_events(state)
        assert "SECTION_OPEN" in allowed
        assert "PARAGRAPH_OPEN" in allowed
        assert "DOCUMENT_OPEN" not in allowed

    def test_resumed_document_close_then_only_end_fragment(self):
        state = run_tokens(["FRAGMENT_BEGIN", "RESUME_NODE(document)", "DOCUMENT_CLOSE"])
        assert allowed_events(state) == frozenset({"END_FRAGMENT"})
        with pytest.raises(GrammarViolation):
            step(state, "END_DOCUMENT")
        state = step(state, "END_FRAGMENT")
        assert allowed_events(state) == frozenset()

    def test_resumed_document_suspend_then_only_end_fragment(self):
        state = run_tokens(["FRAGMENT_BEGIN", "RESUME_NODE(document)", "SUSPEND_NODE(document)"])
        assert allowed_events(state) == frozenset({"END_FRAGMENT"})
        with pytest.raises(GrammarViolation):
            step(state, "END_DOCUMENT")
        state = step(state, "END_FRAGMENT")
        assert allowed_events(state) == frozenset()

    def test_deep_close_unwind_ends_in_end_fragment(self):
        state = run_tokens(
            [
                "FRAGMENT_BEGIN",
                "RESUME_NODE(document)",
                "RESUME_NODE(section)",
                "SECTION_CLOSE",
                "DOCUMENT_CLOSE",
            ]
        )
        assert allowed_events(state) == frozenset({"END_FRAGMENT"})

    def test_end_document_never_in_any_fragment_mask(self):
        walks = [
            ["FRAGMENT_BEGIN"],
            ["FRAGMENT_BEGIN", "RESUME_NODE(document)"],
            ["FRAGMENT_BEGIN", "RESUME_NODE(document)", "DOCUMENT_CLOSE"],
            ["FRAGMENT_BEGIN", "RESUME_NODE(document)", "SUSPEND_NODE(document)"],
            ["FRAGMENT_BEGIN", "SECTION_OPEN", "SECTION_CLOSE"],
        ]
        for walk in walks:
            state = run_tokens(walk)
            assert "END_DOCUMENT" not in allowed_events(state), walk


class TestWordVisualV1Stories:
    """DEC-003 §1 / RFC001 §42.2: the stories are separate AST keys, so the
    grammar has to give them an order the canonicalizer's preorder already
    fixed (`canonicalizer._SECTION_CHILD_KEYS`, `_NOTE_KEYS`). F5's
    fragment ownership inherits that order, so it is pinned here."""

    def test_section_opens_headers_then_footers_then_body(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN"], profile="word-visual-v1")
        assert allowed_events(state) == frozenset(
            {
                "HEADER_OPEN",
                "FOOTER_OPEN",
                "PARAGRAPH_OPEN",
                "LIST_OPEN",
                "TABLE_OPEN",
                "PAGE_BREAK",
                "COLUMN_BREAK",
                "SECTION_CLOSE",
            }
        )

    def test_second_header_still_allowed_after_first(self):
        # three Word variants (default/first/even) live in the same key
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "HEADER_OPEN", "PARAGRAPH_OPEN",
             "PARAGRAPH_CLOSE", "HEADER_CLOSE"],
            profile="word-visual-v1",
        )
        assert "HEADER_OPEN" in allowed_events(state)
        assert "FOOTER_OPEN" in allowed_events(state)

    def test_header_after_footer_rejected(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "FOOTER_OPEN", "FOOTER_CLOSE"],
            profile="word-visual-v1",
        )
        assert "HEADER_OPEN" not in allowed_events(state)
        with pytest.raises(GrammarViolation):
            step(state, "HEADER_OPEN")

    def test_story_after_body_content_rejected(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE"],
            profile="word-visual-v1",
        )
        for token in ("HEADER_OPEN", "FOOTER_OPEN"):
            assert token not in allowed_events(state)
            with pytest.raises(GrammarViolation):
                step(state, token)

    def test_notes_follow_every_section_footnotes_before_endnotes(self):
        state = run_tokens(["DOCUMENT_OPEN"], profile="word-visual-v1")
        assert allowed_events(state) == frozenset(
            {"SECTION_OPEN", "FOOTNOTE_OPEN", "ENDNOTE_OPEN", "DOCUMENT_CLOSE"}
        )
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "SECTION_CLOSE", "FOOTNOTE_OPEN",
             "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "FOOTNOTE_CLOSE"],
            profile="word-visual-v1",
        )
        assert "SECTION_OPEN" not in allowed_events(state)
        assert {"FOOTNOTE_OPEN", "ENDNOTE_OPEN", "DOCUMENT_CLOSE"} <= allowed_events(state)
        state = run_tokens(
            ["DOCUMENT_OPEN", "ENDNOTE_OPEN", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE",
             "ENDNOTE_CLOSE"],
            profile="word-visual-v1",
        )
        assert "FOOTNOTE_OPEN" not in allowed_events(state)

    def test_story_forbids_page_and_column_breaks(self):
        for opener in ("HEADER_OPEN", "FOOTER_OPEN"):
            state = run_tokens(
                ["DOCUMENT_OPEN", "SECTION_OPEN", opener], profile="word-visual-v1"
            )
            assert allowed_events(state) == frozenset(
                {"PARAGRAPH_OPEN", "LIST_OPEN", "TABLE_OPEN", opener.replace("OPEN", "CLOSE")}
            )
            for token in ("PAGE_BREAK", "COLUMN_BREAK"):
                with pytest.raises(GrammarViolation):
                    step(state, token)

    def test_header_inside_header_rejected(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "HEADER_OPEN"], profile="word-visual-v1"
        )
        for token in ("HEADER_OPEN", "FOOTER_OPEN", "SECTION_OPEN"):
            with pytest.raises(GrammarViolation):
                step(state, token)

    def test_note_ref_inside_a_note_body_rejected(self):
        """`NOTE_REF_IN_NOTE` on the AST side; the matrix cannot express it
        (a note body holds blocks, which hold inlines, which hold note_ref)."""
        state = run_tokens(
            ["DOCUMENT_OPEN", "FOOTNOTE_OPEN", "PARAGRAPH_OPEN"], profile="word-visual-v1"
        )
        assert "NOTE_REF" not in allowed_events(state)
        with pytest.raises(GrammarViolation):
            step(state, "NOTE_REF")

    def test_note_ref_deep_inside_a_note_body_rejected(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "ENDNOTE_OPEN", "TABLE_OPEN", "ROW_OPEN", "CELL_OPEN",
             "PARAGRAPH_OPEN"],
            profile="word-visual-v1",
        )
        assert "NOTE_REF" not in allowed_events(state)

    def test_note_ref_allowed_in_the_body(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN"], profile="word-visual-v1"
        )
        assert "NOTE_REF" in allowed_events(state)


class TestWordVisualV1Inline:
    def test_paragraph_inline_mask(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN"], profile="word-visual-v1"
        )
        assert allowed_events(state) == frozenset(
            {
                "RUN_OPEN",
                "TAB",
                "LINE_BREAK",
                "INLINE_IMAGE",
                "HYPERLINK_OPEN",
                "FLOATING_IMAGE",
                "NOTE_REF",
                "FIELD",
                "PARAGRAPH_CLOSE",
            }
        )

    def test_hyperlink_children_are_the_restricted_inline_set(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN", "HYPERLINK_OPEN"],
            profile="word-visual-v1",
        )
        assert allowed_events(state) == frozenset(
            {"RUN_OPEN", "TAB", "LINE_BREAK", "INLINE_IMAGE"}
        )

    def test_empty_hyperlink_cannot_close(self):
        """schema: `hyperlink.children` has minItems 1 — an empty
        hyperlink is a link with nothing to click."""
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN", "HYPERLINK_OPEN"],
            profile="word-visual-v1",
        )
        with pytest.raises(GrammarViolation):
            step(state, "HYPERLINK_CLOSE")
        state = step(state, "TAB")
        assert "HYPERLINK_CLOSE" in allowed_events(state)

    def test_nested_hyperlink_rejected(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN", "HYPERLINK_OPEN"],
            profile="word-visual-v1",
        )
        with pytest.raises(GrammarViolation):
            step(state, "HYPERLINK_OPEN")

    def test_v1_inline_types_rejected_under_v0(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN", "PARAGRAPH_OPEN"])
        for token in ("HYPERLINK_OPEN", "FLOATING_IMAGE", "NOTE_REF", "FIELD"):
            assert token not in allowed_events(state)
            with pytest.raises(GrammarViolation):
                step(state, token)

    def test_v1_story_types_rejected_under_v0(self):
        state = run_tokens(["DOCUMENT_OPEN", "SECTION_OPEN"])
        for token in ("HEADER_OPEN", "FOOTER_OPEN"):
            assert token not in allowed_events(state)
            with pytest.raises(GrammarViolation):
                step(state, token)
        state = run_tokens(["DOCUMENT_OPEN"])
        for token in ("FOOTNOTE_OPEN", "ENDNOTE_OPEN"):
            with pytest.raises(GrammarViolation):
                step(state, token)


class TestWordVisualV1NestedTables:
    def test_nested_table_allowed_under_v1(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "TABLE_OPEN", "ROW_OPEN", "CELL_OPEN"],
            profile="word-visual-v1",
        )
        assert "TABLE_OPEN" in allowed_events(state)
        state = step(state, "TABLE_OPEN")
        assert allowed_events(state) == frozenset({"ROW_OPEN", "TABLE_CLOSE"})

    def test_nested_table_resume_allowed_under_v1(self):
        state = run_tokens(
            ["FRAGMENT_BEGIN", "RESUME_NODE(document)", "RESUME_NODE(section)",
             "RESUME_NODE(table)", "RESUME_NODE(row)", "RESUME_NODE(cell)"],
            profile="word-visual-v1",
        )
        assert "RESUME_NODE(table)" in allowed_events(state)

    def test_nested_table_still_masked_under_v0(self):
        state = run_tokens(
            ["DOCUMENT_OPEN", "SECTION_OPEN", "TABLE_OPEN", "ROW_OPEN", "CELL_OPEN"]
        )
        assert "TABLE_OPEN" not in allowed_events(state)


class TestWordVisualV1FullWalk:
    def test_document_with_stories_and_notes(self):
        tokens = [
            "DOCUMENT_OPEN",
            "SECTION_OPEN",
            "HEADER_OPEN", "PARAGRAPH_OPEN", "FLOATING_IMAGE", "PARAGRAPH_CLOSE",
            "HEADER_CLOSE",
            "FOOTER_OPEN", "PARAGRAPH_OPEN", "FIELD", "PARAGRAPH_CLOSE", "FOOTER_CLOSE",
            "PARAGRAPH_OPEN",
            "HYPERLINK_OPEN", "RUN_OPEN", "TEXT_BEGIN", "TEXT_END", "RUN_CLOSE",
            "HYPERLINK_CLOSE",
            "NOTE_REF",
            "PARAGRAPH_CLOSE",
            "SECTION_CLOSE",
            "FOOTNOTE_OPEN", "PARAGRAPH_OPEN", "RUN_OPEN", "TEXT_BEGIN", "TEXT_END",
            "RUN_CLOSE", "PARAGRAPH_CLOSE", "FOOTNOTE_CLOSE",
            "ENDNOTE_OPEN", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "ENDNOTE_CLOSE",
            "DOCUMENT_CLOSE",
            "END_DOCUMENT",
        ]
        state = run_tokens(tokens, profile="word-visual-v1")
        assert allowed_events(state) == frozenset()

    def test_masks_stay_inside_the_alphabet_under_v1(self):
        state = fresh("word-visual-v1")
        for token in MINIMAL_DOC:
            assert allowed_events(state) <= ev.TOKENS
            state = step(state, token)

    def test_v0_stream_is_still_legal_under_v1(self):
        state = run_tokens(MINIMAL_DOC, profile="word-visual-v1")
        assert allowed_events(state) == frozenset()


class TestWordVisualV1Fragments:
    def test_story_fragment_root(self):
        state = run_tokens(["FRAGMENT_BEGIN"], profile="word-visual-v1")
        assert {"HEADER_OPEN", "FOOTER_OPEN", "FOOTNOTE_OPEN", "ENDNOTE_OPEN"} <= (
            allowed_events(state)
        )

    def test_story_fragment_root_masked_under_v0(self):
        state = run_tokens(["FRAGMENT_BEGIN"])
        assert not {"HEADER_OPEN", "FOOTER_OPEN", "FOOTNOTE_OPEN", "ENDNOTE_OPEN"} & (
            allowed_events(state)
        )

    def test_resume_into_a_header(self):
        state = run_tokens(
            ["FRAGMENT_BEGIN", "RESUME_NODE(document)", "RESUME_NODE(section)"],
            profile="word-visual-v1",
        )
        assert "RESUME_NODE(header)" in allowed_events(state)
        state = step(state, "RESUME_NODE(header)")
        state = step(state, "PARAGRAPH_OPEN")
        assert "NOTE_REF" in allowed_events(state)

    def test_resume_into_a_footnote_keeps_the_note_ref_ban(self):
        state = run_tokens(
            ["FRAGMENT_BEGIN", "RESUME_NODE(document)", "RESUME_NODE(footnote)",
             "PARAGRAPH_OPEN"],
            profile="word-visual-v1",
        )
        assert "NOTE_REF" not in allowed_events(state)

    def test_resumed_hyperlink_may_close_empty(self):
        state = run_tokens(
            ["FRAGMENT_BEGIN", "RESUME_NODE(document)", "RESUME_NODE(section)",
             "RESUME_NODE(paragraph)", "RESUME_NODE(hyperlink)"],
            profile="word-visual-v1",
        )
        assert "HYPERLINK_CLOSE" in allowed_events(state)


class TestCanonicalPreorderIsTheEventOrder:
    """The event stream order IS the canonicalizer's preorder (RFC001 §35
    step 5). F5's fragment ownership and every `ast_hash` inherit it, so a
    divergence here would be found only after the dataset layer is built."""

    def test_story_group_order_comes_from_the_canonicalizer(self):
        from unflatten.ast import canonicalizer as canon
        from unflatten.model.grammar import _NOTE_KEY_TYPE, _SECTION_KEY_TYPE

        assert list(_SECTION_KEY_TYPE) == list(canon._SECTION_CHILD_KEYS)
        assert list(_NOTE_KEY_TYPE) == list(canon._NOTE_KEYS)

    @pytest.mark.parametrize(
        "path",
        sorted((VISUAL_V1_CORPUS).glob("*.json")),
        ids=lambda p: p.stem,
    )
    def test_visual_v1_corpus_replays_with_zero_violations(self, path):
        doc = canonicalize(json.loads(path.read_text(encoding="utf-8")))
        state = fresh("word-visual-v1")
        for token in _emit_preorder(doc):
            state = step(state, token)  # GrammarViolation would fail the test
        assert allowed_events(state) == frozenset()


class TestDriftGuards:
    """A table this controller derives from can only grow behind its back
    if growth is loud. Both guards run at mask-build time on the real call
    path, not only here."""

    def test_unknown_taxonomy_sentinel_rejected(self, monkeypatch):
        from unflatten.model import grammar

        monkeypatch.setitem(sv._PARENT_CHILD, "paragraph", "float_anchor")
        grammar._child_groups.cache_clear()
        grammar.child_types.cache_clear()
        with pytest.raises(ValueError, match="taxonomy sentinel"):
            grammar.child_types("word-core-v0")
        grammar._child_groups.cache_clear()
        grammar.child_types.cache_clear()

    def test_unknown_canonicalizer_child_key_rejected(self, monkeypatch):
        from unflatten.model import grammar

        monkeypatch.setattr(
            grammar, "_SECTION_CHILD_KEYS", ("headers", "footers", "watermarks", "children")
        )
        grammar._child_groups.cache_clear()
        grammar.child_types.cache_clear()
        with pytest.raises(ValueError, match="watermarks"):
            grammar.child_types("word-visual-v1")
        grammar._child_groups.cache_clear()
        grammar.child_types.cache_clear()
