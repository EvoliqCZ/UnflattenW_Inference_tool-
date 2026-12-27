"""RFC004 §18.2 event alphabet + versioned token map tests.

The alphabet is one superset spanning both capability profiles; which
part of it is *eligible* is the Grammar Controller's decision (§18.4),
not the token map's.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from unflatten.model import events_vocab as ev
from unflatten.model.hashing import domain_hash

_V0_CONTAINERS = {
    "document",
    "section",
    "paragraph",
    "run",
    "list",
    "list_item",
    "table",
    "row",
    "cell",
}
_V0_LEAFS = {"tab", "line_break", "page_break", "column_break", "inline_image"}
# word-visual-v1 additions (DEC-003 §1, RFC001 §42.2).
_V1_CONTAINERS = {"header", "footer", "footnote", "endnote", "hyperlink"}
_V1_LEAFS = {"note_ref", "floating_image", "field"}
_V1_1_CONTAINERS = {"text_frame"}

_CONTAINERS = _V0_CONTAINERS | _V1_CONTAINERS | _V1_1_CONTAINERS
_LEAFS = _V0_LEAFS | _V1_LEAFS


class TestAlphabet:
    def test_open_close_pairs_for_all_containers(self):
        for t in _CONTAINERS:
            prefix = t.upper()
            assert ev.OPEN_TOKEN[t] == f"{prefix}_OPEN"
            assert ev.CLOSE_TOKEN[t] == f"{prefix}_CLOSE"
            assert ev.OPEN_TOKEN[t] in ev.TOKENS
            assert ev.CLOSE_TOKEN[t] in ev.TOKENS

    def test_leaf_tokens(self):
        assert ev.LEAF_TOKEN == {
            "tab": "TAB",
            "line_break": "LINE_BREAK",
            "page_break": "PAGE_BREAK",
            "column_break": "COLUMN_BREAK",
            "inline_image": "INLINE_IMAGE",
            "note_ref": "NOTE_REF",
            "floating_image": "FLOATING_IMAGE",
            "field": "FIELD",
        }
        assert set(ev.LEAF_TOKEN.values()) <= ev.TOKENS

    def test_control_tokens_present(self):
        assert {
            "TEXT_BEGIN",
            "TEXT_END",
            "END_DOCUMENT",
            "FRAGMENT_BEGIN",
            "END_FRAGMENT",
        } <= ev.TOKENS

    def test_resume_suspend_parameterized_over_containers(self):
        resumable = _CONTAINERS - {"text_frame"}
        assert set(ev.RESUME_TOKEN) == resumable
        assert set(ev.SUSPEND_TOKEN) == resumable
        for t in resumable:
            assert ev.RESUME_TOKEN[t] == f"RESUME_NODE({t})"
            assert ev.SUSPEND_TOKEN[t] == f"SUSPEND_NODE({t})"
            assert ev.RESUME_TOKEN[t] in ev.TOKENS
            assert ev.SUSPEND_TOKEN[t] in ev.TOKENS

    def test_alphabet_size_exactly_71(self):
        # 15 OPEN/CLOSE pairs + 14 RESUME/SUSPEND pairs + 8 leafs
        # + TEXT_BEGIN/TEXT_END + END_DOCUMENT + FRAGMENT_BEGIN/END_FRAGMENT.
        assert len(ev.TOKENS) == 15 * 2 + 14 * 2 + 8 + 5 == 71

    def test_v1_node_types_have_tokens(self):
        """DEC-003 §1: the v1 types are representable; the *grammar* gates
        them per profile. A type with no token could not be masked, only
        be absent — and then `word-visual-v1` could never emit it."""
        for node_type in _V1_CONTAINERS:
            assert ev.OPEN_TOKEN[node_type] in ev.TOKENS
            assert ev.CLOSE_TOKEN[node_type] in ev.TOKENS
        for node_type in _V1_LEAFS:
            assert ev.LEAF_TOKEN[node_type] in ev.TOKENS

    def test_v1_1_text_frame_has_container_tokens(self):
        assert ev.OPEN_TOKEN["text_frame"] == "TEXT_FRAME_OPEN"
        assert ev.CLOSE_TOKEN["text_frame"] == "TEXT_FRAME_CLOSE"

    def test_word_extended_v2_types_still_have_no_tokens(self):
        # Shapes / equations remain `word-extended-v2`; text frames moved
        # to word-visual-v1.1 in RFC001-ERRATA-004.
        joined = " ".join(ev.TOKENS)
        for absent in ("TEXT_BOX", "SHAPE", "EQUATION", "BOOKMARK", "PAGE_OPEN"):
            assert absent not in joined

    def test_container_types_constant(self):
        assert set(ev.CONTAINER_TYPES) == _CONTAINERS
        assert set(ev.LEAF_TYPES) == _LEAFS
        assert set(ev.V0_CONTAINER_TYPES) == _V0_CONTAINERS
        assert set(ev.V0_LEAF_TYPES) == _V0_LEAFS


class TestProfileEligibility:
    def test_node_types_per_profile(self):
        assert ev.node_types("word-core-v0") == frozenset(_V0_CONTAINERS | _V0_LEAFS)
        assert ev.node_types("word-visual-v1") == frozenset(
            _V0_CONTAINERS | _V1_CONTAINERS | _LEAFS
        )
        assert ev.node_types("word-visual-v1.1") == frozenset(_CONTAINERS | _LEAFS)

    def test_v0_is_a_strict_subset_of_v1(self):
        assert ev.node_types("word-core-v0") < ev.node_types("word-visual-v1")
        assert ev.node_types("word-visual-v1") < ev.node_types("word-visual-v1.1")

    def test_node_types_unknown_profile_raises(self):
        with pytest.raises(ValueError, match="unknown profile"):
            ev.node_types("word-extended-v2")

    def test_profiles_match_the_schema_enum(self):
        """The alphabet's profile set is the schema's profile enum — a
        third profile cannot appear on one side only."""
        schema = json.loads(
            (
                Path(__file__).resolve().parents[2]
                / "src/unflatten/ast/schemas/canonical_ast.schema.json"
            ).read_text()
        )
        assert set(ev.PROFILE_NODE_TYPES) == set(schema["properties"]["profile"]["enum"])


class TestTokenMap:
    def test_version(self):
        # 0.3.0: text_frame adds structural tokens (RFC001-ERRATA-004 E4).
        assert ev.TOKEN_MAP_VERSION == "0.3.0"

    def test_ids_are_contiguous_and_follow_canonical_sort(self):
        names = sorted(ev.TOKENS)
        assert [ev.TOKEN_IDS[n] for n in names] == list(range(len(names)))

    def test_projection_shape(self):
        proj = ev.token_map_projection()
        assert proj["token_map_version"] == "0.3.0"
        assert proj["tokens"] == [[name, i] for i, name in enumerate(sorted(ev.TOKENS))]

    def test_token_map_hash_matches_recomputation(self):
        assert ev.TOKEN_MAP_HASH == domain_hash("rfc004.token-map.v0", ev.token_map_projection())

    def test_token_map_hash_golden_pin(self):
        # Any drift in the alphabet, ids, version or projection breaks this.
        assert ev.TOKEN_MAP_HASH == (
            "sha256:9c88116bbe822712d4856a662b3d27bd25046967ab91e6295093479005949f19"
        )

    def test_tokens_frozenset_and_ids_complete(self):
        assert isinstance(ev.TOKENS, frozenset)
        assert set(ev.TOKEN_IDS) == ev.TOKENS
        assert len(set(ev.TOKEN_IDS.values())) == len(ev.TOKENS)
