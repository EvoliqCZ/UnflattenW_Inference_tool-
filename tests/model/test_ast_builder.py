"""AST Builder T3 (design §4, RFC004 §33): strict build from an assembled
document hypothesis.

The key correctness test (design §8): GOLD input -- the page stream the
dataset serializer (`derive_event_streams`) produces and the typed values
the dataset label emitter (`emit_property_labels`) produces -- parsed and
assembled through the same path a model decode takes, must build a
Canonical AST whose `ast_hash` equals the fixture's. The expectation is
the fixture's own hash; nothing in it is derived from the builder."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from unflatten.assembly import hypothesis as hy
from unflatten.assembly import policy as pol
from unflatten.assembly.assemble import assemble
from unflatten.ast.canonicalizer import canonicalize
from unflatten.ast.hashing import ast_hash
from unflatten.model.event_streams import derive_event_streams
from unflatten.model.property_pointers import emit_property_labels
from unflatten.eval.builder_chain.gold import CORPUS, _gold_typed, gold_page
from unflatten.eval.builder_chain.gold import TOKENIZER as _GOLD_TOKENIZER
from unflatten.eval.builder_chain.gold import VOCABULARY as _GOLD_VOCABULARY
from unflatten.eval.builder_chain.gold import load as _load
from unflatten.model import ast_builder as ab
from unflatten.model import composite_vocab as cv
from unflatten.model import events_vocab as ev
from unflatten.model import resource_binder as rb
from unflatten.model.node_lifecycle import NodeLifecycleTracker
from unflatten.model.prediction_ir import RawDocumentHypothesis
from unflatten.model.typed_decode import TypedPrediction


def _at(node: Mapping[str, Any], pointer: str) -> Any:
    value: Any = node
    for part in pointer.strip("/").split("/"):
        value = value[part]
    return value


def _nodes_by_id(ast: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if "id" in value and "type" in value:
                out[value["id"]] = value
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(ast)
    return out


def _build(canonical: Mapping[str, Any]) -> ab.BuildResult:
    document = assemble([gold_page(canonical)], pol.POLICY_B0, profile=canonical["profile"])
    return ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )


ROUND_TRIP = [
    "valid/custom_text_list.json",
    "valid/empty_visual_paragraph.json",
    "valid/minimal_paragraph.json",
    "valid/mixed_run_styles.json",
    "valid/multi_paragraph_with_page_break.json",
    "valid/ordered_unordered_nested_list.json",
    "valid/paragraph_with_tabs_and_line_break.json",
    "valid/percent_width_table.json",
    "valid/simple_table_2x2.json",
    "valid/table_with_colspan_rowspan.json",
    "valid/two_section_first_ends_empty_paragraph.json",
    "valid/two_section_two_column.json",
    "visual_v1/valid/advanced_section_settings.json",
    "visual_v1/valid/endnote_and_footnote.json",
    "visual_v1/valid/footnote_with_note_ref.json",
    "visual_v1/valid/header_footer_default.json",
    "visual_v1/valid/nested_table.json",
    "visual_v1/valid/page_number_field_in_footer.json",
    "visual_v1/valid/page_numbering_roman_restart.json",
    "visual_v1_1/valid/text_frame_with_paragraph.json",
]


@pytest.mark.parametrize("relative", ROUND_TRIP)
def test_build_strict_gold_round_trip_reproduces_the_fixture_hash(relative: str) -> None:
    canonical = _load(relative)

    result = _build(canonical)

    assert result.issues == ()
    assert result.status == "built"
    assert ast_hash(result.ast) == ast_hash(canonical)


@pytest.mark.parametrize(
    "relative",
    [
        "valid/inline_image_with_resource.json",
        "visual_v1/valid/floating_image_anchored.json",
        "visual_v1/valid/header_with_image_and_table.json",
    ],
)
def test_build_strict_image_without_resource_fails_named(relative: str) -> None:
    """DEC-037 bod 3: until NodeVisualAligner exists, an image has no
    resource to bind -- strict build fails with a named reason."""
    result = _build(_load(relative))

    assert result.status == "failed"
    assert result.ast is None
    assert {i.code for i in result.issues} >= {rb.RESOURCE_SLOT_UNRESOLVED}
    assert all(
        i.pointer == "/resource_ref"
        for i in result.issues
        if i.code == rb.RESOURCE_SLOT_UNRESOLVED
    )


# ---------------------------------------------------------------------------
# T3 model-hypothesis oracle (design `spec-typed-heads-missing-families`
# §10.1 T3 "hotovo keď", fix loop 1 must_fix 2): the gold round trip above
# proves `from_token_ids` (the PARSER's own typed_by_anchor injection); this
# proves the MODEL's own door -- `hypothesis.from_model_hypothesis` fed
# `typed_decode.TypedPrediction`s keyed by DECODE node id, exactly the shape
# T2/T3's `decode_typed` emits (a count prediction on the container pointer
# plus indexed leaf predictions), not gold's token-position dict.
# ---------------------------------------------------------------------------


def _model_page(canonical: Mapping[str, Any], ordinal: int = 0) -> hy.PageHypothesis:
    """The model-decode counterpart of `gold.gold_page`: builds the SAME
    token stream from `derive_event_streams`/`emit_property_labels`, but
    replays it through a `NodeLifecycleTracker` to get real decode node
    ids and hands typed values to `hy.from_model_hypothesis` as
    `TypedPrediction`s (node-id-keyed), not `from_token_ids`'s
    token-position-keyed `typed_by_anchor` gold uses directly."""
    streams = derive_event_streams(dict(canonical))
    spans = {s["text_span_id"]: s["text"] for s in streams["text"]["spans"]}
    labels = emit_property_labels(dict(canonical))
    nodes = _nodes_by_id(canonical)
    refs: list[cv.TokenRef] = [cv.StructuralRef(local_id=ev.TOKEN_IDS["FRAGMENT_BEGIN"])]
    typed_by_position: dict[int, tuple[str, dict[str, Any]]] = {}
    for event in streams["structural"]["events"]:
        node = nodes.get(event["node_id"])
        node_type = node["type"] if node is not None else "document"
        if node_type == "document":
            continue
        if event["op"] == "open":
            typed = _gold_typed(node, labels)
            if typed:
                typed_by_position[len(refs)] = (node_type, typed)
            name = ev.LEAF_TOKEN.get(node_type) or ev.OPEN_TOKEN[node_type]
            refs.append(cv.StructuralRef(local_id=ev.TOKEN_IDS[name]))
        elif event["op"] == "text":
            refs.append(cv.StructuralRef(local_id=ev.TOKEN_IDS["TEXT_BEGIN"]))
            for scalar in spans[event["text_span_id"]]:
                refs.append(cv.ByteControlRef(kind="byte_begin"))
                refs.extend(cv.ByteValueRef(value=b) for b in scalar.encode("utf-8"))
                refs.append(cv.ByteControlRef(kind="byte_end"))
            refs.append(cv.StructuralRef(local_id=ev.TOKEN_IDS["TEXT_END"]))
        elif node_type not in ev.LEAF_TOKEN:
            refs.append(cv.StructuralRef(local_id=ev.TOKEN_IDS[ev.CLOSE_TOKEN[node_type]]))
    refs.append(cv.StructuralRef(local_id=ev.TOKEN_IDS["END_FRAGMENT"]))

    name_by_id = {i: name for name, i in ev.TOKEN_IDS.items()}
    tracker = NodeLifecycleTracker()
    for position, ref in enumerate(refs):
        if isinstance(ref, cv.StructuralRef):
            tracker.apply_structural_token(name_by_id[ref.local_id], event_index=position)
    node_id_by_position = {
        (state.open_event_index if state.slot_kind == "opened_node" else state.leaf_event_index):
        state.local_node_id
        for state in tracker.states
    }

    typed_predictions = tuple(
        TypedPrediction(node_id_by_position[position], node_type, pointer, "test.head", value)
        for position, (node_type, typed) in typed_by_position.items()
        for pointer, value in typed.items()
    )
    raw = RawDocumentHypothesis(
        accepted_tokens=tuple(_GOLD_VOCABULARY.pack(ref) for ref in refs),
        node_states=tracker.states,
        terminated=True,
        typed_predictions=typed_predictions,
    )
    return hy.from_model_hypothesis(
        raw,
        vocabulary=_GOLD_VOCABULARY,
        tokenizer=_GOLD_TOKENIZER,
        page_input=hy.PageInput(page_ordinal=ordinal, width_px=2480, height_px=3508),
    )


def _build_model(canonical: Mapping[str, Any]) -> ab.BuildResult:
    document = assemble([_model_page(canonical)], pol.POLICY_B0, profile=canonical["profile"])
    return ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )


def test_build_strict_model_hypothesis_one_tab_matches_the_corpus_fixture_hash() -> None:
    """N=1: the corpus's own `paragraph_with_tabs_and_line_break.json` has
    exactly one tab stop -- the model-decode door must reproduce the SAME
    `ast_hash` the gold round trip above already proves for the parser
    door."""
    canonical = _load("valid/paragraph_with_tabs_and_line_break.json")

    result = _build_model(canonical)

    assert result.issues == ()
    assert result.status == "built"
    assert ast_hash(result.ast) == ast_hash(canonical)


@pytest.mark.parametrize("mutated", [False, True])
def test_build_strict_model_hypothesis_two_tabs_matches_a_synthetic_ast_hash(
    mutated: bool,
) -> None:
    """N=2: a synthetic AST (the same fixture with a second tab stop
    appended), canonicalized and hashed BEFORE the builder ever runs --
    the expectation is never read from `BuildResult.ast` (design §10.1
    common rules). `mutated=True` corrupts the SYNTHETIC AST the builder
    is asked to reconstruct AFTER the expectation hash is taken, so the
    comparison below must fail -- proving this oracle has teeth, not just
    a vacuous pass."""
    raw_json = json.loads(
        (CORPUS / "valid/paragraph_with_tabs_and_line_break.json").read_text()
    )
    tabs = raw_json["sections"][0]["children"][0]["layout"]["tabs"]
    tabs.append({"position_mpt": 432_000, "alignment": "right", "leader": "none"})
    synthetic = canonicalize(raw_json)
    expected_hash = ast_hash(synthetic)

    if mutated:
        synthetic = json.loads(json.dumps(synthetic))
        synthetic["sections"][0]["children"][0]["layout"]["tabs"][1]["position_mpt"] = 999_000

    result = _build_model(synthetic)

    if mutated:
        assert result.status != "built" or ast_hash(result.ast) != expected_hash
    else:
        assert result.issues == ()
        assert result.status == "built"
        assert ast_hash(result.ast) == expected_hash


def _strip(page: hy.PageHypothesis, node_type: str, pointer: str) -> hy.PageHypothesis:
    def walk(node: hy.PageNode) -> hy.PageNode:
        typed = {
            p: v for p, v in node.typed.items()
            if not (node.node_type == node_type and p == pointer)
        }
        return hy.PageNode(
            local_id=node.local_id,
            node_type=node.node_type,
            children=tuple(walk(c) for c in node.children),
            text=node.text,
            typed=typed,
        )

    return hy.PageHypothesis(
        input=page.input,
        sections=tuple(walk(s) for s in page.sections),
        notes=tuple(walk(n) for n in page.notes),
    )


def _build_page(page: hy.PageHypothesis, canonical: Mapping[str, Any]) -> ab.BuildResult:
    document = assemble([page], pol.POLICY_B0, profile=canonical["profile"])
    return ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )


@pytest.mark.parametrize(
    ("node_type", "pointer"),
    [
        ("run", "/style/bold"),
        ("paragraph", "/layout/indent/left_mpt"),
        ("section", "/page/width_mpt"),
        ("paragraph", "/layout/spacing/line/mode"),
    ],
)
def test_build_strict_missing_required_value_fails_with_its_pointer(
    node_type: str, pointer: str
) -> None:
    """§33.6: no 0/""/null stands in for an unknown -- the document fails
    and the report names the pointer."""
    canonical = _load("valid/paragraph_with_tabs_and_line_break.json")
    result = _build_page(_strip(gold_page(canonical), node_type, pointer), canonical)

    assert result.status == "failed"
    assert result.ast is None
    assert (ab.UNRESOLVED_REQUIRED_PROPERTY, node_type, pointer) in {
        (i.code, i.node_type, i.pointer) for i in result.issues
    }


def test_build_strict_unknown_tab_count_fails_the_container() -> None:
    """DEC-037 Q5: tabs have no structural source -- without a count the
    container is unresolved, never an invented empty list."""
    canonical = _load("valid/paragraph_with_tabs_and_line_break.json")
    page = _strip(gold_page(canonical), "paragraph", "/layout/tabs")

    result = _build_page(page, canonical)

    assert (ab.UNRESOLVED_REQUIRED_PROPERTY, "paragraph", "/layout/tabs") in {
        (i.code, i.node_type, i.pointer) for i in result.issues
    }


def test_build_strict_unknown_tab_count_reports_the_stashed_elements_as_discarded() -> None:
    """suggestion (verify FAIL): `paragraph /layout/tabs` has no derivation
    record (`derivations.py` has none for it, unlike `section /columns`),
    so the indexed elements `_materialize` stashed for it are never popped
    by `apply_derivations` -- they used to be silently lost instead of
    reported as `discarded_inputs`, unlike `section /columns/widths_mpt`'s
    equal_width case (`test_build_strict_equal_width_true_discards_indexed_
    widths_and_still_builds`), which IS derivable and so already reported."""
    canonical = _load("valid/paragraph_with_tabs_and_line_break.json")
    page = _strip(gold_page(canonical), "paragraph", "/layout/tabs")

    result = _build_page(page, canonical)

    discarded_pointers = {row["pointer"] for row in result.report["discarded_inputs"]}
    assert any(p.startswith("/layout/tabs/") for p in discarded_pointers)
    assert result.report["property_counts"]["discarded"] == len(
        result.report["discarded_inputs"]
    )


def test_build_strict_inactive_union_arm_is_not_required() -> None:
    """`line.mode = single` needs no multiplier/value: no issue for them."""
    canonical = _load("valid/paragraph_with_tabs_and_line_break.json")
    assert _at(canonical["sections"][0]["children"][0], "/layout/spacing/line/mode") == "single"

    result = _build(canonical)

    assert not [i for i in result.issues if "/layout/spacing/line/" in (i.pointer or "")]


@pytest.mark.parametrize(
    ("relative", "canonical_code"),
    [
        # One page cannot show which story is first/even: the story set
        # derives `default` for all three, and the canonicalizer refuses it.
        ("visual_v1/valid/title_page_and_even_headers.json", "DUPLICATE_STORY_KIND"),
    ],
)
def test_build_strict_single_page_limits_fail_named(relative: str, canonical_code: str) -> None:
    result = _build(_load(relative))

    assert result.status == "failed"
    assert {i.code for i in result.issues} == {ab.CANONICALIZATION_REFUSED}
    assert all(i.detail.startswith(canonical_code) for i in result.issues)


def _image_ids(nodes) -> list[str]:
    out: list[str] = []
    for node in nodes:
        if node.node_type in ("inline_image", "floating_image"):
            out.append(node.assembled_id)
        out.extend(_image_ids(node.children))
    return out


def test_build_strict_binds_recovered_image_bytes_through_the_binder() -> None:
    """With bytes for the image (what NodeVisualAligner + resource recovery
    will supply), the strict build succeeds, the image points at the
    content-addressed resource, and the asset is in the manifest."""
    from tests.model.test_resource_binder import _png

    canonical = _load("valid/inline_image_with_resource.json")
    document = assemble([gold_page(canonical)], pol.POLICY_B0, profile=canonical["profile"])
    (image_id,) = _image_ids(document.sections)
    data = _png(4, 3)
    recovered = {
        image_id: rb.RecoveredResource.resolved(
            "unused", mime_type="image/png", data=data, pixel_width=4, pixel_height=3
        )
    }

    result = ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
        recovered=recovered,
    )

    assert result.issues == ()
    (resource,) = result.ast["resources"]
    images = [n for n in _nodes_by_id(result.ast).values() if n["type"] == "inline_image"]
    assert [n["resource_ref"] for n in images] == [resource["id"]]
    assert result.assets == {resource["path"]: data}


# ---------------------------------------------------------------------------
# P3: derivation registry wiring (design §2.3/§3 P3, DEC-039)
# ---------------------------------------------------------------------------


def _set_first(ast: dict[str, Any], node_type: str, pointer: str, value: Any) -> None:
    """Mutate the first node of `node_type` in preorder, at `pointer`."""

    def walk(node: Any) -> bool:
        if isinstance(node, dict):
            if node.get("type") == node_type:
                target = node
                parts = pointer.strip("/").split("/")
                for part in parts[:-1]:
                    target = target[part]
                target[parts[-1]] = value
                return True
            return any(walk(v) for v in node.values())
        if isinstance(node, list):
            return any(walk(v) for v in node)
        return False

    assert walk(ast), f"no {node_type} node found"


def _rank_normalize(values: list[int]) -> list[int]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0] * len(values)
    for rank, i in enumerate(order):
        ranks[i] = rank
    return ranks


@pytest.mark.parametrize(
    ("relative", "node_type", "container"),
    [
        ("valid/two_section_two_column.json", "section", "/columns/widths_mpt"),
        ("visual_v1/valid/advanced_section_settings.json", "section", "/columns/widths_mpt"),
        ("valid/simple_table_2x2.json", "table", "/columns"),
        ("valid/table_with_colspan_rowspan.json", "table", "/columns"),
        ("valid/percent_width_table.json", "table", "/columns"),
        ("visual_v1/valid/nested_table.json", "table", "/columns"),
    ],
)
def test_build_strict_derives_missing_container_length_reproduces_fixture_hash(
    relative: str, node_type: str, container: str
) -> None:
    """Design §2.3: stripping only the container's own count still lets the
    derivation reconstruct the same fixture, from the indexed elements the
    hypothesis still carries."""
    canonical = _load(relative)
    page = _strip(gold_page(canonical), node_type, container)

    result = _build_page(page, canonical)

    assert result.issues == ()
    assert result.status == "built"
    assert ast_hash(result.ast) == ast_hash(canonical)
    rows = [r for r in result.report["derivations"] if r["node_type"] == node_type]
    assert rows, "expected at least one derivation row"


def _equal_width_false_canonical() -> dict[str, Any]:
    """`two_section_two_column.json` with `s2` (count=2) mutated to
    `equal_width=False` and two explicit widths -- no fixture carries this
    arm, so it is built synthetically (design §2.3)."""
    raw = json.loads((CORPUS / "valid/two_section_two_column.json").read_text())
    raw["sections"][1]["columns"]["equal_width"] = False
    raw["sections"][1]["columns"]["widths_mpt"] = [200000, 300000]
    return canonicalize(raw)


def test_build_strict_derives_section_widths_equal_width_false_from_indices() -> None:
    canonical = _equal_width_false_canonical()
    page = _strip(gold_page(canonical), "section", "/columns/widths_mpt")

    result = _build_page(page, canonical)

    assert result.issues == ()
    assert result.status == "built"
    assert ast_hash(result.ast) == ast_hash(canonical)


def test_build_strict_missing_indexed_width_is_unresolved_with_its_index() -> None:
    """U5: a missing scalar element of a container leaf gives
    `UNRESOLVED_REQUIRED_PROPERTY` naming its index -- never a silent `{}`
    placeholder (the T3 bug this closes)."""
    canonical = _equal_width_false_canonical()
    page = _strip(gold_page(canonical), "section", "/columns/widths_mpt/0")

    result = _build_page(page, canonical)

    assert result.status == "failed"
    assert (ab.UNRESOLVED_REQUIRED_PROPERTY, "section", "/columns/widths_mpt/0") in {
        (i.code, i.node_type, i.pointer) for i in result.issues
    }


def _inject(page: hy.PageHypothesis, node_type: str, pointer: str, value: Any) -> hy.PageHypothesis:
    def walk(node: hy.PageNode) -> hy.PageNode:
        typed = dict(node.typed)
        if node.node_type == node_type:
            typed[pointer] = value
        return hy.PageNode(
            local_id=node.local_id,
            node_type=node.node_type,
            children=tuple(walk(c) for c in node.children),
            text=node.text,
            typed=typed,
        )

    return hy.PageHypothesis(
        input=page.input,
        sections=tuple(walk(s) for s in page.sections),
        notes=tuple(walk(n) for n in page.notes),
    )


def test_build_strict_equal_width_true_discards_indexed_widths_and_still_builds() -> None:
    """U6: `equal_width=true` with indexed widths the hypothesis should not
    have carried reports them as `discarded_inputs`, not
    `REPEATED_INDEX_OUT_OF_RANGE`, and the build still succeeds."""
    canonical = _load("valid/two_section_two_column.json")
    page = _strip(gold_page(canonical), "section", "/columns/widths_mpt")
    page = _inject(page, "section", "/columns/widths_mpt/0", 12345)

    result = _build_page(page, canonical)

    assert result.status == "built"
    assert not [i for i in result.issues if i.code == ab.REPEATED_INDEX_OUT_OF_RANGE]
    assert result.report["discarded_inputs"]
    assert result.report["property_counts"]["discarded"] == len(result.report["discarded_inputs"])


def test_build_strict_cell_without_col_span_leaves_table_columns_unresolved() -> None:
    """R3 end to end: the precondition needs every cell's `col_span`; one
    missing cell leaves the whole container unresolved, no derivation row."""
    canonical = _load("valid/simple_table_2x2.json")
    page = _strip(gold_page(canonical), "table", "/columns")
    page = _strip(page, "cell", "/col_span")

    result = _build_page(page, canonical)

    assert result.status == "failed"
    assert (ab.UNRESOLVED_REQUIRED_PROPERTY, "table", "/columns") in {
        (i.code, i.node_type, i.pointer) for i in result.issues
    }
    assert not [r for r in result.report["derivations"] if r["derivation_id"].startswith("table.")]


def test_build_strict_derives_footnote_marker_endnote_stays_unresolved() -> None:
    """DEC-039: the footnote marker is derived decimal; the endnote's
    derives lower-roman too (the second of the two DEC-039 records) -- after
    stripping both, `endnote_and_footnote` still reproduces the fixture
    hash."""
    canonical = _load("visual_v1/valid/endnote_and_footnote.json")
    page = _strip(gold_page(canonical), "note_ref", "/marker_text")

    result = _build_page(page, canonical)

    assert result.issues == ()
    assert result.status == "built"
    assert ast_hash(result.ast) == ast_hash(canonical)
    ids = {r["derivation_id"] for r in result.report["derivations"]}
    assert "note_ref.marker_text.footnote_decimal_order.v0" in ids
    assert "note_ref.marker_text.endnote_lower_roman_order.v0" in ids


def test_build_strict_derives_text_frame_z_order_matches_rank_normalized_fixture() -> None:
    canonical = _load("visual_v1_1/valid/text_frame_with_paragraph.json")
    page = _strip(gold_page(canonical), "text_frame", "/anchor/z_order")

    result = _build_page(page, canonical)

    assert result.issues == ()
    assert result.status == "built"
    expected = json.loads(json.dumps(canonical))
    _set_first(expected, "text_frame", "/anchor/z_order", 0)
    assert ast_hash(result.ast) == ast_hash(canonicalize(expected))


def test_build_strict_derives_floating_image_z_order_as_a_value_level_permutation() -> None:
    """U8: `floating_image_anchored`'s gold z_order (251658240, then 0 in
    preorder) is the reverse of preorder rank, so only a set-level oracle
    over rank-normalized gold values applies (design §2.3)."""
    from tests.model.test_resource_binder import _png

    canonical = _load("visual_v1/valid/floating_image_anchored.json")
    page = _strip(gold_page(canonical), "floating_image", "/anchor/z_order")
    document = assemble([page], pol.POLICY_B0, profile=canonical["profile"])
    image_ids = _image_ids(document.sections)
    data = _png(4, 3)
    recovered = {
        image_id: rb.RecoveredResource.resolved(
            "unused", mime_type="image/png", data=data, pixel_width=4, pixel_height=3
        )
        for image_id in image_ids
    }

    result = ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
        recovered=recovered,
    )

    assert result.issues == ()
    assert result.status == "built"
    derived = [
        n["anchor"]["z_order"]
        for n in ab._preorder(result.ast)
        if n["type"] == "floating_image"
    ]
    assert sorted(derived) == sorted(_rank_normalize([251658240, 0]))


def test_build_strict_present_z_order_records_no_derivation() -> None:
    """R11: a value the hypothesis already carries always wins -- no
    derivation is recorded, and gold's (unusual) z_order values survive."""
    from tests.model.test_resource_binder import _png

    canonical = _load("visual_v1/valid/floating_image_anchored.json")
    document = assemble([gold_page(canonical)], pol.POLICY_B0, profile=canonical["profile"])
    image_ids = _image_ids(document.sections)
    data = _png(4, 3)
    recovered = {
        image_id: rb.RecoveredResource.resolved(
            "unused", mime_type="image/png", data=data, pixel_width=4, pixel_height=3
        )
        for image_id in image_ids
    }

    result = ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
        recovered=recovered,
    )

    assert result.issues == ()
    assert result.status == "built"
    assert result.report["property_counts"]["derived"] == 0
    derived = [
        n["anchor"]["z_order"]
        for n in ab._preorder(result.ast)
        if n["type"] == "floating_image"
    ]
    assert derived == [251658240, 0]


def test_build_strict_image_with_bytes_and_stripped_alt_text_fails_on_alt_text() -> None:
    """R2: `/alt_text` is not in the derivation registry -- an image with
    bytes still fails on its stripped `alt_text`."""
    from tests.model.test_resource_binder import _png

    canonical = _load("valid/inline_image_with_resource.json")
    page = _strip(gold_page(canonical), "inline_image", "/alt_text")
    document = assemble([page], pol.POLICY_B0, profile=canonical["profile"])
    (image_id,) = _image_ids(document.sections)
    data = _png(4, 3)
    recovered = {
        image_id: rb.RecoveredResource.resolved(
            "unused", mime_type="image/png", data=data, pixel_width=4, pixel_height=3
        )
    }

    result = ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
        recovered=recovered,
    )

    assert result.status == "failed"
    assert (ab.UNRESOLVED_REQUIRED_PROPERTY, "inline_image", "/alt_text") in {
        (i.code, i.node_type, i.pointer) for i in result.issues
    }


def test_build_strict_removing_the_post_pass_breaks_a_derived_round_trip() -> None:
    """Guards against the post-pass being deleted wholesale: exercised via
    the same fixture as
    `test_build_strict_derives_missing_container_length_reproduces_fixture_hash`,
    kept separate so its failure message names the post-pass directly."""
    canonical = _load("valid/simple_table_2x2.json")
    page = _strip(gold_page(canonical), "table", "/columns")

    result = _build_page(page, canonical)

    assert result.status == "built", "the derivation post-pass must fill /columns"
    assert ast_hash(result.ast) == ast_hash(canonical)


# ---------------------------------------------------------------------------
# T4 (design §5.1/§9 R11): a non-null `borders` object needs all 12 leaves
# (4 sides x style/width_mpt/color) -- a single missing leaf is a SCHEMA
# refusal (`SCHEMA_VALIDATION_ERROR` -> `CANONICALIZATION_REFUSED`), never
# `check_required`'s `UNRESOLVED_REQUIRED_PROPERTY` (`required_leaf_pointers`
# only names `/style/borders` itself, never a page side underneath it).
# No corpus fixture carries a non-null border (design §5.1 MEASURED), so
# this is built on a SYNTHETIC copy of `minimal_paragraph.json` -- hashed
# from the fixture via `canonicalize`, never from the builder's own output.


def _paragraph_with_borders() -> dict[str, Any]:
    raw = json.loads((CORPUS / "valid/minimal_paragraph.json").read_text())
    side = {"style": "single", "width_mpt": 10_000, "color": "#000000"}
    raw["sections"][0]["children"][0]["style"]["borders"] = {
        "top": dict(side), "right": dict(side), "bottom": dict(side), "left": dict(side),
    }
    return canonicalize(raw)


def test_build_strict_non_null_borders_round_trip_reproduces_the_synthetic_hash() -> None:
    canonical = _paragraph_with_borders()
    result = _build(canonical)
    assert result.status == "built"
    assert ast_hash(result.ast) == ast_hash(canonical)


def test_build_strict_missing_one_border_leaf_is_a_schema_refusal_not_unresolved_required() -> None:
    canonical = _paragraph_with_borders()
    page = _strip(gold_page(canonical), "paragraph", "/style/borders/top/color")

    result = _build_page(page, canonical)

    assert result.status == "failed"
    assert result.ast is None
    codes = {i.code for i in result.issues}
    assert codes == {ab.CANONICALIZATION_REFUSED}
    assert any("SCHEMA_VALIDATION_ERROR" in (i.detail or "") for i in result.issues)
    assert not any(i.code == ab.UNRESOLVED_REQUIRED_PROPERTY for i in result.issues)
