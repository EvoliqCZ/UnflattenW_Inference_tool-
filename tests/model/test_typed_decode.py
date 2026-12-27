"""T1 of the AST Builder design (§2): typed heads applied to decoded node
anchors -- the free-running counterpart of the teacher-forced typed eval."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.property_pointers import emit_property_labels  # noqa: E402
from unflatten.eval.builder_chain.gold import _gold_typed, _nodes_by_id  # noqa: E402
from unflatten.eval.builder_chain.gold import load as _load_gold  # noqa: E402
from unflatten.model import ast_required as ar  # noqa: E402
from unflatten.model import candidate_model as cm  # noqa: E402
from unflatten.model import typed_decode as td  # noqa: E402
from unflatten.model.node_lifecycle import NodeState  # noqa: E402
from unflatten.model.property_head_registry import property_head_registry  # noqa: E402
from unflatten.model.typed_property_heads import IntegerHeadConfig  # noqa: E402
from unflatten.model.typed_property_pointer_map import FAMILY, enum_domain  # noqa: E402

_D = 8


class _Heads:
    """Just the typed head groups of a candidate model, built the same way
    `QwenDenseCandidateModel` builds them."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        config = IntegerHeadConfig(strategy="direct_regression")
        for child, head_id in cm.typed_head_children().items():
            setattr(self, child, cm._build_typed_head_group(head_id, _D, config))


def _node(node_type: str, *, anchor: bool = True, local_id: str = "n1") -> NodeState:
    return NodeState(
        local_node_id=local_id,
        slot_kind="opened_node",
        node_type=node_type,
        parent_local_node_id=None,
        open_event_index=0,
        anchor=torch.randn(_D) if anchor else None,
    )


def _force_mode(heads: _Heads, node_type: str, container: str, mode: str) -> None:
    pointer = f"{container}/mode"
    head_id = property_head_registry()[(node_type, pointer)]
    child = {h: c for c, h in cm.typed_head_children().items()}[head_id]
    head = getattr(getattr(heads, child), cm._pointer_attribute(pointer))
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.fill_(-10.0)
        head.linear.bias[enum_domain(node_type, pointer).index(mode)] = 10.0


def test_union_arm_leaves_come_from_the_schema():
    arms = ar.union_arm_leaves("paragraph", "/layout/spacing/line")
    assert arms["multiple"] == frozenset(
        {"/layout/spacing/line/mode", "/layout/spacing/line/multiplier_ppm"}
    )
    assert arms["single"] == frozenset({"/layout/spacing/line/mode"})


def test_union_arm_leaves_are_the_required_keys_not_the_tolerated_ones():
    """`auto` tolerates `value_mpt: const 0`; it is not a width to predict."""
    arms = ar.union_arm_leaves("table", "/layout/width")
    assert arms["auto"] == frozenset({"/layout/width/mode"})
    assert arms["absolute"] == frozenset({"/layout/width/mode", "/layout/width/value_mpt"})


def test_decode_typed_predicts_every_registered_family_pointer_of_the_node():
    """T4 (design §5.1/§10.1) widens this to the 2 `run`-owned colour
    pointers too (`/style/color`, `/style/highlight`) -- DEFERRED strings,
    not in `FAMILY`, decoded through `family_override`'s `PaletteHead`
    path instead of the generic loop this test otherwise covers."""
    from unflatten.model.typed_head_config import COLOR_POINTERS

    predictions = td.decode_typed(_Heads(), [_node("run")])
    expected = {
        p for (nt, p), _h in property_head_registry().items()
        if nt == "run" and (nt, p) in FAMILY
    }
    color_pointers = {p for nt, p in COLOR_POINTERS if nt == "run"}
    assert {p.pointer for p in predictions} == expected | color_pointers
    for p in predictions:
        if p.pointer in color_pointers:
            assert isinstance(p.value, str)
            continue
        family = FAMILY[("run", p.pointer)]
        if family == "enum":
            assert p.value in enum_domain("run", p.pointer)
        elif family == "boolean":
            assert isinstance(p.value, bool)
        else:
            assert isinstance(p.value, int) and not isinstance(p.value, bool)


@pytest.mark.parametrize(
    ("mode", "kept", "dropped"),
    [
        ("multiple", "/layout/spacing/line/multiplier_ppm", "/layout/spacing/line/value_mpt"),
        ("exact", "/layout/spacing/line/value_mpt", "/layout/spacing/line/multiplier_ppm"),
    ],
)
def test_decode_typed_keeps_only_the_active_union_arm(mode, kept, dropped):
    heads = _Heads()
    _force_mode(heads, "paragraph", "/layout/spacing/line", mode)

    pointers = {p.pointer: p.value for p in td.decode_typed(heads, [_node("paragraph")])}

    assert pointers["/layout/spacing/line/mode"] == mode
    assert kept in pointers
    assert dropped not in pointers


def test_decode_typed_skips_nodes_without_anchor():
    assert td.decode_typed(_Heads(), [_node("paragraph", anchor=False)]) == ()


def test_decode_typed_records_node_and_head():
    """`table:/columns/*/width_mpt` (T3, a star pointer) decodes to
    INDEXED pointers (`/columns/0/width_mpt`, ...) -- the registry keys
    the normalized `*` form, so the lookup below normalizes back before
    comparing (`normalize_pointer`, the same mechanism `s4_typed_loss`
    already uses)."""
    from unflatten.model.property_pointers import normalize_pointer

    predictions = td.decode_typed(_Heads(), [_node("table", local_id="n7")])
    assert predictions
    assert {p.local_node_id for p in predictions} == {"n7"}
    assert all(
        p.head_id == property_head_registry()[("table", normalize_pointer(p.pointer))]
        for p in predictions
    )


def _head(heads: _Heads, node_type: str, pointer: str):
    head_id = property_head_registry()[(node_type, pointer)]
    child = {h: c for c, h in cm.typed_head_children().items()}[head_id]
    return getattr(getattr(heads, child), cm._pointer_attribute(pointer))


@pytest.mark.parametrize(("bias", "expected"), [(3.0, True), (-3.0, False)])
def test_decode_typed_boolean_is_the_logit_sign(bias, expected):
    heads = _Heads()
    head = _head(heads, "paragraph", "/layout/pagination/keep_with_next")
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.fill_(bias)
    values = {p.pointer: p.value for p in td.decode_typed(heads, [_node("paragraph")])}
    assert values["/layout/pagination/keep_with_next"] is expected


def test_decode_typed_integer_undoes_the_dec032_scale():
    """1.5 learning units of a `_mpt` pointer = 15 000 millipoints (15 pt)."""
    heads = _Heads()
    head = _head(heads, "paragraph", "/layout/indent/left_mpt")
    with torch.no_grad():
        head.regression_head.weight.zero_()
        head.regression_head.bias.fill_(1.5)
    values = {p.pointer: p.value for p in td.decode_typed(heads, [_node("paragraph")])}
    assert values["/layout/indent/left_mpt"] == 15_000


@pytest.mark.parametrize(
    ("pointer", "expected"),
    [
        ("/layout/spacing/before_mpt", 0),  # schema minimum 0: clamped
        ("/layout/indent/first_line_mpt", 0),  # schema minimum 0: clamped
        ("/layout/indent/left_mpt", -15_000),  # schema allows negative: kept
    ],
)
def test_decode_typed_integer_is_projected_into_the_schema_range(pointer, expected):
    """25.9.: v15b decoded -762 for a spacing and -1317 for a first-line
    indent; the schema refused the whole page. An integer leaves decode
    inside its schema minimum/maximum."""
    heads = _Heads()
    head = _head(heads, "paragraph", pointer)
    with torch.no_grad():
        head.regression_head.weight.zero_()
        head.regression_head.bias.fill_(-1.5)
    values = {p.pointer: p.value for p in td.decode_typed(heads, [_node("paragraph")])}
    assert values[pointer] == expected


# --------------------------------------------------------- layout/tabs --
# T2 (design `spec-typed-heads-missing-families` §4.3/§10.1 T2): the
# `/layout/tabs` element COUNT is not registry-driven (`CARDINALITY_HEADS`
# in `typed_head_config`, not `property_head_registry`/`FAMILY`), so it is
# decoded through a SEPARATE step from the per-registered-pointer loop
# above -- these tests exercise that step in isolation.


def test_decode_typed_predicts_layout_tabs_count_for_paragraph():
    heads = _Heads()
    head = heads.expert_adapter_dense_heads.layout_tabs
    with torch.no_grad():
        head.linear.weight.zero_()
        bias = torch.full((head.linear.out_features,), -10.0)
        bias[3] = 10.0
        head.linear.bias.copy_(bias)

    values = {p.pointer: p.value for p in td.decode_typed(heads, [_node("paragraph")])}
    assert values["/layout/tabs"] == 3


def test_decode_typed_layout_tabs_count_records_the_dense_head_id():
    predictions = td.decode_typed(_Heads(), [_node("paragraph")])
    by_pointer = {p.pointer: p for p in predictions}
    assert by_pointer["/layout/tabs"].head_id == "expert_adapter.dense"
    assert by_pointer["/layout/tabs"].node_type == "paragraph"


def test_decode_typed_layout_tabs_count_is_a_plain_int_not_bool():
    predictions = td.decode_typed(_Heads(), [_node("paragraph")])
    (prediction,) = [p for p in predictions if p.pointer == "/layout/tabs"]
    assert isinstance(prediction.value, int)
    assert not isinstance(prediction.value, bool)


def test_decode_typed_does_not_predict_layout_tabs_for_a_non_paragraph_node():
    """`CARDINALITY_HEADS` names `paragraph` only -- a `run` node (which
    has no `/layout/tabs` concept at all) must get no such prediction."""
    predictions = td.decode_typed(_Heads(), [_node("run")])
    assert "/layout/tabs" not in {p.pointer for p in predictions}


def test_decode_typed_skips_layout_tabs_for_nodes_without_anchor():
    assert td.decode_typed(_Heads(), [_node("paragraph", anchor=False)]) == ()


# ------------------------------------------------------------- SlotHead --
# T3 (design §4.3/§10.1): the 5 `*`-pointer slot values decode as N (tabs,
# from T2's count head) or K (table/section, no count head) INDEXED
# pointers -- never the single un-indexed `*` pointer the pre-T3 head used.


def test_decode_typed_emits_exactly_n_indexed_tabs_slots_matching_the_count():
    """T2's count head predicts `N`; decode must emit indexed slots
    `0..N-1` for all three tabs leaf pointers, and NOTHING for `N..K-1`."""
    heads = _Heads()
    count_head = heads.expert_adapter_dense_heads.layout_tabs
    with torch.no_grad():
        count_head.linear.weight.zero_()
        bias = torch.full((count_head.linear.out_features,), -10.0)
        bias[2] = 10.0
        count_head.linear.bias.copy_(bias)

    predictions = td.decode_typed(heads, [_node("paragraph")])
    pointers = {p.pointer for p in predictions}
    for i in range(2):
        assert f"/layout/tabs/{i}/alignment" in pointers
        assert f"/layout/tabs/{i}/leader" in pointers
        assert f"/layout/tabs/{i}/position_mpt" in pointers
    assert "/layout/tabs/2/alignment" not in pointers
    assert "/layout/tabs/*/alignment" not in pointers


def test_decode_typed_tabs_pointer_set_matches_gold_for_the_corpus_fixture():
    """Fix loop 2 [should_fix]: `test_ast_builder.py`'s model-hypothesis
    oracle takes its predicted VALUES from `_gold_typed`, not from a real
    `decode_typed` run -- it cannot fail if `decode_typed` emitted the
    wrong pointer shape or count, since the link was only literal strings
    pinned by hand (`test_decode_typed_emits_exactly_n_indexed_tabs_slots_
    matching_the_count` above). This test closes that gap directly: force
    a REAL `decode_typed` run to predict `N=1` (the corpus fixture's own
    tab count) and assert its `/layout/tabs*` pointer SET is exactly the
    one `emit_property_labels` (the real dataset label emitter gold uses)
    produces for that fixture's paragraph -- not merely a value, the
    SHAPE `decode_typed` is responsible for."""
    canonical = _load_gold("valid/paragraph_with_tabs_and_line_break.json")
    labels = emit_property_labels(dict(canonical))
    nodes = _nodes_by_id(canonical)
    paragraph = next(n for n in nodes.values() if n["type"] == "paragraph")
    gold_typed = _gold_typed(paragraph, labels)
    expected_pointers = {
        pointer for pointer in gold_typed
        if pointer == "/layout/tabs" or pointer.startswith("/layout/tabs/")
    }
    assert expected_pointers == {
        "/layout/tabs", "/layout/tabs/0/alignment",
        "/layout/tabs/0/leader", "/layout/tabs/0/position_mpt",
    }, "fixture drifted from what this test assumes -- update the assertion, not the fixture"

    heads = _Heads()
    count_head = heads.expert_adapter_dense_heads.layout_tabs
    with torch.no_grad():
        count_head.linear.weight.zero_()
        bias = torch.full((count_head.linear.out_features,), -10.0)
        bias[1] = 10.0
        count_head.linear.bias.copy_(bias)

    predictions = td.decode_typed(heads, [_node("paragraph")])
    decoded_pointers = {
        p.pointer for p in predictions
        if p.pointer == "/layout/tabs" or p.pointer.startswith("/layout/tabs/")
    }
    assert decoded_pointers == expected_pointers


def test_decode_typed_zero_tabs_emits_no_indexed_slots():
    heads = _Heads()
    count_head = heads.expert_adapter_dense_heads.layout_tabs
    with torch.no_grad():
        count_head.linear.weight.zero_()
        bias = torch.full((count_head.linear.out_features,), -10.0)
        bias[0] = 10.0
        count_head.linear.bias.copy_(bias)

    predictions = td.decode_typed(heads, [_node("paragraph")])
    assert not any(p.pointer.startswith("/layout/tabs/") for p in predictions)


def test_decode_typed_table_columns_emits_every_k_slot_regardless_of_any_count():
    """`table:/columns/*/width_mpt` has no count head (design §4.1) -- ALL
    `K_TABLE_COLUMNS` slots are emitted, the builder's derivation trims
    them (U6/R10, `ast_builder.py`, unchanged)."""
    from unflatten.model.typed_head_config import K_TABLE_COLUMNS

    predictions = td.decode_typed(_Heads(), [_node("table")])
    pointers = {p.pointer for p in predictions}
    for i in range(K_TABLE_COLUMNS):
        assert f"/columns/{i}/width_mpt" in pointers
    assert f"/columns/{K_TABLE_COLUMNS}/width_mpt" not in pointers


def test_decode_typed_table_column_slot_records_the_table_plan_head_id():
    predictions = td.decode_typed(_Heads(), [_node("table")])
    by_pointer = {p.pointer: p for p in predictions}
    assert by_pointer["/columns/0/width_mpt"].head_id == "table_plan"


def test_decode_typed_section_widths_emits_every_k_slot():
    from unflatten.model.typed_head_config import K_SECTION_WIDTHS

    predictions = td.decode_typed(_Heads(), [_node("section")])
    pointers = {p.pointer for p in predictions}
    for i in range(K_SECTION_WIDTHS):
        assert f"/columns/widths_mpt/{i}" in pointers
    assert f"/columns/widths_mpt/{K_SECTION_WIDTHS}" not in pointers


def test_decode_typed_section_widths_emits_nothing_when_equal_width_predicted_true():
    """Design §10.1 T3: a section whose predicted `equal_width` is `true`
    emits NO `/columns/widths_mpt/*` slots at all -- matching the
    derivation (`section.columns.widths_mpt.length.v0`, `equal_width=true`
    ⇒ `[]`) instead of handing the builder `K_SECTION_WIDTHS` slots it
    would report as `discarded_inputs` for nothing (fix loop 1 should_fix
    4)."""
    heads = _Heads()
    equal_width_head = heads.expert_adapter_dense_heads.columns_equal_width
    with torch.no_grad():
        equal_width_head.linear.weight.zero_()
        equal_width_head.linear.bias.fill_(10.0)

    predictions = td.decode_typed(heads, [_node("section")])
    pointers = {p.pointer for p in predictions}
    assert not any(p.startswith("/columns/widths_mpt/") for p in pointers)
    # the boolean pointer itself is still decoded normally
    assert "/columns/equal_width" in pointers


def test_decode_typed_slot_value_reads_the_slots_own_parameters():
    """Slot 0 and slot 1 of the SAME pointer must decode independently --
    proof they read `head.slots[i]`, not one shared instance."""
    heads = _Heads()
    count_head = heads.expert_adapter_dense_heads.layout_tabs
    with torch.no_grad():
        count_head.linear.weight.zero_()
        bias = torch.full((count_head.linear.out_features,), -10.0)
        bias[2] = 10.0
        count_head.linear.bias.copy_(bias)
    alignment_head = heads.expert_adapter_dense_heads.layout_tabs_alignment
    domain = enum_domain("paragraph", "/layout/tabs/*/alignment")
    with torch.no_grad():
        alignment_head.slots[0].linear.weight.zero_()
        bias0 = torch.full((alignment_head.slots[0].linear.out_features,), -10.0)
        bias0[domain.index("left")] = 10.0
        alignment_head.slots[0].linear.bias.copy_(bias0)
        alignment_head.slots[1].linear.weight.zero_()
        bias1 = torch.full((alignment_head.slots[1].linear.out_features,), -10.0)
        bias1[domain.index("right")] = 10.0
        alignment_head.slots[1].linear.bias.copy_(bias1)

    values = {p.pointer: p.value for p in td.decode_typed(heads, [_node("paragraph")])}
    assert values["/layout/tabs/0/alignment"] == "left"
    assert values["/layout/tabs/1/alignment"] == "right"


# ---------------------------------------------------------------------------
# T4 (design §5.1/§9 R9/R11/§10.1 T4): the shared palette family and
# `borders_is_null` decode.
# ---------------------------------------------------------------------------


def _force_palette(heads: _Heads, node_type: str, pointer: str, label: str) -> None:
    from unflatten.model.candidate_model import _pointer_attribute as pa
    from unflatten.model.property_head_registry import head_for_pointer
    from unflatten.model.typed_head_config import NULLABLE_COLOR_POINTERS, palette_domain

    head_id = head_for_pointer(node_type, pointer)
    child = {h: c for c, h in cm.typed_head_children().items()}[head_id]
    head = getattr(getattr(heads, child), pa(pointer))
    nullable = (node_type, pointer) in NULLABLE_COLOR_POINTERS
    domain = palette_domain(nullable=nullable)
    with torch.no_grad():
        head.linear.weight.zero_()
        bias = torch.full((head.linear.out_features,), -10.0)
        bias[domain.index(label)] = 10.0
        head.linear.bias.copy_(bias)


def _force_borders_is_null(heads: _Heads, node_type: str, pointer: str, is_null: bool) -> None:
    from unflatten.model.candidate_model import _pointer_attribute as pa
    from unflatten.model.property_head_registry import head_for_pointer

    head_id = head_for_pointer(node_type, pointer)
    child = {h: c for c, h in cm.typed_head_children().items()}[head_id]
    head = getattr(getattr(heads, child), pa(pointer) + "_is_null")
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.fill_(5.0 if is_null else -5.0)


def test_decode_typed_run_style_color_never_emits_null():
    """R9, through the real decode path: `run:/style/color` has no `null`
    class, so 1000 random anchors can never decode it."""
    heads = _Heads()
    torch.manual_seed(0)
    for _ in range(1000):
        state = NodeState(
            local_node_id="n",
            slot_kind="opened_node",
            node_type="run",
            parent_local_node_id=None,
            open_event_index=0,
            anchor=torch.randn(_D) * 20,
        )
        predictions = td.decode_typed(heads, [state])
        value = next(p.value for p in predictions if p.pointer == "/style/color")
        assert value is not None and value != "null"


def test_decode_typed_run_style_highlight_null_class_is_json_null():
    """25.9.: the null class decoded as the STRING "null", which the schema
    refuses -- every paragraph/cell background and run highlight of v15b
    failed the strict build. The class means "no colour", i.e. `None`."""
    heads = _Heads()
    _force_palette(heads, "run", "/style/highlight", "null")
    values = {p.pointer: p.value for p in td.decode_typed(heads, [_node("run")])}
    assert values["/style/highlight"] is None


def test_decode_typed_palette_value_matches_forced_bias():
    heads = _Heads()
    _force_palette(heads, "run", "/style/color", "#FFFFFF")
    values = {p.pointer: p.value for p in td.decode_typed(heads, [_node("run")])}
    assert values["/style/color"] == "#FFFFFF"


def test_decode_typed_borders_is_null_true_writes_null_and_suppresses_all_12_leaves():
    heads = _Heads()
    _force_borders_is_null(heads, "paragraph", "/style/borders", True)
    predictions = td.decode_typed(heads, [_node("paragraph")])
    by_pointer = {p.pointer: p.value for p in predictions}
    assert by_pointer["/style/borders"] is None
    for side in ("top", "right", "bottom", "left"):
        for field in ("style", "width_mpt", "color"):
            assert f"/style/borders/{side}/{field}" not in by_pointer


def test_decode_typed_borders_is_null_false_emits_all_12_leaves():
    heads = _Heads()
    _force_borders_is_null(heads, "paragraph", "/style/borders", False)
    predictions = td.decode_typed(heads, [_node("paragraph")])
    by_pointer = {p.pointer: p.value for p in predictions}
    assert "/style/borders" not in by_pointer
    for side in ("top", "right", "bottom", "left"):
        for field in ("style", "width_mpt", "color"):
            assert f"/style/borders/{side}/{field}" in by_pointer


def test_decode_typed_borders_is_null_head_id_is_the_registry_head_id():
    from unflatten.model.property_head_registry import head_for_pointer

    heads = _Heads()
    predictions = td.decode_typed(heads, [_node("paragraph")])
    by_pointer = {p.pointer: p for p in predictions}
    assert by_pointer["/style/borders"].head_id == head_for_pointer("paragraph", "/style/borders")


from unflatten.model.typed_head_config import (  # noqa: E402
    COLOR_POINTERS as _COLOR_POINTERS,
)

#: A FIXED literal, deliberately NOT `typed_head_config.NULLABLE_COLOR_
#: POINTERS` -- if that set is mutated to wrongly include one of these 17,
#: this parametrization must still exercise that pointer's case (and fail
#: it), rather than silently shrinking to match the mutated code under
#: test.
_PINNED_NULLABLE_4 = frozenset(
    {
        ("run", "/style/highlight"),
        ("paragraph", "/style/background"),
        ("table", "/style/background"),
        ("cell", "/style/background"),
    }
)
_NON_NULLABLE_COLOR_POINTERS = sorted(set(_COLOR_POINTERS) - _PINNED_NULLABLE_4)


@pytest.mark.parametrize(("node_type", "pointer"), _NON_NULLABLE_COLOR_POINTERS)
def test_decode_typed_r9_non_nullable_color_pointer_never_emits_null(node_type, pointer):
    """R9, parametrized over all 17 non-nullable colour pointers (design
    §9): 1000 random anchors, none may decode `null` -- the domain
    STRUCTURALLY has no such class for these pointers. A border-side
    colour leaf may be legitimately ABSENT (its `borders_is_null` head
    decoded `True`, suppressing all 12 leaves) -- that is not `null`."""
    heads = _Heads()
    torch.manual_seed(0)
    for _ in range(1000):
        state = NodeState(
            local_node_id="n",
            slot_kind="opened_node",
            node_type=node_type,
            parent_local_node_id=None,
            open_event_index=0,
            anchor=torch.randn(_D) * 20,
        )
        predictions = td.decode_typed(heads, [state])
        values = [p.value for p in predictions if p.pointer == pointer]
        assert len(values) <= 1
        assert "null" not in values


@pytest.mark.parametrize(
    ("first_line", "hanging", "expected"),
    [
        (2.117, 5.222, (0, 31_050)),  # net -3.105 pt -> hanging
        (4.713, 2.405, (23_080, 0)),  # net +2.308 pt -> first line
        (1.0, 0.0, (10_000, 0)),  # only one set: unchanged
    ],
)
def test_decode_typed_first_line_and_hanging_are_never_both_nonzero(first_line, hanging, expected):
    """25.9.: v15b decoded first_line and hanging both non-zero on most
    paragraphs; the semantic validator refuses the page ("must not both be
    non-zero"). The pair is one signed first-line offset: net = first_line -
    hanging, positive stays first_line, negative becomes hanging."""
    heads = _Heads()
    for pointer, units in (("/layout/indent/first_line_mpt", first_line),
                           ("/layout/indent/hanging_mpt", hanging)):
        head = _head(heads, "paragraph", pointer)
        with torch.no_grad():
            head.regression_head.weight.zero_()
            head.regression_head.bias.fill_(units)
    values = {p.pointer: p.value for p in td.decode_typed(heads, [_node("paragraph")])}
    got = (values["/layout/indent/first_line_mpt"], values["/layout/indent/hanging_mpt"])
    assert got == expected


def test_decode_typed_omits_optional_section_objects_without_a_presence_head():
    """25.9.: every v15b page came out with line numbers in the margin and a
    page frame. `line_numbering` and `page_borders` are OPTIONAL section keys
    (absent = off, the ~98 % case); their leaf heads are supervised only where
    the object exists, and no head decides presence -- so decode emitted the
    leaves on every page and the builder built both objects. Until a presence
    head exists, decode omits them."""
    heads = _Heads()
    pointers = {p.pointer for p in td.decode_typed(heads, [_node("section")])}
    assert not any(p.startswith(("/line_numbering", "/page_borders")) for p in pointers)
    assert "/page/width_mpt" in pointers  # other section leaves still decode
