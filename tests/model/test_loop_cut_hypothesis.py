"""`loop_cut.cut_hypothesis`: the hypothesis built from a
`DecodeMaxStepsExceeded`, without any decoder forward (RFC004-ERRATA-024)."""

from __future__ import annotations

import ast
import dataclasses
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import free_running_decode, loop_cut  # noqa: E402
from unflatten.model.candidate_runtime import CandidateRuntime  # noqa: E402
from unflatten.model.capability_profile import STANDALONE_V1_PROFILE_ID  # noqa: E402
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    DecodeMaxStepsExceeded,
    decode_free_running,
)
from unflatten.model.prediction_ir import InferenceScope, seal_fragment  # noqa: E402
from unflatten.model.speculative import decode_integration  # noqa: E402
from unflatten.service.model_runtime import DiagnosticModelRuntime  # noqa: E402
from unflatten.table_reader.shared import BaseWeightsUnusable  # noqa: E402

from .test_free_running_decode_loop_guard_v3 import (  # noqa: E402
    CC,
    CO,
    CONTROLLER,
    FB,
    HIGH,
    PC,
    PO,
    Q5,
    RN,
    RNC,
    RO,
    SO,
    TB,
    TE,
    TO,
    VOCAB,
    _PrefixModel,
    install,  # noqa: F401 -- fixture
)

_LEAD = [FB, SO, PO, RN, TB, *[Q5] * 40, TE, RNC, PC, TO, RO]
_CELL = [CO, PO, PC, CC]


def _table_loop_policy(prefix: tuple[int, ...]) -> list[int]:
    """A text paragraph, then a table row of empty cells forever."""
    if len(prefix) < len(_LEAD):
        return [_LEAD[len(prefix)]]
    return [_CELL[(len(prefix) - len(_LEAD)) % len(_CELL)]]


class _LoopingModel(_PrefixModel):
    node_visual_aligner = "aligner"

    def __init__(self) -> None:
        super().__init__(_table_loop_policy)
        self.visual_hidden = torch.tensor([[[7.0, 7.0]]])
        self.encode_step_calls = 0

    def encode_prefix_with_visual_hidden(self, batch):
        state, hidden = self.encode_prefix(batch)
        return state, hidden, self.visual_hidden

    def encode_step(self, state, new_token_id):
        self.encode_step_calls += 1
        return super().encode_step(state, new_token_id)


def _looping_failure(model: _LoopingModel, *, region_decode: bool = False):
    with pytest.raises(DecodeMaxStepsExceeded) as info:
        decode_free_running(
            model=model,
            controller=CONTROLLER,
            vocabulary=VOCAB,
            visual_features=torch.zeros(1, 1, 1),
            image_grid_thw=torch.tensor([[1, 1, 1]]),
            image_token_id=0,
            config=DecodeConfig(
                capability_profile_id=STANDALONE_V1_PROFILE_ID,
                max_steps=250,
                loop_guard="v3",
                loop_guard_v3_arm="r2",
                region_decode=region_decode,
            ),
        )
    return info.value


@pytest.fixture
def failure(install):  # noqa: F811
    install(text_free_unit_cap=HIGH, max_cells_per_row=HIGH, max_rows_per_table=HIGH)
    model = _LoopingModel()
    return model, _looping_failure(model)


def _cut(exc, model, *, typed_decode=False, region_decode=False, policy=None):
    return loop_cut.cut_hypothesis(
        exc,
        model=model,
        controller=CONTROLLER,
        vocabulary=VOCAB,
        capability_profile_id=STANDALONE_V1_PROFILE_ID,
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        typed_decode=typed_decode,
        region_decode=region_decode,
        policy=policy,
        decode_text=lambda ids: "slovo" * len(ids),
    )


def _event_index(state) -> int:
    indices = (state.open_event_index, state.leaf_event_index, state.resume_event_index)
    (index,) = [i for i in indices if i is not None]
    return index


def test_cut_hypothesis_looping_decode_returns_terminated_hypothesis_with_record(failure):
    model, exc = failure
    raw = _cut(exc, model)
    record = loop_cut.cut_record(raw)
    assert raw.terminated is True
    assert record["model_terminated"] is False
    assert record["cut_at"] + record["tokens_dropped"] == record["tokens_at_cap"] == 250
    assert record["policy_id"] == "loop-cut.v1"
    assert record["policy_sha256"] == loop_cut.load_loop_cut_policy().sha256
    assert len(raw.accepted_tokens) == record["cut_at"] + record["closers_appended"]
    assert [issue["kind"] for issue in raw.issues] == ["loop_guard_v3", "loop_cut"]
    seal_fragment(raw, InferenceScope())


def test_cut_hypothesis_with_v0_policy_records_v0(failure):
    model, exc = failure
    v0 = loop_cut.load_loop_cut_policy(loop_cut.POLICY_V0_PATH)
    record = loop_cut.cut_record(_cut(exc, model, policy=v0))
    assert (record["policy_id"], record["policy_sha256"]) == ("loop-cut.v0", v0.sha256)


def test_cut_record_uncut_hypothesis_returns_none():
    raw = SimpleNamespace(issues=({"kind": "loop_guard_v3"},))
    assert loop_cut.cut_record(raw) is None


def test_cut_hypothesis_node_states_keep_ids_and_anchors_of_the_prefix(failure):
    model, exc = failure
    raw = _cut(exc, model)
    cut_at = loop_cut.cut_record(raw)["cut_at"]
    prefix = [s for s in exc.node_states if _event_index(s) < cut_at]
    assert [s.local_node_id for s in raw.node_states] == [s.local_node_id for s in prefix]
    assert any(s.node_type == "table" for s in raw.node_states)
    for new, old in zip(raw.node_states, prefix):
        assert new.node_type == old.node_type
        assert new.anchor is old.anchor
        assert new.close_event_index is not None or new.slot_kind == "leaf"
        assert (new.close_event_index or 0) < len(raw.accepted_tokens)


def test_cut_hypothesis_calls_typed_and_region_heads_on_prefix_states_only(
    install,  # noqa: F811
    monkeypatch,
):
    install(text_free_unit_cap=HIGH, max_cells_per_row=HIGH, max_rows_per_table=HIGH)
    model = _LoopingModel()
    exc = _looping_failure(model, region_decode=True)
    typed_calls, region_calls = [], []

    def typed(seen_model, states):
        typed_calls.append((seen_model, states))
        return ("typed",)

    def regions(head, states, *, visual_hidden, image_grid_thw):
        region_calls.append((head, states, visual_hidden))
        return ("region",)

    monkeypatch.setattr(loop_cut, "decode_typed", typed)
    monkeypatch.setattr(loop_cut, "decode_regions", regions)
    steps_before = model.encode_step_calls
    raw = _cut(exc, model, typed_decode=True, region_decode=True)

    ((typed_model, typed_states),) = typed_calls
    ((head, region_states, visual_hidden),) = region_calls
    assert typed_model is model and head == "aligner"
    assert typed_states == raw.node_states and region_states == raw.node_states
    # `exc.visual_hidden[0]` is a new view object on every access
    assert torch.equal(visual_hidden, exc.visual_hidden[0])
    assert visual_hidden.data_ptr() == exc.visual_hidden.data_ptr()
    assert raw.typed_predictions == ("typed",) and raw.region_predictions == ("region",)
    assert model.encode_step_calls == steps_before


def test_cut_hypothesis_region_decode_without_visual_hidden_raises_refused(failure):
    model, exc = failure
    assert exc.visual_hidden is None
    with pytest.raises(loop_cut.LoopCutRefused) as info:
        _cut(exc, model, region_decode=True)
    assert info.value.reason == "visual_hidden_missing"


def test_cut_hypothesis_state_mismatch_raises_refused_anchor_missing(failure):
    model, exc = failure
    states = (dataclasses.replace(exc.node_states[0], anchor=None), *exc.node_states[1:])
    broken = DecodeMaxStepsExceeded("x", accepted_tokens=exc.accepted_tokens, node_states=states)
    with pytest.raises(loop_cut.LoopCutRefused) as info:
        _cut(broken, model)
    assert info.value.reason == "anchor_missing"


def test_cut_hypothesis_other_node_type_raises_refused_anchor_missing(failure):
    model, exc = failure
    states = (
        dataclasses.replace(exc.node_states[0], node_type="table"),
        *exc.node_states[1:],
    )
    broken = DecodeMaxStepsExceeded("x", accepted_tokens=exc.accepted_tokens, node_states=states)
    with pytest.raises(loop_cut.LoopCutRefused) as info:
        _cut(broken, model)
    assert info.value.reason == "anchor_missing"


def test_cut_hypothesis_is_deterministic(failure):
    model, exc = failure
    first, second = _cut(exc, model), _cut(exc, model)
    assert first.accepted_tokens == second.accepted_tokens
    assert first.issues == second.issues


def _imported_names(module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(Path(inspect.getsourcefile(module)).read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(alias.name for alias in node.names)
    return names


def test_decode_free_running_looping_page_still_raises(failure):
    _model, exc = failure
    assert len(exc.accepted_tokens) == 250
    for module in (free_running_decode, decode_integration):
        assert not [n for n in _imported_names(module) if "loop_cut" in n], module.__name__


def test_candidate_runtime_cut_at_loop_uses_the_runtime_controller_and_policy_flags(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        loop_cut, "cut_hypothesis", lambda exc, **kwargs: calls.append((exc, kwargs)) or "cut"
    )
    controller, grid, exc = object(), torch.tensor([[1, 2, 2]]), object()
    runtime = SimpleNamespace(
        model=object(),
        vocabulary=object(),
        capability_profile=SimpleNamespace(profile_id="profile"),
        decode_policy=SimpleNamespace(typed_decode=True, region_decode=False),
        _grammar_controller=lambda: controller,
        tokenizer=SimpleNamespace(decode=lambda ids: "text"),
    )
    prepared = SimpleNamespace(image_grid_thw=grid)

    assert CandidateRuntime.cut_at_loop(runtime, exc, prepared) == "cut"

    ((seen, kwargs),) = calls
    assert seen is exc
    assert kwargs.pop("image_grid_thw") is grid
    assert kwargs == {
        "model": runtime.model,
        "controller": controller,
        "vocabulary": runtime.vocabulary,
        "capability_profile_id": "profile",
        "typed_decode": True,
        "region_decode": False,
        "decode_text": runtime.tokenizer.decode,
    }


def test_diagnostic_model_runtime_cut_at_loop_delegates_only_with_original_weights():
    calls = []
    candidate = SimpleNamespace(cut_at_loop=lambda *args: calls.append(args) or "cut")
    runtime = DiagnosticModelRuntime(candidate)
    assert runtime.loop_cut_default is False
    assert runtime.cut_at_loop("exc", "prepared") == "cut"

    runtime.table_reader = SimpleNamespace(base_dirty=True)
    with pytest.raises(BaseWeightsUnusable):
        runtime.cut_at_loop("exc", "prepared")
    assert calls == [("exc", "prepared")]
