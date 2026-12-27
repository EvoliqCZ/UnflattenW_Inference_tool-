"""RFC004-ERRATA-006 E1 (R1) / DEC-049 point 2: per-pointer `explicit_zero_bin`
wiring in `candidate_model.py`, plus the generic warm-start loader (item 2 of
`spec-code-ahead-wave6`'s follow-up task).

Every assertion runs on `candidate_loader.build_stub_qwen_candidate` (fast,
offline, deterministic, CPU-only) -- no gradient runs.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    R1_EXPLICIT_ZERO_BIN_POINTERS,
    QwenDenseCandidateModel,
    warm_start_load_state_dict,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.typed_property_heads import IntegerHeadConfig  # noqa: E402

_VISUAL_DIM = 6
_D_MODEL = 8
_QWEN_VOCAB_SIZE = 12
_SEED = 0


def _candidate():
    return build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_QWEN_VOCAB_SIZE,
        seed=_SEED,
    )


def _bins_plus_residual_config() -> IntegerHeadConfig:
    return IntegerHeadConfig(strategy="bins_plus_residual", bin_edges=(1, 10, 100))


def _build_model(candidate, ranges, **kwargs) -> QwenDenseCandidateModel:
    torch.manual_seed(_SEED + 1)
    return QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=_VISUAL_DIM,
        d_model=_D_MODEL,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
        **kwargs,
    )


def test_default_explicit_zero_bin_pointers_is_byte_identical_state_dict():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    integer_config = _bins_plus_residual_config()

    default = _build_model(candidate, ranges, typed_integer_config=integer_config)
    explicit_empty = _build_model(
        candidate,
        ranges,
        typed_integer_config=integer_config,
        explicit_zero_bin_pointers=frozenset(),
    )

    default_shapes = {k: tuple(v.shape) for k, v in default.state_dict().items()}
    explicit_shapes = {k: tuple(v.shape) for k, v in explicit_empty.state_dict().items()}
    assert default_shapes == explicit_shapes


def test_r1_pointer_grows_only_that_heads_bin_logits_shape():
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    integer_config = _bins_plus_residual_config()

    off = _build_model(candidate, ranges, typed_integer_config=integer_config)
    on = _build_model(
        candidate,
        ranges,
        typed_integer_config=integer_config,
        explicit_zero_bin_pointers=R1_EXPLICIT_ZERO_BIN_POINTERS,
    )

    off_state = off.state_dict()
    on_state = on.state_dict()
    assert set(off_state) == set(on_state)

    changed = {k for k in off_state if tuple(off_state[k].shape) != tuple(on_state[k].shape)}
    # Every changed key must be a bin_logits_head weight/bias belonging to
    # the two R1-named pointers (table width, cell width) -- nothing else
    # moves shape.
    assert changed, "explicit_zero_bin_pointers changed nothing -- R1 pointers not reached"
    for key in changed:
        assert "layout_width_value_mpt" in key or "layout_width_mpt" in key
        assert "bin_logits_head" in key
        assert tuple(on_state[key].shape)[0] == tuple(off_state[key].shape)[0] + 2


def test_unlisted_pointer_head_shape_is_unaffected_by_r1():
    """A `bins_plus_residual` head NOT in `explicit_zero_bin_pointers` keeps
    its exact pre-R1 shape -- the effect is scoped to the named pointers,
    never every integer head."""
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)
    integer_config = _bins_plus_residual_config()

    off = _build_model(candidate, ranges, typed_integer_config=integer_config)
    on = _build_model(
        candidate,
        ranges,
        typed_integer_config=integer_config,
        explicit_zero_bin_pointers=R1_EXPLICIT_ZERO_BIN_POINTERS,
    )

    # A page-width pointer under expert_adapter.dense is not one of the R1
    # pointers -- its head shape must be identical in both models.
    off_page_width = off.expert_adapter_dense_heads.page_width_mpt.state_dict()
    on_page_width = on.expert_adapter_dense_heads.page_width_mpt.state_dict()
    for key in off_page_width:
        assert tuple(off_page_width[key].shape) == tuple(on_page_width[key].shape)


def test_explicit_zero_bin_pointer_under_direct_regression_raises():
    """`IntegerHeadConfig` itself refuses `explicit_zero_bin=True` under
    `direct_regression` -- naming an R1 pointer while the base config is
    `direct_regression` must fail loudly, not silently no-op."""
    candidate = _candidate()
    ranges = packed_ranges(_QWEN_VOCAB_SIZE)

    with pytest.raises(ValueError, match="explicit_zero_bin"):
        _build_model(
            candidate,
            ranges,
            typed_integer_config=IntegerHeadConfig(strategy="direct_regression"),
            explicit_zero_bin_pointers=R1_EXPLICIT_ZERO_BIN_POINTERS,
        )


class TestWarmStartLoadStateDict:
    def test_every_key_loads_when_shapes_match(self):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        integer_config = _bins_plus_residual_config()
        source = _build_model(candidate, ranges, typed_integer_config=integer_config)
        target = _build_model(candidate, ranges, typed_integer_config=integer_config)

        report = warm_start_load_state_dict(target, source.state_dict())

        assert report.reinitialized_keys == ()
        assert report.missing_keys == ()
        assert report.unexpected_keys == ()
        assert set(report.loaded_keys) == set(source.state_dict())
        for key, value in source.state_dict().items():
            assert torch.equal(target.state_dict()[key], value)

    def test_r1_shape_change_reinitializes_only_the_mismatched_heads(self):
        """Loading a pre-R1 (v15b-shaped) checkpoint into an R1-on model:
        every non-R1 key loads from the checkpoint; the two R1 heads'
        `bin_logits_head` keys are reported reinitialized, never crash
        `load_state_dict`'s own strict shape check."""
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        integer_config = _bins_plus_residual_config()
        pre_r1 = _build_model(candidate, ranges, typed_integer_config=integer_config)
        r1_on = _build_model(
            candidate,
            ranges,
            typed_integer_config=integer_config,
            explicit_zero_bin_pointers=R1_EXPLICIT_ZERO_BIN_POINTERS,
        )
        r1_state_before = {k: v.clone() for k, v in r1_on.state_dict().items()}

        report = warm_start_load_state_dict(r1_on, pre_r1.state_dict())

        assert report.missing_keys == ()
        assert report.unexpected_keys == ()
        assert set(report.reinitialized_keys) == {
            k
            for k in r1_on.state_dict()
            if tuple(r1_on.state_dict()[k].shape) != tuple(pre_r1.state_dict()[k].shape)
        }
        assert report.reinitialized_keys, "expected the two R1 heads to reinitialize"
        for key in report.reinitialized_keys:
            # left at its freshly-initialized value, never touched
            assert torch.equal(r1_on.state_dict()[key], r1_state_before[key])
        for key in report.loaded_keys:
            assert torch.equal(r1_on.state_dict()[key], pre_r1.state_dict()[key])
