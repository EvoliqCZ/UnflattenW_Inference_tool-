"""Tests for `CandidateArchitectureVariant` -- W6-1, DEC-047."""

from __future__ import annotations

import pytest

from unflatten.model.candidate_architecture_variant import (
    CandidateArchitectureVariant,
    CandidateArchitectureVariantError,
    ExpertAdapterVariant,
    PostEncoderCompressorVariant,
    PreEncoderCompressorVariant,
    ReasoningVariant,
    is_default,
)
from unflatten.model.sparse_expert_adapter.manifest import (
    ExpertRole,
    SparseExpertAdapterManifest,
)
from unflatten.model.visual_compression.adaptive_v0 import AdaptiveVisualMemoryPolicy


def _sparse_manifest() -> SparseExpertAdapterManifest:
    return SparseExpertAdapterManifest(
        d_model=8,
        hidden_multiplier=2,
        layers=1,
        dropout=0.0,
        top_k=1,
        alpha_shared=1.0,
        specialist_roles=(ExpertRole("e0", "table_grid"),),
        insertion_point="node_level_bank",
    )


def _adaptive_policy() -> AdaptiveVisualMemoryPolicy:
    return AdaptiveVisualMemoryPolicy(
        policy_version="test-v0",
        retention_ratio={
            "protected": 1,
            "high": 2,
            "medium": 3,
            "low": 4,
            "uncertain": 2,
        },
    )


def test_default_variant_is_all_bypass_dense_off():
    variant = CandidateArchitectureVariant()
    assert variant.expert_adapter.mode == "dense"
    assert variant.reasoning.enabled is False
    assert variant.post_encoder_compressor.profile == "bypass"
    assert variant.pre_encoder_compressor.profile == "bypass"


def test_is_default_true_for_none_and_default_instance():
    assert is_default(None)
    assert is_default(CandidateArchitectureVariant())


def test_is_default_false_for_sparse_variant():
    variant = CandidateArchitectureVariant(
        expert_adapter=ExpertAdapterVariant(mode="sparse", sparse_manifest=_sparse_manifest())
    )
    assert not is_default(variant)


def test_dense_mode_with_a_manifest_is_refused():
    with pytest.raises(CandidateArchitectureVariantError, match="dense"):
        ExpertAdapterVariant(mode="dense", sparse_manifest=_sparse_manifest())


def test_sparse_mode_without_a_manifest_is_refused():
    with pytest.raises(CandidateArchitectureVariantError, match="sparse"):
        ExpertAdapterVariant(mode="sparse")


def test_unknown_expert_adapter_mode_is_refused():
    with pytest.raises(CandidateArchitectureVariantError):
        ExpertAdapterVariant(mode="moe_v2")


def test_reasoning_enabled_without_spec_id_is_refused():
    with pytest.raises(CandidateArchitectureVariantError, match="spec_id"):
        ReasoningVariant(enabled=True, attach_point="token")


def test_reasoning_disabled_with_spec_id_is_refused():
    with pytest.raises(CandidateArchitectureVariantError):
        ReasoningVariant(enabled=False, spec_id="reasoning.fixture_family.v0")


def test_reasoning_on_requires_sparse_expert_adapter():
    with pytest.raises(CandidateArchitectureVariantError, match="sparse"):
        CandidateArchitectureVariant(
            expert_adapter=ExpertAdapterVariant(mode="dense"),
            reasoning=ReasoningVariant(
                enabled=True, spec_id="reasoning.fixture_family.v0", attach_point="token"
            ),
        )


def test_reasoning_on_with_sparse_expert_adapter_is_accepted():
    variant = CandidateArchitectureVariant(
        expert_adapter=ExpertAdapterVariant(mode="sparse", sparse_manifest=_sparse_manifest()),
        reasoning=ReasoningVariant(
            enabled=True, spec_id="reasoning.fixture_family.v0", attach_point="token"
        ),
    )
    assert variant.reasoning.enabled


def test_post_encoder_adaptive_without_policy_is_refused():
    with pytest.raises(CandidateArchitectureVariantError, match="policy"):
        PostEncoderCompressorVariant(profile="adaptive_v0")


def test_post_encoder_bypass_with_policy_is_refused():
    with pytest.raises(CandidateArchitectureVariantError):
        PostEncoderCompressorVariant(profile="bypass", policy=_adaptive_policy())


def test_post_encoder_unknown_profile_is_refused():
    with pytest.raises(CandidateArchitectureVariantError):
        PostEncoderCompressorVariant(profile="experimental_x")


def test_pre_encoder_adaptive_without_policy_or_scout_is_refused():
    with pytest.raises(CandidateArchitectureVariantError, match="policy"):
        PreEncoderCompressorVariant(profile="adaptive_v0")


def test_pre_encoder_bypass_builds_bypass_compressor():
    from unflatten.model.visual_compression.pre_encoder import BypassPreEncoderCompressor

    variant = PreEncoderCompressorVariant()
    compressor = variant.build()
    assert isinstance(compressor, BypassPreEncoderCompressor)
