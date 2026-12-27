"""Tests for `sparse_expert_adapter.manifest` -- RFC004 §22.2-22.5."""

from __future__ import annotations

import pytest

from unflatten.model.sparse_expert_adapter.manifest import (
    ExpertRole,
    SparseExpertAdapterManifest,
    SparseExpertAdapterManifestError,
)


def _roles(*ids: str) -> tuple[ExpertRole, ...]:
    return tuple(ExpertRole(expert_id=i, logical_role="table_grid") for i in ids)


def _manifest(**overrides) -> SparseExpertAdapterManifest:
    kwargs = dict(
        d_model=8,
        hidden_multiplier=2,
        layers=1,
        dropout=0.0,
        top_k=2,
        alpha_shared=1.0,
        specialist_roles=_roles("e0", "e1", "e2"),
        insertion_point="node_level_bank",
        eligible_logical_roles_by_context={},
    )
    kwargs.update(overrides)
    return SparseExpertAdapterManifest(**kwargs)


def test_manifest_valid_construction_succeeds():
    manifest = _manifest()
    assert manifest.top_k == 2
    assert len(manifest.specialist_roles) == 3


def test_manifest_empty_specialist_roles_raises():
    with pytest.raises(SparseExpertAdapterManifestError, match="dense mode"):
        _manifest(specialist_roles=())


def test_manifest_duplicate_expert_id_raises():
    with pytest.raises(SparseExpertAdapterManifestError, match="unique"):
        _manifest(specialist_roles=_roles("e0", "e0"))


def test_manifest_top_k_too_large_raises():
    with pytest.raises(SparseExpertAdapterManifestError, match="top_k"):
        _manifest(top_k=99)


def test_manifest_top_k_zero_raises():
    with pytest.raises(SparseExpertAdapterManifestError, match="top_k"):
        _manifest(top_k=0)


def test_manifest_unknown_insertion_point_raises():
    with pytest.raises(SparseExpertAdapterManifestError, match="insertion_point"):
        _manifest(insertion_point="somewhere_else")


def test_manifest_unknown_eligibility_role_raises():
    with pytest.raises(SparseExpertAdapterManifestError, match="unknown logical roles"):
        _manifest(eligible_logical_roles_by_context={"TABLE_OPEN": frozenset({"image_resource"})})


def test_manifest_d_model_non_positive_raises():
    with pytest.raises(SparseExpertAdapterManifestError, match="d_model"):
        _manifest(d_model=0)


def test_manifest_layers_non_positive_raises():
    with pytest.raises(SparseExpertAdapterManifestError, match="layers"):
        _manifest(layers=0)


def test_eligibility_mask_for_unrestricted_context_is_all_true():
    manifest = _manifest()
    assert manifest.eligibility_mask_for_context(None) == (True, True, True)
    assert manifest.eligibility_mask_for_context("UNKNOWN_CONTEXT") == (True, True, True)


def test_eligibility_mask_for_restricted_context_filters_by_logical_role():
    roles = (
        ExpertRole("e0", "table_grid"),
        ExpertRole("e1", "text_ocr"),
        ExpertRole("e2", "table_grid"),
    )
    manifest = _manifest(
        specialist_roles=roles,
        eligible_logical_roles_by_context={"TABLE_OPEN": frozenset({"table_grid"})},
    )
    assert manifest.eligibility_mask_for_context("TABLE_OPEN") == (True, False, True)


def test_eligibility_mask_empty_role_set_makes_context_fully_ineligible():
    manifest = _manifest(eligible_logical_roles_by_context={"TEXT": frozenset()})
    assert manifest.eligibility_mask_for_context("TEXT") == (False, False, False)
