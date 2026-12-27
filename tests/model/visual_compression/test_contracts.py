"""Tests for the RFC004 §15.2 VisualCompressor data contracts."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.visual_compression.contracts import (  # noqa: E402
    BudgetReport,
    OriginalTokenAlignment,
    VisualMemory,
    retention_map_to_alignment,
)


def _memory(batch: int = 1, tokens: int = 4, d_model: int = 8) -> VisualMemory:
    return VisualMemory(
        tokens=torch.zeros((batch, tokens, d_model)),
        key_padding_mask=torch.zeros((batch, tokens), dtype=torch.bool),
        page_ordinals=torch.arange(batch, dtype=torch.long),
    )


def test_visual_memory_valid_shapes_construct() -> None:
    memory = _memory()
    assert memory.tokens.shape == (1, 4, 8)


def test_visual_memory_mask_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="key_padding_mask"):
        VisualMemory(
            tokens=torch.zeros((1, 4, 8)),
            key_padding_mask=torch.zeros((1, 3), dtype=torch.bool),
            page_ordinals=torch.zeros((1,), dtype=torch.long),
        )


def test_visual_memory_page_ordinals_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="page_ordinals"):
        VisualMemory(
            tokens=torch.zeros((1, 4, 8)),
            key_padding_mask=torch.zeros((1, 4), dtype=torch.bool),
            page_ordinals=torch.zeros((2,), dtype=torch.long),
        )


def test_budget_report_compression_ratio() -> None:
    report = BudgetReport(
        original_token_count=100,
        compressed_token_count=25,
        bypassed_region_count=0,
        policy_version="v0",
    )
    assert report.compression_ratio == 4.0


def test_budget_report_compressed_exceeds_original_raises() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        BudgetReport(
            original_token_count=10,
            compressed_token_count=11,
            bypassed_region_count=0,
            policy_version="v0",
        )


def test_budget_report_empty_policy_version_raises() -> None:
    with pytest.raises(ValueError, match="policy_version"):
        BudgetReport(
            original_token_count=10,
            compressed_token_count=10,
            bypassed_region_count=0,
            policy_version="",
        )


def test_retention_map_to_alignment_identity() -> None:
    alignment = retention_map_to_alignment(torch.arange(4, dtype=torch.long))
    assert alignment.original_token_count == 4
    assert alignment.compressed_index == (0, 1, 2, 3)
    assert alignment.original_indices == ((0,), (1,), (2,), (3,))


def test_retention_map_to_alignment_many_to_one_merge() -> None:
    alignment = retention_map_to_alignment(torch.tensor([0, 0, 1, 1], dtype=torch.long))
    assert alignment.compressed_index == (0, 1)
    assert alignment.original_indices == ((0, 1), (2, 3))


def test_original_token_alignment_orphan_raises() -> None:
    with pytest.raises(ValueError, match="orphans"):
        OriginalTokenAlignment(
            original_token_count=3, compressed_index=(0,), original_indices=((0, 1),)
        )


def test_original_token_alignment_double_claim_raises() -> None:
    with pytest.raises(ValueError, match="claimed by more than one"):
        OriginalTokenAlignment(
            original_token_count=2, compressed_index=(0, 1), original_indices=((0, 1), (1,))
        )
