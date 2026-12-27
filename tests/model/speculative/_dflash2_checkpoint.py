"""Real DFlash 2 checkpoints for the loader and runtime tests (plan task 10).

The files are written by the real trainer function (``train_dflash2_offline``) so the manifest
carries exactly the fields the trainer puts there; a hand-written payload could invent a field
the trainer never writes. Three steps on two tiny pages: seconds on the CPU.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import events_vocab  # noqa: E402
from unflatten.model.speculative.dflash import DflashConfig  # noqa: E402
from unflatten.model.speculative.dflash2 import DFlash2Drafter  # noqa: E402
from unflatten.model.speculative.drafter_target import TargetIdentity  # noqa: E402

VOCAB, DIM, WINDOW, BLOCK, TOP_K = 16, 8, 5, 4, 3
TAPS = (0, 1, 2)
DECODE_HASH = "sha256:" + "3" * 64
LOSS = {
    "tv_weight": 0.5, "tv_top_k": 4, "selector_loss_weight": 0.7, "position_gamma": 4,
    "selector_warmup_ratio": 0.0, "selector_ramp_ratio": 0.0,
}


def identity(**overrides: Any) -> TargetIdentity:
    """Every field of the identity set to a distinct non-null string (a non-bypass visual
    profile with a compressor, a sparse pair): valid, and generic over fields added later."""
    values: dict[str, Any] = {f.name: f"v-{f.name}" for f in dataclasses.fields(TargetIdentity)}
    values["structural_vocabulary_hash"] = events_vocab.TOKEN_MAP_HASH
    values.update(overrides)
    return TargetIdentity(**values)


def bypass_identity(**overrides: Any) -> TargetIdentity:
    values: dict[str, Any] = {
        "checkpoint_sha256": "sha256:" + "a" * 64,
        "tokenizer_artifact_set_hash": "sha256:" + "b" * 64,
        "structural_vocabulary_hash": events_vocab.TOKEN_MAP_HASH,
        "visual_feature_tap": "pooler_output",
        "sparse_source_checkpoint_sha256": None,
        "sparse_conversion_artifact_hash": None,
        "visual_profile_id": "bypass",
        "compressor_sha256": None,
        "compression_ratio": None,
        "precision": "bf16",
    }
    values.update(overrides)
    return TargetIdentity(**values)


def config(**overrides: Any) -> DflashConfig:
    fields: dict[str, Any] = dict(
        hidden_dim=DIM, d_model=DIM, vocab_size=VOCAB, block_size=BLOCK, variant="dflash2",
        dspark_hidden_taps=TAPS, dspark_prefix_window=WINDOW, dspark_v2_n_layers=2,
        dspark_v2_n_heads=2, dspark_v2_n_kv_heads=1, dspark_v2_head_dim=4,
        dspark_v2_ffn_intermediate=6, dflash2_conv_kernel_size=2, dflash2_conv_group_size=2,
        dflash2_selector_rank=4, dflash2_selector_top_k=TOP_K,
        dflash2_factorizer_hidden_width=6,
    )
    fields.update(overrides)
    return DflashConfig(**fields)


def tables(seed: int = 5) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "embedding": torch.randn(VOCAB, DIM, generator=gen),
        "head_weight": torch.randn(VOCAB, DIM, generator=gen),
        "head_bias": torch.zeros(VOCAB),
    }


def drafter(*, seed: int = 3, cfg: DflashConfig | None = None, table_seed: int = 5):
    """A drafter whose selector and backbone are away from the identity init."""
    torch.manual_seed(seed)
    t = tables(table_seed)
    model = DFlash2Drafter(
        cfg or config(), frozen_token_embedding_weight=t["embedding"],
        frozen_output_head_weight=t["head_weight"], frozen_output_head_bias=t["head_bias"],
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("selector."):
                param.copy_(0.5 * torch.randn_like(param))
            elif param.dim() >= 2 or name == "mask_embedding":
                param.copy_(0.2 * torch.randn_like(param))
    return model


def rewrite(source: Path, destination: Path, edit) -> Path:
    """Copy a checkpoint with ``edit(payload)`` applied (it mutates the payload in place)."""
    payload = torch.load(source, map_location="cpu", weights_only=False)
    edit(payload)
    torch.save(payload, destination)
    return destination
