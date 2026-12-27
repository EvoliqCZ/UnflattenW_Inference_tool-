"""Serve a trained S6 sparse model (DEC-087 addendum K: the G2 winner is the MoE arm).

The S6 trainer builds its sparse arm with `s6_rl48_train.initialize_sparse_model`:
the Dense parent, its verified step-zero overlay, the training adapter class. Its
checkpoint then stores that model's whole `state_dict`. Serving repeats exactly
those steps on the loaded Dense parent and loads the trained state strictly, so the
served model is the one P1 and G2 measured -- without importing the trainer and
without a second copy of the model in memory.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch

from unflatten.model.candidate_loader import QwenCandidate
from unflatten.model.candidate_model import QwenDenseCandidateModel
from unflatten.model.sparse_expert_adapter.step0_conversion import load_step0_conversion
from unflatten.model.sparse_expert_adapter.expert_weights import TrainingSparseExpertAdapter


class SparseModelStateInvalid(ValueError):
    """A trained sparse state does not fit the model its overlay builds."""


def attach_trained_sparse_model(
    model: QwenDenseCandidateModel,
    *,
    candidate: QwenCandidate,
    overlay_dir: Path,
    state: Mapping[str, torch.Tensor],
) -> None:
    """Turn the loaded Dense parent `model` into the trained sparse model, in place.

    The overlay is verified against the parent by `load_step0_conversion` (content
    hash, weight checksum, Dense base fingerprint). Every tensor of `state` is then
    checked against the activated model -- same names, shapes, dtypes, all finite --
    before the strict load; on any refusal the model is returned to its Dense form."""
    conversion = json.loads((Path(overlay_dir) / "conversion.json").read_text(encoding="utf-8"))
    dense_variant = model.architecture_variant
    load_step0_conversion(
        model, overlay_dir, source_identity=conversion["source_identity"], candidate=candidate
    )
    activated = model.sparse_adapter
    assert activated is not None  # load_step0_conversion activates or raises
    model.sparse_adapter = TrainingSparseExpertAdapter.from_step0(activated)
    try:
        _check_state(model.state_dict(), state)
    except SparseModelStateInvalid:
        model.sparse_adapter = None
        model.architecture_variant = dense_variant
        raise
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval()


def _check_state(
    reference: Mapping[str, torch.Tensor], state: Mapping[str, torch.Tensor]
) -> None:
    if set(state) != set(reference):
        missing = sorted(set(reference) - set(state))[:3]
        extra = sorted(set(state) - set(reference))[:3]
        raise SparseModelStateInvalid(
            f"sparse state names do not match the model (missing {missing}, extra {extra})"
        )
    for name, original in reference.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.shape != original.shape:
            raise SparseModelStateInvalid(f"{name}: shape does not match the model")
        if value.dtype != original.dtype:
            raise SparseModelStateInvalid(f"{name}: dtype does not match the model")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise SparseModelStateInvalid(f"{name}: contains nonfinite values")
