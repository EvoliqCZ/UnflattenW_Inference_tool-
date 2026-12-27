from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any, Final

import torch

from unflatten.model.visual_compression.grid_merge import GridMergeCompressor


WEIGHTS_FORMAT: Final = "unflatten.vc1-compressor-weights/v1"


class CompressorWeightsRefused(ValueError):
    """A compressor weights file is unreadable, altered, of another format or another parent."""


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_compressor_weights(
    path: Path | str,
    *,
    expected_sha256: str,
    expected_parent_sha256: str | None = None,
    device: str = "cpu",
) -> tuple[GridMergeCompressor, dict[str, Any]]:
    """Load a compressor weights file. The sha256 is checked before `torch.load` touches it."""
    path = Path(path)
    try:
        actual = _file_sha256(path)
    except OSError as exc:
        raise CompressorWeightsRefused(f"weights file {path} cannot be read: {exc}") from exc
    if actual != expected_sha256:
        raise CompressorWeightsRefused(
            f"weights file {path} has sha256 {actual}, expected {expected_sha256}"
        )
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError, ValueError) as exc:
        raise CompressorWeightsRefused(
            f"{path} is not a compressor weights file (cannot be read as plain tensors): {exc}"
        ) from exc
    if not isinstance(payload, dict) or set(payload) != {"format", "meta", "state_dict"}:
        raise CompressorWeightsRefused(f"{path} is not a compressor weights file")
    if payload["format"] != WEIGHTS_FORMAT:
        raise CompressorWeightsRefused(
            f"weights file format {payload['format']!r} is not {WEIGHTS_FORMAT!r}"
        )
    meta = payload["meta"]
    if expected_parent_sha256 is not None and (
        meta.get("parent_paired_checkpoint_sha256") != expected_parent_sha256
    ):
        raise CompressorWeightsRefused(
            f"weights file belongs to parent {meta.get('parent_paired_checkpoint_sha256')!r}, "
            f"not {expected_parent_sha256!r}"
        )
    compressor = GridMergeCompressor(
        meta["d_model"],
        stride=tuple(meta["stride"]),
        hidden=meta["hidden"],
        level_dims=meta["level_dims"],
    )
    try:
        compressor.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise CompressorWeightsRefused(
            f"{path}: state_dict does not fit the compressor its meta describes: {exc}"
        ) from exc
    return compressor.to(device), meta
