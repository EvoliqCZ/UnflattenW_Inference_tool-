"""`NativeEngine.load` grows the MoE of a bundle that carries one, like the worker does."""

from __future__ import annotations

from pathlib import Path

import pytest

from unflatten.model.quantization.spec import bf16_spec
from unflatten.service.engines import native


class _Reached(Exception):
    pass


def _load_kwargs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identities: dict) -> dict:
    seen: dict = {}
    monkeypatch.setattr(
        native,
        "verify_bundle",
        lambda bundle_dir, **kwargs: {
            "identities": {
                "tokenizer_artifact_set_hash": "sha256:" + "1" * 64,
                "loop_guard_v2_caps_sha256": "sha256:" + "4" * 64,
                **identities,
            }
        },
    )
    monkeypatch.setattr(
        native,
        "_load_decode_policy_block",
        lambda bundle_dir: {
            "decode": {
                "loop_guard": "v2",
                "max_steps": 4608,
                "typed_decode": True,
                "region_decode": True,
            },
            "selection_policy_hash": "sha256:" + "5" * 64,
        },
    )

    def fake_load(**kwargs):
        seen.update(kwargs)
        raise _Reached

    monkeypatch.setattr(native, "load_candidate_runtime", fake_load)
    with pytest.raises(_Reached):
        native.NativeEngine().load(
            tmp_path / "bundle",
            quantization=bf16_spec(),
            device="cpu",
            identity_pin=object(),
            decode_steps_hard_ceiling=8192,
        )
    return seen


def test_load_of_a_dense_bundle_passes_no_sparse_model(tmp_path, monkeypatch):
    assert "sparse_model_dir" not in _load_kwargs(tmp_path, monkeypatch, {})


def test_load_of_a_moe_bundle_passes_its_sparse_model(tmp_path, monkeypatch):
    seen = _load_kwargs(tmp_path, monkeypatch, {"sparse_model": {"source_step": 98000}})
    assert seen["sparse_model_dir"] == tmp_path / "bundle" / "sparse_model"
