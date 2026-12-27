"""`load_candidate_runtime(sparse_model_dir=...)`: the MoE grows from the loaded Dense parent."""

from __future__ import annotations

import json

import pytest
import torch

import unflatten.model.candidate_runtime as runtime_module
from unflatten.model import weights_file
from unflatten.model.candidate_loader import build_stub_qwen_candidate
from unflatten.model.candidate_runtime import DecodePolicy, RuntimeIdentityPin
from unflatten.model.quantization.quantize import QuantizationError
from unflatten.model.quantization.spec import QuantizationSpec


class _Reached(Exception):
    """Raised by the vision step: everything the test checks happened before it."""


class _Model:
    def __init__(self):
        self.loaded = []

    def load_state_dict(self, state, strict):
        self.loaded.append((dict(state), strict))


def _sha(tag: str) -> str:
    return "sha256:" + tag * 64


def _load(tmp_path, monkeypatch, *, sparse_model_dir=None, quantization=None):
    checkpoint = tmp_path / "checkpoint.weights.pt"
    checkpoint.write_bytes(b"ignored")
    (tmp_path / "lock.json").write_text(json.dumps({"components": []}))
    (tmp_path / "allowlist.json").write_text(json.dumps({}))
    candidate = build_stub_qwen_candidate(vocab_size=4)
    model = _Model()
    calls = []
    base_state = {"model_state_dict": {"w": torch.ones(1)}, "cache_identity": {}}
    tokenizer_hash = _sha("1")
    monkeypatch.setattr(runtime_module, "_load_verified_checkpoint", lambda *a, **k: base_state)
    monkeypatch.setattr(runtime_module, "verify_decode_bindings", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "runtime_level_router_policy", lambda state: None)
    monkeypatch.setattr(runtime_module, "require_runtime_deepstack_matches", lambda *a, **k: None)
    monkeypatch.setattr(
        runtime_module, "load_pinned_tokenizer", lambda **kwargs: (object(), tmp_path)
    )
    monkeypatch.setattr(
        runtime_module, "compute_tokenizer_artifact_set_hash", lambda *a, **k: tokenizer_hash
    )
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", lambda **kwargs: candidate)
    monkeypatch.setattr(runtime_module, "verify_runtime_identity", lambda **kwargs: kwargs["pin"])
    monkeypatch.setattr(runtime_module, "_build_locked_vocabulary", lambda **kwargs: object())
    monkeypatch.setattr(runtime_module, "build_candidate_model", lambda *a, **k: model)

    def attach(m, *, candidate, overlay_dir, state):
        calls.append((m, candidate, overlay_dir, state, len(m.loaded)))

    monkeypatch.setattr(runtime_module, "attach_trained_sparse_model", attach)

    def vision(*args, **kwargs):
        raise _Reached

    monkeypatch.setattr("transformers.AutoImageProcessor.from_pretrained", vision)
    with pytest.raises(_Reached):
        runtime_module.load_candidate_runtime(
            checkpoint_path=checkpoint,
            component_lock_path=tmp_path / "lock.json",
            allowlist_path=tmp_path / "allowlist.json",
            tokenizer_artifact_set_hash=tokenizer_hash,
            pin=RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha("c"), _sha("l")),
            device="cpu",
            decode_policy=DecodePolicy(
                loop_guard=None,
                max_steps=2,
                typed_decode=False,
                region_decode=False,
                selection_policy_hash=_sha("s"),
            ),
            caps_sha256_pin=_sha("a"),
            decode_steps_hard_ceiling=8192,
            sparse_model_dir=sparse_model_dir,
            **({"quantization": quantization} if quantization else {}),
        )
    return candidate, model, calls


def test_dense_load_never_builds_a_sparse_model(tmp_path, monkeypatch):
    _, model, calls = _load(tmp_path, monkeypatch)
    assert calls == []
    assert len(model.loaded) == 1


def test_sparse_load_grows_the_trained_moe_from_the_loaded_dense_parent(tmp_path, monkeypatch):
    sparse_dir = tmp_path / "sparse_model"
    sparse_dir.mkdir()
    trained = {"sparse_adapter.router.linear.weight": torch.full((2, 3), 0.5)}
    torch.save(trained, sparse_dir / "model.pt")

    candidate, model, calls = _load(tmp_path, monkeypatch, sparse_model_dir=sparse_dir)

    assert len(calls) == 1
    served, used_candidate, overlay_dir, state, base_loads_before = calls[0]
    assert served is model and used_candidate is candidate
    assert overlay_dir == sparse_dir
    assert base_loads_before == 1, "the Dense parent must be loaded before the MoE grows from it"
    assert model.loaded[0][1] is True
    assert set(state) == set(trained)
    assert torch.equal(state["sparse_adapter.router.linear.weight"], torch.full((2, 3), 0.5))


def test_sparse_load_is_refused_for_a_quantized_model_before_any_load(tmp_path, monkeypatch):
    sparse_dir = tmp_path / "sparse_model"
    sparse_dir.mkdir()
    monkeypatch.setattr(
        runtime_module,
        "_load_verified_checkpoint",
        lambda *a, **k: pytest.fail("checkpoint read before the precision refusal"),
    )
    spec = QuantizationSpec(decoder_precision="int8")
    with pytest.raises(QuantizationError, match="sparse"):
        runtime_module.load_candidate_runtime(
            checkpoint_path=tmp_path / "x.pt",
            component_lock_path=tmp_path / "lock.json",
            allowlist_path=tmp_path / "allowlist.json",
            tokenizer_artifact_set_hash=_sha("1"),
            pin=RuntimeIdentityPin("m", "stub", "stub", _sha("c"), _sha("l")),
            device="cpu",
            decode_policy=DecodePolicy(
                loop_guard=None,
                max_steps=2,
                typed_decode=False,
                region_decode=False,
                selection_policy_hash=_sha("s"),
            ),
            caps_sha256_pin=_sha("a"),
            decode_steps_hard_ceiling=8192,
            quantization=spec,
            sparse_model_dir=sparse_dir,
        )


def test_load_candidate_runtime_converted_sparse_model_gives_same_state(tmp_path, monkeypatch):
    sparse_dir = tmp_path / "sparse_model"
    sparse_dir.mkdir()
    trained = {"sparse_adapter.router.linear.weight": torch.full((2, 3), 0.5)}
    weights_file.save(trained, sparse_dir / "model.safetensors")

    _, _, calls = _load(tmp_path, monkeypatch, sparse_model_dir=sparse_dir)

    state = calls[0][3]
    assert set(state) == set(trained)
    assert torch.equal(state["sparse_adapter.router.linear.weight"], torch.full((2, 3), 0.5))
