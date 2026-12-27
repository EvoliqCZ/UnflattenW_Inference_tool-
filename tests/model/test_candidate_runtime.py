from __future__ import annotations

import hashlib
import io
import json

import pytest
import torch

from unflatten.model import candidate_runtime as runtime_module
from unflatten.model import composite_vocab, weights_file
from unflatten.model.candidate_backbone import build_stub_candidate_vision_backbone
from unflatten.model.candidate_loader import build_stub_qwen_candidate
from unflatten.model.candidate_runtime import (
    CandidateRuntime,
    CandidateRuntimeIdentityMismatch,
    DecodePolicy,
    RuntimeIdentityPin,
    build_candidate_model,
    verify_runtime_identity,
)
from unflatten.model.capability_profile import PRIMARY_S1_CAPABILITY_PROFILE
from unflatten.model.input_contract import (
    CoordinateTransform,
    ModelSafeInput,
    PagePlane,
    PhysicalScale,
    PixelValidityMask,
)
from unflatten.model.node_lifecycle import NodeState
from unflatten.model.prediction_ir import RawDocumentHypothesis


def _sha(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _checkpoint_bytes() -> bytes:
    stream = io.BytesIO()
    torch.save(
        {
            "model_state_dict": {"weight": torch.tensor([1.0])},
            "cache_identity": {"component_lock_hash": _sha(b"lock")},
        },
        stream,
    )
    return stream.getvalue()


def test_checkpoint_hash_is_verified_before_torch_load(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "candidate.pt"
    checkpoint_path.write_bytes(b"tampered pickle payload")
    calls = []

    def load_spy(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("unverified checkpoint reached torch.load")

    monkeypatch.setattr(runtime_module.torch, "load", load_spy)

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="SHA-256"):
        runtime_module._load_verified_checkpoint(
            checkpoint_path,
            expected_sha256=_sha(b"trusted checkpoint"),
            map_location=torch.device("cpu"),
        )

    assert calls == []


def test_checkpoint_load_uses_verified_bytes_not_reopened_path(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "candidate.pt"
    trusted = _checkpoint_bytes()
    checkpoint_path.write_bytes(trusted)
    real_load = torch.load
    observed = {}

    def load_spy(source, **kwargs):
        checkpoint_path.write_bytes(b"changed after verification")
        observed["source"] = source
        observed["weights_only"] = kwargs.get("weights_only")
        return real_load(source, **kwargs)

    monkeypatch.setattr(runtime_module.torch, "load", load_spy)

    state = runtime_module._load_verified_checkpoint(
        checkpoint_path,
        expected_sha256=_sha(trusted),
        map_location=torch.device("cpu"),
    )

    assert isinstance(observed["source"], io.BytesIO)
    assert observed["weights_only"] is True
    assert state["model_state_dict"]["weight"].item() == 1.0


def _allowlist(tokenizer_hash: str, *, allowed: list[int] | None = None) -> dict:
    return {
        "qwen_text_allowlist_schema_version": "1.0.0",
        "tokenizer_artifact_set_hash": tokenizer_hash,
        "native_vocab_size": 2,
        "allowed_native_ids": [0] if allowed is None else allowed,
        "denied": [{"native_id": 1, "reasons": ["special_token"]}],
        "classification_policy_version": "1.0.0",
        "control_text_check": "applied",
    }


def _text_lock(tokenizer_hash: str, allowlist: dict) -> dict:
    payload, _ = composite_vocab.build_composite_vocabulary(
        tokenizer_artifact_set_hash=tokenizer_hash,
        text_allowlist_hash=composite_vocab.qwen_text_allowlist_hash(allowlist),
        native_vocab_size=2,
    )
    return {
        "components": [
            {
                "kind": "composite_vocabulary",
                "semantic_hash": composite_vocab.composite_vocabulary_hash(payload),
            },
            {"kind": "text_tokenizer", "artifact_sha256": tokenizer_hash},
        ]
    }


def test_matching_allowlist_tokenizer_and_vocabulary_pin_builds_runtime_vocabulary():
    tokenizer_hash = "sha256:" + "1" * 64
    allowlist = _allowlist(tokenizer_hash)

    vocabulary = runtime_module._build_locked_vocabulary(
        component_lock=_text_lock(tokenizer_hash, allowlist),
        allowlist=allowlist,
        tokenizer_artifact_set_hash=tokenizer_hash,
        native_vocab_size=2,
    )

    assert vocabulary.tokenizer_artifact_set_hash == tokenizer_hash
    assert vocabulary.qwen_text_allowlist == frozenset({0})


def test_valid_but_substituted_allowlist_is_refused_by_vocabulary_pin():
    tokenizer_hash = "sha256:" + "1" * 64
    pinned = _allowlist(tokenizer_hash)
    substituted = _allowlist(tokenizer_hash, allowed=[0, 1])
    substituted["denied"] = []

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="vocabulary identity"):
        runtime_module._build_locked_vocabulary(
            component_lock=_text_lock(tokenizer_hash, pinned),
            allowlist=substituted,
            tokenizer_artifact_set_hash=tokenizer_hash,
            native_vocab_size=2,
        )


def test_wrong_tokenizer_identity_is_refused_before_vocabulary_construction(monkeypatch):
    tokenizer_hash = "sha256:" + "1" * 64
    allowlist = _allowlist(tokenizer_hash)
    calls = []
    monkeypatch.setattr(
        composite_vocab,
        "make_composite_vocabulary",
        lambda **kwargs: calls.append(kwargs),
    )

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="tokenizer identity"):
        runtime_module._build_locked_vocabulary(
            component_lock=_text_lock("sha256:" + "2" * 64, allowlist),
            allowlist=allowlist,
            tokenizer_artifact_set_hash=tokenizer_hash,
            native_vocab_size=2,
        )

    assert calls == []


def test_malformed_allowlist_json_fails_before_decoder_construction(tmp_path, monkeypatch):
    checkpoint = tmp_path / "candidate.pt"
    component_lock = tmp_path / "lock.json"
    allowlist = tmp_path / "allowlist.json"
    checkpoint.write_bytes(b"ignored")
    component_lock.write_text(json.dumps({"components": []}))
    allowlist.write_text('{"native_vocab_size":')
    candidate = build_stub_qwen_candidate(vocab_size=4)
    monkeypatch.setattr(runtime_module, "_load_verified_checkpoint", lambda *a, **k: {})
    tokenizer_hash = "sha256:" + "1" * 64
    monkeypatch.setattr(
        runtime_module,
        "load_pinned_tokenizer",
        lambda **kwargs: (object(), tmp_path),
    )
    monkeypatch.setattr(
        runtime_module,
        "compute_tokenizer_artifact_set_hash",
        lambda *args, **kwargs: tokenizer_hash,
    )
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", lambda **kwargs: candidate)
    monkeypatch.setattr(runtime_module, "verify_runtime_identity", lambda **kwargs: kwargs["pin"])
    monkeypatch.setattr(
        runtime_module,
        "build_candidate_model",
        lambda *a, **k: pytest.fail("malformed JSON reached decoder construction"),
    )
    pin = RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l"))
    decode_policy = DecodePolicy(
        loop_guard=None,
        max_steps=2,
        typed_decode=False,
        region_decode=False,
        selection_policy_hash=_sha(b"selection"),
    )

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="allowlist JSON"):
        runtime_module.load_candidate_runtime(
            checkpoint_path=checkpoint,
            component_lock_path=component_lock,
            allowlist_path=allowlist,
            tokenizer_artifact_set_hash=tokenizer_hash,
            pin=pin,
            device="cpu",
            decode_policy=decode_policy,
            caps_sha256_pin=_sha(b"caps"),
            decode_steps_hard_ceiling=8192,
        )


@pytest.mark.parametrize("kind", ["empty", "directory"])
def test_checkpoint_load_refuses_invalid_file_type_or_size(tmp_path, kind):
    checkpoint_path = tmp_path / "candidate.pt"
    if kind == "directory":
        checkpoint_path.mkdir()
    else:
        checkpoint_path.write_bytes(b"")

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="regular|empty"):
        runtime_module._load_verified_checkpoint(
            checkpoint_path,
            expected_sha256=_sha(b""),
            map_location=torch.device("cpu"),
        )


def test_runtime_identity_verifies_candidate_checkpoint_and_component_lock(monkeypatch):
    checkpoint = b"checkpoint bytes"
    component_lock = {"lock": "fixture"}
    lock_hash = _sha(b"component lock")
    monkeypatch.setattr(
        "unflatten.model.candidate_runtime.component_lock_hash", lambda value: lock_hash
    )
    monkeypatch.setattr(
        "unflatten.model.candidate_runtime.validate_exact_text_s1_component_lock", lambda value: []
    )
    candidate = build_stub_qwen_candidate()
    pin = RuntimeIdentityPin(
        model_id=candidate.model_id,
        revision="fixture-revision",
        attention_implementation="stub",
        checkpoint_sha256=_sha(checkpoint),
        component_lock_hash=lock_hash,
    )

    verified = verify_runtime_identity(
        candidate=candidate,
        loaded_revision="fixture-revision",
        checkpoint_bytes=checkpoint,
        checkpoint_state={"cache_identity": {"component_lock_hash": lock_hash}},
        component_lock=component_lock,
        pin=pin,
    )

    assert verified == pin


@pytest.mark.parametrize("mutated", ["candidate", "revision", "checkpoint", "lock"])
def test_runtime_identity_refuses_each_mismatched_component(monkeypatch, mutated):
    checkpoint = b"checkpoint bytes"
    component_lock = {"lock": "fixture"}
    lock_hash = _sha(b"component lock")
    monkeypatch.setattr(
        "unflatten.model.candidate_runtime.component_lock_hash", lambda value: lock_hash
    )
    monkeypatch.setattr(
        "unflatten.model.candidate_runtime.validate_exact_text_s1_component_lock", lambda value: []
    )
    candidate = build_stub_qwen_candidate()
    pin = RuntimeIdentityPin(
        model_id="wrong" if mutated == "candidate" else candidate.model_id,
        revision="wrong" if mutated == "revision" else "fixture-revision",
        attention_implementation="stub",
        checkpoint_sha256=_sha(b"wrong") if mutated == "checkpoint" else _sha(checkpoint),
        component_lock_hash=_sha(b"wrong") if mutated == "lock" else lock_hash,
    )

    with pytest.raises(CandidateRuntimeIdentityMismatch):
        verify_runtime_identity(
            candidate=candidate,
            loaded_revision="fixture-revision",
            checkpoint_bytes=checkpoint,
            checkpoint_state={"cache_identity": {"component_lock_hash": lock_hash}},
            component_lock=component_lock,
            pin=pin,
        )


def test_candidate_runtime_uses_native_vision_and_free_running_decode_contract():
    vision = build_stub_candidate_vision_backbone(vocab_size=12)
    candidate = vision.candidate
    model = build_candidate_model(candidate, torch.device("cpu"))
    allowlist = {
        "qwen_text_allowlist_schema_version": "1.0.0",
        "native_vocab_size": 12,
        "allowed_native_ids": [0],
    }
    vocabulary = composite_vocab.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "1" * 64,
        allowlist_payload=allowlist,
    )
    calls = []

    def decode_spy(**kwargs):
        calls.append(kwargs)
        return RawDocumentHypothesis(
            accepted_tokens=(1,),
            node_states=(
                NodeState(
                    local_node_id="n0",
                    slot_kind="opened_node",
                    node_type="document",
                    parent_local_node_id=None,
                ),
            ),
            terminated=True,
        )

    pin = RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l"))
    decode_policy = DecodePolicy(
        loop_guard=None,
        max_steps=17,
        typed_decode=True,
        region_decode=True,
        selection_policy_hash=_sha(b"selection"),
    )
    runtime = CandidateRuntime(
        candidate=candidate,
        vision=vision,
        model=model,
        vocabulary=vocabulary,
        decode_policy=decode_policy,
        identity=pin,
        capability_profile=PRIMARY_S1_CAPABILITY_PROFILE,
        tokenizer=object(),
        eval_cache_identity={"component_lock_hash": _sha(b"l")},
        component_lock_hash=_sha(b"l"),
        selection_policy_hash=_sha(b"selection"),
        decode_fn=decode_spy,
    )
    model_input = ModelSafeInput(
        planes=(PagePlane(0, 2, 2, b"\0" * 12),),
        masks=(PixelValidityMask(None),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale("known", 300),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )

    assert runtime.decode(model_input).terminated is True
    assert calls[0]["model"] is model
    assert calls[0]["vocabulary"] is vocabulary
    assert calls[0]["visual_features"].shape == (1, 4, candidate.hidden_size)
    assert calls[0]["config"].max_steps == 17
    assert calls[0]["config"].loop_guard is None
    assert calls[0]["config"].typed_decode is True
    assert calls[0]["config"].region_decode is True


def test_build_locked_vocabulary_accepts_the_semantic_hash_spelling_the_real_lock_writes():
    """26.9. service run: `component_lock.py` writes the text_tokenizer entry with
    `semantic_hash`; the runtime read only `artifact_sha256` and refused the
    v15 lock at the first real service start."""
    from unflatten.model import candidate_runtime as cr
    from unflatten.model.component_lock import text_tokenizer_identity

    lock = {"components": [{"kind": "text_tokenizer", "version": "1.0.0",
                            "semantic_hash": "sha256:" + "d" * 64}]}
    assert text_tokenizer_identity(lock) == "sha256:" + "d" * 64
    legacy = {"components": [{"kind": "text_tokenizer", "artifact_sha256": "sha256:" + "e" * 64}]}
    assert text_tokenizer_identity(legacy) == "sha256:" + "e" * 64
    with pytest.raises(KeyError):
        text_tokenizer_identity({"components": [{"kind": "text_tokenizer"}]})
    assert cr.text_tokenizer_identity is text_tokenizer_identity  # the runtime reads through it


def test_load_verified_checkpoint_converted_file_returns_same_state(tmp_path, monkeypatch):
    original = torch.load(io.BytesIO(_checkpoint_bytes()), weights_only=True)
    checkpoint_path = tmp_path / "candidate.safetensors"
    weights_file.save(original, checkpoint_path)
    monkeypatch.setattr(
        runtime_module.torch, "load", lambda *a, **k: pytest.fail("torch.load called")
    )

    state = runtime_module._load_verified_checkpoint(
        checkpoint_path,
        expected_sha256=_sha(checkpoint_path.read_bytes()),
        map_location=torch.device("cpu"),
    )

    assert state["cache_identity"] == original["cache_identity"]
    assert torch.equal(
        state["model_state_dict"]["weight"], original["model_state_dict"]["weight"]
    )


def test_load_verified_checkpoint_converted_file_under_original_pin_is_refused(
    tmp_path, monkeypatch
):
    original = _checkpoint_bytes()
    checkpoint_path = tmp_path / "candidate.safetensors"
    weights_file.save(torch.load(io.BytesIO(original), weights_only=True), checkpoint_path)
    # the pin is of the file on disk: the conversion table is not consulted
    monkeypatch.setitem(
        weights_file.SAFETENSORS_OF,
        hashlib.sha256(original).hexdigest(),
        hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(weights_file, "load", lambda *a, **k: pytest.fail("tensors read"))

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="SHA-256"):
        runtime_module._load_verified_checkpoint(
            checkpoint_path,
            expected_sha256=_sha(original),
            map_location=torch.device("cpu"),
        )
