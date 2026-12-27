"""Owner requirement 2026-09-27: precision/KV-cache plumbing through
`load_candidate_runtime`/`CandidateRuntime` -- the default path must stay
byte-identical, and a quantized load must go CPU-first (see
`docs/runs/quantization-rtx4070-2026-09-27.md`)."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch

from unflatten.model import candidate_runtime as runtime_module
from unflatten.model import composite_vocab
from unflatten.model.candidate_backbone import build_stub_candidate_vision_backbone
from unflatten.model.candidate_loader import build_stub_qwen_candidate
from unflatten.model.candidate_runtime import (
    CandidateRuntime,
    DecodePolicy,
    RuntimeIdentityPin,
    build_candidate_model,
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
from unflatten.model.quantization.kv_cache import Float8KVCache, Float8KVCacheChunked
from unflatten.model.quantization.quantize import (
    QuantizationError,
    decoder_module,
    vision_module,
)
from unflatten.model.quantization.spec import QuantizationSpec
from unflatten.model.speculative.static_kv_cache import StaticKVCache


def _sha(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _stub_load(tmp_path, monkeypatch, *, candidate):
    checkpoint = tmp_path / "candidate.pt"
    component_lock = tmp_path / "lock.json"
    allowlist_path = tmp_path / "allowlist.json"
    checkpoint.write_bytes(b"ignored")
    component_lock.write_text(json.dumps({"components": []}))
    allowlist_path.write_text(json.dumps({}))
    tokenizer_hash = "sha256:" + "1" * 64
    reference_model = build_candidate_model(candidate, torch.device("cpu"))
    monkeypatch.setattr(
        runtime_module,
        "_load_verified_checkpoint",
        lambda *a, **k: {
            "model_state_dict": reference_model.state_dict(),
            "cache_identity": {"component_lock_hash": _sha(b"l")},
        },
    )
    monkeypatch.setattr(
        runtime_module, "load_pinned_tokenizer", lambda **kwargs: (object(), tmp_path)
    )
    monkeypatch.setattr(
        runtime_module,
        "compute_tokenizer_artifact_set_hash",
        lambda *a, **k: tokenizer_hash,
    )
    monkeypatch.setattr(runtime_module, "verify_runtime_identity", lambda **kwargs: kwargs["pin"])
    monkeypatch.setattr(
        runtime_module,
        "_build_locked_vocabulary",
        lambda **kwargs: composite_vocab.make_composite_vocabulary(
            tokenizer_artifact_set_hash=tokenizer_hash,
            allowlist_payload={
                "qwen_text_allowlist_schema_version": "1.0.0",
                "native_vocab_size": candidate.vocab_size,
                "allowed_native_ids": [0],
            },
        ),
    )
    monkeypatch.setattr(
        runtime_module,
        "resolve_capability_profile_from_component_lock",
        lambda component_lock: PRIMARY_S1_CAPABILITY_PROFILE,
    )
    monkeypatch.setattr(runtime_module, "component_lock_hash", lambda lock: _sha(b"l"))

    class _FakeProcessor:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return object()

    monkeypatch.setattr(runtime_module, "build_candidate_model", build_candidate_model)

    import transformers

    monkeypatch.setattr(transformers, "AutoImageProcessor", _FakeProcessor, raising=False)

    class _FakeVisionBackbone:
        def __init__(self, *, candidate, processor, device):
            self.candidate = candidate

    monkeypatch.setattr(runtime_module, "CandidateVisionBackbone", _FakeVisionBackbone)

    return checkpoint, component_lock, allowlist_path, tokenizer_hash


def _pin(candidate):
    return RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l"))


def _decode_policy(*, region_decode: bool = False):
    return DecodePolicy(
        loop_guard=None,
        max_steps=2,
        typed_decode=False,
        region_decode=region_decode,
        selection_policy_hash=_sha(b"selection"),
    )


def test_default_precision_loads_candidate_directly_to_device_unchanged(tmp_path, monkeypatch):
    """`quantization=None` (default) must be byte-identical to before this
    parameter existed: `load_qwen_candidate` is called with the real
    `device`, never CPU-first, and neither `quantize_candidate` nor
    `_move_candidate_to_device` is ever called."""
    candidate = build_stub_qwen_candidate(vocab_size=8)
    checkpoint, component_lock, allowlist_path, tokenizer_hash = _stub_load(
        tmp_path, monkeypatch, candidate=candidate
    )
    seen_device = {}

    def fake_load_qwen_candidate(**kwargs):
        seen_device["device"] = kwargs["device"]
        return candidate

    monkeypatch.setattr(runtime_module, "load_qwen_candidate", fake_load_qwen_candidate)
    monkeypatch.setattr(
        runtime_module,
        "quantize_candidate",
        lambda *a, **k: pytest.fail("bf16 default must never quantize"),
    )
    monkeypatch.setattr(
        runtime_module,
        "_move_candidate_to_device",
        lambda *a, **k: pytest.fail("bf16 default must never move post-hoc"),
    )

    runtime = runtime_module.load_candidate_runtime(
        checkpoint_path=checkpoint,
        component_lock_path=component_lock,
        allowlist_path=allowlist_path,
        tokenizer_artifact_set_hash=tokenizer_hash,
        pin=_pin(candidate),
        device="cpu",
        decode_policy=_decode_policy(),
        caps_sha256_pin=_sha(b"caps"),
        decode_steps_hard_ceiling=8192,
    )

    assert seen_device["device"] == "cpu"
    assert runtime.kv_cache_dtype == "bf16"
    assert runtime.decoder_precision == "bf16"


def test_load_candidate_runtime_records_the_decoder_precision_of_the_spec(tmp_path, monkeypatch):
    """A speculative drafter is bound against this value (it is not the identity a caller
    passes), so it must be the precision the candidate was actually quantized to."""
    candidate = build_stub_qwen_candidate(vocab_size=8)
    checkpoint, component_lock, allowlist_path, tokenizer_hash = _stub_load(
        tmp_path, monkeypatch, candidate=candidate
    )
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", lambda **kwargs: candidate)
    monkeypatch.setattr(runtime_module, "quantize_candidate", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "_move_candidate_to_device", lambda *a, **k: None)

    runtime = runtime_module.load_candidate_runtime(
        checkpoint_path=checkpoint,
        component_lock_path=component_lock,
        allowlist_path=allowlist_path,
        tokenizer_artifact_set_hash=tokenizer_hash,
        pin=_pin(candidate),
        device="cpu",
        decode_policy=_decode_policy(),
        caps_sha256_pin=_sha(b"caps"),
        decode_steps_hard_ceiling=8192,
        quantization=QuantizationSpec(decoder_precision="int8", kv_cache_dtype="fp8"),
    )

    assert runtime.decoder_precision == "int8"


def test_load_candidate_runtime_default_kv_cache_mode_is_bf16_dynamic(tmp_path, monkeypatch):
    """`kv_cache_mode` (owner requirement 2026-09-28, the single switch
    replacing `allow_fp8_kv_cache_on_region_decode` and the earlier
    `fp8_kv_cache_mode`) must default to `"bf16_dynamic"` --
    `load_candidate_runtime`'s own signature default, not just
    `CandidateRuntime`'s -- so an unmodified caller keeps today's effective
    behaviour (no `initial_cache_factory` at all) unchanged."""
    candidate = build_stub_qwen_candidate(vocab_size=8)
    checkpoint, component_lock, allowlist_path, tokenizer_hash = _stub_load(
        tmp_path, monkeypatch, candidate=candidate
    )
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", lambda **kwargs: candidate)

    runtime = runtime_module.load_candidate_runtime(
        checkpoint_path=checkpoint,
        component_lock_path=component_lock,
        allowlist_path=allowlist_path,
        tokenizer_artifact_set_hash=tokenizer_hash,
        pin=_pin(candidate),
        device="cpu",
        decode_policy=_decode_policy(),
        caps_sha256_pin=_sha(b"caps"),
        decode_steps_hard_ceiling=8192,
    )

    assert runtime.kv_cache_mode == "bf16_dynamic"


def test_load_candidate_runtime_threads_explicit_chunked_mode(tmp_path, monkeypatch):
    candidate = build_stub_qwen_candidate(vocab_size=8)
    checkpoint, component_lock, allowlist_path, tokenizer_hash = _stub_load(
        tmp_path, monkeypatch, candidate=candidate
    )
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", lambda **kwargs: candidate)
    monkeypatch.setattr(runtime_module, "quantize_candidate", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "_move_candidate_to_device", lambda *a, **k: None)

    runtime = runtime_module.load_candidate_runtime(
        checkpoint_path=checkpoint,
        component_lock_path=component_lock,
        allowlist_path=allowlist_path,
        tokenizer_artifact_set_hash=tokenizer_hash,
        pin=_pin(candidate),
        device="cpu",
        decode_policy=_decode_policy(),
        caps_sha256_pin=_sha(b"caps"),
        decode_steps_hard_ceiling=8192,
        quantization=QuantizationSpec(kv_cache_dtype="fp8"),
        kv_cache_mode="fp8_chunked",
    )

    assert runtime.kv_cache_mode == "fp8_chunked"


def test_move_candidate_to_device_moves_decoder_vision_and_embeddings():
    candidate = build_stub_qwen_candidate(vocab_size=8)
    runtime_module._move_candidate_to_device(candidate, torch.device("cpu"))
    assert next(decoder_module(candidate).parameters()).device.type == "cpu"
    assert next(vision_module(candidate).parameters()).device.type == "cpu"
    assert candidate.embed_tokens.weight.device.type == "cpu"
    assert candidate.lm_head_weight.device.type == "cpu"


def test_move_candidate_to_device_rebuilds_patch_embed_closure_on_new_device():
    """Real-hardware finding 2026-09-27: a CPU-first `load_qwen_candidate`
    load lets `optimize_patch_embed` bake a matmul closure over CPU
    `conv.weight`/`conv.bias`; a later `.to(device)` moves the conv
    module's own parameters but NOT that already-built closure, and the
    next real forward pass fails with a cross-device matmul. Cover it with
    a fake `nn.Conv2d`-shaped patch embed so this stays a fast CPU-only
    test: `optimize_patch_embed` must be observed running again, over the
    module `_move_candidate_to_device` actually moved, not merely present
    somewhere in `unflatten.model.patch_embed`."""
    from torch import nn

    candidate = build_stub_qwen_candidate(vocab_size=8)
    calls = []
    real_optimize = runtime_module.optimize_patch_embed

    def spy(tower: nn.Module) -> bool:
        calls.append(tower)
        return real_optimize(tower)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runtime_module, "optimize_patch_embed", spy)
        runtime_module._move_candidate_to_device(candidate, torch.device("cpu"))

    assert calls == [vision_module(candidate)]


def test_candidate_runtime_fp8_full_mode_seeds_decode_with_float8kvcache():
    """`kv_cache_dtype="fp8"` ALONE is not enough -- `kv_cache_mode` must
    explicitly opt in to `"fp8_full"` (owner requirement 2026-09-28: the
    single switch replacing both `allow_fp8_kv_cache_on_region_decode` and
    the earlier `fp8_kv_cache_mode`)."""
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
    decode_policy = _decode_policy()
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
        kv_cache_dtype="fp8",
        kv_cache_mode="fp8_full",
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

    runtime.decode(model_input)

    assert calls[0]["initial_cache_factory"] is Float8KVCache


def test_candidate_runtime_fp8_chunked_mode_seeds_decode_with_chunked_class():
    """2026-09-28 owner requirement: `kv_cache_mode="fp8_chunked"` is the
    explicit opt-in that selects `Float8KVCacheChunked` instead of the
    deployed `Float8KVCache` -- `"fp8_full"` (previous test) is unchanged."""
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
    runtime = CandidateRuntime(
        candidate=candidate,
        vision=vision,
        model=model,
        vocabulary=vocabulary,
        decode_policy=_decode_policy(),
        identity=pin,
        capability_profile=PRIMARY_S1_CAPABILITY_PROFILE,
        tokenizer=object(),
        eval_cache_identity={"component_lock_hash": _sha(b"l")},
        component_lock_hash=_sha(b"l"),
        selection_policy_hash=_sha(b"selection"),
        decode_fn=decode_spy,
        kv_cache_dtype="fp8",
        kv_cache_mode="fp8_chunked",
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

    runtime.decode(model_input)

    assert calls[0]["initial_cache_factory"] is Float8KVCacheChunked


def test_candidate_runtime_default_kv_cache_mode_is_bf16_dynamic():
    assert CandidateRuntime.__dataclass_fields__["kv_cache_mode"].default == "bf16_dynamic"


def test_candidate_runtime_bf16_kv_cache_passes_no_factory():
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
    runtime = CandidateRuntime(
        candidate=candidate,
        vision=vision,
        model=model,
        vocabulary=vocabulary,
        decode_policy=_decode_policy(),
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

    runtime.decode(model_input)

    assert calls[0]["initial_cache_factory"] is None


def _build_region_decode_runtime(decode_spy, *, kv_cache_mode: str):
    """Shared setup for the region_decode + `kv_cache_mode` opt-in tests
    below -- identical to the two runtime builders above, but with
    `region_decode=True` and the unified mode switch."""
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
    pin = RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l"))
    return CandidateRuntime(
        candidate=candidate,
        vision=vision,
        model=model,
        vocabulary=vocabulary,
        decode_policy=_decode_policy(region_decode=True),
        identity=pin,
        capability_profile=PRIMARY_S1_CAPABILITY_PROFILE,
        tokenizer=object(),
        eval_cache_identity={"component_lock_hash": _sha(b"l")},
        component_lock_hash=_sha(b"l"),
        selection_policy_hash=_sha(b"selection"),
        decode_fn=decode_spy,
        kv_cache_dtype="fp8",
        kv_cache_mode=kv_cache_mode,
    )


def _decode_spy_and_calls():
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

    return decode_spy, calls


def test_region_decode_fp8_without_opt_in_uses_bf16_dynamic_cache(caplog):
    """Owner requirement 2026-09-28 (`docs/runs/dspark-rehearsal-2026-09-27.md`
    §22-§23): the region_decode plumbing fix that lets `initial_cache_factory`
    actually reach `encode_prefix_with_visual_hidden` must NOT, by itself,
    switch a `kv_cache_dtype="fp8"` service runtime from bf16 `DynamicCache`
    to `Float8KVCache` on the region_decode path -- that path never got the
    factory before the plumbing fix, so its EFFECTIVE behaviour was always
    bf16, regardless of the `"fp8"` label. Default `kv_cache_mode`
    (`"bf16_dynamic"`) must preserve that effective behaviour and say so via
    `kv_cache_effective()`/a log line, not just silently keep the old
    numbers -- this is the single switch that replaces the earlier
    `allow_fp8_kv_cache_on_region_decode` bool: `kv_cache_dtype="fp8"` alone
    no longer implies any fp8 backend, on region_decode or otherwise, unless
    `kv_cache_mode` explicitly opts in (see the two tests below)."""
    decode_spy, calls = _decode_spy_and_calls()
    runtime = _build_region_decode_runtime(decode_spy, kv_cache_mode="bf16_dynamic")
    assert runtime.kv_cache_effective() == "bf16_dynamic"

    model_input = ModelSafeInput(
        planes=(PagePlane(0, 2, 2, b"\0" * 12),),
        masks=(PixelValidityMask(None),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale("known", 300),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )
    with caplog.at_level("INFO"):
        runtime.decode(model_input)

    assert calls[0]["initial_cache_factory"] is None
    assert any("kv_cache_effective=bf16_dynamic" in message for message in caplog.messages)


def test_region_decode_fp8_full_opt_in_uses_float8kvcache():
    decode_spy, calls = _decode_spy_and_calls()
    runtime = _build_region_decode_runtime(decode_spy, kv_cache_mode="fp8_full")
    assert runtime.kv_cache_effective() == "fp8_full"

    model_input = ModelSafeInput(
        planes=(PagePlane(0, 2, 2, b"\0" * 12),),
        masks=(PixelValidityMask(None),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale("known", 300),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )
    runtime.decode(model_input)

    assert calls[0]["initial_cache_factory"] is Float8KVCache


def test_region_decode_fp8_chunked_opt_in_uses_chunked_class():
    decode_spy, calls = _decode_spy_and_calls()
    runtime = _build_region_decode_runtime(decode_spy, kv_cache_mode="fp8_chunked")
    assert runtime.kv_cache_effective() == "fp8_chunked"

    model_input = ModelSafeInput(
        planes=(PagePlane(0, 2, 2, b"\0" * 12),),
        masks=(PixelValidityMask(None),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale("known", 300),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )
    runtime.decode(model_input)

    assert calls[0]["initial_cache_factory"] is Float8KVCacheChunked


def test_kv_cache_mode_fp8_requires_fp8_dtype_or_downgrades_to_bf16_dynamic():
    """An `fp8_full`/`fp8_chunked` mode request against a bf16-precision
    bundle (`kv_cache_dtype != "fp8"`) must downgrade to `"bf16_dynamic"` --
    the bundle's own `QuantizationSpec` pin says whether it was ever
    quantized for an fp8 KV cache at all, `kv_cache_mode` cannot override
    that."""
    decode_spy, calls = _decode_spy_and_calls()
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
    pin = RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l"))
    runtime = CandidateRuntime(
        candidate=candidate,
        vision=vision,
        model=model,
        vocabulary=vocabulary,
        decode_policy=_decode_policy(region_decode=False),
        identity=pin,
        capability_profile=PRIMARY_S1_CAPABILITY_PROFILE,
        tokenizer=object(),
        eval_cache_identity={"component_lock_hash": _sha(b"l")},
        component_lock_hash=_sha(b"l"),
        selection_policy_hash=_sha(b"selection"),
        decode_fn=decode_spy,
        kv_cache_dtype="bf16",
        kv_cache_mode="fp8_full",
    )
    assert runtime.kv_cache_effective() == "bf16_dynamic"
    model_input = ModelSafeInput(
        planes=(PagePlane(0, 2, 2, b"\0" * 12),),
        masks=(PixelValidityMask(None),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale("known", 300),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )
    runtime.decode(model_input)
    assert calls[0]["initial_cache_factory"] is None


def test_kv_cache_mode_static_seeds_decode_with_a_capacity_sized_static_cache():
    """`"static"` needs no `kv_cache_dtype == "fp8"` precondition -- it
    stores full-precision K/V in a preallocated buffer, no quantization."""
    decode_spy, calls = _decode_spy_and_calls()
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
    pin = RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l"))
    decode_policy = _decode_policy()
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
        kv_cache_mode="static",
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

    prepared = runtime.extract(model_input)
    # The KV prefix is `[document context][visual block][BOS]`
    # (`QwenDenseCandidateModel._merge_inputs`): the 4 document-context summary
    # tokens are in the cache too. Without them a page that runs to
    # `max_steps` overflows the buffer on its last 4 steps and fails as
    # `StaticKVCacheCapacityExceeded` (service: INTERNAL_ERROR) instead of
    # `DecodeMaxStepsExceeded` (MODEL_DECODE_MAX_STEPS).
    assert model.document_context_encoder.context_tokens == 4
    expected_capacity = 4 + prepared.visual_features.shape[1] + 1 + decode_policy.max_steps

    runtime.decode(model_input)

    factory = calls[0]["initial_cache_factory"]
    assert factory is not None
    cache = factory()
    assert isinstance(cache, StaticKVCache)
    assert cache._capacity == expected_capacity


def test_kv_cache_mode_static_with_chunked_prefill_downgrades_to_bf16_dynamic(caplog):
    """`encode_prefix`/`encode_prefix_with_visual_hidden` refuse
    `initial_cache` together with `prefill_chunk_tokens`. A bundle whose
    decode policy opts into chunked prefill must therefore not get a static
    cache -- otherwise every page of that bundle fails -- it falls back to
    today's dynamic cache and says so."""
    decode_spy, calls = _decode_spy_and_calls()
    vision = build_stub_candidate_vision_backbone(vocab_size=12)
    candidate = vision.candidate
    model = build_candidate_model(candidate, torch.device("cpu"))
    vocabulary = composite_vocab.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "1" * 64,
        allowlist_payload={
            "qwen_text_allowlist_schema_version": "1.0.0",
            "native_vocab_size": 12,
            "allowed_native_ids": [0],
        },
    )
    runtime = CandidateRuntime(
        candidate=candidate,
        vision=vision,
        model=model,
        vocabulary=vocabulary,
        decode_policy=DecodePolicy(
            loop_guard=None,
            max_steps=2,
            typed_decode=False,
            region_decode=False,
            selection_policy_hash=_sha(b"selection"),
            prefill_chunk_tokens=64,
        ),
        identity=RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l")),
        capability_profile=PRIMARY_S1_CAPABILITY_PROFILE,
        tokenizer=object(),
        eval_cache_identity={"component_lock_hash": _sha(b"l")},
        component_lock_hash=_sha(b"l"),
        selection_policy_hash=_sha(b"selection"),
        decode_fn=decode_spy,
        kv_cache_mode="static",
    )
    assert runtime.kv_cache_effective() == "bf16_dynamic"
    model_input = ModelSafeInput(
        planes=(PagePlane(0, 2, 2, b"\0" * 12),),
        masks=(PixelValidityMask(None),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale("known", 300),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )
    with caplog.at_level("INFO"):
        runtime.decode(model_input)
    assert calls[0]["initial_cache_factory"] is None
    assert "kv_cache_effective=bf16_dynamic" in caplog.text


def _static_graph_runtime(decode_spy, *, decode_policy):
    vision = build_stub_candidate_vision_backbone(vocab_size=12)
    candidate = vision.candidate
    model = build_candidate_model(candidate, torch.device("cpu"))
    vocabulary = composite_vocab.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "1" * 64,
        allowlist_payload={
            "qwen_text_allowlist_schema_version": "1.0.0",
            "native_vocab_size": 12,
            "allowed_native_ids": [0],
        },
    )
    return CandidateRuntime(
        candidate=candidate,
        vision=vision,
        model=model,
        vocabulary=vocabulary,
        decode_policy=decode_policy,
        identity=RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l")),
        capability_profile=PRIMARY_S1_CAPABILITY_PROFILE,
        tokenizer=object(),
        eval_cache_identity={"component_lock_hash": _sha(b"l")},
        component_lock_hash=_sha(b"l"),
        selection_policy_hash=_sha(b"selection"),
        decode_fn=decode_spy,
        kv_cache_mode="static_graph",
    )


def _stub_page_input():
    return ModelSafeInput(
        planes=(PagePlane(0, 2, 2, b"\0" * 12),),
        masks=(PixelValidityMask(None),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale("known", 300),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )


def test_kv_cache_modes_accept_static_graph_and_default_is_unchanged():
    assert "static_graph" in runtime_module.KV_CACHE_MODES
    assert CandidateRuntime.__dataclass_fields__["kv_cache_mode"].default == "bf16_dynamic"


def test_kv_cache_mode_static_graph_seeds_decode_with_a_graphed_static_cache():
    """Same capacity as `"static"` -- the graphed cache IS a `StaticKVCache`;
    only its plain q=1 steps replay CUDA graphs (`decode_graph`)."""
    from unflatten.model.decode_graph import GraphedStaticKVCache

    decode_spy, calls = _decode_spy_and_calls()
    decode_policy = _decode_policy()
    runtime = _static_graph_runtime(decode_spy, decode_policy=decode_policy)
    assert runtime.kv_cache_effective() == "static_graph"
    model_input = _stub_page_input()
    prepared = runtime.extract(model_input)
    expected_capacity = 4 + prepared.visual_features.shape[1] + 1 + decode_policy.max_steps

    runtime.decode(model_input)

    cache = calls[0]["initial_cache_factory"]()
    assert isinstance(cache, GraphedStaticKVCache)
    assert cache._capacity == expected_capacity


def test_kv_cache_mode_static_graph_with_chunked_prefill_downgrades_to_bf16_dynamic(caplog):
    decode_spy, calls = _decode_spy_and_calls()
    runtime = _static_graph_runtime(
        decode_spy,
        decode_policy=DecodePolicy(
            loop_guard=None,
            max_steps=2,
            typed_decode=False,
            region_decode=False,
            selection_policy_hash=_sha(b"selection"),
            prefill_chunk_tokens=64,
        ),
    )
    assert runtime.kv_cache_effective() == "bf16_dynamic"
    with caplog.at_level("INFO"):
        runtime.decode(_stub_page_input())
    assert calls[0]["initial_cache_factory"] is None
    assert "kv_cache_mode=static_graph" in caplog.text


def _load_with(tmp_path, monkeypatch, candidate, **kwargs):
    checkpoint, component_lock, allowlist_path, tokenizer_hash = _stub_load(
        tmp_path, monkeypatch, candidate=candidate
    )
    return runtime_module.load_candidate_runtime(
        checkpoint_path=checkpoint,
        component_lock_path=component_lock,
        allowlist_path=allowlist_path,
        tokenizer_artifact_set_hash=tokenizer_hash,
        pin=_pin(candidate),
        device="cpu",
        decode_policy=_decode_policy(),
        caps_sha256_pin=_sha(b"caps"),
        decode_steps_hard_ceiling=8192,
        **kwargs,
    )


def test_fp8_shared_input_quant_defaults_off_and_is_never_wired(tmp_path, monkeypatch):
    """`docs/runs/fp8-qkv-fusion-2026-09-29.md`: opt-in, default off -- an
    unmodified fp8 caller never reaches `share_sibling_input_quantization`."""
    candidate = build_stub_qwen_candidate(vocab_size=8)
    calls: list[str] = []
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", lambda **kwargs: candidate)
    monkeypatch.setattr(runtime_module, "quantize_candidate", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "_move_candidate_to_device", lambda *a, **k: None)
    monkeypatch.setattr(
        runtime_module, "share_sibling_input_quantization", lambda root: calls.append("share")
    )
    runtime = _load_with(
        tmp_path, monkeypatch, candidate,
        quantization=QuantizationSpec(decoder_precision="fp8"),
    )
    assert calls == []
    assert runtime.fp8_shared_input_quant is False


def test_fp8_shared_input_quant_opt_in_wires_decoder_after_quantize_before_move(
    tmp_path, monkeypatch
):
    candidate = build_stub_qwen_candidate(vocab_size=8)
    calls: list[str] = []
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", lambda **kwargs: candidate)
    monkeypatch.setattr(
        runtime_module, "quantize_candidate", lambda *a, **k: calls.append("quantize")
    )
    monkeypatch.setattr(
        runtime_module, "_move_candidate_to_device", lambda *a, **k: calls.append("move")
    )

    def fake_share(root):
        assert root is decoder_module(candidate)
        calls.append("share")

    monkeypatch.setattr(runtime_module, "share_sibling_input_quantization", fake_share)
    runtime = _load_with(
        tmp_path, monkeypatch, candidate,
        quantization=QuantizationSpec(decoder_precision="fp8"),
        fp8_shared_input_quant=True,
    )
    assert calls == ["quantize", "share", "move"]
    assert runtime.fp8_shared_input_quant is True


@pytest.mark.parametrize("precision", ["bf16", "int8", "int4"])
def test_fp8_shared_input_quant_refused_before_load_for_non_fp8_decoder(
    tmp_path, monkeypatch, precision
):
    candidate = build_stub_qwen_candidate(vocab_size=8)

    def must_not_load(**kwargs):
        raise AssertionError("candidate loaded despite a refused opt-in")

    monkeypatch.setattr(runtime_module, "load_qwen_candidate", must_not_load)
    with pytest.raises(QuantizationError):
        _load_with(
            tmp_path, monkeypatch, candidate,
            quantization=QuantizationSpec(decoder_precision=precision),
            fp8_shared_input_quant=True,
        )
