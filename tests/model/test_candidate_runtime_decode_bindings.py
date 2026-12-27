"""RED tests for T4 (design D5/D6/G8-T4): every decode-time binding refusal
runs before `load_qwen_candidate`, the checkpoint is always read onto the
CPU regardless of `device`, and `decode_features` builds `DecodeConfig` from
the frozen `DecodePolicy`. No GPU: `load_qwen_candidate` is always spied,
never really called.
"""

from __future__ import annotations

import hashlib

import pytest
import torch

from unflatten.model import candidate_runtime as runtime_module
from unflatten.model.candidate_loader import build_stub_qwen_candidate
from unflatten.model.candidate_runtime import (
    CandidateRuntimeIdentityMismatch,
    DecodePolicy,
    RuntimeIdentityPin,
    verify_decode_bindings,
)
from unflatten.model.loop_guard_v2_caps import LoopGuardV2Caps
from unflatten.model.qwen_tokenizer_artifacts import TokenizerArtifactSetInvalid
from unflatten.model.typed_head_config import typed_head_config_hash


def _sha(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _caps(*, sha256: str, target_identity: dict) -> LoopGuardV2Caps:
    return LoopGuardV2Caps(
        path="stub-caps.json",
        sha256=sha256,
        capability_profile_id="v15-hyperlink-flat-v1",
        close_recovery_variant="A",
        period_max=32,
        text_run_cap=5,
        periodic_cap={p: 5 for p in range(1, 33)},
        target_identity=target_identity,
    )


def _decode_policy(**overrides) -> DecodePolicy:
    values = {
        "loop_guard": "v2",
        "max_steps": 4608,
        "typed_decode": True,
        "region_decode": True,
        "selection_policy_hash": _sha(b"selection"),
    }
    values.update(overrides)
    return DecodePolicy(**values)


def _cache_identity(**overrides) -> dict:
    from unflatten.model.loop_guard_v2_caps import CAPS_BINDING_KEYS

    identity = {key: f"value-{key}" for key in CAPS_BINDING_KEYS}
    identity.update(overrides)
    return identity


# --- verify_decode_bindings: pure gate, no I/O beyond the caps file ---


def test_verify_decode_bindings_refuses_max_steps_over_ceiling():
    policy = _decode_policy(loop_guard=None, typed_decode=False, max_steps=9000)

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="max_steps"):
        verify_decode_bindings(
            {}, policy, caps_sha256_pin=_sha(b"caps"), decode_steps_hard_ceiling=8192
        )


def test_verify_decode_bindings_refuses_optimizer_state_dict():
    policy = _decode_policy(loop_guard=None, typed_decode=False)
    state = {"optimizer_state_dict": {}}

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="optimizer_state_dict"):
        verify_decode_bindings(
            state, policy, caps_sha256_pin=_sha(b"caps"), decode_steps_hard_ceiling=8192
        )


def test_verify_decode_bindings_refuses_caps_sha256_mismatch(monkeypatch):
    identity = _cache_identity()
    caps = _caps(sha256=_sha(b"real caps"), target_identity=identity)
    monkeypatch.setattr(runtime_module, "load_loop_guard_v2_caps", lambda: caps)
    policy = _decode_policy(typed_decode=False)
    state = {"cache_identity": identity}

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="caps sha256"):
        verify_decode_bindings(
            state,
            policy,
            caps_sha256_pin=_sha(b"pinned but different"),
            decode_steps_hard_ceiling=8192,
        )


def test_verify_decode_bindings_refuses_caps_not_bound_to_cache_identity(monkeypatch):
    identity = _cache_identity()
    caps_sha = _sha(b"real caps")
    caps = _caps(sha256=caps_sha, target_identity=identity)
    monkeypatch.setattr(runtime_module, "load_loop_guard_v2_caps", lambda: caps)
    policy = _decode_policy(typed_decode=False)
    stale_identity = _cache_identity(dataset_release_root_hash="stale")

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="another train cache"):
        verify_decode_bindings(
            {"cache_identity": stale_identity},
            policy,
            caps_sha256_pin=caps_sha,
            decode_steps_hard_ceiling=8192,
        )


def test_verify_decode_bindings_refuses_missing_typed_head_config_hash(monkeypatch):
    identity = _cache_identity()
    caps_sha = _sha(b"real caps")
    caps = _caps(sha256=caps_sha, target_identity=identity)
    monkeypatch.setattr(runtime_module, "load_loop_guard_v2_caps", lambda: caps)
    policy = _decode_policy()
    state = {"cache_identity": identity}

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="typed_head_config_hash"):
        verify_decode_bindings(
            state, policy, caps_sha256_pin=caps_sha, decode_steps_hard_ceiling=8192
        )


def test_verify_decode_bindings_refuses_wrong_typed_head_config_hash(monkeypatch):
    identity = _cache_identity()
    caps_sha = _sha(b"real caps")
    caps = _caps(sha256=caps_sha, target_identity=identity)
    monkeypatch.setattr(runtime_module, "load_loop_guard_v2_caps", lambda: caps)
    policy = _decode_policy()
    state = {"cache_identity": identity, "typed_head_config_hash": _sha(b"wrong palette")}

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="typed_head_config_hash"):
        verify_decode_bindings(
            state, policy, caps_sha256_pin=caps_sha, decode_steps_hard_ceiling=8192
        )


def test_verify_decode_bindings_accepts_matching_typed_head_config_hash(monkeypatch):
    identity = _cache_identity()
    caps_sha = _sha(b"real caps")
    caps = _caps(sha256=caps_sha, target_identity=identity)
    monkeypatch.setattr(runtime_module, "load_loop_guard_v2_caps", lambda: caps)
    policy = _decode_policy()
    state = {
        "cache_identity": identity,
        "typed_head_config_hash": typed_head_config_hash(),
    }

    verify_decode_bindings(
        state, policy, caps_sha256_pin=caps_sha, decode_steps_hard_ceiling=8192
    )


# --- load_candidate_runtime: refusals happen before load_qwen_candidate ---


def _stub_load_candidate_runtime(monkeypatch, *, verify_side_effect):
    calls: list[str] = []

    def spy_load_qwen_candidate(**kwargs):
        calls.append("load_qwen_candidate")
        raise AssertionError("load_qwen_candidate must not run after a refused binding")

    monkeypatch.setattr(runtime_module, "_load_verified_checkpoint", lambda *a, **k: {})
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", spy_load_qwen_candidate)
    monkeypatch.setattr(runtime_module, "verify_decode_bindings", verify_side_effect)
    return calls


def test_load_candidate_runtime_refuses_before_loading_qwen_candidate(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise CandidateRuntimeIdentityMismatch("stubbed decode binding refusal")

    calls = _stub_load_candidate_runtime(monkeypatch, verify_side_effect=refuse)
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"ignored")
    pin = RuntimeIdentityPin("model", "rev", "sdpa", _sha(b"c"), _sha(b"l"))
    policy = _decode_policy()

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="stubbed decode binding refusal"):
        runtime_module.load_candidate_runtime(
            checkpoint_path=checkpoint,
            component_lock_path=tmp_path / "lock.json",
            allowlist_path=tmp_path / "allowlist.json",
            tokenizer_artifact_set_hash=_sha(b"tok"),
            pin=pin,
            device="cuda:0",
            decode_policy=policy,
            caps_sha256_pin=_sha(b"caps"),
            decode_steps_hard_ceiling=8192,
        )

    assert calls == []


def test_load_candidate_runtime_always_loads_checkpoint_on_cpu(tmp_path, monkeypatch):
    observed = {}

    def spy_load_verified_checkpoint(path, *, expected_sha256, map_location):
        observed["map_location"] = map_location
        return {}

    monkeypatch.setattr(
        runtime_module, "_load_verified_checkpoint", spy_load_verified_checkpoint
    )
    monkeypatch.setattr(
        runtime_module,
        "verify_decode_bindings",
        lambda *a, **k: (_ for _ in ()).throw(
            CandidateRuntimeIdentityMismatch("stop after checkpoint load")
        ),
    )

    def fail_load_qwen_candidate(**kwargs):
        raise AssertionError("must not reach load_qwen_candidate")

    monkeypatch.setattr(runtime_module, "load_qwen_candidate", fail_load_qwen_candidate)
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"ignored")
    pin = RuntimeIdentityPin("model", "rev", "sdpa", _sha(b"c"), _sha(b"l"))
    policy = _decode_policy()

    with pytest.raises(CandidateRuntimeIdentityMismatch):
        runtime_module.load_candidate_runtime(
            checkpoint_path=checkpoint,
            component_lock_path=tmp_path / "lock.json",
            allowlist_path=tmp_path / "allowlist.json",
            tokenizer_artifact_set_hash=_sha(b"tok"),
            pin=pin,
            device="cuda:0",
            decode_policy=policy,
            caps_sha256_pin=_sha(b"caps"),
            decode_steps_hard_ceiling=8192,
        )

    assert observed["map_location"] == torch.device("cpu")


# --- tokenizer pin: missing snapshot or mismatched hash refuses identically ---


def _stub_up_to_tokenizer(monkeypatch, tmp_path):
    """Monkeypatch every step of `load_candidate_runtime` before the
    tokenizer pin check, so only the tokenizer verification is exercised."""
    candidate = build_stub_qwen_candidate(vocab_size=4)
    stub_model = type("StubModel", (), {"load_state_dict": lambda self, *a, **k: None})()
    monkeypatch.setattr(
        runtime_module,
        "_load_verified_checkpoint",
        lambda *a, **k: {"model_state_dict": {}},
    )
    monkeypatch.setattr(runtime_module, "verify_decode_bindings", lambda *a, **k: None)
    monkeypatch.setattr(runtime_module, "load_qwen_candidate", lambda **kwargs: candidate)
    monkeypatch.setattr(runtime_module, "_load_json_object", lambda path, label: {})
    monkeypatch.setattr(runtime_module, "verify_runtime_identity", lambda **kwargs: kwargs["pin"])
    monkeypatch.setattr(runtime_module, "_build_locked_vocabulary", lambda **kwargs: object())
    monkeypatch.setattr(runtime_module, "build_candidate_model", lambda *a, **k: stub_model)
    monkeypatch.setattr(
        "transformers.AutoImageProcessor.from_pretrained", lambda *a, **k: object()
    )
    monkeypatch.setattr(
        runtime_module, "resolve_capability_profile_from_component_lock", lambda lock: object()
    )
    return candidate


def _call_load_candidate_runtime(tmp_path, candidate, *, tokenizer_artifact_set_hash):
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"ignored")
    pin = RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l"))
    policy = _decode_policy(loop_guard=None, typed_decode=False)
    return runtime_module.load_candidate_runtime(
        checkpoint_path=checkpoint,
        component_lock_path=tmp_path / "lock.json",
        allowlist_path=tmp_path / "allowlist.json",
        tokenizer_artifact_set_hash=tokenizer_artifact_set_hash,
        pin=pin,
        device="cpu",
        decode_policy=policy,
        caps_sha256_pin=_sha(b"caps"),
        decode_steps_hard_ceiling=8192,
    )


def test_load_candidate_runtime_refuses_missing_tokenizer_snapshot(tmp_path, monkeypatch):
    candidate = _stub_up_to_tokenizer(monkeypatch, tmp_path)
    monkeypatch.setattr(
        runtime_module,
        "load_pinned_tokenizer",
        lambda **kwargs: (_ for _ in ()).throw(
            TokenizerArtifactSetInvalid("no local snapshot")
        ),
    )

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="tokenizer snapshot refused"):
        _call_load_candidate_runtime(
            tmp_path, candidate, tokenizer_artifact_set_hash=_sha(b"tok")
        )


def test_load_candidate_runtime_refuses_mismatched_tokenizer_artifact_set_hash(
    tmp_path, monkeypatch
):
    candidate = _stub_up_to_tokenizer(monkeypatch, tmp_path)
    monkeypatch.setattr(
        runtime_module, "load_pinned_tokenizer", lambda **kwargs: (object(), tmp_path)
    )
    monkeypatch.setattr(
        runtime_module,
        "compute_tokenizer_artifact_set_hash",
        lambda snapshot, **kwargs: _sha(b"actual snapshot hash"),
    )

    with pytest.raises(CandidateRuntimeIdentityMismatch, match="tokenizer artifact-set hash"):
        _call_load_candidate_runtime(
            tmp_path, candidate, tokenizer_artifact_set_hash=_sha(b"pinned but different")
        )


@pytest.mark.parametrize("failure", ["missing", "mismatched"])
def test_tokenizer_refusal_happens_before_qwen_load(tmp_path, monkeypatch, failure):
    """D6/G8: tokenizer identity is validated before allocating Qwen/GPU."""
    monkeypatch.setattr(runtime_module, "_load_verified_checkpoint", lambda *a, **k: {})
    monkeypatch.setattr(runtime_module, "verify_decode_bindings", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(
        runtime_module,
        "load_qwen_candidate",
        lambda **_kwargs: calls.append("qwen") or pytest.fail("Qwen load must not run"),
    )
    if failure == "missing":
        monkeypatch.setattr(
            runtime_module,
            "load_pinned_tokenizer",
            lambda **_kwargs: (_ for _ in ()).throw(TokenizerArtifactSetInvalid("missing")),
        )
        expected = "tokenizer snapshot refused"
    else:
        monkeypatch.setattr(
            runtime_module,
            "load_pinned_tokenizer",
            lambda **_kwargs: (object(), tmp_path),
        )
        monkeypatch.setattr(
            runtime_module,
            "compute_tokenizer_artifact_set_hash",
            lambda *_a, **_k: _sha(b"wrong"),
        )
        expected = "tokenizer artifact-set hash"

    with pytest.raises(CandidateRuntimeIdentityMismatch, match=expected):
        runtime_module.load_candidate_runtime(
            checkpoint_path=tmp_path / "candidate.pt",
            component_lock_path=tmp_path / "lock.json",
            allowlist_path=tmp_path / "allowlist.json",
            tokenizer_artifact_set_hash=_sha(b"expected"),
            pin=RuntimeIdentityPin("model", "rev", "sdpa", _sha(b"c"), _sha(b"l")),
            device="cuda:0",
            decode_policy=_decode_policy(loop_guard=None, typed_decode=False),
            caps_sha256_pin=_sha(b"caps"),
            decode_steps_hard_ceiling=8192,
        )
    assert calls == []


# --- DEC-096: CandidateRuntime.speculator (dormant, default off) ---


def _speculator_runtime(*, decode_fn=None, speculative_decode_fn=None, **overrides):
    from unflatten.model import composite_vocab
    from unflatten.model.candidate_backbone import build_stub_candidate_vision_backbone
    from unflatten.model.candidate_runtime import CandidateRuntime, build_candidate_model
    from unflatten.model.capability_profile import PRIMARY_S1_CAPABILITY_PROFILE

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
    policy = overrides.pop(
        "decode_policy",
        _decode_policy(loop_guard=None, typed_decode=False, region_decode=False, max_steps=2),
    )
    extra = {}
    if decode_fn is not None:
        extra["decode_fn"] = decode_fn
    if speculative_decode_fn is not None:
        extra["speculative_decode_fn"] = speculative_decode_fn
    return CandidateRuntime(
        candidate=candidate,
        vision=vision,
        model=model,
        vocabulary=vocabulary,
        decode_policy=policy,
        identity=RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l")),
        capability_profile=overrides.pop("capability_profile", PRIMARY_S1_CAPABILITY_PROFILE),
        tokenizer=object(),
        eval_cache_identity={"component_lock_hash": _sha(b"l")},
        component_lock_hash=_sha(b"l"),
        selection_policy_hash=_sha(b"selection"),
        **extra,
        **overrides,
    )


def _prepared(runtime, *, deepstack=None):
    from unflatten.model.candidate_runtime import PreparedCandidateInput

    features = torch.zeros(1, 3, 8)
    grid = torch.tensor([[1, 1, 3]], dtype=torch.long)
    return PreparedCandidateInput(features, grid, deepstack_visual_embeds=deepstack)


def _spy():
    calls = []

    def fn(**kwargs):
        calls.append(kwargs)
        return "hypothesis"

    return fn, calls


def test_decode_features_speculator_off_calls_decode_fn_unchanged():
    from unflatten.model.decode_graph import GraphedStaticKVCache, SpeculativeGraphedKVCache

    decode_spy, decode_calls = _spy()
    spec_spy, spec_calls = _spy()
    runtime = _speculator_runtime(
        decode_fn=decode_spy, speculative_decode_fn=spec_spy, kv_cache_mode="static_graph"
    )

    runtime.decode_features(_prepared(runtime))

    assert spec_calls == []
    assert len(decode_calls) == 1
    assert set(decode_calls[0]) == {
        "model",
        "controller",
        "vocabulary",
        "visual_features",
        "image_grid_thw",
        "image_token_id",
        "initial_cache_factory",
        "config",
    }
    cache = decode_calls[0]["initial_cache_factory"]()
    assert type(cache) is GraphedStaticKVCache
    assert not isinstance(cache, SpeculativeGraphedKVCache)


@pytest.mark.parametrize("mode", ["static", "bf16_dynamic"])
def test_runtime_speculator_ngram_refuses_non_static_graph_cache(mode):
    with pytest.raises(ValueError, match="static_graph"):
        _speculator_runtime(kv_cache_mode=mode, speculator="ngram")


def test_runtime_speculator_ngram_refuses_effective_downgrade_at_construction():
    """`kv_cache_effective()` depends only on construction fields: chunked
    prefill downgrades `static_graph` to `bf16_dynamic`, which the speculative
    decode cannot run on, so the runtime refuses at construction instead of
    failing every page later."""
    with pytest.raises(ValueError, match="effective kv cache 'static_graph'"):
        _speculator_runtime(
            decode_policy=_decode_policy(
                loop_guard=None,
                typed_decode=False,
                region_decode=False,
                max_steps=2,
                prefill_chunk_tokens=64,
            ),
            kv_cache_mode="static_graph",
            speculator="ngram",
        )


def test_runtime_speculator_ngram_accepts_loop_guard_v3():
    runtime = _speculator_runtime(
        decode_policy=_decode_policy(loop_guard="v3", typed_decode=False),
        kv_cache_mode="static_graph",
        speculator="ngram",
    )
    assert runtime.speculator == "ngram"


def test_runtime_speculator_ngram_refuses_loop_guard_v1():
    """v1 never binds `verify_block`, so the verify graph would never run
    while the provenance names it."""
    with pytest.raises(ValueError, match="loop guard v1"):
        _speculator_runtime(
            decode_policy=_decode_policy(loop_guard="v1", typed_decode=False),
            kv_cache_mode="static_graph",
            speculator="ngram",
        )


def test_runtime_unknown_speculator_refused():
    from unflatten.model.candidate_runtime import SPECULATORS

    with pytest.raises(ValueError, match="allowed") as info:
        _speculator_runtime(speculator="dflash")
    assert str(SPECULATORS) in str(info.value)


def test_decode_fn_identity_and_provenance_per_speculator():
    off = _speculator_runtime()
    ngram = _speculator_runtime(kv_cache_mode="static_graph", speculator="ngram")

    assert off.decode_fn_identity == "decode_free_running"
    assert off.speculator_provenance is None
    assert ngram.decode_fn_identity == (
        "speculative_decode_free_running[ngram-grammar-walk.v0;split-causal-graph-k8.v0]"
    )
    assert ngram.speculator_provenance == {
        "speculator": "ngram-grammar-walk.v0",
        "speculator_equivalence": "tolerance",
        "verify_kernel_profile": "split-causal-graph-k8.v0",
        "verify_width": 8,
        "drafter_target_compatibility_hash": ngram.speculator_provenance[
            "drafter_target_compatibility_hash"
        ],
    }


def test_load_candidate_runtime_threads_speculator_into_runtime(tmp_path, monkeypatch):
    """The loader's `speculator` argument must reach the constructed runtime:
    dropping `speculator=speculator` from the `CandidateRuntime(...)` call
    would leave a service started with `--speculator ngram` decoding plain."""
    candidate = _stub_up_to_tokenizer(monkeypatch, tmp_path)
    monkeypatch.setattr(
        runtime_module, "load_pinned_tokenizer", lambda **kwargs: (object(), tmp_path)
    )
    monkeypatch.setattr(
        runtime_module,
        "compute_tokenizer_artifact_set_hash",
        lambda snapshot, **kwargs: _sha(b"tok"),
    )
    monkeypatch.setattr(
        runtime_module,
        "_load_verified_checkpoint",
        lambda *a, **k: {"model_state_dict": {}, "cache_identity": {}},
    )
    monkeypatch.setattr(runtime_module, "component_lock_hash", lambda lock: _sha(b"l"))
    monkeypatch.setattr(runtime_module, "CandidateVisionBackbone", lambda **kwargs: object())
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"ignored")
    pin = RuntimeIdentityPin(candidate.model_id, "stub", "stub", _sha(b"c"), _sha(b"l"))

    def load(**overrides):
        return runtime_module.load_candidate_runtime(
            checkpoint_path=checkpoint,
            component_lock_path=tmp_path / "lock.json",
            allowlist_path=tmp_path / "allowlist.json",
            tokenizer_artifact_set_hash=_sha(b"tok"),
            pin=pin,
            device="cpu",
            decode_policy=_decode_policy(loop_guard=None, typed_decode=False),
            caps_sha256_pin=_sha(b"caps"),
            decode_steps_hard_ceiling=8192,
            **overrides,
        )

    assert load().speculator == "off"
    assert load(kv_cache_mode="static_graph", speculator="ngram").speculator == "ngram"


def test_speculator_refusal_off_is_never_refused():
    from unflatten.model.candidate_runtime import speculator_refusal

    assert (
        speculator_refusal(
            "off", kv_cache_mode="bf16_dynamic", prefill_chunk_tokens=512, loop_guard="v1"
        )
        is None
    )


def test_speculator_refusal_rules():
    from unflatten.model.candidate_runtime import speculator_refusal

    ok = {"kv_cache_mode": "static_graph", "prefill_chunk_tokens": None, "loop_guard": "v3"}
    assert speculator_refusal("ngram", **ok) is None
    assert "allowed" in speculator_refusal("dflash", **ok)
    assert "static_graph" in speculator_refusal("ngram", **{**ok, "kv_cache_mode": "static"})
    assert "static_graph" in speculator_refusal("ngram", **{**ok, "prefill_chunk_tokens": 512})
    assert "loop guard v1" in speculator_refusal("ngram", **{**ok, "loop_guard": "v1"})


def test_speculator_refusal_agrees_with_kv_cache_effective():
    from unflatten.model.candidate_runtime import KV_CACHE_MODES, speculator_refusal

    for mode in KV_CACHE_MODES:
        for dtype in ("bf16", "fp8"):
            for chunk in (None, 512):
                runtime = _speculator_runtime(
                    decode_policy=_decode_policy(
                        loop_guard="v2",
                        typed_decode=False,
                        region_decode=False,
                        max_steps=2,
                        prefill_chunk_tokens=chunk,
                    ),
                    kv_cache_mode=mode,
                    kv_cache_dtype=dtype,
                )
                refusal = speculator_refusal(
                    "ngram", kv_cache_mode=mode, prefill_chunk_tokens=chunk, loop_guard="v2"
                )
                assert (refusal is None) == (runtime.kv_cache_effective() == "static_graph"), (
                    mode,
                    dtype,
                    chunk,
                )


def test_ngram_drafter_params_fill_the_verify_width():
    from unflatten.model.candidate_runtime import NGRAM_DRAFTER_PARAMS, VERIFY_WIDTH

    assert NGRAM_DRAFTER_PARAMS["max_draft"] == VERIFY_WIDTH - 1
    assert NGRAM_DRAFTER_PARAMS == {
        "max_draft": 7,
        "use_forced": True,
        "page_ngram": True,
        "min_len": 2,
        "max_len": 8,
    }


def test_speculator_provenance_carries_the_compatibility_hash():
    from unflatten.model.candidate_runtime import NGRAM_DRAFTER_PARAMS
    from unflatten.model.speculative.grammar_draft import (
        ngram_drafter_target_compatibility_hash,
    )

    assert _speculator_runtime().speculator_provenance is None
    runtime = _speculator_runtime(kv_cache_mode="static_graph", speculator="ngram")
    assert runtime.speculator_provenance["drafter_target_compatibility_hash"] == (
        ngram_drafter_target_compatibility_hash(
            speculator_profile="ngram-grammar-walk.v0",
            composite_vocabulary_hash=runtime.vocabulary.artifact_hash,
            capability_profile_id=runtime.capability_profile.profile_id,
            drafter_params=NGRAM_DRAFTER_PARAMS,
        )
    )


def test_speculator_provenance_hash_ignores_the_target_checkpoint():
    import dataclasses

    runtime = _speculator_runtime(kv_cache_mode="static_graph", speculator="ngram")
    other = dataclasses.replace(
        runtime,
        identity=dataclasses.replace(runtime.identity, checkpoint_sha256=_sha(b"other")),
    )
    assert other.identity.checkpoint_sha256 != runtime.identity.checkpoint_sha256
    assert (
        other.speculator_provenance["drafter_target_compatibility_hash"]
        == runtime.speculator_provenance["drafter_target_compatibility_hash"]
    )


def test_decode_speculative_refuses_when_kv_cache_mode_changed_after_init():
    runtime = _speculator_runtime(kv_cache_mode="static_graph", speculator="ngram")
    runtime.kv_cache_mode = "static"
    with pytest.raises(ValueError, match="static_graph"):
        runtime.decode_features(_prepared(runtime))
