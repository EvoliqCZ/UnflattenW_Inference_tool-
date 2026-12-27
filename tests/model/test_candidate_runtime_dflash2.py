"""`CandidateRuntime` opt-in for a trained DFlash 2 drafter (plan task 10; off by default).

Two halves. The pins at the top were measured on the commit BEFORE any change to
``candidate_runtime.py`` and say the `off` and `ngram` paths are the ones they always were. The
rest is the new branch: a drafter attaches only when it is a delivered, fresh drafter of this
very runtime, and every refusal has its own case.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.model.speculative import _dflash2_checkpoint as fx  # noqa: E402
from tests.model.test_candidate_runtime_decode_bindings import (  # noqa: E402
    _decode_policy,
    _prepared,
    _speculator_runtime,
    _spy,
)
from unflatten.model.candidate_runtime import (
    DRAFTER_SPECULATORS,
    SPECULATORS,
    speculator_refusal,
)
from unflatten.model.hashing import domain_hash  # noqa: E402
from unflatten.model.speculative.drafter_target import DECODE_POLICY_DOMAIN  # noqa: E402

# --- Step 0: today's state, measured before the first edit of candidate_runtime.py ---------

_NGRAM_HASH = "sha256:f484287899f890299cac424d89e0029e18b6e94aed565ee597a3d9372e1f73fe"


def test_candidate_runtime_speculator_off_identity_and_provenance_pinned_literals() -> None:
    runtime = _speculator_runtime()
    assert runtime.speculator == "off"
    assert runtime.decode_fn_identity == "decode_free_running"
    assert runtime.speculator_provenance is None


def test_candidate_runtime_speculator_ngram_identity_and_provenance_pinned_literals() -> None:
    runtime = _speculator_runtime(kv_cache_mode="static_graph", speculator="ngram")
    assert runtime.decode_fn_identity == (
        "speculative_decode_free_running[ngram-grammar-walk.v0;split-causal-graph-k8.v0]"
    )
    assert runtime.speculator_provenance == {
        "speculator": "ngram-grammar-walk.v0",
        "speculator_equivalence": "tolerance",
        "verify_kernel_profile": "split-causal-graph-k8.v0",
        "verify_width": 8,
        "drafter_target_compatibility_hash": _NGRAM_HASH,
    }


def test_candidate_runtime_speculators_tuple_unchanged_worker_cli_cannot_take_new_values() -> None:
    assert SPECULATORS == ("off", "ngram")
    assert DRAFTER_SPECULATORS == ("dflash2", "ngram+dflash2")


def test_candidate_runtime_drafter_defaults_to_none_and_off_decode_kwargs_unchanged() -> None:
    decode_spy, decode_calls = _spy()
    runtime = _speculator_runtime(decode_fn=decode_spy, kv_cache_mode="static_graph")
    assert runtime.drafter is None
    runtime.decode_features(_prepared(runtime))
    assert set(decode_calls[0]) == {
        "model", "controller", "vocabulary", "visual_features", "image_grid_thw",
        "image_token_id", "initial_cache_factory", "config",
    }
    assert "encode_steps" not in vars(runtime.model)  # no tap capture on the off path


# --- the new branch -------------------------------------------------------------------------

_STUB_POLICY = dict(loop_guard=None, typed_decode=False, region_decode=False, max_steps=2)


def _runtime_values(**policy_overrides):
    """What the stub runtime offers a drafter to be bound to."""
    runtime = _speculator_runtime(
        decode_policy=_decode_policy(**{**_STUB_POLICY, **policy_overrides})
    )
    return runtime


def _decode_hash(runtime, *, loop_guard=None, typed_decode=False, region_decode=False) -> str:
    """The decode policy hash written out by hand (None guard: no policy file is involved)."""
    return domain_hash(
        DECODE_POLICY_DOMAIN,
        {
            "capability_profile_id": runtime.capability_profile.profile_id,
            "composite_vocabulary_hash": runtime.vocabulary.artifact_hash,
            "loop_guard": loop_guard,
            "loop_guard_v3_arm": None,
            "loop_guard_policy_sha256": None,
            "typed_decode": typed_decode,
            "region_decode": region_decode,
        },
    )


def _identity_of(runtime, **overrides):
    return fx.bypass_identity(**{
        "checkpoint_sha256": runtime.identity.checkpoint_sha256,
        "tokenizer_artifact_set_hash": runtime.vocabulary.tokenizer_artifact_set_hash,
        **overrides,
    })


@pytest.fixture(scope="module")
def stub():
    return _runtime_values()


def _runtime_with(drafter, *, speculator="dflash2", policy=None, **overrides):
    return _speculator_runtime(
        decode_policy=policy or _decode_policy(**_STUB_POLICY),
        kv_cache_mode="static_graph", speculator=speculator, drafter=drafter, **overrides,
    )


def test_candidate_runtime_speculator_dflash2_without_drafter_refused() -> None:
    with pytest.raises(ValueError, match="needs a trained drafter"):
        _runtime_with(None)


_SPARSE_PAIR = {
    "sparse_source_checkpoint_sha256": "sha256:" + "5" * 64,
    "sparse_conversion_artifact_hash": "sha256:" + "6" * 64,
}


def test_candidate_runtime_speculator_ngram_plus_dflash2_without_drafter_refused() -> None:
    with pytest.raises(ValueError, match="needs a trained drafter"):
        _runtime_with(None, speculator="ngram+dflash2")


def test_policy_hybrid_block_is_the_placeholder_min_match_of_the_runtime() -> None:
    from unflatten.model.speculative.dflash2_policy import load_s7_dflash2_policy

    assert load_s7_dflash2_policy()["hybrid"] == {"min_match": 4, "is_placeholder": True}


def test_speculator_refusal_unknown_message_still_lists_the_worker_values() -> None:
    message = speculator_refusal(
        "nope", kv_cache_mode="static_graph", prefill_chunk_tokens=None, loop_guard=None
    )
    assert str(SPECULATORS) in message


def test_worker_cli_speculator_dflash2_still_refused(monkeypatch, tmp_path: Path) -> None:
    """The drafter alone is never offered by the service (the hybrid is, once ratified)."""
    from unflatten.service import worker_cli

    parser = worker_cli._parser()
    base = ["--model-id", "m", "--revision", "r"]
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--speculator", "dflash2"])
    monkeypatch.setenv("UNFLATTEN_SPECULATOR", "dflash2")
    with pytest.raises(ValueError, match="UNFLATTEN_SPECULATOR"):
        worker_cli.main([
            "--job-db", str(tmp_path / "j.sqlite3"), "--artifact-root", str(tmp_path / "a"),
            "--work-root", str(tmp_path / "w"), "--sandbox-image", "sha256:" + "a" * 64,
            "--model-bundle", str(tmp_path / "bundle"), "--model-id", "m", "--revision", "r",
        ])


# --- one helper for the speculative decode arguments (review round 1, minor 6) ---------------


def _helper_args(runtime, prepared):
    return dict(
        model=runtime.model, controller="controller", vocabulary=runtime.vocabulary,
        prepared=prepared, image_token_id=runtime.candidate.image_token_id,
        decode_policy=runtime.decode_policy,
        capability_profile_id=runtime.capability_profile.profile_id,
    )


def test_speculative_decode_kwargs_build_what_decode_speculative_passes_on() -> None:
    """The helper is the single source: what `decode_features` hands the decode function for
    `ngram` is exactly its output, down to the cache capacity and the `DecodeConfig`."""
    from unflatten.model.candidate_runtime import speculative_decode_kwargs

    seen = {}

    def spec_fn(**kwargs):
        seen.update(kwargs)
        return "hypothesis"

    runtime = _speculator_runtime(
        decode_policy=_decode_policy(**_STUB_POLICY), kv_cache_mode="static_graph",
        speculator="ngram", speculative_decode_fn=spec_fn,
    )
    prepared = _prepared(runtime)
    runtime.decode_features(prepared)
    args = {**_helper_args(runtime, prepared), "controller": seen["controller"]}
    built = speculative_decode_kwargs(**args)
    seen.pop("speculator")
    assert set(built) == set(seen)
    for key in built:
        if key == "initial_cache_factory":
            continue
        if key == "config":
            assert built[key] == seen[key]
        else:  # the same objects: the model, the controller, the prepared tensors
            assert built[key] is seen[key], key
    mine, theirs = built["initial_cache_factory"](), seen["initial_cache_factory"]()
    assert type(mine) is type(theirs)
    assert (mine.width, mine._capacity) == (theirs.width, theirs._capacity)
    context = runtime.model.document_context_encoder.context_tokens
    assert mine._capacity == context + 3 + 1 + runtime.decode_policy.max_steps + 8


def test_speculative_decode_kwargs_deepstack_levels_only_when_present() -> None:
    from unflatten.model.candidate_runtime import speculative_decode_kwargs

    runtime = _speculator_runtime(decode_policy=_decode_policy(**_STUB_POLICY))
    plain = speculative_decode_kwargs(**_helper_args(runtime, _prepared(runtime)))
    assert "deepstack_visual_embeds" not in plain
    levels = (torch.zeros(1, 4, 8),)
    deep = speculative_decode_kwargs(**_helper_args(runtime, _prepared(runtime, deepstack=levels)))
    assert deep["deepstack_visual_embeds"] is levels


def test_decode_speculative_goes_through_the_public_helper(monkeypatch) -> None:
    """A copy of the helper's body inside `_decode_speculative` would pass the comparison above
    and drift later; replacing the helper must change what the decode receives."""
    from unflatten.model import candidate_runtime as runtime_module

    sentinel = {"marker": object()}
    monkeypatch.setattr(runtime_module, "speculative_decode_kwargs", lambda **_kw: dict(sentinel))
    seen = {}
    runtime = _speculator_runtime(
        decode_policy=_decode_policy(**_STUB_POLICY), kv_cache_mode="static_graph",
        speculator="ngram", speculative_decode_fn=lambda **kw: seen.update(kw) or "h",
    )
    runtime.decode_features(_prepared(runtime))
    assert seen["marker"] is sentinel["marker"]


def test_speculative_decode_kwargs_tap_layers_default_leaves_the_cache_untouched() -> None:
    from unflatten.model.candidate_runtime import speculative_decode_kwargs

    runtime = _speculator_runtime(decode_policy=_decode_policy(**_STUB_POLICY))
    args = _helper_args(runtime, _prepared(runtime))
    assert speculative_decode_kwargs(**args)["initial_cache_factory"]().tap_layers == ()
    with_taps = speculative_decode_kwargs(**args, tap_layers=(1, 2))
    assert with_taps["initial_cache_factory"]().tap_layers == (1, 2)


# --- a runtime that reads pages through a visual compressor (task 15 fix round 1) -----------


# --- the drafter a bundle carries (RFC005-ERRATA-021) ----------------------------------------
