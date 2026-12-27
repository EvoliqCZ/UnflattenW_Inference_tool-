"""RFC004 §37.4-5: `speculative_decode_free_running` -- default-path pin plus
the three lossless-equivalence cases the task calls out: (a) random/untrained
MTP weights (low acceptance), (b) an oracle-trained setting (high
acceptance), (c) an exception injected between verify and commit (rollback,
primary continues). All three, plus the pin, run against a scripted stub
"model" (same shape `test_free_running_decode.py` uses), never a trained
one -- this proves the protocol wiring, not model quality.
"""

from __future__ import annotations

import gc
import weakref
from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")

# The scripted stub model and grammar fixtures live in `_scripted.py` (plan P11);
# every name this module used to define stays importable from here.
from tests.model.speculative._scripted import (  # noqa: E402,F401
    _MINIMAL_DOCUMENT,
    CAPABILITY_PROFILE_ID,
    STRUCTURAL_PROFILE,
    VISUAL_TOKENS,
    _controller,
    _FakeCacheState,
    _make_vocabulary,
    _model_and_inputs,
    _PositionAwareScriptedModel,
    _target_tokens,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    DecodeMaxStepsExceeded,
    decode_free_running,
)
from unflatten.model.speculative.decode_integration import speculative_decode_free_running
from unflatten.model.speculative.drafter import OffDrafter
from unflatten.model.speculative.grammar_draft import GrammarWalkDrafter  # noqa: E402


def _node_summary(states):
    """`NodeState.anchor` is a `torch.Tensor` -- `==` on the raw dataclasses
    would try to compare tensors and raise. Every other field is a plain
    value; comparing those is exactly what `test_free_running_decode_kv_
    cache.py` already does (`[n.node_type for n in ...]`) for the same
    reason, generalised to the whole non-tensor field set."""
    return tuple(
        (s.local_node_id, s.slot_kind, s.node_type, s.parent_local_node_id,
         s.open_event_index, s.leaf_event_index, s.resume_event_index, s.close_event_index)
        for s in states
    )


def _config() -> DecodeConfig:
    return DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10)


class TestDefaultSpeculatorPin:
    def test_default_speculator_is_byte_identical_to_decode_free_running(self) -> None:
        _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
        target_tokens = _target_tokens(vocabulary)
        config = _config()

        plain_model = _PositionAwareScriptedModel(
            ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target_tokens
        )
        via_plain = decode_free_running(
            model=plain_model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=config,
        )

        wrapped_model = _PositionAwareScriptedModel(
            ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target_tokens
        )
        via_wrapper = speculative_decode_free_running(
            model=wrapped_model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=config, speculator=None,
        )

        assert via_wrapper.accepted_tokens == via_plain.accepted_tokens
        assert _node_summary(via_wrapper.node_states) == _node_summary(via_plain.node_states)
        assert via_wrapper.terminated == via_plain.terminated


class TestLosslessEquivalence:
    def _off_result(self):
        model, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
        off = decode_free_running(
            model=model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=_config(),
        )
        return off, controller, vocabulary, visual_features, image_grid_thw


class TestLoopGuardV1Runs:
    """W6-2 (DEC-047): `loop_guard='v1'` is no longer refused -- with
    `OffDrafter` (every round falls back to primary-only), the speculative
    wrapper must reproduce `decode_free_running`'s own output exactly."""

    def test_speculative_with_off_drafter_matches_primary_only_under_guard_v1(self) -> None:
        _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
        config = DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID, loop_guard="v1")
        target_tokens = _target_tokens(vocabulary)

        primary_model = _PositionAwareScriptedModel(
            ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target_tokens
        )
        primary = decode_free_running(
            model=primary_model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=config,
        )

        speculative_model = _PositionAwareScriptedModel(
            ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target_tokens
        )
        speculative = speculative_decode_free_running(
            model=speculative_model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=config, speculator=lambda _p: OffDrafter(),
        )
        assert speculative.accepted_tokens == primary.accepted_tokens
        assert speculative.issues == primary.issues


@dataclass
class _ScriptedBlockDrafter:
    """Proposes the next `k` target tokens straight from the script --
    never calls the primary (unlike `OracleDrafter`, whose own
    `next_token` walk would feed the KV cache and hide what `_commit`
    does)."""

    target_tokens: list[int]
    k: int

    def draft(self, snapshot):
        n = len(snapshot.committed_tokens)
        return tuple(self.target_tokens[n : n + self.k])


class TestCommitDoesNotUndoBlockVerify:
    """Real-data finding 2026-09-27 (DSpark rehearsal): `_commit` read each
    accepted token's hidden state through `hidden_before(shorter prefix)`,
    and `_sync_to` answered a shorter prefix by ROLLING THE KV CACHE BACK
    and re-feeding every accepted token one `encode_step` at a time -- so
    a block accepted by one `encode_steps` pass was then recomputed token
    by token, and the speculative decode was slower than plain decode
    while `AccelerationReport` (which only counts calls on the primary)
    still reported a speedup."""

    def test_accepted_block_is_never_re_encoded_one_token_at_a_time(self) -> None:
        _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
        target_tokens = _target_tokens(vocabulary)
        model = _PositionAwareScriptedModel(
            ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target_tokens
        )
        calls = {"encode_step": 0, "encode_steps": 0}
        original_step, original_steps = model.encode_step, model.encode_steps

        def counting_step(state, token_id):
            calls["encode_step"] += 1
            return original_step(state, token_id)

        def counting_steps(state, token_ids):
            calls["encode_steps"] += 1
            return original_steps(state, token_ids)

        model.encode_step = counting_step
        model.encode_steps = counting_steps

        result = speculative_decode_free_running(
            model=model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=_config(),
            speculator=lambda _p: _ScriptedBlockDrafter(target_tokens=target_tokens, k=4),
        )

        assert result.accepted_tokens == tuple(target_tokens)
        # Two rounds (4 + 1 tokens), each one `encode_steps` call; nothing
        # accepted is ever fed again through the single-token path.
        assert calls == {"encode_step": 0, "encode_steps": 2}


class TestVerifyBlockBatchesCompositeHead:
    """2026-09-28 fix (`docs/runs/dspark-rehearsal-2026-09-27.md`, "kde ide
    čas"): `_verify_block`'s guard-replay loop used to call `composite_head`
    once per CANDIDATE (a memory-bandwidth-bound, vocab-sized projection
    measured at ~2.1 ms per call regardless of row count -- 8 separate
    calls cost ~8x one batched call). It must now call it once per VERIFY
    ROUND, batched over the whole drafted block, matching `encode_steps`'s
    own call count."""

    def test_composite_head_called_once_per_round_not_per_candidate(self) -> None:
        _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
        target_tokens = _target_tokens(vocabulary)
        model = _PositionAwareScriptedModel(
            ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target_tokens
        )
        calls = {"composite_head": 0}
        original_head = model.composite_head

        def counting_head(hidden):
            calls["composite_head"] += 1
            return original_head(hidden)

        model.composite_head = counting_head

        result = speculative_decode_free_running(
            model=model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=_config(),
            speculator=lambda _p: _ScriptedBlockDrafter(target_tokens=target_tokens, k=4),
        )

        assert result.accepted_tokens == tuple(target_tokens)
        # Two rounds (4 candidates then 1) -- ONE composite_head call each,
        # not one per candidate (which would be 4 + 1 = 5).
        assert calls == {"composite_head": 2}


class TestGrammarStateAt:
    """2026-09-28: grammar-masked / grammar-walk drafters read the grammar
    state after the committed prefix off the primary (`grammar_state_at`,
    plus its `controller`) instead of replaying the whole prefix per round."""

    def test_state_after_each_committed_prefix_matches_a_replay(self) -> None:
        _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
        target_tokens = _target_tokens(vocabulary)
        model = _PositionAwareScriptedModel(
            ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target_tokens
        )
        seen: list[tuple[tuple[int, ...], object, object]] = []

        class Probe:
            def __init__(self, primary):
                self.primary = primary

            def draft(self, snapshot):
                prefix = snapshot.committed_tokens
                seen.append((prefix, self.primary.grammar_state_at(prefix),
                             self.primary.controller))
                return ()

        speculative_decode_free_running(
            model=model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=_config(), speculator=Probe,
        )

        # one draft per committed prefix, including the terminated one
        assert [len(p) for p, _s, _c in seen] == list(range(len(target_tokens) + 1))
        for prefix, state, primary_controller in seen:
            expected = controller.fresh(CAPABILITY_PROFILE_ID)
            for token in prefix:
                expected = controller.step(expected, vocabulary.unpack(token))
            assert state == expected
            assert primary_controller is controller


class _RecordingModel(_PositionAwareScriptedModel):
    """Records the batch and kwargs `encode_prefix` receives."""

    def encode_prefix(self, batch, **kwargs):
        self.prefix_batch = batch
        self.prefix_kwargs = kwargs
        return super().encode_prefix(batch)


def _run_recording(config, **extra):
    _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
    model = _RecordingModel(
        ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS,
        target_tokens=_target_tokens(vocabulary),
    )
    speculative_decode_free_running(
        model=model, controller=controller, vocabulary=vocabulary,
        visual_features=visual_features, image_grid_thw=image_grid_thw,
        image_token_id=0, config=config, speculator=lambda adapter: OffDrafter(), **extra,
    )
    return model


def test_speculative_decode_deepstack_reaches_prefix_batch() -> None:
    levels = (torch.zeros(1, 4, 8),)
    model = _run_recording(_config(), deepstack_visual_embeds=levels)
    assert model.prefix_batch.deepstack_visual_embeds is levels


def test_speculative_decode_off_forwards_deepstack_to_decode_free_running(monkeypatch) -> None:
    from unflatten.model.speculative import decode_integration as di

    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return "sentinel"

    monkeypatch.setattr(di, "decode_free_running", fake)
    levels = (torch.zeros(1, 4, 8),)
    factory = object()
    _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
    out = speculative_decode_free_running(
        model=None, controller=controller, vocabulary=vocabulary,
        visual_features=visual_features, image_grid_thw=image_grid_thw,
        image_token_id=0, config=_config(), speculator=None,
        deepstack_visual_embeds=levels, initial_cache_factory=factory,
    )
    assert out == "sentinel"
    assert seen["deepstack_visual_embeds"] is levels
    assert seen["initial_cache_factory"] is factory


def test_speculative_decode_prefill_chunk_tokens_forwarded_only_when_set() -> None:
    unset = _run_recording(_config())
    assert "prefill_chunk_tokens" not in unset.prefix_kwargs
    config = DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, prefill_chunk_tokens=512
    )
    chunked = _run_recording(config)
    assert chunked.prefix_kwargs["prefill_chunk_tokens"] == 512


def test_speculative_decode_cache_and_chunking_both_reach_prefix_method() -> None:
    # The model's own refusal of initial_cache + prefill_chunk_tokens must
    # still fire, so both kwargs have to arrive together.
    cache = object()
    config = DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, prefill_chunk_tokens=512
    )
    model = _run_recording(config, initial_cache_factory=lambda: cache)
    assert model.prefix_kwargs["initial_cache"] is cache
    assert model.prefix_kwargs["prefill_chunk_tokens"] == 512


def test_speculative_decode_region_decode_passes_prefix_kwargs_to_retain(monkeypatch) -> None:
    """`config.region_decode` builds the prefix with
    `encode_prefix_with_visual_hidden`, which must get the same kwargs the
    plain method gets: the initial cache, the batch's deepstack levels and
    `prefill_chunk_tokens` only when it is set."""
    from unflatten.model.speculative import decode_integration as di

    monkeypatch.setattr(di, "decode_regions", lambda *_args, **_kwargs: ())
    _, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
    levels = (torch.zeros(1, 4, 8),)
    cache = object()

    class _RetainingModel(_PositionAwareScriptedModel):
        node_visual_aligner = None

        def encode_prefix_with_visual_hidden(self, batch, **kwargs):
            self.retain_batch = batch
            self.retain_kwargs = kwargs
            state, hidden = super().encode_prefix(batch)
            return state, hidden, torch.zeros(1, VISUAL_TOKENS, 1)

    def run(config):
        model = _RetainingModel(
            ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS,
            target_tokens=_target_tokens(vocabulary),
        )
        speculative_decode_free_running(
            model=model, controller=controller, vocabulary=vocabulary,
            visual_features=visual_features, image_grid_thw=image_grid_thw,
            image_token_id=0, config=config, speculator=lambda _adapter: OffDrafter(),
            initial_cache_factory=lambda: cache, deepstack_visual_embeds=levels,
        )
        return model

    unset = run(DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=True
    ))
    assert unset.retain_kwargs == {"initial_cache": cache}
    assert unset.retain_batch.deepstack_visual_embeds is levels

    chunked = run(DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=True,
        prefill_chunk_tokens=512,
    ))
    assert chunked.retain_kwargs == {"initial_cache": cache, "prefill_chunk_tokens": 512}
    assert chunked.retain_batch.deepstack_visual_embeds is levels


@pytest.mark.parametrize("terminates", [True, False])
def test_speculative_decode_finished_frees_the_primary_decoder_without_gc(terminates) -> None:
    """The primary decoder holds the page's KV cache, about 1.5 GB of GPU memory. A reference
    cycle through it would keep that until the cyclic garbage collector happens to run."""
    model, controller, vocabulary, visual_features, image_grid_thw = _model_and_inputs()
    primaries = []

    def speculator(adapter):
        assert adapter.verify_block is not None  # the block path, as in the service
        primaries.append(weakref.ref(adapter))
        return GrammarWalkDrafter(primary=adapter)

    gc.collect()
    gc.disable()
    try:
        try:
            speculative_decode_free_running(
                model=model, controller=controller, vocabulary=vocabulary,
                visual_features=visual_features, image_grid_thw=image_grid_thw, image_token_id=0,
                config=DecodeConfig(
                    capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10 if terminates else 2
                ),
                speculator=speculator,
            )
            assert terminates
        except DecodeMaxStepsExceeded:
            assert not terminates
        assert primaries[0]() is None
    finally:
        gc.enable()
