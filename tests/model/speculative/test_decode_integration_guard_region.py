"""RFC004 §37.4-5 (W6-2, DEC-047 dormant): `speculative_decode_free_running`
now supports `config.loop_guard` and `config.region_decode`, over COMMITTED
tokens only (module docstring of `decode_integration.py`). Both cases here
use `OffDrafter` -- every round falls back to the single-token primary-only
path -- so the acceptance criterion is exact: the speculative wrapper must
reproduce `decode_free_running`'s own output bit-for-bit under the SAME
config, on the SAME (freshly built, identically seeded) model."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tests.model.test_free_running_decode_kv_cache import (  # noqa: E402
    CAPABILITY_PROFILE_ID,
    _build_model,
    _packed_minimal_document,
    _patch_scripted_head,
    _vocabulary,
)
from tests.model.test_free_running_decode_kv_cache import (  # noqa: E402
    _controller as _kv_cache_controller,
)
from tests.model.test_free_running_decode_loop_guard_v2 import (  # noqa: E402
    CONTROLLER as GUARD_V2_CONTROLLER,
)
from tests.model.test_free_running_decode_loop_guard_v2 import (  # noqa: E402
    VOCAB as GUARD_V2_VOCAB,
)
from tests.model.test_free_running_decode_loop_guard_v2 import (  # noqa: E402
    _leader_model,
    _PolicyModel,
)
from unflatten.model.capability_profile import STANDALONE_V1_PROFILE_ID  # noqa: E402
from unflatten.model.free_running_decode import DecodeConfig, decode_free_running  # noqa: E402
from unflatten.model.speculative.decode_integration import (  # noqa: E402
    speculative_decode_free_running,
)
from unflatten.model.speculative.drafter import OffDrafter  # noqa: E402


class _GuardCacheState:
    """`FreeRunningPrimaryDecoder`'s KV-state contract (`.snapshot`/`.
    rollback_to`) over `_PolicyModel`'s otherwise state-free (`self.
    accepted`-list-driven) cache stand-in. Rollback is never actually
    exercised by these `OffDrafter` tests (every round is a direct
    primary-only fallback, never a rejected draft), so it only needs to
    exist to satisfy `FreeRunningPrimaryDecoder.__init__`."""

    def snapshot(self):
        return None

    def rollback_to(self, _snapshot):
        raise AssertionError("OffDrafter never rejects a draft; rollback is not expected here")


class _RollbackSafeLeaderModel(_PolicyModel):
    """`_leader_model`'s script/policy, plumbed through `_GuardCacheState`
    instead of `_PolicyModel`'s own bare `None` state -- the speculative
    wrapper's KV-cache adapter requires `.snapshot()` on whatever
    `encode_prefix` returns."""

    def encode_prefix(self, batch):
        return _GuardCacheState(), torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        self.accepted.append(int(new_token_id))
        return _GuardCacheState(), torch.zeros(1, 1)


def _leader_model_rollback_safe() -> _RollbackSafeLeaderModel:
    template = _leader_model()
    return _RollbackSafeLeaderModel(script=template.script, policy=template.policy)


def _node_summary(states):
    return tuple(
        (s.local_node_id, s.slot_kind, s.node_type, s.parent_local_node_id,
         s.open_event_index, s.leaf_event_index, s.resume_event_index, s.close_event_index)
        for s in states
    )


class TestLoopGuardV2Equivalence:
    def test_speculative_with_off_drafter_matches_primary_only_under_guard_v2(self, caps_v2):
        caps_v2(text_run_cap=3)
        config = DecodeConfig(
            capability_profile_id=STANDALONE_V1_PROFILE_ID, max_steps=40, loop_guard="v2"
        )
        primary = decode_free_running(
            model=_leader_model_rollback_safe(),
            controller=GUARD_V2_CONTROLLER,
            vocabulary=GUARD_V2_VOCAB,
            visual_features=torch.zeros(1, 1, 1),
            image_grid_thw=torch.tensor([[1, 1, 1]]),
            image_token_id=0,
            config=config,
        )
        speculative = speculative_decode_free_running(
            model=_leader_model_rollback_safe(),
            controller=GUARD_V2_CONTROLLER,
            vocabulary=GUARD_V2_VOCAB,
            visual_features=torch.zeros(1, 1, 1),
            image_grid_thw=torch.tensor([[1, 1, 1]]),
            image_token_id=0,
            config=config,
            speculator=lambda _primary: OffDrafter(),
        )
        assert speculative.accepted_tokens == primary.accepted_tokens
        assert _node_summary(speculative.node_states) == _node_summary(primary.node_states)
        assert speculative.issues == primary.issues


@pytest.fixture
def caps_v2(tmp_path, monkeypatch):
    from tests.model.loop_guard_v2_fixtures import caps_payload, use_caps, write_caps
    from unflatten.model.loop_guard_v2_caps import load_loop_guard_v2_caps

    def _install(**kwargs):
        periodic = {p: 1000 for p in range(1, 33)}
        periodic.update(kwargs.pop("periodic", {}))
        kwargs.setdefault("text_run_cap", 1000)
        path = write_caps(tmp_path, caps_payload(periodic_cap=periodic, **kwargs))
        use_caps(monkeypatch, path)
        return load_loop_guard_v2_caps(path)

    return _install


class TestRegionDecodeEquivalence:
    def test_speculative_with_off_drafter_matches_primary_only_under_region_decode(self):
        vocabulary = _vocabulary()
        controller = _kv_cache_controller(vocabulary)
        target_tokens = _packed_minimal_document(vocabulary)
        config = DecodeConfig(
            capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=True
        )
        visual_features = torch.randn(1, 5, 6)
        image_grid_thw = torch.tensor([[1, 2, 10]])

        primary_model, candidate = _build_model(vocabulary)
        _patch_scripted_head(primary_model, target_tokens, vocabulary.ranges)
        primary = decode_free_running(
            model=primary_model,
            controller=controller,
            vocabulary=vocabulary,
            visual_features=visual_features,
            image_grid_thw=image_grid_thw,
            image_token_id=candidate.image_token_id,
            config=config,
        )

        speculative_model, candidate2 = _build_model(vocabulary)
        _patch_scripted_head(speculative_model, target_tokens, vocabulary.ranges)
        speculative = speculative_decode_free_running(
            model=speculative_model,
            controller=controller,
            vocabulary=vocabulary,
            visual_features=visual_features,
            image_grid_thw=image_grid_thw,
            image_token_id=candidate2.image_token_id,
            config=config,
            speculator=lambda _primary: OffDrafter(),
        )

        assert speculative.accepted_tokens == primary.accepted_tokens
        assert _node_summary(speculative.node_states) == _node_summary(primary.node_states)
        assert speculative.region_predictions == primary.region_predictions
        assert len(speculative.region_predictions) > 0

    def test_initial_cache_factory_reaches_the_region_decode_prefix(self, monkeypatch):
        """2026-09-28: `speculative_decode_free_running` had no
        `initial_cache_factory` parameter at all (module docstring: "the
        prefix pass below always calls the encode-prefix method with no
        extra kwargs") -- port of the same fix `decode_free_running` needed
        for `config.region_decode=True`."""
        vocabulary = _vocabulary()
        controller = _kv_cache_controller(vocabulary)
        target_tokens = _packed_minimal_document(vocabulary)
        config = DecodeConfig(
            capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=True
        )
        model, candidate = _build_model(vocabulary)
        _patch_scripted_head(model, target_tokens, vocabulary.ranges)
        retained = model.encode_prefix_with_visual_hidden
        seen_caches = []
        built = []

        class _FakeCache:
            pass

        def fake_factory():
            cache = _FakeCache()
            built.append(cache)
            return cache

        def capture_initial_cache(batch, **kwargs):
            seen_caches.append(kwargs.get("initial_cache"))
            return retained(batch)

        monkeypatch.setattr(model, "encode_prefix_with_visual_hidden", capture_initial_cache)
        speculative_decode_free_running(
            model=model,
            controller=controller,
            vocabulary=vocabulary,
            visual_features=torch.randn(1, 5, 6),
            image_grid_thw=torch.tensor([[1, 2, 10]]),
            image_token_id=candidate.image_token_id,
            config=config,
            speculator=lambda _primary: OffDrafter(),
            initial_cache_factory=fake_factory,
        )
        assert seen_caches == built
        assert len(built) == 1

    def test_region_decode_without_support_raises(self):
        vocabulary = _vocabulary()
        controller = _kv_cache_controller(vocabulary)
        config = DecodeConfig(
            capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=True
        )

        class _NoRegionModel:
            def encode_prefix(self, batch):
                return None, torch.zeros(1, 1)

        with pytest.raises(ValueError, match="region_decode"):
            speculative_decode_free_running(
                model=_NoRegionModel(),
                controller=controller,
                vocabulary=vocabulary,
                visual_features=torch.randn(1, 5, 6),
                image_grid_thw=torch.tensor([[1, 1, 5]]),
                image_token_id=0,
                config=config,
                speculator=lambda _primary: OffDrafter(),
            )
