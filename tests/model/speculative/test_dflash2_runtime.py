"""DFlash 2 decode adapter, checkpoint loader and its own compatibility hash (plan task 10).

The loader tests run on checkpoints written by the real trainer function. Every refusal is
asserted by the exception class and by what must not have happened, and each has its own
case, so a check that is removed turns exactly its test red.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.model.speculative import _dflash2_checkpoint as fx  # noqa: E402
from tests.model.speculative._scripted import (  # noqa: E402
    CAPABILITY_PROFILE_ID,
    _PositionAwareScriptedModel,
    _target_tokens,
    scripted_fixture,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    decode_free_running,
)
from unflatten.model.speculative.decode_integration import (  # noqa: E402
    speculative_decode_free_running,
)
from unflatten.model.speculative.dflash2 import (
    DFlash2SpeculativeDrafter,
    LoadedDFlash2Drafter,
    dflash2_drafter_target_compatibility_hash,
    greedy_path,
    load_dflash2_drafter,
)
from unflatten.model.speculative.drafter import DecoderSnapshot  # noqa: E402
from unflatten.model.speculative.drafter_target import TargetIdentity  # noqa: E402


def _config() -> DecodeConfig:
    return DecodeConfig(capability_profile_id=CAPABILITY_PROFILE_ID)


def _node_summary(states):
    return tuple(
        (s.local_node_id, s.slot_kind, s.node_type, s.parent_local_node_id,
         s.open_event_index, s.leaf_event_index, s.resume_event_index, s.close_event_index)
        for s in states
    )


# ---------------------------------------------------------------------------
# adapter
# ---------------------------------------------------------------------------


class _FakeTaps:
    """Stands in for `TapCapture.taps_after`: counts reads, returns `(n_taps, hidden_dim)`."""

    def __init__(self, cfg) -> None:
        self.shape = (len(cfg.dspark_hidden_taps), cfg.hidden_dim)
        self.calls = 0

    def taps_after(self, n_committed: int):
        self.calls += 1
        return torch.full(self.shape, 0.1 * n_committed)


class _Primary:
    """The slice of the primary decoder the adapter touches."""

    def __init__(self, anchor=7) -> None:
        self.anchor = anchor
        self.hidden_calls: list[tuple[int, ...]] = []

    def next_token(self, prefix):
        return self.anchor

    def hidden_before(self, prefix):
        self.hidden_calls.append(prefix)
        return torch.full((1, fx.DIM), 9.0)


def _random_drafter(vocabulary_size: int, *, seed: int = 4):
    cfg = fx.config(vocab_size=vocabulary_size)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    from unflatten.model.speculative.dflash2 import DFlash2Drafter

    model = DFlash2Drafter(
        cfg, frozen_token_embedding_weight=torch.randn(vocabulary_size, fx.DIM, generator=gen),
        frozen_output_head_weight=torch.randn(vocabulary_size, fx.DIM, generator=gen),
        frozen_output_head_bias=torch.zeros(vocabulary_size),
    )
    return model.eval()


def test_speculative_decode_dflash2_random_drafter_output_identical_to_off() -> None:
    """Exact greedy acceptance: an untrained drafter may only change speed, never the result."""
    model, inputs, vocabulary, controller = scripted_fixture()
    plain = decode_free_running(
        model=model, controller=controller, vocabulary=vocabulary, config=_config(), **inputs
    )
    drafter_model = _random_drafter(vocabulary.ranges.total_count)
    capture = _FakeTaps(drafter_model.config)
    spec_model, spec_inputs, _v, _c = scripted_fixture()
    spec = speculative_decode_free_running(
        model=spec_model, controller=controller, vocabulary=vocabulary, config=_config(),
        **spec_inputs,
        speculator=lambda primary: DFlash2SpeculativeDrafter(
            model=drafter_model, primary=primary, taps_after=capture.taps_after
        ),
    )
    assert spec.accepted_tokens == plain.accepted_tokens
    assert _node_summary(spec.node_states) == _node_summary(plain.node_states)
    assert capture.calls > 0  # the drafter really drafted


class _OracleBlockModel:
    """Duck-typed drafter model proposing the true continuation (anchor first)."""

    def __init__(self, target_tokens, block) -> None:
        self.target_tokens, self.block = target_tokens, block
        self.config = fx.config()
        self.calls = 0

    def draft_block(self, *, hidden_taps, prefix_tokens, first_token, top_k=None):
        self.calls += 1
        n = len(prefix_tokens)
        assert first_token == self.target_tokens[n]  # the adapter passed the primary's own pick
        return tuple(self.target_tokens[n : n + self.block])


def test_speculative_decode_dflash2_oracle_drafter_accepts_whole_blocks() -> None:
    model, inputs, vocabulary, controller = scripted_fixture()
    target = _target_tokens(vocabulary)
    counts = {"encode_step": 0, "encode_steps": 0}
    original_step, original_steps = model.encode_step, model.encode_steps

    def counting_step(state, token_id):
        counts["encode_step"] += 1
        return original_step(state, token_id)

    def counting_steps(state, token_ids):
        counts["encode_steps"] += 1
        return original_steps(state, token_ids)

    model.encode_step, model.encode_steps = counting_step, counting_steps
    oracle = _OracleBlockModel(target, block=4)
    capture = _FakeTaps(oracle.config)
    result = speculative_decode_free_running(
        model=model, controller=controller, vocabulary=vocabulary, config=_config(), **inputs,
        speculator=lambda primary: DFlash2SpeculativeDrafter(
            model=oracle, primary=primary, taps_after=capture.taps_after
        ),
    )
    assert result.accepted_tokens == tuple(target)
    assert oracle.calls > 0
    assert counts["encode_steps"] >= 1  # a block was verified in one forward
    assert counts["encode_step"] + counts["encode_steps"] < len(target)  # fewer rounds than tokens


class _TappedScriptedModel(_PositionAwareScriptedModel):
    """The scripted model with the ``hidden_taps`` returns and both prefix methods of the real
    one. A tap's value is the composite position it was computed at."""

    node_visual_aligner = None

    def encode_prefix(self, batch, **kwargs):
        return super().encode_prefix(batch)

    def encode_prefix_with_visual_hidden(self, batch, **kwargs):
        state, hidden = super().encode_prefix(batch)
        return state, hidden, torch.zeros(1, 2, 1)

    def encode_step(self, state, new_token_id, *, hidden_taps=None):
        new_state, hidden = super().encode_step(state, new_token_id)
        if hidden_taps is None:
            return new_state, hidden
        taps = [torch.full((1, fx.DIM), float(state.composite_len)) for _ in hidden_taps]
        return new_state, hidden, taps

    def encode_steps(self, state, new_token_ids, *, hidden_taps=None):
        hidden, new_state = super().encode_steps(state, new_token_ids)
        if hidden_taps is None:
            return hidden, new_state
        k = len(new_token_ids)
        taps = torch.stack([
            torch.stack([torch.full((fx.DIM,), float(state.composite_len + i)) for i in range(k)])
            for _ in hidden_taps
        ]).unsqueeze(1)
        return hidden, new_state, taps


class _TapCheckingOracle(_OracleBlockModel):
    """An oracle that also checks the taps it was handed are those of the last committed token."""

    def __init__(self, target_tokens, block, capture) -> None:
        super().__init__(target_tokens, block)
        self.capture = capture
        self.tap_positions: list[float] = []

    def draft_block(self, *, hidden_taps, prefix_tokens, first_token, top_k=None):
        self.tap_positions.append(float(hidden_taps[0][0]))
        assert float(hidden_taps[0][0]) == self.capture.base + len(prefix_tokens) - 1
        return super().draft_block(
            hidden_taps=hidden_taps, prefix_tokens=prefix_tokens, first_token=first_token,
            top_k=top_k,
        )


@pytest.mark.parametrize("region_decode", [True, False])
def test_speculative_decode_dflash2_real_tap_capture_drafts_with_and_without_region_decode(
    monkeypatch, region_decode: bool
) -> None:
    """Review round 1: with `region_decode=False` the prefix is `encode_prefix`, so a capture
    that only hooked the visual-hidden prefix never got its base and every draft failed closed."""
    from unflatten.model.speculative import decode_integration as di
    from unflatten.model.speculative.tap_capture import TapCapture

    monkeypatch.setattr(di, "decode_regions", lambda *_args, **_kwargs: ())
    _model, inputs, vocabulary, controller = scripted_fixture()
    target = _target_tokens(vocabulary)
    model = _TappedScriptedModel(
        ranges=vocabulary.ranges, visual_tokens=2, target_tokens=target
    )
    capture = TapCapture(model, fx.TAPS)
    oracle = _TapCheckingOracle(target, block=4, capture=capture)
    built: list[DFlash2SpeculativeDrafter] = []

    def make(primary):
        built.append(DFlash2SpeculativeDrafter(
            model=oracle, primary=primary, taps_after=capture.taps_after
        ))
        return built[-1]

    config = DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=region_decode
    )
    with capture.patched():
        result = speculative_decode_free_running(
            model=model, controller=controller, vocabulary=vocabulary, config=config, **inputs,
            speculator=make,
        )
    assert result.accepted_tokens == tuple(target)
    assert built[0].last_error is None
    assert oracle.calls > 0 and oracle.tap_positions  # a non-empty proposal was made


def test_dflash2_speculative_drafter_empty_prefix_proposes_nothing() -> None:
    oracle = _OracleBlockModel([1, 2, 3], block=2)
    capture = _FakeTaps(oracle.config)
    adapter = DFlash2SpeculativeDrafter(
        model=oracle, primary=_Primary(), taps_after=capture.taps_after
    )
    assert adapter.draft(DecoderSnapshot()) == ()
    assert oracle.calls == 0 and capture.calls == 0 and adapter.last_error is None


@pytest.mark.parametrize("anchor", [None, "x", 7.0])
def test_dflash2_speculative_drafter_anchor_not_an_int_proposes_nothing(anchor) -> None:
    oracle = _OracleBlockModel([1, 2, 3], block=2)
    capture = _FakeTaps(oracle.config)
    adapter = DFlash2SpeculativeDrafter(
        model=oracle, primary=_Primary(anchor=anchor), taps_after=capture.taps_after
    )
    assert adapter.draft(DecoderSnapshot(committed_tokens=(1,))) == ()
    assert oracle.calls == 0


def test_dflash2_speculative_drafter_final_tap_appends_primary_hidden_state() -> None:
    seen = {}

    class _Model(_OracleBlockModel):
        def draft_block(self, *, hidden_taps, prefix_tokens, first_token, top_k=None):
            seen["taps"] = hidden_taps
            return (first_token,)

    cfg = fx.config(dspark_final_tap=True)
    model = _Model([1, 2, 3], block=2)
    model.config = cfg
    primary = _Primary()
    adapter = DFlash2SpeculativeDrafter(
        model=model, primary=primary, taps_after=_FakeTaps(cfg).taps_after
    )
    assert adapter.draft(DecoderSnapshot(committed_tokens=(5, 6))) == (7,)
    assert len(seen["taps"]) == len(cfg.dspark_hidden_taps) + 1
    assert float(seen["taps"][-1][0]) == 9.0 and primary.hidden_calls == [(5, 6)]


def test_dflash2_speculative_drafter_no_final_tap_does_not_touch_the_primary_hidden_state() -> None:
    oracle = _OracleBlockModel([1, 2, 3], block=2)
    primary = _Primary()
    adapter = DFlash2SpeculativeDrafter(
        model=oracle, primary=primary, taps_after=_FakeTaps(oracle.config).taps_after
    )
    oracle.target_tokens = [0, 7, 3]
    adapter.draft(DecoderSnapshot(committed_tokens=(5,)))
    assert primary.hidden_calls == []


def test_dflash2_speculative_drafter_draft_error_fails_closed_and_records_error() -> None:
    class _Broken(_OracleBlockModel):
        def draft_block(self, **kwargs):
            raise ValueError("boom")

    model = _Broken([1, 2, 3], block=2)
    adapter = DFlash2SpeculativeDrafter(
        model=model, primary=_Primary(), taps_after=_FakeTaps(model.config).taps_after
    )
    assert adapter.draft(DecoderSnapshot(committed_tokens=(1,))) == ()
    assert isinstance(adapter.last_error, ValueError) and str(adapter.last_error) == "boom"


def test_dflash2_speculative_drafter_tap_read_error_fails_closed() -> None:
    def taps_after(_n):
        raise RuntimeError("read before the prefix pass")

    model = _OracleBlockModel([1, 2, 3], block=2)
    adapter = DFlash2SpeculativeDrafter(model=model, primary=_Primary(), taps_after=taps_after)
    assert adapter.draft(DecoderSnapshot(committed_tokens=(1,))) == ()
    assert isinstance(adapter.last_error, RuntimeError) and model.calls == 0


def test_dflash2_speculative_drafter_lattice_shape_for_future_tree_builder() -> None:
    model = fx.drafter()
    adapter = DFlash2SpeculativeDrafter(
        model=model, primary=_Primary(anchor=3), taps_after=_FakeTaps(model.config).taps_after
    )
    snapshot = DecoderSnapshot(committed_tokens=(1, 2, 3))
    lattice = adapter.lattice(snapshot)
    assert lattice is not None and lattice.anchor == 3
    assert tuple(lattice.candidate_ids.shape) == (fx.BLOCK - 1, fx.TOP_K)
    assert tuple(lattice.edge_logits.shape) == (fx.BLOCK - 1, fx.TOP_K, fx.TOP_K)
    # the lattice and the draft are the same walk
    assert greedy_path(lattice) == adapter.draft(snapshot)
    assert adapter.draft(snapshot)[0] == 3 and len(adapter.draft(snapshot)) == fx.BLOCK


def test_dflash2_speculative_drafter_lattice_for_empty_prefix_or_error_is_none() -> None:
    model = fx.drafter()
    adapter = DFlash2SpeculativeDrafter(
        model=model, primary=_Primary(), taps_after=_FakeTaps(model.config).taps_after
    )
    assert adapter.lattice(DecoderSnapshot()) is None and adapter.last_error is None
    adapter = DFlash2SpeculativeDrafter(
        model=model, primary=_Primary(), taps_after=lambda _n: 1 / 0
    )
    assert adapter.lattice(DecoderSnapshot(committed_tokens=(1,))) is None
    assert isinstance(adapter.last_error, ZeroDivisionError)


# ---------------------------------------------------------------------------
# compatibility hash
# ---------------------------------------------------------------------------

_SHA = "sha256:" + "5" * 64


def test_dflash2_drafter_target_compatibility_hash_pinned_literal() -> None:
    """The hash is a persisted identity: it must not move when code around it changes."""
    value = dflash2_drafter_target_compatibility_hash(
        fx.bypass_identity(), fx.config(), drafter_weights_sha256=_SHA
    )
    # measured once at this commit; a stability pin, not an independent derivation
    assert value == "sha256:a6de7a21d0b585150b64b0a82ab96bb75061344b9282d9a5f651ffece71baa08"


def test_dflash2_drafter_target_compatibility_hash_weights_changed_hash_changes() -> None:
    base = dflash2_drafter_target_compatibility_hash(
        fx.identity(), fx.config(), drafter_weights_sha256=_SHA
    )
    other = dflash2_drafter_target_compatibility_hash(
        fx.identity(), fx.config(), drafter_weights_sha256="sha256:" + "6" * 64
    )
    assert base != other


def test_dflash2_drafter_target_compatibility_hash_visual_profile_changed_hash_changes() -> None:
    base = dflash2_drafter_target_compatibility_hash(
        fx.identity(), fx.config(), drafter_weights_sha256=_SHA
    )
    other = dflash2_drafter_target_compatibility_hash(
        fx.identity(visual_profile_id="other-profile"), fx.config(), drafter_weights_sha256=_SHA
    )
    assert base != other


@pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(TargetIdentity)])
def test_dflash2_drafter_target_compatibility_hash_every_identity_field_changes_hash(
    name: str,
) -> None:
    """Generic over the fields of `TargetIdentity`: a field added later is covered without a
    list to update, because the hash is taken over `dataclasses.asdict`."""
    base = dflash2_drafter_target_compatibility_hash(
        fx.identity(), fx.config(), drafter_weights_sha256=_SHA
    )
    changed = dflash2_drafter_target_compatibility_hash(
        fx.identity(**{name: "changed-" + name}), fx.config(), drafter_weights_sha256=_SHA
    )
    assert changed != base


def test_dflash2_drafter_target_compatibility_hash_config_changed_hash_changes() -> None:
    base = dflash2_drafter_target_compatibility_hash(
        fx.identity(), fx.config(), drafter_weights_sha256=_SHA
    )
    other = dflash2_drafter_target_compatibility_hash(
        fx.identity(), fx.config(dflash2_selector_rank=8), drafter_weights_sha256=_SHA
    )
    assert base != other


def test_dflash2_drafter_target_compatibility_hash_domain_differs_from_v1_hash() -> None:
    from unflatten.model.speculative.dflash import drafter_target_compatibility_hash

    target = fx.bypass_identity()
    v1 = drafter_target_compatibility_hash(
        target_checkpoint_hash=target.checkpoint_sha256,
        tokenizer_identity=target.tokenizer_artifact_set_hash,
        structural_vocabulary_hash=target.structural_vocabulary_hash, config=fx.config(),
    )
    v2 = dflash2_drafter_target_compatibility_hash(
        target, fx.config(), drafter_weights_sha256=_SHA
    )
    assert v1 != v2


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------


def _load(path: Path, **overrides) -> LoadedDFlash2Drafter:
    kwargs = dict(frozen_tables=fx.tables(), target_identity=fx.identity(), device="cpu")
    kwargs.update(overrides)
    return load_dflash2_drafter(path, **kwargs)


def _sha256_of(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


_MANIFEST_FIELDS = [
    "run_class", "deliverable", "target_identity", "taps_binding_hash", "decode_policy_hash",
    "export_mode", "hidden_taps", "dtype", "loop_guard", "loop_guard_v3_arm",
    "loop_guard_policy_sha256", "frozen_tables_sha256", "drafter_config",
]
