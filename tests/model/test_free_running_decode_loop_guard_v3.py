"""DEC-055 loop guard v3 inside `decode_free_running`: R1 veto, R2 rewind
with an exact KV rollback, R4 force content, and the refusal/off paths.

The fake model is stateful through its cache object (the token prefix it
has seen), so a rewind that crops the cache wrongly changes what the model
says next; the KV path is decoded against the full-recompute path and the
two must agree token for token.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import loop_guard_v3 as v3  # noqa: E402
from unflatten.model.candidate_model import KVCacheSnapshot  # noqa: E402
from unflatten.model.capability_profile import (  # noqa: E402
    STANDALONE_V1_CAPABILITY_PROFILE,
    STANDALONE_V1_PROFILE_ID,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    DecodeMaxStepsExceeded,
    decode_free_running,
)
from unflatten.model.node_lifecycle import NodeLifecycleTracker  # noqa: E402
from unflatten.model.grammar_controller import build_controller_for_profile  # noqa: E402

from .loop_guard_v2_fixtures import (  # noqa: E402
    caps_payload,
    make_vocabulary,
    pack,
    qwen,
    use_caps,
    write_caps,
)
from .test_loop_guard_v3 import policy_payload  # noqa: E402

VOCAB = make_vocabulary()
CONTROLLER = build_controller_for_profile(VOCAB, STANDALONE_V1_CAPABILITY_PROFILE)
HIGH = 1000

N = {
    n: pack(n, VOCAB)
    for n in (
        "FRAGMENT_BEGIN",
        "SECTION_OPEN",
        "SECTION_CLOSE",
        "END_FRAGMENT",
        "PARAGRAPH_OPEN",
        "PARAGRAPH_CLOSE",
        "RUN_OPEN",
        "RUN_CLOSE",
        "TEXT_BEGIN",
        "TEXT_END",
        "TABLE_OPEN",
        "TABLE_CLOSE",
        "ROW_OPEN",
        "ROW_CLOSE",
        "CELL_OPEN",
        "CELL_CLOSE",
    )
}
FB, SO, SC, EF = N["FRAGMENT_BEGIN"], N["SECTION_OPEN"], N["SECTION_CLOSE"], N["END_FRAGMENT"]
PO, PC, RN, RNC = N["PARAGRAPH_OPEN"], N["PARAGRAPH_CLOSE"], N["RUN_OPEN"], N["RUN_CLOSE"]
TB, TE = N["TEXT_BEGIN"], N["TEXT_END"]
TO, TC, RO, RC, CO, CC = (
    N[k] for k in ("TABLE_OPEN", "TABLE_CLOSE", "ROW_OPEN", "ROW_CLOSE", "CELL_OPEN", "CELL_CLOSE")
)
Q5 = qwen(5, VOCAB)


@pytest.fixture
def install(tmp_path, monkeypatch):
    """v2 caps all HIGH (v2 never fires) and a v3 policy with small caps."""

    def _install(**policy_overrides):
        caps = caps_payload(text_run_cap=HIGH, periodic_cap={p: HIGH for p in range(1, 33)})
        use_caps(monkeypatch, write_caps(tmp_path, caps))
        path = tmp_path / "v3-policy.json"
        path.write_text(json.dumps(policy_payload(**policy_overrides)))
        monkeypatch.setattr(v3, "POLICY_PATH", path)

    return _install


class _Cache:
    """Fake KV state: the composite tokens fed so far (visual block + BOS
    count as `base`). `rollback_to` is the only way back, as in the real
    `IncrementalDecodeState`."""

    def __init__(self, tokens: tuple[int, ...], base: int, log: list):
        self.tokens, self.base, self.log = tokens, base, log

    def snapshot(self) -> KVCacheSnapshot:
        return KVCacheSnapshot(composite_len=self.base + len(self.tokens))

    def rollback_to(self, snapshot: KVCacheSnapshot) -> _Cache:
        keep = snapshot.composite_len - self.base
        if not 0 <= keep <= len(self.tokens):
            raise ValueError(f"cannot roll back to {snapshot}")
        self.log.append(("rollback", len(self.tokens), keep))
        return _Cache(self.tokens[:keep], self.base, self.log)


def _hidden(prefix: tuple[int, ...]) -> torch.Tensor:
    last = prefix[-1] if prefix else -1
    return torch.tensor([[float(len(prefix)), float(last)]])


class _PrefixModel:
    """Ranks tokens by `policy(prefix)` -- a function of the whole accepted
    prefix, read back from the hidden state. Both paths (KV and full
    recompute) derive the prefix from their own inputs only."""

    def __init__(self, policy):
        self.policy = policy
        self.log: list = []
        self.prefixes: dict[int, tuple[int, ...]] = {}

    def encode_prefix(self, batch):
        base = batch.composite_input_ids.shape[1]
        self.base = base
        self.prefixes[0] = ()
        return _Cache((), base, self.log), _hidden(())

    def encode_step(self, state, new_token_id):
        tokens = state.tokens + (int(new_token_id),)
        self.prefixes[len(tokens)] = tokens
        return _Cache(tokens, state.base, state.log), _hidden(tokens)

    def encode_hidden(self, batch):
        ids = batch.composite_input_ids[0].tolist()
        tokens = tuple(ids[2:])  # one visual placeholder + BOS
        self.prefixes[len(tokens)] = tokens
        return _hidden(tokens).unsqueeze(1), 0

    def composite_head(self, hidden):
        length = int(hidden[0, 0].item())
        prefix = self.prefixes[length]
        logits = torch.zeros(1, VOCAB.ranges.total_count)
        for rank, packed_id in enumerate(self.policy(prefix)):
            logits[0, packed_id] = 100.0 - rank
        return logits


def _decode(model, *, loop_guard="v3", arm=None, max_steps=400, use_kv_cache=True):
    return decode_free_running(
        model=model,
        controller=CONTROLLER,
        vocabulary=VOCAB,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=DecodeConfig(
            capability_profile_id=STANDALONE_V1_PROFILE_ID,
            max_steps=max_steps,
            loop_guard=loop_guard,
            loop_guard_v3_arm=arm,
        ),
        use_kv_cache=use_kv_cache,
    )


def _after_footer_table_policy(prefix: tuple[int, ...]) -> list[int]:
    """Page-20 shape: `FB SO PO PC`, then the model opens a table and emits
    empty cells forever; its second choice at the table is a text paragraph.
    After text it closes the section."""
    script = [FB, SO, PO, PC]
    if len(prefix) < len(script):
        return [script[len(prefix)]]
    last = prefix[-1]
    table = {TO: [RO], RO: [CO], CO: [PO], CC: [CO, RC], RC: [TC], TC: [SC], SC: [EF]}
    if last == PC and prefix[-2] == PO and TO not in prefix[4:]:
        return [TO, PO]  # first choice: the hallucinated table
    if last == PC and prefix[-2] == PO:
        return [CC]  # inside a cell
    if last == PO:
        return [PC, RN] if prefix[-2] == CO else [RN]
    paragraph = {RN: [TB], TB: [Q5], Q5: [TE], TE: [RNC], RNC: [PC]}
    if last == PC:
        return [SC]
    return table.get(last) or paragraph[last]


def _names(tokens) -> list[str]:
    from unflatten.model import events_vocab as ev

    names = {v: k for k, v in ev.TOKEN_IDS.items()}
    out = []
    for t in tokens:
        ref = VOCAB.unpack(t)
        out.append(names[ref.local_id] if hasattr(ref, "local_id") else "Q")
    return out


def test_v3_r1_vetoes_the_33rd_style_cell_and_the_page_terminates(install):
    install(text_free_unit_cap=3)
    raw = _decode(_PrefixModel(_after_footer_table_policy), arm="r1")
    # FB SO PO PC TO RO, 3 empty cells (12 tokens), CELL_OPEN vetoed -> RC TC SC EF
    assert _names(raw.accepted_tokens) == [
        "FRAGMENT_BEGIN",
        "SECTION_OPEN",
        "PARAGRAPH_OPEN",
        "PARAGRAPH_CLOSE",
        "TABLE_OPEN",
        "ROW_OPEN",
        *["CELL_OPEN", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "CELL_CLOSE"] * 3,
        "ROW_CLOSE",
        "TABLE_CLOSE",
        "SECTION_CLOSE",
        "END_FRAGMENT",
    ]
    (record,) = raw.issues
    assert record["kind"] == "loop_guard_v3" and record["arm"] == "r1"
    assert record["counters"]["unit_cap"] == 1 and record["loop_interventions"] == 1
    assert record["interventions"][0]["step"] == 18


def test_v3_r2_rewinds_to_the_table_open_and_writes_the_paragraph(install):
    install(text_free_unit_cap=3)
    model = _PrefixModel(_after_footer_table_policy)
    raw = _decode(model, arm="r2")
    # rewind to position 4 (TABLE_OPEN), banned there: the second choice PO
    # opens a text paragraph; no table remains.
    assert _names(raw.accepted_tokens) == [
        "FRAGMENT_BEGIN",
        "SECTION_OPEN",
        "PARAGRAPH_OPEN",
        "PARAGRAPH_CLOSE",
        "PARAGRAPH_OPEN",
        "RUN_OPEN",
        "TEXT_BEGIN",
        "Q",
        "TEXT_END",
        "RUN_CLOSE",
        "PARAGRAPH_CLOSE",
        "SECTION_CLOSE",
        "END_FRAGMENT",
    ]
    (record,) = raw.issues
    assert record["counters"]["rewind"] == 1
    assert record["interventions"][0] == {
        "step": 18,
        "rule": "rewind",
        "detector": "unit_cap",
        "period": 4,
        "count": 3,
        "to": 4,
        "banned": TO,
    }
    # the cache was cropped from 18 fed tokens back to 4, exactly once
    assert model.log == [("rollback", 18, 4)]


def test_v3_r2_kv_rollback_equals_full_recompute(install):
    install(text_free_unit_cap=3)
    kv = _decode(_PrefixModel(_after_footer_table_policy), arm="r2", use_kv_cache=True)
    full = _decode(_PrefixModel(_after_footer_table_policy), arm="r2", use_kv_cache=False)
    assert kv.accepted_tokens == full.accepted_tokens
    assert kv.issues == full.issues


def test_v3_r2_node_states_are_those_of_the_final_stream(install):
    install(text_free_unit_cap=3)
    raw = _decode(_PrefixModel(_after_footer_table_policy), arm="r2")
    replay = NodeLifecycleTracker()
    from unflatten.model import events_vocab as ev

    names = {v: k for k, v in ev.TOKEN_IDS.items()}
    for index, token in enumerate(raw.accepted_tokens):
        ref = VOCAB.unpack(token)
        if hasattr(ref, "local_id"):
            replay.apply_structural_token(names[ref.local_id], event_index=index, anchor=None)
    got = [(s.local_node_id, s.node_type, s.slot_kind) for s in raw.node_states]
    want = [(s.local_node_id, s.node_type, s.slot_kind) for s in replay.states]
    assert got == want
    assert all(s.node_type != "table" for s in raw.node_states)


def _reentering_policy(prefix: tuple[int, ...]) -> list[int]:
    """Like the page-20 shape, but after the ban the model writes one more
    empty paragraph and opens the same table again."""
    if len(prefix) < 4:
        return [[FB, SO, PO, PC][len(prefix)]]
    last = prefix[-1]
    in_table = prefix.count(TO) > prefix.count(TC)
    if last == PC and not in_table:
        return [SC] if TC in prefix else [TO, PO]
    if last == PC:
        return [CC]
    return {PO: [PC], TO: [RO], RO: [CO], CO: [PO], CC: [CO, RC], RC: [TC], TC: [SC], SC: [EF]}[
        last
    ]


def test_v3_r2_exhausted_rewinds_fall_back_to_the_veto(install):
    install(text_free_unit_cap=3, max_rewinds=1)
    raw = _decode(_PrefixModel(_reentering_policy), arm="r2")
    # rewind 1: TABLE_OPEN banned at 4 -> PO PC, then TABLE_OPEN at 6 loops
    # again; no rewind left, so the 4th CELL_OPEN is vetoed (R1 fallback).
    assert _names(raw.accepted_tokens) == [
        "FRAGMENT_BEGIN",
        "SECTION_OPEN",
        "PARAGRAPH_OPEN",
        "PARAGRAPH_CLOSE",
        "PARAGRAPH_OPEN",
        "PARAGRAPH_CLOSE",
        "TABLE_OPEN",
        "ROW_OPEN",
        *["CELL_OPEN", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE", "CELL_CLOSE"] * 3,
        "ROW_CLOSE",
        "TABLE_CLOSE",
        "SECTION_CLOSE",
        "END_FRAGMENT",
    ]
    (record,) = raw.issues
    assert (record["counters"]["rewind"], record["counters"]["rewind_exhausted"]) == (1, 1)


def _empty_paragraph_escape_policy(prefix: tuple[int, ...]) -> list[int]:
    """Page-14/20 shape: `FB SO`, 4 empty paragraphs, then PARAGRAPH_OPEN is
    the model's first wish, TABLE_OPEN its second; inside a paragraph it
    prefers to close it empty, else writes text."""
    if len(prefix) < 2:
        return [[FB, SO][len(prefix)]]
    last = prefix[-1]
    if last == PO:
        return [PC, RN]
    if last == PC and prefix.count(TO) > prefix.count(TC):
        return [CC]
    if last in (SO, PC):
        texts = sum(1 for t in prefix if t == Q5)
        return [SC] if texts else [PO, TO]
    if last == TO:
        return [RO]
    if last == RO:
        return [CO]
    if last == CO:
        return [PO]
    if last == CC:
        return [RC]
    if last == RC:
        return [TC]
    if last == TC:
        return [SC]
    return {RN: [TB], TB: [Q5], Q5: [TE], TE: [RNC], RNC: [PC], SC: [EF]}[last]


def test_v3_without_r4_escapes_the_empty_paragraph_bound_into_a_table(install):
    install(text_free_unit_cap=10)
    raw = _decode(_PrefixModel(_empty_paragraph_escape_policy), arm="r1")
    assert "TABLE_OPEN" in _names(raw.accepted_tokens)


def test_v3_r4_forces_content_instead_of_the_table(install):
    install(text_free_unit_cap=10)
    raw = _decode(_PrefixModel(_empty_paragraph_escape_policy), arm="r1+r4")
    assert _names(raw.accepted_tokens) == [
        "FRAGMENT_BEGIN",
        "SECTION_OPEN",
        *["PARAGRAPH_OPEN", "PARAGRAPH_CLOSE"] * 4,
        "PARAGRAPH_OPEN",
        "RUN_OPEN",
        "TEXT_BEGIN",
        "Q",
        "TEXT_END",
        "RUN_CLOSE",
        "PARAGRAPH_CLOSE",
        "SECTION_CLOSE",
        "END_FRAGMENT",
    ]
    (record,) = raw.issues
    assert record["counters"]["force_content"] >= 1 and record["loop_interventions"] == 0


def test_v3_max_steps_failure_carries_the_v3_record(install):
    install(text_free_unit_cap=HIGH, max_cells_per_row=HIGH, max_rows_per_table=HIGH)
    with pytest.raises(DecodeMaxStepsExceeded) as info:
        _decode(_PrefixModel(_after_footer_table_policy), arm="r1", max_steps=60)
    assert info.value.loop_guard_record["kind"] == "loop_guard_v3"


# ---------------------------------------------------------------------------
# refusal and off paths
# ---------------------------------------------------------------------------


def test_decode_config_refuses_an_arm_without_v3(install):
    install()
    with pytest.raises(ValueError, match="needs loop_guard='v3'"):
        DecodeConfig(
            capability_profile_id=STANDALONE_V1_PROFILE_ID, loop_guard="v2", loop_guard_v3_arm="r1"
        )


def test_decode_config_refuses_an_unknown_arm(install):
    install()
    with pytest.raises(ValueError, match="arm"):
        DecodeConfig(
            capability_profile_id=STANDALONE_V1_PROFILE_ID, loop_guard="v3", loop_guard_v3_arm="r5"
        )


def test_decode_config_refuses_v3_outside_standalone_profiles(install):
    install()
    with pytest.raises(ValueError, match="standalone-page"):
        DecodeConfig(capability_profile_id="s2-typed-widened-v1", loop_guard="v3")


def test_decode_config_v3_defaults_to_the_policy_arm(install):
    install()
    config = DecodeConfig(capability_profile_id=STANDALONE_V1_PROFILE_ID, loop_guard="v3")
    assert config.loop_guard_v3_arm is None


def _clean_policy(prefix):
    script = [FB, SO, PO, RN, TB, Q5, TE, RNC, PC, SC, EF]
    return [script[len(prefix)]]


def test_v2_and_none_decodes_never_read_the_v3_policy(install, monkeypatch, tmp_path):
    install()
    monkeypatch.setattr(v3, "POLICY_PATH", tmp_path / "missing.json")
    for loop_guard in (None, "v2"):
        raw = _decode(_PrefixModel(_clean_policy), loop_guard=loop_guard)
        assert len(raw.accepted_tokens) == 11
        assert all(i.get("kind") != "loop_guard_v3" for i in raw.issues)
    with pytest.raises(ValueError, match="cannot be read"):
        DecodeConfig(capability_profile_id=STANDALONE_V1_PROFILE_ID, loop_guard="v3")


class _RetainingPrefixModel(_PrefixModel):
    """`_PrefixModel` that also retains the prefix's visual hidden."""

    def __init__(self, policy):
        super().__init__(policy)
        self.visual_hidden = torch.tensor([[[7.0, 7.0]]])

    def encode_prefix_with_visual_hidden(self, batch):
        state, hidden = self.encode_prefix(batch)
        return state, hidden, self.visual_hidden


def test_decode_free_running_max_steps_with_region_decode_carries_visual_hidden(install):
    install(text_free_unit_cap=HIGH, max_cells_per_row=HIGH, max_rows_per_table=HIGH)
    model = _RetainingPrefixModel(_after_footer_table_policy)
    failures = {}
    for region_decode in (True, False):
        with pytest.raises(DecodeMaxStepsExceeded) as info:
            decode_free_running(
                model=model,
                controller=CONTROLLER,
                vocabulary=VOCAB,
                visual_features=torch.zeros(1, 1, 1),
                image_grid_thw=torch.tensor([[1, 1, 1]]),
                image_token_id=0,
                config=DecodeConfig(
                    capability_profile_id=STANDALONE_V1_PROFILE_ID,
                    max_steps=60,
                    loop_guard="v3",
                    loop_guard_v3_arm="r1",
                    region_decode=region_decode,
                ),
            )
        failures[region_decode] = info.value
    assert failures[True].visual_hidden is model.visual_hidden
    assert failures[False].visual_hidden is None
    assert failures[True].accepted_tokens == failures[False].accepted_tokens
