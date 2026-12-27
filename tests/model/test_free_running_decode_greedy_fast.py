"""Greedy + close recovery with one device->host transfer (CPU tests).

Every expectation is a literal or the pre-change algorithm re-stated in
the test (`_ref_*`), never the code under test."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import free_running_decode as frd  # noqa: E402
from unflatten.model.free_running_decode import (  # noqa: E402
    LegalIds,
    _greedy_and_unmasked,
    _legal_packed_ids,
    _legal_tensor,
    _select_greedy,
)

from . import test_loop_guard_v2 as v2t  # noqa: E402
from . import test_loop_guard_v3 as v3t  # noqa: E402


def _ref_greedy(logits_row, legal_ids):
    """The pre-change `_select_greedy`."""
    legal = torch.tensor(list(legal_ids), dtype=torch.int64)
    scores = logits_row.index_select(0, legal)
    return int(legal[scores == scores.max()].min().item())


def test_select_greedy_tied_legal_max_returns_lowest_id():
    logits = torch.tensor([0.0, 5.0, 1.0, 5.0, 5.0])
    assert _select_greedy(logits, [4, 3, 1]) == 1
    assert _select_greedy(logits, [4, 3]) == 3


def test_greedy_and_unmasked_matches_first_max():
    logits = torch.tensor([2.0, 7.0, 7.0, 1.0])
    assert _greedy_and_unmasked(logits, [3, 2]) == (2, 1)


def test_legal_tensor_caches_text_list_only():
    device = torch.device("cpu")
    a = LegalIds([1, 2, 3])
    a.device_key = ("k", True, False)
    b = LegalIds([1, 2, 3])
    b.device_key = ("k", True, False)
    assert _legal_tensor(a, device) is _legal_tensor(b, device)
    assert _legal_tensor(a, device).tolist() == [1, 2, 3]

    keyless = LegalIds([4, 5])
    for ids in ([4, 5], keyless):
        first, second = _legal_tensor(ids, device), _legal_tensor(ids, device)
        assert first is not second
        assert first.tolist() == [4, 5]
        assert first.dtype == torch.int64


def test_legal_tensor_byte_mode_list_is_not_served_from_text_cache():
    device = torch.device("cpu")
    text = LegalIds([1, 2, 3])
    text.device_key = ("byte-test", False, False)
    _legal_tensor(text, device)
    byte_list = LegalIds([7, 8])  # byte mode: no key
    assert _legal_tensor(byte_list, device).tolist() == [7, 8]
    logits = torch.zeros(10)
    logits[[7, 8]] = 1.0
    assert _select_greedy(logits, byte_list) == 7
    assert _select_greedy(logits, [8]) == 8  # a `remaining` sublist


def test_legal_packed_ids_returns_fresh_list_with_key():
    state = v2t.state_after("FB", "SO", "PO", "RN", "TB", 5)
    first = _legal_packed_ids(v2t.CONTROLLER, state, v2t.VOCAB)
    second = _legal_packed_ids(v2t.CONTROLLER, state, v2t.VOCAB)
    assert first is not second
    assert first == second
    assert first.device_key is not None
    assert first.device_key == second.device_key

    structure = _legal_packed_ids(v2t.CONTROLLER, v2t.state_after("FB", "SO"), v2t.VOCAB)
    assert structure.device_key is None


def test_legal_packed_ids_key_carries_the_domain_flags():
    for tokens in (("FB", "SO", "PO", "RN", "TB", 5), ("FB", "SO", "PO", "RN", "TB")):
        state = v2t.state_after(*tokens)
        domain = v2t.CONTROLLER.allowed(state)
        key = _legal_packed_ids(v2t.CONTROLLER, state, v2t.VOCAB).device_key
        assert key[1:] == (domain.allow_text_end, domain.allow_byte_begin)


_SCENARIOS = [
    (("FB", "SO", "HO"), ("SC", "TFO")),  # illegal ancestor close -> recovery
    (("FB", "SO", "HO"), ("HC", "TFO")),  # legal closer, no intervention
    (("FB", "SO", "PO", "RN", "TB", 5), ("PC", 6)),  # text mode close
    (("FB", "SO", "SC"), ("ED", "PO")),  # root, end fragment
    (("FB", "SO", "TO", "RO", "CO"), ("RC", "PO")),  # unavailable
    (("FB", "SO"), ("PO", "TO")),  # plain greedy
]


def _row(ranked):
    return v2t.logits_preferring(*v2t.ids(*ranked))


def _old_style_decide(g, row, legal, domain, state, step):
    greedy = _ref_greedy(row, legal)
    recovered = g._close_recovery(row, legal, domain=domain, state=state, step=step, greedy=greedy)
    if recovered is not None:
        return recovered
    return g.select(row, legal, step=step, greedy=greedy)


@pytest.mark.parametrize(("tokens", "ranked"), _SCENARIOS)
def test_v2_decide_single_transfer_matches_reference(tokens, ranked):
    state = v2t.state_after(*tokens)
    row = _row(ranked)
    legal = _legal_packed_ids(v2t.CONTROLLER, state, v2t.VOCAB)
    domain = v2t.CONTROLLER.allowed(state)
    new, old = v2t.guard(), v2t.guard()
    got = new.decide(row, legal, domain=domain, state=state, step=3)
    want = _old_style_decide(old, row, legal, domain, state, 3)
    assert got == want
    assert new.interventions == old.interventions
    assert dict(new.counters) == dict(old.counters)


@pytest.mark.parametrize(("tokens", "ranked"), _SCENARIOS)
def test_v3_decide_matches_reference(tokens, ranked, monkeypatch):
    state = v2t.state_after(*tokens)
    row = _row(ranked)
    legal = _legal_packed_ids(v2t.CONTROLLER, state, v2t.VOCAB)
    domain = v2t.CONTROLLER.allowed(state)
    new, old = v3t.guard("r1"), v3t.guard("r1")
    got = new.decide(row, legal, domain=domain, state=state, step=3)

    monkeypatch.setattr(frd, "_greedy_and_unmasked", lambda r, ids: (_ref_greedy(r, ids), None))
    want = old.decide(row, legal, domain=domain, state=state, step=3)
    assert got == want
    assert new.interventions == old.interventions


def test_v3_decide_uses_one_greedy_and_unmasked_call(monkeypatch):
    calls = []
    real = frd._greedy_and_unmasked

    def spy(row, ids):
        calls.append(1)
        return real(row, ids)

    monkeypatch.setattr(frd, "_greedy_and_unmasked", spy)
    state = v2t.state_after("FB", "SO", "HO")
    legal = _legal_packed_ids(v2t.CONTROLLER, state, v2t.VOCAB)
    v3t.guard("r1").decide(
        _row(("SC", "TFO")), legal, domain=v2t.CONTROLLER.allowed(state), state=state, step=0
    )
    assert calls == [1]


def test_legal_tensor_cache_filled_in_inference_mode_still_indexes_grad_logits():
    device = torch.device("cpu")
    ids = LegalIds([1, 2, 3])
    ids.device_key = ("inference-mode-test", True, False)
    with torch.inference_mode():
        _legal_tensor(ids, device)
    legal = _legal_tensor(ids, device)
    assert not legal.is_inference()
    logits = torch.randn(10, requires_grad=True)
    logits.index_select(0, legal).sum().backward()
    assert logits.grad is not None
