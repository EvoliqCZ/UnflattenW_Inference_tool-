"""`TapCapture`: the taps of every fed composite position, recorded by patching the model's
encode methods for the length of one decode (plan task 10; moved from the rehearsal script)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.speculative.tap_capture import TapCapture  # noqa: E402


@dataclass(frozen=True)
class _State:
    composite_len: int


class _FakeModel:
    """Class-level methods, like the real model: the patch lands on the instance."""

    def __init__(self, base: int) -> None:
        self.base = base
        self.tag = 0.0  # added to every tap, so a test can tell which pass wrote a row

    def encode_step(self, state, new_token_id, *, hidden_taps=None):
        new_state = _State(state.composite_len + 1)
        hidden = torch.zeros(1, 3)
        if hidden_taps is None:
            return new_state, hidden
        taps = [torch.full((1, 3), float(state.composite_len) + self.tag) for _ in hidden_taps]
        return new_state, hidden, taps

    def encode_steps(self, state, new_token_ids, *, hidden_taps=None):
        k = len(new_token_ids)
        hidden = torch.zeros(1, k, 3)
        new_state = _State(state.composite_len + k)
        if hidden_taps is None:
            return hidden, new_state
        taps = torch.stack([
            torch.stack(
                [torch.full((3,), float(state.composite_len + i) + self.tag) for i in range(k)]
            )
            for _ in hidden_taps
        ]).unsqueeze(1)  # (n_taps, 1, k, 3)
        return hidden, new_state, taps

    def encode_prefix(self, batch, **kwargs):
        return _State(self.base), torch.zeros(1, 3)

    def encode_prefix_with_visual_hidden(self, batch, **kwargs):
        return _State(self.base), torch.zeros(1, 3), torch.zeros(1, 1, 3)


def test_tap_capture_taps_after_reads_position_of_last_committed_token() -> None:
    model = _FakeModel(base=100)
    capture = TapCapture(model, (0, 1))
    with capture.patched():
        state, _h, _v = model.encode_prefix_with_visual_hidden(None)
        state, _h = model.encode_step(state, 1)  # committed token 0 -> position 100
        _hidden, state = model.encode_steps(state, [2, 3, 4])  # positions 101..103
    assert float(capture.taps_after(1)[0, 0]) == 100.0
    assert float(capture.taps_after(4)[1, 0]) == 103.0
    assert capture.taps_after(1).shape == (2, 3)


def test_tap_capture_read_before_prefix_refuses() -> None:
    with pytest.raises(RuntimeError, match="prefix"):
        TapCapture(_FakeModel(base=1), (0,)).taps_after(1)


def test_tap_capture_patched_restores_instance_attributes_that_existed_before() -> None:
    model = _FakeModel(base=0)

    def own_encode_step(state, new_token_id):
        return _State(state.composite_len + 1), torch.zeros(1, 3)

    model.encode_step = own_encode_step  # an instance attribute that was there before
    with TapCapture(model, (0,)).patched():
        assert model.encode_step is not own_encode_step
    assert model.encode_step is own_encode_step


def test_tap_capture_patched_deletes_instance_attributes_that_did_not_exist_before() -> None:
    model = _FakeModel(base=0)
    names = ("encode_step", "encode_steps", "encode_prefix", "encode_prefix_with_visual_hidden")
    assert not any(name in vars(model) for name in names)
    with TapCapture(model, (0,)).patched():
        assert all(name in vars(model) for name in names)
    assert not any(name in vars(model) for name in names)
    assert len(model.encode_step(_State(0), 1)) == 2  # the class method answers again


def test_tap_capture_patched_restores_after_an_exception_inside_the_block() -> None:
    model = _FakeModel(base=0)
    with pytest.raises(ZeroDivisionError):
        with TapCapture(model, (0,)).patched():
            1 / 0  # noqa: B018
    assert "encode_steps" not in vars(model)


def test_tap_capture_rejected_draft_positions_overwritten_by_committed_tokens() -> None:
    model = _FakeModel(base=10)
    capture = TapCapture(model, (0,))
    with capture.patched():
        state, _h, _v = model.encode_prefix_with_visual_hidden(None)
        model.tag = 0.25  # the drafted block of three tokens (positions 10..12)
        model.encode_steps(state, [1, 2, 3])
        assert float(capture.taps_after(3)[0, 0]) == 12.25
        # rolled back to one committed token; the real stream is fed again from position 11
        model.tag = 0.5
        model.encode_steps(_State(state.composite_len + 1), [9, 9])
    assert float(capture.taps_after(1)[0, 0]) == 10.25  # position 10 was not fed again
    assert float(capture.taps_after(2)[0, 0]) == 11.5  # overwritten by the committed token
    assert float(capture.taps_after(3)[0, 0]) == 12.5
    assert set(capture.by_position) == {10, 11, 12}


def test_tap_capture_plain_prefix_sets_the_base_like_the_region_prefix() -> None:
    """`region_decode=False` builds the prefix with `encode_prefix`, not the visual-hidden one."""
    model = _FakeModel(base=7)
    capture = TapCapture(model, (0,))
    with capture.patched():
        state, hidden = model.encode_prefix(None, initial_cache="cache")
        assert capture.base == 7 and hidden.shape == (1, 3)
        state, _h = model.encode_step(state, 1)
    assert float(capture.taps_after(1)[0, 0]) == 7.0


def test_tap_capture_plain_prefix_clears_taps_of_an_earlier_page() -> None:
    model = _FakeModel(base=0)
    capture = TapCapture(model, (0,))
    with capture.patched():
        state, _h = model.encode_prefix(None)
        model.encode_step(state, 1)
        assert set(capture.by_position) == {0}
        model.encode_prefix(None)
        assert capture.by_position == {}


def test_tap_capture_prefix_wrappers_forward_kwargs_to_the_wrapped_methods() -> None:
    """`initial_cache` and `prefill_chunk_tokens` must reach the real prefix methods."""
    seen: dict[str, dict] = {}

    class _Recording(_FakeModel):
        def encode_prefix(self, batch, **kwargs):
            seen["encode_prefix"] = kwargs
            return super().encode_prefix(batch, **kwargs)

        def encode_prefix_with_visual_hidden(self, batch, **kwargs):
            seen["visual"] = kwargs
            return super().encode_prefix_with_visual_hidden(batch, **kwargs)

    model = _Recording(base=3)
    with TapCapture(model, (0,)).patched():
        model.encode_prefix(None, initial_cache="cache", prefill_chunk_tokens=512)
        model.encode_prefix_with_visual_hidden(
            None, initial_cache="cache2", prefill_chunk_tokens=256
        )
    assert seen["encode_prefix"] == {"initial_cache": "cache", "prefill_chunk_tokens": 512}
    assert seen["visual"] == {"initial_cache": "cache2", "prefill_chunk_tokens": 256}
