"""Scripted stub model and grammar fixtures shared by the speculative tests.

Moved out of ``test_decode_integration.py`` (plan P11) without changing their
behaviour; that module re-exports every name it used to define.
``scripted_fixture(illegal_argmax_at=...)`` is new: it builds the same model
with positions where an illegal id has the highest logit, so that the masked
and the unmasked argmax differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import composite_grammar as cg  # noqa: E402
from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model import events_vocab as ev  # noqa: E402

CAPABILITY_PROFILE_ID = "dense-v0-s1-exact-text-v1"
STRUCTURAL_PROFILE = "word-visual-v1.1"
VISUAL_TOKENS = 2

#: Matches `test_free_running_decode.py`'s own minimal complete document.
_MINIMAL_DOCUMENT = [
    "DOCUMENT_OPEN",
    "SECTION_OPEN",
    "SECTION_CLOSE",
    "DOCUMENT_CLOSE",
    "END_DOCUMENT",
]


def _make_vocabulary(*, native_vocab_size: int = 8) -> cv.CompositeVocabulary:
    def classify(native_id: int) -> tuple[str, ...] | None:
        return None

    allowlist_payload = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        native_vocab_size=native_vocab_size,
        classify=classify,
    )
    return cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "ab" * 32,
        allowlist_payload=allowlist_payload,
    )


def _controller(vocabulary: cv.CompositeVocabulary) -> cg.CompositeGrammarController:
    return cg.CompositeGrammarController(
        vocabulary=vocabulary,
        capability_profile_id=CAPABILITY_PROFILE_ID,
        structural_profile=STRUCTURAL_PROFILE,
    )


def _target_tokens(vocabulary: cv.CompositeVocabulary) -> list[int]:
    return [
        vocabulary.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[name])) for name in _MINIMAL_DOCUMENT
    ]


@dataclass(frozen=True, slots=True)
class _FakeCacheState:
    """A stand-in for `IncrementalDecodeState`, carrying only the one
    integer `FreeRunningPrimaryDecoder`'s rollback path needs -- exactly
    `KVCacheSnapshot`'s own "records only `composite_len`" shape."""

    composite_len: int

    def snapshot(self) -> int:
        return self.composite_len

    def rollback_to(self, snapshot: int) -> _FakeCacheState:
        return _FakeCacheState(composite_len=snapshot)

    def crop(self, n_tokens: int) -> _FakeCacheState:
        """`IncrementalDecodeState.crop`'s shape (RFC004 §37.1) --
        `verify_block` uses this to shed a rejected suffix after `encode_
        steps` sped forward the whole drafted block at once."""
        if n_tokens < 0 or n_tokens > self.composite_len:
            raise ValueError(f"cannot crop {n_tokens} tokens from {self.composite_len}")
        return _FakeCacheState(composite_len=self.composite_len - n_tokens)


class _PositionAwareScriptedModel:
    """Same contract as `test_free_running_decode.py`'s `_ScriptedModel`,
    except (1) state is threaded through `_FakeCacheState` rather than a
    mutable instance counter -- required for `FreeRunningPrimaryDecoder`'s
    genuine rollback (a rejected draft's exploration must never leave a
    trace, including in step bookkeeping), and (2) the "hidden state" it
    hands back is a one-hot encoding of the step index (dimension
    `len(target_tokens)`) instead of an uninformative constant, so an
    `MtpHeads` reading it CAN (if its weights say so) tell positions apart.
    Still ignores real tensor content otherwise: this proves control flow,
    never quality.

    `illegal_steps` (new, default empty = the old behaviour): at those step
    indices an illegal id (a Qwen id, never legal in structure mode) gets a
    HIGHER logit than the scripted legal target, so the unmasked argmax is
    illegal while the masked one is still the target."""

    def __init__(
        self,
        *,
        ranges: cv.PackedRanges,
        visual_tokens: int,
        target_tokens: list[int],
        illegal_steps: tuple[int, ...] = (),
    ):
        self.ranges = ranges
        self.visual_tokens = visual_tokens
        self.target_tokens = target_tokens
        self.illegal_steps = frozenset(illegal_steps)
        self.illegal_id = ranges.qwen_start + 1

    def _one_hot(self, step: int) -> torch.Tensor:
        # `step == len(target_tokens)` is the just-terminated position: a
        # drafter may still ask for a hidden state there (speculating past
        # a round that already reached `mode == "terminated"`, since
        # `run_speculative_decode`'s loop bound is `max_tokens`, not
        # grammar termination) even though `composite_head` is never
        # actually called on it -- `next_token`/`verify_step` both check
        # `mode == "terminated"` before touching `composite_head`. An
        # all-zero vector here is a harmless dummy, never inspected.
        vec = torch.zeros(1, len(self.target_tokens))
        if step < len(self.target_tokens):
            vec[0, step] = 1.0
        return vec

    def _logits_row(self, step: int) -> torch.Tensor:
        row = torch.full((self.ranges.total_count,), -100.0)
        row[self.target_tokens[step]] = 100.0
        if step in self.illegal_steps:
            row[self.illegal_id] = 200.0
        return row

    def encode_prefix(self, batch):
        composite_len = batch.composite_input_ids.shape[1] - self.visual_tokens - 1
        return _FakeCacheState(composite_len=composite_len), self._one_hot(composite_len)

    def encode_step(self, state: _FakeCacheState, new_token_id):
        del new_token_id
        new_state = _FakeCacheState(composite_len=state.composite_len + 1)
        return new_state, self._one_hot(new_state.composite_len)

    def encode_steps(self, state: _FakeCacheState, new_token_ids):
        """RFC004 §37.1/§37.4 (W6-2): the batched counterpart `verify_block`
        (`FreeRunningPrimaryDecoder`) needs -- `len(new_token_ids)`
        successive `encode_step`-shaped hidden states, stacked into one
        `(1, k, d)` tensor, for a `_FakeCacheState` advanced by the whole
        block at once."""
        if not new_token_ids:
            raise ValueError("encode_steps requires at least one token")
        rows = []
        current = state
        for _token_id in new_token_ids:
            current = _FakeCacheState(composite_len=current.composite_len + 1)
            rows.append(self._one_hot(current.composite_len))
        return torch.cat(rows, dim=0).unsqueeze(0), current

    def composite_head(self, hidden):
        """`(1, D) -> (1, total_count)` (single-token path), or, batched
        (`_verify_block`'s 2026-09-28 fix), `(1, T, D) -> (1, T,
        total_count)`: each of the `T` one-hot rows is read independently,
        same as `T` separate single-row calls would produce."""
        if hidden.dim() == 3:
            steps = hidden[0].argmax(dim=-1).tolist()
            logits = torch.stack([self._logits_row(step) for step in steps]).unsqueeze(0)
            return logits
        step = int(hidden.reshape(-1).argmax().item())
        return self._logits_row(step).unsqueeze(0)


def _model_and_inputs() -> tuple[
    _PositionAwareScriptedModel, cg.CompositeGrammarController, cv.CompositeVocabulary,
    torch.Tensor, torch.Tensor,
]:
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    target_tokens = _target_tokens(vocabulary)
    model = _PositionAwareScriptedModel(
        ranges=vocabulary.ranges, visual_tokens=VISUAL_TOKENS, target_tokens=target_tokens
    )
    visual_features = torch.zeros(1, VISUAL_TOKENS, 1)
    image_grid_thw = torch.tensor([[1, 1, VISUAL_TOKENS]])
    return model, controller, vocabulary, visual_features, image_grid_thw


def scripted_fixture(
    *, illegal_argmax_at: tuple[int, ...] = ()
) -> tuple[
    _PositionAwareScriptedModel, dict[str, Any], cv.CompositeVocabulary,
    cg.CompositeGrammarController,
]:
    """`(model, inputs, vocabulary, controller)`; `inputs` are the keyword
    arguments `decode_free_running` takes besides model/controller/vocabulary/
    config.

    `illegal_argmax_at` is given in EXPORT ROW indices: row `i` is the hidden
    state after feeding token `i`, which the model reads at step `i + 1`, so
    the illegal logit is scripted at model step `i + 1`. The free-running
    decode reads the same steps and still decodes the legal target there."""
    vocabulary = _make_vocabulary()
    controller = _controller(vocabulary)
    model = _PositionAwareScriptedModel(
        ranges=vocabulary.ranges,
        visual_tokens=VISUAL_TOKENS,
        target_tokens=_target_tokens(vocabulary),
        illegal_steps=tuple(row + 1 for row in illegal_argmax_at),
    )
    inputs = {
        "visual_features": torch.zeros(1, VISUAL_TOKENS, 1),
        "image_grid_thw": torch.tensor([[1, 1, VISUAL_TOKENS]]),
        "image_token_id": 0,
    }
    return model, inputs, vocabulary, controller
