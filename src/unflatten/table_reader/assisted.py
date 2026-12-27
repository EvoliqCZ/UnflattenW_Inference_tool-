"""A greedy read in fewer forward passes (`table-reader-draft.v0`).

A draft is a run of token ids copied from a source (a similar table) or from the answer so far.
One forward pass checks it: only the tokens the model would have chosen itself are kept, followed by
the model's own next token. A draft never decides a token. Token ids are document text: nothing here
logs them or puts them into an exception."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers import DynamicCache

MAX_DRAFT = 31
LONGEST_MATCH = 8
SHORTEST_MATCH = 1


@dataclass(frozen=True)
class ReadCounts:
    passes: int  # forward passes after the prefill
    tokens: int  # length of the returned answer
    drafted: int  # tokens proposed to those passes
    accepted: int  # proposed tokens that are in the answer


def _ngrams(tokens: Sequence[int], end: int):
    """The runs of `SHORTEST_MATCH..LONGEST_MATCH` tokens that stop before `end`."""
    for n in range(SHORTEST_MATCH, min(LONGEST_MATCH, end) + 1):
        yield tuple(tokens[end - n : end])


class Drafter:
    """Proposes the next tokens of one answer: one instance per answer, which only grows."""

    def __init__(self, sources: Sequence[Sequence[int]]) -> None:
        self._sources = [list(source) for source in sources]
        # per source: run of tokens -> the places after it that have a follower, ascending
        self._places: list[dict[tuple[int, ...], list[int]]] = []
        for source in self._sources:
            places: dict[tuple[int, ...], list[int]] = {}
            for end in range(1, len(source)):
                for key in _ngrams(source, end):
                    places.setdefault(key, []).append(end)
            self._places.append(places)
        self._cursors = [0] * len(self._sources)
        self._own: dict[tuple[int, ...], int] = {}  # run -> its latest place in the answer
        self._indexed = 0  # places 1.._indexed of the answer are in `_own`
        self._last: tuple[int, int] | None = None  # (source, place) of the last proposal

    def propose(self, answer: Sequence[int], limit: int) -> list[int]:
        """At most `min(MAX_DRAFT, limit)` tokens: what follows the longest match of the answer's
        last tokens. At equal length a source beats the answer itself, and the first such source
        wins."""
        # the newest token has no follower yet
        for end in range(self._indexed + 1, len(answer)):
            for key in _ngrams(answer, end):
                self._own[key] = end
            self._indexed = end
        self._last = None
        limit = min(MAX_DRAFT, limit)
        if limit <= 0:
            return []
        for n in range(min(LONGEST_MATCH, len(answer)), SHORTEST_MATCH - 1, -1):
            key = tuple(answer[-n:])
            for index, places in enumerate(self._places):
                if ends := places.get(key):
                    # the nearest at or after the last used place, else the nearest before it
                    end = ends[min(bisect_left(ends, self._cursors[index]), len(ends) - 1)]
                    self._last = (index, end)
                    return self._sources[index][end : end + limit]
            if (end := self._own.get(key)) is not None:
                return list(answer[end : end + limit])
        return []

    def accept(self, count: int) -> None:
        """Move the place in the last proposal's source past its `count` accepted tokens."""
        if self._last is not None and count > 0:
            index, end = self._last
            self._cursors[index] = end + count


def generate_checked(
    model,
    inputs: Mapping[str, Tensor],
    *,
    drafter: Drafter,
    max_new_tokens: int,
    eos_token_ids: Collection[int],
) -> tuple[list[int], ReadCounts]:
    """Greedy decoding of one Qwen3-VL prompt, as `model.generate(do_sample=False)` without logits
    processors. Returns the new tokens, the end token included."""
    if inputs["input_ids"].shape[0] != 1:
        raise ValueError("generate_checked reads a batch of one")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    eos = frozenset(eos_token_ids)
    device = inputs["input_ids"].device
    cache = DynamicCache()
    passes = drafted = accepted = 0
    with torch.inference_mode():
        # The prefill. An empty cache makes the model compute this image's positions anew
        # (`rope_deltas` is model state); every later pass continues from them and the cache length.
        logits = model(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        answer = [int(logits[0, -1].float().argmax())]
        while answer[-1] not in eos and len(answer) < max_new_tokens:
            # leave room for the model's own token after the draft
            draft = drafter.propose(answer, max_new_tokens - len(answer) - 1)
            fed = [answer[-1], *draft]
            logits = model(
                input_ids=torch.tensor([fed], device=device),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=len(fed),
            ).logits
            chosen = logits[0].float().argmax(dim=-1).tolist()
            right = 0
            while right < len(draft) and draft[right] == chosen[right]:
                right += 1
            before = len(answer)
            for token in chosen[: right + 1]:
                answer.append(token)
                if token in eos:
                    break
            taken = min(right, len(answer) - before)
            drafter.accept(taken)
            cache.crop(right - len(draft))  # rejected tokens must not stay
            passes += 1
            drafted += len(draft)
            accepted += taken
    return answer, ReadCounts(passes, len(answer), drafted, accepted)
