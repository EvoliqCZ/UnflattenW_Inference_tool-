"""Hidden-state taps of every fed composite position, recorded during one decode.

Moved out of ``scripts/dspark_rehearsal.py`` (``TapStore``) so the runtime can use it too. The
recording is the same: the model's ``encode_step`` / ``encode_steps`` are wrapped so they also
ask for ``hidden_taps``, and the taps are keyed by the composite position they were computed at.
A rejected draft's positions are overwritten when the real token is later fed there, and only
committed positions are ever read.

One difference to the script's version: :meth:`TapCapture.patched` puts back exactly what the
model instance held before (an instance attribute that was there is restored, one that was not
is deleted), so a model that was decoded through once is the same object it was before.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

__all__ = ["TapCapture"]

_PATCHED = (
    "encode_step", "encode_steps", "encode_prefix", "encode_prefix_with_visual_hidden"
)


class TapCapture:
    def __init__(self, model: Any, layers: tuple[int, ...]) -> None:
        self._model = model
        self._layers = layers
        self.base: int | None = None
        self.by_position: dict[int, Any] = {}

    @contextlib.contextmanager
    def patched(self) -> Iterator[TapCapture]:
        import torch

        model = self._model
        instance_dict = vars(model)
        saved = {name: instance_dict[name] for name in _PATCHED if name in instance_dict}
        originals = {name: getattr(model, name) for name in _PATCHED}

        def encode_step(state: Any, new_token_id: int) -> Any:
            new_state, hidden, taps = originals["encode_step"](
                state, new_token_id, hidden_taps=self._layers
            )
            self.by_position[state.composite_len] = torch.stack([tap[0] for tap in taps])
            return new_state, hidden

        def encode_steps(state: Any, new_token_ids: Any) -> Any:
            hidden, new_state, taps = originals["encode_steps"](
                state, new_token_ids, hidden_taps=self._layers
            )
            for offset in range(len(new_token_ids)):
                self.by_position[state.composite_len + offset] = taps[:, 0, offset, :]
            return hidden, new_state

        def encode_prefix_with_visual_hidden(batch: Any, **kwargs: Any) -> Any:
            state, last_hidden, visual_hidden = originals["encode_prefix_with_visual_hidden"](
                batch, **kwargs
            )
            self.base = state.composite_len
            self.by_position.clear()
            return state, last_hidden, visual_hidden

        def encode_prefix(batch: Any, **kwargs: Any) -> Any:
            # `region_decode=False` builds the prefix here instead of in the visual-hidden
            # variant; both reset the page the same way.
            state, last_hidden = originals["encode_prefix"](batch, **kwargs)
            self.base = state.composite_len
            self.by_position.clear()
            return state, last_hidden

        model.encode_step = encode_step
        model.encode_steps = encode_steps
        model.encode_prefix = encode_prefix
        model.encode_prefix_with_visual_hidden = encode_prefix_with_visual_hidden
        try:
            yield self
        finally:
            for name in _PATCHED:
                if name in saved:
                    setattr(model, name, saved[name])
                else:
                    delattr(model, name)

    def taps_after(self, n_committed: int) -> Any:
        """Taps recorded when committed token ``n_committed - 1`` was fed:
        ``(n_taps, hidden_dim)``."""
        if self.base is None:
            raise RuntimeError("TapCapture read before the prefix pass")
        return self.by_position[self.base + n_committed - 1]
