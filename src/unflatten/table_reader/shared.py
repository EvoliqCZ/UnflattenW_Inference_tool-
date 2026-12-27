"""The table reader on the resident base model: no second Qwen3-VL-4B.

For one job the merged weights `W + s*B*A` are written into the resident linears in place (at the
first table crop), and the originals are copied back from a RAM copy when the job ends. `base_dirty`
is true from before the first write until the last original is back; while it is true the resident
model must not be used. A restore is always a copy, never a subtraction, and allocates no GPU
memory."""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn

from unflatten import table_reader
from unflatten.model import weights_file
from unflatten.model.candidate_loader import QWEN_CANDIDATE_MODEL_ID, QWEN_CANDIDATE_REVISION
from unflatten.table_reader import weights
from unflatten.table_reader.runtime import (
    MAX_NEW_TOKENS,
    ReadFn,
    TableReader,
    read_fn,
)

log = logging.getLogger(__name__)


class BaseWeightsUnusable(RuntimeError):
    """The resident base weights are not known to be the originals."""


def _bytes_of(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)


class SharedBaseTableReader(TableReader):
    """`prepare()` once at model load, then every job inside `with reader.reading():`.

    `make_read(hf_model)` is injected by tests; the default is the pinned processor with `read_fn`.
    `read_page` is inherited: a failed read or merge is an `error` on the readings."""

    def __init__(
        self,
        weights_path: Path,
        *,
        hf_model: Any,
        device: str,
        model_id: str = QWEN_CANDIDATE_MODEL_ID,
        revision: str = QWEN_CANDIDATE_REVISION,
        max_new_tokens: int = MAX_NEW_TOKENS,
        make_read: Callable[[Any], ReadFn] | None = None,
        draft: bool = False,
    ) -> None:
        super().__init__(
            weights_path, device=device, model_id=model_id, revision=revision,
            max_new_tokens=max_new_tokens, draft=draft,
        )
        self._hf_model = hf_model
        self._make_read = make_read or self._default_read
        self._state: dict[str, torch.Tensor] = {}
        self._targets: list = []
        self._originals: list[torch.Tensor] = []
        self._in_session = False
        self._merge_error: Exception | None = None
        self._merge_ms = 0.0
        self.base_dirty = False

    def _default_read(self, hf_model: Any) -> ReadFn:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(self._model_id, revision=self._revision)
        return read_fn(
            hf_model, processor, self._device, **({"draft": True} if self._draft else {})
        )

    def prepare(self) -> str:
        """Check the weights and the targets, load the LoRA state and the processor, keep a RAM
        copy of the originals, then prove the restore with one merge and a bitwise comparison.
        Returns the sha256 of the weights file; for a pinned safetensors conversion, that of its
        `.pt` original."""
        if self.base_dirty:  # a RAM copy taken now would keep merged weights as originals
            raise BaseWeightsUnusable("the base weights are not the originals")
        path = weights_file.resolve(self._weights_path)
        digest = weights_file.origin_sha256(path)
        expected = table_reader.EXPECTED_WEIGHTS_SHA256
        if digest != expected:
            raise ValueError(f"table reader weights sha256 is {digest}, expected {expected}")
        if self._hf_model is None:
            raise ValueError("the shared table reader needs the resident HF model")
        targets = weights.target_linears(self._hf_model)
        for name, _, _, linear in targets:
            if type(linear) is not nn.Linear:
                raise ValueError(f"target {name} is {type(linear).__name__}, not nn.Linear")
        self._state = weights_file.load(path)
        read = self._make_read(self._hf_model)
        self._targets = targets
        self._originals = [t[3].weight.detach().to("cpu", copy=True) for t in targets]
        rope_deltas = self._hf_model.model.rope_deltas
        self.base_dirty = True
        try:
            weights.merge_lora_state(self._hf_model, self._state)
        finally:
            self._restore(rope_deltas, verify=True)
        self._read = read
        self.weights_sha256 = digest
        return digest

    @contextlib.contextmanager
    def reading(self) -> Iterator[None]:
        """One job. The first table crop merges; leaving copies every original back."""
        if self.base_dirty:
            raise BaseWeightsUnusable("the base weights are not the originals")
        if self._read is None:
            raise RuntimeError("prepare() must succeed before reading()")
        if self._in_session:  # the inner exit would restore under the outer job
            raise RuntimeError("reading() does not nest")
        rope_deltas = self._hf_model.model.rope_deltas
        self._in_session = True
        try:
            yield
        finally:
            self._in_session = False
            merged = self._merge_error is None
            self._merge_error = None  # its traceback holds GPU tensors of the failed merge
            if self.base_dirty:
                start = time.perf_counter()
                self._restore(rope_deltas)
                if merged:
                    log.info(
                        "table_reader_shared_exchange merge_ms=%.1f restore_ms=%.1f",
                        self._merge_ms, (time.perf_counter() - start) * 1000,
                    )

    def _reader(self) -> ReadFn:
        if not self._in_session:
            raise RuntimeError("the shared table reader reads only inside reading()")
        if not self.base_dirty:
            # stays if the merge is cut short by something that is not an Exception
            self._merge_error = BaseWeightsUnusable("the merge did not finish")
            self.base_dirty = True
            start = time.perf_counter()
            try:
                weights.merge_lora_state(self._hf_model, self._state)
            except Exception as exc:  # noqa: BLE001 -- remembered for the job, re-raised
                self._merge_error = exc
                raise
            self._merge_error = None
            self._merge_ms = (time.perf_counter() - start) * 1000
        if self._merge_error is not None:  # no second merge over half-merged weights
            raise self._merge_error
        return self._read

    def _restore(self, rope_deltas: Any, *, verify: bool = False) -> None:
        """Copy every original back and only then clear `base_dirty`."""
        try:
            with torch.no_grad():
                for (name, _, _, linear), saved in zip(
                    self._targets, self._originals, strict=True
                ):
                    if saved.shape != linear.weight.shape:  # `copy_` would broadcast
                        raise RuntimeError(f"RAM copy of {name} has another shape")
                    linear.weight.copy_(saved)
                    if verify and not torch.equal(_bytes_of(linear.weight), _bytes_of(saved)):
                        raise RuntimeError(f"restore of {name} is not bit-exact")
            self._hf_model.model.rope_deltas = rope_deltas
        except Exception as exc:  # noqa: BLE001 -- not swallowed: leaves as BaseWeightsUnusable
            log.error("table_reader_shared_restore_failed error=%s", type(exc).__name__)
            raise BaseWeightsUnusable("the original base weights were not restored") from exc
        self.base_dirty = False
