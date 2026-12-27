"""LayoutExpert: loads the pinned fine-tuned detector lazily and runs it, one page at a time.

`detect` never raises: any failure becomes an `ExpertPage` with empty boxes and the exception name
in `error`, so the Word chain degrades to the MoE-only result (RFC004-ERRATA-016 E1). The gate
verdict of this expert is FAIL; it is accepted by the owner's exception (DEC-094 addendum A).
"""

from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from unflatten.layout_expert import (
    BASE_REPO,
    BASE_REVISION,
    CLASS_IDS,
    EXPECTED_WEIGHTS_SHA256,
    INPUT_SIZE,
    ExpertPage,
    RawExpertPage,
)
from unflatten.layout_expert.detect import decode_raw, expert_page, to_pixels
from unflatten.model import weights_file

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

log = logging.getLogger(__name__)


def verify_weights(path: Path, expected: str = EXPECTED_WEIGHTS_SHA256) -> str:
    """sha256 of the file (of its `.pt` original for a pinned safetensors conversion); ValueError
    naming both hashes when it is not the pinned one."""
    actual = weights_file.origin_sha256(path)
    if actual != expected:
        raise ValueError(f"layout expert weights {path}: sha256 {actual}, pinned {expected}")
    return actual


def load_state(model, checkpoint: Mapping) -> None:
    """Strictly load the EMA weights of a trainer checkpoint into a base with the pinned classes."""
    if "ema" not in checkpoint:
        raise ValueError("not a trainer EMA checkpoint (no 'ema' state)")
    label2id = model.config.label2id
    for name, cid in CLASS_IDS.items():
        if label2id.get(name) != cid:
            raise ValueError(f"base class {name!r} has id {label2id.get(name)}, pinned {cid}")
    model.load_state_dict(checkpoint["ema"], strict=True)


def load_heron(*, weights_path: Path, device: str, base_dir: Path | None = None):
    """The pinned base with the expert's EMA weights, fp32, eval mode.

    With `base_dir` the base is read from that directory only (offline, a one-package bundle);
    without it, from the hub at the pinned revision. Agreement of the real weights with the gate
    is checked in plan 2026-12-20-layout-expert-merge-wiring Task 10 step 3.
    """
    from transformers import RTDetrV2ForObjectDetection

    if base_dir is None:
        model = RTDetrV2ForObjectDetection.from_pretrained(BASE_REPO, revision=BASE_REVISION)
    else:
        model = RTDetrV2ForObjectDetection.from_pretrained(str(base_dir), local_files_only=True)
    checkpoint = weights_file.load(weights_path)
    load_state(model, checkpoint)
    return model.float().to(device).eval()


class LayoutExpert:
    def __init__(
        self,
        weights_path: Path,
        *,
        device: str = "cuda",
        load: Callable | None = None,
        base_dir: Path | None = None,
    ):
        self._weights_path = Path(weights_path)
        self._device = device
        self._load = load or load_heron
        # passed on only when set, so a `load` without the argument keeps working
        self._base = {} if base_dir is None else {"base_dir": Path(base_dir)}
        self._model = None
        self._load_error: str | None = None
        self.weights_sha256: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if self._load_error is not None:  # a failed load is final: no reload per page
            raise _LoadFailed(self._load_error)
        try:
            path = weights_file.resolve(self._weights_path)
            digest = verify_weights(path, EXPECTED_WEIGHTS_SHA256)
            model = self._load(weights_path=path, device=self._device, **self._base)
        except Exception as exc:  # noqa: BLE001 - recorded and reported on every page
            self._load_error = type(exc).__name__
            log.warning("layout expert failed to load: %s: %s", type(exc).__name__, exc)
            raise _LoadFailed(self._load_error) from exc
        self.weights_sha256 = digest
        self._model = model

    def load(self) -> str:
        """Eager load for a caller that cannot run without the expert. Returns the weights sha256;
        raises RuntimeError naming the exception class when the expert cannot be loaded."""
        try:
            self._ensure_loaded()
        except _LoadFailed as exc:
            raise RuntimeError(f"layout expert cannot be loaded: {exc}") from exc
        assert self.weights_sha256 is not None
        return self.weights_sha256

    def detect_raw(self, png: bytes) -> RawExpertPage:
        """Raw detections (floor RAW_FLOOR) of one page; never raises."""
        sha = hashlib.sha256(png).hexdigest()
        width = height = 0
        try:
            from PIL import Image

            with Image.open(io.BytesIO(png)) as raw:
                image = raw.convert("RGB")
            width, height = image.size
            self._ensure_loaded()
            import torch

            with torch.no_grad():
                x = to_pixels(image, INPUT_SIZE)[None].to(self._device)
                out = self._model(pixel_values=x)
                dets = decode_raw(out.logits[0], out.pred_boxes[0])
            return RawExpertPage(dets, width, height, sha, None)
        except _LoadFailed as exc:
            return RawExpertPage((), width, height, sha, str(exc))
        except Exception as exc:  # noqa: BLE001 - detect_raw never raises
            return RawExpertPage((), width, height, sha, type(exc).__name__)

    def detect(self, png: bytes) -> ExpertPage:
        return expert_page(self.detect_raw(png))


class _LoadFailed(Exception):
    """Internal: the final load failure, carrying the original exception name."""
