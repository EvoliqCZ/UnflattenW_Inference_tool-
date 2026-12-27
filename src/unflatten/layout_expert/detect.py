"""Model input and box decoding of the layout expert.

Ported (not imported: product code does not import scripts/) from
`scripts/table_detect/train_layout.py::to_pixels` and
`scripts/table_detect/eval_layout.py::{decode_page, select_dets}`
(last change of scripts/table_detect at the time of the port). Parity is held by
tests/layout_expert/test_detect.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from unflatten.layout_expert import (
    CLASS_IDS,
    DEDUP_IOU,
    RAW_FLOOR,
    SCORE_THRESHOLD,
    ExpertBox,
    ExpertPage,
    RawDetection,
    RawExpertPage,
)

if TYPE_CHECKING:
    import torch
    from PIL import Image


def to_pixels(image: Image.Image, size: int) -> torch.Tensor:
    """Model input: squeezed to size x size, RGB in 0..1."""
    import numpy as np
    import torch
    from PIL import Image as _Image

    image = image.resize((size, size), _Image.BILINEAR)
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)


def _iou(a: list[float], b: list[float]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def decode_raw(logits, pred_boxes, floor: float = RAW_FLOOR) -> tuple[RawDetection, ...]:
    """Every (query, class) with sigmoid score >= floor, boxes unrounded on the 0..1000 page grid.
    Same arithmetic and order as `scripts/table_detect/eval_layout.decode_page` (held by a test)."""
    import torch

    scores = torch.sigmoid(logits.float())
    cx, cy, w, h = pred_boxes.float().unbind(-1)
    xyxy = (
        torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0.0, 1.0) * 1000.0
    )
    out = []
    for name, cid in CLASS_IDS.items():
        for q in torch.nonzero(scores[:, cid] >= floor).flatten().tolist():
            out.append(RawDetection(name, float(scores[q, cid]), tuple(float(v) for v in xyxy[q])))
    return tuple(out)


def select_boxes(raw, width_px: int, height_px: int) -> tuple[ExpertBox, ...]:
    """Merge-policy view: score >= SCORE_THRESHOLD, same-class duplicates (IoU >= DEDUP_IOU, best
    score wins) dropped, boxes in whole page pixels, ordered top to bottom then left."""
    dets = [(d.label, d.score, list(d.box_1000)) for d in raw if d.score >= SCORE_THRESHOLD]
    keep: list[tuple[str, float, list[float]]] = []
    for d in sorted(dets, key=lambda d: -d[1]):
        if all(k[0] != d[0] or _iou(k[2], d[2]) < DEDUP_IOU for k in keep):
            keep.append(d)
    out = [
        ExpertBox(
            label,
            round(score * 1_000_000),
            (
                round(b[0] * width_px / 1000),
                round(b[1] * height_px / 1000),
                round(b[2] * width_px / 1000),
                round(b[3] * height_px / 1000),
            ),
        )
        for label, score, b in keep
    ]
    out = [e for e in out if e.box_px[2] > e.box_px[0] and e.box_px[3] > e.box_px[1]]
    return tuple(sorted(out, key=lambda e: (e.box_px[1], e.box_px[0])))


def decode_boxes(logits, pred_boxes, width_px: int, height_px: int) -> tuple[ExpertBox, ...]:
    """Findings of one page with score >= SCORE_THRESHOLD, de-duplicated, in page pixels."""
    return select_boxes(decode_raw(logits, pred_boxes), width_px, height_px)


def expert_page(raw: RawExpertPage) -> ExpertPage:
    return ExpertPage(
        select_boxes(raw.detections, raw.width_px, raw.height_px),
        raw.width_px,
        raw.height_px,
        raw.error,
    )
