"""VC-1 region maps: what the layout expert found on a page raster, the
protected-token mask derived from it, and a keyed JSON cache.

Pure module: no detector code. A map carries hashes, labels, scores and boxes
only, never document text. The cache key is (layout checkpoint sha256, raster
sha256); a missing file is `None`, a file that disagrees with its key is
`RegionMapMismatch`, so a stale map is never read as "no regions".
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

SCHEMA_ID = "unflatten.vc1-region-map/v1"

_SHA = re.compile(r"[0-9a-f]{64}")
_MAP_KEYS = {
    "schema",
    "raster_sha256",
    "layout_checkpoint_sha256",
    "width_px",
    "height_px",
    "boxes",
}
_BOX_KEYS = {"label", "score", "bbox_px"}


class RegionMapMismatch(ValueError):
    """The stored map is not the one its key names, or is malformed."""


@dataclass(frozen=True)
class RegionBox:
    label: str
    score: float
    bbox_px: tuple[float, float, float, float]


@dataclass(frozen=True)
class RegionMap:
    raster_sha256: str
    layout_checkpoint_sha256: str
    width_px: int
    height_px: int
    boxes: tuple[RegionBox, ...]


def _check_sha(name: str, value: object) -> None:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f"{name} must be 64 lowercase hex characters")


def _validate(rm: RegionMap, error: type[ValueError]) -> None:
    extra = set(vars(rm)) - {f.name for f in dataclasses.fields(RegionMap)}
    if extra:
        raise error(f"region map has unexpected fields {sorted(extra)}")
    try:
        _check_sha("raster_sha256", rm.raster_sha256)
        _check_sha("layout_checkpoint_sha256", rm.layout_checkpoint_sha256)
    except ValueError as exc:
        raise error(str(exc)) from exc
    if (
        not (isinstance(rm.width_px, int) and isinstance(rm.height_px, int))
        or rm.width_px <= 0
        or rm.height_px <= 0
    ):
        raise error("width_px and height_px must be positive integers")
    for box in rm.boxes:
        extra = set(vars(box)) - {f.name for f in dataclasses.fields(RegionBox)}
        if extra:
            raise error(f"region box has unexpected fields {sorted(extra)}")
        if not isinstance(box.label, str):
            raise error("box label must be a string")
        if not isinstance(box.score, (int, float)) or not math.isfinite(box.score):
            raise error("box score must be a finite number")
        if len(box.bbox_px) != 4 or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in box.bbox_px
        ):
            raise error("box bbox_px must be four finite numbers")
        x0, y0, x1, y1 = box.bbox_px
        if x1 < x0 or y1 < y0:
            raise error("box bbox_px must be ordered (x0 <= x1 and y0 <= y1)")


def _to_json(rm: RegionMap) -> dict:
    return {
        "schema": SCHEMA_ID,
        "raster_sha256": rm.raster_sha256,
        "layout_checkpoint_sha256": rm.layout_checkpoint_sha256,
        "width_px": rm.width_px,
        "height_px": rm.height_px,
        "boxes": [
            {"label": b.label, "score": float(b.score), "bbox_px": [float(v) for v in b.bbox_px]}
            for b in rm.boxes
        ],
    }


def region_map_path(
    cache_dir: str | Path, *, layout_checkpoint_sha256: str, raster_sha256: str
) -> Path:
    return Path(cache_dir) / layout_checkpoint_sha256 / raster_sha256[:2] / f"{raster_sha256}.json"


def write_region_map(cache_dir: str | Path, region_map: RegionMap) -> Path:
    """Atomic write. Identical content is accepted; different content under
    the same key is refused."""
    _validate(region_map, ValueError)
    path = region_map_path(
        cache_dir,
        layout_checkpoint_sha256=region_map.layout_checkpoint_sha256,
        raster_sha256=region_map.raster_sha256,
    )
    payload = json.dumps(_to_json(region_map), sort_keys=True, indent=1) + "\n"
    if path.exists():
        if path.read_text() == payload:
            return path
        raise RegionMapMismatch(f"{path} already holds a different region map")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(payload)
    os.replace(tmp, path)
    return path


def read_region_map(
    cache_dir: str | Path, *, layout_checkpoint_sha256: str, raster_sha256: str
) -> RegionMap | None:
    """`None` only when the file does not exist. Anything else that is not
    exactly the map for this key raises `RegionMapMismatch`."""
    path = region_map_path(
        cache_dir, layout_checkpoint_sha256=layout_checkpoint_sha256, raster_sha256=raster_sha256
    )
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RegionMapMismatch(f"{path} is not valid JSON") from exc
    if not isinstance(data, dict) or set(data) != _MAP_KEYS:
        raise RegionMapMismatch(f"{path} has unexpected top-level fields")
    if data["schema"] != SCHEMA_ID:
        raise RegionMapMismatch(f"{path} has schema {data['schema']!r}, expected {SCHEMA_ID!r}")
    if data["layout_checkpoint_sha256"] != layout_checkpoint_sha256:
        raise RegionMapMismatch(f"{path} was made by another layout checkpoint")
    if data["raster_sha256"] != raster_sha256:
        raise RegionMapMismatch(f"{path} is for another raster")
    raw_boxes = data["boxes"]
    if not isinstance(raw_boxes, list) or any(
        not isinstance(b, dict) or set(b) != _BOX_KEYS for b in raw_boxes
    ):
        raise RegionMapMismatch(f"{path} has malformed boxes")
    try:
        rm = RegionMap(
            raster_sha256=data["raster_sha256"],
            layout_checkpoint_sha256=data["layout_checkpoint_sha256"],
            width_px=data["width_px"],
            height_px=data["height_px"],
            boxes=tuple(
                RegionBox(b["label"], b["score"], tuple(b["bbox_px"]))
                for b in raw_boxes  # type: ignore[arg-type]
            ),
        )
        _validate(rm, RegionMapMismatch)
    except TypeError as exc:
        raise RegionMapMismatch(f"{path} has malformed fields") from exc
    return rm


def protected_mask(
    region_map: RegionMap,
    merged_hw: tuple[int, int],
    *,
    labels: tuple[str, ...] | frozenset[str],
    min_score: float,
    margin_tokens: int,
) -> Tensor:
    """Bool `(H*W,)` in raster order (row-major). A token is protected when its
    cell intersects a selected box grown by `margin_tokens` cells; boxes that
    only touch a cell edge do not count."""
    h, w = merged_hw
    cell_w = region_map.width_px / w
    cell_h = region_map.height_px / h
    mask = torch.zeros(h, w, dtype=torch.bool)
    for box in region_map.boxes:
        if box.label not in labels or box.score < min_score:
            continue
        x0, y0, x1, y1 = box.bbox_px
        c_lo = max(math.floor(x0 / cell_w - margin_tokens), 0)
        c_hi = min(math.ceil(x1 / cell_w + margin_tokens) - 1, w - 1)
        r_lo = max(math.floor(y0 / cell_h - margin_tokens), 0)
        r_hi = min(math.ceil(y1 / cell_h + margin_tokens) - 1, h - 1)
        if c_lo <= c_hi and r_lo <= r_hi:
            mask[r_lo : r_hi + 1, c_lo : c_hi + 1] = True
    return mask.reshape(-1)
