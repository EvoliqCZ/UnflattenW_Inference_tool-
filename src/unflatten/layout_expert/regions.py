"""Region map of a page from the expert's raw detections (VC-1 native, Task 1).

Same arithmetic as `docs/runs/vc1-moe98k-train-2026-12-20/region_maps_cli.py::produce`
(box / 1000 * page size, unrounded); a test holds the two together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from unflatten.layout_expert import RawExpertPage
    from unflatten.model.visual_compression.region_maps import RegionMap


def region_map_from_raw(raw: RawExpertPage, *, layout_checkpoint_sha256: str) -> RegionMap | None:
    """The page's RegionMap, or None when the expert failed on it."""
    if raw.error is not None:
        return None
    from unflatten.model.visual_compression.region_maps import RegionBox, RegionMap

    w, h = raw.width_px, raw.height_px
    return RegionMap(
        raw.raster_sha256,
        layout_checkpoint_sha256,
        w,
        h,
        tuple(
            RegionBox(
                d.label,
                d.score,
                (
                    d.box_1000[0] / 1000.0 * w,
                    d.box_1000[1] / 1000.0 * h,
                    d.box_1000[2] / 1000.0 * w,
                    d.box_1000[3] / 1000.0 * h,
                ),
            )
            for d in raw.detections
        ),
    )
