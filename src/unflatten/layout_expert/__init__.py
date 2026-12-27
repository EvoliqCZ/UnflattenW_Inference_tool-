"""Layout expert (DEC-094 addendum A, RFC004-ERRATA-016 E1): pinned identity and result types.

The expert is the fine-tuned `docling-layout-heron` (RT-DETRv2). Its gate verdict is FAIL; it is
accepted by the owner's exception (DEC-094 addendum A), not by passing the gate. `torch` is never
imported here, only in the functions that need it.
"""

from __future__ import annotations

from dataclasses import dataclass

BASE_REPO = "docling-project/docling-layout-heron"
BASE_REVISION = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
EXPECTED_WEIGHTS_SHA256 = "fe0ae1d2b7357226de8a4391093767d34e09e02658645dd03e4d902ddff9abd6"
MIX_MANIFEST_SHA256 = "53b69283657706ae7bf6c0c70ffa3db1500f9a8e320b5e959d4c9bac95bd124d"
#: sha256 of every file of the base snapshot at `BASE_REVISION`, as a one-package bundle carries it
BASE_FILES_SHA256: dict[str, str] = {
    "config.json": "fdea30805ce2f5666b147fca941dcdd27ad468e27d6ed21902207d3da056a97d",
    "model.safetensors": "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c",
    "preprocessor_config.json": "cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
    "README.md": "175700839bc7808eac6af1d0c23e4f483606ab2276fe01122f4093e61a1a65b6",
    ".gitattributes": "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
    "docling_heron_400.png": "e7f78610372b32a7938e480d2c7fa1c3037ee170bd82282a5bd026232f6e6f9e",
}
SCORE_THRESHOLD = 0.65
#: floor of the raw detections; equals scripts/table_detect/eval_layout.RAW_MIN (held by a test)
RAW_FLOOR = 0.05
INPUT_SIZE = 640
DEDUP_IOU = 0.8
CLASS_IDS = {"table": 8, "picture": 6, "page_header": 5, "page_footer": 4}
NEW_TABLE_ID_PREFIX = "le.t"
#: id of the one extra errored reading `TableReader.read_page` returns when the raster could not be
#: cut with the expert's table boxes: the new tables have no id of their own then, so this says
#: that they were lost, and why (`error`)
CROPS_FAILED_ID = "le.crops_failed"

Box = tuple[int, int, int, int]  # page pixels, x1/y1 exclusive


@dataclass(frozen=True, slots=True)
class ExpertBox:
    label: str  # key of CLASS_IDS
    score_ppm: int
    box_px: Box


@dataclass(frozen=True, slots=True)
class ExpertPage:
    boxes: tuple[ExpertBox, ...]
    width_px: int
    height_px: int
    error: str | None  # exception name; boxes are then empty

    def of(self, label: str) -> tuple[ExpertBox, ...]:
        return tuple(b for b in self.boxes if b.label == label)


@dataclass(frozen=True, slots=True)
class RawDetection:
    label: str  # key of CLASS_IDS
    score: float
    # x0, y0, x1, y1 on the 0..1000 page grid, unrounded
    box_1000: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class RawExpertPage:
    detections: tuple[RawDetection, ...]
    width_px: int
    height_px: int
    raster_sha256: str  # sha256 of the PNG bytes the expert was given
    error: str | None  # exception class name; detections are then empty
