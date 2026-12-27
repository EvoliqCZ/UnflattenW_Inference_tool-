"""Which recovered pictures are the same picture, for the header/footer comparison of a
multi-page document. A scanned logo is never twice the same bytes, and its crop may differ by a
pixel, so the pictures are compared with a tolerance."""

from __future__ import annotations

import io
from collections.abc import Collection, Mapping

from PIL import Image, ImageChops, ImageStat

from unflatten.model.resource_binder import RecoveredResource

#: pictures are compared at this size: small enough that a shift of a pixel or two and scan
#: noise average out, large enough that another word or another mark still shows
COMPARE_SIZE = (16, 16)
#: mean pixel difference over the pictures' own contrast. On invented logos: a rescan shifted by
#: 1 to 2 px measures 0.1 to 0.35, another word, another ink colour or another place 0.55 and more
MAX_DIFFERENCE = 0.45
#: width to height; a crop of the same logo that is 1 to 2 px off stays well within it
MAX_ASPECT_RATIO = 1.15
#: the least contrast divided by, so two flat pictures are not told apart by a few grey levels
_MIN_CONTRAST = 8.0
#: a brightest tone at least this light is paper; it is levelled to white, so a page scanned a
#: little darker than another does not make its logo differ
_PAPER_FROM = 200


def _thumbnail(data: bytes) -> tuple[float, Image.Image]:
    with Image.open(io.BytesIO(data)) as image:
        rgba = image.convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    small = flat.resize(COMPARE_SIZE, Image.Resampling.BOX)
    tones = sorted(small.convert("L").tobytes())
    paper = tones[len(tones) * 95 // 100]
    if paper >= _PAPER_FROM:
        small = small.point(lambda value: min(255, value * 255 // paper))
    return flat.width / flat.height, small


def _contrast(image: Image.Image) -> float:
    mean = tuple(round(value) for value in ImageStat.Stat(image).mean)
    flat = Image.new("RGB", image.size, mean)
    return sum(ImageStat.Stat(ImageChops.difference(image, flat)).mean) / 3


def _same(first: tuple[float, Image.Image], second: tuple[float, Image.Image]) -> bool:
    (first_aspect, a), (second_aspect, b) = first, second
    if max(first_aspect, second_aspect) > min(first_aspect, second_aspect) * MAX_ASPECT_RATIO:
        return False
    difference = sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3
    contrast = max((_contrast(a) + _contrast(b)) / 2, _MIN_CONTRAST)
    return difference / contrast <= MAX_DIFFERENCE


def picture_keys(
    recovered: Mapping[str, RecoveredResource], slots: Collection[str]
) -> dict[str, str]:
    """slot -> key for the resolved pictures of `slots`, equal for slots whose pictures are the
    same within the tolerance. Each picture is compared with the first one of a group only, so
    small steps do not add up. A picture that cannot be decoded is like no other."""
    keys: dict[str, str] = {}
    groups: list[tuple[str, tuple[float, Image.Image]]] = []
    for slot, resource in sorted(recovered.items()):
        if slot not in slots or resource.status != "resolved" or resource.data is None:
            continue
        try:
            picture = _thumbnail(resource.data)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            keys[slot] = slot
            continue
        key = next((key for key, first in groups if _same(first, picture)), None)
        if key is None:
            key = slot
            groups.append((key, picture))
        keys[slot] = key
    return keys
