from __future__ import annotations


class MergeSizeError(ValueError):
    """A tower's row count matches no merge of the grid it reported.

    Typed so a caller can skip such a page without also swallowing the
    tiling errors that mean the feature tap itself is wrong.
    """


def infer_merge_size(grid_thw: tuple[int, int, int], token_count: int) -> int:
    """How many patches per axis one output row covers.

    Towers disagree, and both of the ones measured here return one row per
    *patch* despite declaring `spatial_merge_size: 2` in their config —
    the merge happens in the projector that follows, which a vision-only
    load never reaches. Assuming the configured value silently misaligns
    every token from the page and the probe reports "no geometry" rather
    than an error, so the ratio is derived from what the tower actually
    produced.
    """
    _, height, width = grid_thw
    for merge in (1, 2, 4):
        if height % merge == 0 and width % merge == 0:
            if (height // merge) * (width // merge) == token_count:
                return merge
    raise MergeSizeError(
        f"grid {height}x{width} cannot produce {token_count} rows at any merge"
    )
