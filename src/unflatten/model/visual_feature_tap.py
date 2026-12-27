from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


#: Visual token kinds a checkpoint was trained on (`visual_feature_tap`).
POOLER_OUTPUT_TAP = "pooler_output"


def visual_feature_tap(deepstack_visual_indexes: Sequence[int]) -> str:
    """The checkpoint/bundle flag: `"pooler_output"` for every v15b model,
    `"pooler_output+deepstack:5,11,17"` for a v16 DeepStack model."""
    if not deepstack_visual_indexes:
        return POOLER_OUTPUT_TAP
    return f"{POOLER_OUTPUT_TAP}+deepstack:" + ",".join(str(i) for i in deepstack_visual_indexes)


def checkpoint_visual_feature_tap(state: Mapping[str, Any]) -> str:
    """The tap a checkpoint (or bundle manifest) was trained on. Absent --
    every v15b checkpoint -- means `"pooler_output"`."""
    return str(state.get("visual_feature_tap") or POOLER_OUTPUT_TAP)
