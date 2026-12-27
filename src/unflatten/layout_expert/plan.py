"""Assignment of expert table boxes to the tables the main model predicted (E2 rules 1 and 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from unflatten.layout_expert import Box

TABLE_MATCH_MIN_SHARE = 0.5  # intersection >= half of the smaller of the two boxes
NEW_TABLE_MAX_TABLE_OVERLAP = 0.1  # a "new" box shares < 10 % of its own area with every MoE table


@dataclass(frozen=True, slots=True)
class TablePlan:
    matched: Mapping[str, int]  # decoder id of a MoE table -> index of the expert box
    new: tuple[int, ...]  # expert boxes without a MoE table
    skipped: tuple[int, ...]  # overlap a MoE table but do not belong to it


def _area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a: Box, b: Box) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def plan_tables(moe: Sequence[tuple[str, Box]], expert: Sequence[Box]) -> TablePlan:
    pairs = []
    for i, (_, mb) in enumerate(moe):
        for j, eb in enumerate(expert):
            inter = _inter(mb, eb)
            smaller = min(_area(mb), _area(eb))
            if inter > 0 and inter >= TABLE_MATCH_MIN_SHARE * smaller:
                pairs.append((-inter, i, j))
    matched: dict[str, int] = {}
    used_moe: set[int] = set()
    used_exp: set[int] = set()
    for _, i, j in sorted(pairs):
        if i in used_moe or j in used_exp:
            continue
        used_moe.add(i)
        used_exp.add(j)
        matched[moe[i][0]] = j
    new: list[int] = []
    skipped: list[int] = []
    for j, eb in enumerate(expert):
        if j in used_exp:
            continue
        area = _area(eb)
        shares_much = any(
            _inter(mb, eb) >= NEW_TABLE_MAX_TABLE_OVERLAP * area and _inter(mb, eb) > 0
            for _, mb in moe
        )
        (skipped if shares_much else new).append(j)
    return TablePlan(matched, tuple(new), tuple(skipped))
