"""Opt-in chain policy `section-geometry-snap.v0` (RATIFIED by DEC-089,
`docs/rfc/RFC004-ERRATA-014.md`).

The model predicts each page's margins separately and they differ by a few
points, so the assembler's exact `SEC` rule joins none of the page seams.
For every seam `k-1 | k` where both pages are `terminated`, this policy
compares the LAST section of the (already snapped) page `k-1` with the FIRST
section of page `k`. When the twelve geometry values agree within tolerance
(exact ones equal, page size and margins within 12 pt) every typed value of
the right section whose pointer the left section also carries is overwritten
with the left value, except `/break_type`; the assembler then joins the
sections with its unchanged rule. Nodes, tokens and entry lists are never
touched, and a page with no edit is returned as the same object.

Each seam yields exactly one outcome, checked in this order:
`skipped_not_terminated`, `refused_unknown` (any of the 12 values missing,
`None` or of the wrong type on either side), `refused_exact`,
`refused_size`, `refused_margin`, `applied`. `values_changed` counts only the
values that actually differed (type included, as `assemble._same`).

The policy is default off in `run.process_model_pages` (opt-in flag) and is
applied by the diagnostic service's multi-page chain. The two fallback
counter names are reported by `run.py` when the snapped build is rebuilt.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Sequence
from typing import Any

from unflatten.eval import sealed_pages as sealed

POLICY_ID = "section-geometry-snap.v0"
POLICY_STATUS = "RATIFIED"
ERRATUM = "docs/rfc/RFC004-ERRATA-014.md"
COUNT_PREFIX = "section_geometry_snap:"

PAGE_SIZE_TOLERANCE_MPT = 12_000
MARGIN_TOLERANCE_MPT = 12_000

EXACT_POINTERS = ("/page/orientation", "/columns/count", "/columns/equal_width")
SIZE_POINTERS = ("/page/width_mpt", "/page/height_mpt")
MARGIN_POINTERS = tuple(
    f"/margins/{name}_mpt"
    for name in ("top", "bottom", "left", "right", "header", "footer", "gutter")
)
NEVER_COPIED = ("/break_type",)

FALLBACK_STRICT_FAILED = "fallback_strict_failed"
FALLBACK_ASSEMBLY_INVARIANT = "fallback_assembly_invariant"

RULES = (
    "compare_last_section_of_snapped_left_with_first_section_of_right.v0",
    "unknown_value_refuses.v0",
    "exact_then_size_then_margin_tolerance.v0",
    "copy_every_shared_pointer_except_never_copied.v0",
)


def policy_record() -> dict[str, Any]:
    """The literal policy, embedded in the hashed chain report."""
    return {
        "policy_id": POLICY_ID,
        "status": POLICY_STATUS,
        "erratum": ERRATUM,
        "page_size_tolerance_mpt": PAGE_SIZE_TOLERANCE_MPT,
        "margin_tolerance_mpt": MARGIN_TOLERANCE_MPT,
        "exact_pointers": list(EXACT_POINTERS),
        "size_pointers": list(SIZE_POINTERS),
        "margin_pointers": list(MARGIN_POINTERS),
        "never_copied": list(NEVER_COPIED),
        "rules": list(RULES),
    }


def _same(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b  # True != 1, as assemble._same


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _known(pointer: str, value: Any) -> bool:
    if pointer == "/page/orientation":
        return isinstance(value, str)
    if pointer == "/columns/equal_width":
        return isinstance(value, bool)
    return _is_int(value)


def _last_section(page: sealed.PageDecodeResult, *, first: bool) -> str | None:
    if page.outcome != "terminated" or not page.node_states:
        return None
    ids = [s.local_node_id for s in page.node_states if s.node_type == "section"]
    if not ids:
        return None
    return ids[0] if first else ids[-1]


def _section_values(page: sealed.PageDecodeResult, section: str) -> dict[str, Any]:
    return {p["pointer"]: p["value"] for p in page.typed_predictions
            if p["local_node_id"] == section}


def _decide(left: dict[str, Any], right: dict[str, Any]) -> str:
    for pointer in EXACT_POINTERS + SIZE_POINTERS + MARGIN_POINTERS:
        if not (_known(pointer, left.get(pointer)) and _known(pointer, right.get(pointer))):
            return "refused_unknown"
    if any(not _same(left[p], right[p]) for p in EXACT_POINTERS):
        return "refused_exact"
    if any(abs(left[p] - right[p]) > PAGE_SIZE_TOLERANCE_MPT for p in SIZE_POINTERS):
        return "refused_size"
    if any(abs(left[p] - right[p]) > MARGIN_TOLERANCE_MPT for p in MARGIN_POINTERS):
        return "refused_margin"
    return "applied"


def _copy(
    page: sealed.PageDecodeResult, section: str, left: dict[str, Any]
) -> tuple[sealed.PageDecodeResult, int]:
    changed = 0
    edited: list[Any] = []
    for record in page.typed_predictions:
        pointer = record["pointer"]
        if (record["local_node_id"] == section and pointer in left
                and pointer not in NEVER_COPIED and not _same(record["value"], left[pointer])):
            record = {**record, "value": left[pointer]}
            changed += 1
        edited.append(record)
    if not changed:
        return page, 0
    return dataclasses.replace(page, typed_predictions=tuple(edited)), changed


def apply(
    pages: Sequence[sealed.PageDecodeResult],
) -> tuple[tuple[sealed.PageDecodeResult, ...], Counter[str]]:
    """`pages` with each seam's right section snapped to the left one when
    the rule allows, and one count per seam outcome."""
    counts: Counter[str] = Counter()
    out = list(pages)
    for k in range(1, len(out)):
        left_page, right_page = out[k - 1], out[k]
        left_id = _last_section(left_page, first=False)
        right_id = _last_section(right_page, first=True)
        if left_id is None or right_id is None:
            counts[COUNT_PREFIX + "skipped_not_terminated"] += 1
            continue
        left = _section_values(left_page, left_id)
        right = _section_values(right_page, right_id)
        outcome = _decide(left, right)
        counts[COUNT_PREFIX + outcome] += 1
        if outcome != "applied":
            continue
        out[k], changed = _copy(right_page, right_id, left)
        counts[COUNT_PREFIX + "values_changed"] += changed
    return tuple(out), counts
