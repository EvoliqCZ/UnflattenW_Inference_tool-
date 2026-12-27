"""Opt-in chain rules `table-repair.v0` (RATIFIED, DEC-107,
`docs/rfc/RFC004-ERRATA-028.md`; off by default):
three narrow rules that keep table readings the chain would otherwise lose. One boolean turns on all
three: `MergeInput.table_repair` in the chain and `repair` of `table_crops` / `read_page` before it.

- C1 (`table_reader.crop`): a main-model table whose own box misses the expert's box takes it, and
  its nearby rows, when its box together with those rows matches it and one of them lies mostly in
  it; the match is dropped unless the final crop holds every row of the table and its own box, and
  no other paragraph, list, table or row of the page;
- C2 (`table_reader.crop`): a stretched or framed expert box stops at the next expert table above
  or below it, the usual crop margin outside its own box at the least; a main-model table, with an
  expert box or without one, takes a crop that differs from the one without the limit only when it
  holds every row of the table and its own box and no other paragraph, list, table or row of the
  page; a table only the expert found has the crop without the limit again when a paragraph, list,
  table or row lies mostly in the limited one and mostly in another crop;
- R1 (`table_reader_replace.apply(allow_tabs=True)`): a cell of the main model's table may hold
  tabs, on a page where the expert ran and found a table.

Only the diagnostic chain with a layout expert passes the flag; S1/S4/G2 chains never do.
"""

from __future__ import annotations

from typing import Any

from unflatten.table_reader import crop

POLICY_ID = "table-repair.v0"
POLICY_STATUS = "RATIFIED"
ERRATUM = "docs/rfc/RFC004-ERRATA-028.md"

RULES = (
    "crop_takes_expert_box_and_rows.v0",
    "crop_stops_at_next_expert_table.v0",
    "tab_in_cell_replaced.v0",
)


def policy_record() -> dict[str, Any]:
    """The literal policy (integers only); `ChainRow.table_repair_policy` carries it."""
    return {
        "policy_id": POLICY_ID,
        "status": POLICY_STATUS,
        "erratum": ERRATUM,
        "row_gap_ppm": crop.ROW_GAP_PPM,
        "row_other_box_max_share_ppm": round(crop.ROW_OTHER_BOX_MAX_SHARE * 1_000_000),
        "row_in_box_min_share_ppm": round(crop.ROW_IN_BOX_MIN_SHARE * 1_000_000),
        "other_block_in_crop_max_share_ppm": round(crop.OTHER_BLOCK_IN_CROP_MAX_SHARE * 1_000_000),
        "rules": list(RULES),
    }
