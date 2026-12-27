"""Table reader (DEC-092 step 2): HTML grid parsing, table crops and the reading result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from unflatten.table_reader.crop import TableCrop

#: the reader weights a one-package bundle carries (DEC-093, RFC004-ERRATA-015, arm L)
EXPECTED_WEIGHTS_SHA256 = "2e20f4eee88d6915c636fee198dae00dcdd444ce323cc7cec091e803f51b944f"


@dataclass(frozen=True, slots=True)
class TableReading:
    """What the reader made of one predicted table.

    `local_node_id` is the DECODER id of the table (the id the sealed page uses), not the parser
    id of the page tree. `crop` is None when no crop could be cut; `html` is None when nothing was
    read; `error` names a reader failure (for example a CUDA out-of-memory) and leaves the rest
    unset."""

    local_node_id: str
    crop: TableCrop | None
    html: str | None
    hit_limit: bool
    error: str | None
