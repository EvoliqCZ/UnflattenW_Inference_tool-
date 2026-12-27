from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final


_POLICY_PATH: Final = Path(__file__).parent / "policies" / "s7_dflash2_policy.json"


class S7Dflash2PolicyError(ValueError):
    """The policy document does not match the shape this module reads."""


def load_s7_dflash2_policy() -> dict[str, Any]:
    """Load the policy draft verbatim, no defaults injected."""
    payload = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
    for required in (
        "s7_dflash2_policy_schema_version",
        "policy_version",
        "status",
        "drafter",
        "loss",
        "export",
        "rehearsal",
        "stop_rule",
    ):
        if required not in payload:
            raise S7Dflash2PolicyError(
                f"s7_dflash2_policy.json is missing required field {required!r}"
            )
    return payload
