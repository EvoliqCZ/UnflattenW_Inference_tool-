"""The settings page's speed-up choice for a MoE model: off, n-gram, or n-gram with DFlash 2.

The worker writes what the resident model offers (`speculator_state`), the API writes what the
user chose (`speculator`), and the worker reads the choice once per job. Nothing chosen is the
runtime exactly as it was loaded.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from typing import Any

LOGGER = logging.getLogger(__name__)

#: `candidate_runtime.SERVICE_SPECULATORS`, repeated so the API does not import the model.
VALUES = ("off", "ngram", "ngram+dflash2")
CHOICE_KEY = "speculator"
STATE_KEY = "speculator_state"


def read_state(state: object) -> dict[str, Any] | None:
    """The published state as `{default, locked, choices}`; `None` when the resident model has
    no choice or the row is damaged."""
    if state is None:
        return None
    if isinstance(state, Mapping):
        default, locked, choices = (state.get(key) for key in ("default", "locked", "choices"))
        if (
            default in VALUES
            and isinstance(locked, bool)
            and isinstance(choices, list)
            and choices
            and all(value in VALUES for value in choices)
        ):
            return {"default": default, "locked": locked, "choices": list(choices)}
    LOGGER.warning("speculator_state_ignored reason=damaged")
    return None


def effective(stored: object, state: Mapping[str, Any] | None) -> str | None:
    """The value to use; `None` when the resident model has no choice. A locked model keeps its
    default, and so does a stored value that is not offered."""
    known = read_state(state)
    if known is None:
        return None
    if known["locked"] or stored is None:
        return known["default"]
    if stored in known["choices"]:
        return stored
    LOGGER.warning("speculator_choice_ignored reason=not_offered using=%s", known["default"])
    return known["default"]


def _loaded_runtime(model: Any) -> Any:
    """The runtime as the bundle was loaded, whatever the last job did with it."""
    loaded = getattr(model, "loaded_runtime", None)
    return getattr(model, "candidate_runtime", None) if loaded is None else loaded


def speculator_state(model: Any) -> dict[str, Any] | None:
    """What the resident model offers; `None` for a dense model (no sparse adapter)."""
    runtime = _loaded_runtime(model)
    if getattr(getattr(runtime, "model", None), "sparse_adapter", None) is None:
        return None
    from unflatten.model.candidate_runtime import speculator_refusal
    from unflatten.model.speculative import dflash2

    def usable(value: str, drafter: Any = None) -> bool:
        return (
            speculator_refusal(
                value,
                kv_cache_mode=runtime.kv_cache_mode,
                prefill_chunk_tokens=runtime.decode_policy.prefill_chunk_tokens,
                loop_guard=runtime.decode_policy.loop_guard,
                drafter=drafter,
            )
            is None
        )

    choices = [value for value in ("off", "ngram") if usable(value)]
    if (
        dflash2.POLICY_STATUS == "RATIFIED"
        and runtime.drafter is not None
        and usable("ngram+dflash2", runtime.drafter)
    ):
        choices.append("ngram+dflash2")
    return {"default": runtime.speculator, "locked": model.speculator_locked, "choices": choices}


def apply_speculator(model: Any, stored: object) -> None:
    """Set the resident model's runtime for one job. The runtime as loaded is kept aside; another
    value is a `dataclasses.replace` of it, which shares the weights and the drafter."""
    value = effective(stored, speculator_state(model))
    if value is None:
        return
    loaded = _loaded_runtime(model)
    model.loaded_runtime = loaded
    model.candidate_runtime = (
        loaded
        if value == loaded.speculator
        else dataclasses.replace(
            loaded,
            speculator=value,
            drafter=loaded.drafter if value == "ngram+dflash2" else None,
        )
    )
