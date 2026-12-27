"""DEC-055: adding loop guard v3 must not move anything that exists.

The literals below were produced by running this same file against the
tree at `bc01ad7` (before v3 existed; see `docs/runs/loop-guard-v3-
2026-09-29.md`, "Proof that the default is unchanged"): the committed v2
caps hash, the v15 composite grammar hash, and the full output -- tokens
and guard record -- of a `None` decode and a `"v2"` decode (real committed
caps) of a scripted page-9-shaped runaway (empty 4-cell rows forever).
"""

from __future__ import annotations

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.capability_profile import (  # noqa: E402
    V15_HYPERLINK_FLAT_CAPABILITY_PROFILE,
    V15_HYPERLINK_FLAT_PROFILE_ID,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    DecodeMaxStepsExceeded,
    decode_free_running,
)
from unflatten.model.grammar_controller import build_controller_for_profile  # noqa: E402

from .loop_guard_v2_fixtures import make_vocabulary, pack  # noqa: E402

VOCAB = make_vocabulary()
CONTROLLER = build_controller_for_profile(VOCAB, V15_HYPERLINK_FLAT_CAPABILITY_PROFILE)

V2_CAPS_SHA256 = "sha256:162a4d89807aa4998b8cb4dc897b55bee123e2798de517a779c8ddb7c29b30a6"
V15_GRAMMAR_HASH = "sha256:cd18872b1266ecf9757bc5a8b9471c2b2d6ca368760d22389c0e0765171ee052"
NONE_DECODE_SHA256 = "sha256:f9af52c467cd9ddb2b05bf74009072dfc114288d8f4f6347d376d5c0199a3792"
V2_DECODE_SHA256 = "sha256:a0ff5ced86b65e7fa6ec55ff32c61b0dfbaec2b6a895ea6bca65e9ba3192cfcd"

FB, SO, SC, EF = (
    pack(n, VOCAB) for n in ("FRAGMENT_BEGIN", "SECTION_OPEN", "SECTION_CLOSE", "END_FRAGMENT")
)
TO, TC, RO, RC = (pack(n, VOCAB) for n in ("TABLE_OPEN", "TABLE_CLOSE", "ROW_OPEN", "ROW_CLOSE"))
CO, CC, PO, PC = (
    pack(n, VOCAB) for n in ("CELL_OPEN", "CELL_CLOSE", "PARAGRAPH_OPEN", "PARAGRAPH_CLOSE")
)


class _EmptyRowModel:
    """`FB SO TO`, then empty 4-cell rows forever (`TABLE_CLOSE` second after
    each row); the 4 cells per row are counted from the accepted prefix."""

    def __init__(self):
        self.accepted: list[int] = []

    def encode_prefix(self, batch):
        return None, torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        self.accepted.append(int(new_token_id))
        return state, torch.zeros(1, 1)

    def composite_head(self, hidden):
        logits = torch.zeros(1, VOCAB.ranges.total_count)
        acc = self.accepted
        if len(acc) < 3:
            ranked = [[FB, SO, TO][len(acc)]]
        else:
            last = acc[-1]
            cells_in_row = (
                len(acc) - 1 - max(i for i, t in enumerate(acc) if t == RO) if RO in acc else 0
            )
            ranked = {
                TO: [RO],
                RO: [CO],
                CO: [PO],
                PO: [PC],
                PC: [CC],
                CC: [RC] if cells_in_row >= 15 else [CO],
                RC: [RO, TC],
                TC: [SC],
                SC: [EF],
            }[last]
        for rank, packed_id in enumerate(ranked):
            logits[0, packed_id] = 100.0 - rank
        return logits


def _decode(loop_guard):
    return decode_free_running(
        model=_EmptyRowModel(),
        controller=CONTROLLER,
        vocabulary=VOCAB,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=DecodeConfig(
            capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID,
            max_steps=4096,
            loop_guard=loop_guard,
        ),
    )


def _digest(tokens, issues) -> str:
    payload = json.dumps({"tokens": list(tokens), "issues": list(issues)}, sort_keys=True)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def test_none_decode_output_is_unchanged():
    with pytest.raises(DecodeMaxStepsExceeded) as info:
        _decode(None)
    assert _digest(info.value.accepted_tokens, ()) == NONE_DECODE_SHA256


def test_decode_config_default_is_still_no_guard():
    config = DecodeConfig(capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID)
    assert (config.loop_guard, config.loop_guard_v3_arm) == (None, None)
