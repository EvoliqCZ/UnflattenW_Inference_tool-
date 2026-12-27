"""RFC004-ERRATA-005 E4: the pre-encoder scout model."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.visual_compression.region_plan import (  # noqa: E402
    FULL_RESOLUTION_RISK_CLASSES,
)
from unflatten.model.visual_compression.scout import (  # noqa: E402
    ScoutModel,
    scout_logits_to_region_proposals,
)


class TestScoutModel:
    def test_output_shape_matches_grid(self) -> None:
        scout = ScoutModel(grid=4)
        view = torch.rand(1, 3, 32, 32)
        logits = scout(view)
        assert tuple(logits.shape) == (1, 4, 4, 5)

    def test_step_zero_logits_are_all_zero(self) -> None:
        """E4 rule 2: zero-init head -> argmax picks 'protected' everywhere."""
        scout = ScoutModel(grid=4)
        view = torch.rand(1, 3, 32, 32)
        logits = scout(view)
        assert torch.all(logits == 0.0)

    def test_handles_arbitrary_input_resolution(self) -> None:
        scout = ScoutModel(grid=4)
        logits = scout(torch.rand(1, 3, 17, 41))
        assert tuple(logits.shape) == (1, 4, 4, 5)


class TestScoutLogitsToRegionProposals:
    def test_step_zero_all_regions_are_protected(self) -> None:
        scout = ScoutModel(grid=4)
        logits = scout(torch.rand(1, 3, 32, 32))
        proposals = scout_logits_to_region_proposals(logits, 400, 400)
        assert proposals
        assert all(p.risk_class in FULL_RESOLUTION_RISK_CLASSES for p in proposals)

    def test_proposals_tile_the_full_page(self) -> None:
        scout = ScoutModel(grid=4)
        logits = scout(torch.rand(1, 3, 32, 32))
        proposals = scout_logits_to_region_proposals(logits, 400, 400)
        assert min(p.x0 for p in proposals) == 0
        assert max(p.x1 for p in proposals) == 400
        assert min(p.y0 for p in proposals) == 0
        assert max(p.y1 for p in proposals) == 400

    def test_batch_greater_than_one_rejected(self) -> None:
        with pytest.raises(ValueError, match="batch"):
            scout_logits_to_region_proposals(torch.zeros(2, 2, 2, 5), 100, 100)
