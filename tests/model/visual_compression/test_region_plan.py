"""RFC004-ERRATA-005 E4 variant 1 region resolution planner tests."""

from __future__ import annotations

import pytest

from unflatten.model.visual_compression.region_plan import (
    RegionPlanCoordinateTransform,
    RegionProposal,
    plan_region_resolution,
)


class TestRegionPlanCoordinateTransform:
    def test_identity_round_trips(self) -> None:
        transform = RegionPlanCoordinateTransform.identity()
        assert transform.to_page(5, 7) == (5, 7)
        assert transform.to_plan(5, 7) == (5, 7)

    def test_downsample_round_trips_on_grid_points(self) -> None:
        transform = RegionPlanCoordinateTransform.downsample(4)
        assert transform.to_page(3, 5) == (12, 20)
        assert transform.to_plan(12, 20) == (3, 5)

    def test_crop_round_trips(self) -> None:
        transform = RegionPlanCoordinateTransform.crop(x0=100, y0=200)
        assert transform.to_page(0, 0) == (100, 200)
        assert transform.to_plan(100, 200) == (0, 0)
        assert transform.to_plan(*transform.to_page(10, 3)) == (10, 3)

    def test_zero_determinant_rejected(self) -> None:
        with pytest.raises(ValueError, match="not invertible"):
            RegionPlanCoordinateTransform(xx=0, xy=0, yx=0, yy=0, tx=0, ty=0)

    def test_non_integer_coordinate_rejected(self) -> None:
        transform = RegionPlanCoordinateTransform.downsample(4)
        with pytest.raises(ValueError, match="not exactly invertible"):
            transform.to_plan(3, 5)  # not on the 4-pixel grid

    def test_downsample_rejects_nonpositive_factor(self) -> None:
        with pytest.raises(ValueError, match="factor"):
            RegionPlanCoordinateTransform.downsample(0)


class TestPlanRegionResolution:
    def test_protected_region_gets_full_resolution(self) -> None:
        proposal = RegionProposal(x0=10, y0=10, x1=50, y1=30, risk_class="protected")
        plan = plan_region_resolution(200, 200, [proposal])
        assert plan.regions[0].resolution == "full"
        assert plan.regions[0].transform.to_page(0, 0) == (10, 10)

    def test_uncertain_region_gets_full_resolution(self) -> None:
        proposal = RegionProposal(x0=0, y0=0, x1=20, y1=20, risk_class="uncertain")
        plan = plan_region_resolution(200, 200, [proposal])
        assert plan.regions[0].resolution == "full"

    def test_low_risk_region_gets_reduced_resolution(self) -> None:
        proposal = RegionProposal(x0=0, y0=0, x1=20, y1=20, risk_class="low")
        plan = plan_region_resolution(200, 200, [proposal], global_downsample=5)
        assert plan.regions[0].resolution == "reduced"
        assert plan.regions[0].transform is plan.global_transform

    def test_region_exceeding_page_bounds_raises(self) -> None:
        proposal = RegionProposal(x0=0, y0=0, x1=300, y1=20, risk_class="low")
        with pytest.raises(ValueError, match="exceeds page"):
            plan_region_resolution(200, 200, [proposal])

    def test_invalid_page_dimensions_raise(self) -> None:
        with pytest.raises(ValueError, match="page dimensions"):
            plan_region_resolution(0, 200, [])

    def test_full_resolution_round_trips_to_original_pixels(self) -> None:
        proposal = RegionProposal(x0=37, y0=41, x1=100, y1=90, risk_class="protected")
        plan = plan_region_resolution(200, 200, [proposal])
        transform = plan.regions[0].transform
        page_point = transform.to_page(5, 3)
        assert transform.to_plan(*page_point) == (5, 3)
        assert page_point == (37 + 5, 41 + 3)

    def test_region_proposal_rejects_non_positive_extent(self) -> None:
        with pytest.raises(ValueError, match="positive extent"):
            RegionProposal(x0=10, y0=10, x1=10, y1=20, risk_class="low")

    def test_region_proposal_rejects_unknown_risk_class(self) -> None:
        with pytest.raises(ValueError, match="risk_class"):
            RegionProposal(x0=0, y0=0, x1=10, y1=10, risk_class="critical")  # type: ignore[arg-type]
