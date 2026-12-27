"""RFC004-ERRATA-005 E4 rule 5: Resource Recovery reads the ORIGINAL raster."""

from __future__ import annotations

import pytest

from unflatten.model.visual_compression.pre_encoder import (
    ResourceRecoveryRasterSourceError,
    guard_recovery_raster_source,
)

_RASTER = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class TestGuardRecoveryRasterSource:
    def test_bytes_pass_through_unchanged_under_bypass(self) -> None:
        assert guard_recovery_raster_source(_RASTER, pre_encoder_profile="bypass") == _RASTER

    def test_bytes_pass_through_unchanged_under_adaptive_v0(self) -> None:
        """Rule 5 holds regardless of which profile is active -- Resource
        Recovery never reads the compressed encoder input either way."""
        assert (
            guard_recovery_raster_source(_RASTER, pre_encoder_profile="adaptive_v0") == _RASTER
        )

    def test_bytearray_is_accepted_and_returned_as_bytes(self) -> None:
        result = guard_recovery_raster_source(bytearray(_RASTER), pre_encoder_profile="bypass")
        assert result == _RASTER
        assert isinstance(result, bytes)

    def test_model_safe_input_shaped_object_is_refused(self) -> None:
        class _FakeModelSafeInput:
            planes = ()

        with pytest.raises(ResourceRecoveryRasterSourceError, match="ModelSafeInput"):
            guard_recovery_raster_source(_FakeModelSafeInput(), pre_encoder_profile="bypass")

    def test_string_is_refused(self) -> None:
        with pytest.raises(ResourceRecoveryRasterSourceError):
            guard_recovery_raster_source("not-bytes", pre_encoder_profile="bypass")

    def test_unknown_profile_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown pre_encoder_compressor profile"):
            guard_recovery_raster_source(_RASTER, pre_encoder_profile="experimental_x")
