"""RFC004 §11 model-safe input contract tests."""

from __future__ import annotations

import dataclasses

import pytest

from unflatten.model.input_contract import (
    FORBIDDEN_CHANNELS,
    CoordinateTransform,
    LocaleHint,
    ModelSafeInput,
    PagePlane,
    PhysicalScale,
    PixelValidityMask,
    to_payload_dict,
    validate_no_forbidden,
)

RGB_2X2 = bytes(range(12))


def make_plane(ordinal: int = 0) -> PagePlane:
    return PagePlane(page_ordinal=ordinal, width_px=2, height_px=2, pixels=RGB_2X2)


def make_msi(**overrides: object) -> ModelSafeInput:
    kwargs: dict[str, object] = {
        "planes": (make_plane(),),
        "masks": (PixelValidityMask(bitmap=None),),
        "transforms": (CoordinateTransform.identity(),),
        "scale": PhysicalScale(status="unknown", dpi=None),
        "profile": "word-core-v0",
        "input_mode": "single_page",
        "locale_hint": None,
    }
    kwargs.update(overrides)
    return ModelSafeInput(**kwargs)  # type: ignore[arg-type]


class TestPagePlane:
    def test_valid_plane_round_trips_fields(self) -> None:
        plane = make_plane()
        assert plane.width_px == 2
        assert plane.pixels == RGB_2X2

    def test_frozen(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            make_plane().page_ordinal = 1  # type: ignore[misc]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"page_ordinal": -1},
            {"width_px": 0},
            {"height_px": 0},
            {"pixels": RGB_2X2[:-1]},
            {"pixels": RGB_2X2 + b"\x00"},
        ],
    )
    def test_invalid_plane_rejected(self, kwargs: dict[str, object]) -> None:
        base: dict[str, object] = {
            "page_ordinal": 0,
            "width_px": 2,
            "height_px": 2,
            "pixels": RGB_2X2,
        }
        base.update(kwargs)
        with pytest.raises(ValueError):
            PagePlane(**base)  # type: ignore[arg-type]


class TestPixelValidityMask:
    def test_none_means_all_valid(self) -> None:
        assert PixelValidityMask(bitmap=None).bitmap is None

    def test_bytes_bitmap_kept(self) -> None:
        assert PixelValidityMask(bitmap=b"\xff").bitmap == b"\xff"


class TestCoordinateTransform:
    def test_identity(self) -> None:
        t = CoordinateTransform.identity()
        assert (t.xx, t.xy, t.yx, t.yy, t.tx, t.ty, t.denom) == (1, 0, 0, 1, 0, 0, 1)

    def test_zero_denominator_rejected(self) -> None:
        with pytest.raises(ValueError):
            CoordinateTransform(xx=1, xy=0, yx=0, yy=1, tx=0, ty=0, denom=0)


class TestPhysicalScale:
    def test_known_requires_dpi(self) -> None:
        assert PhysicalScale(status="known", dpi=96).dpi == 96
        with pytest.raises(ValueError):
            PhysicalScale(status="known", dpi=None)
        with pytest.raises(ValueError):
            PhysicalScale(status="known", dpi=0)

    def test_unknown_forbids_dpi(self) -> None:
        assert PhysicalScale(status="unknown", dpi=None).dpi is None
        with pytest.raises(ValueError):
            PhysicalScale(status="unknown", dpi=96)

    def test_status_closed_enum(self) -> None:
        with pytest.raises(ValueError):
            PhysicalScale(status="estimated", dpi=96)  # type: ignore[arg-type]


class TestLocaleHint:
    def test_value_kept(self) -> None:
        assert LocaleHint(value="sk-SK").value == "sk-SK"

    def test_empty_rejected(self) -> None:
        with pytest.raises(ValueError):
            LocaleHint(value="")


class TestModelSafeInput:
    def test_valid_input(self) -> None:
        msi = make_msi()
        assert msi.profile == "word-core-v0"
        assert msi.locale_hint is None

    def test_frozen(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            make_msi().profile = "x"  # type: ignore[misc]

    def test_constructor_has_no_kwargs_channel(self) -> None:
        with pytest.raises(TypeError):
            make_msi(document_bundle_id="bundle_x")

    def test_empty_planes_rejected(self) -> None:
        with pytest.raises(ValueError):
            make_msi(planes=(), masks=(), transforms=())

    def test_misaligned_masks_rejected(self) -> None:
        with pytest.raises(ValueError):
            make_msi(masks=())

    def test_misaligned_transforms_rejected(self) -> None:
        with pytest.raises(ValueError):
            make_msi(transforms=())

    def test_page_ordinals_must_strictly_increase(self) -> None:
        planes = (make_plane(1), make_plane(0))
        with pytest.raises(ValueError):
            make_msi(
                planes=planes,
                masks=(PixelValidityMask(None), PixelValidityMask(None)),
                transforms=(CoordinateTransform.identity(),) * 2,
                input_mode="bounded_multi_page",
            )

    def test_single_page_mode_requires_one_plane(self) -> None:
        planes = (make_plane(0), make_plane(1))
        with pytest.raises(ValueError):
            make_msi(
                planes=planes,
                masks=(PixelValidityMask(None), PixelValidityMask(None)),
                transforms=(CoordinateTransform.identity(),) * 2,
                input_mode="single_page",
            )

    def test_input_mode_closed_enum(self) -> None:
        with pytest.raises(ValueError):
            make_msi(input_mode="streaming")

    def test_empty_profile_rejected(self) -> None:
        with pytest.raises(ValueError):
            make_msi(profile="")


class TestForbiddenChannels:
    def test_frozenset_matches_rfc_list(self) -> None:
        assert FORBIDDEN_CHANNELS == frozenset(
            {
                "document_bundle_id",
                "lineage_root_id",
                "task_view_id",
                "task_example_id",
                "split",
                "filename",
                "path",
                "url",
                "org_id",
                "customer_id",
                "label_origin",
                "verification_tier",
                "label_grade",
                "masks_as_features",
                "node_ids",
                "source_map",
                "hidden_pdf_text",
                "ooxml_source",
                "renderer_diagnostics",
                "pyramid_level",
            }
        )

    def test_clean_payload_yields_no_issues(self) -> None:
        assert validate_no_forbidden({"profile": "word-core-v0", "planes": [{"w": 2}]}) == []

    @pytest.mark.parametrize("key", sorted(FORBIDDEN_CHANNELS))
    def test_each_forbidden_key_top_level(self, key: str) -> None:
        issues = validate_no_forbidden({key: "x"})
        assert len(issues) == 1
        assert issues[0].code == "MODEL_INPUT_FORBIDDEN_CHANNEL"
        assert issues[0].severity == "error"
        assert issues[0].path == f"/{key}"

    @pytest.mark.parametrize("key", sorted(FORBIDDEN_CHANNELS))
    def test_each_forbidden_key_nested(self, key: str) -> None:
        issues = validate_no_forbidden({"meta": [{"inner": {key: 1}}]})
        assert [i.code for i in issues] == ["MODEL_INPUT_FORBIDDEN_CHANNEL"]
        assert issues[0].path == f"/meta/0/inner/{key}"

    def test_multiple_hits_all_reported(self) -> None:
        issues = validate_no_forbidden({"split": "train", "nested": {"filename": "a.png"}})
        assert sorted(i.path for i in issues) == ["/nested/filename", "/split"]

    def test_json_pointer_escaping(self) -> None:
        issues = validate_no_forbidden({"a/b": {"split": 1}})
        assert issues[0].path == "/a~1b/split"


class TestToPayloadDict:
    def test_payload_dict_carries_no_forbidden_keys(self) -> None:
        payload = to_payload_dict(make_msi(locale_hint=LocaleHint(value="en-US")))
        assert validate_no_forbidden(payload) == []
        assert payload["profile"] == "word-core-v0"
        assert payload["planes"][0]["pixels"] == RGB_2X2
        assert payload["locale_hint"] == "en-US"


class TestForbiddenKeyNormalization:
    """Re-review should_fix: bytes keys and case/alias variants must not
    slip past the defense-in-depth gate."""

    def test_bytes_key_detected(self):
        from unflatten.model.input_contract import validate_no_forbidden

        issues = validate_no_forbidden({b"filename": "x.png"})
        assert [i.code for i in issues] == ["MODEL_INPUT_FORBIDDEN_CHANNEL"]

    def test_case_and_dash_variants_detected(self):
        from unflatten.model.input_contract import validate_no_forbidden

        for key in ("Filename", "FILENAME", "label-grade", "Label_Grade"):
            issues = validate_no_forbidden({key: 1})
            assert issues, key

    def test_underscore_stripped_alias_detected(self):
        from unflatten.model.input_contract import validate_no_forbidden

        issues = validate_no_forbidden({"file_name": "x"})
        assert [i.code for i in issues] == ["MODEL_INPUT_FORBIDDEN_CHANNEL"]
