"""Golden byte vectors for the rfc8949-core-det-nfc-int-v0 profile (RFC004 §3.1)."""

from __future__ import annotations

import pytest

from unflatten.model.cbor import PROFILE_ID, CborProfileError, encode


def hx(b: bytes) -> str:
    return b.hex()


class TestProfileId:
    def test_profile_id_pinned(self):
        assert PROFILE_ID == "rfc8949-core-det-nfc-int-v0"


class TestIntegers:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0, "00"),
            (1, "01"),
            (10, "0a"),
            (23, "17"),
            (24, "1818"),
            (25, "1819"),
            (100, "1864"),
            (255, "18ff"),
            (256, "190100"),
            (1000, "1903e8"),
            (65535, "19ffff"),
            (65536, "1a00010000"),
            (1000000, "1a000f4240"),
            (4294967295, "1affffffff"),
            (4294967296, "1b0000000100000000"),
            (18446744073709551615, "1bffffffffffffffff"),  # 2^64 - 1
            (-1, "20"),
            (-10, "29"),
            (-24, "37"),
            (-25, "3818"),
            (-100, "3863"),
            (-256, "38ff"),
            (-257, "390100"),
            (-1000, "3903e7"),
            (-4294967296, "3affffffff"),
            (-18446744073709551616, "3bffffffffffffffff"),  # -2^64
        ],
    )
    def test_golden_int(self, value: int, expected: str):
        assert hx(encode(value)) == expected

    @pytest.mark.parametrize("value", [2**64, -(2**64) - 1, 2**100, -(2**100)])
    def test_bignum_boundary_rejected(self, value: int):
        # RFC004 identities never need integers outside the basic 8-byte CBOR
        # argument range; anything past it would require tag 2/3 bignums,
        # which the profile forbids — reject, never coerce.
        with pytest.raises(CborProfileError):
            encode(value)


class TestSimpleValues:
    def test_false(self):
        assert hx(encode(False)) == "f4"

    def test_true(self):
        assert hx(encode(True)) == "f5"

    def test_null(self):
        assert hx(encode(None)) == "f6"


class TestTextStrings:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("", "60"),
            ("a", "6161"),
            ("IETF", "6449455446"),
            ('"\\', "62225c"),
            ("ü", "62c3bc"),
            ("水", "63e6b0b4"),
            ("z" * 23, "77" + "7a" * 23),
            ("z" * 24, "7818" + "7a" * 24),
        ],
    )
    def test_golden_text(self, value: str, expected: str):
        assert hx(encode(value)) == expected

    def test_nfc_normalization_on_encode(self):
        # decomposed e + COMBINING ACUTE ACCENT -> composed U+00E9
        assert encode("é") == encode("é")
        assert hx(encode("é")) == "62c3a9"


class TestByteStrings:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (b"", "40"),
            (b"\x01\x02\x03\x04", "4401020304"),
            (b"z" * 24, "5818" + "7a" * 24),
        ],
    )
    def test_golden_bytes(self, value: bytes, expected: str):
        assert hx(encode(value)) == expected

    def test_bytearray_rejected_no_coercion(self):
        with pytest.raises(CborProfileError):
            encode(bytearray(b"\x01"))


class TestArrays:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ([], "80"),
            ([1, 2, 3], "83010203"),
            ([1, [2, 3], [4, 5]], "8301820203820405"),
            # RFC 8949 Appendix A vector for [1..25]
            (
                list(range(1, 26)),
                "98190102030405060708090a0b0c0d0e0f101112131415161718181819",
            ),
        ],
    )
    def test_golden_array(self, value: list, expected: str):
        assert hx(encode(value)) == expected

    def test_array_order_preserved_never_sorted(self):
        assert hx(encode([2, 1])) == "820201"

    def test_tuple_rejected(self):
        with pytest.raises(CborProfileError):
            encode((1, 2))


class TestMaps:
    def test_empty_map(self):
        assert hx(encode({})) == "a0"

    def test_single_entry(self):
        assert hx(encode({"a": 1})) == "a1616101"

    def test_bytewise_key_order_shorter_first(self):
        # RFC 8949 §4.2.1: order by the encoded key bytes — "b" (0x61 0x62)
        # sorts before "aa" (0x62 0x61 0x61) because its head byte is smaller.
        assert hx(encode({"aa": 2, "b": 1})) == "a2616201626161" + "02"

    def test_multi_byte_length_key_order(self):
        # "z"*23 head is 0x77, "a"*24 head is 0x78 0x18 — the 23-char key
        # sorts first even though "a" < "z" as text.
        value = {"a" * 24: 2, "z" * 23: 1}
        expected = "a2" + "77" + "7a" * 23 + "01" + "7818" + "61" * 24 + "02"
        assert hx(encode(value)) == expected

    def test_nested(self):
        assert hx(encode({"a": 1, "b": [2, 3]})) == "a26161016162820203"

    def test_key_order_is_insertion_independent(self):
        assert encode({"b": 1, "aa": 2}) == encode({"aa": 2, "b": 1})

    def test_non_str_key_rejected(self):
        with pytest.raises(CborProfileError):
            encode({1: "a"})

    def test_nfc_key_collision_rejected(self):
        with pytest.raises(CborProfileError):
            encode({"é": 1, "é": 2})

    def test_map_keys_nfc_normalized(self):
        assert encode({"é": 1}) == encode({"é": 1})


class TestForbiddenValues:
    @pytest.mark.parametrize(
        "value",
        [
            1.0,
            0.0,
            float("nan"),
            float("inf"),
            object(),
            {"a": 1.5},
            [1.5],
            set(),
            frozenset(),
        ],
    )
    def test_rejected(self, value):
        with pytest.raises(CborProfileError):
            encode(value)

    def test_error_is_typed(self):
        assert issubclass(CborProfileError, ValueError)


class TestSurrogates:
    """A2 should_fix: lone surrogates must surface as CborProfileError,
    never leak UnicodeEncodeError."""

    def test_lone_surrogate_value_rejected_as_profile_error(self):
        with pytest.raises(CborProfileError):
            encode("\ud800")

    def test_lone_surrogate_map_key_rejected_as_profile_error(self):
        with pytest.raises(CborProfileError):
            encode({"\udfff": 1})

    def test_lone_surrogate_nested_rejected_as_profile_error(self):
        with pytest.raises(CborProfileError):
            encode(["ok", {"k": "\ud800"}])


class TestDepthCap:
    """A2 suggestion: nesting depth is capped so hostile inputs raise
    CborProfileError instead of RecursionError."""

    def test_depth_at_cap_encodes(self):
        value: object = []
        for _ in range(63):
            value = [value]
        assert isinstance(encode(value), bytes)  # 64 nested containers

    def test_depth_over_cap_rejected(self):
        value: object = []
        for _ in range(64):
            value = [value]  # 65 nested containers
        with pytest.raises(CborProfileError):
            encode(value)

    def test_depth_over_cap_via_dicts_rejected(self):
        value: object = {}
        for _ in range(64):
            value = {"k": value}
        with pytest.raises(CborProfileError):
            encode(value)
