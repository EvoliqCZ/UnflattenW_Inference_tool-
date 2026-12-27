"""Resource Binder (AST Builder T4, RFC004 §28.4): recovered image bytes ->
RFC001 resources, content-addressed; no recovery -> a named abstention."""

from __future__ import annotations

import hashlib
import struct
import zlib

import pytest

from unflatten.model import resource_binder as rb


def _png(width: int, height: int, tag: bytes = b"") -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"tEXt", tag) + chunk(b"IEND", b"")


def _resolved(slot: str, data: bytes, width: int, height: int, mime: str = "image/png"):
    return rb.RecoveredResource.resolved(
        slot, mime_type=mime, data=data, pixel_width=width, pixel_height=height
    )


def test_bind_resolved_png_writes_the_rfc004_record():
    data = _png(4, 3)
    sha = hashlib.sha256(data).hexdigest()

    binding = rb.bind([_resolved("b7", data, 4, 3)])

    assert binding.issues == ()
    assert binding.resources == (
        {
            "id": f"res_{sha[:16]}",
            "kind": "image",
            "mime_type": "image/png",
            "sha256": sha,
            "path": f"assets/{sha}.png",
            "pixel_width": 4,
            "pixel_height": 3,
        },
    )
    assert binding.refs == {"b7": f"res_{sha[:16]}"}
    assert binding.assets == {f"assets/{sha}.png": data}


def test_bind_same_bytes_deduplicate_to_one_resource():
    data = _png(2, 2)
    binding = rb.bind([_resolved("b1", data, 2, 2), _resolved("b2", data, 2, 2)])

    assert len(binding.resources) == 1
    assert binding.refs["b1"] == binding.refs["b2"]


def test_bind_id_prefix_collision_extends_by_two_hex(monkeypatch):
    """Two different byte strings whose hashes share 16 hex: both ids grow
    to 18 (step 6)."""
    a, b = _png(1, 1, b"a"), _png(1, 1, b"b")
    fake = {a: "ab" * 8 + "11" + "0" * 46, b: "ab" * 8 + "22" + "0" * 46}
    monkeypatch.setattr(rb, "_sha256", lambda data: fake[data])

    binding = rb.bind([_resolved("b1", a, 1, 1), _resolved("b2", b, 1, 1)])

    assert binding.refs == {"b1": "res_" + "ab" * 8 + "11", "b2": "res_" + "ab" * 8 + "22"}


@pytest.mark.parametrize(
    ("mime", "width", "height"),
    [("image/jpeg", 4, 3), ("image/png", 5, 3), ("image/png", 4, 9), ("image/webp", 4, 3)],
)
def test_bind_claim_that_disagrees_with_the_bytes_is_invalid(mime, width, height):
    binding = rb.bind([_resolved("b1", _png(4, 3), width, height, mime=mime)])

    assert binding.resources == ()
    assert binding.refs == {}
    assert [(i.code, i.slot) for i in binding.issues] == [(rb.RESOURCE_BYTES_INVALID, "b1")]


def test_bind_abstained_slot_is_unresolved_and_named():
    binding = rb.bind([rb.RecoveredResource.abstained("b3")])

    assert binding.resources == ()
    assert binding.refs == {}
    assert binding.assets == {}
    assert [(i.code, i.slot) for i in binding.issues] == [(rb.RESOURCE_SLOT_UNRESOLVED, "b3")]


@pytest.mark.parametrize(
    "error_code",
    [rb.RESOURCE_CROP_LOW_CONFIDENCE, rb.RESOURCE_CROP_TOO_SMALL, rb.RESOURCE_CROP_BLANK],
)
def test_bind_unresolved_slot_preserves_named_refusal_without_fabricating_assets(error_code):
    binding = rb.bind([rb.RecoveredResource.unresolved("b3", error_code)])

    assert binding.resources == ()
    assert binding.refs == {}
    assert binding.assets == {}
    assert [(i.code, i.slot) for i in binding.issues] == [(error_code, "b3")]


def test_bind_two_records_for_one_slot_is_a_duplicate():
    data = _png(2, 2)
    binding = rb.bind([_resolved("b1", data, 2, 2), _resolved("b1", data, 2, 2)])

    assert rb.RESOURCE_SLOT_DUPLICATE in {i.code for i in binding.issues}
    assert "b1" not in binding.refs


def test_bind_mime_claim_is_checked_against_the_magic_bytes():
    """PNG bytes read as a BMP header give a plausible size; only the
    magic-byte check refuses the BMP claim."""
    from unflatten.model.image_probe import _image_pixel_size

    data = _png(300, 200)
    fake_size = _image_pixel_size(data, "image/bmp")
    assert fake_size is not None

    binding = rb.bind([_resolved("b1", data, *fake_size, mime="image/bmp")])

    assert [(i.code, i.slot) for i in binding.issues] == [(rb.RESOURCE_BYTES_INVALID, "b1")]
