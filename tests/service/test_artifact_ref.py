"""ArtifactRef validation tests (RFC003 §12–§13)."""

from __future__ import annotations

import dataclasses

import pytest

from unflatten.service.artifact_ref import ArtifactRef

SHA = "sha256:" + "0" * 64


def make(**overrides):
    kwargs = dict(
        ref="bundles/doc-0001/ast.json",
        sha256=SHA,
        size_bytes=42,
        mime_type="application/json",
    )
    kwargs.update(overrides)
    return ArtifactRef(**kwargs)


def test_valid_artifact_ref_round_trip():
    ref = make()
    assert ArtifactRef.from_dict(ref.to_dict()) == ref
    assert ref.to_dict() == {
        "ref": "bundles/doc-0001/ast.json",
        "sha256": SHA,
        "size_bytes": 42,
        "mime_type": "application/json",
    }


def test_artifact_ref_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make().size_bytes = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_ref",
    [
        "/abs/path.json",  # absolute
        "../escape.json",  # traversal
        "a/../b.json",  # traversal segment
        "a/./b.json",  # dot segment
        "a//b.json",  # empty segment
        "https://example.com/x.png",  # URI scheme
        "file:x.png",  # URI scheme
        "",
        "a/",  # trailing empty segment
        "a\\b.json",  # backslash, not POSIX
    ],
)
def test_invalid_ref_rejected(bad_ref):
    with pytest.raises(ValueError):
        make(ref=bad_ref)


def test_windows_drive_letter_is_rejected_as_scheme():
    with pytest.raises(ValueError):
        make(ref="c:evil.json")


@pytest.mark.parametrize(
    "bad_sha",
    ["", "0" * 64, "sha256:" + "0" * 63, "sha256:" + "X" * 64, "sha256:" + "A" * 64],
)
def test_invalid_sha256_rejected(bad_sha):
    with pytest.raises(ValueError):
        make(sha256=bad_sha)


@pytest.mark.parametrize("bad_size", [-1, "42", 1.5, True])
def test_invalid_size_bytes_rejected(bad_size):
    with pytest.raises(ValueError):
        make(size_bytes=bad_size)


def test_empty_mime_type_rejected():
    with pytest.raises(ValueError):
        make(mime_type="")


def test_from_dict_rejects_extra_keys():
    data = make().to_dict()
    data["extra"] = 1
    with pytest.raises(ValueError):
        ArtifactRef.from_dict(data)


@pytest.mark.parametrize("missing", ["ref", "sha256", "size_bytes", "mime_type"])
def test_from_dict_missing_key_is_contract_value_error(missing):
    data = make().to_dict()
    del data[missing]
    with pytest.raises(ValueError, match=missing):
        ArtifactRef.from_dict(data)
