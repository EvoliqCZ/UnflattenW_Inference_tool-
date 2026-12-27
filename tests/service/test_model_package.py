"""A model package is verified before anything is loaded from it."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from unflatten.service.model_bundle import ModelBundleInvalid, verify_bundle

# a hand-made package of tiny files and the matching tiny base model cache
_DATA = Path(__file__).resolve().parents[1] / "data" / "e2e"


def _package(tmp_path: Path) -> Path:
    return Path(shutil.copytree(_DATA / "model-bundle", tmp_path / "package"))


def _verify(package: Path) -> None:
    verify_bundle(package, hf_cache_dir=_DATA / "hf-cache")


def test_untouched_package_verifies(tmp_path: Path) -> None:
    _verify(_package(tmp_path))


def test_package_with_one_changed_byte_is_refused(tmp_path: Path) -> None:
    package = _package(tmp_path)
    weights = package / "checkpoint.weights.pt"
    data = bytearray(weights.read_bytes())
    data[len(data) // 2] ^= 1
    weights.write_bytes(bytes(data))

    with pytest.raises(ModelBundleInvalid, match="checkpoint.weights.pt sha256"):
        _verify(package)


def test_package_with_a_missing_file_is_refused(tmp_path: Path) -> None:
    package = _package(tmp_path)
    (package / "decode_policy.json").unlink()

    with pytest.raises(ModelBundleInvalid, match="missing file.*decode_policy.json"):
        _verify(package)
