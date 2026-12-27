"""Shared fixtures for model-layer tests."""

from __future__ import annotations

from pathlib import Path

CORPUS_VALID_DIR = Path(__file__).parents[1] / "data" / "corpus" / "valid"


def corpus_fixture_paths() -> list[Path]:
    paths = sorted(CORPUS_VALID_DIR.glob("*.json"))
    assert len(paths) >= 13, "expected the full valid corpus"
    return paths
