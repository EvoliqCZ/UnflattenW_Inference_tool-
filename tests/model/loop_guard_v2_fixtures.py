"""Shared fixtures for the DEC-036 loop guard v2 tests: a caps payload
builder, a tiny composite vocabulary and packing helpers. Caps here are
hand-set literals, never measured -- the real caps come from
`scripts/loop_guard_v2_caps.py measure` (design §4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from unflatten.model import composite_vocab as cv
from unflatten.model import events_vocab as ev
from unflatten.model import loop_guard_v2_caps as caps_mod
from unflatten.model.capability_profile import STANDALONE_V1_PROFILE_ID

SHA_A = "sha256:" + "aa" * 32
SHA_B = "sha256:" + "bb" * 32

#: The train manifest's `identity` minus `split` (design §3). Every
#: binding key gets its own value so a one-key edit is detectable.
TARGET_IDENTITY: dict[str, Any] = {
    "dataset_release_root_hash": "sha256:" + "01" * 32,
    "training_target_materializer_hash": "sha256:" + "02" * 32,
    "capability_profile_hash": "sha256:" + "03" * 32,
    "composite_grammar_hash": "sha256:" + "04" * 32,
    "composite_vocabulary_hash": "sha256:" + "05" * 32,
    "qwen_text_allowlist_hash": "sha256:" + "06" * 32,
    "target_projector_version": "1.0.0",
    "target_bundle_schema_version": "1.0.0",
    "task_kind": "structure_v0",
    "admission": "strict",
}


def caps_payload(
    *,
    text_run_cap: int = 4,
    periodic_cap: dict[int, int] | None = None,
    variant: str = "B",
    profile: str = STANDALONE_V1_PROFILE_ID,
    target_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    caps = {p: 2 for p in range(1, caps_mod.PERIOD_MAX + 1)}
    caps.update(periodic_cap or {})
    return {
        "schema": caps_mod.CAPS_SCHEMA,
        "guard": "v2",
        "capability_profile_id": profile,
        "semantics": caps_mod.CAPS_SEMANTICS,
        "close_recovery_variant": variant,
        "period_max": caps_mod.PERIOD_MAX,
        "text_run_cap": text_run_cap,
        "periodic_cap": {str(p): v for p, v in caps.items()},
        "witness": {"text_run_cap": None, "periodic_cap": {}},
        "source": {
            "cache_dir": "/fixture/train",
            "manifest_sha256": SHA_A,
            "cache_version": "5.0.0",
            "pages": 3,
            "shards": 1,
            "target_identity": dict(
                TARGET_IDENTITY if target_identity is None else target_identity
            ),
        },
        "measured_by": {"script": "fixture", "git_commit": "0" * 40, "date": "2026-09-18"},
    }


def write_caps(directory: Path, payload: dict[str, Any], name: str = "caps.json") -> Path:
    path = directory / name
    path.write_text(json.dumps(payload, indent=1))
    return path


def use_caps(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Point the lazy loader at `path` (it reads `CAPS_PATH` at call time)."""
    monkeypatch.setattr(caps_mod, "CAPS_PATH", path)


def make_vocabulary(*, native_vocab_size: int = 8) -> cv.CompositeVocabulary:
    def classify(native_id: int) -> tuple[str, ...] | None:
        return None

    allowlist_payload = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash=SHA_B,
        native_vocab_size=native_vocab_size,
        classify=classify,
    )
    return cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash=SHA_B, allowlist_payload=allowlist_payload
    )


def pack(name: str, vocabulary: cv.CompositeVocabulary) -> int:
    return vocabulary.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[name]))


def qwen(native_id: int, vocabulary: cv.CompositeVocabulary) -> int:
    return vocabulary.pack(cv.QwenRef(native_id))
