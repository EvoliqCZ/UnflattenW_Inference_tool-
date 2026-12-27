from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from unflatten.model.candidate_runtime import (
    DecodePolicy,
    RuntimeIdentityPin,
    load_candidate_runtime,
)
from unflatten.service.model_bundle import (
    ALLOWLIST_FILENAME,
    CHECKPOINT_FILENAME,
    COMPONENT_LOCK_FILENAME,
    DECODE_POLICY_FILENAME,
    verify_bundle,
)
from unflatten.service.model_runtime import DiagnosticModelRuntime, build_single_page_input

pytestmark = pytest.mark.slow


def test_real_gpu_runtime_produces_only_sealed_single_page_diagnostic_ir() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is unavailable")
    bundle_dir_value = os.environ.get("UNFLATTEN_MODEL_BUNDLE")
    required = {
        name: os.environ.get(name)
        for name in ("UNFLATTEN_MODEL_ID", "UNFLATTEN_MODEL_REVISION")
    }
    missing = sorted(name for name, value in required.items() if not value)
    if not bundle_dir_value:
        missing.append("UNFLATTEN_MODEL_BUNDLE")
    if missing:
        pytest.skip("real-GPU diagnostic pins are unset: " + ", ".join(sorted(set(missing))))

    bundle_dir = Path(bundle_dir_value)
    manifest = verify_bundle(bundle_dir, expected_manifest_sha256=os.environ.get(
        "UNFLATTEN_MODEL_BUNDLE_SHA256"
    ))
    identities = manifest["identities"]
    decode_block = json.loads((bundle_dir / DECODE_POLICY_FILENAME).read_text(encoding="utf-8"))
    decode_policy = DecodePolicy(
        loop_guard=decode_block["decode"].get("loop_guard"),
        max_steps=decode_block["decode"]["max_steps"],
        typed_decode=decode_block["decode"]["typed_decode"],
        region_decode=decode_block["decode"]["region_decode"],
        selection_policy_hash=decode_block["selection_policy_hash"],
    )

    runtime = load_candidate_runtime(
        checkpoint_path=bundle_dir / CHECKPOINT_FILENAME,
        component_lock_path=bundle_dir / COMPONENT_LOCK_FILENAME,
        allowlist_path=bundle_dir / ALLOWLIST_FILENAME,
        tokenizer_artifact_set_hash=identities["tokenizer_artifact_set_hash"],
        pin=RuntimeIdentityPin(
            model_id=required["UNFLATTEN_MODEL_ID"],
            revision=required["UNFLATTEN_MODEL_REVISION"],
            attention_implementation="sdpa",
            checkpoint_sha256=identities["checkpoint_sha256"],
            component_lock_hash=identities["component_lock_hash"],
        ),
        device="cuda:0",
        decode_policy=decode_policy,
        caps_sha256_pin=identities["loop_guard_v2_caps_sha256"],
        decode_steps_hard_ceiling=8192,
    )
    model_input = build_single_page_input(
        width_px=1,
        height_px=1,
        rgb_pixels=b"\xff\xff\xff",
        host_channels={},
    )

    artifact = DiagnosticModelRuntime(runtime).predict(model_input)

    assert b'"inference_scope":{"kind":"single_page"}' in artifact.raw_bytes
    assert b"docx" not in artifact.raw_bytes.lower()
    assert b"canonical_ast" not in artifact.raw_bytes
