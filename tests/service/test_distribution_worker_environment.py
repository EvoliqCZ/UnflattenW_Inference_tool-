"""The settings the application's compose file gives the worker are ones the worker can start with.

The chain is the real one up to the weights: launcher -> app.env -> `docker compose config` ->
entrypoint-worker.sh -> `worker_cli.main` -> the bundle's load. No model and no card."""

from __future__ import annotations

import os
import types

import pytest
from tests.service.test_distribution_launcher import _compose_config, run_launcher
from tests.service.test_docker_entrypoint_worker import _run_entrypoint_worker
from tests.service.test_worker_cli import _CompressedRuntime, _one_package_identities

from unflatten.service import worker_cli

#: Every setting docs/USAGE.md gives for a Word; `bf16_dynamic` is for Dense 1.0 only.
_SETTINGS = [
    {},
    {"UNFLATTEN_TABLE_READER": "off"},
    {"UNFLATTEN_TABLE_READER_DRAFT": "off"},
    {"UNFLATTEN_TABLE_REPAIR": "off"},
    {"UNFLATTEN_STORY_RULES": "off"},
    {"UNFLATTEN_LOOP_CUT": "off"},
    {"UNFLATTEN_LOOP_CUT": "default"},
    {"UNFLATTEN_SPECULATOR": "off"},
    {"UNFLATTEN_SPECULATOR": "ngram"},
    {"UNFLATTEN_WEB_UI": "none"},
    {"UNFLATTEN_LOOP_GUARD": "bundle"},
    {"UNFLATTEN_LOOP_GUARD": "v2"},
    {"UNFLATTEN_LOOP_GUARD": "v3"},
]
_CASES = [
    *(("one-package", setting) for setting in _SETTINGS),
    *(("dense", setting) for setting in _SETTINGS),
    ("dense", {"UNFLATTEN_KV_CACHE_MODE": "bf16_dynamic"}),
]


class _Reached(Exception):
    """The worker got as far as building its job loop: the bundle's load refused nothing."""


class _ReadySandbox:
    def __init__(self, **kwargs: object) -> None:
        pass

    def require_ready(self) -> None:
        return None

    def readiness(self) -> dict:
        return {"ready": True, "rootless": True, "runtime_kind": "podman"}


class _Jobs:
    def __init__(self, *a, **k) -> None:
        pass

    def initialize(self) -> None:
        return None

    def requeue_stale_model_commands(self, **kwargs) -> int:
        return 0

    def claim_readiness_writer(self, **kwargs):
        return object()


class _Expert:
    def __init__(self, *a, **k) -> None:
        pass

    def load(self) -> str:
        return "sha"

    def detect_raw(self, page: bytes):
        return types.SimpleNamespace(error=None)


class _Runtime(_CompressedRuntime):
    visual_compressor_identity = None


def _fake_the_weights(monkeypatch: pytest.MonkeyPatch, bundle: str) -> dict:
    """Everything that reads weights or needs a card; the worker's own decisions stay real."""
    seen: dict = {}
    identities = {
        "tokenizer_artifact_set_hash": "sha256:" + "1" * 64,
        "checkpoint_sha256": "sha256:" + "2" * 64,
        "component_lock_hash": "sha256:" + "3" * 64,
        "loop_guard_v2_caps_sha256": "sha256:" + "4" * 64,
        "visual_feature_tap": "pooler_output+deepstack:5,11,17",
    }
    if bundle == "one-package":
        identities |= {"sparse_model": {"source_step": 98000}, **_one_package_identities()}
    runtime = _CompressedRuntime() if bundle == "one-package" else _Runtime()

    def load(**kwargs):
        seen.update(kwargs)
        return runtime

    def worker(**kwargs):
        raise _Reached

    for name, fake in {
        "PdfSandbox": _ReadySandbox,
        "JobStore": _Jobs,
        "DiagnosticWorker": worker,
        "LayoutExpert": _Expert,
        "load_candidate_runtime": load,
        "verify_bundle": lambda bundle_dir, **kw: {"identities": identities},
        "bind_bundle_loop_guard_caps": lambda bundle_dir: None,
        "_load_decode_policy_block": lambda bundle_dir: {
            "decode": {
                "loop_guard": "v2", "max_steps": 4608, "typed_decode": True, "region_decode": True,
            },
            "selection_policy_hash": "sha256:" + "5" * 64,
        },
        "DiagnosticModelRuntime": lambda candidate: types.SimpleNamespace(),
        "diagnostic_docx_capability": lambda model: True,
        "manifest_sha256": lambda bundle_dir: "sha256:" + "6" * 64,
        "attach_bundle_table_reader": lambda *a, **k: None,
        "_publish_model_state": lambda *a, **k: None,
    }.items():
        monkeypatch.setattr(worker_cli, name, fake)
    return seen


@pytest.mark.parametrize(
    ("bundle", "setting"), _CASES,
    ids=[f"{b}-{'-'.join(f'{k[10:]}={v}' for k, v in s.items()) or 'defaults'}" for b, s in _CASES],
)
def test_the_worker_starts_with_the_environment_of_the_rendered_compose_file(
    tmp_path, monkeypatch, bundle, setting
):
    result = run_launcher(tmp_path, **setting)
    assert result.returncode == 0, result.stderr
    config = _compose_config(tmp_path / "data with spaces.launcher/app.env")
    # one bundle given directly instead of the model list, whose weights would be downloaded
    environment = {
        **config["services"]["worker"]["environment"],
        "UNFLATTEN_MODELS_CONFIG": "",
        "UNFLATTEN_MODEL_VARIANT": "",
    }
    argv = _run_entrypoint_worker(tmp_path, environment)
    for name in [name for name in os.environ if name.startswith("UNFLATTEN_")]:
        monkeypatch.delenv(name)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    seen = _fake_the_weights(monkeypatch, bundle)

    with pytest.raises(_Reached):
        worker_cli.main(argv[argv.index("unflatten.service.worker_cli") + 1:])

    assert seen["kv_cache_mode"] == setting.get("UNFLATTEN_KV_CACHE_MODE", "static_graph")
    default_speculator = "ngram" if bundle == "one-package" else "off"
    assert seen["speculator"] == setting.get("UNFLATTEN_SPECULATOR", default_speculator)
    loop_guard = {None: "v3", "bundle": "v2"}.get(
        setting.get("UNFLATTEN_LOOP_GUARD"), setting.get("UNFLATTEN_LOOP_GUARD")
    )
    assert seen["decode_policy"].loop_guard == loop_guard
