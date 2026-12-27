from __future__ import annotations

import dataclasses
import functools
import json
import types
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.service.fake_engine import FakeEngine

from unflatten import layout_expert, table_reader
from unflatten.model import loop_cut
from unflatten.model.quantization.spec import QuantizationSpec, bf16_spec
from unflatten.service import worker_cli
from unflatten.service.inference_engine import EngineCapabilities
from unflatten.service.model_bundle import ModelBundleInvalid
from unflatten.service.model_commands import ConfigurationRefused
from unflatten.service.model_runtime import DiagnosticModelRuntime
from unflatten.service.pdf_sandbox import PdfSandboxFailure
from unflatten.table_reader import shared


def test_worker_cli_refuses_unready_sandbox_before_opening_job_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UnreadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            raise PdfSandboxFailure("POPPLER_RESOURCE_LIMIT", "sandbox is unready")

    monkeypatch.setattr(worker_cli, "PdfSandbox", UnreadySandbox)
    monkeypatch.setattr(
        worker_cli,
        "JobStore",
        lambda *args, **kwargs: pytest.fail("job store must not open before sandbox readiness"),
    )

    with pytest.raises(PdfSandboxFailure, match="sandbox is unready"):
        worker_cli.main(
            [
                "--job-db",
                str(tmp_path / "jobs.sqlite3"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--work-root",
                str(tmp_path / "work"),
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--model-bundle",
                str(tmp_path / "bundle"),
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
            ]
        )


def test_worker_cli_default_precision_is_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    """Owner requirement 2026-09-27: `--precision`/`--kv-cache` default to
    `bf16`, keeping every deployment that never sets `UNFLATTEN_PRECISION`/
    `UNFLATTEN_KV_CACHE` on today's byte-identical CLI surface."""
    monkeypatch.delenv("UNFLATTEN_PRECISION", raising=False)
    monkeypatch.delenv("UNFLATTEN_KV_CACHE", raising=False)
    args = worker_cli._parser().parse_args(
        [
            "--job-db",
            "jobs.sqlite3",
            "--artifact-root",
            "artifacts",
            "--work-root",
            "work",
            "--sandbox-image",
            "sha256:" + "a" * 64,
            "--model-bundle",
            "bundle",
            "--model-id",
            "Qwen/Qwen3-VL-4B-Instruct",
            "--revision",
            "deadbeef",
        ]
    )
    assert args.precision == "bf16"
    assert args.kv_cache == "bf16"
    resolved = QuantizationSpec(decoder_precision=args.precision, kv_cache_dtype=args.kv_cache)
    assert resolved.spec_hash == bf16_spec().spec_hash


def test_worker_cli_precision_defaults_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNFLATTEN_PRECISION", "int8")
    monkeypatch.setenv("UNFLATTEN_KV_CACHE", "fp8")
    args = worker_cli._parser().parse_args(
        [
            "--job-db",
            "jobs.sqlite3",
            "--artifact-root",
            "artifacts",
            "--work-root",
            "work",
            "--sandbox-image",
            "sha256:" + "a" * 64,
            "--model-bundle",
            "bundle",
            "--model-id",
            "Qwen/Qwen3-VL-4B-Instruct",
            "--revision",
            "deadbeef",
        ]
    )
    assert args.precision == "int8"
    assert args.kv_cache == "fp8"


def test_worker_cli_explicit_flag_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNFLATTEN_PRECISION", "int8")
    args = worker_cli._parser().parse_args(
        [
            "--job-db",
            "jobs.sqlite3",
            "--artifact-root",
            "artifacts",
            "--work-root",
            "work",
            "--sandbox-image",
            "sha256:" + "a" * 64,
            "--model-bundle",
            "bundle",
            "--model-id",
            "Qwen/Qwen3-VL-4B-Instruct",
            "--revision",
            "deadbeef",
            "--precision",
            "fp8",
        ]
    )
    assert args.precision == "fp8"


def test_worker_cli_rejects_unknown_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        worker_cli._parser().parse_args(
            [
                "--job-db",
                "jobs.sqlite3",
                "--artifact-root",
                "artifacts",
                "--work-root",
                "work",
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--model-bundle",
                "bundle",
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
                "--precision",
                "fp16",
            ]
        )


def test_worker_cli_passes_expected_precision_spec_hash_to_verify_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The requested precision MUST be checked against the bundle's own
    precision identity via the existing `verify_bundle` mechanism."""

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

    seen = {}

    def fake_verify_bundle(bundle_dir, **kwargs):
        seen.update(kwargs)
        raise SystemExit("stop test here -- verify_bundle inputs already captured")

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "verify_bundle", fake_verify_bundle)

    with pytest.raises(SystemExit):
        worker_cli.main(
            [
                "--job-db",
                str(tmp_path / "jobs.sqlite3"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--work-root",
                str(tmp_path / "work"),
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--model-bundle",
                str(tmp_path / "bundle"),
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
                "--precision",
                "int4",
            ]
        )

    expected = QuantizationSpec(decoder_precision="int4").spec_hash
    assert seen["expected_precision_spec_hash"] == expected


def test_worker_cli_rejects_both_model_bundle_and_models_config(tmp_path: Path) -> None:
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "fp8",
                "variants": [
                    {
                        "variant_id": "fp8",
                        "label": "fp8",
                        "precision": "fp8",
                        "kv_cache": "fp8",
                        "bundle": str(tmp_path / "bundle"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one"):
        worker_cli.main(
            [
                "--job-db",
                str(tmp_path / "jobs.sqlite3"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--work-root",
                str(tmp_path / "work"),
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--model-bundle",
                str(tmp_path / "bundle"),
                "--models-config",
                str(config_path),
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
            ]
        )


def test_worker_cli_requires_model_bundle_or_models_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        worker_cli.main(
            [
                "--job-db",
                str(tmp_path / "jobs.sqlite3"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--work-root",
                str(tmp_path / "work"),
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
            ]
        )


def _fake_loaded_variant(variant_id: str) -> worker_cli.LoadedVariant:
    return worker_cli.LoadedVariant(
        model=object(),
        docx_capable=True,
        identities={"component_lock_hash": "sha256:" + "a" * 64},
        selected_variant=worker_cli.SelectedVariant(
            variant_id=variant_id, precision="fp8", kv_cache="fp8", manifest_sha256=None
        ),
    )


def test_switching_model_provider_returns_resident_model_without_reloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DEC-044 Dodatok D §1 fix (2026-09-27) item 3: a job naming the
    already-resident variant (or no variant at all) must not pay a reload."""
    calls: list[str] = []
    monkeypatch.setattr(
        worker_cli,
        "_load_variant",
        lambda *a, **k: calls.append("loaded") or _fake_loaded_variant("fp8"),
    )
    published: list[object] = []
    monkeypatch.setattr(
        worker_cli, "_publish_model_state", lambda *a, **k: published.append(a)
    )
    provider = worker_cli._SwitchingModelProvider(
        args=worker_cli._parser().parse_args(
            [
                "--job-db",
                str(tmp_path / "jobs.sqlite3"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--work-root",
                str(tmp_path / "work"),
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--models-config",
                str(tmp_path / "models.json"),
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
            ]
        ),
        policy={},
        jobs=object(),
        readiness_writer=object(),
        initial=_fake_loaded_variant("fp8"),
    )

    resident = provider.ensure_loaded(None)
    same = provider.ensure_loaded("fp8")

    assert resident is provider._loaded.model
    assert same is provider._loaded.model
    assert calls == []
    assert published == []


def test_switching_model_provider_switches_and_publishes_the_new_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 3: a job naming a different variant frees the old model, loads
    the requested one, and republishes device facts under the new variant."""
    loaded_ids: list[str] = []

    def fake_load_variant(args, policy, *, selected_variant):
        loaded_ids.append(selected_variant.variant_id)
        return _fake_loaded_variant(selected_variant.variant_id)

    monkeypatch.setattr(worker_cli, "_load_variant", fake_load_variant)
    published: list[str | None] = []
    models: list[object] = []
    monkeypatch.setattr(
        worker_cli,
        "_publish_model_state",
        lambda jobs, writer, device, selected_variant, model: (
            published.append(
                selected_variant.variant_id if selected_variant is not None else None
            ),
            models.append(model),
        ),
    )
    freed: list[bool] = []
    monkeypatch.setattr(
        worker_cli._SwitchingModelProvider,
        "_free_resident_model",
        lambda self: freed.append(True),
    )
    provider = worker_cli._SwitchingModelProvider(
        args=worker_cli._parser().parse_args(
            [
                "--job-db",
                str(tmp_path / "jobs.sqlite3"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--work-root",
                str(tmp_path / "work"),
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--models-config",
                str(tmp_path / "models.json"),
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
            ]
        ),
        policy={},
        jobs=object(),
        readiness_writer=object(),
        initial=_fake_loaded_variant("fp8"),
    )

    provider.ensure_loaded("int4")

    assert loaded_ids == ["int4"]
    assert freed == [True]
    assert published == ["int4"]
    assert provider._loaded.selected_variant.variant_id == "int4"
    assert models[-1] is provider.ensure_loaded(None)


def test_switching_model_provider_refuses_a_variant_with_a_different_component_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A models config may only ever name variants of ONE architecture --
    `DiagnosticWorker` pins `component_lock_hash` once at construction."""

    def fake_load_variant(args, policy, *, selected_variant):
        return worker_cli.LoadedVariant(
            model=object(),
            docx_capable=True,
            identities={"component_lock_hash": "sha256:" + "b" * 64},
            selected_variant=selected_variant,
        )

    monkeypatch.setattr(worker_cli, "_load_variant", fake_load_variant)
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_cli._SwitchingModelProvider, "_free_resident_model", lambda self: None
    )
    provider = worker_cli._SwitchingModelProvider(
        args=worker_cli._parser().parse_args(
            [
                "--job-db",
                str(tmp_path / "jobs.sqlite3"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--work-root",
                str(tmp_path / "work"),
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--models-config",
                str(tmp_path / "models.json"),
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
            ]
        ),
        policy={},
        jobs=object(),
        readiness_writer=object(),
        initial=_fake_loaded_variant("fp8"),
    )

    with pytest.raises(ValueError, match="component_lock_hash"):
        provider.ensure_loaded("int4")


@pytest.mark.parametrize("story_rules", [False, True])
def test_worker_cli_models_config_wires_a_switching_model_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    story_rules: bool,
) -> None:
    """Item 3 end-to-end wiring: `main()` under `--models-config` must build
    `DiagnosticWorker(model_provider=..., model=None)`, not a fixed model."""
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "fp8",
                "variants": [
                    {
                        "variant_id": "fp8",
                        "label": "fp8",
                        "precision": "fp8",
                        "kv_cache": "fp8",
                        "bundle": str(bundle_dir),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

        def claim_readiness_writer(self, **kwargs):
            return object()

        def publish_readiness(self, *a, **k) -> None:
            return None

        def publish_model_state(self, *a, **k) -> None:
            return None

        def claim_next_model_command(self, **kwargs):
            return None

    captured = {}

    class FakeWorker:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def run_once(self) -> bool:
            raise KeyboardInterrupt

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "DiagnosticWorker", FakeWorker)
    monkeypatch.setattr(
        worker_cli,
        "_load_variant",
        lambda *a, **k: _fake_loaded_variant("fp8"),
    )
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(worker_cli, "RetentionSweeper", lambda **k: type(
        "S", (), {"sweep": lambda self, now: None}
    )())

    monkeypatch.delenv("UNFLATTEN_STORY_RULES", raising=False)
    if story_rules:
        from unflatten.service import docx_stage as ds

        monkeypatch.setattr(ds.osb, "POLICY_STATUS", "RATIFIED")
        monkeypatch.setattr(ds.sfr, "POLICY_STATUS", "RATIFIED")

    assert worker_cli.main(
        [
            "--job-db",
            str(tmp_path / "jobs.sqlite3"),
            "--artifact-root",
            str(tmp_path / "artifacts"),
            "--work-root",
            str(tmp_path / "work"),
            "--sandbox-image",
            "sha256:" + "a" * 64,
            "--models-config",
            str(config_path),
            "--model-id",
            "Qwen/Qwen3-VL-4B-Instruct",
            "--revision",
            "deadbeef",
            *(["--story-rules", "on"] if story_rules else []),
        ]
    ) == 0

    assert captured["model"] is None
    assert isinstance(captured["model_provider"], worker_cli._SwitchingModelProvider)
    # both Word-chain extras stay off without their flags
    assert captured["table_reader"] is None and captured["layout_expert"] is None
    # unset = `None` (the resident model decides), an explicit flag is a bool
    assert captured["story_rules"] is (True if story_rules else None)


def test_worker_cli_models_config_resolves_variant_precision_and_manifest_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--models-config` fixes precision/kv_cache from the selected variant
    and forwards its bundle_manifest_sha256 pin to `verify_bundle`, ignoring
    `--model-bundle-sha256` and `--precision`/`--kv-cache`. (T32) the hf
    source variant must already be downloaded -- `_resolve_model_bundle_dir`
    resolves it from the local HF cache, never via `snapshot_download`."""
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    config_path = tmp_path / "models.json"
    manifest_sha = "sha256:" + "c" * 64
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "remote",
                "variants": [
                    {
                        "variant_id": "remote",
                        "label": "remote",
                        "precision": "int4",
                        "kv_cache": "fp8",
                        "source": {
                            "kind": "hf",
                            "repo_id": "org/repo",
                            "revision": "a" * 40,
                            "bundle_manifest_sha256": manifest_sha,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

    seen = {}

    def fake_verify_bundle(passed_bundle_dir, **kwargs):
        seen["bundle_dir"] = passed_bundle_dir
        seen.update(kwargs)
        raise SystemExit("stop test here -- verify_bundle inputs already captured")

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "verify_bundle", fake_verify_bundle)
    monkeypatch.setattr(
        worker_cli, "is_variant_downloaded", lambda variant, *, cache_dir: (True, 123)
    )
    monkeypatch.setattr(
        worker_cli, "_hf_cached_snapshot_dir", lambda source, *, cache_dir: bundle_dir
    )

    with pytest.raises(SystemExit):
        worker_cli.main(
            [
                "--job-db",
                str(tmp_path / "jobs.sqlite3"),
                "--artifact-root",
                str(tmp_path / "artifacts"),
                "--work-root",
                str(tmp_path / "work"),
                "--sandbox-image",
                "sha256:" + "a" * 64,
                "--models-config",
                str(config_path),
                "--model-id",
                "Qwen/Qwen3-VL-4B-Instruct",
                "--revision",
                "deadbeef",
            ]
        )

    assert seen["bundle_dir"] == bundle_dir
    assert seen["expected_manifest_sha256"] == manifest_sha
    assert seen["expected_precision_spec_hash"] == QuantizationSpec(
        decoder_precision="int4", kv_cache_dtype="fp8"
    ).spec_hash


def test_worker_cli_models_config_local_variant_ignores_the_single_bundle_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live 2026-09-27: run-local passes `--model-bundle-sha256` (the default
    fp8 bundle's pin) and a models config of local variants; switching to the
    int4 variant verified the int4 bundle against the fp8 pin and failed
    ModelBundleInvalid. A local variant carries no pin of its own, so none is
    applied -- the single-bundle pin belongs to `--model-bundle` only."""
    bundle_dir = tmp_path / "int4"
    bundle_dir.mkdir()
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "int4-fp8",
                "variants": [
                    {
                        "variant_id": "int4-fp8",
                        "label": "INT4 / KV FP8",
                        "precision": "int4",
                        "kv_cache": "fp8",
                        "bundle": str(bundle_dir),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

    seen = {}

    def fake_verify_bundle(passed_bundle_dir, **kwargs):
        seen["bundle_dir"] = passed_bundle_dir
        seen.update(kwargs)
        raise SystemExit("stop test here -- verify_bundle inputs already captured")

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "verify_bundle", fake_verify_bundle)

    with pytest.raises(SystemExit):
        worker_cli.main(
            [
                "--job-db", str(tmp_path / "jobs.sqlite3"),
                "--artifact-root", str(tmp_path / "artifacts"),
                "--work-root", str(tmp_path / "work"),
                "--sandbox-image", "sha256:" + "a" * 64,
                "--models-config", str(config_path),
                "--model-bundle-sha256", "sha256:" + "f" * 64,
                "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                "--revision", "deadbeef",
            ]
        )

    assert seen["bundle_dir"] == bundle_dir
    assert seen["expected_manifest_sha256"] is None


# --- T22: engine availability, --engines, EngineRegistry fold -------------


def test_worker_cli_engines_flag_defaults_to_native() -> None:
    args = worker_cli._parser().parse_args(
        [
            "--job-db", "jobs.sqlite3",
            "--artifact-root", "artifacts",
            "--work-root", "work",
            "--sandbox-image", "sha256:" + "a" * 64,
            "--model-bundle", "bundle",
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    )
    assert args.engines == "native"


def test_parse_engines_rejects_unknown_engine() -> None:
    with pytest.raises(ValueError, match="unknown"):
        worker_cli._parse_engines("native,imaginary")


def test_parse_engines_rejects_empty_value() -> None:
    with pytest.raises(ValueError, match="at least one"):
        worker_cli._parse_engines(" , ")


def test_engines_flag_builds_registry_from_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(worker_cli._ENGINE_FACTORIES, "candidate", lambda: FakeEngine())
    registry = worker_cli._build_engine_registry("native, candidate")
    assert set(registry.factories) == {"native", "candidate"}


def test_worker_publishes_available_engines_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(§17.5) the worker publishes `EngineRegistry.available()` through
    `publish_readiness`'s `available_engines`."""

    class UnreadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": False, "rootless": True, "runtime_kind": "podman"}

    published: list[dict] = []

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

        def claim_readiness_writer(self, **kwargs):
            return object()

        def publish_readiness(self, *a, **kwargs) -> None:
            published.append(kwargs)
            raise KeyboardInterrupt

        def publish_model_state(self, *a, **k) -> None:
            return None

    monkeypatch.setattr(worker_cli, "PdfSandbox", UnreadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(
        worker_cli, "_load_variant", lambda *a, **k: _fake_loaded_variant("fp8")
    )
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_cli,
        "RetentionSweeper",
        lambda **k: type("S", (), {"sweep": lambda self, now: None})(),
    )
    monkeypatch.setattr(worker_cli.time, "sleep", lambda seconds: None)

    assert (
        worker_cli.main(
            [
                "--job-db", str(tmp_path / "jobs.sqlite3"),
                "--artifact-root", str(tmp_path / "artifacts"),
                "--work-root", str(tmp_path / "work"),
                "--sandbox-image", "sha256:" + "a" * 64,
                "--model-bundle", str(tmp_path / "bundle"),
                "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                "--revision", "deadbeef",
            ]
        )
        == 0
    )

    assert published
    assert published[0]["available_engines"] == ("native",)


def test_switching_model_provider_refuses_when_initial_variant_engine_unavailable(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="not available"):
        worker_cli._SwitchingModelProvider(
            args=worker_cli._parser().parse_args(
                [
                    "--job-db", str(tmp_path / "jobs.sqlite3"),
                    "--artifact-root", str(tmp_path / "artifacts"),
                    "--work-root", str(tmp_path / "work"),
                    "--sandbox-image", "sha256:" + "a" * 64,
                    "--models-config", str(tmp_path / "models.json"),
                    "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                    "--revision", "deadbeef",
                ]
            ),
            policy={},
            jobs=object(),
            readiness_writer=object(),
            initial=_fake_loaded_variant("fp8"),
            engine_registry=worker_cli.EngineRegistry(factories={}),
        )


def test_switching_model_provider_refuses_switch_to_non_native_engine_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(§17.5) a variant naming a non-native engine is refused even when that
    engine IS available -- `_load_variant` only loads native variants."""

    def fake_load_variant(args, policy, *, selected_variant):
        return worker_cli.LoadedVariant(
            model=object(),
            docx_capable=True,
            identities={"component_lock_hash": "sha256:" + "a" * 64},
            selected_variant=worker_cli.SelectedVariant(
                variant_id="candidate-variant",
                precision="fp8",
                kv_cache="fp8",
                manifest_sha256=None,
                engine="candidate",
            ),
        )

    monkeypatch.setattr(worker_cli, "_load_variant", fake_load_variant)
    monkeypatch.setattr(
        worker_cli._SwitchingModelProvider, "_free_resident_model", lambda self: None
    )
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)

    registry = worker_cli.EngineRegistry(
        factories={
            "native": worker_cli.NativeEngine,
            "candidate": lambda: FakeEngine(
                capabilities=EngineCapabilities(
                    engine_id="candidate",
                    batches_pages=True,
                    max_batch_pages=8,
                    parity_status="proven",
                )
            ),
        }
    )
    provider = worker_cli._SwitchingModelProvider(
        args=worker_cli._parser().parse_args(
            [
                "--job-db", str(tmp_path / "jobs.sqlite3"),
                "--artifact-root", str(tmp_path / "artifacts"),
                "--work-root", str(tmp_path / "work"),
                "--sandbox-image", "sha256:" + "a" * 64,
                "--models-config", str(tmp_path / "models.json"),
                "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                "--revision", "deadbeef",
            ]
        ),
        policy={},
        jobs=object(),
        readiness_writer=object(),
        initial=_fake_loaded_variant("fp8"),
        engine_registry=registry,
    )

    with pytest.raises(ValueError, match="only 'native'"):
        provider.ensure_loaded("candidate-variant")


# --- T32: --variant auto, executor in the loop, sandbox_rootful -----------


def test_variant_auto_enqueues_worker_load_before_worker_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(design §4.2 "Štartovací auto-load") `--variant auto` must enqueue and
    run the startup `load` model command BEFORE `DiagnosticWorker` is ever
    constructed -- so the model_commands row (and its byte progress) exists
    from the first second, not only once the worker loop starts."""
    from unflatten.service.job_store import JobStore as RealJobStore

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "auto",
                "variants": [
                    {
                        "variant_id": "fp8",
                        "label": "fp8",
                        "precision": "fp8",
                        "kv_cache": "fp8",
                        "bundle": str(bundle_dir),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    order: list[str] = []
    original_enqueue = RealJobStore.enqueue_model_command

    def wrapped_enqueue(self, **kwargs):
        order.append("enqueued")
        return original_enqueue(self, **kwargs)

    class FakeWorker:
        def __init__(self, **kwargs) -> None:
            order.append("worker_constructed")

        def run_once(self) -> bool:
            raise KeyboardInterrupt

    monkeypatch.setattr(RealJobStore, "enqueue_model_command", wrapped_enqueue)
    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "DiagnosticWorker", FakeWorker)
    monkeypatch.setattr(worker_cli, "_load_variant", lambda *a, **k: _fake_loaded_variant("fp8"))
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_cli, "RetentionSweeper",
        lambda **k: type("S", (), {"sweep": lambda self, now: None})(),
    )
    monkeypatch.setattr(
        worker_cli, "_measure_own_device_facts",
        lambda device: {"free_vram_mib": 1_000_000.0, "total_vram_mib": 1_000_000.0,
                        "compute_capability": (9, 0)},
    )
    monkeypatch.setattr(worker_cli, "resolve_default_variant", lambda *a, **k: ("fp8", "auto"))

    assert worker_cli.main(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--models-config", str(config_path),
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    ) == 0

    assert order == ["enqueued", "worker_constructed"]


def test_explicit_variant_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit `--variant` must win over `default_variant: "auto"` --
    `resolve_default_variant` (the "auto" machinery) must never even run."""
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "auto",
                "variants": [
                    {
                        "variant_id": "fp8",
                        "label": "fp8",
                        "precision": "fp8",
                        "kv_cache": "fp8",
                        "bundle": str(bundle_dir),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

        def claim_readiness_writer(self, **kwargs):
            return object()

        def publish_readiness(self, *a, **k) -> None:
            return None

        def publish_model_state(self, *a, **k) -> None:
            return None

        def claim_next_model_command(self, **kwargs):
            return None

    class FakeWorker:
        def __init__(self, **kwargs) -> None:
            pass

        def run_once(self) -> bool:
            raise KeyboardInterrupt

    def forbidden_resolve(*a, **k):
        pytest.fail("resolve_default_variant must never run when --variant is explicit")

    published_variant = {}

    def fake_publish_model_state(jobs, writer, device, selected_variant, *, model):
        published_variant["model"] = model
        published_variant["id"] = (
            selected_variant.variant_id if selected_variant is not None else None
        )

    loaded = _fake_loaded_variant("fp8")

    def fake_load_variant(a, policy, *, selected_variant):
        return loaded

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "DiagnosticWorker", FakeWorker)
    monkeypatch.setattr(worker_cli, "resolve_default_variant", forbidden_resolve)
    monkeypatch.setattr(worker_cli, "_load_variant", fake_load_variant)
    monkeypatch.setattr(worker_cli, "_publish_model_state", fake_publish_model_state)
    monkeypatch.setattr(
        worker_cli, "RetentionSweeper",
        lambda **k: type("S", (), {"sweep": lambda self, now: None})(),
    )

    assert worker_cli.main(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--models-config", str(config_path),
            "--variant", "fp8",
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    ) == 0

    assert published_variant["id"] == "fp8"
    assert published_variant["model"] is loaded.model


def test_nothing_fits_systemexit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--variant auto` with no fitting variant must `SystemExit` fail-closed
    -- the same posture as booting without a model today."""
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "auto",
                "variants": [
                    {
                        "variant_id": "fp8",
                        "label": "fp8",
                        "precision": "fp8",
                        "kv_cache": "fp8",
                        "bundle": str(tmp_path / "bundle"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self):
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "_measure_own_device_facts", lambda *a: None)
    monkeypatch.setattr(worker_cli, "_resolve_auto_variant", lambda *a, **k: None)

    with pytest.raises(SystemExit, match="no configured variant fits"):
        worker_cli.main(
            [
                "--job-db", str(tmp_path / "jobs.sqlite3"),
                "--artifact-root", str(tmp_path / "artifacts"),
                "--work-root", str(tmp_path / "work"),
                "--sandbox-image", "sha256:" + "a" * 64,
                "--models-config", str(config_path),
                "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                "--revision", "deadbeef",
            ]
        )


def test_snapshot_download_never_called_outside_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(design §4.2 "Sieť") only `ModelCommandExecutor`
    (`model_commands._snapshot_download`) may ever call `snapshot_download`;
    `model_variants._snapshot_download` -- the function the pre-T32
    `resolve_variant_bundle` path used -- must never be touched by
    `worker_cli`."""
    from unflatten.service import model_commands as mc
    from unflatten.service import model_variants as mv

    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "auto",
                "variants": [
                    {
                        "variant_id": "remote",
                        "label": "remote",
                        "precision": "fp8",
                        "kv_cache": "fp8",
                        "source": {
                            "kind": "hf",
                            "repo_id": "org/repo",
                            "revision": "a" * 40,
                            "bundle_manifest_sha256": "sha256:" + "c" * 64,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    class FakeWorker:
        def __init__(self, **kwargs) -> None:
            pass

        def run_once(self) -> bool:
            raise KeyboardInterrupt

    calls = {"executor_download": 0}

    def forbidden(**kwargs):
        pytest.fail("model_variants._snapshot_download must never be called by worker_cli")

    def allowed(**kwargs):
        calls["executor_download"] += 1
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(mv, "_snapshot_download", forbidden)
    monkeypatch.setattr(mc, "_snapshot_download", allowed)
    monkeypatch.setattr(mc, "verify_bundle", lambda *a, **k: None)
    monkeypatch.setattr(mc, "is_variant_downloaded", lambda variant, *, cache_dir: (False, None))
    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "DiagnosticWorker", FakeWorker)
    monkeypatch.setattr(
        worker_cli, "_load_variant", lambda *a, **k: _fake_loaded_variant("remote")
    )
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_cli, "RetentionSweeper",
        lambda **k: type("S", (), {"sweep": lambda self, now: None})(),
    )
    monkeypatch.setattr(
        worker_cli, "_measure_own_device_facts",
        lambda device: {"free_vram_mib": 1_000_000.0, "total_vram_mib": 1_000_000.0,
                        "compute_capability": (9, 0)},
    )
    monkeypatch.setattr(worker_cli, "resolve_default_variant", lambda *a, **k: ("remote", "auto"))

    assert worker_cli.main(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--models-config", str(config_path),
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    ) == 0

    assert calls["executor_download"] == 1


def test_hf_variant_without_snapshot_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_resolve_model_bundle_dir` must refuse fail-closed, never download,
    when an `hf` source variant is not already present locally."""
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "remote",
                "variants": [
                    {
                        "variant_id": "remote",
                        "label": "remote",
                        "precision": "fp8",
                        "kv_cache": "fp8",
                        "source": {
                            "kind": "hf",
                            "repo_id": "org/repo",
                            "revision": "a" * 40,
                            "bundle_manifest_sha256": "sha256:" + "c" * 64,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    args = worker_cli._parser().parse_args(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--models-config", str(config_path),
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    )
    monkeypatch.setattr(
        worker_cli, "is_variant_downloaded", lambda variant, *, cache_dir: (False, None)
    )

    with pytest.raises(worker_cli.ModelsConfigInvalid, match="not downloaded locally"):
        worker_cli._resolve_model_bundle_dir(args)


@pytest.mark.parametrize(
    "variant",
    [
        {"variant_id": "not-yet", "label": "FP8", "precision": "fp8", "kv_cache": "fp8",
         "availability": "unpublished"},
        {"variant_id": "not-yet", "label": "Unflatten W MoE", "availability": "planned"},
    ],
)
def test_resolve_model_bundle_dir_non_published_variant_fails_closed(
    tmp_path: Path, variant: dict[str, str]
) -> None:
    """An explicit `--variant` naming an unpublished/planned catalogue entry
    is refused with a named reason -- it has no bundle or source to load."""
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "local",
                "variants": [
                    {"variant_id": "local", "label": "local", "precision": "bf16",
                     "kv_cache": "bf16", "bundle": str(tmp_path / "bundle")},
                    variant,
                ],
            }
        ),
        encoding="utf-8",
    )
    args = worker_cli._parser().parse_args(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--models-config", str(config_path),
            "--variant", "not-yet",
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    )

    with pytest.raises(worker_cli.ModelsConfigInvalid, match="not published"):
        worker_cli._resolve_model_bundle_dir(args)


def test_requeue_stale_on_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`main()` must requeue stale `model_commands` rows before claiming
    anything, on every start (design §4.2 "Reštart workera uprostred")."""

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

    calls = {}

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            calls.update(kwargs)
            return 0

    def fake_verify_bundle(*a, **k):
        raise SystemExit("stop test here -- requeue_stale_model_commands already captured")

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "verify_bundle", fake_verify_bundle)

    with pytest.raises(SystemExit):
        worker_cli.main(
            [
                "--job-db", str(tmp_path / "jobs.sqlite3"),
                "--artifact-root", str(tmp_path / "artifacts"),
                "--work-root", str(tmp_path / "work"),
                "--sandbox-image", "sha256:" + "a" * 64,
                "--model-bundle", str(tmp_path / "bundle"),
                "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                "--revision", "deadbeef",
            ]
        )

    policy = worker_cli.load_runtime_policy(worker_cli.DEFAULT_RUNTIME_POLICY_PATH)
    assert calls["stale_after"] == 2 * policy["heartbeat_interval_seconds"]


def test_executor_runs_before_worker_run_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the main loop, `ModelCommandExecutor.run_once()` must run before
    `worker.run_once()` (design §4.2) so a queued switch takes effect for the
    *next* job claim, not the one already picked up."""
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "fp8",
                "variants": [
                    {
                        "variant_id": "fp8",
                        "label": "fp8",
                        "precision": "fp8",
                        "kv_cache": "fp8",
                        "bundle": str(bundle_dir),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

        def claim_readiness_writer(self, **kwargs):
            return object()

        def publish_readiness(self, *a, **k) -> None:
            return None

        def publish_model_state(self, *a, **k) -> None:
            return None

    order: list[str] = []

    class FakeExecutor:
        def __init__(self, **kwargs) -> None:
            pass

        def run_once(self) -> bool:
            order.append("executor")
            return False

    class FakeWorker:
        def __init__(self, **kwargs) -> None:
            pass

        def run_once(self) -> bool:
            order.append("worker")
            raise KeyboardInterrupt

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "ModelCommandExecutor", FakeExecutor)
    monkeypatch.setattr(worker_cli, "DiagnosticWorker", FakeWorker)
    monkeypatch.setattr(worker_cli, "_load_variant", lambda *a, **k: _fake_loaded_variant("fp8"))
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_cli, "RetentionSweeper",
        lambda **k: type("S", (), {"sweep": lambda self, now: None})(),
    )

    assert worker_cli.main(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--models-config", str(config_path),
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    ) == 0

    assert order == ["executor", "worker"]


def test_publish_readiness_sandbox_rootful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`publish_readiness` must derive `sandbox_rootful` from
    `PdfSandbox.readiness()` (`rootless is False and runtime_kind ==
    'docker'`, design §4.1/§4.2)."""

    class UnreadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": False, "rootless": False, "runtime_kind": "docker"}

    published: list[dict] = []

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

        def claim_readiness_writer(self, **kwargs):
            return object()

        def publish_readiness(self, *a, **kwargs) -> None:
            published.append(kwargs)
            raise KeyboardInterrupt

        def publish_model_state(self, *a, **k) -> None:
            return None

    monkeypatch.setattr(worker_cli, "PdfSandbox", UnreadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "_load_variant", lambda *a, **k: _fake_loaded_variant("fp8"))
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_cli, "RetentionSweeper",
        lambda **k: type("S", (), {"sweep": lambda self, now: None})(),
    )
    monkeypatch.setattr(worker_cli.time, "sleep", lambda seconds: None)

    assert worker_cli.main(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--model-bundle", str(tmp_path / "bundle"),
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    ) == 0

    assert published
    assert published[0]["sandbox_rootful"] is True


def test_auto_considers_only_available_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    """(item A.6) `--variant auto` must resolve only among variants whose
    engine is available -- a variant naming an unavailable engine (here
    `candidate`, `parity_status="unproven"`) must never be a candidate even if it
    would otherwise be preferred."""
    config = {
        "schema_version": "1.0",
        "default_variant": "auto",
        "variants": [
            {
                "variant_id": "candidate-variant", "label": "v", "precision": "fp8",
                "kv_cache": "fp8", "engine": "candidate", "bundle": "/x",
            },
            {
                "variant_id": "native-variant", "label": "n", "precision": "int4",
                "kv_cache": "bf16", "engine": "native", "bundle": "/y",
            },
        ],
    }
    registry = worker_cli.EngineRegistry(
        factories={
            "native": FakeEngine,
            "candidate": lambda: FakeEngine(
                capabilities=EngineCapabilities(
                    engine_id="candidate", batches_pages=False, max_batch_pages=1,
                    parity_status="unproven",
                )
            ),
        }
    )

    class FakeJobs:
        def get_setting(self, key: str) -> str | None:
            return None

    monkeypatch.setattr(
        worker_cli, "_measure_own_device_facts",
        lambda device: {"free_vram_mib": 1_000_000.0, "total_vram_mib": 1_000_000.0,
                        "compute_capability": (9, 0)},
    )

    args = worker_cli._parser().parse_args(
        [
            "--job-db", "jobs.sqlite3",
            "--artifact-root", "artifacts",
            "--work-root", "work",
            "--sandbox-image", "sha256:" + "a" * 64,
            "--models-config", "models.json",
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
        ]
    )

    resolved = worker_cli._resolve_auto_variant(args, config, registry, FakeJobs())

    assert resolved == "native-variant"


_MINIMAL_WORKER_ARGV = [
    "--job-db", "jobs.sqlite3",
    "--artifact-root", "artifacts",
    "--work-root", "work",
    "--sandbox-image", "sha256:" + "a" * 64,
    "--model-bundle", "bundle",
    "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
    "--revision", "deadbeef",
]


def test_worker_cli_kv_cache_mode_defaults_to_static_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Owner decision 2026-09-29 (`docs/runs/vc-eviction-prep-2026-09-28.md`
    `bypass_static_kv`): the service decodes on a preallocated static KV
    cache unless the operator says otherwise; since the owner decision later
    that day (CUDA graphs, `docs/runs/cuda-graphs-decode-2026-09-29.md`)
    the q=1 step also replays piecewise CUDA graphs."""
    monkeypatch.delenv("UNFLATTEN_KV_CACHE_MODE", raising=False)
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.kv_cache_mode == "static_graph"


def test_worker_cli_kv_cache_mode_empty_environment_is_static_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # docker compose's env_file exports a present-but-empty variable.
    monkeypatch.setenv("UNFLATTEN_KV_CACHE_MODE", "")
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.kv_cache_mode == "static_graph"


def test_worker_cli_kv_cache_mode_environment_overrides_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNFLATTEN_KV_CACHE_MODE", "bf16_dynamic")
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.kv_cache_mode == "bf16_dynamic"


def test_worker_cli_kv_cache_mode_flag_overrides_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNFLATTEN_KV_CACHE_MODE", "static")
    args = worker_cli._parser().parse_args(
        [*_MINIMAL_WORKER_ARGV, "--kv-cache-mode", "bf16_dynamic"]
    )
    assert args.kv_cache_mode == "bf16_dynamic"


def test_worker_cli_rejects_unknown_kv_cache_mode_flag() -> None:
    with pytest.raises(SystemExit):
        worker_cli._parser().parse_args([*_MINIMAL_WORKER_ARGV, "--kv-cache-mode", "paged"])


def test_worker_cli_invalid_kv_cache_mode_environment_refused_before_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """argparse never checks a default against `choices`, so a typo in the
    environment variable must be refused explicitly -- before the sandbox
    probe or any model load, and naming the variable and the valid values."""
    monkeypatch.setenv("UNFLATTEN_KV_CACHE_MODE", "statik")
    monkeypatch.setattr(
        worker_cli,
        "PdfSandbox",
        lambda **kwargs: pytest.fail("sandbox must not be built with an invalid kv cache mode"),
    )
    with pytest.raises(ValueError, match="UNFLATTEN_KV_CACHE_MODE") as excinfo:
        worker_cli.main(
            [
                "--job-db", str(tmp_path / "jobs.sqlite3"),
                "--artifact-root", str(tmp_path / "artifacts"),
                "--work-root", str(tmp_path / "work"),
                "--sandbox-image", "sha256:" + "a" * 64,
                "--model-bundle", str(tmp_path / "bundle"),
                "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                "--revision", "deadbeef",
            ]
        )
    message = str(excinfo.value)
    assert "'statik'" in message
    assert "bf16_dynamic" in message and "static" in message


def _capture_load_candidate_runtime_kwargs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_argv: tuple[str, ...] = (),
    extra_identities: dict | None = None,
    decode_loop_guard: str = "v2",
    runtime_speculator: str | None = None,
    decode_prefill_chunk_tokens: int | None = None,
    seen: dict | None = None,
    models: list | None = None,
) -> dict:
    # `seen` lets a caller keep the load recorder when the call raises.
    seen = {} if seen is None else seen

    class _FakeCandidateRuntime:
        def __init__(self, kv_cache_mode: str, speculator: str) -> None:
            self.kv_cache_mode = kv_cache_mode
            self.speculator = speculator

        def kv_cache_effective(self) -> str:
            return self.kv_cache_mode

    def fake_load_candidate_runtime(**kwargs):
        seen.update(kwargs)
        return _FakeCandidateRuntime(
            kwargs["kv_cache_mode"], runtime_speculator or kwargs["speculator"]
        )

    monkeypatch.setattr(
        worker_cli,
        "verify_bundle",
        lambda bundle_dir, **kwargs: {
            "identities": {
                "tokenizer_artifact_set_hash": "sha256:" + "1" * 64,
                "checkpoint_sha256": "sha256:" + "2" * 64,
                "component_lock_hash": "sha256:" + "3" * 64,
                "loop_guard_v2_caps_sha256": "sha256:" + "4" * 64,
                **(extra_identities or {}),
            }
        },
    )
    monkeypatch.setattr(worker_cli, "bind_bundle_loop_guard_caps", lambda bundle_dir: None)
    monkeypatch.setattr(
        worker_cli,
        "_load_decode_policy_block",
        lambda bundle_dir: {
            "decode": {
                "loop_guard": decode_loop_guard,
                "max_steps": 4608,
                "typed_decode": True,
                "region_decode": True,
                **(
                    {"prefill_chunk_tokens": decode_prefill_chunk_tokens}
                    if decode_prefill_chunk_tokens is not None
                    else {}
                ),
            },
            "selection_policy_hash": "sha256:" + "5" * 64,
        },
    )
    monkeypatch.setattr(worker_cli, "load_candidate_runtime", fake_load_candidate_runtime)
    monkeypatch.setattr(worker_cli, "DiagnosticModelRuntime", lambda candidate: candidate)
    monkeypatch.setattr(worker_cli, "diagnostic_docx_capability", lambda model: True)
    monkeypatch.setattr(worker_cli, "manifest_sha256", lambda bundle_dir: "sha256:" + "6" * 64)
    args = worker_cli._parser().parse_args(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--model-bundle", str(tmp_path / "bundle"),
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
            *extra_argv,
        ]
    )
    loaded = worker_cli._load_variant(
        args, {"decode_steps_hard_ceiling": 8192}, selected_variant=None
    )
    assert loaded.model.kv_cache_mode == seen["kv_cache_mode"]
    if models is not None:
        models.append(loaded.model)
    return seen


def test_load_variant_passes_static_graph_kv_cache_mode_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNFLATTEN_KV_CACHE_MODE", raising=False)
    seen = _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch)
    assert seen["kv_cache_mode"] == "static_graph"


def test_hf_snapshot_checkpoint_link_resolves_to_verified_blob_before_safe_load(
    tmp_path,
    monkeypatch,
):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    blob = tmp_path / "verified-blob"
    blob.write_bytes(b"weights")
    (snapshot / "checkpoint.weights.pt").symlink_to(blob)
    variant = worker_cli.SelectedVariant("hf-model", "bf16", "bf16", "sha256:" + "6" * 64)
    monkeypatch.setattr(
        worker_cli, "_resolve_model_bundle_dir", lambda *a, **k: (snapshot, variant)
    )
    seen = _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch)
    assert seen["checkpoint_path"] == blob.resolve()
    assert seen["pin"].checkpoint_sha256 == "sha256:" + "2" * 64


def test_load_variant_passes_overridden_kv_cache_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UNFLATTEN_KV_CACHE_MODE", "bf16_dynamic")
    seen = _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch)
    assert seen["kv_cache_mode"] == "bf16_dynamic"


def test_load_variant_loads_a_dense_bundle_without_a_sparse_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch)
    assert "sparse_model_dir" not in seen


def test_load_variant_passes_the_sparse_model_of_a_moe_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_load_candidate_runtime_kwargs(
        tmp_path, monkeypatch, extra_identities={"sparse_model": {"source_step": 98000}}
    )
    assert seen["sparse_model_dir"] == tmp_path / "bundle" / "sparse_model"


def test_load_variant_logs_kv_cache_effective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("UNFLATTEN_KV_CACHE_MODE", raising=False)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch)
    assert "kv_cache_effective=static" in caplog.text


def test_resolve_quantization_auto_reserves_static_kv_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--precision auto` must cost the static KV reserve the same way
    `GET /v1/models`'s `fits` does, or the two disagree on which tier fits."""
    import torch

    seen: list[float] = []

    def fake_resolve(**kwargs):
        seen.append(kwargs["extra_reserve_mib"])
        return QuantizationSpec(decoder_precision="int4", kv_cache_dtype="fp8")

    monkeypatch.setattr(worker_cli, "resolve_auto_quantization", fake_resolve)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8 << 30, 12 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    for mode in ("static", "bf16_dynamic"):
        args = worker_cli._parser().parse_args(
            [*_MINIMAL_WORKER_ARGV, "--precision", "auto", "--kv-cache-mode", mode]
        )
        worker_cli._resolve_quantization(args, None)
    assert seen == [648.0, 0.0]


# --- fp8 shared input quantization (owner speed item 5, 2026-09-29) -------


def test_worker_cli_fp8_shared_input_quant_defaults_to_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner decisions 2026-09-29/30: sharing is on by default for an fp8
    decoder (bit-identical, docs/runs/fp8-qkv-fusion-2026-09-29.md); "unset"
    (None) means that default, distinct from an explicit request."""
    monkeypatch.delenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", raising=False)
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.fp8_shared_input_quant is None


def test_worker_cli_fp8_shared_input_quant_empty_environment_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # docker compose's env_file exports a present-but-empty variable.
    monkeypatch.setenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", "")
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.fp8_shared_input_quant is None


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "FALSE"])
def test_worker_cli_fp8_shared_input_quant_false_environment_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", value)
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.fp8_shared_input_quant is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "True"])
def test_worker_cli_fp8_shared_input_quant_true_environment_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", value)
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.fp8_shared_input_quant is True


def test_worker_cli_fp8_shared_input_quant_flags_override_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", "1")
    args = worker_cli._parser().parse_args(
        [*_MINIMAL_WORKER_ARGV, "--no-fp8-shared-input-quant"]
    )
    assert args.fp8_shared_input_quant is False
    monkeypatch.setenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", "0")
    args = worker_cli._parser().parse_args([*_MINIMAL_WORKER_ARGV, "--fp8-shared-input-quant"])
    assert args.fp8_shared_input_quant is True


def _main_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--job-db", str(tmp_path / "jobs.sqlite3"),
        "--artifact-root", str(tmp_path / "artifacts"),
        "--work-root", str(tmp_path / "work"),
        "--sandbox-image", "sha256:" + "a" * 64,
        "--model-bundle", str(tmp_path / "bundle"),
        "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
        "--revision", "deadbeef",
        *extra,
    ]


def test_worker_cli_invalid_fp8_shared_input_quant_environment_refused_before_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", "maybe")
    monkeypatch.setattr(
        worker_cli, "PdfSandbox", lambda **kwargs: pytest.fail("sandbox must not be built")
    )
    with pytest.raises(ValueError, match="UNFLATTEN_FP8_SHARED_INPUT_QUANT") as excinfo:
        worker_cli.main(_main_argv(tmp_path))
    assert "'maybe'" in str(excinfo.value)


@pytest.mark.parametrize("precision", ["bf16", "int8", "int4"])
def test_worker_cli_fp8_shared_input_quant_refused_for_explicit_non_fp8_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precision: str
) -> None:
    """An explicit non-fp8 `--precision` plus the flag is an operator error:
    refused at startup, before the sandbox or any load, not silently
    ignored."""
    monkeypatch.delenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", raising=False)
    monkeypatch.setattr(
        worker_cli, "PdfSandbox", lambda **kwargs: pytest.fail("sandbox must not be built")
    )
    with pytest.raises(ValueError, match="fp8") as excinfo:
        worker_cli.main(
            _main_argv(tmp_path, "--precision", precision, "--fp8-shared-input-quant")
        )
    assert precision in str(excinfo.value)


def test_load_variant_shares_fp8_input_quant_by_default_for_an_fp8_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", raising=False)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        seen = _capture_load_candidate_runtime_kwargs(
            tmp_path, monkeypatch, ("--precision", "fp8")
        )
    assert seen["fp8_shared_input_quant"] is True
    assert "fp8_shared_input_quant=True" in caplog.text
    assert "fp8_shared_input_quant_requested=False" in caplog.text


def test_load_variant_explicit_off_disables_sharing_for_an_fp8_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", raising=False)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        seen = _capture_load_candidate_runtime_kwargs(
            tmp_path, monkeypatch, ("--precision", "fp8", "--no-fp8-shared-input-quant")
        )
    assert seen["fp8_shared_input_quant"] is False
    assert "fp8_shared_input_quant=False" in caplog.text


def test_load_variant_default_with_a_bf16_decoder_loads_unshared_without_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The on-by-default must never refuse a non-fp8 decoder -- only an
    explicit --fp8-shared-input-quant does."""
    monkeypatch.delenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", raising=False)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        seen = _capture_load_candidate_runtime_kwargs(
            tmp_path, monkeypatch, ("--precision", "bf16")
        )
    assert seen["fp8_shared_input_quant"] is False
    assert "fp8_shared_input_quant=False" in caplog.text


def test_load_variant_passes_fp8_shared_input_quant_for_an_fp8_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", raising=False)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        seen = _capture_load_candidate_runtime_kwargs(
            tmp_path, monkeypatch, ("--precision", "fp8", "--fp8-shared-input-quant")
        )
    assert seen["fp8_shared_input_quant"] is True
    assert "fp8_shared_input_quant=True" in caplog.text
    assert "fp8_shared_input_quant_requested=True" in caplog.text


def test_load_variant_resolved_non_fp8_variant_loads_unshared_and_logs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A variant resolved at load time (models-config switch, `auto`) that is
    not fp8 must still load -- a switch has already freed the resident
    model, so refusing here would leave the worker with none -- but without
    sharing, and the log line says requested vs effective."""
    monkeypatch.delenv("UNFLATTEN_FP8_SHARED_INPUT_QUANT", raising=False)
    monkeypatch.setattr(
        worker_cli,
        "_resolve_quantization",
        lambda args, selected_variant: QuantizationSpec(decoder_precision="int8"),
    )
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        seen = _capture_load_candidate_runtime_kwargs(
            tmp_path, monkeypatch, ("--fp8-shared-input-quant",)
        )
    assert seen["fp8_shared_input_quant"] is False
    assert "fp8_shared_input_quant=False" in caplog.text
    assert "fp8_shared_input_quant_requested=True" in caplog.text


def _reader_cli_argv(tmp_path: Path, weights: Path) -> list[str]:
    return [
        "--job-db", str(tmp_path / "jobs.sqlite3"),
        "--artifact-root", str(tmp_path / "artifacts"),
        "--work-root", str(tmp_path / "work"),
        "--sandbox-image", "sha256:" + "a" * 64,
        "--model-bundle", str(tmp_path / "bundle"),
        "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
        "--revision", "deadbeef",
        "--table-reader-weights", str(weights),
    ]


def test_worker_cli_refuses_proposed_table_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_cli.trr, "POLICY_STATUS", "PROPOSED")
    weights = tmp_path / "final.pt"
    weights.write_bytes(b"w")
    with pytest.raises(ValueError) as caught:
        worker_cli.main(_reader_cli_argv(tmp_path, weights))
    assert str(caught.value) == (
        "table-reader-replace.v0 is PROPOSED; ratify before enabling in the service"
    )


def test_worker_cli_ratified_table_reader_with_weights_passes_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _PastTheGate(Exception):
        pass

    def _stop(_engines: object) -> None:
        raise _PastTheGate

    monkeypatch.setattr(worker_cli.trr, "POLICY_STATUS", "RATIFIED")
    monkeypatch.setattr(worker_cli, "_build_engine_registry", _stop)
    weights = tmp_path / "final.pt"
    weights.write_bytes(b"w")
    with pytest.raises(_PastTheGate):
        worker_cli.main(_reader_cli_argv(tmp_path, weights))


def test_worker_cli_table_reader_weights_missing_file_fails_at_startup(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="table-reader-weights.*not an existing file"):
        worker_cli.main(_reader_cli_argv(tmp_path, tmp_path / "missing.pt"))


def _expert_cli_argv(tmp_path: Path, expert: Path, *, reader: bool = True) -> list[str]:
    reader_weights = tmp_path / "final.pt"
    reader_weights.write_bytes(b"w")
    argv = _reader_cli_argv(tmp_path, reader_weights)
    if not reader:
        del argv[-2:]  # --table-reader-weights FILE
    return [*argv, "--layout-expert-weights", str(expert)]


def test_worker_cli_refuses_expert_weights_with_another_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        worker_cli, "_build_engine_registry", lambda _e: pytest.fail("refuse before any load")
    )
    expert = tmp_path / "ema.pt"
    expert.write_bytes(b"not the pinned weights")
    with pytest.raises(ValueError, match="sha256") as caught:
        worker_cli.main(_expert_cli_argv(tmp_path, expert))
    assert "fe0ae1d2b7357226de8a4391093767d34e09e02658645dd03e4d902ddff9abd6" in str(caught.value)


# The test above (`..._refuses_expert_weights_without_reader_weights`, a `main()` argument check) is
# replaced by `test_expert_without_reader_is_refused_for_a_bundle_without_a_compressor` at the end
# of this file: with a compressor bundle the expert needs no table reader, so the refusal moved
# from argument parsing to bundle load (VC-1 natively on, DEC-095 addendum A).


def test_worker_cli_refuses_missing_expert_weights_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="layout-expert-weights.*not an existing file"):
        worker_cli.main(_expert_cli_argv(tmp_path, tmp_path / "missing.pt"))


def test_worker_cli_refuses_proposed_layout_expert_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_cli.lem, "POLICY_STATUS", "PROPOSED")
    expert = tmp_path / "ema.pt"
    expert.write_bytes(b"w")
    with pytest.raises(ValueError, match="layout-expert-merge.v0 is PROPOSED"):
        worker_cli.main(_expert_cli_argv(tmp_path, expert))


def test_worker_cli_expert_weights_with_the_pinned_sha_pass_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _PastTheGate(Exception):
        pass

    def _stop(_engines: object) -> None:
        raise _PastTheGate

    monkeypatch.setattr(worker_cli, "verify_weights", lambda _path: "ok")
    monkeypatch.setattr(worker_cli, "_build_engine_registry", _stop)
    expert = tmp_path / "ema.pt"
    expert.write_bytes(b"w")
    with pytest.raises(_PastTheGate):
        worker_cli.main(_expert_cli_argv(tmp_path, expert))


# --- DEC-096 / RFC005-ERRATA-019: --speculator (default off) ---------------


def _main_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--job-db", str(tmp_path / "jobs.sqlite3"),
        "--artifact-root", str(tmp_path / "artifacts"),
        "--work-root", str(tmp_path / "work"),
        "--sandbox-image", "sha256:" + "a" * 64,
        "--model-bundle", str(tmp_path / "bundle"),
        "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
        "--revision", "deadbeef",
        *extra,
    ]


def test_parser_speculator_without_environment_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNFLATTEN_SPECULATOR", raising=False)
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).speculator is None


def test_parser_speculator_empty_environment_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNFLATTEN_SPECULATOR", "")
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).speculator is None


def test_parser_speculator_flag_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNFLATTEN_SPECULATOR", "ngram")
    args = worker_cli._parser().parse_args([*_MINIMAL_WORKER_ARGV, "--speculator", "off"])
    assert args.speculator == "off"


class _Stop(Exception):
    """Raised by the sandbox recorder once `main` got past every refusal."""


def _record_sandbox_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def _recorder(**kwargs):
        calls.append(kwargs)
        raise _Stop

    monkeypatch.setattr(worker_cli, "PdfSandbox", _recorder)
    return calls


def test_main_accepts_speculator_with_the_default_loop_guard_v3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNFLATTEN_LOOP_GUARD", raising=False)
    monkeypatch.delenv("UNFLATTEN_KV_CACHE_MODE", raising=False)
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(_Stop):
        worker_cli.main(
            _main_argv(tmp_path, "--speculator", "ngram", "--kv-cache-mode", "static_graph")
        )
    assert len(calls) == 1  # the recorder does see the sandbox being built


def test_main_refuses_speculator_with_non_static_graph_cache_before_any_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNFLATTEN_LOOP_GUARD", raising=False)
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(ValueError, match="static_graph"):
        worker_cli.main(
            _main_argv(tmp_path, "--speculator", "ngram", "--kv-cache-mode", "static")
        )
    assert calls == []


def test_main_refuses_unknown_speculator_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UNFLATTEN_SPECULATOR", "dflash")
    monkeypatch.setattr(
        worker_cli, "PdfSandbox", lambda **kw: pytest.fail("no sandbox with a bad speculator")
    )
    with pytest.raises(ValueError, match="UNFLATTEN_SPECULATOR") as excinfo:
        worker_cli.main(_main_argv(tmp_path))
    assert "'dflash'" in str(excinfo.value)


def test_load_variant_passes_speculator_off_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNFLATTEN_SPECULATOR", raising=False)
    seen = _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch)
    assert seen["speculator"] == "off"


def test_load_variant_passes_speculator_ngram_to_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_load_candidate_runtime_kwargs(
        tmp_path, monkeypatch, ("--speculator", "ngram", "--loop-guard", "v2")
    )
    assert seen["speculator"] == "ngram"


def test_load_variant_logs_the_runtimes_speculator_not_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The load log reports the state the runtime really has."""
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        _capture_load_candidate_runtime_kwargs(
            tmp_path,
            monkeypatch,
            ("--speculator", "ngram", "--loop-guard", "v2"),
            runtime_speculator="off",
        )
    assert "speculator=off" in caplog.text
    assert "speculator=ngram" not in caplog.text


def test_load_variant_refuses_speculator_with_bundle_loop_guard_v1_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--loop-guard bundle` is only known once the bundle's decode block is
    read; the refusal still precedes `load_candidate_runtime` (the model)."""
    seen: dict = {}
    with pytest.raises(ValueError, match="v1"):
        _capture_load_candidate_runtime_kwargs(
            tmp_path,
            monkeypatch,
            ("--speculator", "ngram", "--loop-guard", "bundle"),
            decode_loop_guard="v1",
            seen=seen,
        )
    assert seen == {}  # the helper's load recorder never ran


def test_load_variant_refuses_speculator_with_chunked_prefill_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    with pytest.raises(ValueError, match="static_graph"):
        _capture_load_candidate_runtime_kwargs(
            tmp_path,
            monkeypatch,
            ("--speculator", "ngram", "--loop-guard", "v2"),
            decode_prefill_chunk_tokens=1024,
            seen=seen,
        )
    assert seen == {}  # the helper's load recorder never ran


def test_load_variant_passes_speculator_ngram_with_loop_guard_v3_to_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNFLATTEN_LOOP_GUARD", raising=False)
    monkeypatch.delenv("UNFLATTEN_LOOP_GUARD_V3_ARM", raising=False)
    seen = _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch, ("--speculator", "ngram"))
    assert seen["speculator"] == "ngram"
    assert seen["decode_policy"].loop_guard == "v3"
    assert seen["decode_policy"].loop_guard_v3_arm == "r2"


# --- VC-1 natively on (DEC-095 addendum A) + owner 21. 12.: the layout expert is native too -----

_COMPRESSOR_BLOCK = {
    "weights_sha256": "c" * 64,
    "layout_checkpoint_sha256": layout_expert.EXPECTED_WEIGHTS_SHA256,
}
_EXPERT_BLOCK = {"weights_sha256": layout_expert.EXPECTED_WEIGHTS_SHA256}


class _CompressedRuntime:
    """What `load_candidate_runtime` returns for a compressor bundle."""

    kv_cache_mode = "static_graph"
    speculator = "off"
    visual_compressor_identity = types.SimpleNamespace(weights_sha256="c" * 64)

    def kv_cache_effective(self) -> str:
        return self.kv_cache_mode


def _compressor_identities(**over) -> dict:
    return {
        "visual_compressor": dict(_COMPRESSOR_BLOCK),
        "layout_expert": dict(_EXPERT_BLOCK),
        **over,
    }


def _capture_compressor_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_argv: tuple[str, ...] = (),
    identities: dict | None = None,
    runtime=None,
    seen: dict | None = None,
    model_cls=None,
    deepstack_argv: tuple[str, ...] = ("--deepstack",),
) -> dict:
    """`_load_variant` of a bundle that names a compressor; `seen` collects what was loaded."""
    seen = {} if seen is None else seen
    monkeypatch.delenv("UNFLATTEN_KV_CACHE_MODE", raising=False)
    monkeypatch.setattr(
        worker_cli, "load_candidate_runtime",
        lambda **kw: seen.update(kw) or (runtime or _CompressedRuntime()),
    )
    monkeypatch.setattr(
        worker_cli, "verify_bundle",
        lambda bundle_dir, **kw: {
            "identities": {
                "tokenizer_artifact_set_hash": "sha256:" + "1" * 64,
                "checkpoint_sha256": "sha256:" + "2" * 64,
                "component_lock_hash": "sha256:" + "3" * 64,
                "loop_guard_v2_caps_sha256": "sha256:" + "4" * 64,
                "visual_feature_tap": "pooler_output+deepstack:5,11,17",
                "sparse_model": {"source_step": 98000},
                **(identities if identities is not None else _compressor_identities()),
            }
        },
    )
    monkeypatch.setattr(worker_cli, "bind_bundle_loop_guard_caps", lambda bundle_dir: None)
    monkeypatch.setattr(
        worker_cli, "_load_decode_policy_block",
        lambda bundle_dir: {
            "decode": {
                "loop_guard": "v2", "max_steps": 4608, "typed_decode": True, "region_decode": True,
            },
            "selection_policy_hash": "sha256:" + "5" * 64,
        },
    )
    monkeypatch.setattr(
        worker_cli, "DiagnosticModelRuntime",
        model_cls or (lambda candidate: types.SimpleNamespace()),
    )
    monkeypatch.setattr(worker_cli, "diagnostic_docx_capability", lambda model: True)
    monkeypatch.setattr(worker_cli, "manifest_sha256", lambda bundle_dir: "sha256:" + "6" * 64)
    args = worker_cli._parser().parse_args(
        [
            "--job-db", str(tmp_path / "jobs.sqlite3"),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--work-root", str(tmp_path / "work"),
            "--sandbox-image", "sha256:" + "a" * 64,
            "--model-bundle", str(tmp_path / "bundle"),
            "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
            "--revision", "deadbeef",
            *deepstack_argv,
            *extra_argv,
        ]
    )
    seen["_loaded"] = worker_cli._load_variant(
        args, {"decode_steps_hard_ceiling": 8192}, selected_variant=None
    )
    return seen


def test_load_variant_passes_the_bundles_compressor_and_remembers_its_expert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_compressor_load(tmp_path, monkeypatch)
    assert seen["visual_compressor"] == (
        tmp_path / "bundle" / "visual_compressor",
        _COMPRESSOR_BLOCK,
    )
    loaded = seen["_loaded"]
    assert loaded.model.layout_expert_weights == (
        tmp_path / "bundle" / "layout_expert" / "layout_expert.weights.pt"
    )


def test_load_variant_passes_no_compressor_for_a_bundle_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch)
    assert "visual_compressor" not in seen


def test_compressor_bundle_with_expert_weights_flag_is_refused_before_the_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One rule: a bundle with a compressor brings its own expert; the flag is never accepted
    next to it, whichever file it names."""
    expert = tmp_path / "other.pt"
    expert.write_bytes(b"w")
    seen: dict = {}
    with pytest.raises(ValueError, match="carries its own layout expert"):
        _capture_compressor_load(
            tmp_path, monkeypatch, ("--layout-expert-weights", str(expert)), seen=seen
        )
    assert seen == {}  # `load_candidate_runtime` was never called


def test_compressor_bundle_with_another_layout_sha_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = _compressor_identities(
        visual_compressor={**_COMPRESSOR_BLOCK, "layout_checkpoint_sha256": "f" * 64}
    )
    with pytest.raises(worker_cli.ModelBundleInvalid, match="layout"):
        _capture_compressor_load(tmp_path, monkeypatch, identities=bad)


def test_expert_without_reader_is_refused_for_a_bundle_without_a_compressor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expert = tmp_path / "ema.pt"
    expert.write_bytes(b"w")
    with pytest.raises(ValueError, match="needs --table-reader-weights"):
        _capture_load_candidate_runtime_kwargs(
            tmp_path, monkeypatch, ("--layout-expert-weights", str(expert))
        )


def test_expert_with_reader_is_accepted_for_a_bundle_without_a_compressor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expert = tmp_path / "ema.pt"
    expert.write_bytes(b"w")
    reader = tmp_path / "final.pt"
    reader.write_bytes(b"w")
    _capture_load_candidate_runtime_kwargs(
        tmp_path, monkeypatch,
        ("--layout-expert-weights", str(expert), "--table-reader-weights", str(reader)),
    )


def test_compressor_bundle_needs_no_reader_and_no_expert_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture_compressor_load(tmp_path, monkeypatch)  # no flags at all: the bundle carries it


def test_compressor_bundle_with_a_reader_refuses_a_proposed_merge_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_cli.lem, "POLICY_STATUS", "PROPOSED")
    reader = tmp_path / "final.pt"
    reader.write_bytes(b"w")
    with pytest.raises(ValueError, match="layout-expert-merge.v0 is PROPOSED"):
        _capture_compressor_load(
            tmp_path, monkeypatch, ("--table-reader-weights", str(reader))
        )


def test_load_variant_logs_the_compressor_as_twelve_hex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        _capture_compressor_load(tmp_path, monkeypatch)
    assert "visual_compressor=" + "c" * 12 + "\n" in caplog.text


def test_load_variant_logs_no_compressor_for_a_plain_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        _capture_load_candidate_runtime_kwargs(tmp_path, monkeypatch)
    assert "visual_compressor=none" in caplog.text


def test_load_variant_refuses_a_runtime_that_lost_its_compressor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Lost(_CompressedRuntime):
        visual_compressor_identity = None

    with pytest.raises(worker_cli.ModelBundleInvalid, match="has none"):
        _capture_compressor_load(tmp_path, monkeypatch, runtime=_Lost())


def test_both_loaders_refuse_a_runtime_that_lost_its_compressor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unflatten.model.quantization.spec import bf16_spec
    from unflatten.service.engines import native

    class _Lost:
        visual_compressor_identity = None

    manifest = {"identities": {
        "tokenizer_artifact_set_hash": "sha256:" + "1" * 64,
        "loop_guard_v2_caps_sha256": "sha256:" + "4" * 64,
        **_compressor_identities(),
    }}
    monkeypatch.setattr(native, "verify_bundle", lambda bundle_dir, **kw: manifest)
    monkeypatch.setattr(
        native, "_load_decode_policy_block",
        lambda bundle_dir: {
            "decode": {
                "loop_guard": "v2", "max_steps": 4608, "typed_decode": True, "region_decode": True,
            },
            "selection_policy_hash": "sha256:" + "5" * 64,
        },
    )
    monkeypatch.setattr(native, "load_candidate_runtime", lambda **kw: _Lost())
    with pytest.raises(worker_cli.ModelBundleInvalid, match="has none"):
        native.NativeEngine().load(
            tmp_path / "bundle", quantization=bf16_spec(), device="cpu",
            identity_pin=object(), decode_steps_hard_ceiling=8192,
        )
    with pytest.raises(worker_cli.ModelBundleInvalid, match="has none"):
        _capture_compressor_load(tmp_path, monkeypatch, runtime=_Lost())


class _MainStop(Exception):
    pass


def _drive_main_past_the_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    weights: Path | None,
    expert_cls,
    extra_argv: tuple[str, ...] = (),
    single_bundle: bool = True,
) -> dict:
    """`main()` with a boot model whose bundle names `weights` as its layout expert; stops at
    the worker construction. Returns what the worker would have received."""
    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

        def claim_readiness_writer(self, **kwargs):
            return object()

        def publish_readiness(self, *a, **k) -> None:
            return None

        def publish_model_state(self, *a, **k) -> None:
            return None

        def claim_next_model_command(self, **kwargs):
            return None

    captured: dict = {}

    class FakeWorker:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            raise _MainStop

    model = types.SimpleNamespace(layout_expert_weights=weights)
    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "DiagnosticWorker", FakeWorker)
    monkeypatch.setattr(worker_cli, "LayoutExpert", expert_cls)
    monkeypatch.setattr(
        worker_cli, "_load_variant",
        lambda *a, **k: worker_cli.LoadedVariant(
            model=model, docx_capable=True,
            identities={"component_lock_hash": "sha256:" + "a" * 64}, selected_variant=None,
        ),
    )
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    with pytest.raises(_MainStop):
        worker_cli.main(
            [
                "--job-db", str(tmp_path / "jobs.sqlite3"),
                "--artifact-root", str(tmp_path / "artifacts"),
                "--work-root", str(tmp_path / "work"),
                "--sandbox-image", "sha256:" + "a" * 64,
                *(("--model-bundle", str(tmp_path / "bundle")) if single_bundle else ()),
                "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                "--revision", "deadbeef",
                *extra_argv,
            ]
        )
    return captured


def test_expert_is_loaded_eagerly_for_a_compressor_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[Path] = []

    class _Expert:
        def __init__(self, path: Path, *, device: str, base_dir: Path | None) -> None:
            self.path = path

        def load(self) -> str:
            loads.append(self.path)
            return "sha"

        def detect_raw(self, png: bytes):
            return types.SimpleNamespace(error=None)

    weights = tmp_path / "bundle" / "layout_expert" / "layout_expert.weights.pt"
    captured = _drive_main_past_the_load(tmp_path, monkeypatch, weights, _Expert)
    assert loads == [weights]
    # the worker's factory returns the very instance that was loaded (no second load per job)
    assert captured["layout_expert_for_bundle"](weights).path == weights
    factory = captured["layout_expert_for_bundle"]
    assert factory(weights) is factory(weights)
    assert captured["layout_expert"] is None  # no flag: the Word stage gets the bundle's expert


def test_expert_load_failure_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Broken:
        def __init__(self, path: Path, *, device: str, base_dir: Path | None) -> None:
            pass

        def load(self) -> str:
            raise RuntimeError("layout expert cannot be loaded: OSError")

    weights = tmp_path / "bundle" / "layout_expert" / "layout_expert.weights.pt"
    with pytest.raises(RuntimeError, match="cannot be loaded"):
        _drive_main_past_the_load(tmp_path, monkeypatch, weights, _Broken)


def test_expert_is_not_built_for_a_bundle_without_a_compressor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Never:
        def __init__(self, *a, **k) -> None:
            pytest.fail("no expert for a plain bundle without --layout-expert-weights")

    captured = _drive_main_past_the_load(tmp_path, monkeypatch, None, _Never)
    assert captured["layout_expert"] is None


# --- the start-up check runs one forward pass of the bundle's expert ----------------------------


def _expert_with_stub_model(monkeypatch: pytest.MonkeyPatch, forward) -> list[object]:
    """The REAL `LayoutExpert` (its own `detect_raw`), with the weight check and the network
    replaced. Returns the `pixel_values` of every forward pass."""
    from unflatten.layout_expert import runtime as expert_runtime

    seen: list[object] = []

    def model(*, pixel_values):
        seen.append(pixel_values)
        return forward()

    monkeypatch.setattr(expert_runtime, "verify_weights", lambda path, expected: "sha")
    monkeypatch.setattr(
        worker_cli,
        "LayoutExpert",
        functools.partial(expert_runtime.LayoutExpert, load=lambda **_kw: model),
    )
    return seen


def _forward_fails():
    raise ValueError("text that must not be repeated")


def test_expert_load_runs_one_detection_on_a_blank_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")

    def forward():
        return types.SimpleNamespace(
            logits=torch.full((1, 2, 17), -20.0), pred_boxes=torch.zeros(1, 2, 4)
        )

    seen = _expert_with_stub_model(monkeypatch, forward)

    assert worker_cli._BundleExperts("cpu").load(tmp_path / "a.pt") == "sha"

    (pixels,) = seen
    assert pixels.shape[:2] == (1, 3) and bool((pixels == 1.0).all())


def test_expert_that_fails_on_forward_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    _expert_with_stub_model(monkeypatch, _forward_fails)
    weights = tmp_path / "bundle" / "layout_expert" / "layout_expert.weights.pt"

    with pytest.raises(RuntimeError) as caught:
        _drive_main_past_the_load(
            tmp_path, monkeypatch, weights, worker_cli.LayoutExpert,
            extra_argv=("--device", "cpu"),
        )

    assert str(caught.value) == "layout expert cannot run: ValueError"


def test_switch_to_a_variant_whose_expert_fails_on_forward_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    _expert_with_stub_model(monkeypatch, _forward_fails)
    monkeypatch.setattr(worker_cli, "_free_gpu_memory", lambda: None)
    weights = tmp_path / "compressor-bundle" / "layout_expert" / "layout_expert.weights.pt"
    provider, published = _switch_provider(
        tmp_path, monkeypatch, worker_cli._BundleExperts("cpu"), {"compressor": weights}
    )

    with pytest.raises(RuntimeError, match="cannot run: ValueError"):
        provider.ensure_loaded("compressor")

    assert provider.is_loaded is False
    assert published[-1] is None and "compressor" not in published


# --- fix round 1: a model switch loads / releases the bundle's layout expert -------------------


class _RecordingExperts:
    """Stand-in for `worker_cli._BundleExperts`: records what the provider asks of it."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.events: list[tuple[str, object]] = []

    def load(self, weights: Path) -> str:
        self.events.append(("load", weights))
        if self.fail:
            raise RuntimeError("layout expert cannot be loaded: OSError")
        return "sha"

    def release_all(self) -> None:
        self.events.append(("release", None))


def _switch_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experts, variants: dict
) -> tuple[worker_cli._SwitchingModelProvider, list[str | None]]:
    """A provider resident on plain variant `plain`; `variants` maps variant id -> expert path."""
    published: list[str | None] = []

    def fake_load_variant(args, policy, *, selected_variant):
        return dataclasses.replace(
            _fake_loaded_variant(selected_variant.variant_id),
            model=types.SimpleNamespace(
                layout_expert_weights=variants.get(selected_variant.variant_id)
            ),
        )

    monkeypatch.setattr(worker_cli, "_load_variant", fake_load_variant)
    monkeypatch.setattr(
        worker_cli,
        "_publish_model_state",
        lambda jobs, writer, device, selected_variant, **_: published.append(
            selected_variant.variant_id if selected_variant is not None else None
        ),
    )
    initial = dataclasses.replace(
        _fake_loaded_variant("plain"),
        model=types.SimpleNamespace(layout_expert_weights=variants.get("plain")),
    )
    provider = worker_cli._SwitchingModelProvider(
        args=worker_cli._parser().parse_args(
            [
                "--job-db", str(tmp_path / "jobs.sqlite3"),
                "--artifact-root", str(tmp_path / "artifacts"),
                "--work-root", str(tmp_path / "work"),
                "--sandbox-image", "sha256:" + "a" * 64,
                "--models-config", str(tmp_path / "models.json"),
                "--model-id", "Qwen/Qwen3-VL-4B-Instruct",
                "--revision", "deadbeef",
            ]
        ),
        policy={},
        jobs=object(),
        readiness_writer=object(),
        initial=initial,
        bundle_experts=experts,
    )
    return provider, published


def test_switch_to_a_compressor_variant_loads_its_expert_before_reporting_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "compressor-bundle" / "layout_expert" / "layout_expert.weights.pt"
    experts = _RecordingExperts()
    provider, published = _switch_provider(
        tmp_path, monkeypatch, experts, {"compressor": weights}
    )

    model = provider.ensure_loaded("compressor")

    assert model.layout_expert_weights == weights
    assert ("load", weights) in experts.events
    assert provider.is_loaded and published[-1] == "compressor"


def test_switch_to_a_compressor_variant_with_a_broken_expert_fails_and_reports_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "compressor-bundle" / "layout_expert" / "layout_expert.weights.pt"
    experts = _RecordingExperts(fail=True)
    provider, published = _switch_provider(
        tmp_path, monkeypatch, experts, {"compressor": weights}
    )

    with pytest.raises(RuntimeError, match="cannot be loaded"):
        provider.ensure_loaded("compressor")

    assert provider.is_loaded is False  # readiness never reports the new variant
    assert published[-1] is None and "compressor" not in published
    # the half-loaded switch leaves nothing on the GPU
    assert experts.events[-1] == ("release", None)


def test_switch_to_a_plain_variant_releases_the_cached_expert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "compressor-bundle" / "layout_expert" / "layout_expert.weights.pt"
    experts = _RecordingExperts()
    provider, _published = _switch_provider(
        tmp_path, monkeypatch, experts, {"compressor": weights}
    )
    provider.ensure_loaded("compressor")
    experts.events.clear()

    provider.ensure_loaded("plain")

    assert experts.events == [("release", None)]  # released, and nothing loaded for a plain bundle


def test_bundle_experts_cache_one_instance_per_file_and_release_frees_the_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[Path] = []

    class _Expert:
        def __init__(self, path: Path, *, device: str, base_dir: Path | None) -> None:
            built.append(path)

        def load(self) -> str:
            return "sha"

    freed: list[bool] = []
    monkeypatch.setattr(worker_cli, "LayoutExpert", _Expert)
    monkeypatch.setattr(worker_cli, "_free_gpu_memory", lambda: freed.append(True))
    experts = worker_cli._BundleExperts("cpu")
    a = tmp_path / "a.pt"

    assert experts.get(a) is experts.get(a) and built == [a]
    experts.release_all()
    assert freed == [True]
    assert experts.get(a) is not None and built == [a, a]  # a new instance: the old one was dropped


def test_main_gives_the_switching_provider_the_registry_the_worker_uses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "models.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "fp8",
                "variants": [
                    {
                        "variant_id": "fp8", "label": "fp8", "precision": "fp8",
                        "kv_cache": "fp8", "bundle": str(tmp_path),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    got: dict = {}

    class _Provider:
        def __init__(self, **kwargs) -> None:
            got.update(kwargs)

    monkeypatch.setattr(worker_cli, "_SwitchingModelProvider", _Provider)
    captured = _drive_main_past_the_load(
        tmp_path, monkeypatch, None, lambda *a, **k: None,
        extra_argv=("--models-config", str(config)), single_bundle=False,
    )
    assert got["bundle_experts"].get == captured["layout_expert_for_bundle"]


# --- header/footer rules (RFC004-ERRATA-021, RATIFIED): --story-rules (default off) --------


@pytest.mark.parametrize("environment", [None, ""])
def test_parser_story_rules_unset_or_empty_environment_is_unset(
    monkeypatch: pytest.MonkeyPatch, environment: str | None
) -> None:
    if environment is None:
        monkeypatch.delenv("UNFLATTEN_STORY_RULES", raising=False)
    else:
        monkeypatch.setenv("UNFLATTEN_STORY_RULES", environment)
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).story_rules is None


def test_parser_story_rules_flag_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNFLATTEN_STORY_RULES", "on")
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.story_rules == "on"
    args = worker_cli._parser().parse_args([*_MINIMAL_WORKER_ARGV, "--story-rules", "off"])
    assert args.story_rules == "off"


@pytest.mark.parametrize(
    "environment, argv",
    [("on", []), (None, ["--story-rules", "on"]), ("yes", [])],
)
def test_main_story_rules_refused_before_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment: str | None,
    argv: list[str],
) -> None:
    """`on` while a rule is PROPOSED, and an invalid environment value."""
    from unflatten.service import docx_stage as ds

    monkeypatch.setattr(ds.osb, "POLICY_STATUS", "PROPOSED")
    if environment is None:
        monkeypatch.delenv("UNFLATTEN_STORY_RULES", raising=False)
    else:
        monkeypatch.setenv("UNFLATTEN_STORY_RULES", environment)
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(ValueError, match="UNFLATTEN_STORY_RULES"):
        worker_cli.main(_main_argv(tmp_path, *argv))
    assert calls == []


def test_main_story_rules_on_when_ratified_passes_the_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(_Stop):
        worker_cli.main(_main_argv(tmp_path, "--story-rules", "on"))
    assert len(calls) == 1


# --- loop-cut.v1 (RFC004-ERRATA-024): --loop-cut (default off) ---------------------


@pytest.mark.parametrize("environment", [None, ""])
def test_parser_loop_cut_unset_or_empty_environment_is_unset(
    monkeypatch: pytest.MonkeyPatch, environment: str | None
) -> None:
    if environment is None:
        monkeypatch.delenv("UNFLATTEN_LOOP_CUT", raising=False)
    else:
        monkeypatch.setenv("UNFLATTEN_LOOP_CUT", environment)
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).loop_cut is None


def test_parser_loop_cut_flag_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNFLATTEN_LOOP_CUT", "on")
    args = worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV)
    assert args.loop_cut == "on"
    args = worker_cli._parser().parse_args([*_MINIMAL_WORKER_ARGV, "--loop-cut", "off"])
    assert args.loop_cut == "off"


@pytest.mark.parametrize(
    "environment, argv",
    [("on", []), (None, ["--loop-cut", "on"]), ("yes", [])],
)
def test_main_loop_cut_refused_before_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment: str | None,
    argv: list[str],
) -> None:
    """`on` while the policy is PROPOSED (the packaged status), and an invalid environment."""
    _set_loop_cut_status(tmp_path, monkeypatch, "PROPOSED")
    if environment is None:
        monkeypatch.delenv("UNFLATTEN_LOOP_CUT", raising=False)
    else:
        monkeypatch.setenv("UNFLATTEN_LOOP_CUT", environment)
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(ValueError, match="UNFLATTEN_LOOP_CUT"):
        worker_cli.main(_main_argv(tmp_path, *argv))
    assert calls == []


def test_main_loop_cut_on_when_ratified_passes_the_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_loop_cut_status(tmp_path, monkeypatch, "RATIFIED")
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(_Stop):
        worker_cli.main(_main_argv(tmp_path, "--loop-cut", "on"))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "environment, argv, expected",
    [
        ({}, (), None),
        ({"UNFLATTEN_LOOP_CUT": ""}, (), None),
        ({"UNFLATTEN_LOOP_CUT": "off"}, (), False),
        ({}, ("--loop-cut", "off"), False),
        ({}, ("--loop-cut", "on"), True),
    ],
)
def test_main_gives_the_worker_the_loop_cut_switch_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str], argv: tuple[str, ...], expected: bool | None,
) -> None:
    _set_switches(monkeypatch, environment)
    _set_loop_cut_status(tmp_path, monkeypatch, "RATIFIED")
    captured = _drive_main_past_the_load(tmp_path, monkeypatch, None, None, extra_argv=argv)
    assert captured["loop_cut"] is expected


def test_load_variant_one_package_bundle_refuses_a_proposed_loop_cut_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    with pytest.raises(ConfigurationRefused, match="loop-cut.v1 is PROPOSED") as excinfo:
        _load_bundle(
            tmp_path, monkeypatch, _one_package_identities(),
            seen=seen, loop_cut_status="PROPOSED",
        )
    assert "run with --loop-cut off" in str(excinfo.value)
    assert seen == {"attached": [], "reader_kwargs": []}
    loaded = _load_bundle(
        tmp_path, monkeypatch, _one_package_identities(), "--loop-cut", "off",
        loop_cut_status="PROPOSED",
    )
    # the model's default follows the bundle; the worker's explicit off wins over it
    assert loaded["_loaded"].model.loop_cut_default is True


# --- one-package bundle: unset switches are decided by the bundle, explicit values win -----------

_SWITCH_ENVS = (
    "UNFLATTEN_SPECULATOR", "UNFLATTEN_STORY_RULES", "UNFLATTEN_TABLE_READER",
    "UNFLATTEN_DEEPSTACK", "UNFLATTEN_LOOP_CUT", "UNFLATTEN_TABLE_READER_DRAFT",
    "UNFLATTEN_TABLE_REPAIR",
)


def _set_loop_cut_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    policy = json.loads(loop_cut.POLICY_PATH.read_text())
    path = tmp_path / "loop_cut_policy.json"
    path.write_text(json.dumps({**policy, "status": status}))
    monkeypatch.setattr(loop_cut, "POLICY_PATH", path)


def _one_package_identities() -> dict:
    return _compressor_identities(
        table_reader={"weights_sha256": table_reader.EXPECTED_WEIGHTS_SHA256},
        layout_expert_base={},
    )


#: The two kinds of bundle without a table reader of their own.
_OLD_BUNDLES = {"plain": dict, "compressor": _compressor_identities}


class _PlainRuntime(_CompressedRuntime):
    """What `load_candidate_runtime` returns for a bundle without a compressor."""

    visual_compressor_identity = None


def _set_switches(monkeypatch: pytest.MonkeyPatch, environment: dict[str, str]) -> None:
    for name in _SWITCH_ENVS:
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)


def _load_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    identities: dict,
    *extra_argv: str,
    environment: dict[str, str] | None = None,
    seen: dict | None = None,
    deepstack_argv: tuple[str, ...] = ("--deepstack",),
    loop_cut_status: str = "RATIFIED",
) -> dict:
    """`_load_variant` with the reader attach replaced by a recorder (`seen["attached"]`).
    `loop-cut.v1` reads as RATIFIED unless the test says otherwise: a one-package bundle turns it
    on and refuses to load while it is PROPOSED."""
    _set_loop_cut_status(tmp_path, monkeypatch, loop_cut_status)
    seen = {} if seen is None else seen
    seen["attached"] = []
    seen["reader_kwargs"] = []
    _set_switches(monkeypatch, environment or {})
    monkeypatch.setattr(
        worker_cli, "attach_bundle_table_reader",
        lambda model, weights, *, device, **kw: (
            seen["attached"].append((model, weights, device)), seen["reader_kwargs"].append(kw)
        ),
    )
    runtime = None if "visual_compressor" in identities else _PlainRuntime()
    return _capture_compressor_load(
        tmp_path, monkeypatch, extra_argv, identities=identities, seen=seen, runtime=runtime,
        deepstack_argv=deepstack_argv,
    )


def _reader_file(tmp_path: Path) -> Path:
    return tmp_path / "bundle" / "table_reader" / "table_reader.weights.pt"


@pytest.mark.parametrize("environment", [None, ""])
def test_parser_table_reader_unset_or_empty_environment_is_unset(
    monkeypatch: pytest.MonkeyPatch, environment: str | None
) -> None:
    _set_switches(
        monkeypatch, {} if environment is None else {"UNFLATTEN_TABLE_READER": environment}
    )
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).table_reader is None


def test_parser_table_reader_flag_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_switches(monkeypatch, {"UNFLATTEN_TABLE_READER": "on"})
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).table_reader == "on"
    args = worker_cli._parser().parse_args([*_MINIMAL_WORKER_ARGV, "--table-reader", "off"])
    assert args.table_reader == "off"


def test_main_refuses_unknown_table_reader_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_switches(monkeypatch, {"UNFLATTEN_TABLE_READER": "yes"})
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(ValueError, match="UNFLATTEN_TABLE_READER") as excinfo:
        worker_cli.main(_main_argv(tmp_path))
    assert "'yes'" in str(excinfo.value)
    assert calls == []


def test_main_refuses_table_reader_off_next_to_reader_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_switches(monkeypatch, {})
    weights = tmp_path / "final.pt"
    weights.write_bytes(b"w")
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(ValueError, match="--table-reader off") as excinfo:
        worker_cli.main(
            _main_argv(tmp_path, "--table-reader", "off", "--table-reader-weights", str(weights))
        )
    # either side of the contradiction may come from the environment
    assert "UNFLATTEN_TABLE_READER=off" in str(excinfo.value)
    assert "UNFLATTEN_TABLE_READER_WEIGHTS" in str(excinfo.value)
    assert calls == []


@pytest.mark.parametrize(
    "environment, argv, expected",
    [
        ({}, (), None),
        ({"UNFLATTEN_STORY_RULES": ""}, (), None),
        ({"UNFLATTEN_STORY_RULES": "off"}, (), False),
        ({}, ("--story-rules", "off"), False),
        ({}, ("--story-rules", "on"), True),
    ],
)
def test_main_gives_the_worker_the_story_rules_switch_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str], argv: tuple[str, ...], expected: bool | None,
) -> None:
    _set_switches(monkeypatch, environment)
    captured = _drive_main_past_the_load(tmp_path, monkeypatch, None, None, extra_argv=argv)
    assert captured["story_rules"] is expected


@pytest.mark.parametrize("environment", [{}, dict.fromkeys(_SWITCH_ENVS, "")])
@pytest.mark.parametrize("kind", list(_OLD_BUNDLES))
def test_load_variant_old_bundle_with_unset_switches_loads_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, environment: dict[str, str]
) -> None:
    seen = _load_bundle(tmp_path, monkeypatch, _OLD_BUNDLES[kind](), environment=environment)
    assert seen["speculator"] == "off"
    assert seen["attached"] == []
    assert seen["_loaded"].model.story_rules_default is False
    assert seen["_loaded"].model.loop_cut_default is False


@pytest.mark.parametrize("kind", list(_OLD_BUNDLES))
def test_load_variant_old_bundle_with_explicit_off_loads_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    seen = _load_bundle(
        tmp_path, monkeypatch, _OLD_BUNDLES[kind](),
        environment=dict.fromkeys(_SWITCH_ENVS, "off"),
    )
    assert seen["speculator"] == "off"
    assert seen["attached"] == []
    assert seen["_loaded"].model.story_rules_default is False
    assert seen["_loaded"].model.loop_cut_default is False


def test_load_variant_old_bundle_keeps_explicit_ngram_and_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _load_bundle(
        tmp_path, monkeypatch, {}, "--speculator", "ngram", "--story-rules", "on"
    )
    assert seen["speculator"] == "ngram"
    assert seen["attached"] == []
    assert seen["_loaded"].model.story_rules_default is False
    assert seen["_loaded"].model.loop_cut_default is False


@pytest.mark.parametrize("kind", list(_OLD_BUNDLES))
def test_load_variant_old_bundle_refuses_table_reader_on_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    seen: dict = {}
    with pytest.raises(ValueError, match="--table-reader on"):
        _load_bundle(
            tmp_path, monkeypatch, _OLD_BUNDLES[kind](), "--table-reader", "on", seen=seen
        )
    assert seen == {"attached": [], "reader_kwargs": []}


def test_load_variant_old_bundle_accepts_reader_weights_and_attaches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "final.pt"
    weights.write_bytes(b"w")
    seen = _load_bundle(tmp_path, monkeypatch, {}, "--table-reader-weights", str(weights))
    assert seen["attached"] == []


def test_load_variant_old_bundle_ignores_policies_it_does_not_turn_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unflatten.service import docx_stage as ds

    monkeypatch.setattr(worker_cli.trr, "POLICY_STATUS", "PROPOSED")
    monkeypatch.setattr(ds.osb, "POLICY_STATUS", "PROPOSED")
    seen = _load_bundle(tmp_path, monkeypatch, {}, "--kv-cache-mode", "static")
    assert seen["speculator"] == "off"


@pytest.mark.parametrize("environment", [{}, dict.fromkeys(_SWITCH_ENVS, "")])
def test_load_variant_one_package_bundle_with_unset_switches_turns_everything_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment: dict[str, str]
) -> None:
    seen = _load_bundle(
        tmp_path, monkeypatch, _one_package_identities(), environment=environment
    )
    model = seen["_loaded"].model
    assert seen["speculator"] == "ngram"
    assert seen["attached"] == [(model, _reader_file(tmp_path), "cuda:0")]
    assert model.story_rules_default is True
    assert model.loop_cut_default is True


@pytest.mark.parametrize(
    "argv, environment",
    [(("--speculator", "off"), {}), ((), {"UNFLATTEN_SPECULATOR": "off"})],
)
def test_load_variant_one_package_bundle_keeps_explicit_speculator_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...], environment: dict[str, str],
) -> None:
    seen = _load_bundle(
        tmp_path, monkeypatch, _one_package_identities(), *argv, environment=environment
    )
    assert seen["speculator"] == "off"
    assert len(seen["attached"]) == 1  # the other defaults stay on


@pytest.mark.parametrize(
    "argv, environment",
    [(("--table-reader", "off"), {}), ((), {"UNFLATTEN_TABLE_READER": "off"})],
)
def test_load_variant_one_package_bundle_with_table_reader_off_attaches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...], environment: dict[str, str],
) -> None:
    seen = _load_bundle(
        tmp_path, monkeypatch, _one_package_identities(), *argv, environment=environment
    )
    assert seen["attached"] == []
    # the defaults key on the bundle carrying a reader, not on the switch
    assert seen["speculator"] == "ngram"
    assert seen["_loaded"].model.story_rules_default is True
    assert seen["_loaded"].model.loop_cut_default is True


def test_load_variant_one_package_bundle_accepts_table_reader_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _load_bundle(tmp_path, monkeypatch, _one_package_identities(), "--table-reader", "on")
    assert len(seen["attached"]) == 1


def test_load_variant_one_package_bundle_refuses_reader_weights_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "final.pt"
    weights.write_bytes(b"w")
    seen: dict = {}
    with pytest.raises(ValueError, match="carries its own table reader"):
        _load_bundle(
            tmp_path, monkeypatch, _one_package_identities(),
            "--table-reader-weights", str(weights), seen=seen,
        )
    assert seen == {"attached": [], "reader_kwargs": []}


def test_load_variant_one_package_bundle_refuses_static_cache_naming_speculator_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    with pytest.raises(ValueError, match="--speculator off"):
        _load_bundle(
            tmp_path, monkeypatch, _one_package_identities(),
            "--kv-cache-mode", "static", seen=seen,
        )
    assert seen == {"attached": [], "reader_kwargs": []}
    loaded = _load_bundle(
        tmp_path, monkeypatch, _one_package_identities(),
        "--kv-cache-mode", "static", "--speculator", "off",
    )
    assert loaded["speculator"] == "off"


@pytest.mark.parametrize(
    "module, policy_id",
    [("trr", "table-reader-replace.v0"), ("lem", "layout-expert-merge.v0")],
)
def test_load_variant_one_package_bundle_refuses_a_proposed_reader_policy_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: str, policy_id: str
) -> None:
    monkeypatch.setattr(getattr(worker_cli, module), "POLICY_STATUS", "PROPOSED")
    seen: dict = {}
    with pytest.raises(ValueError, match=policy_id) as excinfo:
        _load_bundle(tmp_path, monkeypatch, _one_package_identities(), seen=seen)
    assert "--table-reader off" in str(excinfo.value)
    assert seen == {"attached": [], "reader_kwargs": []}
    _load_bundle(tmp_path, monkeypatch, _one_package_identities(), "--table-reader", "off")


@pytest.mark.parametrize(
    "module, policy_id",
    [("osb", "oversized-story-to-body.v0"), ("sfr", "story-from-repetition.v0")],
)
def test_load_variant_one_package_bundle_refuses_a_proposed_story_policy_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: str, policy_id: str
) -> None:
    from unflatten.service import docx_stage as ds

    monkeypatch.setattr(getattr(ds, module), "POLICY_STATUS", "PROPOSED")
    seen: dict = {}
    with pytest.raises(ValueError, match=policy_id) as excinfo:
        _load_bundle(tmp_path, monkeypatch, _one_package_identities(), seen=seen)
    assert "run with --story-rules off" in str(excinfo.value)
    assert seen == {"attached": [], "reader_kwargs": []}
    _load_bundle(tmp_path, monkeypatch, _one_package_identities(), "--story-rules", "off")


@pytest.mark.parametrize(
    "identities, argv, expected",
    [
        (dict, (), "table_reader=none story_rules_default=False loop_cut_default=False"),
        (
            _compressor_identities, (),
            "table_reader=none story_rules_default=False loop_cut_default=False",
        ),
        (
            _one_package_identities, (),
            "table_reader=shared story_rules_default=True loop_cut_default=True",
        ),
        (
            _one_package_identities, ("--table-reader", "off"),
            "table_reader=off story_rules_default=True loop_cut_default=True",
        ),
    ],
)
def test_load_variant_logs_the_table_reader_and_the_rules_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    identities, argv: tuple[str, ...], expected: str,
) -> None:
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        _load_bundle(tmp_path, monkeypatch, identities(), *argv)
    assert expected in caplog.text


# --- a reader that cannot be prepared ----------------------------------------------------------


class _ReaderRuntime(_CompressedRuntime):
    """A runtime whose candidate holds the resident HF model, as the real one does."""

    candidate = types.SimpleNamespace(hf_model=object())


def _refuse_to_prepare(self) -> str:
    raise shared.BaseWeightsUnusable("the original base weights were not restored")


def _patch_one_package_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything a one-package load needs, patched, with the REAL attach and reader class. The
    load itself raises; the patches stay for the caller."""
    _set_switches(monkeypatch, {})
    _set_loop_cut_status(tmp_path, monkeypatch, "RATIFIED")
    monkeypatch.setattr(shared.SharedBaseTableReader, "prepare", _refuse_to_prepare)
    with pytest.raises(shared.BaseWeightsUnusable):
        _capture_compressor_load(
            tmp_path, monkeypatch, identities=_one_package_identities(),
            runtime=_ReaderRuntime(), model_cls=DiagnosticModelRuntime,
        )


def test_reader_that_fails_to_prepare_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_one_package_load(tmp_path, monkeypatch)

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(
        worker_cli, "DiagnosticWorker",
        lambda **kw: pytest.fail("no worker over a reader that cannot be prepared"),
    )

    with pytest.raises(shared.BaseWeightsUnusable):
        worker_cli.main(_main_argv(tmp_path, "--deepstack"))


def test_switch_to_a_variant_whose_reader_fails_to_prepare_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_one_package_load(tmp_path, monkeypatch)
    config = tmp_path / "models.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "package",
                "variants": [
                    {
                        "variant_id": "package", "label": "package", "precision": "bf16",
                        "kv_cache": "bf16", "bundle": str(tmp_path / "bundle"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    published: list = []
    monkeypatch.setattr(
        worker_cli, "_publish_model_state",
        lambda jobs, writer, device, selected_variant, **_: published.append(selected_variant),
    )
    args = [*_MINIMAL_WORKER_ARGV, "--deepstack"]
    at = args.index("--model-bundle")
    args[at:at + 2] = ["--models-config", str(config)]
    initial = dataclasses.replace(
        _fake_loaded_variant("plain"),
        identities={"component_lock_hash": "sha256:" + "3" * 64},
    )
    provider = worker_cli._SwitchingModelProvider(
        args=worker_cli._parser().parse_args(args),
        policy={"decode_steps_hard_ceiling": 8192},
        jobs=object(),
        readiness_writer=object(),
        initial=initial,
    )

    with pytest.raises(shared.BaseWeightsUnusable):
        provider.ensure_loaded("package")

    assert provider.is_loaded is False
    assert published == [None]


def test_switch_from_a_one_package_variant_frees_its_table_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P6: the reader (and its RAM copy of the base weights) dies with the model it belongs to."""
    model = DiagnosticModelRuntime(object())
    model.table_reader = shared.SharedBaseTableReader(
        tmp_path / "reader.pt", hf_model=object(), device="cpu"
    )
    reader = weakref.ref(model.table_reader)
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_cli, "_load_variant",
        lambda args, policy, *, selected_variant: _fake_loaded_variant("plain"),
    )
    provider = worker_cli._SwitchingModelProvider(
        args=worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV),
        policy={},
        jobs=object(),
        readiness_writer=object(),
        initial=dataclasses.replace(_fake_loaded_variant("package"), model=model),
    )
    del model
    assert reader() is not None

    provider.ensure_loaded("plain")

    assert reader() is None


# --- the bundle's expert base, and a base that cannot be trusted -------------------------------


@pytest.mark.parametrize("carried", [True, False])
def test_bundle_experts_get_passes_the_base_directory_only_when_the_bundle_has_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, carried: bool
) -> None:
    built: list = []
    monkeypatch.setattr(
        worker_cli, "LayoutExpert",
        lambda path, *, device, base_dir: built.append((path, device, base_dir)) or object(),
    )
    weights = tmp_path / "bundle" / "layout_expert" / "layout_expert.weights.pt"
    base = tmp_path / "bundle" / "layout_expert_base"
    if carried:
        base.mkdir(parents=True)

    worker_cli._BundleExperts("cpu").get(weights)

    assert built == [(weights, "cpu", base if carried else None)]


def test_main_returns_3_when_the_base_weights_are_unusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

        def claim_readiness_writer(self, **kwargs):
            return object()

        def publish_readiness(self, *a, **k) -> None:
            return None

    class FakeWorker:
        def __init__(self, **kwargs) -> None:
            self.runs = 0

        def run_once(self) -> bool:
            self.runs += 1
            if self.runs > 1:
                pytest.fail("the worker must not claim another job")
            raise shared.BaseWeightsUnusable("text that must not be repeated")

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "DiagnosticWorker", FakeWorker)
    monkeypatch.setattr(
        worker_cli, "_load_variant", lambda *a, **k: _fake_loaded_variant("fp8")
    )
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(
        worker_cli, "RetentionSweeper",
        lambda **k: types.SimpleNamespace(sweep=lambda now: None),
    )

    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        assert worker_cli.main(_main_argv(tmp_path)) == 3

    assert "worker_base_weights_unusable" in caplog.text
    assert "must not be repeated" not in caplog.text


# --- DeepStack with nothing set: the one-package bundle's own tap decides ------------------------


@pytest.mark.parametrize(
    "environment, argv, expected",
    [
        ({}, (), None),
        ({"UNFLATTEN_DEEPSTACK": ""}, (), None),
        ({"UNFLATTEN_DEEPSTACK": "1"}, (), True),
        ({"UNFLATTEN_DEEPSTACK": "0"}, (), False),
        ({"UNFLATTEN_DEEPSTACK": "0"}, ("--deepstack",), True),
        ({}, ("--deepstack",), True),
    ],
)
def test_parser_deepstack_unset_stays_apart_from_explicit_off(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str], argv: tuple[str, ...], expected: bool | None,
) -> None:
    _set_switches(monkeypatch, environment)
    args = worker_cli._parser().parse_args([*_MINIMAL_WORKER_ARGV, *argv])
    assert args.deepstack is expected


@pytest.mark.parametrize("environment", [{}, {"UNFLATTEN_DEEPSTACK": ""}])
def test_load_variant_one_package_bundle_with_unset_deepstack_follows_a_deepstack_tap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment: dict[str, str]
) -> None:
    seen = _load_bundle(
        tmp_path, monkeypatch, _one_package_identities(), environment=environment,
        deepstack_argv=(),
    )
    assert seen["deepstack"] is True


def test_load_variant_one_package_bundle_with_unset_deepstack_follows_a_pooler_tap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identities = {**_one_package_identities(), "visual_feature_tap": "pooler_output"}
    seen = _load_bundle(tmp_path, monkeypatch, identities, deepstack_argv=())
    assert "deepstack" not in seen


@pytest.mark.parametrize(
    "tap, environment, argv",
    [
        (None, {"UNFLATTEN_DEEPSTACK": "0"}, ()),
        ("pooler_output", {}, ("--deepstack",)),
        ("pooler_output", {"UNFLATTEN_DEEPSTACK": "1"}, ()),
    ],
)
def test_load_variant_one_package_bundle_refuses_a_contradicting_deepstack_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    tap: str | None, environment: dict[str, str], argv: tuple[str, ...],
) -> None:
    identities = _one_package_identities()
    if tap is not None:
        identities["visual_feature_tap"] = tap
    seen: dict = {}
    with pytest.raises(ModelBundleInvalid) as excinfo:
        _load_bundle(
            tmp_path, monkeypatch, identities, environment=environment, seen=seen,
            deepstack_argv=argv,
        )
    assert "--deepstack" in str(excinfo.value)
    assert "UNFLATTEN_DEEPSTACK" in str(excinfo.value)
    assert seen == {"attached": [], "reader_kwargs": []}


@pytest.mark.parametrize("environment", [{}, {"UNFLATTEN_DEEPSTACK": ""}])
@pytest.mark.parametrize("kind", list(_OLD_BUNDLES))
def test_load_variant_old_bundle_with_unset_deepstack_stays_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, environment: dict[str, str]
) -> None:
    seen: dict = {}
    with pytest.raises(ModelBundleInvalid, match="visual_feature_tap"):
        _load_bundle(
            tmp_path, monkeypatch, _OLD_BUNDLES[kind](), environment=environment, seen=seen,
            deepstack_argv=(),
        )
    assert seen == {"attached": [], "reader_kwargs": []}
    identities = {**_OLD_BUNDLES[kind](), "visual_feature_tap": "pooler_output"}
    loaded = _load_bundle(
        tmp_path, monkeypatch, identities, environment=environment, deepstack_argv=()
    )
    assert "deepstack" not in loaded


# --- a refusal the operator can act on is typed, so its text may be logged -----------------------


@pytest.mark.parametrize(
    "identities, argv, switch",
    [
        (dict, ("--table-reader", "on"), "--table-reader on"),
        (
            _one_package_identities, ("--kv-cache-mode", "static"), "--speculator off",
        ),
        (dict, ("--kv-cache-mode", "static", "--speculator", "ngram"), "static_graph"),
        (dict, ("--layout-expert-weights", "ema.pt"), "--layout-expert-weights"),
        (
            _compressor_identities, ("--layout-expert-weights", "ema.pt"),
            "--layout-expert-weights",
        ),
    ],
)
def test_load_variant_switch_refusals_are_configuration_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identities, argv: tuple[str, ...], switch: str
) -> None:
    with pytest.raises(ConfigurationRefused, match=switch):
        _load_bundle(tmp_path, monkeypatch, identities(), *argv)


def test_load_variant_unratified_policy_refusals_are_configuration_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unflatten.service import docx_stage as ds

    monkeypatch.setattr(worker_cli.trr, "POLICY_STATUS", "PROPOSED")
    with pytest.raises(ConfigurationRefused, match="--table-reader off"):
        _load_bundle(tmp_path, monkeypatch, _one_package_identities())
    monkeypatch.setattr(ds.osb, "POLICY_STATUS", "PROPOSED")
    with pytest.raises(ConfigurationRefused, match="--story-rules off"):
        _load_bundle(
            tmp_path, monkeypatch, _one_package_identities(), "--table-reader", "off"
        )


def test_load_variant_deepstack_refusal_is_a_configuration_refusal_and_bundle_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ConfigurationRefused, match="UNFLATTEN_DEEPSTACK") as excinfo:
        _load_bundle(
            tmp_path, monkeypatch, _one_package_identities(), deepstack_argv=(),
            environment={"UNFLATTEN_DEEPSTACK": "0"},
        )
    # the model command keeps its error code
    assert isinstance(excinfo.value, ModelBundleInvalid)


def test_switch_to_a_variant_of_another_architecture_is_a_configuration_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _published = _switch_provider(tmp_path, monkeypatch, _RecordingExperts(), {})
    monkeypatch.setattr(
        worker_cli, "_load_variant",
        lambda args, policy, *, selected_variant: dataclasses.replace(
            _fake_loaded_variant("other"),
            identities={"component_lock_hash": "sha256:" + "b" * 64},
        ),
    )
    with pytest.raises(ConfigurationRefused, match="component_lock_hash"):
        provider.ensure_loaded("other")


def test_switch_to_an_unavailable_engine_is_a_configuration_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _published = _switch_provider(tmp_path, monkeypatch, _RecordingExperts(), {})
    loaded = _fake_loaded_variant("other")
    monkeypatch.setattr(
        worker_cli, "_load_variant",
        lambda args, policy, *, selected_variant: dataclasses.replace(
            loaded,
            selected_variant=dataclasses.replace(loaded.selected_variant, engine="vllm"),
        ),
    )
    with pytest.raises(ConfigurationRefused, match="--engines"):
        provider.ensure_loaded("other")


# --- a failed switch frees the failed model once the failure has been handled -------------------


class _HalfLoadedModel:
    def __init__(self) -> None:
        self.cycle = self  # only a collection frees it, as with a traceback cycle


def _failing_load(alive: list):
    def load(args, policy, *, selected_variant):
        model = _HalfLoadedModel()
        alive.append(weakref.ref(model))
        raise RuntimeError("out of memory")

    return load


def test_release_failed_switch_frees_the_failed_model_only_after_a_failed_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _published = _switch_provider(tmp_path, monkeypatch, _RecordingExperts(), {})
    real_free = worker_cli._free_gpu_memory
    freed: list[bool] = []

    def free() -> None:
        freed.append(True)
        real_free()

    provider.release_failed_switch()
    provider.ensure_loaded("other")
    monkeypatch.setattr(worker_cli, "_free_gpu_memory", free)
    provider.release_failed_switch()
    assert freed == []  # nothing failed

    alive: list = []
    monkeypatch.setattr(worker_cli, "_load_variant", _failing_load(alive))
    try:
        provider.ensure_loaded("broken")
    except RuntimeError:
        pass
    provider.release_failed_switch()
    provider.release_failed_switch()

    assert freed == [True]
    assert alive[0]() is None


@pytest.mark.parametrize("who", ["executor", "worker"])
def test_main_loop_frees_a_failed_switch_right_after_its_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, who: str
) -> None:
    """A model command (executor) and a job that names another variant (worker) both switch."""
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_variant": "fp8",
                "variants": [
                    {
                        "variant_id": "fp8", "label": "fp8", "precision": "fp8",
                        "kv_cache": "fp8", "bundle": str(bundle_dir),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    order: list[str] = []
    providers: list = []

    def switch_and_handle() -> None:
        monkeypatch.setattr(worker_cli, "_load_variant", _failing_load([]))
        try:
            providers[0].ensure_loaded("broken")
        except RuntimeError:
            order.append("handled")

    class ReadySandbox:
        def __init__(self, **kwargs: object) -> None:
            pass

        def require_ready(self) -> None:
            return None

        def readiness(self) -> dict:
            return {"ready": True, "rootless": True, "runtime_kind": "podman"}

    class FakeJobStore:
        def __init__(self, *a, **k) -> None:
            pass

        def initialize(self) -> None:
            return None

        def requeue_stale_model_commands(self, **kwargs) -> int:
            return 0

        def claim_readiness_writer(self, **kwargs):
            return object()

        def publish_readiness(self, *a, **k) -> None:
            return None

    class FakeExecutor:
        def __init__(self, *, model_provider, **kwargs) -> None:
            providers.append(model_provider)

        def run_once(self) -> bool:
            if "handled" in order:
                raise KeyboardInterrupt
            if who != "executor":
                return False
            switch_and_handle()
            return True

    class FakeWorker:
        def __init__(self, **kwargs) -> None:
            pass

        def run_once(self) -> bool:
            if who != "worker":
                raise KeyboardInterrupt
            switch_and_handle()
            return True

    monkeypatch.setattr(worker_cli, "PdfSandbox", ReadySandbox)
    monkeypatch.setattr(worker_cli, "JobStore", FakeJobStore)
    monkeypatch.setattr(worker_cli, "ModelCommandExecutor", FakeExecutor)
    monkeypatch.setattr(worker_cli, "DiagnosticWorker", FakeWorker)
    monkeypatch.setattr(worker_cli, "_load_variant", lambda *a, **k: _fake_loaded_variant("fp8"))
    monkeypatch.setattr(worker_cli, "_publish_model_state", lambda *a, **k: None)
    monkeypatch.setattr(worker_cli, "_log_gpu_memory", lambda: None)
    monkeypatch.setattr(worker_cli, "_free_gpu_memory", lambda: order.append("freed"))
    monkeypatch.setattr(
        worker_cli, "RetentionSweeper",
        lambda **k: type("S", (), {"sweep": lambda self, now: None})(),
    )
    args = [*_MINIMAL_WORKER_ARGV]
    at = args.index("--model-bundle")
    args[at:at + 2] = ["--models-config", str(config_path)]
    for flag, path in (("--job-db", "jobs.sqlite3"), ("--artifact-root", "artifacts"),
                       ("--work-root", "work")):
        args[args.index(flag) + 1] = str(tmp_path / path)

    assert worker_cli.main([*args, "--idle-seconds", "0.01"]) == 0

    # the resident model's own release comes first, inside the switch
    assert order.index("handled") < len(order) - 1
    assert order[order.index("handled") + 1] == "freed"


# --- table-reader-draft.v0: --table-reader-draft (PROPOSED: off) ------------------------------


def _ratify_draft(monkeypatch: pytest.MonkeyPatch, status: str = "RATIFIED") -> None:
    monkeypatch.setattr(worker_cli.reader_draft, "POLICY_STATUS", status)


@pytest.mark.parametrize("environment", [None, ""])
def test_worker_cli_table_reader_draft_unset_or_empty_environment_is_unset(
    monkeypatch: pytest.MonkeyPatch, environment: str | None
) -> None:
    _set_switches(
        monkeypatch,
        {} if environment is None else {"UNFLATTEN_TABLE_READER_DRAFT": environment},
    )
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).table_reader_draft is None


def test_worker_cli_table_reader_draft_flag_overrides_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_switches(monkeypatch, {"UNFLATTEN_TABLE_READER_DRAFT": "on"})
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).table_reader_draft == "on"
    argv = [*_MINIMAL_WORKER_ARGV, "--table-reader-draft", "off"]
    assert worker_cli._parser().parse_args(argv).table_reader_draft == "off"


def test_worker_cli_table_reader_draft_unset_proposed_policy_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ratify_draft(monkeypatch, "PROPOSED")
    seen = _load_bundle(tmp_path, monkeypatch, _one_package_identities())
    assert len(seen["attached"]) == 1
    assert seen["reader_kwargs"] == [{}]


@pytest.mark.parametrize(
    "argv, environment, expected",
    [
        ((), {}, [{"draft": True}]),
        ((), {"UNFLATTEN_TABLE_READER_DRAFT": ""}, [{"draft": True}]),
        (("--table-reader-draft", "on"), {}, [{"draft": True}]),
        (("--table-reader-draft", "off"), {}, [{}]),
        ((), {"UNFLATTEN_TABLE_READER_DRAFT": "off"}, [{}]),
        (("--table-reader", "off"), {}, []),
    ],
)
def test_worker_cli_table_reader_draft_ratified_one_package_bundle_follows_the_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...], environment: dict[str, str], expected: list,
) -> None:
    _ratify_draft(monkeypatch)
    seen = _load_bundle(
        tmp_path, monkeypatch, _one_package_identities(), *argv, environment=environment
    )
    assert seen["reader_kwargs"] == expected


@pytest.mark.parametrize(
    "environment, argv",
    [("on", []), (None, ["--table-reader-draft", "on"]), ("yes", [])],
)
def test_worker_cli_table_reader_draft_on_proposed_policy_refuses_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    environment: str | None, argv: list[str],
) -> None:
    """`on` while the policy is PROPOSED, and an invalid environment value."""
    _ratify_draft(monkeypatch, "PROPOSED")
    _set_switches(
        monkeypatch,
        {} if environment is None else {"UNFLATTEN_TABLE_READER_DRAFT": environment},
    )
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(ValueError, match="UNFLATTEN_TABLE_READER_DRAFT"):
        worker_cli.main(_main_argv(tmp_path, *argv))
    assert calls == []


@pytest.mark.parametrize(
    "identities, argv",
    [
        (dict, ()),
        (_compressor_identities, ()),
        (_one_package_identities, ("--table-reader", "off")),
    ],
)
def test_worker_cli_table_reader_draft_on_without_reader_refuses_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identities, argv: tuple[str, ...]
) -> None:
    _ratify_draft(monkeypatch)
    seen: dict = {}
    with pytest.raises(ConfigurationRefused, match="--table-reader-draft on") as excinfo:
        _load_bundle(
            tmp_path, monkeypatch, identities(), *argv,
            "--table-reader-draft", "on", seen=seen,
        )
    assert "table reader" in str(excinfo.value)
    assert seen == {"attached": [], "reader_kwargs": []}


@pytest.mark.parametrize(
    "argv, expected",
    [((), False), (("--table-reader-draft", "off"), False), (("--table-reader-draft", "on"), True)],
)
def test_worker_cli_table_reader_draft_weights_reader_is_on_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...], expected: bool
) -> None:
    _ratify_draft(monkeypatch)
    _set_switches(monkeypatch, {})
    weights = tmp_path / "final.pt"
    weights.write_bytes(b"w")
    captured = _drive_main_past_the_load(
        tmp_path, monkeypatch, None, None,
        extra_argv=("--table-reader-weights", str(weights), *argv),
    )
    assert captured["table_reader"].draft is expected


def test_worker_cli_table_reader_draft_on_passes_a_bundle_load_with_reader_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ratify_draft(monkeypatch)
    weights = tmp_path / "final.pt"
    weights.write_bytes(b"w")
    seen = _load_bundle(
        tmp_path, monkeypatch, {}, "--table-reader-weights", str(weights),
        "--table-reader-draft", "on",
    )
    assert seen["attached"] == []  # main() builds that reader


@pytest.mark.parametrize("status, expected", [("PROPOSED", "off"), ("RATIFIED", "on")])
def test_worker_cli_table_reader_draft_is_logged_at_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    status: str, expected: str,
) -> None:
    _ratify_draft(monkeypatch, status)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        _load_bundle(tmp_path, monkeypatch, _one_package_identities())
    assert f"table_reader_draft={expected}" in caplog.text


# --- table-repair.v0: --table-repair (PROPOSED: off) ------------------------------------------


def _ratify_repair(monkeypatch: pytest.MonkeyPatch, status: str = "RATIFIED") -> None:
    monkeypatch.setattr(worker_cli.trp, "POLICY_STATUS", status)


def _weights_argv(tmp_path: Path, *flags: str) -> list[str]:
    argv: list[str] = []
    for flag in flags:
        path = tmp_path / f"{flag.strip('-')}.pt"
        path.write_bytes(b"w")
        argv += [flag, str(path)]
    return argv


@pytest.mark.parametrize("environment", [None, ""])
def test_worker_table_repair_unset_or_empty_environment_is_unset(
    monkeypatch: pytest.MonkeyPatch, environment: str | None
) -> None:
    _set_switches(
        monkeypatch, {} if environment is None else {"UNFLATTEN_TABLE_REPAIR": environment}
    )
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).table_repair is None


def test_worker_table_repair_flag_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_switches(monkeypatch, {"UNFLATTEN_TABLE_REPAIR": "on"})
    assert worker_cli._parser().parse_args(_MINIMAL_WORKER_ARGV).table_repair == "on"
    argv = [*_MINIMAL_WORKER_ARGV, "--table-repair", "off"]
    assert worker_cli._parser().parse_args(argv).table_repair == "off"


@pytest.mark.parametrize(
    "environment, argv",
    [("on", []), (None, ["--table-repair", "on"]), ("yes", [])],
)
def test_worker_table_repair_on_while_proposed_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    environment: str | None, argv: list[str],
) -> None:
    """`on` while the policy is PROPOSED, and an invalid environment value."""
    _ratify_repair(monkeypatch, "PROPOSED")
    _set_switches(
        monkeypatch, {} if environment is None else {"UNFLATTEN_TABLE_REPAIR": environment}
    )
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(ValueError, match="UNFLATTEN_TABLE_REPAIR"):
        worker_cli.main(_main_argv(tmp_path, *argv))
    assert calls == []


@pytest.mark.parametrize(
    "identities, argv, weights",
    [
        (dict, (), ()),
        (_compressor_identities, (), ()),
        (dict, (), ("--table-reader-weights",)),  # a reader, no layout expert
        (_one_package_identities, ("--table-reader", "off"), ()),
    ],
)
def test_worker_table_repair_without_expert_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identities, argv, weights
) -> None:
    """`on` needs both a table reader and a layout expert."""
    _ratify_repair(monkeypatch)
    seen: dict = {}
    with pytest.raises(ConfigurationRefused, match="--table-repair on") as excinfo:
        _load_bundle(
            tmp_path, monkeypatch, identities(), *argv, *_weights_argv(tmp_path, *weights),
            "--table-repair", "on", seen=seen,
        )
    assert "layout expert" in str(excinfo.value)
    assert seen == {"attached": [], "reader_kwargs": []}


def test_worker_table_repair_on_with_reader_and_expert_weights_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ratify_repair(monkeypatch)
    seen = _load_bundle(
        tmp_path, monkeypatch, {},
        *_weights_argv(tmp_path, "--table-reader-weights", "--layout-expert-weights"),
        "--table-repair", "on",
    )
    # not a bundle default: the worker gets the explicit switch (tested below)
    assert seen["_loaded"].model.table_repair_default is False


@pytest.mark.parametrize(
    "status, argv, environment, expected",
    [
        ("RATIFIED", (), {}, True),
        ("RATIFIED", (), {"UNFLATTEN_TABLE_REPAIR": ""}, True),
        ("PROPOSED", (), {}, False),
        ("RATIFIED", ("--table-reader", "off"), {}, False),
    ],
)
def test_worker_one_package_ratified_turns_table_repair_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    status: str, argv: tuple[str, ...], environment: dict[str, str], expected: bool,
) -> None:
    _ratify_repair(monkeypatch, status)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        seen = _load_bundle(
            tmp_path, monkeypatch, _one_package_identities(), *argv, environment=environment
        )
    assert seen["_loaded"].model.table_repair_default is expected
    assert f"table_repair={'on' if expected else 'off'}" in caplog.text


@pytest.mark.parametrize("identities", [dict, _compressor_identities])
def test_worker_old_bundle_table_repair_stays_off_when_ratified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identities
) -> None:
    _ratify_repair(monkeypatch)
    seen = _load_bundle(tmp_path, monkeypatch, identities())
    assert seen["_loaded"].model.table_repair_default is False


@pytest.mark.parametrize(
    "environment, argv, expected",
    [
        ({}, (), None),
        ({"UNFLATTEN_TABLE_REPAIR": "off"}, (), False),
        ({}, ("--table-repair", "off"), False),
        ({}, ("--table-repair", "on"), True),
    ],
)
def test_worker_one_package_explicit_off_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str], argv: tuple[str, ...], expected: bool | None,
) -> None:
    """The worker gets the switch as given; only unset leaves it to the bundle's default."""
    _ratify_repair(monkeypatch)
    _set_switches(monkeypatch, environment)
    captured = _drive_main_past_the_load(tmp_path, monkeypatch, None, None, extra_argv=argv)
    assert captured["table_repair"] is expected


# --- the drafter a bundle carries (RFC005-ERRATA-021, PROPOSED) ----------------------------------


def _drafter_identities() -> dict:
    return {**_one_package_identities(), "drafter": {"weights_sha256": "d" * 64}}


def _drafter_args(*extra: str):
    return worker_cli._parser().parse_args([*_MINIMAL_WORKER_ARGV, *extra])


def _record_attach(monkeypatch: pytest.MonkeyPatch, error: Exception | None = None) -> list:
    calls: list = []

    def attach(runtime, weights, *, manifest):
        calls.append((weights, manifest["identities"]["drafter"]))
        if error is not None:
            raise error
        return types.SimpleNamespace(
            kv_cache_mode="static_graph", speculator="ngram+dflash2",
            visual_compressor_identity=runtime.visual_compressor_identity,
            kv_cache_effective=lambda: "static_graph",
            drafter=types.SimpleNamespace(weights_sha256="sha256:" + "abcdef012345" + "0" * 52),
        )

    monkeypatch.setattr(worker_cli, "attach_bundle_drafter", attach)
    return calls


@pytest.mark.parametrize("status, drafter, expected", [
    ("PROPOSED", True, "ngram"),
    ("RATIFIED", True, "ngram+dflash2"),
    ("RATIFIED", False, "ngram"),
])
def test_bundle_defaults_drafter_policy_decides_the_unset_speculator(
    monkeypatch: pytest.MonkeyPatch, status: str, drafter: bool, expected: str
) -> None:
    _set_switches(monkeypatch, {})
    monkeypatch.setattr(worker_cli.dflash2, "POLICY_STATUS", status)

    speculator = worker_cli._bundle_defaults(_drafter_args(), one_package=True, drafter=drafter)[0]

    assert speculator == expected


@pytest.mark.parametrize("value", ["off", "ngram"])
def test_bundle_defaults_explicit_value_wins_over_drafter(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    _set_switches(monkeypatch, {})
    monkeypatch.setattr(worker_cli.dflash2, "POLICY_STATUS", "RATIFIED")

    args = _drafter_args("--speculator", value)

    assert worker_cli._bundle_defaults(args, one_package=True, drafter=True)[0] == value


def test_load_variant_proposed_drafter_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = _record_attach(monkeypatch)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        seen = _load_bundle(tmp_path, monkeypatch, _drafter_identities())
    assert seen["speculator"] == "ngram"
    assert calls == []
    assert "drafter=none" in caplog.text


def test_load_variant_ratified_drafter_attached_and_named_in_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(worker_cli.dflash2, "POLICY_STATUS", "RATIFIED")
    calls = _record_attach(monkeypatch)
    with caplog.at_level("INFO", logger=worker_cli.LOGGER.name):
        seen = _load_bundle(tmp_path, monkeypatch, _drafter_identities())
    # the runtime is loaded with ngram and the drafter attached to it
    assert seen["speculator"] == "ngram"
    assert calls == [
        (tmp_path / "bundle" / "drafter" / "drafter.weights.pt", {"weights_sha256": "d" * 64})
    ]
    assert "speculator=ngram+dflash2" in caplog.text
    assert "drafter=abcdef012345" in caplog.text


@pytest.mark.parametrize("value", ["off", "ngram"])
def test_load_variant_explicit_speculator_leaves_the_drafter_unloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setattr(worker_cli.dflash2, "POLICY_STATUS", "RATIFIED")
    calls = _record_attach(monkeypatch)
    seen = _load_bundle(tmp_path, monkeypatch, _drafter_identities(), "--speculator", value)
    assert seen["speculator"] == value
    assert calls == []


@pytest.mark.parametrize(
    "argv, environment",
    [
        (("--speculator", "ngram+dflash2"), {}),
        ((), {"UNFLATTEN_SPECULATOR": "ngram+dflash2"}),
    ],
)
def test_main_hybrid_while_proposed_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...], environment: dict[str, str],
) -> None:
    _set_switches(monkeypatch, environment)
    calls = _record_sandbox_calls(monkeypatch)
    with pytest.raises(ValueError, match="bundle-drafter.v0 is PROPOSED"):
        worker_cli.main(_main_argv(tmp_path, *argv))
    assert calls == []


def test_main_accepts_hybrid_once_ratified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_switches(monkeypatch, {})
    monkeypatch.delenv("UNFLATTEN_LOOP_GUARD", raising=False)
    monkeypatch.delenv("UNFLATTEN_KV_CACHE_MODE", raising=False)
    monkeypatch.setattr(worker_cli.dflash2, "POLICY_STATUS", "RATIFIED")
    _record_sandbox_calls(monkeypatch)
    with pytest.raises(_Stop):
        worker_cli.main(_main_argv(tmp_path, "--speculator", "ngram+dflash2"))


def test_load_variant_hybrid_without_drafter_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_cli.dflash2, "POLICY_STATUS", "RATIFIED")
    calls = _record_attach(monkeypatch)
    seen: dict = {}
    with pytest.raises(worker_cli.ConfigurationRefused, match="carries no drafter"):
        _load_bundle(
            tmp_path, monkeypatch, _one_package_identities(),
            "--speculator", "ngram+dflash2", seen=seen,
        )
    assert seen == {"attached": [], "reader_kwargs": []}  # before the model is loaded
    assert calls == []


@pytest.mark.parametrize("error_name", [
    "DflashDrafterStale", "RehearsalCheckpointRefused", "Dflash2CheckpointInvalid",
])
def test_load_variant_drafter_refused_names_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_name: str
) -> None:
    error = getattr(worker_cli.dflash2, error_name)
    monkeypatch.setattr(worker_cli.dflash2, "POLICY_STATUS", "RATIFIED")
    _record_attach(monkeypatch, error("another decode policy"))
    with pytest.raises(worker_cli.ConfigurationRefused, match="--speculator ngram") as excinfo:
        _load_bundle(tmp_path, monkeypatch, _drafter_identities())
    assert "another decode policy" in str(excinfo.value)


# --- the settings page's speed-up choice ------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "locked"), [((), False), (("--speculator", "off"), True)]
)
def test_load_variant_explicit_speculator_locks_the_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...], locked: bool
) -> None:
    models: list = []

    _capture_load_candidate_runtime_kwargs(
        tmp_path, monkeypatch, extra_argv=argv, models=models
    )

    assert models[0].speculator_locked is locked


@pytest.mark.parametrize("resident", ["moe", "dense", "none"])
def test_publish_model_state_resident_model_publishes_speculator_state(
    monkeypatch: pytest.MonkeyPatch, resident: str
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runtime = SimpleNamespace(
        speculator="ngram",
        drafter=None,
        kv_cache_mode="static_graph",
        decode_policy=SimpleNamespace(prefill_chunk_tokens=None, loop_guard="v2"),
        model=SimpleNamespace(sparse_adapter=object() if resident == "moe" else None),
    )
    model = None if resident == "none" else DiagnosticModelRuntime(runtime)
    written: dict = {}
    writer = object()
    jobs = SimpleNamespace(
        publish_speculator_state=lambda fence, state, *, now: written.update(
            {"speculator_state": state} if fence is writer else {}
        )
    )

    worker_cli._publish_model_state(jobs, writer, "cuda:0", None, model=model)

    assert written == {
        "speculator_state": {
            "default": "ngram", "locked": False, "choices": ["off", "ngram"]
        }
        if resident == "moe"
        else None
    }
