from __future__ import annotations

import contextlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from unflatten.eval import sealed_pages as sealed
from unflatten.model import loop_cut
from unflatten.model.node_lifecycle import NodeState
from unflatten.model.prediction_ir import RawDocumentHypothesis
from unflatten.service import contracts
from unflatten.service import docx_stage as ds
from unflatten.table_reader.runtime import TableReader


def _fake_runtime(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "tokenizer": object(),
        "decode_policy": SimpleNamespace(
            typed_decode=True, region_decode=True, loop_guard="v2", max_steps=4608,
            selection_policy_hash="sha256:selection", prefill_chunk_tokens=None,
        ),
        "eval_cache_identity": {"dataset_release_root_hash": "sha256:release"},
        "component_lock_hash": "sha256:lock",
        "selection_policy_hash": "sha256:selection",
        "vocabulary": object(),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class TestInMemoryRasterSource:
    def test_serves_the_pinned_bundle_at_page_zero(self) -> None:
        source = ds.InMemoryRasterSource("job_abc", b"png-bytes")
        assert source.read("job_abc", 0) == b"png-bytes"

    def test_refuses_a_foreign_bundle_id(self) -> None:
        source = ds.InMemoryRasterSource("job_abc", b"png-bytes")
        with pytest.raises(ValueError, match="foreign bundle"):
            source.read("job_other", 0)

    def test_refuses_a_nonzero_page_index(self) -> None:
        source = ds.InMemoryRasterSource("job_abc", b"png-bytes")
        with pytest.raises(ValueError, match="page at index 0"):
            source.read("job_abc", 1)

    def test_refuses_a_bool_page_index(self) -> None:
        source = ds.InMemoryRasterSource("job_abc", b"png-bytes")
        with pytest.raises(ValueError, match="page at index 0"):
            source.read("job_abc", True)


class TestDiagnosticDocxCapability:
    def test_true_when_every_member_present(self) -> None:
        assert ds.diagnostic_docx_capability(_fake_runtime()) is True

    @pytest.mark.parametrize(
        "overrides",
        [
            {"tokenizer": None},
            {"eval_cache_identity": {}},
            {"component_lock_hash": ""},
            {"selection_policy_hash": ""},
        ],
    )
    def test_false_when_a_member_is_flipped(self, overrides: dict[str, object]) -> None:
        assert ds.diagnostic_docx_capability(_fake_runtime(**overrides)) is False

    @pytest.mark.parametrize(
        "decode_policy",
        [
            SimpleNamespace(typed_decode=False, region_decode=True, loop_guard="v2"),
            SimpleNamespace(typed_decode=True, region_decode=False, loop_guard="v2"),
            SimpleNamespace(typed_decode=True, region_decode=True, loop_guard="v1"),
            SimpleNamespace(typed_decode=True, region_decode=True, loop_guard=None),
        ],
    )
    def test_false_when_decode_policy_member_is_flipped(self, decode_policy) -> None:
        assert ds.diagnostic_docx_capability(_fake_runtime(decode_policy=decode_policy)) is False

    @pytest.mark.parametrize("policy_module", ["tgg", "hd", "tg", "sd", "rim"])
    def test_false_when_any_applied_policy_status_is_not_ratified(
        self, monkeypatch: pytest.MonkeyPatch, policy_module: str
    ) -> None:
        """DEC-044 Dodatok B: a PROPOSED policy must never ship -- readiness
        is the conjunction over EVERY policy the service applies."""
        monkeypatch.setattr(getattr(ds, policy_module), "POLICY_STATUS", "PROPOSED")
        assert ds.diagnostic_docx_capability(_fake_runtime()) is False

    def test_diagnostic_docx_capability_proposed_multi_page_only_policy_returns_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        extra = SimpleNamespace(POLICY_ID="multi-only.v0", POLICY_STATUS="PROPOSED")
        monkeypatch.setattr(ds, "MULTI_PAGE_CHAIN_POLICIES", (*ds.MULTI_PAGE_CHAIN_POLICIES, extra))
        assert ds.diagnostic_docx_capability(_fake_runtime()) is False

    def test_diagnostic_docx_capability_ratified_multi_page_only_policy_returns_true(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        extra = SimpleNamespace(POLICY_ID="multi-only.v0", POLICY_STATUS="RATIFIED")
        monkeypatch.setattr(ds, "MULTI_PAGE_CHAIN_POLICIES", (*ds.MULTI_PAGE_CHAIN_POLICIES, extra))
        assert ds.diagnostic_docx_capability(_fake_runtime()) is True

    def test_service_applies_exactly_the_ratified_chain_policies(self) -> None:
        assert [m.POLICY_ID for m in ds.SERVICE_CHAIN_POLICIES] == [
            "table-grid-from-geometry.v0",
            "headless-defaults.v0",
            "run-typography-snap.v0",
            "image-region-snap.v0",
            "tab-stops-from-regions.v0",
            "table-geometry.v0",
            "story-kind-dedup.v0",
            "leader-fill.v1",
            "recovered-image-materialization.v0",
        ]
        assert all(m.POLICY_STATUS == "RATIFIED" for m in ds.SERVICE_CHAIN_POLICIES)

    def test_false_rather_than_raise_on_a_missing_attribute(self) -> None:
        assert ds.diagnostic_docx_capability(SimpleNamespace()) is False

    def test_true_under_the_loop_guard_v3_worker_override(self) -> None:
        """DEC-055: v3 wraps v2 unchanged, so a `--loop-guard v3` worker keeps
        the diagnostic Word output."""
        policy = SimpleNamespace(typed_decode=True, region_decode=True, loop_guard="v3")
        assert ds.diagnostic_docx_capability(_fake_runtime(decode_policy=policy)) is True


class TestLoopGuardDetail:
    def test_none_when_no_loop_guard_issue_and_no_chunking(self) -> None:
        assert ds._loop_guard_detail(()) is None

    def test_none_when_prefill_chunk_tokens_explicitly_none(self) -> None:
        assert ds._loop_guard_detail((), prefill_chunk_tokens=None) is None

    def test_prefill_chunk_tokens_alone_produces_a_detail(self) -> None:
        import json

        detail = ds._loop_guard_detail((), prefill_chunk_tokens=1024)
        assert json.loads(detail) == {"prefill_chunk_tokens": 1024}

    def test_loop_guard_issue_alone_is_unchanged_by_the_new_parameter(self) -> None:
        import json

        issues = ({"kind": "loop_guard_v1", "counters": {"ban_tab": 2}},)
        detail = ds._loop_guard_detail(issues)
        assert json.loads(detail) == {
            "loop_guard": "v1",
            "loop_guard_counters": {"ban_tab": 2},
        }

    def test_loop_guard_v3_issue_names_the_policy_and_arm(self) -> None:
        import json

        issues = (
            {
                "kind": "loop_guard_v3",
                "counters": {"unit_cap": 1},
                "policy_sha256": "sha256:v3",
                "arm": "r1",
                "caps_sha256": "sha256:caps",
                "interventions": [{"step": 18, "rule": "unit_cap"}],
            },
        )
        assert json.loads(ds._loop_guard_detail(issues)) == {
            "loop_guard": "v3",
            "loop_guard_counters": {"unit_cap": 1},
            "loop_guard_v3_policy_sha256": "sha256:v3",
            "loop_guard_v3_arm": "r1",
            "loop_guard_caps_sha256": "sha256:caps",
            "loop_guard_interventions": [{"step": 18, "rule": "unit_cap"}],
        }

    def test_speculator_provenance_is_added_when_given(self) -> None:
        import json

        provenance = {"speculator": "ngram-grammar-walk.v0", "verify_width": 8}
        detail = ds._loop_guard_detail((), speculator=provenance)
        assert json.loads(detail) == {"speculator": provenance}

    def test_speculator_none_leaves_the_detail_unchanged(self) -> None:
        issues = ({"kind": "loop_guard_v1", "counters": {"ban_tab": 2}},)
        assert ds._loop_guard_detail(issues, speculator=None) == ds._loop_guard_detail(issues)
        assert ds._loop_guard_detail((), speculator=None) is None

    def test_loop_guard_issue_and_prefill_chunk_tokens_both_present(self) -> None:
        import json

        issues = ({"kind": "loop_guard_v1", "counters": {"ban_tab": 2}},)
        detail = ds._loop_guard_detail(issues, prefill_chunk_tokens=512)
        assert json.loads(detail) == {
            "loop_guard": "v1",
            "loop_guard_counters": {"ban_tab": 2},
            "prefill_chunk_tokens": 512,
        }


def _page(prediction_ir_hash: str = "sha256:ir") -> SimpleNamespace:
    return SimpleNamespace(prediction_ir_hash=prediction_ir_hash, node_states=())


def _row(
    *,
    page_outcome: str,
    envelope: object | None = None,
    policy_counts: dict | None = None,
    geometry_counts: dict | None = None,
    story_dedup_counts: dict | None = None,
    leader_fill_counts: dict | None = None,
    recovered_image_counts: dict | None = None,
    run_typography_snap_counts: dict | None = None,
    image_region_snap_counts: dict | None = None,
    tab_stops_counts: dict | None = None,
    leader_fill_v1_counts: dict | None = None,
    table_grid_geometry_counts: dict | None = None,
    profile: str | None = "word-core-v0",
) -> SimpleNamespace:
    """A `ChainRow` stand-in with every policy the service applies switched
    on: `run.process_model_page` reports an applied policy as a dict (`{}`
    when it had nothing to edit), `None` only when it was off."""
    return SimpleNamespace(
        page_outcome=page_outcome,
        envelope=envelope,
        policy_counts=policy_counts if policy_counts is not None else {},
        geometry_counts=geometry_counts if geometry_counts is not None else {},
        story_dedup_counts=(
            story_dedup_counts if story_dedup_counts is not None else {}
        ),
        leader_fill_counts=leader_fill_counts if leader_fill_counts is not None else {},
        recovered_image_counts=(
            recovered_image_counts if recovered_image_counts is not None else {}
        ),
        run_typography_snap_counts=(
            run_typography_snap_counts if run_typography_snap_counts is not None else {}
        ),
        image_region_snap_counts=(
            image_region_snap_counts if image_region_snap_counts is not None else {}
        ),
        tab_stops_counts=tab_stops_counts if tab_stops_counts is not None else {},
        leader_fill_v1_counts=(
            leader_fill_v1_counts if leader_fill_v1_counts is not None else {}
        ),
        table_grid_geometry_counts=(
            table_grid_geometry_counts if table_grid_geometry_counts is not None else {}
        ),
        profile=profile,
    )


def _envelope(
    *, ast_status: str, renderer_status: str, docx_path: Path | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        axes=SimpleNamespace(ast_status=ast_status),
        renderer=SimpleNamespace(status=renderer_status, docx_path=docx_path),
    )


def _kwargs(tmp_path: Path, **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "raw": SimpleNamespace(issues=()),
        "prepared": SimpleNamespace(visual_features=None),
        "png_bytes": b"png",
        "runtime": _fake_runtime(),
        "job_id": "job_abc",
        "work_dir": tmp_path,
        "max_docx_bytes": 1_000_000,
        "expected_prediction_ir_hash": "sha256:ir",
    }
    values.update(overrides)
    return values


class TestBuildDiagnosticDocx:
    def test_success_reads_bytes_and_reports_ratified_chain(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docx_path = tmp_path / "out.docx"
        docx_path.write_bytes(b"docx-bytes")
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
                ),
                policy_counts={"default:run:/style/font_family": 1},
                geometry_counts={"table_geometry:tblw_from_grid": 1},
                recovered_image_counts={},
                profile="word-visual-v1",
            ),
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.produced is True
        assert result.docx_bytes == b"docx-bytes"
        assert result.reason_codes == ("HEADLESS_DEFAULTS_V0_APPLIED",)
        assert result.docx_chain == {
            "policy_id": "headless-defaults.v0",
            "policy_status": "RATIFIED",
            "page_outcome": "terminated",
            "policy_counts": {"default:run:/style/font_family": 1},
            "policies": [
                {
                    "policy_id": "table-grid-from-geometry.v0",
                    "policy_status": "RATIFIED",
                    "counts": {},
                },
                {
                    "policy_id": "headless-defaults.v0",
                    "policy_status": "RATIFIED",
                    "counts": {"default:run:/style/font_family": 1},
                },
                {
                    "policy_id": "run-typography-snap.v0",
                    "policy_status": "RATIFIED",
                    "counts": {},
                },
                {
                    "policy_id": "image-region-snap.v0",
                    "policy_status": "RATIFIED",
                    "counts": {},
                },
                {
                    "policy_id": "tab-stops-from-regions.v0",
                    "policy_status": "RATIFIED",
                    "counts": {},
                },
                {
                    "policy_id": "table-geometry.v0",
                    "policy_status": "RATIFIED",
                    "counts": {"table_geometry:tblw_from_grid": 1},
                },
                {
                    "policy_id": "story-kind-dedup.v0",
                    "policy_status": "RATIFIED",
                    "counts": {},
                },
                {
                    "policy_id": "leader-fill.v1",
                    "policy_status": "RATIFIED",
                    "counts": {},
                },
                {
                    "policy_id": "recovered-image-materialization.v0",
                    "policy_status": "RATIFIED",
                    "counts": {},
                },
            ],
            "profile": "word-visual-v1",
            "ast_status": "strict_valid",
            "renderer_status": "render_ready",
        }

    def test_seal_page_detail_carries_prefill_chunk_tokens_from_the_runtime(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """W0-11: a job decoded with chunked prefill must be distinguishable
        from one decoded without it -- `runtime.decode_policy.
        prefill_chunk_tokens` reaches `seal_page`'s `detail`."""
        import json

        seen: dict[str, object] = {}

        def _capture_seal_page(**kwargs):
            seen.update(kwargs)
            return _page()

        monkeypatch.setattr(ds, "seal_page", _capture_seal_page)
        docx_path = tmp_path / "out.docx"
        docx_path.write_bytes(b"docx-bytes")
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
                ),
            ),
        )
        runtime = _fake_runtime(
            decode_policy=SimpleNamespace(
                typed_decode=True, region_decode=True, loop_guard="v2", max_steps=4608,
                selection_policy_hash="sha256:selection", prefill_chunk_tokens=1024,
            )
        )
        ds.build_diagnostic_docx(**_kwargs(tmp_path, runtime=runtime))
        assert json.loads(seen["detail"])["prefill_chunk_tokens"] == 1024

    @pytest.mark.parametrize("with_attrs", [True, False])
    def test_seal_page_uses_the_runtime_decode_fn_identity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_attrs: bool
    ) -> None:
        import json

        seen: dict[str, object] = {}

        def _capture_seal_page(**kwargs):
            seen.update(kwargs)
            return _page()

        monkeypatch.setattr(ds, "seal_page", _capture_seal_page)
        docx_path = tmp_path / "out.docx"
        docx_path.write_bytes(b"docx-bytes")
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
                ),
            ),
        )
        provenance = {"speculator": "ngram-grammar-walk.v0"}
        extra = {}
        if with_attrs:
            extra["candidate_runtime"] = SimpleNamespace(
                decode_fn_identity="speculative_decode_free_running[x;y]",
                speculator_provenance=provenance,
            )
        runtime = _fake_runtime(**extra)
        ds.build_diagnostic_docx(**_kwargs(tmp_path, runtime=runtime))
        if with_attrs:
            assert seen["decode_fn_identity"] == "speculative_decode_free_running[x;y]"
            assert json.loads(seen["detail"])["speculator"] == provenance
        else:
            assert seen["decode_fn_identity"] == "decode_free_running"
            assert seen["detail"] is None

    def test_chain_runs_with_every_service_policy_switched_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DEC-044 Dodatok B/D, DEC-077, DEC-088: the service has ONE ratified chain --
        all nine opt-in policies on, never per request; leader-fill.v1 in place of v0."""
        seen: list[dict[str, object]] = []

        def _capture(page, **kwargs):
            seen.append(kwargs)
            return _row(page_outcome="max_steps_exceeded")

        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(ds, "process_model_page", _capture)
        ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert len(seen) == 1
        assert seen[0]["table_grid_from_geometry"] is True
        assert seen[0]["headless_defaults"] is True
        assert seen[0]["run_typography_snap"] is True
        assert seen[0]["image_region_snap"] is True
        assert seen[0]["tab_stops_from_regions"] is True
        assert seen[0]["table_geometry"] is True
        assert seen[0]["story_dedup"] is True
        assert seen[0]["leader_fill_v1"] is True
        assert "leader_fill" not in seen[0]  # v0 is not requested alongside v1
        assert seen[0]["recovered_image_materialization"] is True

    @pytest.mark.parametrize(
        "row_overrides",
        [
            {"policy_counts": None},
            {"geometry_counts": None},
            {"story_dedup_counts": None},
            {"leader_fill_v1_counts": None},
            {"recovered_image_counts": None},
            {"run_typography_snap_counts": None},
            {"image_region_snap_counts": None},
            {"tab_stops_counts": None},
            {"table_grid_geometry_counts": None},
        ],
    )
    def test_requested_policy_that_did_not_run_is_a_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row_overrides: dict
    ) -> None:
        """`None` on a `ChainRow` means "policy off" (`run.py`). The service
        requested it, so `None` is a broken chain -- never reported as "ran
        with nothing to edit"."""
        docx_path = tmp_path / "out.docx"
        docx_path.write_bytes(b"docx-bytes")
        row = SimpleNamespace(
            page_outcome="terminated",
            envelope=_envelope(
                ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
            ),
            policy_counts={},
            geometry_counts={},
            story_dedup_counts={},
            leader_fill_counts={},
            leader_fill_v1_counts={},
            recovered_image_counts={},
            run_typography_snap_counts={},
            image_region_snap_counts={},
            tab_stops_counts={},
            table_grid_geometry_counts={},
            profile="word-core-v0",
        )
        for key, value in row_overrides.items():
            setattr(row, key, value)
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(ds, "process_model_page", lambda *_a, **_kw: row)
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.produced is False
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        assert result.docx_chain["error_class"] == "ValueError"

    def test_not_terminated_row_still_carries_policies_and_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="max_steps_exceeded",
                geometry_counts={"table_geometry:table_without_cells": 1},
            ),
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.reason_codes == ("DOCX_PAGE_NOT_TERMINATED",)
        assert "policy_counts" not in result.docx_chain  # empty headless counts stay omitted
        assert result.docx_chain["profile"] == "word-core-v0"
        assert [p["policy_id"] for p in result.docx_chain["policies"]] == [
            "table-grid-from-geometry.v0",
            "headless-defaults.v0",
            "run-typography-snap.v0",
            "image-region-snap.v0",
            "tab-stops-from-regions.v0",
            "table-geometry.v0",
            "story-kind-dedup.v0",
            "leader-fill.v1",
            "recovered-image-materialization.v0",
        ]
        assert result.docx_chain["policies"][1]["counts"] == {}
        assert result.docx_chain["policies"][5]["counts"] == {
            "table_geometry:table_without_cells": 1
        }
        # the table grid, the ERRATA-011 pre-assembly policies, story-dedup,
        # leader-fill.v1 and recovered-image found nothing to edit
        assert all(
            result.docx_chain["policies"][i]["counts"] == {} for i in (0, 2, 3, 4, 6, 7, 8)
        )

    def _approximation_row(self, tmp_path: Path, codes: dict, *, write: bool = True):
        if write:
            (tmp_path / "job_abc.docx").write_bytes(b"docx-bytes")
        return _row(
            page_outcome="terminated",
            envelope=SimpleNamespace(
                axes=SimpleNamespace(ast_status="strict_valid"),
                renderer=SimpleNamespace(
                    status="approximation_required", docx_path=None,
                    renderer_gate_report={"issue_codes_by_severity": codes},
                ),
            ),
            policy_counts={"default:run:/style/font_family": 1},
        )

    def test_font_substitution_only_is_published_with_its_reason(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Owner 2026-09-26 (DEC-044 Dodatok C): Calibri -> Carlito is a
        metric-compatible substitution; the diagnostic Word is published and
        the substitution is named, never hidden."""
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        row = self._approximation_row(tmp_path, {"warning": ["FONT_FALLBACK", "FONT_FALLBACK"]})
        monkeypatch.setattr(ds, "process_model_page", lambda *_a, **_kw: row)

        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))

        assert result.produced is True
        assert result.docx_bytes == b"docx-bytes"
        assert result.reason_codes == ("HEADLESS_DEFAULTS_V0_APPLIED", "DOCX_FONT_SUBSTITUTED")
        assert result.docx_chain["renderer_status"] == "approximation_required"
        assert result.docx_chain["renderer_approximations"] == ["FONT_FALLBACK"]

    @pytest.mark.parametrize(
        "codes",
        [
            {"warning": ["FONT_FALLBACK", "IMAGE_DOWNSAMPLED"]},
            {"warning": ["FONT_FALLBACK"], "error": ["TABLE_CLIPPED"]},
            {"warning": []},
            {},
        ],
    )
    def test_any_other_approximation_remains_withheld(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codes: dict
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        row = self._approximation_row(tmp_path, codes)
        monkeypatch.setattr(ds, "process_model_page", lambda *_a, **_kw: row)

        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))

        assert result.produced is False
        assert result.reason_codes == ("DOCX_RENDER_NOT_READY",)

    def test_font_substitution_without_the_written_file_is_withheld(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        row = self._approximation_row(tmp_path, {"warning": ["FONT_FALLBACK"]}, write=False)
        monkeypatch.setattr(ds, "process_model_page", lambda *_a, **_kw: row)

        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))

        assert result.produced is False
        assert result.reason_codes == ("DOCX_RENDER_NOT_READY",)

    def test_docx_read_error_is_a_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docx_path = tmp_path / "out.docx"
        docx_path.write_bytes(b"docx-bytes")
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
                ),
            ),
        )
        monkeypatch.setattr(Path, "read_bytes", lambda _path: (_ for _ in ()).throw(OSError("I/O")))

        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))

        assert result.produced is False
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        assert result.docx_chain["error_class"] == "OSError"

    @pytest.mark.parametrize("page_outcome", ["PageStreamInvalid", "AssemblyInvariantViolation"])
    def test_page_stream_invalid_outcomes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page_outcome: str
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page", lambda *_a, **_kw: _row(page_outcome=page_outcome)
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.produced is False
        assert result.docx_bytes is None
        assert result.reason_codes == ("DOCX_PAGE_STREAM_INVALID",)
        assert result.docx_chain["page_outcome"] == page_outcome

    def test_not_terminated_outcome(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page", lambda *_a, **_kw: _row(page_outcome="max_steps_exceeded")
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.reason_codes == ("DOCX_PAGE_NOT_TERMINATED",)

    def test_ast_not_strict(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(ast_status="failed", renderer_status="not_run"),
            ),
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.reason_codes == ("DOCX_AST_NOT_STRICT",)
        assert result.docx_chain["ast_status"] == "failed"

    def test_render_not_ready(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(ast_status="strict_valid", renderer_status="failed"),
            ),
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.reason_codes == ("DOCX_RENDER_NOT_READY",)

    def test_output_too_large(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        docx_path = tmp_path / "big.docx"
        docx_path.write_bytes(b"x" * 20)
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
                ),
            ),
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path, max_docx_bytes=10))
        assert result.produced is False
        assert result.reason_codes == ("DOCX_OUTPUT_TOO_LARGE",)

    def test_docx_path_outside_work_dir_is_a_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outside = tmp_path.parent / "outside.docx"
        outside.write_bytes(b"escaped")
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=outside
                ),
            ),
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.produced is False
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        outside.unlink()

    def test_runtime_error_is_caught_with_partial_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sealed_page = sealed.PageDecodeResult(
            document_bundle_id="job_abc",
            outcome="terminated",
            prediction_ir_hash="sha256:ir",
            node_states=(
                sealed.NodeStateProjection(
                    local_node_id="r1", slot_kind="opened_node", node_type="run",
                    parent_local_node_id=None, open_event_index=1,
                ),
                # A table with no cells: `table-geometry.v0` counts it, so the
                # P8 partial path must show the geometry policy's counts too.
                sealed.NodeStateProjection(
                    local_node_id="t1", slot_kind="opened_node", node_type="table",
                    parent_local_node_id=None, open_event_index=2,
                ),
            ),
        )
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: sealed_page)

        def _boom(*_a, **_kw):
            raise RuntimeError("builder exploded")

        monkeypatch.setattr(ds, "process_model_page", _boom)
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.produced is False
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        assert result.docx_chain["error_class"] == "RuntimeError"
        assert result.docx_chain["page_outcome"] == "error"
        assert result.docx_chain["policy_counts"]["default:run:/style/font_family"] == 1
        policies = {p["policy_id"]: p for p in result.docx_chain["policies"]}
        assert list(policies) == [
            "table-grid-from-geometry.v0",
            "headless-defaults.v0",
            "run-typography-snap.v0",
            "image-region-snap.v0",
            "tab-stops-from-regions.v0",
            "table-geometry.v0",
            "story-kind-dedup.v0",
            "leader-fill.v1",
            "recovered-image-materialization.v0",
        ]
        assert all(p["policy_status"] == "RATIFIED" for p in policies.values())
        assert policies["headless-defaults.v0"]["counts"] == result.docx_chain["policy_counts"]
        assert policies["table-geometry.v0"]["counts"] == {
            "table_geometry:table_without_cells": 1
        }
        # a table without cells is refused by the grid policy, counted
        assert policies["table-grid-from-geometry.v0"]["counts"] == {
            "table_grid_from_geometry:refused_no_cells": 1
        }
        # Story-dedup and recovered-image materialization both run on the
        # assembled document, which the failed chain never produced: on,
        # nothing edited.
        assert policies["story-kind-dedup.v0"]["counts"] == {}
        assert policies["leader-fill.v1"]["counts"] == {}
        assert policies["image-region-snap.v0"]["counts"] == {}
        assert policies["recovered-image-materialization.v0"]["counts"] == {}
        assert "profile" not in result.docx_chain

    def test_exception_before_seal_page_is_caught_without_partial_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(**_kw):
            raise ValueError("checkpoint bindings drifted")

        monkeypatch.setattr(ds, "seal_page", _boom)
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        assert result.docx_chain["error_class"] == "ValueError"
        assert "policy_counts" not in result.docx_chain
        assert "policies" not in result.docx_chain  # no page: no policy ever ran
        assert "profile" not in result.docx_chain

    def test_prediction_ir_hash_mismatch_is_a_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page("sha256:different"))
        called = []
        monkeypatch.setattr(
            ds, "process_model_page", lambda *_a, **_kw: called.append(True)
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        assert called == []  # the chain never ran once the hash disagreed


def test_build_diagnostic_docx_single_page_never_lists_section_geometry_snap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    def _capture(page, **kwargs):
        seen.update(kwargs)
        return _row(page_outcome="max_steps_exceeded")

    monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
    monkeypatch.setattr(ds, "process_model_page", _capture)
    result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
    assert "section_geometry_snap" not in seen
    assert "section-geometry-snap.v0" not in [
        p["policy_id"] for p in result.docx_chain["policies"]
    ]
    assert "section-geometry-snap.v0" not in [p.POLICY_ID for p in ds.SERVICE_CHAIN_POLICIES]


def _multi_row(
    *,
    page_outcome: str = "terminated",
    envelope: object | None = None,
    policy_counts: dict | None = None,
    geometry_counts: dict | None = None,
    story_dedup_counts: dict | None = None,
    profile: str | None = "word-core-v0",
    assembler_summary: dict | None = None,
    page_outcomes: tuple[str, ...] = ("terminated", "terminated"),
    image_region_snap_counts: dict | None = ...,  # type: ignore[assignment]
    recovered_image_counts: dict | None = ...,  # type: ignore[assignment]
    section_geometry_snap_counts: dict | None = ...,  # type: ignore[assignment]
) -> SimpleNamespace:
    return SimpleNamespace(
        page_outcome=page_outcome,
        section_geometry_snap_counts=(
            {} if section_geometry_snap_counts is ... else section_geometry_snap_counts
        ),
        envelope=envelope,
        policy_counts=policy_counts if policy_counts is not None else {},
        geometry_counts=geometry_counts if geometry_counts is not None else {},
        story_dedup_counts=story_dedup_counts if story_dedup_counts is not None else {},
        leader_fill_counts={},
        leader_fill_v1_counts={},
        run_typography_snap_counts={},
        tab_stops_counts={},
        table_grid_geometry_counts={},
        image_region_snap_counts=(
            {} if image_region_snap_counts is ... else image_region_snap_counts
        ),
        recovered_image_counts={} if recovered_image_counts is ... else recovered_image_counts,
        profile=profile,
        assembler_summary=assembler_summary,
        page_outcomes=page_outcomes,
    )


def _attempt(index: int, *, seconds: float = 1.0, accepted_tokens: tuple = (1, 2, 3)) -> object:
    return ds.PageAttempt(
        index=index, seconds=seconds,
        raw=SimpleNamespace(issues=(), accepted_tokens=accepted_tokens),
        prepared=SimpleNamespace(visual_features=None),
    )


class TestBuildDiagnosticDocxMulti:
    def test_requires_at_least_one_attempt(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="at least one page"):
            ds.build_diagnostic_docx_multi(
                [], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
                max_docx_bytes=1_000_000,
            )

    def test_success_reads_bytes_and_reports_two_succeeded_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docx_path = tmp_path / "out.docx"
        docx_path.write_bytes(b"multi-docx-bytes")
        seen_pages = []
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_pages",
            lambda pages, **_kw: (seen_pages.extend(pages), _multi_row(
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
                ),
                assembler_summary={"joins_accepted": 1, "joins_refused": 0, "refusal_codes": {}},
            ))[1],
        )

        result = ds.build_diagnostic_docx_multi(
            [_attempt(0, accepted_tokens=(1, 2)), _attempt(1, accepted_tokens=(1, 2, 3, 4))],
            runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path, max_docx_bytes=1_000_000,
        )

        assert result.produced is True
        assert result.docx_bytes == b"multi-docx-bytes"
        assert result.docx_chain["assembler"] == {
            "joins_accepted": 1, "joins_refused": 0, "refusal_codes": {},
        }
        assert len(seen_pages) == 2
        assert [p.state for p in result.pages] == ["succeeded", "succeeded"]
        assert [p.decode_steps for p in result.pages] == [2, 4]
        assert [p.index for p in result.pages] == [0, 1]

    def test_page_that_never_terminated_becomes_a_failed_placeholder_not_a_drop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docx_path = tmp_path / "out.docx"
        docx_path.write_bytes(b"bytes")
        seen_pages = []
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_pages",
            lambda pages, **_kw: (seen_pages.extend(pages), _multi_row(
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
                ),
            ))[1],
        )
        failed = ds.PageAttempt(index=1, seconds=0.5, error_code="MODEL_DECODE_MAX_STEPS")

        result = ds.build_diagnostic_docx_multi(
            [_attempt(0), failed], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000,
        )

        assert [p.state for p in result.pages] == ["succeeded", "failed"]
        assert result.pages[1].error_code == "MODEL_DECODE_MAX_STEPS"
        assert seen_pages[1].outcome == "MODEL_DECODE_MAX_STEPS"
        assert result.produced is True

    def test_seal_page_exception_fails_only_that_page(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docx_path = tmp_path / "out.docx"
        docx_path.write_bytes(b"bytes")

        def _seal_page(*, document_bundle_id: str, **_kw):
            if document_bundle_id.endswith("#1"):
                raise ValueError("boom")
            return _page()

        monkeypatch.setattr(ds, "seal_page", _seal_page)
        monkeypatch.setattr(
            ds,
            "process_model_pages",
            lambda pages, **_kw: _multi_row(
                envelope=_envelope(
                    ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
                ),
            ),
        )

        result = ds.build_diagnostic_docx_multi(
            [_attempt(0), _attempt(1)], runtime=_fake_runtime(), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000,
        )

        assert [p.state for p in result.pages] == ["succeeded", "failed"]
        assert result.pages[1].error_code == "DOCX_CHAIN_ERROR"
        assert result.produced is True

    def test_row_not_terminated_reports_docx_page_not_terminated_but_keeps_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_pages", lambda pages, **_kw: _multi_row(page_outcome="error")
        )

        result = ds.build_diagnostic_docx_multi(
            [_attempt(0), _attempt(1)], runtime=_fake_runtime(), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000,
        )

        assert result.produced is False
        assert result.reason_codes == ("DOCX_PAGE_NOT_TERMINATED",)
        assert len(result.pages) == 2

    @pytest.mark.parametrize("with_attrs", [True, False])
    def test_multi_page_seal_carries_speculator_provenance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_attrs: bool
    ) -> None:
        import json

        sealed_kwargs: list[dict] = []

        def _capture_seal_page(**kwargs):
            sealed_kwargs.append(kwargs)
            return _page()

        monkeypatch.setattr(ds, "seal_page", _capture_seal_page)
        monkeypatch.setattr(
            ds, "process_model_pages", lambda pages, **_kw: _multi_row(page_outcome="error")
        )
        provenance = {
            "speculator": "ngram-grammar-walk.v0",
            "drafter_target_compatibility_hash": "sha256:" + "7" * 64,
        }
        extra = {}
        if with_attrs:
            extra["candidate_runtime"] = SimpleNamespace(
                decode_fn_identity="speculative_decode_free_running[x;y]",
                speculator_provenance=provenance,
            )
        ds.build_diagnostic_docx_multi(
            [_attempt(0), _attempt(1)], runtime=_fake_runtime(**extra), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000,
        )
        assert len(sealed_kwargs) == 2
        for kwargs in sealed_kwargs:
            if with_attrs:
                assert kwargs["decode_fn_identity"] == "speculative_decode_free_running[x;y]"
                assert json.loads(kwargs["detail"])["speculator"] == provenance
            else:
                assert kwargs["decode_fn_identity"] == "decode_free_running"
                assert kwargs["detail"] is None

    def test_build_diagnostic_docx_multi_applies_ten_policies_in_chain_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen_kwargs: dict = {}

        def _process(pages, **kw):
            seen_kwargs.update(kw)
            return _multi_row(page_outcome="error")

        monkeypatch.setattr(ds, "process_model_pages", _process)

        result = ds.build_diagnostic_docx_multi(
            [_attempt(0)], runtime=_fake_runtime(), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000,
        )

        assert [p["policy_id"] for p in result.docx_chain["policies"]] == [
            "table-grid-from-geometry.v0", "headless-defaults.v0", "run-typography-snap.v0",
            "image-region-snap.v0", "tab-stops-from-regions.v0", "table-geometry.v0",
            "section-geometry-snap.v0", "story-kind-dedup.v0", "leader-fill.v1",
            "recovered-image-materialization.v0",
        ]
        assert seen_kwargs["section_geometry_snap"] is True
        assert seen_kwargs["image_region_snap"] is True
        assert seen_kwargs["recovered_image_materialization"] is True
        assert seen_kwargs["rasters"] == [None]

    def test_build_diagnostic_docx_multi_passes_rasters_aligned_with_none_for_failed_pages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _seal_page(*, document_bundle_id: str, **_kw):
            if document_bundle_id.endswith("#2"):
                raise ValueError("boom")
            return _page()

        monkeypatch.setattr(ds, "seal_page", _seal_page)
        seen: dict = {}

        def _process(pages, **kw):
            seen["pages"] = list(pages)
            seen["rasters"] = kw["rasters"]
            return _multi_row(page_outcome="error")

        monkeypatch.setattr(ds, "process_model_pages", _process)
        ok0 = ds.PageAttempt(
            index=0, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
            prepared=SimpleNamespace(visual_features=None), png_bytes=b"png0",
        )
        failed_decode = ds.PageAttempt(
            index=1, seconds=0.5, error_code="MODEL_DECODE_MAX_STEPS", png_bytes=None
        )
        seal_fails = ds.PageAttempt(
            index=2, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
            prepared=SimpleNamespace(visual_features=None), png_bytes=b"png2",
        )

        ds.build_diagnostic_docx_multi(
            [seal_fails, ok0, failed_decode], runtime=_fake_runtime(), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000,
        )

        assert seen["rasters"] == [b"png0", None, b"png2"]
        assert len(seen["rasters"]) == len(seen["pages"])

    def test_build_diagnostic_docx_multi_row_without_snap_counts_is_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds,
            "process_model_pages",
            lambda pages, **_kw: _multi_row(section_geometry_snap_counts=None),
        )

        result = ds.build_diagnostic_docx_multi(
            [_attempt(0)], runtime=_fake_runtime(), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000,
        )

        assert result.produced is False
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)

    @pytest.mark.parametrize("field", ["image_region_snap_counts", "recovered_image_counts"])
    def test_build_diagnostic_docx_multi_row_without_image_counts_is_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_pages", lambda pages, **_kw: _multi_row(**{field: None})
        )

        result = ds.build_diagnostic_docx_multi(
            [_attempt(0)], runtime=_fake_runtime(), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000,
        )

        assert result.produced is False
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)

    def test_ast_failure_reports_specific_codes_and_pointers(self) -> None:
        envelope = _envelope(ast_status="failed", renderer_status="not_run")
        envelope.ast = SimpleNamespace(failure_report={"issues": [
            {"code": "RESOURCE_SLOT_UNRESOLVED", "node_property_pointer": "/resource_ref"},
            {"code": "RESOURCE_SLOT_UNRESOLVED", "node_property_pointer": "/resource_ref"},
            {"code": "CANONICALIZATION_REFUSED", "ast_pointer": "/sections/0"},
        ]})
        chain = ds._docx_chain_from_row(_multi_row(envelope=envelope),
                                         policies=ds.MULTI_PAGE_CHAIN_POLICIES)
        assert chain["failure_codes"] == [
            "CANONICALIZATION_REFUSED|/sections/0", "RESOURCE_SLOT_UNRESOLVED|/resource_ref",
        ]

    def test_renderer_failure_reports_underlying_gate_codes(self) -> None:
        envelope = _envelope(ast_status="strict_valid", renderer_status="failed")
        envelope.renderer.failure_report = {"issues": [{
            "code": "RENDERER_GATE_FAILED", "node_property_pointer": None,
            "details": {"renderer_codes": ["TABLE_WIDTH_OVERFLOW", "LIMIT_EXCEEDED_NODES"]},
        }]}
        chain = ds._docx_chain_from_row(_multi_row(envelope=envelope),
                                        policies=ds.MULTI_PAGE_CHAIN_POLICIES)
        assert "TABLE_WIDTH_OVERFLOW|/" in chain["failure_codes"]
        assert "LIMIT_EXCEEDED_NODES|/" in chain["failure_codes"]


class _FakeReader:
    """A `TableReader` stand-in: records the pages it read, returns canned readings."""

    weights_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

    def __init__(self) -> None:
        self.read: list[tuple[object, bytes | None]] = []

    def read_page(self, page: object, png: bytes | None) -> tuple:
        from unflatten.table_reader import TableReading
        from unflatten.table_reader.crop import TableCrop

        self.read.append((page, png))
        crop = TableCrop("t0", (1, 2, 30, 40), "ruled", ())
        return (
            TableReading("t0", crop, "<table></table>", False, None),
            TableReading("t1", None, None, False, "OSError"),
        )


def _reader_row(**kw: object) -> SimpleNamespace:
    row = _row(**kw)  # type: ignore[arg-type]
    row.table_reader_counts = {"table_reader:replaced": 1}
    return row


def _ready_envelope(tmp_path: Path) -> SimpleNamespace:
    docx_path = tmp_path / "out.docx"
    docx_path.write_bytes(b"docx-bytes")
    return _envelope(
        ast_status="strict_valid", renderer_status="render_ready", docx_path=docx_path
    )


class TestTableReaderInDocxStage:
    def test_build_diagnostic_docx_without_reader_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(*_a, **kw):
            seen.update(kw)
            return _row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_page", _process)
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert result.produced is True
        assert "table_readings" not in seen
        assert "table_reader" not in result.docx_chain
        assert "table-reader-replace.v0" not in [
            p["policy_id"] for p in result.docx_chain["policies"]
        ]

    def test_build_diagnostic_docx_with_fake_reader_records_policy_and_readings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sealed_page = _page()
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: sealed_page)
        seen: dict = {}

        def _process(*_a, **kw):
            seen.update(kw)
            return _reader_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_page", _process)
        reader = _FakeReader()
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path), table_reader=reader)
        assert result.produced is True
        assert reader.read == [(sealed_page, b"png")]  # read after seal_page, on the sealed page
        assert len(seen["table_readings"]) == 2
        last = result.docx_chain["policies"][-1]
        assert last == {
            "policy_id": "table-reader-replace.v0",
            "policy_status": "RATIFIED",
            "counts": {"table_reader:replaced": 1},
            "weights_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        }
        assert result.docx_chain["table_reader"] == [
            {"local_node_id": "t0", "box_px": [1, 2, 30, 40], "source": "ruled",
             "hit_limit": False, "error": None},
            {"local_node_id": "t1", "box_px": None, "source": None,
             "hit_limit": False, "error": "OSError"},
        ]

    def test_build_diagnostic_docx_reader_policy_that_did_not_run_is_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **_kw: _row(page_outcome="terminated"),  # no table_reader_counts
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path), table_reader=_FakeReader())
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)

    def test_build_diagnostic_docx_multi_reads_sealed_pages_only_and_tags_page_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(pages, **kw):
            seen.update(kw)
            row = _multi_row(envelope=_ready_envelope(tmp_path))
            row.table_reader_counts = {"table_reader:replaced": 1}
            return row

        monkeypatch.setattr(ds, "process_model_pages", _process)
        reader = _FakeReader()
        failed = ds.PageAttempt(index=1, seconds=0.5, error_code="X", png_bytes=None)
        ok0 = ds.PageAttempt(
            index=0, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
            prepared=SimpleNamespace(visual_features=None), png_bytes=b"png0",
        )
        result = ds.build_diagnostic_docx_multi(
            [failed, ok0], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000, table_reader=reader,
        )
        assert result.produced is True
        assert [png for _, png in reader.read] == [b"png0"]
        assert seen["table_readings"][1] is None and len(seen["table_readings"][0]) == 2
        assert result.docx_chain["policies"][-1]["policy_id"] == "table-reader-replace.v0"
        assert result.docx_chain["policies"][-1]["weights_sha256"] == "a" * 64
        assert {e["page_index"] for e in result.docx_chain["table_reader"]} == {0}

    def test_build_diagnostic_docx_multi_without_reader_passes_no_readings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(pages, **kw):
            seen.update(kw)
            return _multi_row(page_outcome="error")

        monkeypatch.setattr(ds, "process_model_pages", _process)
        result = ds.build_diagnostic_docx_multi(
            [_attempt(0)], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000,
        )
        assert "table_readings" not in seen and "table_reader" not in result.docx_chain


# --- layout-expert-merge.v0 in the service Word stage (DEC-094 addendum A, RFC004-ERRATA-016) ---


PRE_CHANGE_DOCX_CHAIN_SHA256 = "a9c3fe6cd6d16b28ac580249b6d87d733477892635b2aad59a9704e27f091917"
PRE_CHANGE_MULTI_DOCX_CHAIN_SHA256 = "efddd0c8edea989e6996ecd2e2fd29fefc6facef91e3ab1613e61c4bcf4e64b3"  # noqa: E501


class _FakeExpert:
    """A `LayoutExpert` stand-in: records the rasters it saw, returns one table box."""

    def __init__(self, sha: str | None = "ab" * 32, error: str | None = None) -> None:
        self.weights_sha256 = sha
        self.error = error
        self.seen: list[bytes] = []

    def detect(self, png: bytes) -> object:
        from unflatten.layout_expert import ExpertBox, ExpertPage

        self.seen.append(png)
        boxes = () if self.error else (ExpertBox("table", 900_000, (5, 6, 50, 60)),)
        return ExpertPage(boxes, 100, 200, self.error)


class _FakeExpertReader(_FakeReader):
    """Also takes `expert_tables`; one MoE table and one new table (`le.t0`)."""

    def __init__(self) -> None:
        super().__init__()
        self.expert_tables: list[object] = []

    def read_page(self, page: object, png: bytes | None, expert_tables: object = None) -> tuple:
        from unflatten.table_reader import TableReading
        from unflatten.table_reader.crop import TableCrop

        self.read.append((page, png))
        self.expert_tables.append(expert_tables)
        return (
            TableReading("t0", TableCrop("t0", (5, 6, 50, 60), "expert", ()), "<t/>", False, None),
            TableReading(
                "le.t0", TableCrop("le.t0", (70, 80, 90, 99), "expert_new", ()), "<t/>", False, None
            ),
        )


def _expert_row(**kw: object) -> SimpleNamespace:
    row = _reader_row(**kw)  # type: ignore[arg-type]
    row.layout_expert_counts = {"layout_expert:new_table": 1}
    return row


def _multi_expert_row(**kw: object) -> SimpleNamespace:
    row = _multi_row(**kw)  # type: ignore[arg-type]
    row.table_reader_counts = {"table_reader:replaced": 1}
    row.layout_expert_counts = {"layout_expert:new_table": 1}
    return row


class TestLayoutExpertInDocxStage:
    def _single(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: object):
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(*_a, **kw):
            seen.update(kw)
            return _expert_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_page", _process)
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path), **extra)
        return result, seen

    def test_docx_chain_names_the_expert_policy_and_its_weights(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader, expert = _FakeExpertReader(), _FakeExpert(sha="ab" * 32)
        result, seen = self._single(
            tmp_path, monkeypatch, table_reader=reader, layout_expert=expert
        )
        assert result.produced is True
        entry = next(
            p for p in result.docx_chain["policies"] if p["policy_id"] == "layout-expert-merge.v0"
        )
        assert entry == {
            "policy_id": "layout-expert-merge.v0", "policy_status": "RATIFIED",
            "counts": {"layout_expert:new_table": 1}, "weights_sha256": "ab" * 32,
        }
        assert expert.seen == [b"png"]
        assert reader.expert_tables == [[(5, 6, 50, 60)]]
        assert seen["layout_expert"].expert.boxes[0].label == "table"

    def test_docx_chain_lists_every_reading_but_the_reader_policy_gets_only_moe_tables(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, seen = self._single(
            tmp_path, monkeypatch, table_reader=_FakeExpertReader(), layout_expert=_FakeExpert()
        )
        assert [r.local_node_id for r in seen["table_readings"]] == ["t0"]
        assert [r.local_node_id for r in seen["layout_expert"].new_table_readings] == ["le.t0"]
        assert seen["layout_expert"].tables_assigned == 1
        assert [(e["local_node_id"], e["source"]) for e in result.docx_chain["table_reader"]] == [
            ("t0", "expert"), ("le.t0", "expert_new"),
        ]

    def test_docx_chain_carries_the_expert_error_count_and_no_sha_when_never_loaded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())

        def _process(*_a, **_kw):
            row = _expert_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))
            row.layout_expert_counts = {"layout_expert:expert_error": 1}
            return row

        monkeypatch.setattr(ds, "process_model_page", _process)
        result = ds.build_diagnostic_docx(
            **_kwargs(tmp_path), table_reader=_FakeExpertReader(),
            layout_expert=_FakeExpert(sha=None, error="LoadFailed"),
        )
        entry = result.docx_chain["policies"][-1]
        assert entry["counts"] == {"layout_expert:expert_error": 1}
        assert "weights_sha256" not in entry

    def test_docx_chain_without_the_expert_is_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import hashlib
        import json

        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(*_a, **kw):
            seen.update(kw)
            return _row(
                page_outcome="terminated", envelope=_ready_envelope(tmp_path),
                policy_counts={"default:run:/style/font_family": 1},
            )

        monkeypatch.setattr(ds, "process_model_page", _process)
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert "layout_expert" not in seen and "table_readings" not in seen
        blob = json.dumps(result.docx_chain, sort_keys=True).encode()
        # sha256 of this chain as `build_diagnostic_docx` produced it before the expert existed
        assert hashlib.sha256(blob).hexdigest() == PRE_CHANGE_DOCX_CHAIN_SHA256
        reader = _FakeReader()
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **kw: _reader_row(
                page_outcome="terminated", envelope=_ready_envelope(tmp_path)
            ),
        )
        ds.build_diagnostic_docx(**_kwargs(tmp_path), table_reader=reader)  # old signature: no kw
        assert reader.read

    def test_expert_without_a_table_reader_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="needs a table_reader"):
            ds.build_diagnostic_docx(**_kwargs(tmp_path), layout_expert=_FakeExpert())
        with pytest.raises(ValueError, match="needs a table_reader"):
            ds.build_diagnostic_docx_multi(
                [_attempt(0)], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
                max_docx_bytes=1_000_000, layout_expert=_FakeExpert(),
            )

    @pytest.mark.parametrize(
        ("rule_status", "classes", "expected"),
        [
            ("PROPOSED", ("page_footer", "page_header"), ()),  # mutant 1: the guard ignored
            ("RATIFIED", ("page_footer", "page_header"), ("page_footer", "page_header")),
            ("RATIFIED", (), ()),  # mutant 2: ratified but nothing to name
        ],
    )
    @pytest.mark.parametrize("entry", ["single", "multi"])
    def test_story_classes_reach_the_chain_only_when_the_story_rule_is_ratified(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        rule_status: str, classes: tuple[str, ...], expected: tuple[str, ...], entry: str,
    ) -> None:
        from unflatten.eval.builder_chain import layout_expert_merge as lem

        monkeypatch.setattr(lem, "STORY_RULE_STATUS", rule_status)
        monkeypatch.setattr(lem, "STORY_CLASSES", classes)
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}
        if entry == "single":
            def _process(*_a, **kw):
                seen.update(kw)
                return _expert_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))

            monkeypatch.setattr(ds, "process_model_page", _process)
            ds.build_diagnostic_docx(
                **_kwargs(tmp_path), table_reader=_FakeExpertReader(), layout_expert=_FakeExpert()
            )
            merge = seen["layout_expert"]
        else:
            def _process_multi(pages, **kw):
                seen.update(kw)
                return _multi_expert_row(envelope=_ready_envelope(tmp_path))

            monkeypatch.setattr(ds, "process_model_pages", _process_multi)
            attempt = ds.PageAttempt(
                index=0, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
                prepared=SimpleNamespace(visual_features=None), png_bytes=b"png0",
            )
            ds.build_diagnostic_docx_multi(
                [attempt], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
                max_docx_bytes=1_000_000, table_reader=_FakeExpertReader(),
                layout_expert=_FakeExpert(),
            )
            merge = seen["layout_expert"][0]
        assert merge.story_classes == expected

    def test_multi_page_gives_a_page_without_a_raster_no_merge_input(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(pages, **kw):
            seen.update(kw)
            return _multi_expert_row(envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_pages", _process)
        expert = _FakeExpert()
        failed = ds.PageAttempt(index=1, seconds=0.5, error_code="X", png_bytes=None)
        ok0 = ds.PageAttempt(
            index=0, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
            prepared=SimpleNamespace(visual_features=None), png_bytes=b"png0",
        )
        result = ds.build_diagnostic_docx_multi(
            [failed, ok0], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000, table_reader=_FakeExpertReader(), layout_expert=expert,
        )
        assert expert.seen == [b"png0"]
        assert seen["layout_expert"][0] is not None and seen["layout_expert"][1] is None
        assert [r.local_node_id for r in seen["table_readings"][0]] == ["t0"]
        assert result.docx_chain["policies"][-1]["weights_sha256"] == "ab" * 32

    def test_multi_page_docx_chain_without_the_expert_is_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import hashlib
        import json

        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(pages, **kw):
            seen.update(kw)
            return _multi_row(
                envelope=_ready_envelope(tmp_path),
                policy_counts={"default:run:/style/font_family": 1},
                assembler_summary={"joins_accepted": 1, "joins_refused": 0, "refusal_codes": {}},
            )

        monkeypatch.setattr(ds, "process_model_pages", _process)
        result = ds.build_diagnostic_docx_multi(
            [_attempt(0), _attempt(1)], runtime=_fake_runtime(), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000,
        )
        assert "layout_expert" not in seen and "table_readings" not in seen
        blob = json.dumps(result.docx_chain, sort_keys=True).encode()
        # sha256 of this chain as `build_diagnostic_docx_multi` produced it at f1868896
        assert hashlib.sha256(blob).hexdigest() == PRE_CHANGE_MULTI_DOCX_CHAIN_SHA256

    def test_expert_given_but_page_without_raster_counts_no_raster(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_pages",
            lambda pages, **kw: _multi_expert_row(envelope=_ready_envelope(tmp_path)),
        )
        expert = _FakeExpert(sha=None)  # never loaded: no sha either
        pages = [
            ds.PageAttempt(
                index=i, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
                prepared=SimpleNamespace(visual_features=None), png_bytes=None,
            )
            for i in (0, 1)
        ]
        result = ds.build_diagnostic_docx_multi(
            pages, runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000, table_reader=_FakeExpertReader(), layout_expert=expert,
        )
        entry = result.docx_chain["policies"][-1]
        assert expert.seen == []
        assert entry["counts"]["layout_expert:no_raster"] == 2
        assert "weights_sha256" not in entry


# ---------------------------------------------------------------- VC-1 native (Task 7)


def _prov(plan: str = "region", visual: int = 8580, kept: int = 4600) -> dict:
    return {
        "profile": "grid-merge-1x2-regions-v0", "weights_sha256": "c" * 64,
        "layout_checkpoint_sha256": "d" * 64, "plan": plan, "visual_tokens": visual,
        "kept_tokens": kept, "protected_tokens": 100, "reason": None,
    }


def _compressor_runtime(plans: list[dict]) -> SimpleNamespace:
    """A runtime whose `compression_provenance(prepared)` answers `prepared.prov`."""
    rt = _fake_runtime()
    rt.compression_provenance = lambda prepared: prepared.prov
    return rt


def _prepared(prov: dict | None) -> SimpleNamespace:
    return SimpleNamespace(visual_features=None, prov=prov)


class TestVisualCompressorInDocxStage:
    def test_given_expert_page_is_used_and_detect_is_not_called(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unflatten.layout_expert import ExpertBox, ExpertPage

        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(*_a, **kw):
            seen.update(kw)
            return _expert_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_page", _process)
        expert, reader = _FakeExpert(), _FakeExpertReader()
        given = ExpertPage((ExpertBox("table", 900_000, (7, 8, 70, 80)),), 100, 200, None)
        ds.build_diagnostic_docx(
            **_kwargs(tmp_path), table_reader=reader, layout_expert=expert, expert_page=given
        )
        assert expert.seen == []
        assert reader.expert_tables == [[(7, 8, 70, 80)]]
        assert seen["layout_expert"].expert is given

    def test_without_expert_page_detect_is_called_as_before(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **_kw: _expert_row(
                page_outcome="terminated", envelope=_ready_envelope(tmp_path)
            ),
        )
        expert = _FakeExpert()
        ds.build_diagnostic_docx(
            **_kwargs(tmp_path), table_reader=_FakeExpertReader(), layout_expert=expert
        )
        assert expert.seen == [b"png"]

    def test_multi_reads_the_expert_page_of_each_attempt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unflatten.layout_expert import ExpertBox, ExpertPage

        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(pages, **kw):
            seen.update(kw)
            return _multi_expert_row(envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_pages", _process)
        pages = {
            i: ExpertPage((ExpertBox("table", 900_000, (i, 1, 50, 60)),), 1, 1, None)
            for i in (0, 1)
        }
        attempts = [
            ds.PageAttempt(
                index=i, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
                prepared=_prepared(None), png_bytes=b"png", expert_page=pages[i],
            )
            for i in (0, 1)
        ]
        expert, reader = _FakeExpert(), _FakeExpertReader()
        ds.build_diagnostic_docx_multi(
            attempts, runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000, table_reader=reader, layout_expert=expert,
        )
        assert expert.seen == []
        assert reader.expert_tables == [[(0, 1, 50, 60)], [(1, 1, 50, 60)]]
        assert [m.expert for m in seen["layout_expert"]] == [pages[0], pages[1]]

    def test_detail_carries_the_compressor_provenance(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json

        details: list = []

        def _seal(**kw):
            details.append(kw["detail"])
            return _page()

        monkeypatch.setattr(ds, "seal_page", _seal)
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **_kw: _row(page_outcome="terminated"),
        )
        prov = _prov()
        ds.build_diagnostic_docx(
            **_kwargs(tmp_path, runtime=_compressor_runtime([prov]), prepared=_prepared(prov))
        )
        assert json.loads(details[0])["visual_compressor"] == prov

    def test_detail_is_unchanged_without_a_compressor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        details: list = []
        def _seal(**kw):
            details.append(kw["detail"])
            return _page()

        monkeypatch.setattr(ds, "seal_page", _seal)
        monkeypatch.setattr(
            ds, "process_model_page", lambda *_a, **_kw: _row(page_outcome="terminated")
        )
        ds.build_diagnostic_docx(**_kwargs(tmp_path))
        # a runtime whose compression_provenance answers None is the same as no attribute
        ds.build_diagnostic_docx(
            **_kwargs(tmp_path, runtime=_compressor_runtime([]), prepared=_prepared(None))
        )
        assert details == [None, None]
        assert (
            ds._loop_guard_detail((), prefill_chunk_tokens=1024)
            == '{"prefill_chunk_tokens": 1024}'
        )

    def test_docx_chain_has_no_compressor_key_without_a_compressor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **_kw: _row(page_outcome="terminated", envelope=_ready_envelope(tmp_path)),
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path))
        assert "visual_compressor" not in result.docx_chain
        result = ds.build_diagnostic_docx(
            **_kwargs(tmp_path, runtime=_compressor_runtime([]), prepared=_prepared(None))
        )
        assert "visual_compressor" not in result.docx_chain

    def test_docx_chain_compressor_counts_single_and_multi(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **_kw: _row(page_outcome="terminated", envelope=_ready_envelope(tmp_path)),
        )
        single = ds.build_diagnostic_docx(
            **_kwargs(
                tmp_path, runtime=_compressor_runtime([]), prepared=_prepared(_prov("region"))
            )
        )
        assert single.docx_chain["visual_compressor"] == {
            "profile": "grid-merge-1x2-regions-v0", "weights_sha256": "c" * 64,
            "layout_checkpoint_sha256": "d" * 64,
            "pages": {"region": 1, "all_protected": 0, "plain_1x2": 0},
            "visual_tokens": 8580, "kept_tokens": 4600,
        }

        monkeypatch.setattr(
            ds, "process_model_pages",
            lambda pages, **_kw: _multi_row(envelope=_ready_envelope(tmp_path)),
        )
        plans = [
            _prov("region", 100, 60), _prov("all_protected", 200, 200), _prov("region", 50, 30)
        ]
        attempts = [
            ds.PageAttempt(
                index=i, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
                prepared=_prepared(p),
            )
            for i, p in enumerate(plans)
        ]
        # a failed page decoded nothing and is not counted
        attempts.append(ds.PageAttempt(index=3, seconds=0.1, error_code="X"))
        multi = ds.build_diagnostic_docx_multi(
            attempts, runtime=_compressor_runtime([]), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000,
        )
        assert multi.docx_chain["visual_compressor"]["pages"] == {
            "region": 2, "all_protected": 1, "plain_1x2": 0,
        }
        assert multi.docx_chain["visual_compressor"]["visual_tokens"] == 350
        assert multi.docx_chain["visual_compressor"]["kept_tokens"] == 290

    def test_multi_outer_error_chain_still_reports_the_compressor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An error after the decodes must not look as if the compressor did not run."""
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())

        def _boom(*_a, **_kw):
            raise KeyError("boom")

        monkeypatch.setattr(ds, "process_model_pages", _boom)

        def _build(prov: dict | None) -> object:
            attempt = ds.PageAttempt(
                index=0, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
                prepared=_prepared(prov),
            )
            return ds.build_diagnostic_docx_multi(
                [attempt], runtime=_compressor_runtime([]), job_id="job_m", work_dir=tmp_path,
                max_docx_bytes=1_000_000,
            )

        result = _build(_prov("region", 100, 60))
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        assert result.docx_chain["error_class"] == "KeyError"
        assert result.docx_chain["visual_compressor"]["pages"] == {
            "region": 1, "all_protected": 0, "plain_1x2": 0,
        }
        assert result.docx_chain["visual_compressor"]["kept_tokens"] == 60
        # without a compressor the chain stays exactly as before
        assert _build(None).docx_chain == {
            "policy_id": ds.hd.POLICY_ID,
            "policy_status": ds.hd.POLICY_STATUS,
            "page_outcome": "error",
            "error_class": "KeyError",
        }


# --- header/footer rules in the service Word stage (RFC004-ERRATA-021, PROPOSED) ---

OSB_ID = "oversized-story-to-body.v0"
SFR_ID = "story-from-repetition.v0"
SINGLE_PAGE_POLICY_IDS = [
    "table-grid-from-geometry.v0", "headless-defaults.v0", "run-typography-snap.v0",
    "image-region-snap.v0", "tab-stops-from-regions.v0", "table-geometry.v0",
    "story-kind-dedup.v0", "leader-fill.v1", "recovered-image-materialization.v0",
]
MULTI_PAGE_POLICY_IDS = [
    *SINGLE_PAGE_POLICY_IDS[:6], "section-geometry-snap.v0", *SINGLE_PAGE_POLICY_IDS[6:]
]
SINGLE_PAGE_CHAIN_KWARGS = {
    "vocabulary", "tokenizer", "raster_source", "render_dir", "table_grid_from_geometry",
    "headless_defaults", "run_typography_snap", "image_region_snap", "tab_stops_from_regions",
    "table_geometry", "story_dedup", "leader_fill_v1", "recovered_image_materialization",
}
MULTI_PAGE_CHAIN_KWARGS = (SINGLE_PAGE_CHAIN_KWARGS - {"raster_source"}) | {
    "rasters", "document_id", "section_geometry_snap",
}


def _ratify_story_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ds.osb, "POLICY_STATUS", "RATIFIED")
    monkeypatch.setattr(ds.sfr, "POLICY_STATUS", "RATIFIED")


class TestStoryRulesInDocxStage:
    def _single(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: object):
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(*_a, **kw):
            seen.update(kw)
            row = _expert_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))
            row.oversized_story_counts = {"oversized_story:header": 1}
            return row

        monkeypatch.setattr(ds, "process_model_page", _process)
        return ds.build_diagnostic_docx(**_kwargs(tmp_path), **extra), seen

    def _multi(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: object):
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(_pages, **kw):
            seen.update(kw)
            row = _multi_expert_row(envelope=_ready_envelope(tmp_path))
            row.oversized_story_counts = {"oversized_story:header": 1}
            row.story_repetition_counts = {"story_repetition:header": 2}
            return row

        monkeypatch.setattr(ds, "process_model_pages", _process)
        result = ds.build_diagnostic_docx_multi(
            [_attempt(0), _attempt(1)], runtime=_fake_runtime(), job_id="job_m",
            work_dir=tmp_path, max_docx_bytes=1_000_000, **extra,
        )
        return result, seen

    @pytest.mark.parametrize("extra", [{}, {"story_rules": False}])
    def test_build_diagnostic_docx_story_rules_off_keeps_chain_and_kwargs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: dict
    ) -> None:
        _ratify_story_rules(monkeypatch)  # even ratified, only the flag turns them on
        result, seen = self._single(tmp_path, monkeypatch, **extra)
        assert result.produced is True
        ids = [p["policy_id"] for p in result.docx_chain["policies"]]
        assert ids == SINGLE_PAGE_POLICY_IDS
        assert set(seen) == SINGLE_PAGE_CHAIN_KWARGS

    @pytest.mark.parametrize("extra", [{}, {"story_rules": False}])
    def test_build_diagnostic_docx_multi_story_rules_off_keeps_chain_and_kwargs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: dict
    ) -> None:
        _ratify_story_rules(monkeypatch)
        result, seen = self._multi(tmp_path, monkeypatch, **extra)
        assert result.produced is True
        ids = [p["policy_id"] for p in result.docx_chain["policies"]]
        assert ids == MULTI_PAGE_POLICY_IDS
        assert set(seen) == MULTI_PAGE_CHAIN_KWARGS

    def test_build_diagnostic_docx_story_rules_on_lists_oversized_after_reader_and_expert(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ratify_story_rules(monkeypatch)
        result, seen = self._single(
            tmp_path, monkeypatch, story_rules=True,
            table_reader=_FakeExpertReader(), layout_expert=_FakeExpert(),
        )
        assert result.produced is True
        entries = result.docx_chain["policies"]
        assert [p["policy_id"] for p in entries] == [
            *SINGLE_PAGE_POLICY_IDS, "table-reader-replace.v0", "layout-expert-merge.v0", OSB_ID,
        ]
        assert entries[-1] == {
            "policy_id": OSB_ID, "policy_status": "RATIFIED",
            "counts": {"oversized_story:header": 1},
        }
        assert seen["oversized_story_to_body"] is True
        assert "story_from_repetition" not in seen  # multi-page only
        contracts._docx_chain(result.docx_chain)  # raises ContractInvalid

    def test_build_diagnostic_docx_multi_story_rules_on_lists_both_after_reader_and_expert(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ratify_story_rules(monkeypatch)
        result, seen = self._multi(
            tmp_path, monkeypatch, story_rules=True,
            table_reader=_FakeExpertReader(), layout_expert=_FakeExpert(),
        )
        assert result.produced is True
        entries = result.docx_chain["policies"]
        assert [p["policy_id"] for p in entries] == [
            *MULTI_PAGE_POLICY_IDS, "table-reader-replace.v0", "layout-expert-merge.v0",
            OSB_ID, SFR_ID,
        ]
        assert [e["counts"] for e in entries[-2:]] == [
            {"oversized_story:header": 1}, {"story_repetition:header": 2},
        ]
        assert seen["oversized_story_to_body"] is True
        assert seen["story_from_repetition"] is True
        contracts._docx_chain(result.docx_chain)  # raises ContractInvalid

    def test_build_diagnostic_docx_requested_story_rule_without_counts_is_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ratify_story_rules(monkeypatch)
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page", lambda *_a, **_kw: _row(page_outcome="terminated")
        )
        result = ds.build_diagnostic_docx(**_kwargs(tmp_path), story_rules=True)
        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)

    @pytest.mark.parametrize("proposed", ["osb", "sfr"])
    def test_build_diagnostic_docx_story_rules_on_while_proposed_raises_value_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, proposed: str
    ) -> None:
        _ratify_story_rules(monkeypatch)
        monkeypatch.setattr(getattr(ds, proposed), "POLICY_STATUS", "PROPOSED")
        with pytest.raises(ValueError, match="UNFLATTEN_STORY_RULES"):
            ds.build_diagnostic_docx(**_kwargs(tmp_path), story_rules=True)
        with pytest.raises(ValueError, match="UNFLATTEN_STORY_RULES"):
            ds.build_diagnostic_docx_multi(
                [_attempt(0)], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
                max_docx_bytes=1_000_000, story_rules=True,
            )

    def test_story_rules_refusal_both_ratified_returns_none(self) -> None:
        assert ds.story_rules_refusal() is None

    def test_with_story_policies_off_returns_the_same_tuple(self) -> None:
        policies = ds.SERVICE_CHAIN_POLICIES
        assert ds._with_story_policies(policies, False, multi_page=True) is policies

    def test_diagnostic_docx_capability_ignores_proposed_story_rules(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ds.osb, "POLICY_STATUS", "PROPOSED")
        assert ds.diagnostic_docx_capability(_fake_runtime()) is True
        assert not {ds.osb, ds.sfr} & {*ds.SERVICE_CHAIN_POLICIES, *ds.MULTI_PAGE_CHAIN_POLICIES}


# --- one reading session per job around the shared reader (RFC004-ERRATA-022) ---


class _SessionReader(_FakeReader):
    """A shared-reader stand-in: records session and read order into `events`."""

    def __init__(
        self, events: list[str], *, read_error: Exception | None = None,
        exit_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.events = events
        self.read_error = read_error
        self.exit_error = exit_error

    @contextlib.contextmanager
    def reading(self):
        self.events.append("enter")
        try:
            yield
        finally:
            self.events.append("exit")
            if self.exit_error is not None:
                raise self.exit_error

    def read_page(self, page: object, png: bytes | None) -> tuple:
        self.events.append("read")
        if self.read_error is not None:
            raise self.read_error
        return super().read_page(page, png)


@pytest.mark.parametrize("multi", [False, True])
class TestReadingSessionInDocxStage:
    def _build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool,
        events: list[str], reader: _SessionReader,
    ):
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())

        def _process(*_a, **_kw):
            events.append("process")
            if multi:
                row = _multi_row(envelope=_ready_envelope(tmp_path))
                row.table_reader_counts = {"table_reader:replaced": 1}
                return row
            return _reader_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_pages" if multi else "process_model_page", _process)
        if multi:
            return ds.build_diagnostic_docx_multi(
                [_attempt(0), _attempt(1)], runtime=_fake_runtime(), job_id="job_m",
                work_dir=tmp_path, max_docx_bytes=1_000_000, table_reader=reader,
            )
        return ds.build_diagnostic_docx(**_kwargs(tmp_path), table_reader=reader)

    def test_session_spans_every_read_and_closes_before_the_chain_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool
    ) -> None:
        events: list[str] = []
        result = self._build(tmp_path, monkeypatch, multi, events, _SessionReader(events))

        assert result.produced is True
        reads = ["read", "read"] if multi else ["read"]
        assert events == ["enter", *reads, "exit", "process"]

    def test_session_closes_when_a_read_raises_and_the_result_is_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool
    ) -> None:
        events: list[str] = []
        reader = _SessionReader(events, read_error=RuntimeError("read"))
        result = self._build(tmp_path, monkeypatch, multi, events, reader)

        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        assert events == ["enter", "read", "exit"]

    def test_session_exit_raising_base_weights_unusable_is_chain_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool
    ) -> None:
        from unflatten.table_reader.shared import BaseWeightsUnusable

        events: list[str] = []
        reader = _SessionReader(events, exit_error=BaseWeightsUnusable("not restored"))
        result = self._build(tmp_path, monkeypatch, multi, events, reader)

        assert result.reason_codes == ("DOCX_CHAIN_ERROR",)
        assert result.docx_chain["error_class"] == "BaseWeightsUnusable"
        assert "process" not in events


_CUT_RECORD = {
    "kind": "loop_cut", "policy_id": "loop-cut.v1", "model_terminated": False,
    "cut_at": 40, "tokens_dropped": 4568, "closers_appended": 3,
}
CUT_CODE = "DOCX_PAGE_CUT_AT_LOOP"


def _set_loop_cut_ratified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str = "RATIFIED"
) -> None:
    policy = json.loads(loop_cut.POLICY_PATH.read_text())
    path = tmp_path / f"loop_cut_policy_{status}.json"  # the loader caches by path
    path.write_text(json.dumps({**policy, "status": status}))
    monkeypatch.setattr(loop_cut, "POLICY_PATH", path)


def _outcome(result) -> dict:
    return {
        "prediction_ir_status": "sealed", "claim_scope": "diagnostic",
        "canonical_ast_produced": result.docx_chain.get("ast_status") == "strict_valid",
        "docx_produced": result.produced,
        "reason_codes": list(result.reason_codes), "docx_chain": result.docx_chain,
    }


class TestLoopCutInDocxStage:
    def _single(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, issues: tuple = (),
        envelope: object | None = None, **extra: object,
    ):
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        envelope = envelope or _ready_envelope(tmp_path)
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **_kw: _row(page_outcome="terminated", envelope=envelope),
        )
        return ds.build_diagnostic_docx(
            **_kwargs(tmp_path, raw=SimpleNamespace(issues=issues)), **extra
        )

    def test_build_diagnostic_docx_loop_cut_off_keeps_chain_and_reasons(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_loop_cut_ratified(tmp_path, monkeypatch)
        default = self._single(tmp_path, monkeypatch)
        off = self._single(tmp_path, monkeypatch, loop_cut=False)
        assert off == default
        assert [p["policy_id"] for p in off.docx_chain["policies"]] == SINGLE_PAGE_POLICY_IDS
        assert off.reason_codes == ("HEADLESS_DEFAULTS_V0_APPLIED",)

    def test_build_diagnostic_docx_loop_cut_on_uncut_page_lists_policy_with_empty_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_loop_cut_ratified(tmp_path, monkeypatch)
        off = self._single(tmp_path, monkeypatch)
        on = self._single(tmp_path, monkeypatch, loop_cut=True)
        assert on.docx_chain["policies"][-1] == {
            "policy_id": "loop-cut.v1", "policy_status": "RATIFIED", "counts": {},
        }
        assert on.docx_chain["policies"][:-1] == off.docx_chain["policies"]
        assert CUT_CODE not in on.reason_codes
        assert on.docx_bytes == off.docx_bytes

    def test_build_diagnostic_docx_cut_page_adds_reason_code_and_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_loop_cut_ratified(tmp_path, monkeypatch, status="PROPOSED")
        proposed = self._single(tmp_path, monkeypatch, issues=(_CUT_RECORD,), loop_cut=True)
        with pytest.raises(contracts.ContractInvalid, match="RATIFIED"):
            contracts.validate_contract(_outcome(proposed), "diagnostic_outcome")

        _set_loop_cut_ratified(tmp_path, monkeypatch)
        result = self._single(tmp_path, monkeypatch, issues=(_CUT_RECORD,), loop_cut=True)
        assert result.produced is True
        assert result.reason_codes == ("HEADLESS_DEFAULTS_V0_APPLIED", CUT_CODE)
        assert result.docx_chain["policies"][-1]["counts"] == {
            "loop_cut:pages_cut": 1, "loop_cut:tokens_kept": 40,
            "loop_cut:tokens_dropped": 4568, "loop_cut:closers_appended": 3,
        }
        contracts.validate_contract(_outcome(result), "diagnostic_outcome")

    @pytest.mark.parametrize("raises", [False, True])
    def test_build_diagnostic_docx_cut_page_not_produced_still_carries_reason_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: bool
    ) -> None:
        _set_loop_cut_ratified(tmp_path, monkeypatch)
        extra = {"expected_prediction_ir_hash": "sha256:other"} if raises else {}
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **_kw: _row(
                page_outcome="terminated",
                envelope=_envelope(ast_status="invalid", renderer_status="not_run"),
            ),
        )
        result = ds.build_diagnostic_docx(
            **_kwargs(tmp_path, raw=SimpleNamespace(issues=(_CUT_RECORD,)), **extra),
            loop_cut=True,
        )
        assert result.produced is False
        assert result.reason_codes == (
            "DOCX_CHAIN_ERROR" if raises else "DOCX_AST_NOT_STRICT", CUT_CODE
        )
        contracts.validate_contract(_outcome(result), "diagnostic_outcome")

    def test_build_diagnostic_docx_multi_cut_page_takes_its_place_instead_of_placeholder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_loop_cut_ratified(tmp_path, monkeypatch)
        seen_pages: list = []
        envelope = _ready_envelope(tmp_path)
        monkeypatch.setattr(
            ds, "process_model_pages",
            lambda pages, **_kw: (seen_pages.extend(pages), _multi_row(envelope=envelope))[1],
        )
        attempts = [
            ds.PageAttempt(
                index=index, seconds=1.0,
                raw=RawDocumentHypothesis(
                    accepted_tokens=(1, 2), terminated=True,
                    node_states=(NodeState("n0", "opened_node", "Document", None),),
                    issues=(_CUT_RECORD,) if index == 1 else (),
                ),
                prepared=SimpleNamespace(visual_features=torch.zeros(1, 2)),
            )
            for index in range(3)
        ]

        result = ds.build_diagnostic_docx_multi(
            attempts, runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000, loop_cut=True,
        )

        assert seen_pages[1].outcome == "terminated"
        assert result.pages[1].state == "succeeded"
        assert result.pages[1].error_code is None
        assert result.reason_codes == ("HEADLESS_DEFAULTS_V0_APPLIED", CUT_CODE)
        assert result.docx_chain["policies"][-1]["counts"]["loop_cut:pages_cut"] == 1


# --- table-reader-draft.v0 in the service Word stage --------------------------------------------

DRAFT_ID = "table-reader-draft.v0"
_DRAFT_HTML = "<table>\n<tr><td>invented</td></tr>\n</table>"
_ZERO_DRAFT_COUNTS = {
    f"table_reader_draft:{name}": 0
    for name in (
        "passes", "tokens", "drafted", "accepted", "tables_with_draft",
        "tables_without_draft", "draft_error",
    )
}
_DRAFT_NUMBERS = {
    "table_reader_draft:max_draft": 31,
    "table_reader_draft:longest_match": 8,
    "table_reader_draft:shortest_match": 1,
}


class _DraftReader(TableReader):
    """A real `TableReader` (its `draft` switch and counts) with the reading replaced."""

    def __init__(self, *, draft: bool = True, fail: bool = False) -> None:
        super().__init__(Path("unused.pt"), draft=draft)
        self.weights_sha256 = "a" * 64
        self.fail = fail
        self.drafts_seen: list[tuple[str, ...]] = []
        self.expert_tables_seen: list[object] = []
        self.kwargs_seen: list[list[str]] = []

    def read_page(self, page: object, png: bytes | None, **kwargs: object) -> tuple:
        self.kwargs_seen.append(sorted(kwargs))
        drafts = kwargs.get("drafts", ())
        self.drafts_seen.append(drafts)
        self.expert_tables_seen.append(kwargs.get("expert_tables"))
        if self.draft:
            self.draft_counts.update(passes=3, tokens=40, drafted=37, accepted=30)
            self.draft_counts["tables_with_draft" if drafts else "tables_without_draft"] += 1
        if self.fail:
            raise RuntimeError("read failed")
        return _FakeReader().read_page(page, png)


def _table_page(outcome: str = "terminated", *, tables: bool = True) -> SimpleNamespace:
    states = (SimpleNamespace(node_type="table" if tables else "paragraph"),)
    return SimpleNamespace(prediction_ir_hash="sha256:ir", outcome=outcome, node_states=states)


def _draft_setup(
    monkeypatch: pytest.MonkeyPatch, *pages: SimpleNamespace, error: Exception | None = None
) -> list:
    """RATIFIED draft policy, `seal_page` giving `pages` in turn (the last one repeats), and a
    recorded `page_tables_html`."""
    monkeypatch.setattr(ds.reader_draft, "POLICY_STATUS", "RATIFIED")
    queue = list(pages) or [_table_page()]
    monkeypatch.setattr(
        ds, "seal_page", lambda **_kw: queue.pop(0) if len(queue) > 1 else queue[0]
    )
    built: list = []

    def _tables(page: object, **_kw: object) -> tuple[str, ...]:
        built.append(page)
        if error is not None:
            raise error
        return (_DRAFT_HTML,)

    monkeypatch.setattr(ds.reader_draft, "page_tables_html", _tables)
    return built


def _single_draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: object):
    def _process(*_a, **_kw):
        row = _expert_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))
        return row

    monkeypatch.setattr(ds, "process_model_page", _process)
    return ds.build_diagnostic_docx(**_kwargs(tmp_path), **extra)


def _multi_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pages: int = 2, **extra: object
):
    monkeypatch.setattr(
        ds, "process_model_pages",
        lambda _pages, **_kw: _multi_expert_row(envelope=_ready_envelope(tmp_path)),
    )
    attempts = [replace(_attempt(i), png_bytes=b"png") for i in range(pages)]
    return ds.build_diagnostic_docx_multi(
        attempts, runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
        max_docx_bytes=1_000_000, **extra,
    )


def _draft_entry(result: object) -> dict:
    return next(p for p in result.docx_chain["policies"] if p["policy_id"] == DRAFT_ID)


@pytest.mark.parametrize("expert", [False, True])
def test_build_diagnostic_docx_draft_records_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expert: bool
) -> None:
    built = _draft_setup(monkeypatch)
    reader = _DraftReader()
    reader.draft_counts.update(passes=99)  # left by an earlier job
    extra = {"layout_expert": _FakeExpert()} if expert else {}

    result = _single_draft(tmp_path, monkeypatch, table_reader=reader, **extra)

    assert result.produced is True
    assert len(built) == 1
    assert reader.drafts_seen == [(_DRAFT_HTML,)]
    assert reader.expert_tables_seen == [[(5, 6, 50, 60)] if expert else None]
    assert _draft_entry(result) == {
        "policy_id": DRAFT_ID,
        "policy_status": "RATIFIED",
        "counts": {
            **_ZERO_DRAFT_COUNTS, **_DRAFT_NUMBERS,
            "table_reader_draft:passes": 3, "table_reader_draft:tokens": 40,
            "table_reader_draft:drafted": 37, "table_reader_draft:accepted": 30,
            "table_reader_draft:tables_with_draft": 1,
        },
    }
    assert reader.draft_counts == {}
    assert "invented" not in json.dumps(result.docx_chain)
    contracts._docx_chain(result.docx_chain)  # raises ContractInvalid


def test_build_diagnostic_docx_draft_off_is_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _draft_setup(monkeypatch)  # even ratified, only the reader's switch turns it on
    monkeypatch.setattr(
        ds.reader_draft, "page_tables_html", lambda *_a, **_kw: pytest.fail("no draft when off")
    )
    today = _single_draft(tmp_path, monkeypatch, table_reader=_FakeReader())
    reader = _DraftReader(draft=False)
    off = _single_draft(tmp_path, monkeypatch, table_reader=reader)

    assert reader.kwargs_seen == [[]]
    assert json.dumps(off.docx_chain) == json.dumps(today.docx_chain)
    assert (off.docx_bytes, off.reason_codes) == (today.docx_bytes, today.reason_codes)


@pytest.mark.parametrize("error", [ValueError, KeyError, RecursionError])
def test_build_diagnostic_docx_draft_build_error_reads_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    error: type[Exception],
) -> None:
    _draft_setup(monkeypatch, error=error("invented cell text"))
    reader = _DraftReader()

    result = _single_draft(tmp_path, monkeypatch, table_reader=reader)

    assert result.produced is True
    assert reader.drafts_seen == [()]
    counts = _draft_entry(result)["counts"]
    assert counts["table_reader_draft:draft_error"] == 1
    assert counts["table_reader_draft:tables_without_draft"] == 1
    assert error.__name__ in caplog.text
    assert "invented" not in caplog.text + json.dumps(result.docx_chain)


@pytest.mark.parametrize(
    "page", [_table_page("max_steps"), _table_page(tables=False)], ids=["unfinished", "no-table"]
)
def test_build_diagnostic_docx_draft_page_without_a_draft_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: SimpleNamespace
) -> None:
    built = _draft_setup(monkeypatch, page)
    reader = _DraftReader()

    result = _single_draft(tmp_path, monkeypatch, table_reader=reader)

    assert built == []
    assert reader.drafts_seen == [()]
    assert _draft_entry(result)["counts"]["table_reader_draft:draft_error"] == 0


def test_build_diagnostic_docx_draft_counts_of_a_failed_job_do_not_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _draft_setup(monkeypatch)
    reader = _DraftReader(fail=True)
    failed = _single_draft(tmp_path, monkeypatch, table_reader=reader)
    assert failed.reason_codes == ("DOCX_CHAIN_ERROR",)

    reader.fail = False
    result = _single_draft(tmp_path, monkeypatch, table_reader=reader)

    assert _draft_entry(result)["counts"]["table_reader_draft:passes"] == 3


def test_build_diagnostic_docx_draft_while_proposed_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ds.reader_draft, "POLICY_STATUS", "PROPOSED")
    with pytest.raises(ValueError, match="UNFLATTEN_TABLE_READER_DRAFT"):
        ds.build_diagnostic_docx(**_kwargs(tmp_path), table_reader=_DraftReader())
    with pytest.raises(ValueError, match="UNFLATTEN_TABLE_READER_DRAFT"):
        ds.build_diagnostic_docx_multi(
            [_attempt(0)], runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000, table_reader=_DraftReader(),
        )


@pytest.mark.parametrize("expert", [False, True])
def test_build_diagnostic_docx_multi_draft_records_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expert: bool
) -> None:
    built = _draft_setup(monkeypatch, _table_page(), _table_page("max_steps"), _table_page())
    reader = _DraftReader()
    reader.draft_counts.update(passes=99)
    extra = {"layout_expert": _FakeExpert()} if expert else {}

    result = _multi_draft(tmp_path, monkeypatch, pages=3, table_reader=reader, **extra)

    assert result.produced is True
    assert len(built) == 2
    assert reader.drafts_seen == [(_DRAFT_HTML,), (), (_DRAFT_HTML,)]
    assert _draft_entry(result)["counts"] == {
        **_ZERO_DRAFT_COUNTS, **_DRAFT_NUMBERS,
        "table_reader_draft:passes": 9, "table_reader_draft:tokens": 120,
        "table_reader_draft:drafted": 111, "table_reader_draft:accepted": 90,
        "table_reader_draft:tables_with_draft": 2,
        "table_reader_draft:tables_without_draft": 1,
    }
    contracts._docx_chain(result.docx_chain)  # raises ContractInvalid


class _RepairReader(_FakeExpertReader):
    """Takes whatever `read_page` is given, so a test can see whether `repair` was sent."""

    def __init__(self) -> None:
        super().__init__()
        self.kwargs: list[dict] = []

    def read_page(self, page: object, png: bytes | None, **kwargs: object) -> tuple:
        self.kwargs.append(dict(kwargs))
        return super().read_page(page, png, kwargs.get("expert_tables"))


class TestTableRepairInDocxStage:
    """`table_repair` is passed through to the reader and the MergeInput; off, the keyword is
    not sent at all (the other fakes of the reader have no such parameter)."""

    def _single(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: object):
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(*_a, **kw):
            seen.update(kw)
            return _expert_row(page_outcome="terminated", envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_page", _process)
        reader = _RepairReader()
        ds.build_diagnostic_docx(
            **_kwargs(tmp_path), table_reader=reader, layout_expert=_FakeExpert(), **extra
        )
        return reader, seen

    @pytest.mark.parametrize("extra", [{}, {"table_repair": False}])
    def test_build_diagnostic_docx_table_repair_off_sends_no_keyword(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: dict
    ) -> None:
        reader, seen = self._single(tmp_path, monkeypatch, **extra)
        assert [sorted(k) for k in reader.kwargs] == [["expert_tables"]]
        assert seen["layout_expert"].table_repair is False

    def test_build_diagnostic_docx_table_repair_on_reaches_reader_and_merge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader, seen = self._single(tmp_path, monkeypatch, table_repair=True)
        assert [k["repair"] for k in reader.kwargs] == [True]
        assert seen["layout_expert"].table_repair is True

    @pytest.mark.parametrize("on", [False, True])
    def test_build_diagnostic_docx_multi_table_repair_reaches_every_page(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on: bool
    ) -> None:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        seen: dict = {}

        def _process(pages, **kw):
            seen.update(kw)
            return _multi_expert_row(envelope=_ready_envelope(tmp_path))

        monkeypatch.setattr(ds, "process_model_pages", _process)
        attempts = [
            ds.PageAttempt(
                index=i, seconds=1.0, raw=SimpleNamespace(issues=(), accepted_tokens=(1,)),
                prepared=_prepared(None), png_bytes=b"png",
            )
            for i in (0, 1)
        ]
        reader = _RepairReader()
        ds.build_diagnostic_docx_multi(
            attempts, runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000, table_reader=reader, layout_expert=_FakeExpert(),
            table_repair=on,
        )
        assert [k.get("repair") for k in reader.kwargs] == [True if on else None] * 2
        assert [m.table_repair for m in seen["layout_expert"]] == [on, on]

    def _chains(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, multi: bool,
        expert: bool = True, **extra: object,
    ) -> object:
        monkeypatch.setattr(ds, "seal_page", lambda **_kw: _page())
        monkeypatch.setattr(
            ds, "process_model_page",
            lambda *_a, **_kw: _expert_row(
                page_outcome="terminated", envelope=_ready_envelope(tmp_path)
            ),
        )
        monkeypatch.setattr(
            ds, "process_model_pages",
            lambda _pages, **_kw: _multi_expert_row(envelope=_ready_envelope(tmp_path)),
        )
        options = {"table_reader": _RepairReader(), **extra}
        if expert:
            options["layout_expert"] = _FakeExpert()
        if not multi:
            return ds.build_diagnostic_docx(**_kwargs(tmp_path), **options)
        attempts = [replace(_attempt(i), png_bytes=b"png") for i in (0, 1)]
        return ds.build_diagnostic_docx_multi(
            attempts, runtime=_fake_runtime(), job_id="job_m", work_dir=tmp_path,
            max_docx_bytes=1_000_000, **options,
        )

    @pytest.mark.parametrize("multi", [False, True])
    def test_build_diagnostic_docx_table_repair_on_lists_the_policy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool
    ) -> None:
        # the service contract takes only RATIFIED entries; the worker never passes it earlier
        monkeypatch.setattr(ds.trp, "POLICY_STATUS", "RATIFIED")
        off = self._chains(tmp_path, monkeypatch, multi=multi)
        on = self._chains(tmp_path, monkeypatch, multi=multi, table_repair=True)

        assert on.produced is True
        entry = {"policy_id": "table-repair.v0", "policy_status": "RATIFIED", "counts": {}}
        assert on.docx_chain["policies"] == [*off.docx_chain["policies"], entry]
        assert {**on.docx_chain, "policies": off.docx_chain["policies"]} == off.docx_chain
        contracts._docx_chain(on.docx_chain)  # raises ContractInvalid

    @pytest.mark.parametrize("multi", [False, True])
    def test_build_diagnostic_docx_table_repair_off_report_is_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool
    ) -> None:
        today = self._chains(tmp_path, monkeypatch, multi=multi)
        off = self._chains(tmp_path, monkeypatch, multi=multi, table_repair=False)

        assert json.dumps(off.docx_chain) == json.dumps(today.docx_chain)
        assert "table-repair" not in json.dumps(off.docx_chain)

    @pytest.mark.parametrize("multi", [False, True])
    def test_build_diagnostic_docx_table_repair_without_expert_lists_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multi: bool
    ) -> None:
        """No rule can run without the layout expert."""
        result = self._chains(
            tmp_path, monkeypatch, multi=multi, expert=False, table_repair=True
        )

        assert "table-repair" not in json.dumps(result.docx_chain)
