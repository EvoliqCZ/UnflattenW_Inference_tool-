"""`NativeEngine` -- the reference `InferenceEngine` (design §17.3).

`load` is today's `_load_variant` (`worker_cli.py`) starting right after
`verify_bundle`: `load_candidate_runtime` + `DiagnosticModelRuntime`.
`decode_pages` iterates pages sequentially -- `extract` then
`decode_features` -- with the per-page except-ladder copied byte-for-byte
from `worker.py:361-394` (the design's own words: "the except-ladder ... is
temporarily copied here; `worker.py`'s copy is deleted by T17 in one merge
window"). `unload` is today's `_free_resident_model`
(`worker_cli.py:395-403`).

This module is not wired into `worker.py`/`worker_cli.py` yet (T17).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from unflatten.model import loop_cut
from unflatten.model.candidate_runtime import (
    DecodePolicy,
    PreparedCandidateInput,
    load_candidate_runtime,
)
from unflatten.model.free_running_decode import DecodeMaxStepsExceeded
from unflatten.model.prediction_ir import PredictionIrInvalid, RawDocumentHypothesis
from unflatten.service.device_memory import cuda_memory_info
from unflatten.service.inference_engine import (
    DeviceFacts,
    EngineCapabilities,
    EngineProgress,
    ModelIdentity,
    PageInput,
    PageResult,
)
from unflatten.service.model_bundle import (
    ALLOWLIST_FILENAME,
    COMPONENT_LOCK_FILENAME,
    DECODE_POLICY_FILENAME,
    checkpoint_path,
    layout_expert_weights_path,
    require_bundle_compressor_loaded,
    sparse_model_dir,
    table_reader_weights_path,
    verify_bundle,
    visual_compressor_spec,
)
from unflatten.service.model_runtime import (
    DiagnosticModelRuntime,
    ForbiddenModelChannel,
    attach_bundle_table_reader,
)
from unflatten.service.prediction_ir_artifact import PredictionIrArtifactInvalid
from unflatten.table_reader import draft as reader_draft

if TYPE_CHECKING:
    from unflatten.model.candidate_runtime import RuntimeIdentityPin
    from unflatten.model.quantization.spec import QuantizationSpec
    from unflatten.service.prediction_ir_artifact import PredictionIrArtifact

LOGGER = logging.getLogger(__name__)


def _load_decode_policy_block(bundle_dir: Path) -> dict:
    return json.loads((bundle_dir / DECODE_POLICY_FILENAME).read_text(encoding="utf-8"))


def _completed_page_to_cpu(prepared: Any, raw: Any) -> tuple[Any, Any]:
    """Keep completed pages for sealing without retaining their device tensors."""
    if isinstance(prepared, PreparedCandidateInput):
        prepared = replace(
            prepared,
            visual_features=prepared.visual_features.detach().to("cpu"),
            image_grid_thw=prepared.image_grid_thw.detach().to("cpu"),
            deepstack_visual_embeds=(
                tuple(tensor.detach().to("cpu") for tensor in prepared.deepstack_visual_embeds)
                if prepared.deepstack_visual_embeds is not None else None
            ),
        )
    if isinstance(raw, RawDocumentHypothesis):
        raw = replace(raw, node_states=tuple(
            replace(
                node,
                anchor=node.anchor.detach().to("cpu") if node.anchor is not None else None,
                content_summary=(
                    node.content_summary.detach().to("cpu")
                    if node.content_summary is not None else None
                ),
            )
            for node in raw.node_states
        ))
    return prepared, raw


class NativeEngine:
    """Sequential, single-page-at-a-time engine over today's candidate
    runtime path. Always available: `parity_status="reference"`, no import
    beyond what the service already needs."""

    capabilities = EngineCapabilities(
        engine_id="native", batches_pages=False, max_batch_pages=1, parity_status="reference"
    )

    def __init__(self) -> None:
        self._model: DiagnosticModelRuntime | None = None

    @classmethod
    def from_loaded(cls, model: DiagnosticModelRuntime) -> NativeEngine:
        """(T17): wrap an already-loaded `DiagnosticModelRuntime` -- used by
        `DiagnosticWorker`, which still receives its resident model from a
        `ModelProvider` (unchanged, `worker_cli.py`), not from `load()`."""
        engine = cls()
        engine._model = model
        return engine

    def load(
        self,
        bundle_dir: Path,
        *,
        quantization: QuantizationSpec,
        device: str,
        identity_pin: RuntimeIdentityPin,
        decode_steps_hard_ceiling: int,
    ) -> ModelIdentity:
        manifest = verify_bundle(bundle_dir, expected_precision_spec_hash=quantization.spec_hash)
        identities = manifest["identities"]
        decode_block = _load_decode_policy_block(bundle_dir)
        decode_policy = DecodePolicy(
            loop_guard=decode_block["decode"].get("loop_guard"),
            max_steps=decode_block["decode"]["max_steps"],
            typed_decode=decode_block["decode"]["typed_decode"],
            region_decode=decode_block["decode"]["region_decode"],
            selection_policy_hash=decode_block["selection_policy_hash"],
            prefill_chunk_tokens=decode_block["decode"].get("prefill_chunk_tokens"),
        )
        candidate = load_candidate_runtime(
            checkpoint_path=checkpoint_path(bundle_dir),
            component_lock_path=bundle_dir / COMPONENT_LOCK_FILENAME,
            allowlist_path=bundle_dir / ALLOWLIST_FILENAME,
            tokenizer_artifact_set_hash=identities["tokenizer_artifact_set_hash"],
            pin=identity_pin,
            device=device,
            decode_policy=decode_policy,
            caps_sha256_pin=identities["loop_guard_v2_caps_sha256"],
            decode_steps_hard_ceiling=decode_steps_hard_ceiling,
            quantization=quantization,
            # DEC-087 addendum K: a MoE bundle carries its trained sparse model.
            **(
                {"sparse_model_dir": sparse}
                if (sparse := sparse_model_dir(bundle_dir, manifest)) is not None
                else {}
            ),
            # DEC-095 addendum A: a bundle that names a compressor decodes through it; the same
            # argument `worker_cli._load_variant` passes (F9: two loaders, one behaviour).
            **(
                {"visual_compressor": compressor}
                if (compressor := visual_compressor_spec(bundle_dir, manifest)) is not None
                else {}
            ),
        )
        require_bundle_compressor_loaded(identities, candidate)
        model = DiagnosticModelRuntime(candidate)
        model.layout_expert_weights = layout_expert_weights_path(bundle_dir, manifest)
        # No switches here. This loader has no n-gram switch either: a one-package bundle gets
        # the reader and the rules only (the reader drafts once that policy is RATIFIED).
        reader_weights = table_reader_weights_path(bundle_dir, manifest)
        if reader_weights is not None:
            attach_bundle_table_reader(
                model, reader_weights, device=device,
                **({"draft": True} if reader_draft.POLICY_STATUS == "RATIFIED" else {}),
            )
            model.story_rules_default = True
            model.loop_cut_default = True
        self._model = model
        return ModelIdentity(
            tokenizer=model.tokenizer,
            decode_policy=model.decode_policy,
            eval_cache_identity=model.eval_cache_identity,
            component_lock_hash=model.component_lock_hash,
            selection_policy_hash=model.selection_policy_hash,
            vocabulary=model.vocabulary,
        )

    def unload(self) -> None:
        import gc

        import torch

        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def decode_pages(
        self, pages: Sequence[PageInput], *, progress: EngineProgress
    ) -> list[PageResult]:
        model = self._model
        if model is None:
            raise RuntimeError("NativeEngine.decode_pages called before load()")
        results: list[PageResult] = []
        for page in pages:
            started = time.monotonic()
            progress.enter_stage("feature_extraction")
            prepared = raw = None
            try:
                prepared = model.extract(page.model_input)
                if page.region_map is not None or page.region_map_error is not None:
                    # VC-1 natively on: `CandidateRuntime.decode()` never sets the map, only this
                    # path does; a page decoded without it would silently be `all_protected`.
                    prepared = replace(
                        prepared,
                        region_map=page.region_map,
                        region_map_error=page.region_map_error,
                    )
                progress.enter_stage("model_decode")
                raw = model.decode_features(prepared)
                self._log_compression(page, model.compression_provenance(prepared))
                prepared, raw = _completed_page_to_cpu(prepared, raw)
            except (ForbiddenModelChannel, PredictionIrInvalid, PredictionIrArtifactInvalid):
                result = self._failed(page, started, "PREDICTION_IR_INVALID")
            except DecodeMaxStepsExceeded as exc:
                cut = self._cut_at_loop(model, page, prepared, exc)
                if cut is None:
                    result = self._failed(page, started, "MODEL_DECODE_MAX_STEPS")
                else:
                    prepared, raw = cut
                    result = PageResult(
                        key=page.key,
                        raw=raw,
                        prepared=prepared,
                        decode_steps=len(raw.accepted_tokens),
                        seconds=time.monotonic() - started,
                        error_code=None,
                    )
            except (OSError, ValueError, RuntimeError) as exc:
                # The type only -- an exception message can carry document
                # text, which never enters the service log (worker.py:384).
                LOGGER.warning(
                    "native_engine_page_internal_error job_id=%s page_index=%d exc_type=%s",
                    page.key[0],
                    page.key[1],
                    type(exc).__name__,
                )
                result = self._failed(page, started, "INTERNAL_ERROR")
            else:
                result = PageResult(
                    key=page.key,
                    raw=raw,
                    prepared=prepared,
                    decode_steps=len(raw.accepted_tokens),
                    seconds=time.monotonic() - started,
                    error_code=None,
                )
            finally:
                # A failed decode also leaves its extracted features here.
                # Clear both before callbacks or the next page's extraction.
                prepared = raw = None
            progress.page_done(result)
            results.append(result)
        return results

    @staticmethod
    def _cut_at_loop(
        model: DiagnosticModelRuntime,
        page: PageInput,
        prepared: Any,
        exc: DecodeMaxStepsExceeded,
    ) -> tuple[Any, RawDocumentHypothesis] | None:
        """`(prepared, hypothesis)` of the page cut before its repetition, on the CPU; `None`
        when the switch is off, the cut is refused or it fails. The caller's sibling `except`
        branches do not cover its own handler, so the failures they would treat as one page's
        (`OSError`, `ValueError`, `RuntimeError`) are caught here; anything else leaves and ends
        the job, as it would from the decode."""
        if not page.loop_cut:
            return None
        job_id, page_index = page.key
        try:
            if loop_cut.load_loop_cut_policy().status != "RATIFIED":
                raise loop_cut.LoopCutRefused("policy_not_ratified")
            raw = model.cut_at_loop(exc, prepared)
            record = loop_cut.cut_record(raw)
            completed = _completed_page_to_cpu(prepared, raw)
        except loop_cut.LoopCutRefused as refused:
            LOGGER.info(
                "native_engine_loop_cut job_id=%s page_index=%d outcome=%s cut_at=%s "
                "tokens_dropped=%s",
                job_id, page_index, refused.reason, None, None,
            )
            return None
        except (OSError, ValueError, RuntimeError) as error:
            # The type only: a message can carry document text.
            LOGGER.warning(
                "native_engine_loop_cut job_id=%s page_index=%d outcome=error exc_type=%s",
                job_id, page_index, type(error).__name__,
            )
            return None
        LOGGER.info(
            "native_engine_loop_cut job_id=%s page_index=%d outcome=%s cut_at=%s "
            "tokens_dropped=%s",
            job_id, page_index, "cut", record["cut_at"], record["tokens_dropped"],
        )
        return completed

    @staticmethod
    def _log_compression(page: PageInput, provenance: dict[str, Any] | None) -> None:
        """One line per page, numbers and names of plans only (no text, crops or bundle ids)."""
        if provenance is None:
            return
        LOGGER.info(
            "native_engine_visual_compression job_id=%s page_index=%d plan=%s visual=%d "
            "kept=%d protected=%d reason=%s",
            page.key[0],
            page.key[1],
            provenance["plan"],
            provenance["visual_tokens"],
            provenance["kept_tokens"],
            provenance["protected_tokens"],
            provenance["reason"],
        )

    @staticmethod
    def _failed(page: PageInput, started: float, error_code: str) -> PageResult:
        return PageResult(
            key=page.key,
            raw=None,
            prepared=None,
            decode_steps=None,
            seconds=time.monotonic() - started,
            error_code=error_code,
        )

    def seal(self, raw: RawDocumentHypothesis) -> PredictionIrArtifact:
        model = self._model
        if model is None:
            raise RuntimeError("NativeEngine.seal called before load()")
        return model.seal(raw)

    def device_facts(self) -> DeviceFacts | None:
        import torch

        if not torch.cuda.is_available():
            return None
        free_bytes, total_bytes = cuda_memory_info()
        capability = torch.cuda.get_device_capability()
        return DeviceFacts(
            free_vram_mib=free_bytes / (1024 * 1024),
            total_vram_mib=total_bytes / (1024 * 1024),
            compute_capability=capability,
        )
