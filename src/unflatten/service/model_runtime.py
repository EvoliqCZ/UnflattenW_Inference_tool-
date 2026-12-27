"""Service-local projection and sealing for diagnostic model inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unflatten.model.input_contract import (
    CoordinateTransform,
    ModelSafeInput,
    PagePlane,
    PhysicalScale,
    PixelValidityMask,
    validate_no_forbidden,
)
from unflatten.model.prediction_ir import (
    InferenceScope,
    PredictionIrInvalid,
    RawDocumentHypothesis,
    assemble,
    prediction_ir_projection,
    seal_fragment,
    validate_model_prediction_ir,
)


class ForbiddenModelChannel(ValueError):
    """Host-side data contains a channel forbidden from neural input."""


@dataclass(slots=True)
class DiagnosticModelRuntime:
    candidate_runtime: Any
    #: Owner 21. 12. ("layout expert ma byt tiez nativny"): the layout expert weights file of the
    #: bundle this runtime was loaded from, set by the loaders only for a bundle with a
    #: compressor (`model_bundle.layout_expert_weights_path`). `None` = nothing to load.
    layout_expert_weights: Path | None = None
    #: The bundle's table reader on the resident base (`attach_bundle_table_reader`), freed with
    #: the model. `None` = the bundle carries none or `--table-reader off`.
    table_reader: Any | None = None
    #: The header/footer rules are on unless switched off: True only for a one-package bundle.
    story_rules_default: bool = False
    #: The same rule for `loop-cut.v1`.
    loop_cut_default: bool = False
    #: `table-repair.v0`: True only for a one-package bundle once the policy is RATIFIED.
    table_repair_default: bool = False
    #: The operator fixed the speculator at start: the settings page cannot change it.
    speculator_locked: bool = False
    #: `candidate_runtime` as the bundle was loaded, kept aside once a job has been set
    #: (`speculator_choice.apply_speculator`).
    loaded_runtime: Any | None = None

    def _require_original_weights(self) -> None:
        """The reader writes into the resident weights; nothing may run while they are not known
        to be the originals. Decided by the reader's flag, never by an exception type."""
        if self.table_reader is not None and self.table_reader.base_dirty:
            from unflatten.table_reader.shared import BaseWeightsUnusable

            raise BaseWeightsUnusable("the base weights are not the originals")

    def extract(self, model_input: ModelSafeInput) -> Any:
        """Extract candidate-native visual features as an explicit worker stage."""
        self._require_original_weights()
        return self.candidate_runtime.extract(model_input)

    def decode_features(self, prepared: Any) -> RawDocumentHypothesis:
        """Decode already-extracted features through the candidate grammar path."""
        self._require_original_weights()
        return self.candidate_runtime.decode_features(prepared)

    def cut_at_loop(self, exc: Any, prepared: Any) -> RawDocumentHypothesis:
        """The page of a `DecodeMaxStepsExceeded`, cut before its repetition."""
        self._require_original_weights()
        return self.candidate_runtime.cut_at_loop(exc, prepared)

    @property
    def visual_compressor_identity(self) -> Any | None:
        """The loaded VC-1 compressor's identity, `None` for a runtime without one (and for a fake
        runtime that has never heard of it)."""
        return getattr(self.candidate_runtime, "visual_compressor_identity", None)

    def compression_provenance(self, prepared: Any) -> dict[str, Any] | None:
        """Hashes and counts of the plan the page runs, `None` without a compressor."""
        provenance = getattr(self.candidate_runtime, "compression_provenance", None)
        return None if provenance is None else provenance(prepared)

    @property
    def tokenizer(self) -> Any:
        """The DEC-007 D3-pinned tokenizer, delegated for docx_stage's `seal_page`."""
        return self.candidate_runtime.tokenizer

    @property
    def decode_policy(self) -> Any:
        """The frozen decode-time policy block (design D5), delegated for readiness."""
        return self.candidate_runtime.decode_policy

    @property
    def eval_cache_identity(self) -> Any:
        """The loaded checkpoint's cache identity (design G4), delegated for `seal_page`."""
        return self.candidate_runtime.eval_cache_identity

    @property
    def component_lock_hash(self) -> Any:
        """The verified component lock hash (design G4), delegated for `seal_page`."""
        return self.candidate_runtime.component_lock_hash

    @property
    def selection_policy_hash(self) -> Any:
        """The bundle's selection policy hash (design G4), delegated for `seal_page`."""
        return self.candidate_runtime.selection_policy_hash

    @property
    def vocabulary(self) -> Any:
        """The loaded composite vocabulary, delegated for `docx_stage.build_diagnostic_docx`'s
        `run.process_model_page(vocabulary=...)` call."""
        return self.candidate_runtime.vocabulary

    @staticmethod
    def seal(raw: RawDocumentHypothesis) -> Any:
        """Seal and serialize a terminated diagnostic hypothesis."""
        from unflatten.service.prediction_ir_artifact import build_prediction_ir_artifact

        return build_prediction_ir_artifact(seal_diagnostic_prediction(raw))

    def predict(self, model_input: ModelSafeInput) -> Any:
        if hasattr(self.candidate_runtime, "extract"):
            raw = self.decode_features(self.extract(model_input))
        else:
            self._require_original_weights()
            raw = self.candidate_runtime.decode(model_input)
        return self.seal(raw)


def attach_bundle_table_reader(
    model: DiagnosticModelRuntime, weights: Path, *, device: str, draft: bool = False
) -> None:
    """Put the bundle's table reader on the resident model. The one place both loaders call.
    `prepare` raising leaves `model.table_reader` unset and stops the load."""
    from unflatten.table_reader.shared import SharedBaseTableReader

    reader = SharedBaseTableReader(
        weights, hf_model=model.candidate_runtime.candidate.hf_model, device=device,
        draft=draft,
    )
    reader.prepare()
    model.table_reader = reader


def build_single_page_input(
    *,
    width_px: int,
    height_px: int,
    rgb_pixels: bytes,
    host_channels: Mapping[str, Any] | None = None,
) -> ModelSafeInput:
    """Build the sole authorized service input with every value explicit."""
    issues = validate_no_forbidden(host_channels or {})
    if issues:
        raise ForbiddenModelChannel(issues[0].message)
    return ModelSafeInput(
        planes=(PagePlane(0, width_px, height_px, rgb_pixels),),
        masks=(PixelValidityMask(bitmap=None),),
        transforms=(CoordinateTransform.identity(),),
        scale=PhysicalScale(status="known", dpi=300),
        profile="word-core-v0",
        input_mode="single_page",
        locale_hint=None,
    )


def seal_diagnostic_prediction(raw: RawDocumentHypothesis) -> dict[str, Any]:
    """Seal structure/text/typed output; resource predictions stay unresolved
    (D14: the S2-era policy that also refused typed predictions is superseded
    by DEC-021/§24 -- IR 0.3.0 carries typed predictions natively)."""
    if raw.resource_predictions:
        raise PredictionIrInvalid(
            "diagnostic runtime does not authorize resource predictions"
        )
    fragment = seal_fragment(raw, InferenceScope(kind="single_page"))
    payload = prediction_ir_projection(assemble((fragment,)))
    validate_model_prediction_ir(payload)
    return payload
