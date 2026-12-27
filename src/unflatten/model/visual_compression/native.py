"""VC-1 natively on in MoE 98k: the compressor as a loaded, pinned object with its page plan.

DEC-095 addendum A (owner, 21. 12.): the compressor is accepted and belongs to the model bundle.
This module holds what the bundle's `identities.visual_compressor` block means in code:

* :class:`CompressorIdentity` -- the closed, typed block;
* :func:`load_native_compressor` -- sha256 of the weights file checked before unpickling, parent
  and architecture checked after, nothing loaded partially;
* :meth:`NativeVisualCompressor.page_plan` -- the protected mask of one page, and the fallback
  when the page has no region map (owner answer 1, 21. 12., DECIDED: `all_protected`, every token
  kept, bit-identical to bypass on that page; the block names the value explicitly);
* :func:`visual_compressor_refusal` -- the runtime configurations the compressor was never
  measured with.

Nothing here edits the files hashed by `vc1_formal.code_digest()`. Plan, provenance and refusals
carry hashes, counts and exception class names only, never page text or bundle ids.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import torch
from torch import Tensor

from unflatten.model import weights_file
from unflatten.model.visual_compression.region_maps import (
    RegionMap,
    RegionMapMismatch,
    protected_mask,
)
from unflatten.model.visual_compression.compressor_weights import (
    WEIGHTS_FORMAT,
    CompressorWeightsRefused,
    load_compressor_weights,
)
from unflatten.model.visual_compression.grid_merge import GridMergeCompressor, merged_grid_hw

PROFILE_ID: Final = "grid-merge-1x2-regions-v0"
WEIGHTS_FILENAME: Final = "compressor.weights.pt"
#: `all_protected` is DECIDED (owner 21. 12.); `plain_1x2` is implemented but rejected by the owner
#: as the fallback, so a bundle builder must name the value explicitly.
NO_REGION_MAP_POLICIES: Final = ("all_protected", "plain_1x2")
BLOCK_KEYS: Final = frozenset(
    {
        "profile",
        "decision",
        "weights_sha256",
        "parent_paired_checkpoint_sha256",
        "run_manifest_hash",
        "step",
        "merge_plan",
        "layout_checkpoint_sha256",
    }
)
MERGE_PLAN_KEYS: Final = frozenset(
    {"protected_labels", "min_score", "margin_tokens", "no_region_map"}
)
_STRIDE: Final = (1, 2)
_SHA: Final = re.compile(r"[0-9a-f]{64}")
_DOMAIN_SHA: Final = re.compile(r"sha256:[0-9a-f]{64}")


class VisualCompressorRefused(ValueError):
    """The bundle's compressor cannot run with this runtime configuration."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sha(block: Mapping[str, Any], key: str, where: str = "block") -> str:
    value = block[key]
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise VisualCompressorRefused(f"visual_compressor {where}.{key} must be 64 lowercase hex")
    return value


@dataclass(frozen=True, slots=True)
class CompressorIdentity:
    profile: str
    weights_sha256: str
    parent_paired_checkpoint_sha256: str
    layout_checkpoint_sha256: str
    protected_labels: tuple[str, ...]
    min_score: float
    margin_tokens: int
    no_region_map: str

    @classmethod
    def from_block(cls, block: Mapping[str, Any]) -> CompressorIdentity:
        """Closed keys, typed values; anything else raises `VisualCompressorRefused`."""
        if not isinstance(block, Mapping) or set(block) != BLOCK_KEYS:
            got = sorted(block) if isinstance(block, Mapping) else type(block).__name__
            raise VisualCompressorRefused(
                f"visual_compressor block must carry exactly {sorted(BLOCK_KEYS)}, got {got}"
            )
        if block["profile"] != PROFILE_ID:
            raise VisualCompressorRefused(f"visual_compressor profile is not {PROFILE_ID!r}")
        decision = block["decision"]
        if not isinstance(decision, str) or not decision:
            raise VisualCompressorRefused("visual_compressor decision must be a non-empty string")
        if not _is_int(block["step"]) or block["step"] < 0:
            raise VisualCompressorRefused("visual_compressor step must be a non-negative integer")
        manifest = block["run_manifest_hash"]
        if not isinstance(manifest, str) or not _DOMAIN_SHA.fullmatch(manifest):
            raise VisualCompressorRefused(
                "visual_compressor run_manifest_hash must be sha256:<hex>"
            )
        plan = block["merge_plan"]
        if not isinstance(plan, Mapping) or set(plan) != MERGE_PLAN_KEYS:
            raise VisualCompressorRefused(
                f"visual_compressor merge_plan must carry exactly {sorted(MERGE_PLAN_KEYS)}"
            )
        labels = plan["protected_labels"]
        if (
            not isinstance(labels, (list, tuple))
            or not labels
            or not all(isinstance(x, str) and x for x in labels)
        ):
            raise VisualCompressorRefused("merge_plan.protected_labels must be non-empty strings")
        score = plan["min_score"]
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise VisualCompressorRefused("merge_plan.min_score must be a finite number")
        margin = plan["margin_tokens"]
        if not _is_int(margin) or margin < 0:
            raise VisualCompressorRefused("merge_plan.margin_tokens must be a non-negative integer")
        if plan["no_region_map"] not in NO_REGION_MAP_POLICIES:
            raise VisualCompressorRefused(
                f"merge_plan.no_region_map must be one of {list(NO_REGION_MAP_POLICIES)}"
            )
        return cls(
            profile=PROFILE_ID,
            weights_sha256=_sha(block, "weights_sha256"),
            parent_paired_checkpoint_sha256=_sha(block, "parent_paired_checkpoint_sha256"),
            layout_checkpoint_sha256=_sha(block, "layout_checkpoint_sha256"),
            protected_labels=tuple(labels),
            min_score=float(score),
            margin_tokens=int(margin),
            no_region_map=plan["no_region_map"],
        )


@dataclass(frozen=True, slots=True)
class PagePlan:
    kind: Literal["region", "all_protected", "plain_1x2"]
    protected: Tensor | None  # bool (H*W,) on CPU; None means the plain grid plan
    visual_tokens: int
    protected_tokens: int
    kept_tokens: int
    reason: (
        str | None
    )  # why a fallback was taken (a class name or "no_region_map"); None for "region"


@dataclass(frozen=True, slots=True)
class NativeVisualCompressor:
    module: GridMergeCompressor
    identity: CompressorIdentity

    def page_plan(
        self,
        image_grid_thw: Tensor,
        n_tokens: int,
        region_map: RegionMap | None,
        region_map_error: str | None = None,
    ) -> PagePlan:
        """What this page keeps. A page with a map but no selected box is a `region` plan equal to
        plain 1x2 (not a fallback). A page without a map takes `identity.no_region_map`
        (owner answer 1: `all_protected`), with `region_map_error` (an exception class name) or
        `"no_region_map"` as the reason. A map of another layout checkpoint raises."""
        hw = merged_grid_hw(image_grid_thw.reshape(1, 3).cpu(), n_tokens)
        ident, reason = self.identity, None
        if region_map is not None:
            if region_map.layout_checkpoint_sha256 != ident.layout_checkpoint_sha256:
                raise RegionMapMismatch("region map was made by another layout checkpoint")
            kind = "region"
            protected: Tensor | None = protected_mask(
                region_map,
                hw,
                labels=ident.protected_labels,
                min_score=ident.min_score,
                margin_tokens=ident.margin_tokens,
            )
        else:
            reason = region_map_error or "no_region_map"
            kind = ident.no_region_map
            protected = torch.ones(n_tokens, dtype=torch.bool) if kind == "all_protected" else None
        kept = int(self.module.plan(hw, protected).representative.shape[0])
        protected_tokens = 0 if protected is None else int(protected.sum())
        return PagePlan(kind, protected, n_tokens, protected_tokens, kept, reason)  # type: ignore[arg-type]

    def provenance(self, plan: PagePlan) -> dict[str, Any]:
        """Hashes and counts only (`PageDecodeResult.detail["visual_compressor"]`)."""
        return {
            "profile": self.identity.profile,
            "weights_sha256": self.identity.weights_sha256,
            "layout_checkpoint_sha256": self.identity.layout_checkpoint_sha256,
            "plan": plan.kind,
            "visual_tokens": plan.visual_tokens,
            "kept_tokens": plan.kept_tokens,
            "protected_tokens": plan.protected_tokens,
            "reason": plan.reason,
        }


def visual_compressor_refusal(
    *,
    kv_cache_mode: str,
    prefill_chunk_tokens: int | None,
    decoder_is_bf16: bool,
    deepstack: bool,
    sparse: bool,
) -> str | None:
    """A message when the compressor must not run with this configuration, else `None`."""
    if kv_cache_mode in ("fp8_full", "fp8_chunked"):
        return (
            f"visual compressor refused with kv_cache_mode={kv_cache_mode!r}: "
            "never measured with an fp8 KV cache"
        )
    if prefill_chunk_tokens is not None:
        return (
            "visual compressor refused with chunked prefill: "
            "chunked prefill was never run through the compressed prefix"
        )
    if not decoder_is_bf16:
        return (
            "visual compressor refused with a quantized decoder: it was trained on the bf16 parent"
        )
    if not deepstack or not sparse:
        return "visual compressor refused: it belongs to the DeepStack sparse (MoE) arm"
    return None


def _load_converted(
    path: Path, identity: CompressorIdentity, device: str
) -> tuple[GridMergeCompressor, dict[str, Any]]:
    """`vc1_formal.load_compressor_weights` for the safetensors conversion, with the same checks
    (that module is hashed by `code_digest()` and may not change). The sha256 compared is the
    original's, so an unpinned conversion is refused before its tensors are read."""
    actual = weights_file.origin_sha256(path)
    if actual != identity.weights_sha256:
        raise CompressorWeightsRefused(
            f"weights file {path} has sha256 {actual}, expected {identity.weights_sha256}"
        )
    try:
        payload = weights_file.load(path)
    except weights_file.WeightsFileInvalid as exc:
        raise CompressorWeightsRefused(f"{path} is not a compressor weights file: {exc}") from exc
    if set(payload) != {"format", "meta", "state_dict"}:
        raise CompressorWeightsRefused(f"{path} is not a compressor weights file")
    if payload["format"] != WEIGHTS_FORMAT:
        raise CompressorWeightsRefused(
            f"weights file format {payload['format']!r} is not {WEIGHTS_FORMAT!r}"
        )
    meta = payload["meta"]
    parent = meta.get("parent_paired_checkpoint_sha256")
    if parent != identity.parent_paired_checkpoint_sha256:
        raise CompressorWeightsRefused(
            f"weights file belongs to parent {parent!r}, "
            f"not {identity.parent_paired_checkpoint_sha256!r}"
        )
    compressor = GridMergeCompressor(
        meta["d_model"],
        stride=tuple(meta["stride"]),
        hidden=meta["hidden"],
        level_dims=meta["level_dims"],
    )
    try:
        compressor.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise CompressorWeightsRefused(
            f"{path}: state_dict does not fit the compressor its meta describes: {exc}"
        ) from exc
    return compressor.to(device), meta


def load_native_compressor(
    directory: Path,
    block: Mapping[str, Any],
    *,
    d_model: int,
    deepstack_levels: int,
    device: str,
) -> NativeVisualCompressor:
    """Load the bundle's compressor. The weights' sha256 is checked before unpickling, the parent
    in the file's own meta, then stride, `d_model` and the DeepStack level count. Any mismatch
    raises; nothing is returned partially."""
    identity = CompressorIdentity.from_block(block)
    path = weights_file.resolve(Path(directory) / WEIGHTS_FILENAME)
    if path.suffix == ".safetensors":
        module, meta = _load_converted(path, identity, device)
    else:
        module, meta = load_compressor_weights(
            path,
            expected_sha256=identity.weights_sha256,
            expected_parent_sha256=identity.parent_paired_checkpoint_sha256,
            device=device,
        )
    if tuple(meta["stride"]) != _STRIDE:
        raise VisualCompressorRefused(f"compressor stride {tuple(meta['stride'])} is not {_STRIDE}")
    if meta["d_model"] != d_model:
        raise VisualCompressorRefused(
            f"compressor d_model {meta['d_model']} is not the model's {d_model}"
        )
    if len(meta["level_dims"]) != deepstack_levels:
        raise VisualCompressorRefused(
            f"compressor has {len(meta['level_dims'])} DeepStack levels, "
            f"the model {deepstack_levels}"
        )
    module.eval().requires_grad_(False)
    return NativeVisualCompressor(module=module, identity=identity)
