from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from unflatten.model import events_vocab
from unflatten.model.hashing import domain_hash
from unflatten.service.model_bundle import visual_feature_tap_from_identities


MERGE_PLAN_DOMAIN: Final = "unflatten.speculative.dflash-merge-plan/v1"
TAPS_BINDING_V2_DOMAIN: Final = "unflatten.speculative.dflash-taps-binding/v2"
DECODE_POLICY_DOMAIN: Final = "unflatten.speculative.dflash-decode-policy/v1"
BYPASS_PROFILE: Final = "bypass"
_BARE_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_VC1_ONLY_FIELDS: Final = ("layout_expert_sha256", "merge_plan_hash")


def normalise_sha256(value: str) -> str:
    """``sha256:<hex>`` from a bare 64-hex digest (what a bundle manifest keeps for the
    compressor and the layout expert); anything else, a prefixed digest included, is returned
    unchanged. The one place that decides how the two spellings compare."""
    return f"sha256:{value}" if _BARE_SHA256.fullmatch(value) else value


class TargetIdentityInvalid(ValueError):
    """The target identity is internally inconsistent."""


@dataclass(frozen=True, slots=True)
class TargetIdentity:
    checkpoint_sha256: str
    tokenizer_artifact_set_hash: str
    structural_vocabulary_hash: str
    visual_feature_tap: str
    sparse_source_checkpoint_sha256: str | None
    sparse_conversion_artifact_hash: str | None
    visual_profile_id: str
    compressor_sha256: str | None
    compression_ratio: str | None
    precision: str
    #: The layout expert whose region map steers the compressor (DEC-095 addendum A). Last for
    #: the sake of the dataclass defaults; `None` exactly for the bypass profile.
    layout_expert_sha256: str | None = None
    #: Hash of the compressor's merge plan (`merge_plan_hash`): which visual tokens are merged
    #: changes the hidden states the drafter learns from. `None` exactly for the bypass profile.
    merge_plan_hash: str | None = None

    def __post_init__(self) -> None:
        if self.visual_profile_id == BYPASS_PROFILE:
            if (
                self.compressor_sha256 is not None
                or self.compression_ratio is not None
                or self.layout_expert_sha256 is not None
                or self.merge_plan_hash is not None
            ):
                raise TargetIdentityInvalid(
                    "bypass visual profile must not carry compressor_sha256, compression_ratio, "
                    "layout_expert_sha256 or merge_plan_hash"
                )
        else:
            if self.compressor_sha256 is None:
                raise TargetIdentityInvalid(
                    f"visual profile {self.visual_profile_id!r} requires compressor_sha256"
                )
            if self.compression_ratio is None:
                raise TargetIdentityInvalid(
                    f"visual profile {self.visual_profile_id!r} requires compression_ratio"
                )
            if self.layout_expert_sha256 is None:
                raise TargetIdentityInvalid(
                    f"visual profile {self.visual_profile_id!r} requires layout_expert_sha256"
                )
            if self.merge_plan_hash is None:
                raise TargetIdentityInvalid(
                    f"visual profile {self.visual_profile_id!r} requires merge_plan_hash"
                )
        if (self.sparse_source_checkpoint_sha256 is None) != (
            self.sparse_conversion_artifact_hash is None
        ):
            raise TargetIdentityInvalid(
                "sparse_source_checkpoint_sha256 and sparse_conversion_artifact_hash "
                "must both be set or both be None"
            )


def identity_hash_payload(identity: TargetIdentity) -> dict[str, Any]:
    """``dataclasses.asdict(identity)`` for hashing, without ``layout_expert_sha256`` and
    ``merge_plan_hash`` when they are ``None``: a bypass identity then hashes exactly as it did
    before the fields existed, so the persisted bindings of every bypass target stay where they
    are. Shared by the taps binding and the drafter's compatibility hash."""
    payload = dataclasses.asdict(identity)
    for name in _VC1_ONLY_FIELDS:
        if payload[name] is None:
            del payload[name]
    return payload


def merge_plan_hash(compressor: Any) -> str:
    """Identity of a compressor's merge plan (``protected_labels``, ``min_score``,
    ``margin_tokens``, ``no_region_map``). Hashed over JSON, not the CBOR profile, because
    ``min_score`` is a float (as ``s7_dflash2_policy_hash`` does); the labels are a set, so their
    order is not part of the identity."""
    blob = json.dumps(
        {
            "protected_labels": sorted(set(compressor.protected_labels)),
            "min_score": float(compressor.min_score),
            "margin_tokens": int(compressor.margin_tokens),
            "no_region_map": compressor.no_region_map,
        },
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    digest = hashlib.sha256(f"{MERGE_PLAN_DOMAIN}\n{blob}".encode()).hexdigest()
    return f"sha256:{digest}"


def compressor_parent_sha256(compressor: Any) -> str:
    """The sparse checkpoint the compressor was trained against, as a ``TargetIdentity`` spells
    it; the identity's ``sparse_source_checkpoint_sha256`` must be this."""
    return normalise_sha256(compressor.parent_paired_checkpoint_sha256)


def compressor_target_fields(compressor: Any) -> dict[str, str]:
    """The identity fields a ``native.CompressorIdentity`` fixes, spelled as a
    :class:`TargetIdentity` spells them. The manifest reader and the runtime's drafter check both
    read the compressor through this function."""
    from unflatten.model.visual_compression.native import _STRIDE

    stride_y, stride_x = _STRIDE
    return {
        "visual_profile_id": compressor.profile,
        "compressor_sha256": normalise_sha256(compressor.weights_sha256),
        "compression_ratio": f"{stride_y}x{stride_x}",
        "layout_expert_sha256": normalise_sha256(compressor.layout_checkpoint_sha256),
        "merge_plan_hash": merge_plan_hash(compressor),
    }


def _compressor_fields_from_manifest(identities: Mapping[str, Any]) -> dict[str, str] | None:
    """The visual-profile fields of a bundle's ``identities``; ``None`` for a bundle without a
    ``visual_compressor`` block (the bypass profile). The block is parsed by the runtime's own
    ``CompressorIdentity`` (torch is imported only for a bundle that has one)."""
    block = identities.get("visual_compressor")
    if block is None:
        return None
    from unflatten.model.visual_compression.native import (
        CompressorIdentity,
        VisualCompressorRefused,
    )

    try:
        compressor = CompressorIdentity.from_block(block)
    except VisualCompressorRefused as exc:
        raise TargetIdentityInvalid(f"identities.visual_compressor is invalid ({exc})") from exc
    fields = compressor_target_fields(compressor)
    layout = identities.get("layout_expert")
    if not isinstance(layout, Mapping) or not isinstance(layout.get("weights_sha256"), str):
        raise TargetIdentityInvalid(
            "identities.visual_compressor needs identities.layout_expert.weights_sha256 "
            "(a string), the compressor's behaviour depends on the layout expert"
        )
    if normalise_sha256(layout["weights_sha256"]) != fields["layout_expert_sha256"]:
        raise TargetIdentityInvalid(
            "identities.layout_expert.weights_sha256 is not "
            "identities.visual_compressor.layout_checkpoint_sha256"
        )
    sparse = identities.get("sparse_model")
    if not isinstance(sparse, Mapping) or not isinstance(
        sparse.get("source_checkpoint_sha256"), str
    ):
        raise TargetIdentityInvalid(
            "identities.visual_compressor needs identities.sparse_model, the compressor is "
            "trained against a sparse checkpoint"
        )
    if normalise_sha256(sparse["source_checkpoint_sha256"]) != compressor_parent_sha256(
        compressor
    ):
        raise TargetIdentityInvalid(
            "identities.sparse_model.source_checkpoint_sha256 is not "
            "identities.visual_compressor.parent_paired_checkpoint_sha256"
        )
    return fields


def target_identity_from_manifest(
    manifest: Mapping[str, Any],
    *,
    precision: str,
    visual_profile_id: str | None = None,
    compressor_sha256: str | None = None,
    compression_ratio: str | None = None,
    layout_expert_sha256: str | None = None,
    merge_plan_hash: str | None = None,
) -> TargetIdentity:
    """The target identity of a verified bundle manifest.

    The visual profile is read from the manifest: no ``visual_compressor`` block is the bypass
    profile, a block gives the profile, the compressor, its ratio and the layout expert. The
    four optional arguments default to "as the manifest says"; one that is given must agree
    with the manifest (``None`` is not given, ``"bypass"`` is a value), or this raises."""
    identities = manifest["identities"]
    sparse = identities.get("sparse_model")
    fields = _compressor_fields_from_manifest(identities)
    given = {
        "visual_profile_id": visual_profile_id,
        "compressor_sha256": compressor_sha256,
        "compression_ratio": compression_ratio,
        "layout_expert_sha256": layout_expert_sha256,
        "merge_plan_hash": merge_plan_hash,
    }
    if fields is None:
        for name, value in given.items():
            if value is not None and not (name == "visual_profile_id" and value == BYPASS_PROFILE):
                raise TargetIdentityInvalid(
                    f"{name}={value!r} was given but the manifest has no visual_compressor block"
                )
        fields = {
            "visual_profile_id": BYPASS_PROFILE, "compressor_sha256": None,
            "compression_ratio": None, "layout_expert_sha256": None, "merge_plan_hash": None,
        }
    else:
        for name, value in given.items():
            if value is not None and normalise_sha256(value) != fields[name]:
                raise TargetIdentityInvalid(
                    f"{name}={value!r} disagrees with the manifest ({fields[name]!r})"
                )
    return TargetIdentity(
        checkpoint_sha256=identities["checkpoint_sha256"],
        tokenizer_artifact_set_hash=identities["tokenizer_artifact_set_hash"],
        structural_vocabulary_hash=events_vocab.TOKEN_MAP_HASH,
        visual_feature_tap=visual_feature_tap_from_identities(identities),
        sparse_source_checkpoint_sha256=sparse["source_checkpoint_sha256"] if sparse else None,
        sparse_conversion_artifact_hash=sparse["conversion_artifact_hash"] if sparse else None,
        precision=precision,
        **fields,
    )


def taps_binding_hash_v2(
    identity: TargetIdentity,
    *,
    hidden_taps: tuple[int, ...],
    final_tap: bool,
    dtype: str,
    export_mode: str,
) -> str:
    payload = {
        **identity_hash_payload(identity),
        "hidden_taps": list(hidden_taps),
        "final_tap": final_tap,
        "dtype": dtype,
        "export_mode": export_mode,
    }
    return domain_hash(TAPS_BINDING_V2_DOMAIN, payload)


def decode_policy_hash(
    *,
    capability_profile_id: str,
    composite_vocabulary_hash: str,
    loop_guard: str | None,
    loop_guard_v3_arm: str | None,
    loop_guard_policy_sha256: str | None,
    typed_decode: bool,
    region_decode: bool,
) -> str:
    return domain_hash(
        DECODE_POLICY_DOMAIN,
        {
            "capability_profile_id": capability_profile_id,
            "composite_vocabulary_hash": composite_vocabulary_hash,
            "loop_guard": loop_guard,
            "loop_guard_v3_arm": loop_guard_v3_arm,
            "loop_guard_policy_sha256": loop_guard_policy_sha256,
            "typed_decode": typed_decode,
            "region_decode": region_decode,
        },
    )
