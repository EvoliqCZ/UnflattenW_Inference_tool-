"""D7 model bundle: manifest read + full torch-free verify (plan T8).

A model bundle is one self-contained directory carrying everything a
diagnostic worker needs to reload the exact checkpoint it was built from:
the weights-only checkpoint, its ancestry sidecar (re-finalized for the
NEW bytes), the component lock, the qwen text allowlist, a pinned copy of
the loop-guard v2 caps, the frozen decode policy block, and -- when
available at build time -- the base Qwen model's pinned weight hashes.
Nothing inside it references `runs/` or any server path (design D7).

**This module never imports torch**, directly or indirectly, so
`api_cli.py` (design D9 §6.1: reads only `identities.component_lock_hash`
from a bundle, never loads a model) stays torch-free by construction --
`scripts/build_model_bundle.py` is the only place a checkpoint's TENSOR
payload is ever inspected, and it imports torch itself for that.

`verify_bundle` is therefore necessarily lighter than a full checkpoint
load: it cannot inspect the `.pt` file's own embedded `ancestry_hash`
tensor payload (only `scripts/build_model_bundle.py verify` and the
worker's own `load_candidate_runtime` -- both torch-consuming -- do that).
It instead treats the manifest's own `identities.ancestry_hash` as the
sidecar's expected embedded value, and separately pins the WHOLE manifest
file's own SHA-256 (`UNFLATTEN_MODEL_BUNDLE_SHA256`, the "self-reference"
note in D7): a manifest that lied about `ancestry_hash` while shipping a
sidecar carrying a different one is still caught (`verify_sidecar`'s own
self-hash and cross-check), and every byte of the checkpoint file itself
is bound to the manifest by a direct SHA-256 comparison. The worker's own
startup (`candidate_runtime.load_candidate_runtime` /
`verify_decode_bindings`) independently re-verifies `optimizer_state_dict`
absence, `cache_identity` binding and `typed_head_config_hash` against the
REAL loaded checkpoint state -- this module's checks are a torch-free
pre-flight, not a replacement for those.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from unflatten import layout_expert, table_reader
from unflatten.model import checkpoint_ancestry as ca
from unflatten.model import weights_file
from unflatten.model.cbor import encode as cbor_encode
from unflatten.model.hashing import domain_hash
from unflatten.model.loop_guard_v2_caps import (
    LoopGuardCapsStale,
    parse_loop_guard_v2_caps,
    refuse_unless_caps_bind,
)
from unflatten.model.quantization.spec import bf16_spec
from unflatten.model.decode_selection_policy import (
    S4SelectionPolicyInvalid,
    load_s4_selection_policy,
    s4_selection_policy_hash,
)

BUNDLE_SCHEMA_VERSION = "1.0.0"

MANIFEST_FILENAME = "manifest.json"
#: DEC-050 §3/§1 -- when a bundle carries its own copy of the backbone, its
#: files live under this subdirectory. Absent entirely -> today's behaviour
#: byte-identical (base weights load offline from the HF cache instead).
BACKBONE_DIRNAME = "backbone"
CHECKPOINT_FILENAME = "checkpoint.weights.pt"
ANCESTRY_FILENAME = CHECKPOINT_FILENAME + ".ancestry.json"
COMPONENT_LOCK_FILENAME = "component-lock.json"
ALLOWLIST_FILENAME = "qwen_text_allowlist.json"
CAPS_FILENAME = "loop_guard_v2_caps.json"
DECODE_POLICY_FILENAME = "decode_policy.json"
PINNED_HASHES_FILENAME = "qwen-pinned-hashes.json"
#: DEC-087 addendum K -- a bundle may carry the trained S6 sparse (MoE) model in
#: this subdirectory: the step-zero overlay it grew from and its trained state.
#: Absent entirely -> the bundle is the Dense model it always was.
SPARSE_MODEL_DIRNAME = "sparse_model"
SPARSE_CONVERSION_FILENAME = "conversion.json"
SPARSE_STATE_FILENAME = "model.pt"
_SPARSE_FILES = (SPARSE_CONVERSION_FILENAME, "adapter.safetensors", SPARSE_STATE_FILENAME)
_STEP0_CONVERSION_DOMAIN = "unflatten.moe-step0-conversion/v1"
#: DEC-095 addendum A (owner, 21. 12.) -- a MoE bundle carries the accepted VC-1 compressor in
#: this subdirectory, named by `identities.visual_compressor`. Absent entirely -> no compressor.
#: The key sets below are literal copies of `native.BLOCK_KEYS` / `MERGE_PLAN_KEYS` /
#: `NO_REGION_MAP_POLICIES` (this module is imported by the API process and stays torch-free);
#: `tests/service/test_model_bundle_visual_compressor.py` holds the copies equal.
VISUAL_COMPRESSOR_DIRNAME = "visual_compressor"
VISUAL_COMPRESSOR_FILENAME = "compressor.weights.pt"
_VISUAL_COMPRESSOR_PROFILE = "grid-merge-1x2-regions-v0"
_VISUAL_COMPRESSOR_BLOCK_KEYS = frozenset(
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
_VISUAL_COMPRESSOR_MERGE_PLAN_KEYS = frozenset(
    {"protected_labels", "min_score", "margin_tokens", "no_region_map"}
)
_VISUAL_COMPRESSOR_NO_REGION_MAP = ("all_protected", "plain_1x2")
#: Decided 2026-12-21: the layout expert is native too. A bundle that carries the
#: compressor also carries the layout expert whose maps it was trained on, in this subdirectory,
#: named by `identities.layout_expert`; the expert comes from the bundle. That is all that was
#: decided. The rest is PROPOSED: an expert block or
#: directory WITHOUT `identities.visual_compressor` is refused, because the expert has no consumer
#: without a compressor and a half-bundle is easier to loosen later than to tighten. Variant:
#: accept an expert-only bundle for the DEC-097 merge. Lifted by a decision that gives the expert
#: its own use.
LAYOUT_EXPERT_DIRNAME = "layout_expert"
LAYOUT_EXPERT_FILENAME = "layout_expert.weights.pt"
_LAYOUT_EXPERT_BLOCK_KEYS = frozenset({"weights_sha256"})
#: One-package bundle (plan 22. 12., P1/P2): a compressor bundle that also carries the table reader
#: weights and the layout expert's base snapshot, named by `identities.table_reader` and
#: `identities.layout_expert_base`. Both or neither.
TABLE_READER_DIRNAME = "table_reader"
TABLE_READER_FILENAME = "table_reader.weights.pt"
_TABLE_READER_BLOCK_KEYS = frozenset({"weights_sha256"})
LAYOUT_EXPERT_BASE_DIRNAME = "layout_expert_base"
LAYOUT_EXPERT_BASE_LICENCE_FILES = ("LICENSE", "NOTICE")
_LAYOUT_EXPERT_BASE_BLOCK_KEYS = frozenset({"source_repo", "source_revision", "files"})
#: A one-package bundle may carry the trained DFlash 2 drafter (DEC-098) in this subdirectory,
#: named by `identities.drafter`. The profile is a literal copy of
#: `dflash2.SPECULATOR_PROFILE_DFLASH2` (torch-free here; a test holds the two equal).
DRAFTER_DIRNAME = "drafter"
DRAFTER_FILENAME = "drafter.weights.pt"
_DRAFTER_PROFILE = "dflash2-block-selector.v0"
_DRAFTER_BLOCK_KEYS = frozenset({"profile", "weights_sha256"})

_APPROVED_SELECTION_POLICY_PATH = (
    Path(__file__).parents[1] / "model" / "policies" / "s4_selection_policy.v15b.json"
)

#: Every bundle must carry these (manifest.json itself is never one of its
#: own `files` entries -- it names them, not itself).
REQUIRED_FILES: tuple[str, ...] = (
    CHECKPOINT_FILENAME,
    ANCESTRY_FILENAME,
    COMPONENT_LOCK_FILENAME,
    ALLOWLIST_FILENAME,
    CAPS_FILENAME,
    DECODE_POLICY_FILENAME,
    PINNED_HASHES_FILENAME,
)
OPTIONAL_FILES: tuple[str, ...] = ()

_CHUNK_BYTES = 1 << 20
_TOKENIZER_HASH_DOMAIN = "rfc004.qwen-tokenizer-artifact-set/v1"
_REQUIRED_TOKENIZER_FILES = frozenset({"tokenizer.json", "tokenizer_config.json"})
_OPTIONAL_TOKENIZER_FILES = frozenset(
    {
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    }
)


class ModelBundleInvalid(ValueError):
    """A model bundle directory failed manifest, file-hash, sidecar, caps
    binding, or base-model pin verification."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _sha_eq(actual: str, expected: str) -> bool:
    """Digest equality independent of the `sha256:` prefix: the real
    `qwen-pinned-hashes.json` stores bare hex, `_sha256_file` and the
    manifests use the prefixed form (the first real verify
    refused a correct weight file for the prefix alone)."""
    if not isinstance(actual, str) or not isinstance(expected, str):
        return False
    return _bare_hex(actual) == _bare_hex(expected) and bool(_bare_hex(actual))


def _bare_hex(digest: str) -> str:
    return digest.removeprefix("sha256:").strip().lower()


def _tokenizer_artifact_set_hash(snapshot_dir: Path, *, model_id: str, revision: str) -> str:
    """Torch-free equivalent of the tokenizer identity calculation."""
    present = {path.name for path in snapshot_dir.iterdir() if path.is_file()}
    missing = sorted(_REQUIRED_TOKENIZER_FILES - present)
    if missing:
        raise ModelBundleInvalid(
            f"offline HF snapshot is missing required tokenizer file(s): {', '.join(missing)}"
        )
    names_to_hash = _REQUIRED_TOKENIZER_FILES | _OPTIONAL_TOKENIZER_FILES
    files = [
        {
            "path": name,
            "sha256": _sha256_file(snapshot_dir / name),
            "size": (snapshot_dir / name).stat().st_size,
        }
        for name in sorted(present & names_to_hash)
    ]
    payload = {
        "model_id": model_id,
        "revision": revision,
        "files": files,
        "ignored_file_names": sorted(present - names_to_hash),
    }
    digest = hashlib.sha256(_TOKENIZER_HASH_DOMAIN.encode() + b"\x00" + cbor_encode(payload))
    return f"sha256:{digest.hexdigest()}"


def visual_feature_tap_from_identities(identities: Mapping[str, Any]) -> str:
    """DEC-056: the visual tap the bundle's checkpoint was trained on.
    Absent -- every v15b bundle -- means `"pooler_output"`; a DeepStack
    (v16) bundle carries e.g. `"pooler_output+deepstack:5,11,17"`, copied
    from the checkpoint by `scripts/build_model_bundle.py`."""
    return str(identities.get("visual_feature_tap") or "pooler_output")


def load_manifest(bundle_dir: Path | str) -> dict[str, Any]:
    """Parse and shape-check `manifest.json` -- the ONLY file this reads.

    This is the sole entry point `api_cli.py` may call (design D9 §6.1):
    it never opens the checkpoint, the caps file, or anything else in the
    bundle, so no bundle content can pull torch into `api_cli`'s process
    through this function.
    """
    path = Path(bundle_dir) / MANIFEST_FILENAME
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ModelBundleInvalid(f"model bundle manifest {path} cannot be read: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ModelBundleInvalid(f"model bundle manifest {path} must be a JSON object")
    if manifest.get("bundle_schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ModelBundleInvalid(
            "model bundle manifest bundle_schema_version "
            f"{manifest.get('bundle_schema_version')!r} != {BUNDLE_SCHEMA_VERSION!r}"
        )
    for key in ("files", "identities", "base_model"):
        if not isinstance(manifest.get(key), dict):
            raise ModelBundleInvalid(f"model bundle manifest is missing object field {key!r}")
    return manifest


def precision_spec_hash_from_bundle(bundle_dir: Path | str) -> str:
    """`identities.precision.spec_hash`, defaulting to the bf16 sentinel
    spec's hash when absent -- every bundle built before quantization
    existed carries no `precision` block at all, and must keep verifying
    exactly as a bf16 bundle (owner requirement item 3: "existing bf16
    bundles unchanged and still verify")."""
    manifest = load_manifest(bundle_dir)
    precision = manifest["identities"].get("precision")
    if not isinstance(precision, Mapping):
        return bf16_spec().spec_hash
    value = precision.get("spec_hash")
    if not isinstance(value, str) or not value:
        raise ModelBundleInvalid("model bundle manifest identities.precision.spec_hash missing")
    return value


def component_lock_hash_from_bundle(bundle_dir: Path | str) -> str:
    """D9 §6.1: the one value `api_cli.py` reads from a model bundle --
    never a model load, never torch."""
    manifest = load_manifest(bundle_dir)
    value = manifest["identities"].get("component_lock_hash")
    if not isinstance(value, str) or not value:
        raise ModelBundleInvalid("model bundle manifest identities.component_lock_hash missing")
    return value


def _part_path(pt_path: Path) -> Path:
    """The one file of a weights part, `.pt` or its safetensors conversion."""
    try:
        return weights_file.resolve(pt_path)
    except weights_file.WeightsFileInvalid as exc:
        raise ModelBundleInvalid(f"model bundle: {exc}") from exc


def checkpoint_path(bundle_dir: Path | str) -> Path:
    """The bundle's checkpoint file; its sidecar is `<this name>.ancestry.json`."""
    return _part_path(Path(bundle_dir) / CHECKPOINT_FILENAME)


def _only_weights_file(directory: Path, pt_name: str) -> Path:
    """`directory` holds exactly one file: `pt_name` or its safetensors conversion."""
    on_disk = sorted(p.name for p in directory.iterdir())
    converted = Path(pt_name).with_suffix(".safetensors").name
    if on_disk not in ([pt_name], [converted]):
        raise ModelBundleInvalid(
            f"model bundle {directory.name}/ must hold exactly {pt_name} or {converted}, "
            f"found {on_disk}"
        )
    return directory / on_disk[0]


def _pinned_part_sha256(path: Path) -> str:
    """The sha256 that names a pinned part: the file's own for `.pt`; a safetensors file must
    itself be a conversion listed in `weights_file.SAFETENSORS_OF`, and is named by its original's.
    Trusted are neither a manifest naming its sha256 nor the `.pt` bytes under the new name."""
    digest = _sha256_file(path)
    if path.suffix != ".safetensors":
        return digest
    for original, converted in weights_file.SAFETENSORS_OF.items():
        if converted == _bare_hex(digest):
            return original
    raise ModelBundleInvalid(
        f"model bundle {path.parent.name}/{path.name} is not a pinned conversion"
    )


def manifest_sha256(bundle_dir: Path | str) -> str:
    """SHA-256 of the raw `manifest.json` bytes -- what
    `UNFLATTEN_MODEL_BUNDLE_SHA256` pins (design D7 self-reference note)."""
    return _sha256_file(Path(bundle_dir) / MANIFEST_FILENAME)


def _verify_file_set(bundle_dir: Path, files: Mapping[str, Any]) -> None:
    if not files:
        raise ModelBundleInvalid("model bundle manifest names no files")
    on_disk = {
        p.name for p in bundle_dir.iterdir() if p.is_file() and p.name != MANIFEST_FILENAME
    }
    named = set(files)
    missing = sorted(named - on_disk)
    if missing:
        raise ModelBundleInvalid(f"model bundle is missing file(s): {', '.join(missing)}")
    extra = sorted(on_disk - named)
    if extra:
        raise ModelBundleInvalid(
            f"model bundle has unaccounted-for file(s) not named in the manifest: "
            f"{', '.join(extra)}"
        )
    for name, meta in files.items():
        if (
            not isinstance(meta, Mapping)
            or not isinstance(meta.get("sha256"), str)
            or not isinstance(meta.get("size_bytes"), int)
        ):
            raise ModelBundleInvalid(f"model bundle manifest files[{name!r}] is malformed")
        path = bundle_dir / name
        size = path.stat().st_size
        if size != meta["size_bytes"]:
            raise ModelBundleInvalid(
                f"model bundle file {name} size {size} != manifest {meta['size_bytes']}"
            )
        if not _sha_eq(_sha256_file(path), meta["sha256"]):
            raise ModelBundleInvalid(f"model bundle file {name} sha256 does not match manifest")


def _verify_ancestry(bundle_dir: Path, identities: Mapping[str, Any]) -> dict[str, Any]:
    try:
        doc = ca.verify_sidecar(
            checkpoint_path(bundle_dir),
            expect_base_ancestry_hash=identities.get("base_ancestry_hash"),
            expect_s1_run_manifest_hash=identities.get("source_s1_run_manifest_hash"),
            embedded_ancestry_hash=identities.get("ancestry_hash"),
        )
    except ca.CheckpointAncestryInvalid as exc:
        raise ModelBundleInvalid(f"model bundle ancestry sidecar refused: {exc}") from exc
    if doc["ancestry_hash"] != identities.get("ancestry_hash"):
        raise ModelBundleInvalid("sidecar ancestry_hash does not match manifest identities")
    if doc["checkpoint"]["checkpoint_sha256"] != identities.get("checkpoint_sha256"):
        raise ModelBundleInvalid("sidecar checkpoint_sha256 does not match manifest identities")
    if doc["checkpoint"]["checkpoint_id"] != identities.get("checkpoint_id"):
        raise ModelBundleInvalid("sidecar checkpoint_id does not match manifest identities")
    return doc


def _verify_caps(bundle_dir: Path, identities: Mapping[str, Any]) -> None:
    caps_path = bundle_dir / CAPS_FILENAME
    try:
        raw = json.loads(caps_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelBundleInvalid(f"model bundle caps file cannot be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise ModelBundleInvalid("model bundle caps file must hold a JSON object")
    try:
        caps = parse_loop_guard_v2_caps(raw, origin=str(caps_path))
    except ValueError as exc:
        raise ModelBundleInvalid(f"model bundle caps file invalid: {exc}") from exc
    if not _sha_eq(caps.sha256, identities.get("loop_guard_v2_caps_sha256", "")):
        raise ModelBundleInvalid(
            "model bundle loop_guard_v2_caps.json sha256 does not match manifest identities"
        )
    eval_cache_identity = identities.get("eval_cache_identity")
    if not isinstance(eval_cache_identity, Mapping):
        raise ModelBundleInvalid("model bundle manifest identities.eval_cache_identity missing")
    try:
        refuse_unless_caps_bind(caps, eval_cache_identity)
    except LoopGuardCapsStale as exc:
        raise ModelBundleInvalid(f"model bundle loop guard v2 caps do not bind: {exc}") from exc


def approved_s4_decode_policy() -> tuple[dict[str, Any], str]:
    """Return the ratified S4-v15b decode block and its policy identity.

    This is the deployment trust anchor for D5/D7: a bundle may not select a
    different policy merely by refreshing its file hashes and manifest.
    """
    try:
        selection_policy = load_s4_selection_policy(_APPROVED_SELECTION_POLICY_PATH)
        return dict(selection_policy["decode"]), s4_selection_policy_hash(selection_policy)
    except S4SelectionPolicyInvalid as exc:
        raise ModelBundleInvalid(f"approved S4 selection policy is invalid: {exc}") from exc


def _verify_decode_policy(bundle_dir: Path, identities: Mapping[str, Any]) -> None:
    """Refuse a bundle whose D5 decode policy is not the approved S4-v15b one."""
    path = bundle_dir / DECODE_POLICY_FILENAME
    try:
        decode_policy = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ModelBundleInvalid(f"model bundle decode policy cannot be read: {exc}") from exc
    if not isinstance(decode_policy, Mapping):
        raise ModelBundleInvalid("model bundle decode policy must hold a JSON object")

    approved_decode, approved_hash = approved_s4_decode_policy()
    if decode_policy.get("decode") != approved_decode:
        raise ModelBundleInvalid(
            "model bundle decode policy is not the approved frozen S4-v15b block"
        )
    if decode_policy.get("selection_policy_hash") != approved_hash:
        raise ModelBundleInvalid(
            "model bundle decode policy selection_policy_hash is not the approved S4-v15b hash"
        )
    if identities.get("selection_policy_hash") != approved_hash:
        raise ModelBundleInvalid(
            "model bundle manifest selection_policy_hash is not the approved S4-v15b hash"
        )


def _verify_base_model_pin(
    bundle_dir: Path, base_model: Mapping[str, Any], *, hf_cache_dir: Path | str | None
) -> None:
    pinned_path = bundle_dir / PINNED_HASHES_FILENAME
    try:
        pinned = json.loads(pinned_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelBundleInvalid(f"model bundle pinned-hashes file cannot be read: {exc}") from exc
    if not isinstance(pinned, dict):
        raise ModelBundleInvalid("model bundle pinned-hashes file must hold a JSON object")
    if pinned.get("revision") != base_model.get("revision"):
        raise ModelBundleInvalid(
            f"model bundle {PINNED_HASHES_FILENAME} revision does not match manifest base_model"
        )
    for key in ("weights_set_sha256", "processor_set_sha256"):
        if pinned.get(key) != base_model.get(key):
            raise ModelBundleInvalid(
                f"model bundle {PINNED_HASHES_FILENAME} {key} does not match manifest base_model"
            )
    model_id = base_model.get("model_id")
    revision = base_model.get("revision")
    if (
        not isinstance(model_id, str)
        or not isinstance(revision, str)
        or not model_id
        or not revision
    ):
        raise ModelBundleInvalid("model bundle manifest base_model.model_id/revision missing")

    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(
        model_id, "tokenizer.json", revision=revision, cache_dir=hf_cache_dir
    )
    if not isinstance(cached, str):
        raise ModelBundleInvalid(
            f"no local HF cache snapshot for {model_id}@{revision} "
            f"(try_to_load_from_cache returned {cached!r}); base weights are not "
            "distributed inside the bundle (design D7) and must be present offline"
        )
    snapshot_dir = Path(cached).parent
    _verify_hf_assets(
        snapshot_dir, pinned, fallback_dirs=_fallback_snapshot_dirs(model_id, revision)
    )
    tokenizer_hash = _tokenizer_artifact_set_hash(
        snapshot_dir, model_id=model_id, revision=revision
    )
    if not _sha_eq(tokenizer_hash, base_model.get("tokenizer_artifact_set_hash", "")):
        # `base_model` intentionally stays small on disk; the identity lives
        # in the manifest identities block and is injected by the caller.
        raise ModelBundleInvalid("offline HF tokenizer hash does not match bundle identity")


#: Optional HF cache dir(s) (``os.pathsep``-separated) that may supply a pinned
#: asset ABSENT from the tokenizer's snapshot. S4 v16 hashed its tokenizer over a
#: snapshot without ``video_preprocessor_config.json`` (file names enter that
#: hash) while its pinned processor set requires the file, so no single snapshot
#: satisfies both (17. 10.). The fallback asset is sha256-checked like any other;
#: an asset present in the primary snapshot is never looked up elsewhere.
HF_ASSET_FALLBACK_ENV = "UNFLATTEN_HF_ASSET_FALLBACK_CACHE"


def _fallback_snapshot_dirs(model_id: str, revision: str) -> tuple[Path, ...]:
    raw = os.environ.get(HF_ASSET_FALLBACK_ENV, "")
    repo = "models--" + model_id.replace("/", "--")
    return tuple(
        Path(entry) / repo / "snapshots" / revision for entry in raw.split(os.pathsep) if entry
    )


def _verify_hf_assets(
    snapshot_dir: Path, pinned: Mapping[str, Any], *, fallback_dirs: Sequence[Path] = ()
) -> None:
    """Verify every declared offline Qwen asset, not merely a sentinel tokenizer.

    The pinned-hashes record is the authority for the two asset families.  A
    missing declaration, unsafe path, missing cached asset, or changed byte is
    a refusal; accepting a partial snapshot would turn D7's pin into a probe.
    """
    for family in ("weights", "processor"):
        declared = pinned.get(family)
        if not isinstance(declared, Mapping) or not declared:
            raise ModelBundleInvalid(
                f"model bundle {PINNED_HASHES_FILENAME} {family} must be a non-empty object"
            )
        for relative_name, expected_sha256 in declared.items():
            if not isinstance(relative_name, str) or not relative_name:
                raise ModelBundleInvalid(f"model bundle pinned {family} asset name is invalid")
            relative_path = Path(relative_name)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ModelBundleInvalid(
                    f"model bundle pinned {family} asset path {relative_name!r} is unsafe"
                )
            if not isinstance(expected_sha256, str):
                raise ModelBundleInvalid(
                    f"model bundle pinned {family} asset {relative_name!r} has no sha256"
                )
            path = snapshot_dir / relative_path
            if not path.is_file():
                path = next(
                    (d / relative_path for d in fallback_dirs if (d / relative_path).is_file()),
                    path,
                )
            if not path.is_file():
                raise ModelBundleInvalid(
                    f"offline HF snapshot is missing pinned {family} asset {relative_name!r}"
                )
            if not _sha_eq(_sha256_file(path), expected_sha256):
                raise ModelBundleInvalid(
                    f"offline HF pinned {family} asset {relative_name!r} sha256 does not match"
                )


def _verify_backbone_dir(
    bundle_dir: Path, identities: Mapping[str, Any], base_model: Mapping[str, Any]
) -> None:
    """DEC-050 §3: when a bundle carries the backbone in `backbone/`, verify
    every declared file's SHA-256 and refuse identity drift.

    Absent `identities.backbone` -> no-op (today's behaviour byte-identical,
    per DEC-050 §1: "Absent -> today's behaviour byte-identical"). When
    present, the model_id/revision it names must agree with the manifest's
    own `base_model` block -- the mechanism that keeps a carried backbone's
    identity honest instead of letting it silently diverge from the rest of
    the bundle's pins (owner requirement item 1).
    """
    backbone = identities.get("backbone")
    if backbone is None:
        return
    if not isinstance(backbone, Mapping):
        raise ModelBundleInvalid("model bundle manifest identities.backbone must be an object")
    for key in ("source_model_id", "source_revision", "files"):
        if key not in backbone:
            raise ModelBundleInvalid(f"model bundle manifest identities.backbone missing {key!r}")
    if backbone["source_model_id"] != base_model.get("model_id"):
        raise ModelBundleInvalid(
            "model bundle identities.backbone.source_model_id does not match base_model.model_id"
        )
    if backbone["source_revision"] != base_model.get("revision"):
        raise ModelBundleInvalid(
            "model bundle identities.backbone.source_revision does not match base_model.revision"
        )
    files = backbone["files"]
    if not isinstance(files, Mapping) or not files:
        raise ModelBundleInvalid(
            "model bundle manifest identities.backbone.files must be a non-empty object"
        )
    backbone_dir = bundle_dir / BACKBONE_DIRNAME
    if not backbone_dir.is_dir():
        raise ModelBundleInvalid(
            f"model bundle names identities.backbone but has no {BACKBONE_DIRNAME}/ directory"
        )
    _verify_listed_dir(backbone_dir, files, label="backbone")


def _verify_listed_dir(directory: Path, files: Mapping[str, Any], *, label: str) -> None:
    """Every file `files` names is under `directory` with its sha256, and no other file is."""
    for relative_name, expected_sha256 in files.items():
        if not isinstance(relative_name, str) or not relative_name:
            raise ModelBundleInvalid(f"model bundle {label} file name is invalid")
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ModelBundleInvalid(f"model bundle {label} file path {relative_name!r} is unsafe")
        if not isinstance(expected_sha256, str) or not expected_sha256:
            raise ModelBundleInvalid(f"model bundle {label} file {relative_name!r} has no sha256")
        path = directory / relative_path
        if not path.is_file():
            raise ModelBundleInvalid(f"model bundle {label} is missing file {relative_name!r}")
        if not _sha_eq(_sha256_file(path), expected_sha256):
            raise ModelBundleInvalid(
                f"model bundle {label} file {relative_name!r} sha256 does not match manifest"
            )
    on_disk = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    extra = sorted(on_disk - set(files))
    if extra:
        raise ModelBundleInvalid(
            f"model bundle {label} has unaccounted-for file(s): {', '.join(extra)}"
        )


def add_backbone_to_bundle(
    bundle_dir: Path | str, snapshot_dir: Path | str, *, model_id: str, revision: str
) -> None:
    """DEC-050 §3: copy an already-verified offline HF snapshot into
    `bundle_dir/backbone/` and record it in `manifest.json`.

    Applied AFTER `scripts/build_model_bundle.py build` has already written
    the manifest -- a separate, additive post-processing step (never part of
    `build()` itself), so a caller that never wants a carried backbone pays
    nothing. Refuses if `model_id`/`revision` disagree with the bundle's own
    `base_model` block (identity honesty, owner requirement item 1) or if
    `backbone/` already exists.
    """
    import shutil

    bundle_dir = Path(bundle_dir)
    snapshot_dir = Path(snapshot_dir)
    manifest = load_manifest(bundle_dir)
    base_model = manifest["base_model"]
    if model_id != base_model.get("model_id") or revision != base_model.get("revision"):
        raise ModelBundleInvalid(
            "add_backbone_to_bundle model_id/revision does not match bundle base_model"
        )
    backbone_dir = bundle_dir / BACKBONE_DIRNAME
    if backbone_dir.exists():
        raise ModelBundleInvalid(f"{backbone_dir} already exists -- refuse to overwrite")
    tokenizer_hash = manifest["identities"].get("tokenizer_artifact_set_hash")
    if tokenizer_hash:
        actual_tokenizer_hash = _tokenizer_artifact_set_hash(
            snapshot_dir, model_id=model_id, revision=revision
        )
        if not _sha_eq(actual_tokenizer_hash, tokenizer_hash):
            raise ModelBundleInvalid(
                "snapshot_dir tokenizer_artifact_set_hash does not match the bundle's own "
                "identities.tokenizer_artifact_set_hash -- refusing to carry a backbone that "
                "disagrees with the rest of the bundle's identity"
            )

    files: dict[str, str] = {}
    for path in sorted(snapshot_dir.rglob("*")):
        if not path.is_file():
            continue
        relative_name = str(path.relative_to(snapshot_dir))
        dest = backbone_dir / relative_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        files[relative_name] = _sha256_file(dest)

    manifest["identities"]["backbone"] = {
        "source_model_id": model_id,
        "source_revision": revision,
        "files": files,
    }
    _write_json_atomic(bundle_dir / MANIFEST_FILENAME, manifest)


def _read_step0_conversion(path: Path) -> dict[str, Any]:
    """Torch-free reading of a step-zero overlay's `conversion.json`: its own
    content hash and its weight checksum. Everything that needs the model
    (topology, Dense base fingerprint) is checked again when the runtime loads
    it (`load_step0_conversion`)."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ModelBundleInvalid(f"sparse model conversion cannot be read: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("kind") != "unflatten-moe-step0-overlay":
        raise ModelBundleInvalid("sparse model conversion is not a step-zero overlay document")
    payload = {key: value for key, value in doc.items() if key != "artifact_hash"}
    if domain_hash(_STEP0_CONVERSION_DOMAIN, payload) != doc.get("artifact_hash"):
        raise ModelBundleInvalid("sparse model conversion content hash does not match")
    weights = path.parent / str(doc.get("weights_file"))
    if not weights.is_file() or not _sha_eq(_sha256_file(weights), str(doc.get("weights_sha256"))):
        raise ModelBundleInvalid("sparse model conversion weights checksum does not match")
    return doc


def _require_same_dense_parent(doc: Mapping[str, Any], identities: Mapping[str, Any]) -> None:
    source = doc.get("source_identity")
    if not isinstance(source, Mapping) or not _sha_eq(
        str(source.get("checkpoint_sha256")), str(identities.get("source_checkpoint_sha256"))
    ):
        raise ModelBundleInvalid(
            "sparse model conversion was built from another Dense parent than this "
            "bundle's source checkpoint"
        )


def sparse_model_dir(bundle_dir: Path | str, manifest: Mapping[str, Any]) -> Path | None:
    """The verified bundle's sparse model directory, or None for a Dense bundle."""
    if manifest["identities"].get("sparse_model") is None:
        return None
    return Path(bundle_dir) / SPARSE_MODEL_DIRNAME


def _verify_sparse_model_dir(bundle_dir: Path, identities: Mapping[str, Any]) -> None:
    """Absent `identities.sparse_model` and no directory -> no-op (Dense bundle).
    Otherwise both must exist, every file must match its declared SHA-256, nothing
    else may sit there, and the overlay must belong to this bundle's Dense parent."""
    block = identities.get("sparse_model")
    sparse_dir = bundle_dir / SPARSE_MODEL_DIRNAME
    if block is None:
        if sparse_dir.exists():
            raise ModelBundleInvalid(
                f"model bundle has a {SPARSE_MODEL_DIRNAME}/ directory its manifest does not "
                "declare (identities.sparse_model)"
            )
        return
    required = (
        "source_checkpoint_sha256", "source_step", "source_run_id", "conversion_artifact_hash",
        "files",
    )
    if not isinstance(block, Mapping) or any(key not in block for key in required):
        raise ModelBundleInvalid("model bundle identities.sparse_model is malformed")
    if not sparse_dir.is_dir():
        raise ModelBundleInvalid(
            f"model bundle names identities.sparse_model but has no {SPARSE_MODEL_DIRNAME}/ "
            "directory"
        )
    files = block["files"]
    converted = {*_SPARSE_FILES[:2], Path(SPARSE_STATE_FILENAME).with_suffix(".safetensors").name}
    if not isinstance(files, Mapping) or set(files) not in (set(_SPARSE_FILES), converted):
        raise ModelBundleInvalid("model bundle identities.sparse_model.files is malformed")
    on_disk = {p.name for p in sparse_dir.iterdir()}
    extra = sorted(on_disk - set(files))
    if extra:
        raise ModelBundleInvalid(
            f"model bundle sparse_model has unaccounted-for file(s): {', '.join(extra)}"
        )
    for name, expected in files.items():
        path = sparse_dir / name
        if not path.is_file() or not _sha_eq(_sha256_file(path), str(expected)):
            raise ModelBundleInvalid(
                f"model bundle sparse_model file {name} is missing or its sha256 does not match"
            )
    doc = _read_step0_conversion(sparse_dir / SPARSE_CONVERSION_FILENAME)
    if doc["artifact_hash"] != block["conversion_artifact_hash"]:
        raise ModelBundleInvalid("model bundle sparse_model conversion_artifact_hash mismatch")
    _require_same_dense_parent(doc, identities)


def add_sparse_model_to_bundle(
    bundle_dir: Path | str,
    *,
    overlay_dir: Path | str,
    state_path: Path | str,
    source: Mapping[str, Any],
) -> None:
    """DEC-087 addendum K: carry a trained S6 sparse model in `sparse_model/`.

    `overlay_dir` is the step-zero overlay the S6 run grew its sparse arm from
    (`conversion.json` + `adapter.safetensors`); `state_path` is that arm's trained
    `state_dict` (written by `scripts/build_moe_bundle.py`); `source` names the S6
    checkpoint it came from (`checkpoint_sha256`, `step`, `run_id`). Applied after
    the Dense bundle is built, like `add_backbone_to_bundle`; refuses an overlay of
    another Dense parent and an existing `sparse_model/`."""
    import shutil

    bundle_dir = Path(bundle_dir)
    overlay_dir = Path(overlay_dir)
    sparse_dir = bundle_dir / SPARSE_MODEL_DIRNAME
    if sparse_dir.exists():
        raise ModelBundleInvalid(f"{sparse_dir} already exists -- refuse to overwrite")
    manifest = load_manifest(bundle_dir)
    doc = _read_step0_conversion(overlay_dir / SPARSE_CONVERSION_FILENAME)
    _require_same_dense_parent(doc, manifest["identities"])
    if (
        not isinstance(source.get("checkpoint_sha256"), str)
        or type(source.get("step")) is not int
        or not isinstance(source.get("run_id"), str)
    ):
        raise ModelBundleInvalid("sparse model source needs checkpoint_sha256, step and run_id")
    staging = bundle_dir / (SPARSE_MODEL_DIRNAME + ".tmp")
    staging.mkdir()
    for name in _SPARSE_FILES[:2]:
        shutil.copy2(overlay_dir / name, staging / name)
    shutil.copy2(Path(state_path), staging / SPARSE_STATE_FILENAME)
    files = {name: _sha256_file(staging / name) for name in _SPARSE_FILES}
    staging.rename(sparse_dir)
    manifest["identities"]["sparse_model"] = {
        "source_checkpoint_sha256": source["checkpoint_sha256"],
        "source_step": source["step"],
        "source_run_id": source["run_id"],
        "conversion_artifact_hash": doc["artifact_hash"],
        "files": files,
    }
    _write_json_atomic(bundle_dir / MANIFEST_FILENAME, manifest)


def visual_compressor_spec(
    bundle_dir: Path | str, manifest: Mapping[str, Any]
) -> tuple[Path, Mapping[str, Any]] | None:
    """(directory, block) of a verified bundle, or None for a bundle without a compressor."""
    block = manifest["identities"].get("visual_compressor")
    if block is None:
        return None
    return Path(bundle_dir) / VISUAL_COMPRESSOR_DIRNAME, block


def layout_expert_weights_path(bundle_dir: Path | str, manifest: Mapping[str, Any]) -> Path | None:
    """The layout expert weights file of a verified compressor bundle, else None."""
    if manifest["identities"].get("layout_expert") is None:
        return None
    return _part_path(Path(bundle_dir) / LAYOUT_EXPERT_DIRNAME / LAYOUT_EXPERT_FILENAME)


def require_bundle_compressor_loaded(identities: Mapping[str, Any], candidate: Any) -> None:
    """The bundle names a compressor if and only if the loaded runtime has one, with the same
    weights sha256. Shared by both loaders (`worker_cli._load_variant`, `NativeEngine.load`): a
    compressor dropped by one of them would otherwise decode every page as bypass, silently."""
    block = identities.get("visual_compressor")
    loaded = getattr(candidate, "visual_compressor_identity", None)
    if block is None:
        if loaded is not None:
            raise ModelBundleInvalid("the runtime has a visual compressor the bundle does not name")
        return
    if loaded is None:
        raise ModelBundleInvalid(
            "the bundle names a visual compressor but the loaded runtime has none"
        )
    if loaded.weights_sha256 != _bare_hex(block["weights_sha256"]):
        raise ModelBundleInvalid(
            "the loaded visual compressor is not the one the bundle names (weights sha256)"
        )


def _check_visual_compressor_block(block: Any) -> None:
    if not isinstance(block, Mapping) or set(block) != _VISUAL_COMPRESSOR_BLOCK_KEYS:
        raise ModelBundleInvalid(
            "model bundle identities.visual_compressor must carry exactly "
            f"{sorted(_VISUAL_COMPRESSOR_BLOCK_KEYS)}"
        )
    plan = block["merge_plan"]
    if not isinstance(plan, Mapping) or set(plan) != _VISUAL_COMPRESSOR_MERGE_PLAN_KEYS:
        raise ModelBundleInvalid(
            "model bundle visual_compressor.merge_plan must carry exactly "
            f"{sorted(_VISUAL_COMPRESSOR_MERGE_PLAN_KEYS)}"
        )
    if plan["no_region_map"] not in _VISUAL_COMPRESSOR_NO_REGION_MAP:
        raise ModelBundleInvalid(
            "model bundle visual_compressor.merge_plan.no_region_map must be one of "
            f"{list(_VISUAL_COMPRESSOR_NO_REGION_MAP)}"
        )
    if block["profile"] != _VISUAL_COMPRESSOR_PROFILE:
        raise ModelBundleInvalid(
            f"model bundle visual_compressor.profile is not {_VISUAL_COMPRESSOR_PROFILE!r}"
        )
    if block["layout_checkpoint_sha256"] != layout_expert.EXPECTED_WEIGHTS_SHA256:
        raise ModelBundleInvalid(
            "model bundle visual_compressor.layout_checkpoint_sha256 is not the layout "
            "expert's pinned checkpoint"
        )
    score = plan["min_score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise ModelBundleInvalid(
            "model bundle visual_compressor.merge_plan.min_score must be a number in [0, 1]"
        )
    labels = plan["protected_labels"]
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(x, str) and x in layout_expert.CLASS_IDS for x in labels)
    ):
        raise ModelBundleInvalid(
            "model bundle visual_compressor.merge_plan.protected_labels must be a non-empty "
            "list of layout expert classes"
        )
    margin = plan["margin_tokens"]
    if type(margin) is not int or margin < 0:
        raise ModelBundleInvalid(
            "model bundle visual_compressor.merge_plan.margin_tokens must be an integer >= 0"
        )


def _verify_visual_compressor_dir(bundle_dir: Path, identities: Mapping[str, Any]) -> None:
    """Absent block and no directory -> no-op. Otherwise the block is closed, the directory holds
    exactly the one weights file whose sha256 the block names, the block's parent is the sparse
    source checkpoint, and the bundle is a bf16 DeepStack MoE bundle (owner 21. 12.: nothing
    quantized ships unmeasured)."""
    block = identities.get("visual_compressor")
    directory = bundle_dir / VISUAL_COMPRESSOR_DIRNAME
    if block is None:
        if directory.exists():
            raise ModelBundleInvalid(
                f"model bundle has a {VISUAL_COMPRESSOR_DIRNAME}/ directory the manifest does not "
                "declare (identities.visual_compressor)"
            )
        return
    _check_visual_compressor_block(block)
    if not directory.is_dir():
        raise ModelBundleInvalid(
            f"model bundle names identities.visual_compressor but has no "
            f"{VISUAL_COMPRESSOR_DIRNAME}/ directory"
        )
    actual = _pinned_part_sha256(_only_weights_file(directory, VISUAL_COMPRESSOR_FILENAME))
    if not _sha_eq(actual, block["weights_sha256"]):
        raise ModelBundleInvalid(
            "model bundle visual_compressor weights sha256 does not match the block"
        )
    sparse = identities.get("sparse_model")
    if not isinstance(sparse, Mapping):
        raise ModelBundleInvalid("model bundle visual_compressor needs identities.sparse_model")
    if not _sha_eq(
        block["parent_paired_checkpoint_sha256"], sparse.get("source_checkpoint_sha256", "")
    ):
        raise ModelBundleInvalid(
            "model bundle visual_compressor belongs to another parent than "
            "identities.sparse_model.source_checkpoint_sha256"
        )
    if visual_feature_tap_from_identities(identities) == "pooler_output":
        raise ModelBundleInvalid("model bundle visual_compressor needs a DeepStack bundle")
    if "precision" in identities:  # absent = the bf16 sentinel, as precision_spec_hash_from_bundle
        precision = identities["precision"]
        spec_hash = precision.get("spec_hash") if isinstance(precision, Mapping) else None
        if spec_hash != bf16_spec().spec_hash:
            raise ModelBundleInvalid("model bundle visual_compressor needs a bf16 bundle")


def _verify_layout_expert_dir(bundle_dir: Path, identities: Mapping[str, Any]) -> None:
    """Owner 21. 12.: the layout expert is native with the compressor. A compressor bundle carries
    `layout_expert/` (exactly one weights file) and `identities.layout_expert.weights_sha256`; that
    sha256 equals the file, `layout_expert.EXPECTED_WEIGHTS_SHA256` and the compressor block's
    `layout_checkpoint_sha256`. Without a compressor block both the block and the directory are
    refused (see `LAYOUT_EXPERT_DIRNAME`). Runs after `_verify_visual_compressor_dir`."""
    compressor = identities.get("visual_compressor")
    block = identities.get("layout_expert")
    directory = bundle_dir / LAYOUT_EXPERT_DIRNAME
    if compressor is None:
        if block is not None or directory.exists():
            raise ModelBundleInvalid(
                "model bundle carries a layout expert without a visual compressor: refused "
                "for now (the expert is native only as part of the compressor bundle)"
            )
        return
    _check_layout_expert_block(block)
    if not directory.is_dir():
        raise ModelBundleInvalid(
            f"model bundle names identities.layout_expert but has no {LAYOUT_EXPERT_DIRNAME}/ "
            "directory"
        )
    weights = _only_weights_file(directory, LAYOUT_EXPERT_FILENAME)
    if not _sha_eq(_pinned_part_sha256(weights), block["weights_sha256"]):
        raise ModelBundleInvalid(
            "model bundle layout expert weights sha256 does not match the block"
        )
    # block == EXPECTED (`_check_layout_expert_block`) and compressor layout == EXPECTED
    # (`_check_visual_compressor_block`), so the expert is also the checkpoint the compressor
    # block names; a separate comparison would be unreachable.


def _check_layout_expert_block(block: Any) -> None:
    if not isinstance(block, Mapping) or set(block) != _LAYOUT_EXPERT_BLOCK_KEYS:
        raise ModelBundleInvalid(
            "model bundle with a visual compressor must carry identities.layout_expert with "
            f"exactly {sorted(_LAYOUT_EXPERT_BLOCK_KEYS)}"
        )
    if block["weights_sha256"] != layout_expert.EXPECTED_WEIGHTS_SHA256:
        raise ModelBundleInvalid(
            "model bundle layout_expert.weights_sha256 is not the layout expert's pinned checkpoint"
        )


def add_layout_expert_to_bundle(
    bundle_dir: Path | str, *, weights_path: Path | str, block: Mapping[str, Any]
) -> None:
    """Owner 21. 12.: carry the layout expert in `layout_expert/`, next to the compressor.

    Needs the compressor block already in the manifest (an expert-only bundle is refused); refuses
    an existing directory and weights whose sha256 differs from `block` or from the pinned
    checkpoint; stages through `.tmp`; writes the manifest atomically."""
    import shutil

    bundle_dir = Path(bundle_dir)
    directory = bundle_dir / LAYOUT_EXPERT_DIRNAME
    if directory.exists():
        raise ModelBundleInvalid(f"{directory} already exists -- refuse to overwrite")
    _check_layout_expert_block(block)
    manifest = load_manifest(bundle_dir)
    if manifest["identities"].get("visual_compressor") is None:
        raise ModelBundleInvalid("a layout expert is added only to a bundle with a compressor")
    if not _sha_eq(_sha256_file(Path(weights_path)), block["weights_sha256"]):
        raise ModelBundleInvalid("layout expert weights sha256 does not match the block")
    staging = bundle_dir / (LAYOUT_EXPERT_DIRNAME + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        shutil.copy2(Path(weights_path), staging / LAYOUT_EXPERT_FILENAME)
        if not _sha_eq(_sha256_file(staging / LAYOUT_EXPERT_FILENAME), block["weights_sha256"]):
            raise ModelBundleInvalid("layout expert copied weights sha256 does not match")
    except BaseException:
        shutil.rmtree(staging)
        raise
    staging.rename(directory)
    manifest["identities"]["layout_expert"] = json.loads(json.dumps(block))
    _write_json_atomic(bundle_dir / MANIFEST_FILENAME, manifest)


def add_visual_compressor_to_bundle(
    bundle_dir: Path | str, *, weights_path: Path | str, block: Mapping[str, Any]
) -> None:
    """DEC-095 addendum A: carry the VC-1 compressor in `visual_compressor/`.

    Refuses an existing directory and weights whose sha256 differs from `block`; copies through a
    `.tmp` staging directory; writes the manifest atomically and leaves every other manifest key
    as it was."""
    import shutil

    bundle_dir = Path(bundle_dir)
    directory = bundle_dir / VISUAL_COMPRESSOR_DIRNAME
    if directory.exists():
        raise ModelBundleInvalid(f"{directory} already exists -- refuse to overwrite")
    _check_visual_compressor_block(block)
    manifest = load_manifest(bundle_dir)
    if not _sha_eq(_sha256_file(Path(weights_path)), block["weights_sha256"]):
        raise ModelBundleInvalid("visual_compressor weights sha256 does not match the block")
    staging = bundle_dir / (VISUAL_COMPRESSOR_DIRNAME + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        shutil.copy2(Path(weights_path), staging / VISUAL_COMPRESSOR_FILENAME)
        if not _sha_eq(_sha256_file(staging / VISUAL_COMPRESSOR_FILENAME), block["weights_sha256"]):
            raise ModelBundleInvalid("visual_compressor copied weights sha256 does not match")
    except BaseException:
        shutil.rmtree(staging)
        raise
    staging.rename(directory)
    manifest["identities"]["visual_compressor"] = json.loads(json.dumps(block))
    _write_json_atomic(bundle_dir / MANIFEST_FILENAME, manifest)


def table_reader_weights_path(bundle_dir: Path | str, manifest: Mapping[str, Any]) -> Path | None:
    """The table reader weights file of a verified one-package bundle, else None."""
    if manifest["identities"].get("table_reader") is None:
        return None
    return _part_path(Path(bundle_dir) / TABLE_READER_DIRNAME / TABLE_READER_FILENAME)


def drafter_weights_path(bundle_dir: Path | str, manifest: Mapping[str, Any]) -> Path | None:
    """The drafter weights file of a verified bundle that carries one, else None."""
    if manifest["identities"].get("drafter") is None:
        return None
    return _part_path(Path(bundle_dir) / DRAFTER_DIRNAME / DRAFTER_FILENAME)


def _verify_drafter_dir(bundle_dir: Path, identities: Mapping[str, Any]) -> None:
    """Neither block nor directory -> no-op. Otherwise both, next to a table reader, with the
    one weights file the block names."""
    block = identities.get("drafter")
    directory = bundle_dir / DRAFTER_DIRNAME
    if block is None:
        if directory.exists():
            raise ModelBundleInvalid(
                f"model bundle has a {DRAFTER_DIRNAME}/ directory the manifest does not declare "
                "(identities.drafter)"
            )
        return
    if (
        not isinstance(block, Mapping)
        or set(block) != _DRAFTER_BLOCK_KEYS
        or block["profile"] != _DRAFTER_PROFILE
    ):
        raise ModelBundleInvalid(
            f"model bundle identities.drafter must carry exactly {sorted(_DRAFTER_BLOCK_KEYS)} "
            f"with profile {_DRAFTER_PROFILE!r}"
        )
    if identities.get("table_reader") is None:
        raise ModelBundleInvalid("model bundle identities.drafter needs identities.table_reader")
    if not directory.is_dir():
        raise ModelBundleInvalid(
            f"model bundle names identities.drafter but has no {DRAFTER_DIRNAME}/ directory"
        )
    weights = _only_weights_file(directory, DRAFTER_FILENAME)
    if not _sha_eq(_sha256_file(weights), block["weights_sha256"]):
        raise ModelBundleInvalid("model bundle drafter weights sha256 does not match the block")


def layout_expert_base_dir_next_to(expert_weights: Path) -> Path | None:
    """`<bundle>/layout_expert_base` of the bundle that holds `expert_weights`, if it exists.
    Only for a path of a verified bundle (`layout_expert_weights_path`): nothing is checked here."""
    directory = Path(expert_weights).parent.parent / LAYOUT_EXPERT_BASE_DIRNAME
    return directory if directory.is_dir() else None


def _check_table_reader_block(block: Any) -> None:
    if not isinstance(block, Mapping) or set(block) != _TABLE_READER_BLOCK_KEYS:
        raise ModelBundleInvalid(
            "model bundle identities.table_reader must carry exactly "
            f"{sorted(_TABLE_READER_BLOCK_KEYS)}"
        )
    if block["weights_sha256"] != table_reader.EXPECTED_WEIGHTS_SHA256:
        raise ModelBundleInvalid(
            "model bundle table_reader.weights_sha256 is not the table reader's pinned checkpoint"
        )


def check_layout_expert_base_snapshot(snapshot_dir: Path | str) -> None:
    """Refuse a base snapshot that is not exactly the pinned files of `BASE_REVISION`."""
    snapshot_dir = Path(snapshot_dir)
    pinned = layout_expert.BASE_FILES_SHA256
    present = {p.name for p in snapshot_dir.iterdir()}
    missing = sorted(set(pinned) - present)
    if missing:
        raise ModelBundleInvalid(f"layout expert base snapshot is missing {', '.join(missing)}")
    extra = sorted(present - set(pinned))
    if extra:
        raise ModelBundleInvalid(
            f"layout expert base snapshot has unexpected file(s): {', '.join(extra)}"
        )
    for name, expected in pinned.items():
        if not _sha_eq(_sha256_file(snapshot_dir / name), expected):
            raise ModelBundleInvalid(
                f"layout expert base snapshot file {name} is not the pinned file (sha256)"
            )


def _require_compressor_and_no_dir(bundle_dir: Path, dirname: str) -> dict[str, Any]:
    directory = bundle_dir / dirname
    if directory.exists():
        raise ModelBundleInvalid(f"{directory} already exists -- refuse to overwrite")
    manifest = load_manifest(bundle_dir)
    if manifest["identities"].get("visual_compressor") is None:
        raise ModelBundleInvalid(f"{dirname}/ is added only to a bundle with a compressor")
    return manifest


def add_table_reader_to_bundle(
    bundle_dir: Path | str, *, weights_path: Path | str, block: Mapping[str, Any]
) -> None:
    """Carry the table reader weights in `table_reader/`; same rules as
    `add_layout_expert_to_bundle`."""
    import shutil

    bundle_dir = Path(bundle_dir)
    manifest = _require_compressor_and_no_dir(bundle_dir, TABLE_READER_DIRNAME)
    _check_table_reader_block(block)
    if not _sha_eq(_sha256_file(Path(weights_path)), block["weights_sha256"]):
        raise ModelBundleInvalid("table reader weights sha256 does not match the block")
    staging = bundle_dir / (TABLE_READER_DIRNAME + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        shutil.copy2(Path(weights_path), staging / TABLE_READER_FILENAME)
        if not _sha_eq(_sha256_file(staging / TABLE_READER_FILENAME), block["weights_sha256"]):
            raise ModelBundleInvalid("table reader copied weights sha256 does not match")
    except BaseException:
        shutil.rmtree(staging)
        raise
    staging.rename(bundle_dir / TABLE_READER_DIRNAME)
    manifest["identities"]["table_reader"] = json.loads(json.dumps(block))
    _write_json_atomic(bundle_dir / MANIFEST_FILENAME, manifest)


def protect_labels_in_bundle(bundle_dir: Path | str, labels: Sequence[str]) -> None:
    """Add layout classes whose visual tokens the bundle's compressor leaves unmerged. Only
    `merge_plan.protected_labels` moves; the compressor's weights stay the same."""
    bundle_dir = Path(bundle_dir)
    manifest = load_manifest(bundle_dir)
    block = manifest["identities"]["visual_compressor"]
    current = block["merge_plan"]["protected_labels"]
    current.extend(label for label in labels if label not in current)
    _check_visual_compressor_block(block)
    _write_json_atomic(bundle_dir / MANIFEST_FILENAME, manifest)


def add_layout_expert_base_to_bundle(
    bundle_dir: Path | str,
    *,
    snapshot_dir: Path | str,
    licence_text: str,
    notice_text: str,
) -> None:
    """Carry the pinned base snapshot plus `LICENSE` and `NOTICE` in `layout_expert_base/`."""
    import shutil

    bundle_dir = Path(bundle_dir)
    snapshot_dir = Path(snapshot_dir)
    manifest = _require_compressor_and_no_dir(bundle_dir, LAYOUT_EXPERT_BASE_DIRNAME)
    check_layout_expert_base_snapshot(snapshot_dir)
    staging = bundle_dir / (LAYOUT_EXPERT_BASE_DIRNAME + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    try:
        files = dict(layout_expert.BASE_FILES_SHA256)
        for name, expected in files.items():
            shutil.copy2(snapshot_dir / name, staging / name)
            if not _sha_eq(_sha256_file(staging / name), expected):
                raise ModelBundleInvalid(f"layout expert base copied file {name} does not match")
        for name, text in zip(
            LAYOUT_EXPERT_BASE_LICENCE_FILES, (licence_text, notice_text), strict=True
        ):
            (staging / name).write_text(text, encoding="utf-8")
            files[name] = _bare_hex(_sha256_file(staging / name))
    except BaseException:
        shutil.rmtree(staging)
        raise
    staging.rename(bundle_dir / LAYOUT_EXPERT_BASE_DIRNAME)
    manifest["identities"]["layout_expert_base"] = {
        "source_repo": layout_expert.BASE_REPO,
        "source_revision": layout_expert.BASE_REVISION,
        "files": files,
    }
    _write_json_atomic(bundle_dir / MANIFEST_FILENAME, manifest)


def _verify_one_package_dirs(bundle_dir: Path, identities: Mapping[str, Any]) -> None:
    """P1/P2. Neither block nor directory -> no-op. Otherwise both blocks and both directories,
    only next to a visual compressor, each directory holding exactly the pinned content."""
    parts = (
        ("table_reader", TABLE_READER_DIRNAME),
        ("layout_expert_base", LAYOUT_EXPERT_BASE_DIRNAME),
    )
    for key, dirname in parts:
        if identities.get(key) is None and (bundle_dir / dirname).exists():
            raise ModelBundleInvalid(
                f"model bundle has a {dirname}/ directory the manifest does not declare "
                f"(identities.{key})"
            )
    absent = [key for key, _ in parts if identities.get(key) is None]
    if len(absent) == len(parts):
        return
    if absent:
        raise ModelBundleInvalid(
            f"model bundle must carry both table_reader and layout_expert_base or neither: "
            f"identities.{absent[0]} is missing"
        )
    if identities.get("visual_compressor") is None:
        raise ModelBundleInvalid(
            "model bundle identities.table_reader and layout_expert_base need "
            "identities.visual_compressor"
        )
    for _, dirname in parts:
        if not (bundle_dir / dirname).is_dir():
            raise ModelBundleInvalid(f"model bundle has no {dirname}/ directory")

    reader = identities["table_reader"]
    _check_table_reader_block(reader)
    reader_dir = bundle_dir / TABLE_READER_DIRNAME
    weights = _only_weights_file(reader_dir, TABLE_READER_FILENAME)
    if not _sha_eq(_pinned_part_sha256(weights), reader["weights_sha256"]):
        raise ModelBundleInvalid("model bundle table reader weights sha256 does not match")

    base = identities["layout_expert_base"]
    if not isinstance(base, Mapping) or set(base) != _LAYOUT_EXPERT_BASE_BLOCK_KEYS:
        raise ModelBundleInvalid(
            "model bundle identities.layout_expert_base must carry exactly "
            f"{sorted(_LAYOUT_EXPERT_BASE_BLOCK_KEYS)}"
        )
    if base["source_repo"] != layout_expert.BASE_REPO:
        raise ModelBundleInvalid(
            "model bundle layout_expert_base.source_repo is not the pinned one"
        )
    if base["source_revision"] != layout_expert.BASE_REVISION:
        raise ModelBundleInvalid(
            "model bundle layout_expert_base.source_revision is not the pinned one"
        )
    files = base["files"]
    if not isinstance(files, Mapping) or not files:
        raise ModelBundleInvalid("model bundle layout_expert_base.files must be a non-empty object")
    _verify_listed_dir(
        bundle_dir / LAYOUT_EXPERT_BASE_DIRNAME, files, label=LAYOUT_EXPERT_BASE_DIRNAME
    )
    pinned = layout_expert.BASE_FILES_SHA256
    expected_names = set(pinned) | set(LAYOUT_EXPERT_BASE_LICENCE_FILES)
    if set(files) != expected_names:
        raise ModelBundleInvalid(
            "model bundle layout_expert_base.files must name exactly "
            f"{sorted(expected_names)}, differs in {sorted(set(files) ^ expected_names)}"
        )
    for name, expected in pinned.items():
        if files[name] != expected:
            raise ModelBundleInvalid(
                f"model bundle layout_expert_base file {name} is not the pinned file (sha256)"
            )


def _write_json_atomic(path: Path, doc: dict[str, Any]) -> None:
    import json as _json
    import os as _os

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(_json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    _os.replace(tmp, path)


def verify_bundle(
    bundle_dir: Path | str,
    *,
    expected_manifest_sha256: str | None = None,
    expected_precision_spec_hash: str | None = None,
    hf_cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Full torch-free verification of a model bundle directory (design D7).

    Refuses (raises `ModelBundleInvalid`) on:
    - a manifest SHA-256 that does not match `expected_manifest_sha256`
      (`UNFLATTEN_MODEL_BUNDLE_SHA256`, the D7 self-reference pin);
    - any file named in `manifest["files"]` whose actual SHA-256/size does
      not match, or that is missing, or any file present that is not named;
    - an ancestry sidecar that does not verify against the checkpoint's own
      bytes on disk, or whose identity disagrees with the manifest's own
      `identities` (see module docstring for what this can and cannot see
      without torch);
    - loop-guard v2 caps whose SHA-256 disagrees with
      `identities.loop_guard_v2_caps_sha256`, or whose `source.
      target_identity` does not bind `identities.eval_cache_identity`
      (design D5/G4);
    - a missing Qwen pinned-hashes record, a base-weights pin that disagrees
      with the manifest's own `base_model`, or any missing/mutated declared
      Qwen weight or processor asset in the offline HF snapshot;
    - (when `expected_precision_spec_hash` is given) a bundle whose
      `identities.precision.spec_hash` (bf16 sentinel when the field is
      absent, see `precision_spec_hash_from_bundle`) does not match --
      the mechanism that refuses loading a quantized bundle as bf16 or a
      bf16 bundle as a specific quantized variant.

    Returns the verified manifest.
    """
    bundle_dir = Path(bundle_dir)
    manifest = load_manifest(bundle_dir)

    if expected_precision_spec_hash is not None:
        actual_precision_hash = precision_spec_hash_from_bundle(bundle_dir)
        if actual_precision_hash != expected_precision_spec_hash:
            raise ModelBundleInvalid(
                f"model bundle precision spec_hash {actual_precision_hash!r} != expected "
                f"{expected_precision_spec_hash!r} -- refusing to load a bundle built at a "
                "different precision than requested"
            )

    actual_manifest_sha256 = manifest_sha256(bundle_dir)
    if expected_manifest_sha256 is not None and not _sha_eq(
        actual_manifest_sha256, expected_manifest_sha256
    ):
        raise ModelBundleInvalid(
            f"model bundle manifest sha256 {actual_manifest_sha256!r} != pinned "
            f"{expected_manifest_sha256!r} (UNFLATTEN_MODEL_BUNDLE_SHA256)"
        )

    checkpoint = checkpoint_path(bundle_dir).name  # refuses both formats
    names = {CHECKPOINT_FILENAME: checkpoint, ANCESTRY_FILENAME: checkpoint + ca.SIDECAR_SUFFIX}
    required = {names.get(name, name) for name in REQUIRED_FILES}
    missing_required = sorted(required - set(manifest["files"]))
    if missing_required:
        raise ModelBundleInvalid(
            f"model bundle manifest is missing required file(s): {', '.join(missing_required)}"
        )
    _verify_file_set(bundle_dir, manifest["files"])
    _verify_ancestry(bundle_dir, manifest["identities"])
    _verify_caps(bundle_dir, manifest["identities"])
    _verify_decode_policy(bundle_dir, manifest["identities"])
    base_model = dict(manifest["base_model"])
    base_model["tokenizer_artifact_set_hash"] = manifest["identities"].get(
        "tokenizer_artifact_set_hash"
    )
    # DEC-050 §3: a bundle that carries its own `backbone/` copy is fully
    # self-contained and must not require an offline HF cache snapshot --
    # `_verify_backbone_dir` below is then the sole base-weight identity
    # check. Absent `identities.backbone`, behaviour is unchanged.
    if manifest["identities"].get("backbone") is None:
        _verify_base_model_pin(bundle_dir, base_model, hf_cache_dir=hf_cache_dir)
    _verify_backbone_dir(bundle_dir, manifest["identities"], manifest["base_model"])
    _verify_sparse_model_dir(bundle_dir, manifest["identities"])
    _verify_visual_compressor_dir(bundle_dir, manifest["identities"])
    _verify_layout_expert_dir(bundle_dir, manifest["identities"])
    _verify_one_package_dirs(bundle_dir, manifest["identities"])
    _verify_drafter_dir(bundle_dir, manifest["identities"])

    return manifest
