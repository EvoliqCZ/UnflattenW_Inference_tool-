from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema.protocols
import jsonschema.validators

from unflatten.model.hashing import domain_hash, make_id


_SCHEMA_DIR = Path(__file__).parent / "schemas"

#: `ancestry_hash = domain_hash(_ANCESTRY_DOMAIN, ancestry_projection(doc))`.
#: Owned here: no other module computes an `ancestry_hash`.
_ANCESTRY_DOMAIN = "rfc005.checkpoint-ancestry/v1"

#: `checkpoint_id = make_id(CHECKPOINT_ID_PREFIX, _CHECKPOINT_ID_DOMAIN,
#: {ancestry_hash, checkpoint_sha256})`.
_CHECKPOINT_ID_DOMAIN = "rfc005.checkpoint-id/v1"

CHECKPOINT_ID_PREFIX = "ckpt"


#: Sidecar file naming: `<checkpoint_path><SIDECAR_SUFFIX>`.
SIDECAR_SUFFIX = ".ancestry.json"

_CHUNK_BYTES = 1024 * 1024


class CheckpointAncestryInvalid(Exception):
    """Raised on any refusal in this module: a malformed document, a
    mutated hash, a disagreeing derived status, or a mismatched binding.
    Never raised for a merely surprising-but-consistent document."""


@cache
def _validator() -> jsonschema.protocols.Validator:
    with open(_SCHEMA_DIR / "checkpoint_ancestry.schema.json", encoding="utf-8") as f:
        schema = json.load(f)
    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)
    return validator_cls(schema)


def _validate_schema(doc: dict[str, Any], *, what: str) -> None:
    errors = sorted(_validator().iter_errors(doc), key=lambda e: list(e.absolute_path))
    if errors:
        first = errors[0]
        pointer = "/" + "/".join(str(p) for p in first.absolute_path)
        raise CheckpointAncestryInvalid(f"{what} invalid at {pointer or '/'}: {first.message}")


def sidecar_path(checkpoint_path: Path) -> Path:
    """`<checkpoint_path>.ancestry.json` -- the sidecar this checkpoint carries."""
    return Path(str(checkpoint_path) + SIDECAR_SUFFIX)


def ancestry_projection(doc: dict[str, Any]) -> dict[str, Any]:
    """The payload `ancestry_hash` is computed over (design decision 4):
    `doc` with its own `ancestry_hash` removed, and -- when `checkpoint` is
    an object -- with `checkpoint.checkpoint_sha256` and
    `checkpoint.checkpoint_id` also removed, so a `.pt` can carry the
    sidecar's hash before its own bytes (and therefore its sha256) exist.

    Refuses (rather than silently projecting a differently-shaped document)
    when `doc` has no `ancestry_hash` key at all: every caller must
    explicitly carry the self-hash slot, even as `None`, before hashing.
    """
    if "ancestry_hash" not in doc:
        raise CheckpointAncestryInvalid(
            "doc has no 'ancestry_hash' key -- the self-hash slot must be "
            "present (even as None) before it can be projected away"
        )
    projection = {k: v for k, v in doc.items() if k != "ancestry_hash"}
    checkpoint = projection.get("checkpoint")
    if isinstance(checkpoint, dict):
        projection["checkpoint"] = {
            k: v for k, v in checkpoint.items() if k not in ("checkpoint_sha256", "checkpoint_id")
        }
    return projection


def compute_ancestry_hash(doc: dict[str, Any]) -> str:
    """`ancestry_hash` for `doc` (design decision 3)."""
    return domain_hash(_ANCESTRY_DOMAIN, ancestry_projection(doc))


def compute_checkpoint_id(ancestry_hash: str, checkpoint_sha256: str) -> str:
    """`checkpoint_id` binding one checkpoint's bytes to the ancestry that
    authorized it (design decision 3)."""
    return make_id(
        CHECKPOINT_ID_PREFIX,
        _CHECKPOINT_ID_DOMAIN,
        {"ancestry_hash": ancestry_hash, "checkpoint_sha256": checkpoint_sha256},
    )


def file_sha256(path: Path) -> str:
    """`sha256:<64 lowercase hex>` of `path`'s bytes, read in fixed-size
    chunks so this never loads a multi-gigabyte checkpoint whole."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def derive_rights_status(doc: dict[str, Any]) -> str:
    """`approved` iff `base_model_decision` is non-null AND at least one
    `dataset_exposures` entry exists AND every `dataset_exposures[i].decision`
    is non-null; else `unresolved` (design decision 2). An empty
    `dataset_exposures` is never treated as vacuously satisfying the "every
    decision is non-null" clause. Never returns `prohibited` -- v1 has no
    refusal path that produces it; the schema keeps the value in its closed
    enum for a future one."""
    if doc.get("base_model_decision") is None:
        return "unresolved"
    exposures = doc.get("dataset_exposures", [])
    if not exposures:
        return "unresolved"
    if any(exposure.get("decision") is None for exposure in exposures):
        return "unresolved"
    return "approved"


def derive_privacy_status(doc: dict[str, Any]) -> str:
    """`approved` iff at least one `dataset_exposures` entry exists AND
    every `dataset_exposures[i].decision` is non-null; else `unresolved`
    (design decision 2). An empty `dataset_exposures` is never treated as
    vacuously satisfying the "every decision is non-null" clause."""
    exposures = doc.get("dataset_exposures", [])
    if not exposures:
        return "unresolved"
    if any(exposure.get("decision") is None for exposure in exposures):
        return "unresolved"
    return "approved"


def derive_distribution_allowed(doc: dict[str, Any]) -> bool:
    """DEC-011: true iff `distribution_decision` is non-null AND both
    :func:`derive_rights_status` and :func:`derive_privacy_status` derive
    `approved`. Never a declared boolean -- callers pass
    `distribution_decision`, never `distribution_allowed` itself."""
    if doc.get("distribution_decision") is None:
        return False
    return derive_rights_status(doc) == "approved" and derive_privacy_status(doc) == "approved"


def verify_sidecar(
    checkpoint_path: Path,
    *,
    expect_base_ancestry_hash: str,
    expect_s1_run_manifest_hash: str | None,
    embedded_ancestry_hash: str,
) -> dict[str, Any]:
    """Verify a checkpoint's sidecar against the checkpoint file on disk
    and the caller's expectations, in this order: schema, kind, self-hash,
    derived statuses (including `distribution_allowed`), `checkpoint_sha256`
    against the real file bytes, the embedded (in-file) `ancestry_hash`
    against the sidecar's own, `s1_run_manifest_hash` against expectation,
    `base_ancestry_hash` against expectation, and finally `checkpoint_id`
    recomputed from the (now verified) ancestry hash and file sha256.

    Returns the verified sidecar document on success.
    """
    path = sidecar_path(checkpoint_path)
    try:
        doc = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise CheckpointAncestryInvalid(
            f"checkpoint ancestry sidecar {path} could not be read: {exc}"
        ) from exc

    _validate_schema(doc, what="checkpoint ancestry sidecar document")

    if doc["document_kind"] != "checkpoint":
        raise CheckpointAncestryInvalid(
            f"expected document_kind 'checkpoint', got {doc['document_kind']!r}"
        )

    expected_self_hash = compute_ancestry_hash(doc)
    if doc["ancestry_hash"] != expected_self_hash:
        raise CheckpointAncestryInvalid(
            "ancestry_hash does not match its own payload -- the sidecar was mutated after writing"
        )

    if derive_rights_status(doc) != doc["checkpoint_rights_status"]:
        raise CheckpointAncestryInvalid(
            "checkpoint_rights_status does not match its derivation from "
            "base_model_decision and dataset_exposures"
        )
    if derive_privacy_status(doc) != doc["checkpoint_privacy_status"]:
        raise CheckpointAncestryInvalid(
            "checkpoint_privacy_status does not match its derivation from dataset_exposures"
        )
    if derive_distribution_allowed(doc) != doc["distribution_allowed"]:
        raise CheckpointAncestryInvalid(
            "distribution_allowed does not match its derivation from "
            "distribution_decision, rights and privacy"
        )

    checkpoint = doc["checkpoint"]
    actual_checkpoint_sha256 = file_sha256(checkpoint_path)
    if checkpoint["checkpoint_sha256"] != actual_checkpoint_sha256:
        raise CheckpointAncestryInvalid(
            f"sidecar checkpoint_sha256 {checkpoint['checkpoint_sha256']!r} != actual "
            f"checkpoint file sha256 {actual_checkpoint_sha256!r} -- the checkpoint "
            "bytes were tampered with after the sidecar was frozen"
        )

    if embedded_ancestry_hash != doc["ancestry_hash"]:
        raise CheckpointAncestryInvalid(
            "ancestry_hash embedded in the checkpoint file does not match "
            "the sidecar's ancestry_hash -- the two were written from "
            "different documents"
        )

    if checkpoint["s1_run_manifest_hash"] != expect_s1_run_manifest_hash:
        raise CheckpointAncestryInvalid(
            f"sidecar s1_run_manifest_hash {checkpoint['s1_run_manifest_hash']!r} != "
            f"expected {expect_s1_run_manifest_hash!r}"
        )

    if checkpoint["base_ancestry_hash"] != expect_base_ancestry_hash:
        raise CheckpointAncestryInvalid(
            f"sidecar base_ancestry_hash {checkpoint['base_ancestry_hash']!r} != "
            f"expected {expect_base_ancestry_hash!r}"
        )

    expected_checkpoint_id = compute_checkpoint_id(
        doc["ancestry_hash"], checkpoint["checkpoint_sha256"]
    )
    if checkpoint["checkpoint_id"] != expected_checkpoint_id:
        raise CheckpointAncestryInvalid(
            f"sidecar checkpoint_id {checkpoint['checkpoint_id']!r} != recomputed "
            f"{expected_checkpoint_id!r}"
        )

    return doc
