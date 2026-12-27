from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from unflatten.model.record_identity import domain_hash
from unflatten.model.release_root_domain import RELEASE_ROOT_DOMAIN


class SampleSelectionError(ValueError):
    """The requested split/task selection cannot be satisfied."""


def _release_manifest(release_dir: Path) -> dict[str, Any]:
    """The release manifest, with its own identity re-verified."""
    manifest_path = release_dir / "release-manifest.json"
    if not manifest_path.is_file():
        raise SampleSelectionError(
            f"release {release_dir} has no release-manifest.json; nothing it "
            "contains can be verified against a release identity"
        )
    manifest = json.loads(manifest_path.read_bytes())
    projection = {k: v for k, v in manifest.items() if k != "release_root_hash"}
    if domain_hash(RELEASE_ROOT_DOMAIN, projection) != manifest.get(
        "release_root_hash"
    ):
        raise SampleSelectionError(
            f"release {release_dir}: release_root_hash does not recompute "
            "from the manifest projection"
        )
    return manifest


def _pinned_rows_entry(
    release_dir: Path, entry: Any, *, key_label: str
) -> list[dict[str, Any]]:
    """Rows of one JSONL artifact ref, hash-verified against `entry`.

    `key_label` names the entry for error messages only — the caller may
    pass a single manifest key (``"gate_report"``) or a split-manifest
    entry's own ``split_name`` (§4.3: `_pinned_rows` calls this once per
    manifest key; `m2c.load_prior_assignment` calls it once per entry of
    the `split_manifests` LIST plus `partial_manifest`)."""
    if not isinstance(entry, dict):
        raise SampleSelectionError(
            f"release {release_dir}: the manifest records no {key_label}, so "
            "what may train is outside the release identity"
        )
    path = release_dir / entry["ref"]
    if not path.is_file():
        raise SampleSelectionError(f"release {key_label} {entry['ref']} is missing")
    data = path.read_bytes()
    digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
    if digest != entry.get("sha256") or len(data) != entry.get("size_bytes"):
        raise SampleSelectionError(
            f"release {key_label} {entry['ref']} does not match the manifest ref "
            f"({digest} / {len(data)} bytes)"
        )
    if key_label == "gate_report":
        sidecar = release_dir / "quality" / "gate-report.sha256"
        if not sidecar.is_file() or sidecar.read_text().strip() != digest:
            raise SampleSelectionError(
                "release gate-report.sha256 does not pin the gate report bytes"
            )
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def _pinned_rows(
    release_dir: Path, manifest: dict[str, Any], key: str
) -> list[dict[str, Any]]:
    """Rows of a JSONL artifact the manifest pins, hash-verified."""
    return _pinned_rows_entry(release_dir, manifest.get(key), key_label=key)


def _verify_ref(store_dir: Path, ref: Any, what: str) -> dict[str, Any]:
    """Check one ArtifactRef against the content-addressed store."""
    if not isinstance(ref, dict):
        raise SampleSelectionError(f"{what}: artifact ref is not an object")
    declared, path = ref.get("sha256"), ref.get("ref")
    if not isinstance(declared, str) or not declared.startswith("sha256:"):
        raise SampleSelectionError(f"{what}: artifact ref declares no sha256")
    if path != f"objects/{declared[len('sha256:'):]}":
        raise SampleSelectionError(
            f"{what}: ref {path!r} is not the content address of {declared}"
        )
    resolved = store_dir / path
    if not resolved.is_file():
        raise SampleSelectionError(f"{what}: object {path!r} is missing")
    size = resolved.stat().st_size
    if size != ref.get("size_bytes"):
        raise SampleSelectionError(
            f"{what}: object {path!r} has size {size}, declared "
            f"{ref.get('size_bytes')!r}"
        )
    return ref
