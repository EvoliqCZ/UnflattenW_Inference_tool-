"""Pinned release/store raster source for builder-chain recovery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from unflatten.model.record_identity import domain_hash
from unflatten.model.release_root_domain import RELEASE_ROOT_DOMAIN
from unflatten.eval.builder_chain import run
from unflatten.eval.builder_chain.raster_source import PageRasterRefused, PinnedRasterSource
from unflatten.eval import sealed_pages as sealed


def _release(
    tmp_path: Path, *, name: str, data: bytes, extra_rows: tuple[dict, ...] = ()
) -> tuple[Path, Path, Path, str]:
    release, store = tmp_path / name, tmp_path / "store"
    digest = hashlib.sha256(data).hexdigest()
    object_path = store / "objects" / digest
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(data)
    ref = {
        "ref": f"objects/{digest}",
        "sha256": f"sha256:{digest}",
        "size_bytes": len(data),
        "mime_type": "image/png",
    }
    rows = [{"document_bundle_id": "bundle", "artifacts": {"pages": [ref]}}, *extra_rows]
    index = b"\n".join(json.dumps(row).encode() for row in rows)
    index_path = release / "artifacts" / "index.jsonl"
    index_path.parent.mkdir(parents=True)
    index_path.write_bytes(index + b"\n")
    projection = {
        "release_schema_version": "0.2.0",
        "artifact_index": {
            "ref": "artifacts/index.jsonl",
            "sha256": f"sha256:{hashlib.sha256(index_path.read_bytes()).hexdigest()}",
            "size_bytes": index_path.stat().st_size,
            "mime_type": "application/x-ndjson",
        },
    }
    release.mkdir(exist_ok=True)
    release_root_hash = domain_hash(RELEASE_ROOT_DOMAIN, projection)
    (release / "release-manifest.json").write_text(
        json.dumps({**projection, "release_root_hash": release_root_hash})
    )
    return release, store, object_path, release_root_hash


def _source(tmp_path: Path) -> tuple[PinnedRasterSource, Path]:
    release, store, object_path, release_root_hash = _release(
        tmp_path, name="release", data=b"pinned raster bytes"
    )
    return (
        PinnedRasterSource(
            release, store, expected_release_root_hash=release_root_hash
        ),
        object_path,
    )


def test_source_reads_only_the_release_pinned_bundle_page_and_object(tmp_path: Path) -> None:
    source, _ = _source(tmp_path)
    assert source.read("bundle", 0) == b"pinned raster bytes"
    with pytest.raises(PageRasterRefused, match="no pinned raster"):
        source.read("foreign", 0)
    with pytest.raises(PageRasterRefused, match="no pinned raster"):
        source.read("bundle", 1)


def test_source_refuses_a_content_address_or_size_mismatch_at_read_time(tmp_path: Path) -> None:
    source, object_path = _source(tmp_path)
    object_path.write_bytes(b"tampered")
    with pytest.raises(PageRasterRefused, match="OBJECT_HASH_MISMATCH"):
        source.read("bundle", 0)


def test_source_refuses_a_valid_substitute_release_with_the_same_bundle_id(tmp_path: Path) -> None:
    decoded_release, store, _object, decoded_root_hash = _release(
        tmp_path, name="decoded-release", data=b"decoded raster"
    )
    substituted_release, _, _, _ = _release(
        tmp_path, name="substituted-release", data=b"different valid raster"
    )

    source = PinnedRasterSource(
        decoded_release, store, expected_release_root_hash=decoded_root_hash
    )
    assert source.read("bundle", 0) == b"decoded raster"
    with pytest.raises(PageRasterRefused, match="decoded input provenance"):
        PinnedRasterSource(
            substituted_release, store, expected_release_root_hash=decoded_root_hash
        )


def test_model_arm_rechecks_decoded_provenance_at_the_builder_boundary(tmp_path: Path) -> None:
    release, store, _object, release_root_hash = _release(
        tmp_path, name="release", data=b"pinned raster bytes"
    )
    source = PinnedRasterSource(
        release, store, expected_release_root_hash=release_root_hash
    )
    artefact = sealed.SealedCohortArtefact(
        role="test",
        arm="trained",
        eval_cache_identity={"dataset_release_root_hash": "sha256:" + "0" * 64},
        cohort_manifest_sha256="sha256:" + "1" * 64,
        accounting=sealed.CohortAccounting(0, 0, 0, 0, 0, 0, 0, 0),
        pages=(),
    )
    with pytest.raises(PageRasterRefused, match="decoded input provenance"):
        run.run_model_arm(artefact, vocabulary=None, tokenizer=None, raster_source=source)


def test_source_tolerates_an_unrendered_bundle_until_it_is_read(tmp_path: Path) -> None:
    """release-v14-r6 has 5 index rows with `"artifacts": []` (never rendered).
    The source refused the WHOLE release for them, so no page could be read;
    it now refuses only a read of such a bundle."""
    release, store, _obj, root = _release(
        tmp_path, name="release", data=b"pinned raster bytes",
        extra_rows=({"document_bundle_id": "unrendered", "artifacts": []},),
    )
    source = PinnedRasterSource(release, store, expected_release_root_hash=root)
    assert source.read("bundle", 0) == b"pinned raster bytes"
    with pytest.raises(PageRasterRefused, match="unrendered.*no page list"):
        source.read("unrendered", 0)
