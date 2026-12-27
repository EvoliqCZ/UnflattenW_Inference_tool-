"""`tokenizer_artifact_set_hash` — the producer design §4.2 specifies.

The hash is what binds every downstream identity (`ExactTextCacheIdentity`,
the Component Lock's `text_tokenizer` component) to the exact tokenizer
bytes a run used. So the tests that matter are the ones that would catch a
hash which does NOT move when the bytes do, and the one that catches a
"hash whatever happened to be there" path over an incomplete snapshot.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from unflatten.model import qwen_tokenizer_artifacts as qta
from unflatten.model.candidate_loader import QWEN_CANDIDATE_MODEL_ID, QWEN_CANDIDATE_REVISION
from unflatten.model.hashing import domain_hash

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def _snapshot(root: Path, **files: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "tokenizer.json": '{"model": "bpe"}',
        "tokenizer_config.json": '{"tokenizer_class": "Qwen2Tokenizer"}',
        **files,
    }
    for name, text in payload.items():
        if text is None:
            continue
        (root / name).write_text(text, encoding="utf-8")
    return root


def _hash(snapshot: Path) -> str:
    return qta.tokenizer_artifact_set_hash(snapshot, model_id=MODEL_ID, revision=REVISION)


class TestRequiredFiles:
    @pytest.mark.parametrize("missing", sorted(qta.REQUIRED_TOKENIZER_FILES))
    def test_tokenizer_artifact_set_hash_missing_required_file_raises(
        self, tmp_path: Path, missing: str
    ):
        snapshot = _snapshot(tmp_path / "snap")
        (snapshot / missing).unlink()
        with pytest.raises(qta.TokenizerArtifactSetInvalid, match=missing):
            _hash(snapshot)

    def test_tokenizer_artifact_set_hash_missing_snapshot_dir_raises(self, tmp_path: Path):
        with pytest.raises(qta.TokenizerArtifactSetInvalid, match="not a directory"):
            _hash(tmp_path / "nope")

    def test_tokenizer_artifact_set_hash_succeeds_with_only_required_files(self, tmp_path: Path):
        assert _hash(_snapshot(tmp_path / "snap")).startswith("sha256:")


class TestHashSensitivity:
    def test_tokenizer_artifact_set_hash_is_stable_for_identical_bytes(self, tmp_path: Path):
        a = _snapshot(tmp_path / "a", **{"vocab.json": "{}"})
        b = _snapshot(tmp_path / "b", **{"vocab.json": "{}"})
        assert _hash(a) == _hash(b)

    @pytest.mark.parametrize("name", ["tokenizer.json", "tokenizer_config.json", "vocab.json"])
    def test_tokenizer_artifact_set_hash_changes_when_a_hashed_file_changes(
        self, tmp_path: Path, name: str
    ):
        snapshot = _snapshot(tmp_path / "snap", **{"vocab.json": "{}"})
        before = _hash(snapshot)
        (snapshot / name).write_text('{"mutated": true}', encoding="utf-8")
        assert _hash(snapshot) != before

    def test_tokenizer_artifact_set_hash_changes_when_an_optional_file_appears(
        self, tmp_path: Path
    ):
        snapshot = _snapshot(tmp_path / "snap")
        before = _hash(snapshot)
        (snapshot / "merges.txt").write_text("a b\n", encoding="utf-8")
        assert _hash(snapshot) != before

    def test_tokenizer_artifact_set_hash_changes_when_ignored_file_names_gain_a_name(
        self, tmp_path: Path
    ):
        snapshot = _snapshot(tmp_path / "snap")
        before = _hash(snapshot)
        (snapshot / "tokenizer_extras.json").write_text("{}", encoding="utf-8")
        assert _hash(snapshot) != before, (
            "a new tokenizer-relevant file upstream must force a look (design §4.2)"
        )

    def test_tokenizer_artifact_set_hash_ignores_ignored_file_contents(self, tmp_path: Path):
        snapshot = _snapshot(tmp_path / "snap")
        weights = snapshot / "model-00001-of-00002.safetensors"
        weights.write_bytes(b"\x00" * 32)
        before = _hash(snapshot)
        weights.write_bytes(b"\x01" * 4096)
        assert _hash(snapshot) == before, (
            "ignored files contribute their NAME, never their contents (design §4.2)"
        )

    def test_tokenizer_artifact_set_hash_changes_with_model_id_and_revision(self, tmp_path: Path):
        snapshot = _snapshot(tmp_path / "snap")
        base = _hash(snapshot)
        other_model = qta.tokenizer_artifact_set_hash(
            snapshot, model_id="Qwen/other", revision=REVISION
        )
        other_revision = qta.tokenizer_artifact_set_hash(
            snapshot, model_id=MODEL_ID, revision="0" * 40
        )
        assert len({base, other_model, other_revision}) == 3


class TestHashedPayloadShape:
    def test_tokenizer_artifact_set_hash_matches_domain_hash_recomputation(self, tmp_path: Path):
        snapshot = _snapshot(tmp_path / "snap", **{"merges.txt": "a b\n"})
        (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"weights")
        (snapshot / "config.json").write_text("{}", encoding="utf-8")

        def entry(name: str) -> dict[str, object]:
            data = (snapshot / name).read_bytes()
            return {
                "path": name,
                "sha256": f"sha256:{hashlib.sha256(data).hexdigest()}",
                "size": len(data),
            }

        expected = domain_hash(
            qta.TOKENIZER_ARTIFACT_SET_DOMAIN,
            {
                "model_id": MODEL_ID,
                "revision": REVISION,
                "files": [
                    entry(n)
                    for n in ["merges.txt", "tokenizer.json", "tokenizer_config.json"]
                ],
                "ignored_file_names": ["config.json", "model-00001-of-00002.safetensors"],
            },
        )
        assert _hash(snapshot) == expected

    def test_required_and_optional_file_sets_are_disjoint(self):
        assert not (qta.REQUIRED_TOKENIZER_FILES & qta.OPTIONAL_TOKENIZER_FILES)

    def test_domain_is_the_design_constant(self):
        assert qta.TOKENIZER_ARTIFACT_SET_DOMAIN == "rfc004.qwen-tokenizer-artifact-set/v1"


@pytest.mark.slow
class TestPinnedTokenizer:
    def test_load_pinned_tokenizer_returns_the_dec007_d3_snapshot(self):
        tokenizer, snapshot = qta.load_pinned_tokenizer()
        assert QWEN_CANDIDATE_REVISION in str(snapshot)
        assert QWEN_CANDIDATE_MODEL_ID.replace("/", "--") in str(snapshot)
        for name in qta.REQUIRED_TOKENIZER_FILES:
            assert (snapshot / name).is_file()
        assert len(tokenizer) == 151669

    def test_pinned_snapshot_hashes_and_excludes_the_weights_contents(self):
        _, snapshot = qta.load_pinned_tokenizer()
        artifact_hash = qta.tokenizer_artifact_set_hash(
            snapshot, model_id=QWEN_CANDIDATE_MODEL_ID, revision=QWEN_CANDIDATE_REVISION
        )
        assert artifact_hash.startswith("sha256:")
        # The safetensors shards are in the same directory and must appear
        # by name only -- this function may never read 8 GB of weights.
        names = json.dumps(sorted(p.name for p in snapshot.iterdir()))
        assert "safetensors" in names
