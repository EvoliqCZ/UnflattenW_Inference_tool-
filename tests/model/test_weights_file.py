"""`weights_file`: one weights payload, `.pt` or safetensors, with the same meaning."""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from unflatten.model import weights_file
from unflatten.model.weights_file import WeightsFileInvalid, load, origin_sha256, resolve, save


def _nested() -> dict:
    return {
        "state_dict": {
            "layer.0.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "layer.0.count": torch.tensor(7, dtype=torch.int64),
            "half": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
            "none": torch.empty(0, 4),
        },
        "meta": {"step": 1000, "stride": [1, 2], "name": "x/y", "nothing": None},
        "empty": {},
        "format": "f/v1",
        "step": 3,
    }


def _assert_same(got: dict, want: dict) -> None:
    assert set(got) == set(want)
    for key, value in want.items():
        if isinstance(value, torch.Tensor):
            assert got[key].dtype == value.dtype and got[key].shape == value.shape
            assert torch.equal(got[key], value)
        elif isinstance(value, dict):
            _assert_same(got[key], value)
        else:
            assert type(got[key]) is type(value) and got[key] == value


@pytest.mark.parametrize("as_bytes", [False, True])
def test_load_nested_payload_returns_equal_tensors_and_values(tmp_path, as_bytes):
    path = tmp_path / "w.safetensors"
    save(_nested(), path)
    _assert_same(load(path.read_bytes() if as_bytes else path), _nested())


@pytest.mark.parametrize("as_bytes", [False, True])
def test_load_flat_payload_returns_equal_tensors(tmp_path, as_bytes):
    flat = {"a.lora_A": torch.ones(2, 2), "b.weight": torch.tensor([3], dtype=torch.int64)}
    path = tmp_path / "w.safetensors"
    save(flat, path)
    _assert_same(load(path.read_bytes() if as_bytes else path), flat)


def test_save_shared_storage_keeps_every_tensor(tmp_path):
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    ema = {
        "a": base,
        "b": base,
        "view": base[1:],
        "transposed": base.t(),
        "expanded": torch.ones(1, 3).expand(2, 3),
    }
    path = tmp_path / "w.safetensors"
    save({"ema": ema, "step": 1}, path)
    _assert_same(load(path), {"ema": ema, "step": 1})


def test_save_same_payload_twice_gives_same_bytes(tmp_path):
    reordered = dict(reversed(list(_nested().items())))
    reordered["state_dict"] = dict(reversed(list(reordered["state_dict"].items())))
    save(_nested(), tmp_path / "a.safetensors")
    save(reordered, tmp_path / "b.safetensors")
    assert (tmp_path / "a.safetensors").read_bytes() == (tmp_path / "b.safetensors").read_bytes()


@pytest.mark.parametrize(
    "payload",
    [
        {"meta": {"v": (1, 2)}},
        {"meta": {1: "a"}},
        {"meta": {"v": float("nan")}},
        {"v": object()},
        {"state_dict": {"w": torch.ones(1), "not": 1}},
        {"state_dict": {"a/b": torch.ones(1)}},
        {"a/b": {"w": torch.ones(1)}},
        {"": {"w": torch.ones(1)}},
        {"a/b": torch.ones(1)},
        {"w": torch.ones(1), "step": 1},
        {"w": torch.ones(2).to_sparse()},
        {"w": torch.ones(1, dtype=torch.complex128)},
    ],
)
def test_save_unsupported_value_raises(tmp_path, payload):
    with pytest.raises(WeightsFileInvalid):
        save(payload, tmp_path / "w.safetensors")
    assert not (tmp_path / "w.safetensors").exists()


@pytest.mark.parametrize("as_bytes", [False, True])
def test_load_safetensors_never_calls_torch_load(tmp_path, monkeypatch, as_bytes):
    path = tmp_path / "w.safetensors"
    save({"w": torch.ones(1)}, path)
    truncated = path.read_bytes()[:-2]
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("torch.load called"))
    assert torch.equal(load(path.read_bytes() if as_bytes else path)["w"], torch.ones(1))
    path.write_bytes(truncated)
    with pytest.raises(WeightsFileInvalid):
        load(truncated if as_bytes else path)


def test_load_safetensors_without_payload_entry_raises(tmp_path):
    path = tmp_path / "w.safetensors"
    save_file({"/w": torch.ones(1)}, path)
    with pytest.raises(WeightsFileInvalid):
        load(path)


def test_load_pt_bytes_uses_weights_only(tmp_path, monkeypatch):
    stream = io.BytesIO()
    torch.save({"w": torch.ones(1)}, stream)
    real, seen = torch.load, []

    def spy(source, **kwargs):
        seen.append((type(source), kwargs))
        return real(source, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    assert torch.equal(load(stream.getvalue())["w"], torch.ones(1))
    path = tmp_path / "w.pt"
    path.write_bytes(stream.getvalue())
    load(path)
    expected = {"weights_only": True, "map_location": "cpu"}
    assert seen == [(io.BytesIO, expected), (type(path), expected)]


def test_resolve_single_format_returns_the_file_that_exists(tmp_path):
    pt = tmp_path / "compressor.weights.pt"
    assert resolve(pt) == pt
    (tmp_path / "compressor.weights.safetensors").write_bytes(b"x")
    assert resolve(pt) == tmp_path / "compressor.weights.safetensors"


def test_resolve_both_formats_raises(tmp_path):
    (tmp_path / "w.pt").write_bytes(b"x")
    (tmp_path / "w.safetensors").write_bytes(b"x")
    with pytest.raises(WeightsFileInvalid):
        resolve(tmp_path / "w.pt")
    assert issubclass(WeightsFileInvalid, ValueError)


def test_origin_sha256_pinned_conversion_returns_original(tmp_path, monkeypatch):
    path = tmp_path / "w.safetensors"
    path.write_bytes(b"converted")
    monkeypatch.setitem(
        weights_file.SAFETENSORS_OF, "a" * 64, hashlib.sha256(b"converted").hexdigest()
    )
    assert origin_sha256(path) == "a" * 64


def test_origin_sha256_unknown_conversion_returns_own_hash(tmp_path, monkeypatch):
    own = hashlib.sha256(b"converted").hexdigest()
    monkeypatch.setitem(weights_file.SAFETENSORS_OF, "a" * 64, "b" * 64)
    path = tmp_path / "w.safetensors"
    path.write_bytes(b"converted")
    assert origin_sha256(path) == own
    # the table speaks of converted files only: a `.pt` with those bytes is named by itself
    monkeypatch.setitem(weights_file.SAFETENSORS_OF, "a" * 64, own)
    (tmp_path / "w.pt").write_bytes(b"converted")
    assert origin_sha256(tmp_path / "w.pt") == own


def test_import_weights_file_does_not_import_torch():
    code = "import sys, unflatten.model.weights_file; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.mark.parametrize("as_bytes", [False, True])
@pytest.mark.parametrize("text", ["not json", "[1]", '"x"', "null"])
def test_load_metadata_not_a_json_object_is_refused(tmp_path, text, as_bytes):
    path = tmp_path / "w.safetensors"
    save_file({"/a": torch.ones(1)}, path, metadata={"unflatten.payload": text})
    with pytest.raises(WeightsFileInvalid, match="JSON object"):
        load(path.read_bytes() if as_bytes else path)
