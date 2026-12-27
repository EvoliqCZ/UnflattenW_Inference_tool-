"""LayoutExpert runtime: pin, lazy load, never-raising detect. load_heron is tested with a tiny
RT-DETRv2 base; the real weights' agreement with the gate is checked in plan Task 10 step 3."""

from __future__ import annotations

import hashlib
import io
import logging
import socket
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import unflatten.layout_expert as le
from unflatten.layout_expert import runtime
from unflatten.layout_expert.runtime import (
    LayoutExpert,
    load_heron,
    load_state,
    verify_weights,
)
from unflatten.model import weights_file


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, "PNG")
    return buf.getvalue()


class _FakeModel:
    """Callable like the detector: one strong table query."""

    def __init__(self):
        self.seen = []

    def __call__(self, *, pixel_values):
        self.seen.append(tuple(pixel_values.shape))
        logits = torch.full((1, 5, 17), -10.0)
        logits[0, 0, 8] = 6.0
        boxes = torch.full((1, 5, 4), 0.5)
        boxes[0, 0] = torch.tensor([0.5, 0.5, 0.4, 0.2])
        return SimpleNamespace(logits=logits, pred_boxes=boxes)


def _pinned(tmp_path, monkeypatch, data=b"weights"):
    path = tmp_path / "ema.pt"
    path.write_bytes(data)
    monkeypatch.setattr(runtime, "EXPECTED_WEIGHTS_SHA256", hashlib.sha256(data).hexdigest())
    return path


def test_detect_refuses_weights_that_are_not_the_pinned_file(tmp_path):
    path = tmp_path / "ema.pt"
    path.write_bytes(b"not the expert")
    calls = []
    expert = LayoutExpert(path, device="cpu", load=lambda **k: calls.append(k))
    page = expert.detect(_png(100, 140))
    assert (page.boxes, page.error, calls) == ((), "ValueError", [])


def test_verify_weights_names_both_hashes(tmp_path):
    path = tmp_path / "w.pt"
    path.write_bytes(b"abc")
    actual = hashlib.sha256(b"abc").hexdigest()
    assert verify_weights(path, actual) == actual
    with pytest.raises(ValueError) as e:
        verify_weights(path, "0" * 64)
    assert actual in str(e.value) and "0" * 64 in str(e.value)


def test_pin_default_is_the_literal_sha(tmp_path):
    path = tmp_path / "w.pt"
    path.write_bytes(b"abc")
    with pytest.raises(ValueError) as e:
        verify_weights(path)
    assert "fe0ae1d2b7357226de8a4391093767d34e09e02658645dd03e4d902ddff9abd6" in str(e.value)
    assert runtime.EXPECTED_WEIGHTS_SHA256 == le.EXPECTED_WEIGHTS_SHA256


def test_detect_loads_once_and_reports_sha(tmp_path, monkeypatch):
    path = _pinned(tmp_path, monkeypatch)
    model, calls = _FakeModel(), []

    def load(**k):
        calls.append(k)
        return model

    expert = LayoutExpert(path, device="cpu", load=load)
    assert expert.weights_sha256 is None
    first = expert.detect(_png(200, 300))
    second = expert.detect(_png(200, 300))
    assert len(calls) == 1 and calls[0] == {"weights_path": path, "device": "cpu"}
    assert expert.weights_sha256 == hashlib.sha256(b"weights").hexdigest()
    assert first.error is None and (first.width_px, first.height_px) == (200, 300)
    assert [b.label for b in first.boxes] == ["table"] and first == second
    assert model.seen[0] == (1, 3, 640, 640)


def test_detect_failed_load_is_final_and_never_raises(tmp_path, monkeypatch, caplog):
    path = _pinned(tmp_path, monkeypatch)
    calls = []

    def load(**k):
        calls.append(k)
        raise RuntimeError("boom")

    expert = LayoutExpert(path, device="cpu", load=load)
    with caplog.at_level(logging.WARNING):
        pages = [expert.detect(_png(50, 60)) for _ in range(3)]
    assert len(calls) == 1
    assert [(p.boxes, p.error, p.width_px, p.height_px) for p in pages] == [
        ((), "RuntimeError", 50, 60)
    ] * 3
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_detect_unreadable_png_gives_error_page(tmp_path, monkeypatch):
    path = _pinned(tmp_path, monkeypatch)
    expert = LayoutExpert(path, device="cpu", load=lambda **k: _FakeModel())
    page = expert.detect(b"not a png")
    assert page.boxes == () and page.error is not None and (page.width_px, page.height_px) == (0, 0)


def test_detect_model_error_gives_error_page(tmp_path, monkeypatch):
    path = _pinned(tmp_path, monkeypatch)

    def bad(**_):
        raise RuntimeError("cuda")

    expert = LayoutExpert(path, device="cpu", load=lambda **k: bad)
    page = expert.detect(_png(40, 50))
    assert (page.boxes, page.error, page.width_px) == ((), "RuntimeError", 40)


def _model(label2id):
    loaded = []
    return SimpleNamespace(
        config=SimpleNamespace(label2id=label2id),
        load_state_dict=lambda sd, strict: loaded.append((sd, strict)),
    ), loaded


def test_load_state_refuses_checkpoint_without_ema():
    model, loaded = _model({n: i for n, i in le.CLASS_IDS.items()})
    with pytest.raises(ValueError, match="ema"):
        load_state(model, {"step": 1})
    assert loaded == []


def test_load_state_refuses_a_base_with_other_class_ids():
    model, loaded = _model({**le.CLASS_IDS, "table": 3})
    with pytest.raises(ValueError, match="table"):
        load_state(model, {"ema": {}})
    assert loaded == []


def test_load_state_loads_strictly():
    model, loaded = _model(dict(le.CLASS_IDS))
    load_state(model, {"ema": {"k": 1}})
    assert loaded == [({"k": 1}, True)]


# ---- raw detections (VC-1 native, Task 1) ----


class _CountingModel(_FakeModel):
    pass


def _expert(model=None, tmp_path=None):
    m = model or _CountingModel()
    return LayoutExpert(_unused_path(), device="cpu", load=lambda **_: m), m


def _unused_path():
    from pathlib import Path

    return Path("/nonexistent-weights")


@pytest.fixture
def _pinned_sha(monkeypatch):
    monkeypatch.setattr(runtime, "verify_weights", lambda path, expected=None: "f" * 64)


def test_detect_raw_carries_the_raster_sha256(_pinned_sha):
    expert, _ = _expert()
    png = _png(100, 80)
    raw = expert.detect_raw(png)
    assert raw.raster_sha256 == hashlib.sha256(png).hexdigest()
    assert (raw.width_px, raw.height_px, raw.error) == (100, 80, None)
    assert raw.detections


def test_detect_raw_never_raises_and_names_the_error(_pinned_sha):
    expert, _ = _expert()
    bad = b"not a png"
    raw = expert.detect_raw(bad)
    assert raw.error is not None and raw.detections == ()
    assert raw.raster_sha256 == hashlib.sha256(bad).hexdigest()

    class Boom(_FakeModel):
        def __call__(self, **kw):
            raise RuntimeError("secret page text")

    expert, _ = _expert(Boom())
    raw = expert.detect_raw(_png(50, 50))
    assert raw.error == "RuntimeError" and raw.detections == ()


def test_detect_is_expert_page_of_detect_raw(_pinned_sha):
    from unflatten.layout_expert.detect import expert_page

    expert, model = _expert()
    png = _png(120, 90)
    raw = expert.detect_raw(png)
    assert len(model.seen) == 1
    assert expert_page(raw) == expert.detect(png)


def test_load_returns_the_sha_and_raises_when_the_weights_are_not_the_pinned_sha_file(tmp_path):
    f = tmp_path / "w.pt"
    f.write_bytes(b"x")
    expert = LayoutExpert(f, device="cpu", load=lambda **_: _FakeModel())
    with pytest.raises(RuntimeError, match="ValueError"):
        expert.load()


# ---- base from a bundle directory (one package, Task 4) ----


def _tiny_heron():
    from transformers import RTDetrResNetConfig, RTDetrV2Config, RTDetrV2ForObjectDetection

    names = {i: f"c{i}" for i in range(17)}
    names.update({cid: name for name, cid in le.CLASS_IDS.items()})
    config = RTDetrV2Config(
        backbone_config=RTDetrResNetConfig(
            embedding_size=8,
            depths=[1, 1, 1, 1],
            hidden_sizes=[16, 32, 64, 128],
            out_features=["stage2", "stage3", "stage4"],
        ),
        encoder_in_channels=[32, 64, 128],
        encoder_hidden_dim=32,
        encoder_ffn_dim=64,
        encoder_attention_heads=4,
        d_model=32,
        num_queries=10,
        decoder_in_channels=[32, 32, 32],
        decoder_ffn_dim=64,
        decoder_attention_heads=4,
        decoder_layers=2,  # one layer breaks the tied box heads
        num_denoising=0,
        id2label=names,
        label2id={name: i for i, name in names.items()},
    )
    return RTDetrV2ForObjectDetection(config)


def test_load_heron_with_base_dir_loads_offline(tmp_path, monkeypatch):
    torch.manual_seed(0)
    base = _tiny_heron()
    base.save_pretrained(tmp_path / "base")
    ema = {k: v.clone() for k, v in base.state_dict().items()}
    key = next(k for k, v in ema.items() if v.is_floating_point())
    ema[key] += 1.0  # tells the expert's state from the base's own
    torch.save({"ema": ema}, tmp_path / "ema.pt")
    (tmp_path / "hf-home").mkdir()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network used"))

    model = load_heron(weights_path=tmp_path / "ema.pt", device="cpu", base_dir=tmp_path / "base")

    assert not model.training
    assert torch.equal(model.state_dict()[key], ema[key])
    with torch.no_grad():
        out = model(pixel_values=torch.zeros(1, 3, 64, 64))
    assert tuple(out.logits.shape) == (1, 10, 17)


def _spy_from_pretrained(tmp_path, monkeypatch):
    """Records the `from_pretrained` calls; returns a tiny model and its saved EMA checkpoint."""
    from transformers import RTDetrV2ForObjectDetection

    model = _tiny_heron()
    torch.save({"ema": model.state_dict()}, tmp_path / "ema.pt")
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return model

    monkeypatch.setattr(RTDetrV2ForObjectDetection, "from_pretrained", fake)
    return calls


def test_load_heron_without_base_dir_asks_the_hub_for_the_pinned_revision(tmp_path, monkeypatch):
    calls = _spy_from_pretrained(tmp_path, monkeypatch)
    load_heron(weights_path=tmp_path / "ema.pt", device="cpu")
    assert calls == [((le.BASE_REPO,), {"revision": le.BASE_REVISION})]


def test_load_heron_with_base_dir_reads_local_files_only(tmp_path, monkeypatch):
    calls = _spy_from_pretrained(tmp_path, monkeypatch)
    load_heron(weights_path=tmp_path / "ema.pt", device="cpu", base_dir=tmp_path / "base")
    assert calls == [((str(tmp_path / "base"),), {"local_files_only": True})]


@pytest.mark.parametrize("given", [True, False])
def test_layout_expert_base_dir_reaches_load_only_when_given(tmp_path, monkeypatch, given):
    path = _pinned(tmp_path, monkeypatch)
    calls = []

    def load(**k):
        calls.append(k)
        return _FakeModel()

    extra = {"base_dir": tmp_path / "base"} if given else {}
    LayoutExpert(path, device="cpu", load=load, **extra).load()
    assert calls == [{"weights_path": path, "device": "cpu", **extra}]


# ---- converted weights (safetensors) ----


def _converted_expert(tmp_path, monkeypatch, *, pinned: bool):
    """A tiny base, its EMA saved as `.pt`, then only the safetensors file is left."""
    torch.manual_seed(0)
    base = _tiny_heron()
    base.save_pretrained(tmp_path / "base")
    ema = {k: v.clone() for k, v in base.state_dict().items()}
    key = next(k for k, v in ema.items() if v.is_floating_point())
    ema[key] += 1.0
    path = tmp_path / "ema.pt"
    checkpoint = {"step": 45000, "ema": ema, "manifest_sha256": "c" * 64}
    torch.save(checkpoint, path)
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(runtime, "EXPECTED_WEIGHTS_SHA256", original)
    weights_file.save(checkpoint, tmp_path / "ema.safetensors")
    path.unlink()
    if pinned:
        converted = hashlib.sha256((tmp_path / "ema.safetensors").read_bytes()).hexdigest()
        monkeypatch.setitem(weights_file.SAFETENSORS_OF, original, converted)
    return path, ema, original


def test_load_converted_weights_gives_same_state_and_original_sha(tmp_path, monkeypatch):
    path, ema, original = _converted_expert(tmp_path, monkeypatch, pinned=True)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("torch.load called"))
    models = []

    def load(**k):
        models.append(load_heron(**k))
        return models[-1]

    expert = LayoutExpert(path, device="cpu", load=load, base_dir=tmp_path / "base")

    assert expert.load() == original
    state = models[0].state_dict()
    assert set(state) == set(ema)
    assert all(torch.equal(state[k], v) for k, v in ema.items())
    assert verify_weights(tmp_path / "ema.safetensors", original) == original


def test_load_unpinned_conversion_is_refused_before_its_tensors(tmp_path, monkeypatch):
    path, _, _ = _converted_expert(tmp_path, monkeypatch, pinned=False)
    calls = []
    expert = LayoutExpert(path, device="cpu", load=lambda **k: calls.append(k))

    with pytest.raises(RuntimeError, match="ValueError"):
        expert.load()
    assert calls == []
