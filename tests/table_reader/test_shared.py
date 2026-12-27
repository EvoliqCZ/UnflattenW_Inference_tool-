"""`SharedBaseTableReader`: a tiny random Qwen3-VL on the CPU, a random LoRA state, no real page.

The reader writes the merged weights into the resident model and must copy the originals back. So
every restore test compares bytes (`primary_fingerprint`), and one test shows that the weights
really differed inside the session."""

from __future__ import annotations

import copy
import hashlib
import logging
import re

import pytest
import torch
from PIL import ImageDraw
from torch import nn

pytest.importorskip("transformers")

from unflatten import table_reader  # noqa: E402
from unflatten.model import weights_file  # noqa: E402
from unflatten.model.candidate_loader import (  # noqa: E402
    QWEN_CANDIDATE_MODEL_ID,
    QWEN_CANDIDATE_REVISION,
    candidate_from_hf_model,
)
from unflatten.table_reader import runtime, shared, weights  # noqa: E402
from unflatten.table_reader.shared import BaseWeightsUnusable, SharedBaseTableReader  # noqa: E402

from ..model.test_deepstack_reference import (  # noqa: E402
    GRID,
    IMAGE,
    _input_ids,
    _pixels,
    tiny_qwen3_vl,
)
from .test_crop import blank, fake_page, grid, png_of  # noqa: E402

HTML = "<table><tr><td>a</td></tr></table>"
LAYERS = 4
N_TARGETS = 7 * LAYERS


def _page():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    return (
        fake_page(
            ("a", (100_000, 71_428, 600_000, 357_142), None),
            ("b", (100_000, 500_000, 600_000, 600_000), None),
        ),
        png_of(im),
    )


def _linears(model):
    return [linear for *_, linear in weights.target_linears(model)]


def _copies(model):
    return [linear.weight.detach().clone() for linear in _linears(model)]


def _lora_state(model, scale: float):
    generator = torch.Generator().manual_seed(11)
    state = {}
    for name, _, _, linear in weights.target_linears(model):
        out_features, in_features = linear.weight.shape
        state[f"{name}.lora_A"] = scale * torch.randn(
            weights.RANK, in_features, generator=generator
        )
        state[f"{name}.lora_B"] = scale * torch.randn(
            out_features, weights.RANK, generator=generator
        )
    return state


class Make:
    """`make_read`: the real `generate` of the tiny model (5 new tokens) on fixed inputs."""

    def __init__(self):
        self.models = []
        self.reads = 0
        self.raises: BaseException | None = None

    def __call__(self, hf_model):
        self.models.append(hf_model)

        def read(image, max_new_tokens):
            self.reads += 1
            if self.raises is not None:
                raise self.raises
            ids = _input_ids()
            hf_model.generate(
                input_ids=ids,
                pixel_values=_pixels(),
                image_grid_thw=torch.tensor([GRID]),
                mm_token_type_ids=(ids == IMAGE).long(),
                attention_mask=torch.ones_like(ids),
                max_new_tokens=5,
                do_sample=False,
            )
            return HTML, False

        return read


class Setup:
    def __init__(self, tmp_path, monkeypatch, *, scale=0.05, model=None, hf_model="model"):
        monkeypatch.setattr(weights, "BLOCKS", LAYERS)
        self.model = model or tiny_qwen3_vl()
        self.state = _lora_state(self.model, scale)
        self.path = tmp_path / "reader.pt"
        torch.save(self.state, self.path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        monkeypatch.setattr(table_reader, "EXPECTED_WEIGHTS_SHA256", self.sha256)
        self.make = Make()
        self.reader = SharedBaseTableReader(
            self.path,
            hf_model=self.model if hf_model == "model" else hf_model,
            device="cpu",
            make_read=self.make,
        )


@pytest.fixture
def ready(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch)
    setup.reader.prepare()
    return setup


def _count_merges(monkeypatch):
    calls = []
    real = weights.merge_lora_state

    def merge(model, state):
        calls.append(model)
        real(model, state)

    monkeypatch.setattr(weights, "merge_lora_state", merge)
    return calls


class Unreadable:
    """Stands in for one RAM copy; touching it during the restore raises `error`."""

    def __init__(self, error: BaseException):
        self.error = error

    @property
    def shape(self):
        raise self.error


# --- prepare -----------------------------------------------------------------------------------


def _convert(setup):
    """Leaves only the safetensors file beside the `.pt` name the reader was given."""
    converted = setup.path.with_suffix(".safetensors")
    weights_file.save(setup.state, converted)
    setup.path.unlink()
    return hashlib.sha256(converted.read_bytes()).hexdigest()


def test_prepare_unpinned_conversion_is_refused_before_its_tensors(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch)
    _convert(setup)
    monkeypatch.setattr(weights_file, "load", lambda *a, **k: pytest.fail("tensors read"))

    with pytest.raises(ValueError, match="sha256"):
        setup.reader.prepare()


def test_prepare_wrong_sha256_is_refused_and_names_both(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch)
    monkeypatch.setattr(table_reader, "EXPECTED_WEIGHTS_SHA256", "0" * 64)
    merges = _count_merges(monkeypatch)
    with pytest.raises(ValueError) as refused:
        setup.reader.prepare()
    assert "0" * 64 in str(refused.value) and setup.sha256 in str(refused.value)
    assert merges == [] and setup.reader.weights_sha256 is None


def test_prepare_without_resident_model_is_refused(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch, hf_model=None)
    with pytest.raises(ValueError, match="resident"):
        setup.reader.prepare()


class _SubLinear(nn.Linear):
    pass


class _Wrapped(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.weight = linear.weight

    def forward(self, x):
        return nn.functional.linear(x, self.weight)


@pytest.mark.parametrize(
    "replace",
    [
        lambda linear: _SubLinear(linear.in_features, linear.out_features, bias=False),
        _Wrapped,
    ],
    ids=["linear_subclass", "other_module"],
)
def test_prepare_target_not_plain_linear_is_refused_before_any_write(
    tmp_path, monkeypatch, replace
):
    setup = Setup(tmp_path, monkeypatch)
    attention = setup.model.model.language_model.layers[2].self_attn
    attention.k_proj = replace(attention.k_proj)
    merges = _count_merges(monkeypatch)
    with pytest.raises(ValueError, match=r"layers\.2\.self_attn\.k_proj"):
        setup.reader.prepare()
    assert merges == []


def test_prepare_restore_that_does_not_reproduce_the_bits_stays_dirty(tmp_path, monkeypatch):
    """The fake merge changes one target's dtype, so copying the original back cannot give the
    same bytes. The self-check must see it, and the flag must stay set."""
    setup = Setup(tmp_path, monkeypatch)

    def merge(model, state):
        linear = _linears(model)[3]
        linear.weight.data = linear.weight.data.to(torch.float16)

    monkeypatch.setattr(weights, "merge_lora_state", merge)
    with pytest.raises(BaseWeightsUnusable):
        setup.reader.prepare()
    assert setup.reader.base_dirty is True
    with pytest.raises(BaseWeightsUnusable), setup.reader.reading():
        pass


def test_prepare_default_make_read_uses_the_pinned_processor_and_read_fn(tmp_path, monkeypatch):
    import transformers

    setup = Setup(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda model_id, **kwargs: calls.append((model_id, kwargs)) or "processor",
    )
    monkeypatch.setattr(shared, "read_fn", lambda *args: calls.append(args) or "read")
    SharedBaseTableReader(setup.path, hf_model=setup.model, device="cpu").prepare()
    assert calls == [
        (QWEN_CANDIDATE_MODEL_ID, {"revision": QWEN_CANDIDATE_REVISION}),
        (setup.model, "processor", "cpu"),
    ]


# --- the exchange ------------------------------------------------------------------------------


def test_reading_after_first_read_holds_exactly_the_merged_weights(ready):
    originals = _copies(ready.model)
    reference = copy.deepcopy(ready.model)
    weights.merge_lora_state(reference, ready.state)
    page, png = _page()
    with ready.reader.reading():
        assert ready.reader.base_dirty is False  # lazy: nothing written before the first crop
        assert all(torch.equal(w, o) for w, o in zip(_copies(ready.model), originals, strict=True))
        readings = ready.reader.read_page(page, png)
        assert ready.reader.base_dirty is True
        inside = _copies(ready.model)
    assert [(r.html, r.error) for r in readings] == [(HTML, None)] * 2
    assert len(inside) == N_TARGETS
    for merged, expected, original in zip(inside, _copies(reference), originals, strict=True):
        assert torch.equal(merged, expected)
        assert not torch.equal(merged, original)  # the exchange really happened


def test_reading_main_decode_is_unchanged_after_and_different_inside(ready):
    candidate = candidate_from_hf_model(
        ready.model, model_id="tiny/qwen3-vl", dtype=torch.float32, attn_implementation="eager"
    )
    embeds = candidate.embed_tokens(torch.tensor([[1, 2, 3, 4]])).detach().clone()
    mask = torch.ones(1, 4, dtype=torch.long)

    def decode():
        with torch.no_grad():
            return candidate.decode(inputs_embeds=embeds, attention_mask=mask).last_hidden_state

    before = decode()
    page, png = _page()
    with ready.reader.reading():
        ready.reader.read_page(page, png)
        inside = decode()
    assert not torch.equal(inside, before)
    assert torch.equal(decode(), before)


def test_reading_flag_is_set_before_the_first_write(ready, monkeypatch):
    seen = []
    real = weights.merge_lora_state

    def merge(model, state):
        seen.append(ready.reader.base_dirty)
        real(model, state)

    monkeypatch.setattr(weights, "merge_lora_state", merge)
    page, png = _page()
    with ready.reader.reading():
        ready.reader.read_page(page, png)
    assert seen == [True]


@pytest.mark.parametrize(
    "shape", [(3, 5), (1,)], ids=["incompatible_shape", "broadcastable_shape"]
)
def test_reading_failed_restore_stays_dirty_and_refuses_the_next_job(
    ready, monkeypatch, caplog, shape
):
    ready.reader._originals[5] = torch.zeros(shape)
    merges = _count_merges(monkeypatch)
    page, png = _page()
    with caplog.at_level(logging.INFO, logger=shared.__name__):
        with pytest.raises(BaseWeightsUnusable), ready.reader.reading():
            ready.reader.read_page(page, png)
    assert ready.reader.base_dirty is True
    records = [r.getMessage() for r in caplog.records if r.name == shared.__name__]
    assert records == ["table_reader_shared_restore_failed error=RuntimeError"]
    entered = []  # a second failing restore would hide a session that did open
    with pytest.raises(BaseWeightsUnusable), ready.reader.reading():
        entered.append(True)
    assert entered == []
    with pytest.raises(BaseWeightsUnusable):
        ready.reader.prepare()  # it would take the merged weights for the originals
    assert len(merges) == 1


def test_reading_interrupted_restore_stays_dirty(ready):
    """The last RAM copy interrupts: the flag may only be cleared after the last copy."""
    ready.reader._originals[-1] = Unreadable(KeyboardInterrupt())
    page, png = _page()
    with pytest.raises(KeyboardInterrupt), ready.reader.reading():
        ready.reader.read_page(page, png)
    assert ready.reader.base_dirty is True


def test_reading_logs_one_exchange_line_per_session_that_merged(ready, caplog):
    page, png = _page()
    with caplog.at_level(logging.INFO, logger=shared.__name__):
        with ready.reader.reading():
            ready.reader.read_page(page, png)
            ready.reader.read_page(page, png)
    records = [r.getMessage() for r in caplog.records if r.name == shared.__name__]
    assert len(records) == 1
    assert re.fullmatch(
        r"table_reader_shared_exchange merge_ms=\d+\.\d restore_ms=\d+\.\d", records[0]
    )


def test_read_page_outside_reading_writes_nothing(ready, monkeypatch):
    merges = _count_merges(monkeypatch)
    page, png = _page()
    assert [r.error for r in ready.reader.read_page(page, png)] == ["RuntimeError"] * 2
    with pytest.raises(RuntimeError, match="reading"):
        ready.reader._reader()
    assert merges == [] and ready.reader.base_dirty is False


def test_reading_before_prepare_is_refused(tmp_path, monkeypatch):
    setup = Setup(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="prepare"), setup.reader.reading():
        pass


def test_reading_nested_session_is_refused(ready):
    with ready.reader.reading():
        with pytest.raises(RuntimeError, match="nest"), ready.reader.reading():
            pass


# --- with the draft (`table-reader-draft.v0`) ----------------------------------------------------


class _Kept(dict):
    def to(self, device):
        return self


class _TinyProcessor:
    """The processor of the tiny model: fixed inputs, ids written as decimal numbers."""

    def __init__(self):
        self.tokenizer = self

    def apply_chat_template(self, messages, **kwargs):
        return "<|image_pad|> go"

    def __call__(self, text, images=None, return_tensors=None, add_special_tokens=True):
        if images is None:
            return {"input_ids": [int(t) for t in text.split()]}
        ids = _input_ids()
        return _Kept(
            input_ids=ids,
            pixel_values=_pixels(),
            image_grid_thw=torch.tensor([GRID]),
            mm_token_type_ids=(ids == IMAGE).long(),
            attention_mask=torch.ones_like(ids),
        )

    def decode(self, ids, *, skip_special_tokens):
        return " ".join(str(int(i)) for i in ids)


def test_prepare_default_make_read_with_draft_asks_read_fn_for_it(tmp_path, monkeypatch):
    import transformers

    setup = Setup(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: "p")
    monkeypatch.setattr(shared, "read_fn", lambda *a, **k: calls.append(k) or "read")
    SharedBaseTableReader(setup.path, hf_model=setup.model, device="cpu", draft=True).prepare()
    assert calls == [{"draft": True}]


# --- read_fn (moved out of load_qwen) ----------------------------------------------------------


class _Inputs(dict):
    def to(self, device):
        self["device"] = device
        return self


class _Processor:
    def __init__(self, prompt):
        self.tokenizer = self
        self.prompt = prompt

    def apply_chat_template(self, messages, **kwargs):
        assert messages[0]["content"][1]["text"] == runtime.PROMPT
        return self.prompt

    def __call__(self, *, text, images, return_tensors):
        assert text == [self.prompt]
        return _Inputs(input_ids=torch.tensor([[1, 2, 3]]))

    def decode(self, ids, *, skip_special_tokens):
        return " ".join(str(int(i)) for i in ids)


class _Generator:
    def generate(self, *, input_ids, device, max_new_tokens, do_sample):
        assert do_sample is False and device == "cpu"
        return torch.cat([input_ids, torch.tensor([[8, 9]])], dim=1)


def test_read_fn_returns_the_new_tokens_and_the_cap_flag():
    read = runtime.read_fn(_Generator(), _Processor("<|image_pad|> go"), "cpu")
    assert read(object(), 2) == ("8 9", True)
    assert read(object(), 3) == ("8 9", False)


def test_read_fn_template_without_exactly_one_image_is_refused():
    with pytest.raises(ValueError, match="exactly one image"):
        runtime.read_fn(_Generator(), _Processor("<|image_pad|><|image_pad|>"), "cpu")
