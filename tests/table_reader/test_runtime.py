"""`TableReader` with an injected loader: no GPU, no model, no real page."""

from __future__ import annotations

import hashlib

import pytest
import torch
from PIL import ImageDraw
from torch import nn

from unflatten.model import weights_file
from unflatten.model.candidate_loader import QWEN_CANDIDATE_MODEL_ID, QWEN_CANDIDATE_REVISION
from unflatten.table_reader import runtime, weights
from unflatten.table_reader.assisted import ReadCounts
from unflatten.table_reader.runtime import TableReader

from .test_assisted import _inputs
from .test_assisted import model as tiny_model  # noqa: F401 -- the tiny Qwen fixture
from .test_crop import blank, fake_page, grid, png_of, rows_page

HTML = "<table><tr><td>a</td></tr></table>"


def _png_and_page():
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    return png_of(im), fake_page(
        ("a", (100_000, 71_428, 600_000, 357_142), None),
        ("b", (100_000, 500_000, 600_000, 600_000), None),
    )


class FakeLoad:
    def __init__(self, reader):
        self.reader = reader
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.reader


def _weights(tmp_path):
    p = tmp_path / "final.pt"
    p.write_bytes(b"weights")
    return p


def test_read_page_lazy_load_once(tmp_path):
    png, page = _png_and_page()
    seen = []

    def reader(image, max_new_tokens):
        seen.append((image.size, max_new_tokens))
        return HTML, False

    load = FakeLoad(reader)
    tr = TableReader(_weights(tmp_path), load=load)
    assert load.calls == [] and tr.weights_sha256 is None
    first = tr.read_page(page, png)
    tr.read_page(page, png)
    assert len(load.calls) == 1
    assert load.calls[0]["model_id"] == QWEN_CANDIDATE_MODEL_ID
    assert load.calls[0]["revision"] == QWEN_CANDIDATE_REVISION
    assert [r.local_node_id for r in first] == ["a", "b"]
    assert all(r.html == HTML and not r.hit_limit and r.error is None for r in first)
    assert all(r.crop is not None for r in first)
    assert seen[0][1] == 6144 and seen[0][0] == (
        first[0].crop.box_px[2] - first[0].crop.box_px[0],
        first[0].crop.box_px[3] - first[0].crop.box_px[1],
    )
    import hashlib

    assert tr.weights_sha256 == hashlib.sha256(b"weights").hexdigest()


def test_read_page_without_png_gives_no_crop(tmp_path):
    _, page = _png_and_page()
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    readings = TableReader(_weights(tmp_path), load=load).read_page(page, None)
    assert [(r.local_node_id, r.crop, r.html, r.error) for r in readings] == [
        ("a", None, None, None), ("b", None, None, None)
    ]
    assert load.calls == []  # nothing to read: the model is never loaded


def test_read_page_table_without_a_box_still_gets_one_reading_with_no_crop(tmp_path):
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    page = fake_page(
        ("a", (100_000, 71_428, 600_000, 357_142), None),
        ("nobox", None, None),
    )
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    readings = TableReader(_weights(tmp_path), load=load).read_page(page, png_of(im))
    assert [(r.local_node_id, r.crop is None) for r in readings] == [("a", False), ("nobox", True)]
    assert readings[1].html is None and readings[1].error is None


def test_read_page_every_table_without_a_box_loads_nothing_and_gives_no_crop_readings(tmp_path):
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    page = fake_page(("x", None, None), ("y", None, None))
    readings = TableReader(_weights(tmp_path), load=load).read_page(page, png_of(blank()))
    assert [(r.local_node_id, r.crop) for r in readings] == [("x", None), ("y", None)]
    assert load.calls == []


def test_read_page_no_tables_loads_nothing(tmp_path):
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    out = TableReader(_weights(tmp_path), load=load).read_page(fake_page(), png_of(blank()))
    assert out == () and load.calls == []


def test_read_page_hit_limit_is_passed_on(tmp_path):
    png, page = _png_and_page()
    tr = TableReader(_weights(tmp_path), load=FakeLoad(lambda i, m: ("<table>", True)))
    assert all(r.hit_limit for r in tr.read_page(page, png))


def test_read_page_oom_marks_rest_of_page_read_error(tmp_path):
    png, page = _png_and_page()
    n = {"calls": 0}

    def reader(image, max_new_tokens):
        n["calls"] += 1
        if n["calls"] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return HTML, False

    a, b = TableReader(_weights(tmp_path), load=FakeLoad(reader)).read_page(page, png)
    assert (a.error, b.error) == ("OutOfMemoryError", "OutOfMemoryError")
    assert a.html is None and b.html is None and n["calls"] == 1
    assert a.crop is not None  # the crop was cut; only the reading failed


def test_read_page_load_failure_marks_every_table_read_error(tmp_path):
    png, page = _png_and_page()

    def load(**kwargs):
        raise OSError("no weights")

    out = TableReader(_weights(tmp_path), load=load).read_page(page, png)
    assert [r.error for r in out] == ["OSError", "OSError"]


def test_prompt_matches_measured_prompt_literal():
    # reader_data.PROMPT as measured (sha256 833fa4cf...), measurement A
    assert runtime.PROMPT == (
        "Convert the table in the image to HTML. Output exactly one <table>. Keep every cell, "
        "also empty ones as <td></td>. Mark merged cells with colspan and rowspan. "
        "Copy the cell text exactly."
    )


def test_merge_lora_state_adds_scaled_product(monkeypatch):
    lin = nn.Linear(4, 3, bias=False)
    a = torch.randn(weights.RANK, 4)
    b = torch.randn(3, weights.RANK)
    w0 = lin.weight.detach().clone()
    state = {"x.lora_A": a, "x.lora_B": b}
    monkeypatch.setattr(weights, "target_linears", lambda model: [("x", None, "w", lin)])
    weights.merge_lora_state(object(), state)
    expected = w0 + (weights.ALPHA / weights.RANK) * (b @ a)
    assert torch.allclose(lin.weight, expected, atol=1e-6)
    with pytest.raises(ValueError, match="does not match"):
        weights.merge_lora_state(object(), {"x.lora_A": a})


def test_target_linears_requires_36_blocks():
    class M:
        class model:  # noqa: N801
            class language_model:  # noqa: N801
                layers = [object()] * 3

    with pytest.raises(ValueError, match="36"):
        weights.target_linears(M())


def test_weights_constants_are_the_measured_ones():
    assert (weights.RANK, weights.ALPHA, weights.BLOCKS) == (64, 128.0, 36)
    assert len(weights.TARGETS) == 7



def test_read_page_load_failure_is_remembered_and_not_retried(tmp_path):
    png, page = _png_and_page()
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        raise OSError("no weights")

    tr = TableReader(_weights(tmp_path), load=load)
    first = tr.read_page(page, png)
    second = tr.read_page(page, png)
    assert len(calls) == 1
    assert [r.error for r in first + second] == ["OSError"] * 4


def test_read_page_corrupt_raster_gives_one_errored_reading_per_table_and_never_raises(tmp_path):
    _, page = _png_and_page()
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    readings = TableReader(_weights(tmp_path), load=load).read_page(page, b"not a png at all")
    assert [r.local_node_id for r in readings] == ["a", "b"]
    assert all(r.crop is None and r.html is None and r.error for r in readings)
    assert load.calls == []  # nothing could be cut: the model is never loaded


def test_read_page_load_failure_is_logged_once_with_type_and_message(tmp_path, caplog):
    png, page = _png_and_page()

    def load(**kwargs):
        raise OSError("no weights here")

    tr = TableReader(_weights(tmp_path), load=load)
    with caplog.at_level("WARNING", logger=runtime.__name__):
        tr.read_page(page, png)
        tr.read_page(page, png)
    records = [r for r in caplog.records if r.name == runtime.__name__]
    assert len(records) == 1
    assert "OSError" in records[0].getMessage() and "no weights here" in records[0].getMessage()


def test_read_page_without_expert_tables_is_todays_result(tmp_path):
    png, page = _png_and_page()
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    readings = TableReader(_weights(tmp_path), load=load).read_page(page, png)
    assert [(r.crop.local_node_id, r.crop.box_px, r.crop.source, r.html) for r in readings] == [
        ("a", (94, 94, 607, 507), "ruled", HTML),
        ("b", (95, 695, 605, 845), "moe", HTML),
    ]  # literal taken from the code before expert_tables existed
    again = TableReader(_weights(tmp_path), load=load).read_page(page, png, None)
    assert again == readings


def test_read_page_reads_a_new_table_on_a_page_without_moe_tables(tmp_path):
    im = blank()
    grid(ImageDraw.Draw(im), 100, 100, 600, 500, 4, 3)
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    readings = TableReader(_weights(tmp_path), load=load).read_page(
        fake_page(), png_of(im), [(100, 100, 600, 500)]
    )
    assert [(r.local_node_id, r.crop.source, r.html, r.error) for r in readings] == [
        ("le.t0", "expert_new", HTML, None)
    ]


def test_read_page_new_table_ids_come_last_after_moe_and_unboxed(tmp_path):
    im = blank()
    d = ImageDraw.Draw(im)
    grid(d, 100, 100, 600, 500, 4, 3)
    grid(d, 100, 600, 600, 800, 3, 2)
    page = fake_page(("a", (100_000, 71_428, 600_000, 142_857), None), ("nobox", None, None))
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    readings = TableReader(_weights(tmp_path), load=load).read_page(
        page, png_of(im), [(100, 100, 600, 500), (100, 600, 600, 800)]
    )
    assert [r.local_node_id for r in readings] == ["a", "nobox", "le.t1"]


def test_read_page_cut_failure_with_expert_tables_says_so_for_the_expert_tables(tmp_path):
    from unflatten.layout_expert import CROPS_FAILED_ID

    _, page = _png_and_page()
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    readings = TableReader(_weights(tmp_path), load=load).read_page(
        page, b"not a png at all", [(100, 100, 600, 500)]
    )
    assert [r.local_node_id for r in readings] == ["a", "b", CROPS_FAILED_ID]
    assert all(r.crop is None and r.html is None and r.error for r in readings)
    # without expert boxes there is nothing of the expert to lose: no extra reading
    plain = TableReader(_weights(tmp_path), load=load).read_page(page, b"not a png at all")
    assert [r.local_node_id for r in plain] == ["a", "b"]


def test_max_tables_read_per_page_is_the_measured_bound():
    # RFC004-ERRATA-019: real P1/G2 pages hold at most 21 tables (MoE 98k); a decode loop held 288
    assert runtime.MAX_TABLES_READ_PER_PAGE == 32
    assert runtime.PAGE_CAP_ERROR == "page_cap"


def test_read_page_beyond_the_page_cap_reads_nothing_and_marks_page_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "MAX_TABLES_READ_PER_PAGE", 1)
    png, page = _png_and_page()
    seen = []

    def reader(image, max_new_tokens):
        seen.append(image.size)
        return HTML, False

    a, b = TableReader(_weights(tmp_path), load=FakeLoad(reader)).read_page(page, png)
    assert len(seen) == 1
    assert (a.local_node_id, a.html, a.error) == ("a", HTML, None)
    # the table keeps its crop (it could be read) but is not read: the policy refuses it, MoE stays
    assert (b.local_node_id, b.html, b.hit_limit, b.error) == ("b", None, False, "page_cap")
    assert b.crop is not None


def test_read_page_at_the_page_cap_reads_every_table(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "MAX_TABLES_READ_PER_PAGE", 2)
    png, page = _png_and_page()
    load = FakeLoad(lambda i, m: (HTML, False))
    out = TableReader(_weights(tmp_path), load=load).read_page(page, png)
    assert [(r.html, r.error) for r in out] == [(HTML, None), (HTML, None)]


def test_max_hit_limit_reads_per_page_is_the_measured_bound():
    # RFC004-ERRATA-019: P1/G2 pages have at most one read stopped at the token cap (minutes each)
    assert runtime.MAX_HIT_LIMIT_READS_PER_PAGE == 2


def test_read_page_after_the_hit_limit_bound_reads_nothing_more(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "MAX_HIT_LIMIT_READS_PER_PAGE", 1)
    png, page = _png_and_page()
    calls = []

    def reader(image, max_new_tokens):
        calls.append(1)
        return "<table>", True

    a, b = TableReader(_weights(tmp_path), load=FakeLoad(reader)).read_page(page, png)
    assert len(calls) == 1
    assert (a.html, a.hit_limit, a.error) == ("<table>", True, None)
    assert (b.html, b.hit_limit, b.error) == (None, False, "page_cap")
    assert b.crop is not None


def test_read_page_below_the_hit_limit_bound_reads_on(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "MAX_HIT_LIMIT_READS_PER_PAGE", 2)
    png, page = _png_and_page()
    load = FakeLoad(lambda i, m: ("<table>", True))
    out = TableReader(_weights(tmp_path), load=load).read_page(page, png)
    assert [(r.hit_limit, r.error) for r in out] == [(True, None), (True, None)]


# --- the draft (`table-reader-draft.v0`) ---------------------------------------------------------


class _DraftInputs(dict):
    def to(self, device):
        return self


class _DraftProcessor:
    """Stands for the processor of the tiny model: token ids are written as decimal numbers."""

    def __init__(self, inputs):
        self.inputs = inputs
        self.tokenized = []
        self.tokenizer = self

    def apply_chat_template(self, messages, **kwargs):
        return "<|image_pad|> go"

    def __call__(self, text, images=None, return_tensors=None, add_special_tokens=True):
        if images is not None:
            return _DraftInputs(self.inputs)
        assert add_special_tokens is False
        self.tokenized.append(text)
        return {"input_ids": [int(t) for t in text.split()]}

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is True
        return " ".join(str(int(i)) for i in ids)


class _Recorder:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return torch.cat([kwargs["input_ids"], torch.tensor([[8]])], dim=1)


def test_read_fn_draft_off_calls_generate_with_todays_arguments():
    model = _Recorder()
    inputs = {"input_ids": torch.tensor([[1, 2]]), "pixel_values": "pixels"}
    read = runtime.read_fn(model, _DraftProcessor(inputs), "cpu")
    assert read(object(), 7) == ("8", False)
    [call] = model.calls
    assert call.keys() == {"input_ids", "pixel_values", "max_new_tokens", "do_sample"}
    assert (call["max_new_tokens"], call["do_sample"]) == (7, False)


@pytest.mark.parametrize("eos_as_list", [False, True], ids=["int_eos", "list_eos"])
def test_read_fn_draft_on_returns_same_html_and_cap_flag(tiny_model, monkeypatch, eos_as_list):  # noqa: F811
    plain = runtime.read_fn(tiny_model, _DraftProcessor(_inputs()), "cpu")
    processor = _DraftProcessor(_inputs())
    drafted = runtime.read_fn(tiny_model, processor, "cpu", draft=True)
    full, hit_limit = plain(object(), 40)
    html, hit, counts = drafted(object(), 40, [full])
    assert (html, hit) == (full, hit_limit) == (full, True)
    assert processor.tokenized == [full]
    assert counts.tokens == 40 and counts.accepted > 30 and counts.passes < 8
    assert drafted(object(), 40, [])[:2] == (full, True)

    ids = [int(t) for t in full.split()]
    end = next(i for i in range(10, len(ids)) if ids[i] not in ids[:i])
    eos = [ids[end]] if eos_as_list else ids[end]
    monkeypatch.setattr(tiny_model.generation_config, "eos_token_id", eos)
    html, hit, counts = drafted(object(), 40, [full])
    assert (html, hit) == plain(object(), 40)
    assert hit is False and counts.tokens == end + 1


def _draft_load(seen):
    def read(image, max_new_tokens, drafts):
        seen.append(tuple(drafts))
        return HTML, False, ReadCounts(passes=2, tokens=9, drafted=7, accepted=5)

    return FakeLoad(read)


def test_read_page_draft_off_ignores_drafts(tmp_path):
    png, page = _png_and_page()
    load = FakeLoad(lambda image, max_new_tokens: (HTML, False))
    reader = TableReader(_weights(tmp_path), load=load)
    readings = reader.read_page(page, png, drafts=("<table></table>",))
    assert [(r.html, r.error) for r in readings] == [(HTML, None)] * 2
    assert "draft" not in load.calls[0] and reader.draft_counts == {}


def test_read_page_draft_on_passes_drafts_to_every_table(tmp_path):
    png, page = _png_and_page()
    seen = []
    load = _draft_load(seen)
    reader = TableReader(_weights(tmp_path), load=load, draft=True)
    readings = reader.read_page(page, png, drafts=["x", "y"])
    assert [(r.html, r.hit_limit, r.error) for r in readings] == [(HTML, False, None)] * 2
    assert load.calls[0]["draft"] is True
    assert seen == [("x", "y")] * 2
    assert reader.draft_counts == {
        "passes": 4, "tokens": 18, "drafted": 14, "accepted": 10, "tables_with_draft": 2
    }


def test_take_draft_counts_returns_and_clears(tmp_path):
    png, page = _png_and_page()
    reader = TableReader(_weights(tmp_path), load=_draft_load([]), draft=True)
    reader.read_page(page, png)
    taken = reader.take_draft_counts()
    assert taken["tables_without_draft"] == 2 and taken["passes"] == 4
    assert reader.draft_counts == {} and reader.take_draft_counts() == {}


def test_load_qwen_draft_is_passed_to_read_fn(monkeypatch, tmp_path):
    import transformers

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: "p")
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **k: Model()
    )
    monkeypatch.setattr(weights, "merge_lora_state", lambda model, state: None)
    monkeypatch.setattr(torch, "load", lambda *a, **k: {})
    seen = []
    monkeypatch.setattr(runtime, "read_fn", lambda *a, **k: seen.append(k) or "read")
    kwargs = dict(model_id="m", revision="r", weights_path=tmp_path, device="cpu")
    runtime.load_qwen(**kwargs)
    runtime.load_qwen(**kwargs, draft=True)
    assert seen == [{"draft": False}, {"draft": True}]


def test_read_page_pinned_conversion_reports_the_original_sha256(tmp_path, monkeypatch):
    png, page = _png_and_page()
    path = tmp_path / "final.safetensors"
    weights_file.save({"a": torch.ones(2)}, path)
    original = "a" * 64
    monkeypatch.setattr(
        weights_file, "SAFETENSORS_OF", {original: hashlib.sha256(path.read_bytes()).hexdigest()}
    )
    reader = TableReader(path, load=FakeLoad(lambda image, max_new_tokens: (HTML, False)))
    reader.read_page(page, png)
    assert reader.weights_sha256 == original


def test_load_qwen_safetensors_weights_are_not_given_to_torch_load(tmp_path, monkeypatch):
    import transformers

    path = tmp_path / "final.safetensors"
    weights_file.save({"a.lora_A": torch.ones(2)}, path)
    merged = {}

    class _Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **k: _Model()
    )
    monkeypatch.setattr(weights, "merge_lora_state", lambda model, state: merged.update(state))
    monkeypatch.setattr(runtime, "read_fn", lambda *a, **k: "READ")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("torch.load was called"))

    assert runtime.load_qwen(
        model_id="m", revision="r", weights_path=path, device="cpu"
    ) == "READ"
    assert torch.equal(merged["a.lora_A"], torch.ones(2))


def test_read_page_repair_reaches_the_crops(tmp_path):
    """table-repair.v0 C1: with `repair=True` the main model's table takes the expert box its
    own box misses; without it the expert table is read as a new one."""
    rows = [(100, 100, 600, 140), (100, 150, 600, 190), (100, 200, 600, 240)]
    page = rows_page(("a", rows[0], rows))
    png, expert = png_of(blank()), [(100, 145, 600, 400)]
    tr = TableReader(_weights(tmp_path), load=FakeLoad(lambda image, max_new_tokens: (HTML, False)))
    off = tr.read_page(page, png, expert_tables=expert)
    assert [(r.local_node_id, r.crop.source) for r in off] == [
        ("a", "moe"), ("le.t0", "expert_new")
    ]
    on = tr.read_page(page, png, expert_tables=expert, repair=True)
    assert [(r.local_node_id, r.crop.source) for r in on] == [("a", "expert")]
