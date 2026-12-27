"""The table reader on the GPU (DEC-092 step 2): Qwen3-VL-4B with arm L merged, one table crop in,
HTML out.

The model loads lazily on the first crop and stays loaded. Reading mirrors the measurement
(`ops/qwen-tables-20261217/qwen_tables.py::run`): the chat template with exactly one image, greedy
decoding, `max_new_tokens` 6144, special tokens skipped. With `draft=True`
(`table-reader-draft.v0`, off by default) the same greedy answer is read by
`assisted.generate_checked`, which checks tokens copied from the given drafts. The crop, the drafts
and the HTML are document text: nothing here logs or stores them."""

from __future__ import annotations

import io
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image

from unflatten.eval import sealed_pages as sealed
from unflatten.layout_expert import CROPS_FAILED_ID
from unflatten.model import weights_file
from unflatten.model.candidate_loader import QWEN_CANDIDATE_MODEL_ID, QWEN_CANDIDATE_REVISION
from unflatten.table_reader import TableReading
from unflatten.table_reader.crop import _table_boxes_ppm, table_crops

log = logging.getLogger(__name__)

# reader_data.PROMPT, verbatim (measurement A)
PROMPT = (
    "Convert the table in the image to HTML. Output exactly one <table>. Keep every cell, also "
    "empty ones as <td></td>. Mark merged cells with colspan and rowspan. Copy the cell text "
    "exactly."
)
MAX_NEW_TOKENS = 6144

#: What `load` returns: (crop image, max_new_tokens) -> (HTML text, decode stopped at the cap).
#: With `draft=True` it also takes the draft HTML strings and also returns the `ReadCounts`.
ReadFn = Callable[..., tuple]


def load_qwen(
    *, model_id: str, revision: str, weights_path: Path, device: str, draft: bool = False
) -> ReadFn:
    """Pinned Qwen3-VL-4B in bf16 with arm L merged into its linears; returns the read function."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from unflatten.table_reader import weights

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16
    ).to(device).eval()
    weights.merge_lora_state(model, weights_file.load(weights_path))
    return read_fn(model, processor, device, draft=draft)


def read_fn(model, processor, device: str, *, draft: bool = False) -> ReadFn:
    """The read function over an already-merged model."""
    import torch

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if prompt.count("<|image_pad|>") != 1:
        raise ValueError("chat template did not place exactly one image")

    def read(image: Image.Image, max_new_tokens: int) -> tuple[str, bool]:
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = ids[0, inputs["input_ids"].shape[1]:]
        return processor.decode(new, skip_special_tokens=True), int(new.shape[0]) >= max_new_tokens

    if not draft:
        return read

    from unflatten.table_reader.assisted import Drafter, ReadCounts, generate_checked

    def read_drafted(
        image: Image.Image, max_new_tokens: int, drafts: Sequence[str]
    ) -> tuple[str, bool, ReadCounts]:
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
        eos = model.generation_config.eos_token_id
        sources = [
            processor.tokenizer(d, add_special_tokens=False)["input_ids"] for d in drafts
        ]
        new, counts = generate_checked(
            model,
            inputs,
            drafter=Drafter(sources),
            max_new_tokens=max_new_tokens,
            eos_token_ids=() if eos is None else [eos] if isinstance(eos, int) else eos,
        )
        html = processor.decode(new, skip_special_tokens=True)
        return html, len(new) >= max_new_tokens, counts

    return read_drafted


#: RFC004-ERRATA-019: at most this many tables are READ on one page; a table with a crop past the
#: bound keeps its crop, is not read and carries `error=PAGE_CAP_ERROR`, so the reader policies
#: refuse it (`read_error`) and the table stays as MoE predicted it. Real MoE 98k pages hold at most
#: 21 tables (P1 500 + G2 100); a decode loop held 288 one-cell tables and cost ~40 min of reading.
MAX_TABLES_READ_PER_PAGE = 32
#: RFC004-ERRATA-019: once this many reads of one page stopped at `max_new_tokens` (~6 min each on
#: the Spark), the page's later tables get `PAGE_CAP_ERROR` too; P1/G2 pages have at most one.
MAX_HIT_LIMIT_READS_PER_PAGE = 2
PAGE_CAP_ERROR = "page_cap"


class TableReader:
    """Reads the tables of a page. `load` is injected by tests; the default loads Qwen."""

    def __init__(
        self,
        weights_path: Path,
        *,
        device: str = "cuda",
        model_id: str = QWEN_CANDIDATE_MODEL_ID,
        revision: str = QWEN_CANDIDATE_REVISION,
        max_new_tokens: int = MAX_NEW_TOKENS,
        load: Callable[..., ReadFn] | None = None,
        draft: bool = False,
    ) -> None:
        self._weights_path = Path(weights_path)
        self._device = device
        self._model_id = model_id
        self._revision = revision
        self._max_new_tokens = max_new_tokens
        self._load = load or load_qwen
        self._read: ReadFn | None = None
        self._load_error: Exception | None = None
        self.weights_sha256: str | None = None
        self._draft = draft
        #: passes, tokens, drafted, accepted, tables_with_draft, tables_without_draft
        self.draft_counts: Counter[str] = Counter()

    @property
    def draft(self) -> bool:
        """Whether reads check a draft (`table-reader-draft.v0`)."""
        return self._draft

    def take_draft_counts(self) -> Counter[str]:
        """The counts since the last call."""
        counts, self.draft_counts = self.draft_counts, Counter()
        return counts

    def _reader(self) -> ReadFn:
        if self._load_error is not None:  # a failed load is final: no reload per page
            raise self._load_error
        if self._read is None:
            try:
                digest = weights_file.origin_sha256(self._weights_path)
                self._read = self._load(
                    model_id=self._model_id, revision=self._revision,
                    weights_path=self._weights_path, device=self._device,
                    **({"draft": True} if self._draft else {}),
                )
            except Exception as exc:  # noqa: BLE001 -- remembered, re-raised for every later page
                self._load_error = exc
                # once: the error carries no document text; later pages re-raise it silently
                log.warning("table reader failed to load: %s: %s", type(exc).__name__, exc)
                raise
            self.weights_sha256 = digest
        return self._read

    def read_page(
        self,
        page: sealed.PageDecodeResult,
        png: bytes | None,
        expert_tables: Sequence[tuple[int, int, int, int]] | None = None,
        drafts: Sequence[str] = (),
        *,
        repair: bool = False,
    ) -> tuple[TableReading, ...]:
        """Exactly one reading per table node of the page, in the order of the boxed tables first.
        No raster, or a table without a box or crop: `crop=None`, nothing is read, and nothing is
        loaded when no table has a crop. A failure (also a CUDA out-of-memory) gives `error` to that
        table and every later one of the page; it is never raised. `expert_tables` (layout expert
        boxes) gives the crops of `table_crops`; the ids of the new ones (`le.t<k>`) come last.
        At most `MAX_TABLES_READ_PER_PAGE` tables with a crop are read, in this order, and none
        after `MAX_HIT_LIMIT_READS_PER_PAGE` reads stopped at the token cap; the rest get
        `error=PAGE_CAP_ERROR` and keep their crop. With `draft=True`, `drafts` (the page's tables
        as HTML) goes to every read and `draft_counts` grows; else `drafts` is ignored. `repair`
        (`table-repair.v0`) goes to `table_crops`."""
        boxed = [node_id for node_id, _ in _table_boxes_ppm(page)]
        unboxed = [
            s.local_node_id for s in page.node_states or ()
            if s.node_type == "table" and s.local_node_id not in boxed
        ]
        table_ids = [*boxed, *unboxed]
        crops: dict = {}
        image = None
        if png is not None:
            try:
                cut = table_crops(page, png, expert_tables, repair=repair)
                crops = {c.local_node_id: c for c in cut}
                table_ids += [i for i in crops if i not in table_ids]
                if crops:
                    image = Image.open(io.BytesIO(png)).convert("RGB")
            except Exception as exc:  # noqa: BLE001 -- a bad raster must not fail the job
                # new expert tables (`le.t<k>`) have no id here and would vanish; with expert
                # boxes one extra errored reading (`CROPS_FAILED_ID`) says they were lost, and
                # `merge_input_for_service` turns it into `MergeInput.table_crops_failed`
                failed = type(exc).__name__
                ids = [*table_ids, CROPS_FAILED_ID] if expert_tables else table_ids
                return tuple(TableReading(i, None, None, False, failed) for i in ids)
        if not crops:
            return tuple(TableReading(node_id, None, None, False, None) for node_id in table_ids)
        out: list[TableReading] = []
        error: str | None = None
        cropped = hits = 0
        for node_id in table_ids:
            crop = crops.get(node_id)
            if crop is None:
                out.append(TableReading(node_id, None, None, False, None))
                continue
            cropped += 1
            if cropped > MAX_TABLES_READ_PER_PAGE or hits >= MAX_HIT_LIMIT_READS_PER_PAGE:
                out.append(TableReading(node_id, crop, None, False, PAGE_CAP_ERROR))
                continue
            if error is None:
                try:
                    html, hit_limit = self._read_crop(image.crop(crop.box_px), drafts)
                    out.append(TableReading(node_id, crop, html, hit_limit, None))
                    hits += bool(hit_limit)
                    continue
                except Exception as exc:  # noqa: BLE001 -- a reader failure must not fail the job
                    error = type(exc).__name__
            out.append(TableReading(node_id, crop, None, False, error))
        return tuple(out)

    def _read_crop(self, image: Image.Image, drafts: Sequence[str]) -> tuple[str, bool]:
        read = self._reader()
        if not self._draft:
            return read(image, self._max_new_tokens)
        html, hit_limit, counts = read(image, self._max_new_tokens, drafts)
        self.draft_counts.update(
            passes=counts.passes,
            tokens=counts.tokens,
            drafted=counts.drafted,
            accepted=counts.accepted,
        )
        self.draft_counts["tables_with_draft" if drafts else "tables_without_draft"] += 1
        return html, hit_limit
