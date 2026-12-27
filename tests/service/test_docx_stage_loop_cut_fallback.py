"""A cut page (`loop-cut.v1`) must not take the Word of the other pages with it.

Nothing of the chain is mocked: real `seal_page`, real `run.process_model_pages`
(assembler, AST builder, renderer) over hypotheses packed through the real
composite vocabulary, as in `test_docx_stage_g5_real_chain.py`. The refusals are
real ones: a table with no row is not a strict AST, a cell with no paragraph
makes the chain raise.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tests.assembly.test_hypothesis import _T, TOKENIZER, VOCABULARY, _ids, _refs
from tests.service.test_docx_stage_real_chain import _typed_values_for
from tests.service.test_worker import (
    DocxCandidate,
    MultiPageSandbox,
    _multi_page_worker,
    _store_multi_page,
)

from unflatten.model import composite_vocab as cv
from unflatten.model import events_vocab as ev
from unflatten.model import loop_cut
from unflatten.model.free_running_decode import DecodeMaxStepsExceeded
from unflatten.model.node_lifecycle import NodeLifecycleTracker
from unflatten.model.prediction_ir import RawDocumentHypothesis
from unflatten.model.typed_decode import TypedPrediction
from unflatten.service import contracts
from unflatten.service import docx_stage as ds
from unflatten.service import worker as worker_module
from unflatten.service.preview import PreviewRenderFailed

CUT_CODE = "DOCX_PAGE_CUT_AT_LOOP"
_CUT_RECORD = {
    "kind": "loop_cut",
    "policy_id": "loop-cut.v1",
    "model_terminated": False,
    "cut_at": 40,
    "tokens_dropped": 4568,
    "closers_appended": 3,
}
_NAMES = {local_id: name for name, local_id in ev.TOKEN_IDS.items()}
#: how a page's block before its paragraph is refused: (tokens, the whole-document reason)
_REFUSALS = {
    "table_without_row": (("TABLE_OPEN", "TABLE_CLOSE"), "DOCX_AST_NOT_STRICT"),
    "cell_without_paragraph": (
        ("TABLE_OPEN", "ROW_OPEN", "CELL_OPEN", "CELL_CLOSE", "ROW_CLOSE", "TABLE_CLOSE"),
        "DOCX_CHAIN_ERROR",
    ),
}


@pytest.fixture(autouse=True)
def _ratified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    policy = json.loads(loop_cut.POLICY_PATH.read_text())
    path = tmp_path / "loop_cut_policy.json"
    path.write_text(json.dumps({**policy, "status": "RATIFIED"}))
    monkeypatch.setattr(loop_cut, "POLICY_PATH", path)


def _hypothesis(
    text: str, *, block: Sequence[str] = (), cut: bool = False
) -> RawDocumentHypothesis:
    items = [
        "FRAGMENT_BEGIN",
        "SECTION_OPEN",
        *block,
        "PARAGRAPH_OPEN",
        "RUN_OPEN",
        _T(text),
        "RUN_CLOSE",
        "PARAGRAPH_CLOSE",
        "SECTION_CLOSE",
        "END_FRAGMENT",
    ]
    tracker = NodeLifecycleTracker()
    for index, ref in enumerate(_refs(items)):
        if isinstance(ref, cv.StructuralRef):
            tracker.apply_structural_token(_NAMES[ref.local_id], event_index=index, anchor=None)
    typed = tuple(
        TypedPrediction(
            state.local_node_id, state.node_type, pointer, "expert_adapter.dense", value
        )
        for state in tracker.states
        if state.node_type in ("section", "paragraph", "run")
        for pointer, value in _typed_values_for(state.node_type).items()
    )
    return RawDocumentHypothesis(
        accepted_tokens=tuple(_ids(items)),
        node_states=tracker.states,
        typed_predictions=typed,
        terminated=True,
        issues=(_CUT_RECORD,) if cut else (),
    )


def _runtime() -> SimpleNamespace:
    return SimpleNamespace(
        eval_cache_identity={"dataset_release_root_hash": "sha256:release"},
        component_lock_hash="sha256:" + "1" * 64,
        selection_policy_hash="sha256:" + "2" * 64,
        decode_policy=SimpleNamespace(max_steps=4608, prefill_chunk_tokens=None),
        vocabulary=VOCABULARY,
        tokenizer=TOKENIZER,
    )


def _attempts(*hypotheses: RawDocumentHypothesis) -> list[ds.PageAttempt]:
    return [
        ds.PageAttempt(
            index=index,
            seconds=1.0,
            raw=raw,
            prepared=SimpleNamespace(visual_features=torch.zeros(1)),
        )
        for index, raw in enumerate(hypotheses)
    ]


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list:
    """Counts the merged builds; the build itself is the real one."""
    seen: list = []
    real = ds.process_model_pages

    def counting(pages, **kwargs):
        seen.append([page.outcome for page in pages])
        return real(pages, **kwargs)

    monkeypatch.setattr(ds, "process_model_pages", counting)
    return seen


def _build(tmp_path: Path, attempts: list, *, on: bool = True) -> ds.MultiPageDocxStageResult:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    return ds.build_diagnostic_docx_multi(
        attempts,
        runtime=_runtime(),
        job_id="job_x",
        work_dir=work_dir,
        max_docx_bytes=10_000_000,
        loop_cut=on,
    )


def _word_text(docx_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as archive:
        return archive.read("word/document.xml").decode("utf-8")


def _loop_cut_entry(result) -> list[dict]:
    return [p for p in result.docx_chain.get("policies", []) if p["policy_id"] == "loop-cut.v1"]


@pytest.mark.parametrize("refusal", list(_REFUSALS))
@pytest.mark.parametrize("on", [True, False])
def test_build_diagnostic_docx_multi_refused_cut_page_is_returned_to_failed(
    tmp_path: Path, builds: list, caplog: pytest.LogCaptureFixture, refusal: str, on: bool
) -> None:
    block, _reason = _REFUSALS[refusal]
    attempts = _attempts(
        _hypothesis("ALPHA"), _hypothesis("BRAVO", block=block, cut=True), _hypothesis("CHARLIE")
    )

    with caplog.at_level(logging.INFO, logger=ds.LOGGER.name):
        result = _build(tmp_path, attempts, on=on)

    assert result.produced is True
    assert builds == [
        ["terminated"] * 3,
        ["terminated", "MODEL_DECODE_MAX_STEPS", "terminated"],
    ]
    assert [(p.state, p.error_code, p.decode_steps is None) for p in result.pages] == [
        ("succeeded", None, False),
        ("failed", "MODEL_DECODE_MAX_STEPS", True),
        ("succeeded", None, False),
    ]
    assert CUT_CODE not in result.reason_codes
    assert result.reason_codes[0] == "HEADLESS_DEFAULTS_V0_APPLIED"
    assert [e["counts"] for e in _loop_cut_entry(result)] == (
        [{"loop_cut:pages_returned_to_failed": 1}] if on else []
    )
    text = _word_text(result.docx_bytes)
    assert "ALPHA" in text and "CHARLIE" in text and "MODEL_DECODE_MAX_STEPS" in text
    assert "BRAVO" not in text
    (line,) = [r.getMessage() for r in caplog.records if r.name == ds.LOGGER.name]
    assert "pages_cut=1" in line and _REFUSALS[refusal][1] in line
    assert "ALPHA" not in line and "BRAVO" not in line
    contracts.validate_contract(
        {
            "prediction_ir_status": "sealed",
            "claim_scope": "diagnostic",
            "canonical_ast_produced": True,
            "docx_produced": True,
            "reason_codes": list(result.reason_codes),
            "docx_chain": result.docx_chain,
        },
        "diagnostic_outcome",
    )


@pytest.mark.parametrize("refusal", list(_REFUSALS))
def test_build_diagnostic_docx_multi_refused_without_cut_pages_too_keeps_the_first_result(
    tmp_path: Path, builds: list, refusal: str
) -> None:
    block, reason = _REFUSALS[refusal]
    attempts = _attempts(
        _hypothesis("ALPHA", block=block), _hypothesis("BRAVO", block=block, cut=True)
    )

    result = _build(tmp_path, attempts)

    assert len(builds) == 2
    assert result.produced is False
    assert result.reason_codes == (reason, CUT_CODE)
    assert [p.state for p in result.pages] == ["succeeded", "succeeded"]
    assert all(
        "loop_cut:pages_returned_to_failed" not in e["counts"] for e in _loop_cut_entry(result)
    )


def test_build_diagnostic_docx_multi_produced_cut_page_is_built_once(
    tmp_path: Path, builds: list
) -> None:
    result = _build(tmp_path, _attempts(_hypothesis("ALPHA"), _hypothesis("BRAVO", cut=True)))

    assert len(builds) == 1
    assert result.produced is True and CUT_CODE in result.reason_codes
    assert "BRAVO" in _word_text(result.docx_bytes)


def test_build_diagnostic_docx_multi_refused_without_a_cut_page_is_built_once(
    tmp_path: Path, builds: list
) -> None:
    block, reason = _REFUSALS["table_without_row"]

    result = _build(tmp_path, _attempts(_hypothesis("ALPHA"), _hypothesis("BRAVO", block=block)))

    assert len(builds) == 1
    assert result.produced is False and result.reason_codes == (reason,)


class _RefusedCutCandidate(DocxCandidate):
    """Page 1 of 3 reaches the step cap, and what the cut keeps of it is refused."""

    def __init__(self) -> None:
        super().__init__([])
        self.vocabulary = VOCABULARY
        self.tokenizer = TOKENIZER
        self.selection_policy_hash = "sha256:" + "2" * 64
        self.component_lock_hash = "sha256:" + "1" * 64
        self.pages = 0

    def extract(self, model_input):
        self.pages += 1
        return SimpleNamespace(visual_features=torch.zeros(1))

    def decode_features(self, prepared):
        if self.pages == 2:
            raise DecodeMaxStepsExceeded("free-running decode did not terminate")
        return _hypothesis("ALPHA" if self.pages == 1 else "CHARLIE")

    def cut_at_loop(self, exc, prepared):
        return _hypothesis("BRAVO", block=_REFUSALS["table_without_row"][0], cut=True)


def test_worker_multi_page_refused_cut_page_publishes_the_word_of_the_other_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_previews(*_args, **_kwargs):
        raise PreviewRenderFailed("previews disabled in this test")

    monkeypatch.setattr(worker_module, "render_source_preview", no_previews)
    monkeypatch.setattr(worker_module, "render_docx_previews", no_previews)
    store = _store_multi_page(tmp_path)
    candidate = _RefusedCutCandidate()
    worker = _multi_page_worker(
        tmp_path,
        store,
        candidate,
        MultiPageSandbox(candidate.calls, page_count=3),
        loop_cut=True,
    )

    assert worker.run_once() is True

    job = store.get_job("job_1234567890abcdef", "principal_alpha")
    assert job is not None and job.state == "succeeded"
    assert [(p["state"], p["error_code"]) for p in job.pages] == [
        ("succeeded", None),
        ("failed", "MODEL_DECODE_MAX_STEPS"),
        ("succeeded", None),
    ]
    assert job.pages[1]["decode_steps"] is None
    assert job.pages_done == job.pages_total == 3
    contracts._page_reports(job.pages)  # raises ContractInvalid
    assert job.diagnostic_outcome["docx_produced"] is True
    assert CUT_CODE not in job.diagnostic_outcome["reason_codes"]
    artifacts = store.list_artifacts(job.job_id)
    # the returned page's sealed IR stays published
    assert sorted((a.role, a.page_index) for a in artifacts) == [
        ("diagnostic_docx", -1),
        ("prediction_ir", 0),
        ("prediction_ir", 1),
        ("prediction_ir", 2),
    ]
    docx = next(a for a in artifacts if a.role == "diagnostic_docx")
    text = _word_text(
        worker._artifacts.read_verified(
            principal_id=job.principal_id,
            job_id=job.job_id,
            role="diagnostic_docx",
            artifact=worker.artifact_ref(docx),
        )
    )
    assert "ALPHA" in text and "CHARLIE" in text and "BRAVO" not in text
    assert list((tmp_path / "work").iterdir()) == []
