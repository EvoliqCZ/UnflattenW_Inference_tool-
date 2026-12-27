"""`NativeEngine.decode_pages` and `loop-cut.v1` (CPU, fake candidate)."""

from __future__ import annotations

import ast
import json
import logging
import weakref
from pathlib import Path

import pytest
import torch

import unflatten
from unflatten.model import loop_cut
from unflatten.model.candidate_runtime import PreparedCandidateInput
from unflatten.model.free_running_decode import DecodeMaxStepsExceeded
from unflatten.model.node_lifecycle import NodeState
from unflatten.model.prediction_ir import RawDocumentHypothesis
from unflatten.service.engines.native import NativeEngine
from unflatten.service.inference_engine import PageInput
from unflatten.service.model_runtime import DiagnosticModelRuntime

_TOKEN = 987654
_RECORD = {"kind": "loop_cut", "cut_at": 2, "tokens_dropped": 7}


def _set_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    policy = json.loads(loop_cut.POLICY_PATH.read_text())
    path = tmp_path / "loop_cut_policy.json"
    path.write_text(json.dumps({**policy, "status": status}))
    monkeypatch.setattr(loop_cut, "POLICY_PATH", path)


@pytest.fixture
def ratified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_status(tmp_path, monkeypatch, "RATIFIED")


@pytest.fixture
def proposed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_status(tmp_path, monkeypatch, "PROPOSED")


def _hypothesis(*, issues: tuple = ()) -> RawDocumentHypothesis:
    return RawDocumentHypothesis(
        accepted_tokens=(1, 2, 3),
        node_states=(
            NodeState(
                "n0",
                "opened_node",
                "Document",
                None,
                open_event_index=0,
                close_event_index=2,
                anchor=torch.tensor([4.5], requires_grad=True),
            ),
        ),
        terminated=True,
        issues=issues,
    )


class _Candidate:
    """Page `i` reaches the step cap when `i` is in `capped`."""

    def __init__(self, *, capped: tuple[int, ...] = (0,), cut_errors: tuple = ()) -> None:
        self.capped = capped
        self.cut_errors = list(cut_errors)
        self.cut_calls = 0
        self.pages = 0
        self.hidden: list[weakref.ReferenceType] = []

    def extract(self, _input):
        self.pages += 1
        return PreparedCandidateInput(torch.tensor([[1.0]]), torch.tensor([[1, 1, 1]]))

    def decode_features(self, _prepared):
        if self.pages - 1 not in self.capped:
            return _hypothesis()
        hidden = torch.zeros(1, 2, 3)
        self.hidden.append(weakref.ref(hidden))
        raise DecodeMaxStepsExceeded(
            "did not terminate", accepted_tokens=(_TOKEN,) * 9, visual_hidden=hidden
        )

    def cut_at_loop(self, exc, _prepared):
        self.cut_calls += 1
        assert exc.accepted_tokens == (_TOKEN,) * 9
        if self.cut_errors:
            # a factory: a raised instance keeps the exception it was raised under, so one the
            # test still holds would keep the page's tensors alive
            error = self.cut_errors.pop(0)
            if error is not None:
                raise error()
        return _hypothesis(issues=(_RECORD,))


class _Progress:
    def enter_stage(self, _stage):
        pass

    def page_done(self, _result):
        pass


def _decode(candidate: _Candidate, *, loop_cut_on: bool, pages: int = 1):
    engine = NativeEngine.from_loaded(DiagnosticModelRuntime(candidate))
    return engine.decode_pages(
        [PageInput(("job", index), None, loop_cut=loop_cut_on) for index in range(pages)],
        progress=_Progress(),
    )


def _log_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("native_engine_loop_cut")
    ]


def test_decode_pages_loop_cut_off_returns_model_decode_max_steps(
    ratified, caplog: pytest.LogCaptureFixture
) -> None:
    candidate = _Candidate()
    with caplog.at_level(logging.INFO):
        (result,) = _decode(candidate, loop_cut_on=False)
    assert result.error_code == "MODEL_DECODE_MAX_STEPS"
    assert result.raw is None and result.prepared is None
    assert candidate.cut_calls == 0
    assert _log_lines(caplog) == []


def test_decode_pages_loop_cut_on_returns_the_cut_hypothesis(
    ratified, caplog: pytest.LogCaptureFixture
) -> None:
    candidate = _Candidate()
    with caplog.at_level(logging.INFO):
        (result,) = _decode(candidate, loop_cut_on=True)
    assert result.error_code is None
    assert result.raw.accepted_tokens == (1, 2, 3)
    assert result.raw.issues == (_RECORD,)
    anchor = result.raw.node_states[0].anchor
    assert anchor.device.type == "cpu" and not anchor.requires_grad
    assert result.prepared is not None
    assert result.decode_steps == len(result.raw.accepted_tokens)
    assert _log_lines(caplog) == [
        "native_engine_loop_cut job_id=job page_index=0 outcome=cut cut_at=2 tokens_dropped=7"
    ]


@pytest.mark.parametrize("reason", loop_cut.REFUSAL_REASONS)
def test_decode_pages_loop_cut_on_refused_returns_model_decode_max_steps(
    ratified, caplog: pytest.LogCaptureFixture, reason: str
) -> None:
    candidate = _Candidate(cut_errors=(lambda: loop_cut.LoopCutRefused(reason),))
    with caplog.at_level(logging.INFO):
        (result,) = _decode(candidate, loop_cut_on=True)
    assert result.error_code == "MODEL_DECODE_MAX_STEPS"
    (line,) = _log_lines(caplog)
    assert f"outcome={reason}" in line
    assert str(_TOKEN) not in caplog.text


def test_decode_pages_loop_cut_on_proposed_policy_returns_model_decode_max_steps(
    proposed, caplog: pytest.LogCaptureFixture,
) -> None:
    candidate = _Candidate()
    with caplog.at_level(logging.INFO):
        (result,) = _decode(candidate, loop_cut_on=True)
    assert result.error_code == "MODEL_DECODE_MAX_STEPS"
    assert candidate.cut_calls == 0
    (line,) = _log_lines(caplog)
    assert "outcome=policy_not_ratified" in line


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError, OSError])
def test_decode_pages_loop_cut_that_raises_fails_only_its_own_page(
    ratified, caplog: pytest.LogCaptureFixture, error_type: type[Exception]
) -> None:
    candidate = _Candidate(capped=(0, 1), cut_errors=(lambda: error_type("secret page text"), None))
    with caplog.at_level(logging.INFO):
        first, second = _decode(candidate, loop_cut_on=True, pages=2)
    assert first.error_code == "MODEL_DECODE_MAX_STEPS"
    assert second.error_code is None and second.raw.issues == (_RECORD,)
    assert f"outcome=error exc_type={error_type.__name__}" in _log_lines(caplog)[0]
    assert "secret" not in caplog.text


def test_decode_pages_terminated_page_is_identical_with_loop_cut_on_and_off(ratified) -> None:
    off, on = (_decode(_Candidate(capped=()), loop_cut_on=value)[0] for value in (False, True))
    assert on.error_code is None and off.error_code is None
    assert (on.raw.accepted_tokens, on.raw.issues, on.raw.terminated, on.decode_steps) == (
        off.raw.accepted_tokens,
        off.raw.issues,
        off.raw.terminated,
        off.decode_steps,
    )
    assert torch.equal(on.raw.node_states[0].anchor, off.raw.node_states[0].anchor)


@pytest.mark.parametrize("refused", [False, True])
def test_decode_pages_cut_page_releases_the_exception_visual_hidden(
    ratified, refused: bool
) -> None:
    errors = (lambda: loop_cut.LoopCutRefused("below_floor"),) if refused else ()
    candidate = _Candidate(cut_errors=errors)
    results = _decode(candidate, loop_cut_on=True)
    assert candidate.cut_calls == 1 and len(results) == 1
    assert [ref() for ref in candidate.hidden] == [None]


def test_loop_cut_is_imported_only_by_runtime_engine_and_docx_stage() -> None:
    root = Path(unflatten.__file__).parent
    importers = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(f"{node.module}.{a.name}" for a in node.names)]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            if any(name.split(".")[-1] == "loop_cut" for name in names):
                importers.add(path.relative_to(root).as_posix())
    assert importers == {
        "model/candidate_runtime.py",
        "service/engines/native.py",
        "service/docx_stage.py",
        "service/worker_cli.py",
    }
