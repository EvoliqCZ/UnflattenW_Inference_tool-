"""RFC004 §6.6 three-axis result contract tests."""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from unflatten.model.result_axes import (
    ACCEPTANCE_STATUS,
    AST_STATUS,
    RENDERER_STATUS,
    ResultAxes,
)


class TestClosedEnums:
    def test_ast_status_closed(self):
        assert AST_STATUS == {"strict_valid", "review_candidate", "partial", "failed"}

    def test_renderer_status_closed(self):
        assert RENDERER_STATUS == {
            "not_run",
            "render_ready",
            "approximation_required",
            "failed",
        }

    def test_acceptance_status_closed(self):
        assert ACCEPTANCE_STATUS == {
            "not_evaluated",
            "auto_accept",
            "review_required",
            "rejected",
        }


def axes(ast="strict_valid", renderer="not_run", acceptance="not_evaluated"):
    return ResultAxes(ast_status=ast, renderer_status=renderer, acceptance_status=acceptance)


class TestResultAxes:
    def test_frozen(self):
        a = axes()
        with pytest.raises(dataclasses.FrozenInstanceError):
            a.ast_status = "failed"  # type: ignore[misc]

    def test_valid_combination_no_issues(self):
        assert axes("strict_valid", "render_ready", "auto_accept").validate() == []
        assert axes("strict_valid", "not_run", "not_evaluated").validate() == []
        assert axes("failed", "not_run", "rejected").validate() == []
        assert axes("review_candidate", "not_run", "review_required").validate() == []

    def test_unknown_enum_values_are_issues(self):
        issues = axes("bogus", "bogus", "bogus").validate()
        codes = {i.code for i in issues}
        assert codes == {
            "MODEL_AST_STATUS_UNKNOWN",
            "MODEL_RENDERER_STATUS_UNKNOWN",
            "MODEL_ACCEPTANCE_STATUS_UNKNOWN",
        }
        assert all(i.severity == "error" for i in issues)

    @pytest.mark.parametrize("ast", ["review_candidate", "partial", "failed"])
    @pytest.mark.parametrize("renderer", ["render_ready", "approximation_required", "failed"])
    def test_renderer_may_only_run_on_strict_valid(self, ast, renderer):
        issues = axes(ast, renderer, "not_evaluated").validate()
        assert any(i.code == "MODEL_RENDERER_ON_NON_STRICT_AST" for i in issues)

    @pytest.mark.parametrize("ast", ["review_candidate", "partial", "failed"])
    def test_auto_accept_requires_strict_valid(self, ast):
        issues = axes(ast, "not_run", "auto_accept").validate()
        assert any(i.code == "MODEL_AUTO_ACCEPT_ON_NON_STRICT_AST" for i in issues)

    def test_exact_product_success(self):
        assert axes("strict_valid", "render_ready", "auto_accept").is_exact_product_success()

    @pytest.mark.parametrize(
        ("ast", "renderer", "acceptance"),
        [
            ("strict_valid", "render_ready", "review_required"),
            ("strict_valid", "approximation_required", "auto_accept"),
            ("strict_valid", "not_run", "auto_accept"),
            ("review_candidate", "not_run", "review_required"),
            ("failed", "not_run", "rejected"),
        ],
    )
    def test_not_exact_product_success(self, ast, renderer, acceptance):
        assert not axes(ast, renderer, acceptance).is_exact_product_success()

    def test_confidence_is_never_an_input(self):
        """§6.6: confidence must never change any status — enforced by
        construction: no field, no parameter mentions confidence anywhere."""
        field_names = {f.name for f in dataclasses.fields(ResultAxes)}
        assert field_names == {"ast_status", "renderer_status", "acceptance_status"}
        for _, member in inspect.getmembers(ResultAxes, inspect.isfunction):
            params = inspect.signature(member).parameters
            assert not any("confidence" in p for p in params)


class TestAutoAcceptRequiresRenderReady:
    """A2 suggestion: exact-product-success semantics — auto_accept is only
    coherent when the renderer actually produced a render-ready result."""

    @pytest.mark.parametrize("renderer", ["not_run", "approximation_required", "failed"])
    def test_auto_accept_without_render_ready_is_issue(self, renderer):
        issues = axes("strict_valid", renderer, "auto_accept").validate()
        assert any(i.code == "MODEL_AUTO_ACCEPT_WITHOUT_RENDER_READY" for i in issues)

    def test_auto_accept_with_render_ready_valid(self):
        assert axes("strict_valid", "render_ready", "auto_accept").validate() == []
