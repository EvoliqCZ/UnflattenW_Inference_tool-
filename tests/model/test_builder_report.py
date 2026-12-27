"""Builder Report (RFC004 §33.2 bod 8, design §3, T6b of
`spec-ast-builder-t5-promotion` P2).

`ast_builder._build_raw` produces a `BuildResult.report` on every build, even
a failed one (design §3: "Report vzniká vždy, aj pri `failed`"; plan U1: the
hash is computed over the RAW report, before the strict gate/canonicalize
step, so it never depends on whether the build ultimately succeeds).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.model.test_ast_builder import ROUND_TRIP, _build, _build_page, _load, _strip, gold_page
from unflatten.model import ast_builder as ab
from unflatten.model import builder_report as br
from unflatten.model.ast_required import required_leaf_pointers

CORPUS = Path(__file__).parents[1] / "data" / "corpus"

#: The full P0 fixture corpus (design §0/§7: 25 fixtures, 13 + 11 + 1),
#: independent of ROUND_TRIP (which only lists the ones that reproduce their
#: own hash) -- this module's schema test must see every fixture, including
#: the ones strict build fails on.
ALL_FIXTURES = sorted(
    str(p.relative_to(CORPUS)).replace("\\", "/")
    for p in CORPUS.glob("*/valid/*.json")
) + sorted(
    str(p.relative_to(CORPUS)).replace("\\", "/")
    for p in CORPUS.glob("valid/*.json")
)


def test_all_fixtures_constant_has_25_entries() -> None:
    """Guards the constant above against a corpus glob that silently changed
    shape -- the schema test below would pass vacuously over fewer files."""
    assert len(ALL_FIXTURES) == 25


@pytest.mark.parametrize("relative", ALL_FIXTURES)
def test_builder_report_validates_against_schema_on_every_fixture(relative: str) -> None:
    result = _build(_load(relative))
    br.validate_builder_report(result.report)


def test_builder_report_present_when_build_fails() -> None:
    result = _build(_load("valid/inline_image_with_resource.json"))
    assert result.status == "failed"
    assert result.report
    br.validate_builder_report(result.report)


def test_report_hash_stable_across_two_builds_with_same_content() -> None:
    canonical = _load("valid/minimal_paragraph.json")
    first = _build(canonical)
    second = _build(canonical)
    assert first.report["report_hash"] == second.report["report_hash"]


def test_report_hash_ignores_input_row_order() -> None:
    """R6: `build_report` sorts its rows itself, so two calls differing only
    in argument order must hash equal."""
    row_a = {"source": "a2", "node_type": None, "pointer": "/x", "code": "C1", "detail": ""}
    row_b = {"source": "a1", "node_type": None, "pointer": "/y", "code": "C2", "detail": ""}

    forward = br.build_report(
        builder_version="0.2.0", node_counts={"paragraph": 1},
        predicted_by_pointer={"paragraph/x": 1}, unresolved=[row_a, row_b],
    )
    backward = br.build_report(
        builder_version="0.2.0", node_counts={"paragraph": 1},
        predicted_by_pointer={"paragraph/x": 1}, unresolved=[row_b, row_a],
    )
    assert forward["report_hash"] == backward["report_hash"]
    assert forward["unresolved"] == backward["unresolved"]


def test_report_hash_changes_when_one_code_changes() -> None:
    row = {"source": "a1", "node_type": None, "pointer": "/x", "code": "C1", "detail": ""}
    changed = {**row, "code": "C2"}

    one = br.build_report(
        builder_version="0.2.0", node_counts={}, predicted_by_pointer={}, unresolved=[row],
    )
    other = br.build_report(
        builder_version="0.2.0", node_counts={}, predicted_by_pointer={}, unresolved=[changed],
    )
    assert one["report_hash"] != other["report_hash"]


def test_report_hash_excludes_the_report_hash_field() -> None:
    doc = br.build_report(builder_version="0.2.0", node_counts={}, predicted_by_pointer={})
    mutated = {**doc, "report_hash": "sha256:" + "0" * 64}
    assert br.compute_report_hash(mutated) == doc["report_hash"]


def test_property_counts_match_the_raw_issues() -> None:
    canonical = _load("valid/paragraph_with_tabs_and_line_break.json")
    page = _strip(gold_page(canonical), "run", "/style/bold")
    result = _build_page(page, canonical)

    assert result.status == "failed"
    assert all(i.code == ab.UNRESOLVED_REQUIRED_PROPERTY for i in result.issues)
    assert result.report["property_counts"]["unresolved"] == len(result.issues)
    assert len(result.report["unresolved"]) == len(result.issues)
    assert result.report["property_counts"]["discarded"] == 0
    assert result.report["property_counts"]["derived"] == 0
    assert result.report["property_counts"]["imputed"] == 0


def test_predicted_by_pointer_counts_on_minimal_paragraph() -> None:
    canonical = _load("valid/minimal_paragraph.json")
    result = _build(canonical)
    assert result.status == "built"

    expected_run_pointers = {
        f"run{p}" for p in sorted(required_leaf_pointers("run") - ab._BUILDER_POINTERS)
    }
    counted_run_pointers = {
        key for key in result.report["predicted_by_pointer"] if key.startswith("run/")
    }
    assert counted_run_pointers == expected_run_pointers
    assert all(result.report["predicted_by_pointer"][k] == 1 for k in expected_run_pointers)
    assert result.report["property_counts"]["predicted"] == sum(
        result.report["predicted_by_pointer"].values()
    )


def test_mode_is_strict_build_with_no_imputations() -> None:
    canonical = _load("valid/minimal_paragraph.json")
    result = _build(canonical)

    assert result.report["mode"] == "strict_build"
    assert result.report["imputations"] == []
    assert result.report["property_counts"]["imputed"] == 0


@pytest.mark.parametrize("relative", ROUND_TRIP)
def test_existing_round_trip_hash_is_unaffected_by_the_refactor(relative: str) -> None:
    """No behaviour change (plan P2): `build_strict` must still round-trip
    every existing gold fixture after the `_build_raw` extraction."""
    from unflatten.ast.hashing import ast_hash

    canonical = _load(relative)
    result = _build(canonical)
    assert result.issues == ()
    assert ast_hash(result.ast) == ast_hash(canonical)
