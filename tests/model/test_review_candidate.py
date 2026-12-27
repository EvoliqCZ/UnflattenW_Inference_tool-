"""Review Candidate (RFC004 §33.7, design §2.5, T7b of
`spec-ast-builder-t5-promotion` P4).

`build_review_candidate` walks the same `_build_raw` path as `build_strict`
(same derivations, same binder, same required-property gate) but is never
gated on its issues and is never canonicalized: every
`UNRESOLVED_REQUIRED_PROPERTY` whose `default_policy.lookup(...)` allows
imputation gets its §43 default written in; everything else -- including
`/resource_ref`/`/note_id` abstentions, which `default_policy` has no record
for at all -- stays in `unresolved` (design §2.5, plan P4)."""

from __future__ import annotations

import ast as pyast
import re
from pathlib import Path

import pytest

from tests.model.test_ast_builder import _load, _nodes_by_id, _strip, gold_page
from tests.model.test_builder_report import ALL_FIXTURES
from unflatten.assembly import policy as pol
from unflatten.assembly.assemble import assemble
from unflatten.model import ast_builder as ab
from unflatten.model import default_policy as dp
from unflatten.model import resource_binder as rb
from unflatten.model import review_candidate as rc

_AST_BUILDER_PATH = Path(ab.__file__)


def _document(canonical: dict, page=None):
    return assemble(
        [page if page is not None else gold_page(canonical)],
        pol.POLICY_B0,
        profile=canonical["profile"],
    )


def _review(canonical: dict, page=None) -> rc.ReviewCandidateResult:
    document = _document(canonical, page)
    return rc.build_review_candidate(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )


def test_review_candidate_imputes_exactly_one_default_for_stripped_bold() -> None:
    canonical = _load("valid/minimal_paragraph.json")  # exactly one run
    page = _strip(gold_page(canonical), "run", "/style/bold")

    result = _review(canonical, page)

    imputations = result.document["imputations"]
    bold_rows = [r for r in imputations if r["pointer"] == "/style/bold"]
    assert len(bold_rows) == 1
    assert bold_rows[0]["default_value"] is False
    assert bold_rows[0]["default_source"] == "RFC001 §43 v0.1-1"
    assert bold_rows[0]["reason_code"] == "imputed_profile_default"
    assert not any(r["pointer"] == "/style/bold" for r in result.document["unresolved"])


def test_review_candidate_image_without_bytes_leaves_resource_ref_unresolved() -> None:
    canonical = _load("valid/inline_image_with_resource.json")

    result = _review(canonical)

    resource_rows = [r for r in result.document["unresolved"] if r["pointer"] == "/resource_ref"]
    assert len(resource_rows) == 1
    assert resource_rows[0]["code"] == rb.RESOURCE_SLOT_UNRESOLVED
    assert not any(r["pointer"] == "/style/bold" for r in result.document["imputations"])
    assert not result.document["imputations"]


def test_review_candidate_missing_font_size_stays_unresolved() -> None:
    canonical = _load("valid/mixed_run_styles.json")
    page = _strip(gold_page(canonical), "run", "/style/font_size_mpt")

    result = _review(canonical, page)

    assert any(
        r["pointer"] == "/style/font_size_mpt" for r in result.document["unresolved"]
    )
    assert not any(
        r["pointer"] == "/style/font_size_mpt" for r in result.document["imputations"]
    )


def test_review_candidate_stripped_tabs_container_is_not_imputed() -> None:
    canonical = _load("valid/paragraph_with_tabs_and_line_break.json")
    page = _strip(gold_page(canonical), "paragraph", "/layout/tabs")

    result = _review(canonical, page)

    assert any(r["pointer"] == "/layout/tabs" for r in result.document["unresolved"])
    assert not any(r["pointer"] == "/layout/tabs" for r in result.document["imputations"])


@pytest.mark.parametrize("relative", ALL_FIXTURES)
def test_review_candidate_wrapper_validates_against_schema_on_every_fixture(
    relative: str,
) -> None:
    canonical = _load(relative)

    result = _review(canonical)

    rc.validate_review_candidate(result.document)


def test_review_candidate_schema_rejects_an_ast_hash_field() -> None:
    canonical = _load("valid/minimal_paragraph.json")
    doc = dict(_review(canonical).document)
    doc["ast_hash"] = "sha256:" + "ab" * 32

    with pytest.raises(rc.ReviewCandidateInvalid):
        rc.validate_review_candidate(doc)


def test_review_candidate_schema_requires_authoritative_false() -> None:
    canonical = _load("valid/minimal_paragraph.json")
    doc = dict(_review(canonical).document)
    doc["authoritative"] = True

    with pytest.raises(rc.ReviewCandidateInvalid):
        rc.validate_review_candidate(doc)


def test_review_candidate_matches_raw_tree_when_nothing_is_missing() -> None:
    """Design §2.5: no canonicalization, so `b<n>` ids and adjacent runs
    stay exactly as `_build_raw` produced them -- proven by comparing the
    candidate to `_build_raw`'s own tree for a fixture with nothing missing
    (`imputations` is therefore empty too)."""
    canonical = _load("valid/mixed_run_styles.json")
    document = _document(canonical)
    raw = ab._build_raw(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )

    result = rc.build_review_candidate(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )

    assert result.document["candidate"] == raw.tree
    assert not result.document["imputations"]
    candidate_nodes = _nodes_by_id(result.document["candidate"]).values()
    assert all(re.match(r"^b\d+$", node["id"]) for node in candidate_nodes)


def test_review_candidate_builder_report_hash_equals_strict_report_hash() -> None:
    canonical = _load("valid/minimal_paragraph.json")
    document = _document(canonical)

    strict = ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )
    result = rc.build_review_candidate(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )

    assert result.document["builder_report_hash"] == strict.report["report_hash"]


def test_ast_builder_module_does_not_import_default_policy() -> None:
    """R1 (design §2.5 D1): the strict path must never be able to reach a
    default value. Half of the guard: a static check that `ast_builder.py`
    has no import naming `default_policy` at all, direct or `from`."""
    tree = pyast.parse(_AST_BUILDER_PATH.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in pyast.walk(tree):
        if isinstance(node, pyast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, pyast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(alias.name for alias in node.names)
    assert not any("default_policy" in name for name in names), (
        f"ast_builder.py must not import default_policy, found: {names}"
    )


@pytest.mark.parametrize("relative", ALL_FIXTURES)
def test_build_strict_never_calls_default_policy_lookup(
    relative: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1, the other half: even with `default_policy.lookup` wired to raise,
    `build_strict` must reach the exact same outcome on every fixture --
    proof that the strict path never calls it, transitively or not."""
    canonical = _load(relative)
    document = _document(canonical)
    baseline = ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )

    def _raise(node_type: str, pointer: str) -> None:
        raise AssertionError("default_policy.lookup must never be called from build_strict")

    monkeypatch.setattr(dp, "lookup", _raise)
    document = _document(canonical)
    guarded = ab.build_strict(
        document,
        profile=canonical["profile"],
        ast_version=canonical["ast_version"],
        document_id=canonical["document_id"],
    )

    assert guarded.status == baseline.status
    assert {(i.code, i.node_type, i.pointer) for i in guarded.issues} == {
        (i.code, i.node_type, i.pointer) for i in baseline.issues
    }


def test_review_candidate_never_imputes_builder_pointers() -> None:
    """R8: `/resource_ref` and `/note_id` are the builder's own, never a
    default's -- `default_policy` has no record for either, so they must
    never appear as an `imputations` row, and (the sharper guard) never get
    a SECOND, independent `UNRESOLVED_REQUIRED_PROPERTY` report alongside
    their own dedicated issue code (would follow if `ast_builder
    ._BUILDER_POINTERS` stopped excluding them)."""
    canonical = _load("valid/inline_image_with_resource.json")

    result = _review(canonical)

    assert not any(
        row["pointer"] in ("/resource_ref", "/note_id") for row in result.document["imputations"]
    )
    assert not any(
        row["pointer"] == "/resource_ref" and row["code"] == ab.UNRESOLVED_REQUIRED_PROPERTY
        for row in result.document["unresolved"]
    )
