"""`builder_chain.page_number_fields` -- the opt-in post-assembly chain
policy that replaces literal page-number text in header/footer paragraphs
with `field` nodes.

Profile finding (owner brief item): `field` is a `word-visual-v1`+ node
type, and `run._V1_NODE_TYPES` already includes `header`/`footer`
themselves -- so ANY page whose model output contains a header/footer
story is already resolved to `word-visual-v1`+ by `run.model_profile_for`
BEFORE this policy ever runs. The `BASE_PROFILE` refusal below is
therefore a real, tested guard, but it is DEFENSIVE for this policy: in
the real `run.process_model_page` pipeline it can never fire, because a
`word-core-v0` page never has a header/footer story to examine in the
first place. `autolink.v0` does not have this property (see its own test
module): a plain body run can carry a URL on an otherwise `word-core-v0`
page, so its refusal path is live.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

from tests.assembly.test_assemble import PROFILE, N, P, R, S, page
from unflatten.assembly import assemble as asm
from unflatten.assembly import policy as pol
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import gold
from unflatten.eval.builder_chain import page_number_fields as pnf
from unflatten.model import ast_builder as ab

_POLICY_RECORD_SHA256 = "3565650c396d82fe6f7290318926b6fc9684c924b2b14667aba85047537c0b85"

GOLD_FIXTURE = "visual_v1/valid/header_footer_default.json"


def _story(story_type, *texts):
    return N(story_type, tuple(P(R(t)) for t in texts))


def _assemble(*pages):
    return asm.assemble(list(pages), pol.POLICY_B0, profile=PROFILE)


def _footer_document(text):
    return _assemble(page(0, S(_story("footer", text), P(R("body")))))


def _counts(counts):
    return {k: n for k, n in counts.items() if n}


def _footer_children(document):
    footer = next(s for s in document.stories if s.node.node_type == "footer")
    return footer.node.children[0].children


# --- record --------------------------------------------------------------------------


def test_policy_status_is_ratified():
    assert pnf.POLICY_ID == "page-number-fields.v0"
    assert pnf.policy_record()["status"] == "RATIFIED"
    assert pnf.ERRATUM == "docs/rfc/RFC004-ERRATA-009.md"
    assert pnf.COUNT_PREFIX == "page_number_fields:"
    assert pnf.BASE_PROFILE == "word-core-v0"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(pnf.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


# --- matching ------------------------------------------------------------------------


def test_apply_bare_number_becomes_one_page_field():
    document = _footer_document("3")
    edited, counts = pnf.apply(document, profile=PROFILE)
    children = _footer_children(edited)
    assert [(c.node_type, dict(c.typed)) for c in children] == [("field", {"/field_type": "page"})]
    assert _counts(counts) == {"page_number_fields:paragraphs_rewritten": 1,
                                "page_number_fields:page_fields": 1}


def test_apply_page_n_of_m_becomes_two_fields_and_literal_runs():
    document = _footer_document("Page 3 of 12")
    edited, counts = pnf.apply(document, profile=PROFILE)
    children = _footer_children(edited)
    assert [c.node_type for c in children] == ["run", "field", "run", "field"]
    assert children[0].text == "Page "
    assert dict(children[1].typed) == {"/field_type": "page"}
    assert children[2].text == " of "
    assert dict(children[3].typed) == {"/field_type": "num_pages"}
    assert _counts(counts) == {"page_number_fields:paragraphs_rewritten": 1,
                                "page_number_fields:page_fields": 1,
                                "page_number_fields:numpages_fields": 1}


def test_apply_strana_n_z_m():
    document = _footer_document("Strana 3 z 12")
    edited, _ = pnf.apply(document, profile=PROFILE)
    children = _footer_children(edited)
    assert [c.node_type for c in children] == ["run", "field", "run", "field"]
    assert children[0].text == "Strana "
    assert children[2].text == " z "


def test_apply_literal_split_across_two_original_runs_keeps_each_runs_style():
    footer = N("footer", (P(R("Pa", typed={"/style/bold": False}),
                             R("ge 3", typed={"/style/bold": True})),))
    document = _assemble(page(0, S(footer, P(R("body")))))
    edited, _ = pnf.apply(document, profile=PROFILE)
    children = _footer_children(edited)
    assert [(c.node_type, c.text, dict(c.typed)) for c in children] == [
        ("run", "Pa", {"/style/bold": False}),
        ("run", "ge ", {"/style/bold": True}),
        ("field", None, {"/field_type": "page"}),
    ]


# --- scope: never body, never a paragraph with any other content ---------------------


def test_apply_body_paragraph_is_never_touched():
    document = _assemble(page(0, S(_story("footer", "3"), P(R("3")))))
    body = document.sections[0].children[0]
    edited, _ = pnf.apply(document, profile=PROFILE)
    assert edited.sections[0].children[0] is body


def test_apply_non_matching_footer_text_is_untouched():
    document = _footer_document("Page footer")
    edited, counts = pnf.apply(document, profile=PROFILE)
    assert edited is document
    assert _counts(counts) == {}


def test_apply_paragraph_with_non_run_child_is_untouched():
    footer = N("footer", (N("paragraph", (R("3"), N("tab"))),))
    document = _assemble(page(0, S(footer, P(R("body")))))
    edited, counts = pnf.apply(document, profile=PROFILE)
    assert edited is document
    assert _counts(counts) == {}


# --- profile refusal (defensive; see module docstring) --------------------------------


def test_apply_on_base_profile_counts_skipped_profile_and_touches_nothing():
    document = _footer_document("3")
    edited, counts = pnf.apply(document, profile=pnf.BASE_PROFILE)
    assert edited is document
    assert _counts(counts) == {"page_number_fields:skipped_profile": 1}


# --- idempotent ------------------------------------------------------------------------


def test_apply_is_idempotent():
    document = _footer_document("Page 3 of 12")
    once, _ = pnf.apply(document, profile=PROFILE)
    twice, counts = pnf.apply(once, profile=PROFILE)
    assert twice is once
    assert _counts(counts) == {}


# --- end to end: strict build ----------------------------------------------------------


def test_apply_and_build_strict_gold_footer_rewritten_to_a_real_page_field():
    canonical = gold.load(GOLD_FIXTURE)
    document = asm.assemble(
        [gold.gold_page(canonical)], pol.POLICY_B0, profile=canonical["profile"]
    )
    footer = next(s for s in document.stories if s.node.node_type == "footer")
    para = footer.node.children[0]
    run = para.children[0]
    new_para = dataclasses.replace(para, children=(dataclasses.replace(run, text="Page 3 of 12"),))
    new_footer_node = dataclasses.replace(footer.node, children=(new_para,))
    stories = tuple(
        dataclasses.replace(s, node=new_footer_node) if s is footer else s for s in document.stories
    )
    document = dataclasses.replace(document, stories=stories)

    edited, counts = pnf.apply(document, profile=canonical["profile"])
    assert _counts(counts) == {"page_number_fields:paragraphs_rewritten": 1,
                                "page_number_fields:page_fields": 1,
                                "page_number_fields:numpages_fields": 1}
    built = ab.build_strict(
        edited, profile=canonical["profile"], ast_version="0.1.0", document_id="d"
    )
    assert built.status == "built", built.issues
    footer_children = built.ast["sections"][0]["footers"][0]["children"][0]["children"]
    assert [c["type"] for c in footer_children] == ["run", "field", "run", "field"]
    assert footer_children[0]["text"] == "Page "
    assert footer_children[0]["style"]["font_family"] == "Arial"  # the original run's style
    assert footer_children[1]["field_type"] == "page"
    assert footer_children[2]["text"] == " of "
    assert footer_children[3]["field_type"] == "num_pages"


# --- provably failable: one mutant per load-bearing rule -------------------------------

_MUTANTS = {
    # rule: only a paragraph whose children are ALL runs is a candidate
    "M-any-child-allowed": (
        "    if not runs or any(child.node_type != \"run\" for child in runs):\n"
        "        return node\n",
        "    if not runs:\n        return node\n",
    ),
    # rule: the first produced piece keeps the original runs' sources, not every piece
    "M-sources-duplicated": (
        "                sources = all_sources if not placed_sources else ()\n"
        "                placed_sources = placed_sources or bool(all_sources)\n"
        "                out.append(dataclasses.replace(\n"
        "                    run,\n"
        "                    assembled_id=f\"{paragraph.assembled_id}.pnf{next(counter)}\",\n"
        "                    text=full_text[piece_start:piece_end],\n"
        "                    sources=sources,\n"
        "                ))",
        "                out.append(dataclasses.replace(\n"
        "                    run,\n"
        "                    assembled_id=f\"{paragraph.assembled_id}.pnf{next(counter)}\",\n"
        "                    text=full_text[piece_start:piece_end],\n"
        "                    sources=all_sources,\n"
        "                ))",
    ),
}


def _mutant(name):
    import types

    source = Path(pnf.__file__).read_text()
    context, replacement = _MUTANTS[name]
    assert source.count(context) == 1, f"{name}: context not unique in the real module"
    mutated = source.replace(context, replacement)
    assert mutated != source, f"{name}: mutation not applied"
    module = types.ModuleType("page_number_fields_mutant_" + name.replace("-", "_"))
    module.__file__ = pnf.__file__
    exec(compile(mutated, pnf.__file__, "exec"), module.__dict__)
    return module


def test_mutant_any_child_allowed_rewrites_a_paragraph_with_a_tab():
    footer = N("footer", (N("paragraph", (R("3"), N("tab"))),))
    document = _assemble(page(0, S(footer, P(R("body")))))
    edited, _ = _mutant("M-any-child-allowed").apply(document, profile=PROFILE)
    assert edited is not document


def test_mutant_sources_duplicated_owns_the_same_source_twice():
    document = _footer_document("Page 3 of 12")
    edited, _ = _mutant("M-sources-duplicated").apply(document, profile=PROFILE)
    children = _footer_children(edited)
    literal_sources = [c.sources for c in children if c.node_type == "run"]
    assert literal_sources[0] and literal_sources[0] == literal_sources[1]
