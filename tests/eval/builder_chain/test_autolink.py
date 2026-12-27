"""`builder_chain.autolink` -- the opt-in post-assembly chain policy that
turns a URL/e-mail span inside a run into a `hyperlink` node.

Profile finding (owner brief item): unlike `page_number_fields` (scoped to
header/footer, which already forces `word-visual-v1`+ before this policy
ever runs), `autolink` scans every run in the WHOLE document, including
body paragraphs on an otherwise plain page. A page that predicted no v1
node type at all is fixed at `word-core-v0` (`run.model_profile_for`), and
a body run there can perfectly well carry a URL. Inserting a `hyperlink`
into such a page would build a `V1_FEATURE_IN_V0_PROFILE` refusal, so this
refusal path IS live in the real pipeline, unlike `page_number_fields`'s."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

from tests.assembly.test_assemble import PROFILE, N, P, R, S, page
from unflatten.assembly import assemble as asm
from unflatten.assembly import policy as pol
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import autolink as al
from unflatten.eval.builder_chain import gold
from unflatten.model import ast_builder as ab

GOLD_FIXTURE = "valid/minimal_paragraph.json"  # word-core-v0: proves BASE_PROFILE refusal is real

_POLICY_RECORD_SHA256 = "eeaaf6e8aff874a2cd4b5df8ffda0091a86060a57b097d88951c16d452751ec6"


def _assemble(*pages):
    return asm.assemble(list(pages), pol.POLICY_B0, profile=PROFILE)


def _body_document(text, *, style=None):
    return _assemble(page(0, S(P(R(text, typed=style or {})))))


def _counts(counts):
    return {k: n for k, n in counts.items() if n}


def _body_children(document):
    return document.sections[0].children[0].children


# --- record --------------------------------------------------------------------------


def test_policy_status_is_ratified():
    assert al.POLICY_ID == "autolink.v0"
    assert al.policy_record()["status"] == "RATIFIED"
    assert al.ERRATUM == "docs/rfc/RFC004-ERRATA-009.md"
    assert al.COUNT_PREFIX == "autolink:"
    assert al.BASE_PROFILE == "word-core-v0"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(al.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


# --- matching ------------------------------------------------------------------------


def test_apply_url_becomes_a_hyperlink_node():
    document = _body_document("see https://example.com/x for details")
    edited, counts = al.apply(document, profile=PROFILE)
    children = _body_children(edited)
    assert [c.node_type for c in children] == ["run", "hyperlink", "run"]
    assert children[0].text == "see "
    assert dict(children[1].typed) == {
        "/target/kind": "external", "/target/uri": "https://example.com/x"
    }
    assert children[1].children[0].text == "https://example.com/x"
    assert children[2].text == " for details"
    assert _counts(counts) == {"autolink:urls_linked": 1}


def test_apply_www_url_gets_an_http_prefixed_target_but_unchanged_visible_text():
    document = _body_document("visit www.example.com now")
    edited, _ = al.apply(document, profile=PROFILE)
    hyperlink = _body_children(edited)[1]
    assert hyperlink.children[0].text == "www.example.com"
    assert dict(hyperlink.typed)["/target/uri"] == "http://www.example.com"


def test_apply_email_becomes_a_mailto_hyperlink():
    document = _body_document("contact a.b+tag@example.co.uk please")
    edited, counts = al.apply(document, profile=PROFILE)
    children = _body_children(edited)
    assert [c.node_type for c in children] == ["run", "hyperlink", "run"]
    assert dict(children[1].typed) == {
        "/target/kind": "email", "/target/uri": "mailto:a.b+tag@example.co.uk"
    }
    assert _counts(counts) == {"autolink:emails_linked": 1}


def test_apply_trims_trailing_sentence_punctuation():
    document = _body_document("see http://x.example.com/page.")
    edited, _ = al.apply(document, profile=PROFILE)
    children = _body_children(edited)
    assert children[1].children[0].text == "http://x.example.com/page"
    assert children[2].text == "."


def test_apply_two_urls_in_one_run_both_linked():
    document = _body_document("http://a.example and http://b.example")
    edited, counts = al.apply(document, profile=PROFILE)
    children = _body_children(edited)
    assert [c.node_type for c in children] == ["hyperlink", "run", "hyperlink"]
    assert children[0].children[0].text == "http://a.example"
    assert children[2].children[0].text == "http://b.example"
    assert _counts(counts) == {"autolink:urls_linked": 2}


def test_apply_keeps_the_original_runs_style_on_every_piece():
    document = _body_document("see https://example.com now", style={"/style/bold": True})
    edited, _ = al.apply(document, profile=PROFILE)
    children = _body_children(edited)
    assert dict(children[0].typed) == {"/style/bold": True}
    assert dict(children[1].children[0].typed) == {"/style/bold": True}
    assert dict(children[2].typed) == {"/style/bold": True}


def test_apply_no_match_is_untouched():
    document = _body_document("no links here")
    edited, counts = al.apply(document, profile=PROFILE)
    assert edited is document
    assert _counts(counts) == {}


def test_apply_bare_domain_without_scheme_or_www_is_not_linked():
    document = _body_document("visit example.com today")
    edited, counts = al.apply(document, profile=PROFILE)
    assert edited is document
    assert _counts(counts) == {}


def test_apply_never_relinks_inside_an_existing_hyperlink():
    hyperlink = N("hyperlink", (R("http://a.example"),),
                  typed={"/target/kind": "external", "/target/uri": "http://a.example"})
    document = _assemble(page(0, S(P(hyperlink))))
    edited, counts = al.apply(document, profile=PROFILE)
    assert edited is document
    assert _counts(counts) == {}


# --- profile refusal: live in production for this policy -------------------------------


def test_apply_on_base_profile_counts_skipped_profile_and_touches_nothing():
    document = _body_document("see https://example.com now")
    edited, counts = al.apply(document, profile=al.BASE_PROFILE)
    assert edited is document
    assert _counts(counts) == {"autolink:skipped_profile": 1}


# --- idempotent ------------------------------------------------------------------------


def test_apply_is_idempotent():
    document = _body_document("see https://example.com now")
    once, _ = al.apply(document, profile=PROFILE)
    twice, counts = al.apply(once, profile=PROFILE)
    assert twice is once
    assert _counts(counts) == {}


# --- end to end: strict build ----------------------------------------------------------


def test_apply_and_build_strict_produces_a_real_hyperlink_and_relationship():
    """`GOLD_FIXTURE` is `word-core-v0` (no v1 feature at all), so this also
    demonstrates that `hyperlink` needs a v1+ profile: the caller must pass
    `profile="word-visual-v1"` to both `apply` and `build_strict`, matching
    what `run.model_profile_for` would resolve for a page that predicted a
    URL run and nothing else v1 -- it would NOT resolve v1 on its own,
    which is exactly why `apply`'s `BASE_PROFILE` refusal exists."""
    canonical = gold.load(GOLD_FIXTURE)
    document = asm.assemble(
        [gold.gold_page(canonical)], pol.POLICY_B0, profile=canonical["profile"]
    )
    para = document.sections[0].children[0]
    run = para.children[0]
    new_para = dataclasses.replace(
        para, children=(dataclasses.replace(run, text="see https://example.com now"),)
    )
    document = dataclasses.replace(
        document, sections=(dataclasses.replace(document.sections[0], children=(new_para,)),)
    )

    edited, counts = al.apply(document, profile="word-visual-v1")
    assert _counts(counts) == {"autolink:urls_linked": 1}
    built = ab.build_strict(edited, profile="word-visual-v1", ast_version="0.1.0", document_id="d")
    assert built.status == "built", built.issues
    children = built.ast["sections"][0]["children"][0]["children"]
    assert [c["type"] for c in children] == ["run", "hyperlink", "run"]
    assert children[0]["text"] == "see "
    assert children[1]["target"] == {"kind": "external", "uri": "https://example.com"}
    assert children[1]["children"][0]["type"] == "run"
    assert children[1]["children"][0]["text"] == "https://example.com"
    assert children[1]["children"][0]["style"]["font_family"] == "Arial"
    assert children[2]["text"] == " now"


# --- provably failable: one mutant per load-bearing rule -------------------------------


_MUTANTS = {
    # rule: never re-enter an existing hyperlink's children
    "M-relinks-inside-hyperlink": (
        "    child_in_hyperlink = in_hyperlink or node.node_type == \"hyperlink\"\n",
        "    child_in_hyperlink = in_hyperlink\n",
    ),
    # rule: trailing punctuation is trimmed off the match
    "M-no-trailing-trim": (
        "def _trim_trailing(text: str, start: int, end: int) -> int:\n"
        "    while end > start and text[end - 1] in _TRAILING_PUNCT:\n"
        "        end -= 1\n"
        "    return end\n",
        "def _trim_trailing(text: str, start: int, end: int) -> int:\n"
        "    return end\n",
    ),
}


def _mutant(name):
    import types

    source = Path(al.__file__).read_text()
    context, replacement = _MUTANTS[name]
    assert source.count(context) == 1, f"{name}: context not unique in the real module"
    mutated = source.replace(context, replacement)
    assert mutated != source, f"{name}: mutation not applied"
    module = types.ModuleType("autolink_mutant_" + name.replace("-", "_"))
    module.__file__ = al.__file__
    exec(compile(mutated, al.__file__, "exec"), module.__dict__)
    return module


def test_mutant_relinks_inside_hyperlink_double_wraps():
    hyperlink = N("hyperlink", (R("http://a.example"),),
                  typed={"/target/kind": "external", "/target/uri": "http://a.example"})
    document = _assemble(page(0, S(P(hyperlink))))
    edited, counts = _mutant("M-relinks-inside-hyperlink").apply(document, profile=PROFILE)
    assert edited is not document
    assert counts["autolink:urls_linked"] == 1


def test_mutant_no_trailing_trim_swallows_the_full_stop():
    document = _body_document("see http://x.example.com/page.")
    edited, _ = _mutant("M-no-trailing-trim").apply(document, profile=PROFILE)
    children = _body_children(edited)
    assert children[-1].children[0].text.endswith(".")
