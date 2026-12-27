"""`builder_chain.story_dedup` -- the opt-in post-assembly chain policy that
merges a page's extra header/footer stories of one type into the first one,
recomputes the story sets, keeps every child, touches nothing else, and
counts every edit.

Every multi-story document here is assembled by the REAL `assemble` from a
literal page (the assembler lifts every story root of a page into its own
`PageStory`; `derive_story_sets` folds them into one `default` story; the
builder then stamps `default` on each root -- the measured defect, step
80 000, 5 of 100 pages). The end-to-end test assembles a gold fixture that
carries one footer, duplicates its `PageStory` after assembly (canonicalize
refuses a duplicate in the JSON up front), and shows `build_strict` refuse
before `apply` and build after it."""

from __future__ import annotations

import dataclasses
import hashlib
import types
from pathlib import Path

import pytest

from tests.assembly.test_assemble import PROFILE, N, P, R, S, page
from unflatten.assembly import assemble as asm
from unflatten.assembly import policy as pol
from unflatten.assembly import stories as st
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import gold
from unflatten.eval.builder_chain import story_dedup as sd
from unflatten.model import ast_builder as ab

# Pinned SHA-256 of to_canonical_json(sd.policy_record()) with POLICY_STATUS
# == "RATIFIED" (owner 2026-09-26, RFC004-ERRATA-004 E5). Computed once;
# never derive it in the test. Ratification changed the status and therefore
# this pin -- on purpose.
_POLICY_RECORD_SHA256 = "53ae00e62eec80ecdf35bef3df436d04126c6ef7df6c30850d6fde59d19ce13c"

GOLD_FIXTURE = "visual_v1/valid/header_footer_default.json"


# --- document builders ------------------------------------------------------------

def _story(story_type, *texts, kind=None):
    return N(story_type, tuple(P(R(t)) for t in texts), typed={"/kind": kind} if kind else {})


def _assemble(*pages):
    return asm.assemble(list(pages), pol.POLICY_B0, profile=PROFILE)


def _two_footer_document():
    """One page: footers `a` and `b` (one paragraph each) and a body paragraph."""
    return _assemble(page(0, S(_story("footer", "a"), _story("footer", "b"), P(R("body")))))


def _stories(document, story_type=None):
    return [(s.page_ordinal, s.section_id, s.node.assembled_id) for s in document.stories
            if story_type is None or s.node.node_type == story_type]


def _sets(document):
    return [(s.section_id, s.story_type, s.pattern,
             [(d.kind, [n.assembled_id for n in d.nodes]) for d in s.stories])
            for s in document.story_sets]


def _text(node):
    return (node.text or "") + "".join(_text(c) for c in node.children)


def _counts(counts):
    return {k: n for k, n in counts.items() if n}


# --- record ------------------------------------------------------------------------

def test_policy_status_is_ratified():
    assert sd.policy_record()["status"] == "RATIFIED"
    assert sd.POLICY_ID == "story-kind-dedup.v0"
    assert sd.ERRATUM == "docs/rfc/RFC004-ERRATA-004.md"
    assert sd.COUNT_PREFIX == "story_dedup:"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(sd.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_story_types_match_the_assemblers():
    assert sd.STORY_TYPES == st._STORY_TYPES


# --- the defect, as the assembler produces it -----------------------------------------

def test_assembler_lifts_two_footers_of_one_page_into_one_default_story():
    document = _two_footer_document()
    assert _stories(document) == [(0, "a0", "a3"), (0, "a0", "a6")]
    assert _sets(document) == [("a0", "header", "all_equal", []),
                               ("a0", "footer", "all_equal", [("default", ["a3", "a6"])])]


# --- the merge --------------------------------------------------------------------------

def test_apply_two_footers_are_merged_into_the_first_with_both_children():
    document = _two_footer_document()
    edited, counts = sd.apply(document)
    assert _stories(edited) == [(0, "a0", "a3")]
    merged = edited.stories[0].node
    assert [c.assembled_id for c in merged.children] == ["a4", "a7"]
    assert _text(merged) == "ab"
    assert merged.sources == (document.stories[0].node.sources
                              + document.stories[1].node.sources)
    assert _sets(edited) == [("a0", "header", "all_equal", []),
                             ("a0", "footer", "all_equal", [("default", ["a3"])])]
    assert edited.story_sets[1].stories[0].nodes[0] is merged
    assert _counts(counts) == {"story_dedup:stories_merged": 1,
                               "story_dedup:children_moved": 1}


def test_apply_keeps_the_first_stories_typed_values_and_drops_the_others():
    document = _assemble(page(0, S(_story("footer", "a", kind="default"),
                                   _story("footer", "b", kind="first"), P(R("body")))))
    edited, _ = sd.apply(document)
    assert dict(edited.stories[0].node.typed) == {"/kind": "default"}


def test_apply_three_footers_count_every_removed_story_and_moved_child():
    document = _assemble(page(0, S(_story("footer", "a"), _story("footer", "b", "c"),
                                   _story("footer", "d"), P(R("body")))))
    edited, counts = sd.apply(document)
    assert len(edited.stories) == 1
    assert _text(edited.stories[0].node) == "abcd"
    assert _counts(counts) == {"story_dedup:stories_merged": 2,
                               "story_dedup:children_moved": 3}


def test_apply_headers_and_footers_are_merged_independently():
    document = _assemble(page(0, S(_story("header", "h1"), _story("header", "h2"),
                                   _story("footer", "f1"), _story("footer", "f2"),
                                   P(R("body")))))
    edited, counts = sd.apply(document)
    assert [(s.node.node_type, _text(s.node)) for s in edited.stories] == [
        ("header", "h1h2"), ("footer", "f1f2")]
    assert _counts(counts) == {"story_dedup:stories_merged": 2,
                               "story_dedup:children_moved": 2}


def test_apply_pages_are_merged_independently():
    """Page 0 carries two footers, page 1 one: only page 0 merges, and the
    rederived footer set sees page 0's merged content against page 1's."""
    document = _assemble(page(0, S(_story("footer", "a"), _story("footer", "b"), P(R("b0")))),
                         page(1, S(_story("footer", "c"), P(R("b1")))))
    assert len({s.section_id for s in document.stories}) == 1  # one assembled section
    edited, counts = sd.apply(document)
    assert [(s.page_ordinal, _text(s.node)) for s in edited.stories] == [(0, "ab"), (1, "c")]
    footer_set = next(s for s in edited.story_sets if s.story_type == "footer")
    assert footer_set.pages == (0, 1)
    assert [(d.kind, d.source_page, _text(d.nodes[0])) for d in footer_set.stories] == [
        ("default", 1, "c"), ("first", 0, "ab")]
    assert _counts(counts) == {"story_dedup:stories_merged": 1,
                               "story_dedup:children_moved": 1}


def test_apply_leaves_everything_but_stories_and_story_sets_the_same_object():
    document = _two_footer_document()
    edited, _ = sd.apply(document)
    for field in ("pages", "sections", "notes", "seam_decisions", "conflicts"):
        assert getattr(edited, field) is getattr(document, field), field


def test_apply_one_story_per_type_returns_the_same_object():
    document = _assemble(page(0, S(_story("header", "h"), _story("footer", "f"), P(R("body")))))
    edited, counts = sd.apply(document)
    assert edited is document
    assert _counts(counts) == {}


def test_apply_gold_page_is_untouched():
    canonical = gold.load(GOLD_FIXTURE)
    document = asm.assemble([gold.gold_page(canonical)], pol.POLICY_B0,
                            profile=canonical["profile"])
    assert len(document.stories) == 2  # one header, one footer
    edited, counts = sd.apply(document)
    assert edited is document and _counts(counts) == {}


def test_apply_is_idempotent():
    document = _assemble(page(0, S(_story("header", "h1"), _story("header", "h2"),
                                   _story("footer", "a"), _story("footer", "b"),
                                   _story("footer", "c"), P(R("body")))))
    once, _ = sd.apply(document)
    twice, counts = sd.apply(once)
    assert twice is once
    assert _counts(counts) == {}


# --- end to end: build_strict refuses before, builds after ------------------------------

def _duplicate_story(story, suffix="x"):
    """`story` again as a second lifted root with fresh assembled ids and
    fresh page pieces -- what the assembler lifts for a page that emitted
    the same footer twice."""
    def renumber(node):
        return dataclasses.replace(
            node, assembled_id=node.assembled_id + suffix,
            sources=tuple((o, local + suffix) for o, local in node.sources),
            children=tuple(renumber(c) for c in node.children),
        )
    return dataclasses.replace(story, node=renumber(story.node))


def _gold_document_with_two_footers():
    canonical = gold.load(GOLD_FIXTURE)
    document = asm.assemble([gold.gold_page(canonical)], pol.POLICY_B0,
                            profile=canonical["profile"])
    footer = next(s for s in document.stories if s.node.node_type == "footer")
    stories = (*document.stories, _duplicate_story(footer))
    return canonical, dataclasses.replace(
        document, stories=stories, story_sets=st.derive_story_sets(document.sections, stories))


def _build(canonical, document):
    return ab.build_strict(document, profile=canonical["profile"], ast_version="0.1.0",
                           document_id="d")


def test_build_strict_refuses_duplicate_story_kind_before_apply_and_builds_after():
    canonical, document = _gold_document_with_two_footers()
    refused = _build(canonical, document)
    assert refused.status == "failed"
    assert [i.detail for i in refused.issues if "DUPLICATE_STORY_KIND" in (i.detail or "")]

    edited, counts = sd.apply(document)
    assert _counts(counts) == {"story_dedup:stories_merged": 1,
                               "story_dedup:children_moved": 1}
    built = _build(canonical, edited)
    assert built.status == "built", built.issues
    footers = built.ast["sections"][0]["footers"]
    assert [f["kind"] for f in footers] == ["default"]
    gold_footer = canonical["sections"][0]["footers"][0]
    assert len(footers[0]["children"]) == 2 * len(gold_footer["children"])
    assert [h["kind"] for h in built.ast["sections"][0]["headers"]] == ["default"]


# --- provably failable: one mutant per rule --------------------------------------------

_MUTANTS = {
    # rule 1: the later stories' children move into the first
    "M-children-dropped": (
        "                children=node.children"
        " + tuple(c for s in extra for c in s.node.children),\n",
        "                children=node.children,\n",
    ),
    # rule 1: ... and their sources
    "M-sources-dropped": (
        "                sources=node.sources"
        " + tuple(src for s in extra for src in s.node.sources),\n",
        "                sources=node.sources,\n",
    ),
    # rule 1: the FIRST story is the one kept
    "M-last-kept": (
        "        first = document.stories[indices[0]]\n"
        "        extra = [document.stories[i] for i in indices[1:]]\n",
        "        first = document.stories[indices[-1]]\n"
        "        extra = [document.stories[i] for i in indices[:-1]]\n",
    ),
    # rule 2: the later stories leave `document.stories`
    "M-extra-kept": (
        "        removed.update(indices[1:])\n",
        "        removed.add(-1)\n",
    ),
    # rule 3: the story sets are rederived from the merged stories
    "M-stale-sets": (
        "        story_sets=st.derive_story_sets(document.sections, stories),\n",
        "        story_sets=document.story_sets,\n",
    ),
    # counts: one per removed story, not one per group
    "M-merged-count": (
        "        counts[COUNT_PREFIX + \"stories_merged\"] += len(extra)\n",
        "        counts[COUNT_PREFIX + \"stories_merged\"] += 1\n",
    ),
}


def _mutant(name):
    """The real module's source with one edit, executed as a fresh in-memory
    module; the module on disk is never touched."""
    source = Path(sd.__file__).read_text()
    context, replacement = _MUTANTS[name]
    assert source.count(context) == 1, f"{name}: context not unique in the real module"
    mutated = source.replace(context, replacement)
    assert mutated != source, f"{name}: mutation not applied"
    module = types.ModuleType("story_dedup_mutant_" + name.replace("-", "_"))
    module.__file__ = sd.__file__
    exec(compile(mutated, sd.__file__, "exec"), module.__dict__)
    return module


def test_mutant_children_dropped_loses_the_second_footers_text():
    edited, _ = _mutant("M-children-dropped").apply(_two_footer_document())
    assert _text(edited.stories[0].node) == "a"


def test_mutant_sources_dropped_leaves_the_removed_roots_piece_unowned():
    document = _two_footer_document()
    edited, _ = _mutant("M-sources-dropped").apply(document)
    assert edited.stories[0].node.sources == document.stories[0].node.sources


def test_mutant_last_kept_merges_into_the_second_footer():
    edited, _ = _mutant("M-last-kept").apply(_two_footer_document())
    assert _stories(edited) == [(0, "a0", "a6")]
    assert _text(edited.stories[0].node) == "ba"


def test_mutant_extra_kept_leaves_two_footers_in_the_stream():
    edited, _ = _mutant("M-extra-kept").apply(_two_footer_document())
    assert len(edited.stories) == 2


def test_mutant_stale_sets_still_reference_the_removed_root():
    edited, _ = _mutant("M-stale-sets").apply(_two_footer_document())
    assert _sets(edited)[1] == ("a0", "footer", "all_equal", [("default", ["a3", "a6"])])


def test_mutant_stale_sets_still_fails_build_strict():
    canonical, document = _gold_document_with_two_footers()
    edited, _ = _mutant("M-stale-sets").apply(document)
    assert _build(canonical, edited).status == "failed"


def test_mutant_merged_count_reports_groups_not_stories():
    document = _assemble(page(0, S(_story("footer", "a"), _story("footer", "b"),
                                   _story("footer", "c"), P(R("body")))))
    _, counts = _mutant("M-merged-count").apply(document)
    assert counts["story_dedup:stories_merged"] == 1


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_every_mutant_context_is_unique_in_the_real_module(name):
    source = Path(sd.__file__).read_text()
    assert source.count(_MUTANTS[name][0]) == 1
