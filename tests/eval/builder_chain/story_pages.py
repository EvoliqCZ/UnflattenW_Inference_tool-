"""Page builders and build injections shared by `test_run` and `test_run_multipage`; neither
is imported here, so each of the two runs alone."""

from __future__ import annotations

import pytest

from tests.eval.builder_chain import test_layout_expert_merge as tl
from unflatten.ast.canonicalizer import canonicalize
from unflatten.eval.builder_chain import gold, run

#: a footer or header "text" that becomes a paragraph holding only a page number field
PAGE_FIELD = "{page}"


def box(top: int) -> tuple[int, int, int, int]:
    return (tl.X0, top, tl.X1, top + 40_000)


def edge_page(
    ordinal, *, header=(), body=(), footer=(), header_image_top=None, body_image_top=None,
    after_mpt=None, footer_image_top=None,
):
    """(hypothesis, boxes) of one page; `header`/`body`/`footer` are `(text, box top ppm)`
    pairs, one paragraph each. `header_image_top` puts the corpus image paragraph first in the
    header; `body_image_top` puts a paragraph holding only that picture first in the body,
    `footer_image_top` one in the footer. A page has one picture. The text `PAGE_FIELD` makes a
    paragraph that holds only a page number field.
    `after_mpt`: text -> the paragraph's space after."""
    raw = tl._raw("visual_v1/valid/header_footer_default.json")
    section = raw["sections"][0]
    template = section["children"][0]

    def paragraphs(prefix, items):
        out = [
            tl._paragraph(f"{prefix}p{i}", f"{prefix}r{i}", text, template)
            for i, (text, _) in enumerate(items)
        ]
        for i, (text, _) in enumerate(items):
            if text == PAGE_FIELD:
                out[i]["children"] = [{"id": f"{prefix}r{i}", "type": "field",
                                       "field_type": "page"}]
        return out

    head = paragraphs("h", header)
    main = paragraphs("b", body)
    foot = paragraphs("f", footer)
    tops = {text: top for text, top in (*header, *body, *footer)}
    image_top = next(
        (t for t in (body_image_top, header_image_top, footer_image_top) if t is not None), None
    )
    if image_top is not None:
        image = tl._raw("valid/inline_image_with_resource.json")
        raw["resources"] = image["resources"]
        picture = {**image["sections"][0]["children"][0], "id": "ip"}
        alone = {**picture, "children": picture["children"][1:]}
        if body_image_top is not None:
            main.insert(0, alone)
            tops[""] = image_top
        elif header_image_top is not None:
            head.insert(0, picture)
            tops["See figure: "] = image_top
        else:
            foot.insert(0, alone)
            tops[""] = image_top
    for paragraph in (*head, *main):
        space = (after_mpt or {}).get(paragraph["children"][0].get("text"))
        if space is not None:
            paragraph["layout"]["spacing"]["after_mpt"] = space
    section["children"] = main
    for key, kind, children in (
        ("headers", "header", head), ("footers", "footer", foot)
    ):
        section[key] = (
            [{"id": kind, "type": kind, "kind": "default", "children": children}]
            if children else []
        )
    hypothesis = gold.gold_page(canonicalize(raw), ordinal=ordinal)
    boxes = {}
    for root in hypothesis.sections:
        for node in tl._walk(root):
            if node.node_type == "paragraph":
                text = "".join(r.text or "" for r in node.children if r.node_type == "run")
                if any(r.node_type == "field" for r in node.children):
                    text = PAGE_FIELD
                boxes[node.local_id] = box(tops[text])
            elif node.node_type == "inline_image":
                boxes[node.local_id] = box(image_top)
        for node in root.children:
            if node.node_type in ("header", "footer"):  # as on real pages: a region of its own
                inner = [boxes[c.local_id] for c in node.children]
                boxes[node.local_id] = (
                    tl.X0, min(b[1] for b in inner), tl.X1, max(b[3] for b in inner),
                )
    return hypothesis, boxes


def tokens_per_run(monkeypatch, tokens: int) -> None:
    monkeypatch.setattr(
        run.sb, "run_token_counts",
        lambda page, parser_ids, vocabulary: dict.fromkeys(parser_ids.values(), tokens),
    )


def fail_builds(monkeypatch: pytest.MonkeyPatch, *, calls_to_fail: set[int]) -> list[int]:
    """Spy on `ab.build_strict`: the n-th call (1-based) in `calls_to_fail`
    returns a `failed` BuildResult; the others run the real builder."""
    real_build = run.ab.build_strict
    calls: list[int] = []

    def build(document, **kwargs):
        calls.append(len(calls) + 1)
        if calls[-1] in calls_to_fail:
            return run.ab.BuildResult(
                status="failed", ast=None,
                issues=(run.ab.BuilderIssue(
                    "UNRESOLVED_REQUIRED_PROPERTY", "section", "/layout/repeat_header", None),),
            )
        return real_build(document, **kwargs)

    monkeypatch.setattr(run.ab, "build_strict", build)
    return calls


def assembly_violation_once(monkeypatch) -> list[int]:
    real_assemble = run.assemble
    calls: list[int] = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise run.AssemblyInvariantViolation("text", "the story move lost text")
        return real_assemble(*args, **kwargs)

    monkeypatch.setattr(run, "assemble", flaky)
    return calls


def raise_value_error_on_build(monkeypatch, *, calls_to_fail: set[int]) -> list[int]:
    real = run.ab.build_strict
    calls: list[int] = []

    def build(document, **kwargs):
        calls.append(1)
        if len(calls) in calls_to_fail:
            raise ValueError(f"Amber lantern {len(calls)}")
        return real(document, **kwargs)

    monkeypatch.setattr(run.ab, "build_strict", build)
    return calls
