from __future__ import annotations

from typing import Any

# The preorder walk is imported from the canonicalizer (the module that
# DEFINES it) rather than re-derived here, so the two cannot diverge.
# `_child_lists` is the word-visual-v1 shape: a section owns
# `headers`/`footers`/`children`, and the note stories hang off the
# document root — a node-type -> single-children-key mapping cannot
# express either, which is why the stories used to produce no events.
from unflatten.ast.canonicalizer import _NOTE_KEYS as NOTE_KEYS
from unflatten.ast.canonicalizer import _child_lists as child_lists


_OPEN_VISIBLE_EVENT: dict[str, str] = {
    "tab": "TAB",
    "line_break": "LINE_BREAK",
    "page_break": "PAGE_BREAK_EXPLICIT",
    "column_break": "COLUMN_BREAK_EXPLICIT",
}

_CLOSE_VISIBLE_EVENT: dict[str, str] = {
    "paragraph": "PARAGRAPH_END",
    "cell": "CELL_END",
    "row": "ROW_END",
    "section": "SECTION_END",
}

#: DEC-043 §1: node types that are transparent to the derived event
#: streams -- visited (their children are walked) but never themselves
#: opened/closed/added to `node_order`. `hyperlink` is the only one today;
#: growing this set flattens another container type the same way.
_TRANSPARENT_CONTAINER_TYPES: frozenset[str] = frozenset({"hyperlink"})


def derive_event_streams(ast: dict[str, Any]) -> dict[str, Any]:
    """Derive streams A/B/E from a canonical AST in one preorder walk.

    Raises ``ValueError`` if the AST does not carry the canonical preorder
    ``n1..nN`` node ids (i.e. was not ``canonicalize()``d).
    """
    _assert_preorder_ids(ast)

    events: list[dict[str, Any]] = []
    node_order: list[str] = []
    node_types: list[str] = []
    parent_index: list[int] = []
    close_event_index: list[int] = []
    spans: list[dict[str, Any]] = []
    visible: list[dict[str, Any]] = []

    def open_node(node_id: str, node_type: str, parent_open_event: int) -> int:
        ordinal = len(node_order)
        node_order.append(node_id)
        node_types.append(node_type)
        parent_index.append(parent_open_event)
        close_event_index.append(-1)
        events.append(
            {"index": len(events), "op": "open", "node_id": node_id, "node_type": node_type}
        )
        return ordinal

    def close_node(ordinal: int, node_id: str, open_event: int) -> None:
        close_event_index[ordinal] = len(events)
        events.append(
            {"index": len(events), "op": "close", "node_id": node_id, "open_index": open_event}
        )

    def visit(node: dict[str, Any], parent_open_event: int) -> None:
        node_id: str = node["id"]
        node_type: str = node["type"]

        if node_type in _TRANSPARENT_CONTAINER_TYPES:
            # DEC-043 §1: flatten -- no open/close event, no node_order
            # slot, children reparent directly to this node's own parent.
            for children_key in child_lists(node):
                for child in node[children_key]:
                    visit(child, parent_open_event)
            return

        open_event = len(events)
        ordinal = open_node(node_id, node_type, parent_open_event)

        if node_type == "run" and node["text"]:
            text: str = node["text"]
            text_event_index = len(events)
            text_span_id = f"txt_{text_event_index}"
            events.append(
                {
                    "index": text_event_index,
                    "op": "text",
                    "node_id": node_id,
                    "text_span_id": text_span_id,
                }
            )
            spans.append(
                {
                    "text_span_id": text_span_id,
                    "node_id": node_id,
                    "text": text,
                    "start": 0,
                    "end": len(text),
                    "normalization": "NFC",
                }
            )
            visible.append(
                {
                    "index": len(visible),
                    "event": "RUN_TEXT",
                    "node_id": node_id,
                    "text_span_id": text_span_id,
                }
            )
        elif node_type in _OPEN_VISIBLE_EVENT:
            visible.append(
                {
                    "index": len(visible),
                    "event": _OPEN_VISIBLE_EVENT[node_type],
                    "node_id": node_id,
                }
            )

        for children_key in child_lists(node):
            for child in node[children_key]:
                visit(child, open_event)

        close_node(ordinal, node_id, open_event)

        if node_type in _CLOSE_VISIBLE_EVENT:
            visible.append(
                {
                    "index": len(visible),
                    "event": _CLOSE_VISIBLE_EVENT[node_type],
                    "node_id": node_id,
                }
            )

    doc_ordinal = open_node("doc", "document", -1)
    for root in document_roots(ast):
        visit(root, 0)
    close_node(doc_ordinal, "doc", 0)

    return {
        "structural": {
            "events": events,
            "node_order": node_order,
            "node_types": node_types,
            "parent_index": parent_index,
            "close_event_index": close_event_index,
        },
        "text": {"spans": spans, "visible_text_events": visible},
    }


def document_roots(ast: dict[str, Any]) -> list[dict[str, Any]]:
    """The document's root nodes in canonical preorder (RFC001 §35 step 5).

    Sections first, then the note stories in `footnotes`, `endnotes`
    order — the same order the canonicalizer numbers ids in, which the
    RFC004 §18.4 grammar also enforces on the token stream.
    """
    roots: list[dict[str, Any]] = list(ast.get("sections", []))
    for key in NOTE_KEYS:
        roots += list(ast.get(key) or [])
    return roots


def preorder_nodes(ast: dict[str, Any]):
    """Every id-carrying node of `ast` in canonical preorder.

    Excludes the synthesized `doc` root, which is not an AST node.
    """
    yield from _preorder(document_roots(ast))


def _assert_preorder_ids(ast: dict[str, Any]) -> None:
    counter = 0
    for node in preorder_nodes(ast):
        counter += 1
        expected = f"n{counter}"
        if node.get("id") != expected:
            raise ValueError(
                "derive_event_streams requires a canonicalize()d AST with preorder "
                f"n-ids: expected id {expected!r}, found {node.get('id')!r} — "
                "canonicalize the AST first (RFC001 §35 step 5)."
            )


def _preorder(nodes: list[dict[str, Any]]):
    for node in nodes:
        yield node
        for children_key in child_lists(node):
            yield from _preorder(node[children_key])
