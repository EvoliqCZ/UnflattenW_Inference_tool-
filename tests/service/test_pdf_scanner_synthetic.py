"""The PDF scanner on two synthetic page structures (published fixtures)."""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

SCANNER_PATH = Path(__file__).parents[2] / "deploy" / "pdf-sandbox" / "scanner.py"
PAGE_GRAPH = Path(__file__).parent / "data" / "synthetic-scanner-page.qpdf.json"
TABLE_GRAPH = Path(__file__).parent / "data" / "synthetic-scanner-table.qpdf.json"
LETTER = [0, 0, 612, 792]


def _load_scanner():
    sys.path.insert(0, str(SCANNER_PATH.parent))
    spec = importlib.util.spec_from_file_location("pdf_admission_scanner", SCANNER_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_synthetic_page_with_full_page_clip_and_positioned_text_is_visible() -> None:
    """Synthetic coverage of a full-page `re W* n` clip, positioned text,
    interior TJ kerning and table paint outside the text's ink bounds."""
    scanner = _load_scanner()
    graph = json.loads(PAGE_GRAPH.read_text())

    assert scanner._classify_graph_text(graph) == ("visible_only", 0, 0)
    # The upper line is at y=800: treating this tall page as Letter hides it.
    graph["qpdf"][1]["obj:3 0 R"]["value"]["/MediaBox"] = LETTER
    assert scanner._classify_graph_text(graph) == ("hidden_proven", 1, 0)

    graph = json.loads(PAGE_GRAPH.read_text())
    stream = graph["qpdf"][2]["obj:4 0 R"]["stream"]
    content = base64.b64decode(stream["data"])
    stream["data"] = base64.b64encode(
        content.replace(b"0 0 600 840 re W* n", b"0 0 60 840 re W* n")
    ).decode("ascii")
    # Both origins are at x=71, outside the narrowed clip; hidden is a summary flag.
    assert scanner._classify_graph_text(graph) == ("hidden_proven", 1, 0)


def test_synthetic_table_is_visible_with_narrow_glyph_widths() -> None:
    """Synthetic narrow glyphs end before a table divider; the one-em fallback
    would cross the divider. No source PDF content or embedded font is needed."""
    scanner = _load_scanner()
    graph = json.loads(TABLE_GRAPH.read_text())

    assert scanner._classify_graph_text(graph) == ("visible_only", 0, 0)
    # At 12 pt, 25 synthetic 300-unit glyphs end at x=190, before x=220.
    # Without widths the 25-em fallback reaches x=400 and crosses the divider.
    del graph["qpdf"][3]["obj:5 0 R"]["value"]["/Widths"]
    assert scanner._classify_graph_text(graph) == ("ambiguous", 0, 1)


@pytest.mark.parametrize("fixture", [PAGE_GRAPH, TABLE_GRAPH])
def test_published_scanner_fixtures_contain_only_neutral_synthetic_data(fixture: Path) -> None:
    """Keep reconstructed source pages, font programs and metadata out of fixtures."""
    graph = json.loads(fixture.read_text())
    assert set(graph) == {"qpdf"}
    assert graph["qpdf"][0] == {"jsonversion": 2}
    assert sum(len(entry) for entry in graph["qpdf"][1:]) == 3
    objects = {key: value for entry in graph["qpdf"][1:] for key, value in entry.items()}
    assert set(objects) == {"obj:3 0 R", "obj:4 0 R", "obj:5 0 R"}
    assert set(objects["obj:3 0 R"]) == {"value"}
    assert set(objects["obj:4 0 R"]) == {"stream"}
    assert set(objects["obj:5 0 R"]) == {"value"}
    page = objects["obj:3 0 R"]["value"]
    assert set(page) == {"/Type", "/MediaBox", "/Contents", "/Resources"}
    assert page["/Type"] == "/Page"
    assert page["/Contents"] == "4 0 R"
    assert page["/Resources"] == {"/Font": {"/F1": "5 0 R"}}
    font = objects["obj:5 0 R"]["value"]
    assert set(font) <= {"/Type", "/Subtype", "/BaseFont", "/FirstChar", "/Widths"}
    assert font["/Type"] == "/Font"
    assert font["/Subtype"] in {"/Type1", "/TrueType"}
    assert font.get("/BaseFont", "/Helvetica") == "/Helvetica"
    assert type(font.get("/FirstChar", 0)) is int
    assert all(type(width) in {int, float} and 0 < width <= 1000
               for width in font.get("/Widths", []))
    stream = objects["obj:4 0 R"]["stream"]
    assert set(stream) == {"dict", "data"}
    assert stream["dict"] == {}
    content = base64.b64decode(stream["data"], validate=True)
    assert content.isascii()
    text = re.findall(rb"\(([^()]*)\)", content)
    assert b"".join(text) in {
        b"Synthetic scanner fixture",
        b"Synthetic scanner fixtureSynthetic scanner fixture",
    }
    syntax = re.sub(rb"\([^()]*\)", b" ", content).replace(b"[", b" ").replace(b"]", b" ")
    operators = {b"q", b"Q", b"re", b"W*", b"n", b"g", b"G", b"BT", b"ET", b"Tf",
                 b"Td", b"TJ", b"Tj", b"w", b"m", b"l", b"S", b"f", b"/F1"}
    assert all(token in operators or re.fullmatch(rb"-?\d+(?:\.\d+)?", token)
               for token in syntax.split())
