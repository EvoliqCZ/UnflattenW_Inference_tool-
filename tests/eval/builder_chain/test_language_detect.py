"""`builder_chain.language_detect` -- the opt-in chain policy fills only a
run's null `/language`, never guesses on a short or ambiguous text, and
counts every edit."""

from __future__ import annotations

import hashlib

from unflatten.assembly import hypothesis as hy
from unflatten.ast.canonical_json import to_canonical_json
from unflatten.eval.builder_chain import language_detect as ld

# Pinned SHA-256 of to_canonical_json(ld.policy_record()) with POLICY_STATUS
# == "RATIFIED" and the 12-language REGION_DEFAULTS coverage
# (RFC004-ERRATA-007, measurement of 2026-09-27). Computed once;
# never derive it in the test.
_POLICY_RECORD_SHA256 = "76825cc48dc34e5ed7de7bacee648441770565b2eb871a29ca8a4a87e08844b7"

SK_TEXT = "Tento dokument je príkladom slovenského textu, ktorý obsahuje niekoľko viet a slov."
CS_TEXT = "Tento dokument je příkladem českého textu, který obsahuje několik vět a slov navíc."
DE_TEXT = "Dieses Dokument ist ein Beispiel für einen deutschen Text mit einigen Wörtern."
EN_TEXT = "This document is an example of English text that contains several words and sentences."
ES_TEXT = (
    "Este documento es un ejemplo de texto en español que contiene varias palabras y oraciones."
)
PT_TEXT = "Este documento é um exemplo de texto em português que contém várias palavras e frases."
NL_TEXT = "Dit document is een voorbeeld van Nederlandse tekst die verschillende woorden bevat."
FR_TEXT = "Ce document est un exemple de texte français qui contient plusieurs mots et phrases."
IT_TEXT = "Questo documento è un esempio di testo italiano che contiene diverse parole e frasi."
PL_TEXT = "Ten dokument jest przykładem polskiego tekstu, który zawiera kilka zdań i słów."
LT_TEXT = "Šis dokumentas yra lietuviško teksto pavyzdys, kuris turi kelis sakinius ir žodžius."
SV_TEXT = "Detta dokument är ett exempel på svensk text som innehåller flera ord och meningar."
# Roughly equal sk/en weight: neither clears the margin over the other.
MIXED_TEXT = "The tento report je a document ktorá was pre nie the toto and boli."

# Confusable-pair fixtures: same real-looking sentence content, both
# languages of the pair, so a wrong profile pull would flip the winner.
SK_VS_CS = {
    "sk-SK": (
        "Podľa tohto návrhu môže spoločnosť podať žiadosť o zmenu, ktorá sa týka tejto zmluvy."
    ),
    "cs-CZ": (
        "Podle tohoto návrhu může společnost podat žádost o změnu, která se týká této smlouvy."
    ),
}
ES_VS_PT = {
    "es-ES": (
        "Según este contrato, la empresa puede presentar una solicitud de "
        "cambio relacionada con dicho acuerdo."
    ),
    "pt-BR": (
        "Segundo este contrato, a empresa pode apresentar um pedido de "
        "alteração relacionado com o referido acordo."
    ),
}
_DE_TEXT_2 = (
    "Gemäß dieser Vereinbarung kann das Unternehmen einen Antrag auf "
    "Änderung dieses Vertrags stellen."
)
_NL_TEXT_2 = (
    "Volgens deze overeenkomst kan het bedrijf een verzoek tot wijziging "
    "indienen met betrekking tot dit contract."
)
NL_VS_DE = {
    "nl-NL": _NL_TEXT_2,
    "de-DE": _DE_TEXT_2,
}
SV_VS_DE_NL = {
    "sv-SE": (
        "Enligt detta avtal kan företaget lämna in en begäran om ändring "
        "som gäller detta kontrakt."
    ),
    "de-DE": _DE_TEXT_2,
    "nl-NL": _NL_TEXT_2,
}
PL_VS_CS_SK = {
    "pl-PL": "Zgodnie z tą umową firma może złożyć wniosek o zmianę dotyczącą tej umowy.",
    "cs-CZ": (
        "Podle tohoto návrhu může společnost podat žádost o změnu, která se týká této smlouvy."
    ),
    "sk-SK": (
        "Podľa tohto návrhu môže spoločnosť podať žiadosť o zmenu, ktorá sa týka tejto zmluvy."
    ),
}


def test_policy_status_is_ratified():
    assert ld.policy_record()["status"] == "RATIFIED"


def test_policy_record_canonical_json_sha256_is_pinned():
    payload = to_canonical_json(ld.policy_record())
    assert hashlib.sha256(payload).hexdigest() == _POLICY_RECORD_SHA256


def test_detect_language_identifies_each_covered_language():
    assert ld.detect_language(SK_TEXT) == "sk-SK"
    assert ld.detect_language(CS_TEXT) == "cs-CZ"
    assert ld.detect_language(DE_TEXT) == "de-DE"
    assert ld.detect_language(EN_TEXT) == "en-US"
    assert ld.detect_language(ES_TEXT) == "es-ES"
    assert ld.detect_language(PT_TEXT) == "pt-BR"
    assert ld.detect_language(NL_TEXT) == "nl-NL"
    assert ld.detect_language(FR_TEXT) == "fr-FR"
    assert ld.detect_language(IT_TEXT) == "it-IT"
    assert ld.detect_language(PL_TEXT) == "pl-PL"
    assert ld.detect_language(LT_TEXT) == "lt-LT"
    assert ld.detect_language(SV_TEXT) == "sv-SE"


def test_detect_language_short_text_is_null():
    assert ld.detect_language("short") is None
    assert ld.detect_language("") is None


def test_detect_language_mixed_paragraph_is_null():
    assert ld.detect_language(MIXED_TEXT) is None


def test_region_defaults_cover_every_language_tag():
    assert set(ld.REGION_DEFAULTS.values()) == {profile.tag for profile in ld.LANGUAGES}


def test_detect_language_sk_vs_cs_confusable_pair():
    for expected, text in SK_VS_CS.items():
        assert ld.detect_language(text) == expected


def test_detect_language_es_vs_pt_confusable_pair():
    for expected, text in ES_VS_PT.items():
        assert ld.detect_language(text) == expected


def test_detect_language_nl_vs_de_confusable_pair():
    for expected, text in NL_VS_DE.items():
        assert ld.detect_language(text) == expected


def test_detect_language_sv_vs_de_nl_confusable_pair():
    for expected, text in SV_VS_DE_NL.items():
        assert ld.detect_language(text) == expected


def test_detect_language_pl_vs_cs_sk_confusable_pair():
    for expected, text in PL_VS_CS_SK.items():
        assert ld.detect_language(text) == expected


def test_cascade_language_short_run_inherits_paragraph():
    result = ld.cascade_language(run_text="Ahoj.", paragraph_text=SK_TEXT, document_text=EN_TEXT)
    assert result == "sk-SK"


def test_cascade_language_short_paragraph_inherits_document():
    assert (
        ld.cascade_language(run_text="Hi.", paragraph_text="Hi.", document_text=EN_TEXT)
        == "en-US"
    )


def test_cascade_language_all_levels_too_short_is_null():
    assert ld.cascade_language(run_text="Hi.", paragraph_text="Hi.", document_text="Hi.") is None


# --- apply() over a PageHypothesis ------------------------------------------


def _run(local_id: str, text: str, language: str | None = None) -> hy.PageNode:
    return hy.PageNode(
        local_id=local_id, node_type="run", children=(), text=text, typed={"/language": language}
    )


def _paragraph(local_id: str, *runs: hy.PageNode) -> hy.PageNode:
    return hy.PageNode(local_id=local_id, node_type="paragraph", children=runs, text=None, typed={})


def _section(local_id: str, *paragraphs: hy.PageNode) -> hy.PageNode:
    return hy.PageNode(
        local_id=local_id, node_type="section", children=paragraphs, text=None, typed={}
    )


def _page(*sections: hy.PageNode) -> hy.PageHypothesis:
    return hy.PageHypothesis(
        input=hy.PageInput(page_ordinal=0, width_px=2480, height_px=3508),
        sections=sections, notes=(),
    )


def _languages(page: hy.PageHypothesis) -> dict[str, object]:
    out: dict[str, object] = {}

    def walk(node: hy.PageNode) -> None:
        if node.node_type == "run":
            out[node.local_id] = node.typed.get("/language")
        for child in node.children:
            walk(child)

    for root in page.sections:
        walk(root)
    return out


def test_apply_fills_null_language_and_counts():
    page = _page(_section("s", _paragraph("p", _run("r1", SK_TEXT, None))))
    edited, counts = ld.apply(page)
    assert _languages(edited) == {"r1": "sk-SK"}
    assert counts["language_detect:runs_set"] == 1
    assert counts["language_detect:lang:sk-SK"] == 1


def test_apply_never_overrides_a_non_null_language():
    page = _page(_section("s", _paragraph("p", _run("r1", SK_TEXT, "de-DE"))))
    edited, counts = ld.apply(page)
    assert _languages(edited) == {"r1": "de-DE"}
    assert sum(counts.values()) == 0


def test_apply_short_run_inherits_paragraph_language():
    page = _page(_section("s", _paragraph("p", _run("r1", SK_TEXT), _run("r2", "Áno."))))
    edited, counts = ld.apply(page)
    assert _languages(edited) == {"r1": "sk-SK", "r2": "sk-SK"}
    assert counts["language_detect:runs_set"] == 2


def test_apply_short_paragraph_inherits_document_language():
    page = _page(
        _section(
            "s",
            _paragraph("p1", _run("r1", EN_TEXT)),
            _paragraph("p2", _run("r2", "Hi.")),
        )
    )
    edited, counts = ld.apply(page)
    assert _languages(edited) == {"r1": "en-US", "r2": "en-US"}


def test_apply_low_confidence_stays_null_and_is_counted():
    page = _page(_section("s", _paragraph("p", _run("r1", MIXED_TEXT))))
    edited, counts = ld.apply(page)
    assert _languages(edited) == {"r1": None}
    assert counts["language_detect:runs_left_null_low_confidence"] == 1
    assert "language_detect:runs_set" not in counts


def test_apply_is_idempotent():
    page = _page(_section("s", _paragraph("p", _run("r1", SK_TEXT, None))))
    once, _ = ld.apply(page)
    twice, counts = ld.apply(once)
    assert twice == once
    assert sum(counts.values()) == 0
