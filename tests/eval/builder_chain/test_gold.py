"""`eval.builder_chain.gold` (design §2.6, plan P7): the harness moved out
of `tests/model/test_ast_builder.py`, plus `GOLD_FIXTURES`, the explicit
pinned list of all 25 corpus fixtures."""

from __future__ import annotations

from pathlib import Path

from unflatten.eval.builder_chain import gold

_CORPUS_DIRS = ("valid", "visual_v1/valid", "visual_v1_1/valid")


def test_gold_fixtures_equals_a_glob_over_the_three_corpus_valid_dirs() -> None:
    expected: set[str] = set()
    for sub in _CORPUS_DIRS:
        for path in (gold.CORPUS / sub).glob("*.json"):
            expected.add(f"{sub}/{path.name}")

    assert set(gold.GOLD_FIXTURES) == expected
    assert len(gold.GOLD_FIXTURES) == 25
    # pinned, not a glob at runtime (design §2.6): no duplicates either.
    assert len(set(gold.GOLD_FIXTURES)) == len(gold.GOLD_FIXTURES)


def test_gold_corpus_path_resolves_to_the_real_test_data_corpus() -> None:
    real_corpus = Path(__file__).parents[2] / "data" / "corpus"
    assert gold.CORPUS == real_corpus
    assert gold.CORPUS.is_dir()
