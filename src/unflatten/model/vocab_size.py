from __future__ import annotations

import json
from pathlib import Path


def check_native_vocab_size(native_vocab_size: int, *, tokenizer_len: int) -> None:
    """Refuse a `native_vocab_size` narrower than the tokenizer.

    The candidate's embedding width (151936) and the tokenizer's length
    (151669) are different numbers, and using the second packs Qwen ids
    into a range 267 entries too short: a silent wrong-range index, not an
    error, for every id above the tokenizer's length.
    """
    if native_vocab_size < tokenizer_len:
        raise ValueError(
            f"native_vocab_size {native_vocab_size} is narrower than the tokenizer's "
            f"{tokenizer_len} ids -- it must be the candidate's embedding width "
            "(`QwenCandidate.vocab_size`, config.json text_config.vocab_size), never "
            "`len(tokenizer)`, or every id above the tokenizer length packs into the "
            "wrong range with no error"
        )


def candidate_native_vocab_size() -> int:
    """The DEC-007 D3-pinned candidate's embedding width, read from the
    pinned snapshot's `config.json`.

    Reads the config, never the 8.3 GB weights: this build needs the width,
    not the model, and the only other source of it (`QwenCandidate.vocab_size`)
    costs a full load.
    """
    from huggingface_hub import try_to_load_from_cache

    from unflatten.model.qwen_tokenizer_artifacts import (
        QWEN_CANDIDATE_MODEL_ID,
        QWEN_CANDIDATE_REVISION,
        TokenizerArtifactSetInvalid,
    )

    cached = try_to_load_from_cache(
        QWEN_CANDIDATE_MODEL_ID, "config.json", revision=QWEN_CANDIDATE_REVISION
    )
    if not isinstance(cached, str):
        raise TokenizerArtifactSetInvalid(
            f"no local config.json for {QWEN_CANDIDATE_MODEL_ID}@{QWEN_CANDIDATE_REVISION} "
            f"in the hub cache (try_to_load_from_cache returned {cached!r})"
        )
    config = json.loads(Path(cached).read_text())
    vocab_size = (config.get("text_config") or {}).get("vocab_size")
    if not isinstance(vocab_size, int):
        raise TokenizerArtifactSetInvalid(
            f"{cached}: text_config.vocab_size is {vocab_size!r}, not an integer"
        )
    return vocab_size
