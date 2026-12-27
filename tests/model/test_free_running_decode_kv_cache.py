"""KV-cache free-running decode -- design §20's acceptance test.

Design §20 measured 437 s/page (~10.8M token-forwards) for the old
full-recompute path and named the fix's whole point: "a KV cache that
changes even one greedy decision has changed what the model says". This
module is that check -- decode the SAME page with `use_kv_cache=True` and
`use_kv_cache=False` and assert `accepted_tokens` come out byte-identical.

**Stub-only.** `build_stub_qwen_candidate`'s decoder has no native mRoPE
(`inject_visual` returns `position_ids=None`), so this proves the cache
plumbing itself (composite embedding, per-layer manual KV attention,
`encode_prefix`/`encode_step` wiring, dense-adapted hidden-state slicing) --
NOT the position-id continuation arithmetic design §20 calls "the single
easiest thing to get subtly wrong". That needs a real page through the
real Qwen3-VL candidate, which needs a GPU and the pinned checkpoint --
see `test_kv_cache_matches_full_recompute_on_a_real_cached_page`, marked
`slow` and not run here.

To keep termination deterministic without depending on what an untrained
model's own logits would pick, `model.composite_head` is monkey-patched to
a scripted picker (mirroring `test_free_running_decode.py`'s
`_ScriptedModel`) -- everything ELSE (visual memory, document context,
composite embedding, `inject_visual`'s scatter, the frozen decode call
itself, `dense_adapter`) is the real `QwenDenseCandidateModel` pipeline,
run twice, once through each arm.
"""

from __future__ import annotations

import os
import time

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import candidate_loader as cl  # noqa: E402
from unflatten.model import candidate_model as cm  # noqa: E402
from unflatten.model import composite_grammar as cg  # noqa: E402
from unflatten.model import composite_vocab as cv  # noqa: E402
from unflatten.model import events_vocab as ev  # noqa: E402
from unflatten.model.free_running_decode import DecodeConfig, decode_free_running  # noqa: E402

CAPABILITY_PROFILE_ID = "dense-v0-s1-exact-text-v1"
STRUCTURAL_PROFILE = "word-visual-v1.1"

_DEVICE = os.environ.get("S1_RUNNER_E2E_DEVICE", "cpu")

_D_MODEL = 8
_VISUAL_DIM = 6
_QWEN_VOCAB_SIZE = 12
_VISUAL_TOKENS = 5

#: Same fixture `test_free_running_decode.py` uses: DOCUMENT_OPEN,
#: SECTION_OPEN, SECTION_CLOSE, DOCUMENT_CLOSE, END_DOCUMENT.
_MINIMAL_DOCUMENT = [
    "DOCUMENT_OPEN",
    "SECTION_OPEN",
    "SECTION_CLOSE",
    "DOCUMENT_CLOSE",
    "END_DOCUMENT",
]


def _vocabulary() -> cv.CompositeVocabulary:
    def classify(native_id: int) -> tuple[str, ...] | None:
        return None

    allowlist_payload = cv.build_qwen_text_allowlist(
        tokenizer_artifact_set_hash="sha256:" + "cd" * 32,
        native_vocab_size=_QWEN_VOCAB_SIZE,
        classify=classify,
    )
    return cv.make_composite_vocabulary(
        tokenizer_artifact_set_hash="sha256:" + "cd" * 32,
        allowlist_payload=allowlist_payload,
    )


def _controller(vocabulary: cv.CompositeVocabulary) -> cg.CompositeGrammarController:
    return cg.CompositeGrammarController(
        vocabulary=vocabulary,
        capability_profile_id=CAPABILITY_PROFILE_ID,
        structural_profile=STRUCTURAL_PROFILE,
    )


def _packed_minimal_document(vocabulary: cv.CompositeVocabulary) -> list[int]:
    return [
        vocabulary.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[name])) for name in _MINIMAL_DOCUMENT
    ]


def _build_model(
    vocabulary: cv.CompositeVocabulary,
) -> tuple[cm.QwenDenseCandidateModel, cl.QwenCandidate]:
    candidate = cl.build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_QWEN_VOCAB_SIZE,
        seed=0,
    )
    torch.manual_seed(1)
    model = cm.QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=_VISUAL_DIM,
        d_model=_D_MODEL,
        ranges=vocabulary.ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
    )
    return model, candidate


def _patch_scripted_head(
    model: cm.QwenDenseCandidateModel, target_tokens: list[int], ranges: cv.PackedRanges
) -> None:
    """Overrides `model.composite_head`'s `.forward` (an `nn.Module`
    attribute -- plain function assignment on the PARENT model would raise,
    `nn.Module.__setattr__` only accepting a `Module`/`None` for a
    registered child module name; assigning `.forward` on the submodule
    ITSELF is an ordinary instance attribute and shadows the class method
    cleanly) with a picker that always scores `target_tokens[step]`
    highest, `step` counted by how many times it has been called -- mirrors
    `test_free_running_decode.py`'s `_ScriptedModel`, but here it is the
    ONLY scripted part; everything upstream of it (visual memory through
    `dense_adapter`) is real."""
    state = {"step": 0}

    def scripted_forward(hidden: torch.Tensor) -> torch.Tensor:
        logits = torch.full((hidden.shape[0], ranges.total_count), -100.0)
        logits[:, target_tokens[state["step"]]] = 100.0
        state["step"] += 1
        return logits

    model.composite_head.forward = scripted_forward


def _decode_page(*, use_kv_cache: bool, target_tokens: list[int], region_decode: bool = False):
    vocabulary = _vocabulary()
    model, candidate = _build_model(vocabulary)
    _patch_scripted_head(model, target_tokens, vocabulary.ranges)
    controller = _controller(vocabulary)
    torch.manual_seed(2)
    visual_features = torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM)
    image_grid_thw = torch.tensor([[1, 2, _VISUAL_TOKENS * 2]])
    config = DecodeConfig(
        capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=region_decode
    )
    return decode_free_running(
        model=model,
        controller=controller,
        vocabulary=vocabulary,
        visual_features=visual_features,
        image_grid_thw=image_grid_thw,
        image_token_id=candidate.image_token_id,
        config=config,
        use_kv_cache=use_kv_cache,
    )


def test_kv_cache_default_reaches_grammar_complete():
    vocabulary = _vocabulary()
    target_tokens = _packed_minimal_document(vocabulary)
    raw = _decode_page(use_kv_cache=True, target_tokens=target_tokens)
    assert raw.accepted_tokens == tuple(target_tokens)
    assert raw.terminated is True


def test_kv_cache_and_full_recompute_produce_byte_identical_accepted_tokens():
    """The acceptance test, design §20: same page, both arms, same tokens
    in the same order -- not "close", identical."""
    vocabulary = _vocabulary()
    target_tokens = _packed_minimal_document(vocabulary)

    cached = _decode_page(use_kv_cache=True, target_tokens=target_tokens)
    full_recompute = _decode_page(use_kv_cache=False, target_tokens=target_tokens)

    assert cached.terminated is True
    assert full_recompute.terminated is True
    assert cached.accepted_tokens == full_recompute.accepted_tokens
    assert [n.node_type for n in cached.node_states] == [
        n.node_type for n in full_recompute.node_states
    ]


def test_kv_cache_and_full_recompute_preserve_identical_region_predictions():
    """T4 retains visual hidden states from each arm's existing prefix pass,
    rather than performing an aligner-only decoder forward."""
    vocabulary = _vocabulary()
    target_tokens = _packed_minimal_document(vocabulary)
    cached = _decode_page(use_kv_cache=True, target_tokens=target_tokens, region_decode=True)
    full = _decode_page(use_kv_cache=False, target_tokens=target_tokens, region_decode=True)
    assert cached.region_predictions == full.region_predictions


def test_region_decode_reuses_its_one_prefix_forward(monkeypatch):
    vocabulary = _vocabulary()
    model, candidate = _build_model(vocabulary)
    _patch_scripted_head(model, _packed_minimal_document(vocabulary), vocabulary.ranges)
    retained = model.encode_prefix_with_visual_hidden
    calls = 0

    def capture_retained_prefix(batch):
        nonlocal calls
        calls += 1
        return retained(batch)

    def unexpected_plain_prefix(_batch):
        raise AssertionError("region decode must not issue an extra prefix forward")

    monkeypatch.setattr(model, "encode_prefix_with_visual_hidden", capture_retained_prefix)
    monkeypatch.setattr(model, "encode_prefix", unexpected_plain_prefix)
    decode_free_running(
        model=model,
        controller=_controller(vocabulary),
        vocabulary=vocabulary,
        visual_features=torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM),
        image_grid_thw=torch.tensor([[1, 2, _VISUAL_TOKENS * 2]]),
        image_token_id=candidate.image_token_id,
        config=DecodeConfig(
            capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=True
        ),
    )
    assert calls == 1


def test_region_decode_passes_initial_cache_factory_through(monkeypatch):
    """2026-09-28 fix: `initial_cache_factory` used to be silently dropped
    on the `region_decode` path (`encode_prefix_with_visual_hidden` had no
    `initial_cache` parameter at all), so a quantized KV cache never
    actually backed a region-decode page despite being requested. Now the
    factory's result must reach `encode_prefix_with_visual_hidden` as
    `initial_cache`, exactly like the non-region-decode path passes it to
    `encode_prefix`."""
    vocabulary = _vocabulary()
    model, candidate = _build_model(vocabulary)
    _patch_scripted_head(model, _packed_minimal_document(vocabulary), vocabulary.ranges)
    retained = model.encode_prefix_with_visual_hidden
    seen_caches = []
    built = []

    class _FakeCache:
        pass

    def fake_factory():
        cache = _FakeCache()
        built.append(cache)
        return cache

    def capture_initial_cache(batch, **kwargs):
        seen_caches.append(kwargs.get("initial_cache"))
        return retained(batch)

    monkeypatch.setattr(model, "encode_prefix_with_visual_hidden", capture_initial_cache)
    decode_free_running(
        model=model,
        controller=_controller(vocabulary),
        vocabulary=vocabulary,
        visual_features=torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM),
        image_grid_thw=torch.tensor([[1, 2, _VISUAL_TOKENS * 2]]),
        image_token_id=candidate.image_token_id,
        config=DecodeConfig(
            capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, region_decode=True
        ),
        initial_cache_factory=fake_factory,
    )
    assert seen_caches == built
    assert len(built) == 1


def test_kv_cache_default_is_true():
    """`decode_free_running`'s own signature default -- design §20 asks for
    the fast path by default, with an explicit opt-out (`use_kv_cache=
    False`) rather than the other way around, because the opt-out is what
    makes the equivalence test above possible at all."""
    import inspect

    from unflatten.model.free_running_decode import decode_free_running as fn

    assert inspect.signature(fn).parameters["use_kv_cache"].default is True


def test_measured_speedup_on_the_stub(capsys):
    """Not a pass/fail perf gate (the stub is tiny and timing is noisy) --
    reports design §20's requested number for the record. Step count is
    kept small (the grammar fixture terminates in 5 tokens) so this stays
    fast in the default suite; the SHAPE of the win (prefix-once vs.
    recompute-every-step) is what matters, not the absolute stub timing.
    """
    vocabulary = _vocabulary()
    target_tokens = _packed_minimal_document(vocabulary)

    def _timed(use_kv_cache: bool) -> float:
        start = time.perf_counter()
        for _ in range(20):
            _decode_page(use_kv_cache=use_kv_cache, target_tokens=target_tokens)
        return time.perf_counter() - start

    cached_seconds = _timed(True)
    full_recompute_seconds = _timed(False)
    with capsys.disabled():
        print(
            f"\n[design §20 stub speedup] cached={cached_seconds:.4f}s "
            f"full_recompute={full_recompute_seconds:.4f}s "
            f"speedup={full_recompute_seconds / max(cached_seconds, 1e-9):.2f}x "
            f"(stub: {_VISUAL_TOKENS} visual tokens, {len(target_tokens)}-token document)"
        )


@pytest.mark.parametrize("use_kv_cache", [True, False])
def test_decode_anchors_equal_the_training_hidden_state(use_kv_cache):
    """Train/inference alignment (AST Builder design §2, found 2026-09-22):
    training feeds `[placeholders][BOS, t0, .., t_{n-2}]`
    (`training_materializer`: `input_ids = [bos_id, *packed_ids[:-1]]`), so
    target `t` is predicted at composite position `V + t`. Free-running
    decode must condition identically -- measured before the fix: step 0
    differed by 3.9, later steps by ~0.03-0.06, because the decode prefix
    had no BOS. Each node's anchor (the hidden that predicted its opening
    token) must equal the training hidden at that event's position."""
    from unflatten.model.candidate_model import TeacherForcedBatch

    vocabulary = _vocabulary()
    target_tokens = _packed_minimal_document(vocabulary)
    raw = _decode_page(use_kv_cache=use_kv_cache, target_tokens=target_tokens)

    model, candidate = _build_model(vocabulary)
    torch.manual_seed(2)
    visual_features = torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM)
    placeholder = vocabulary.pack(cv.QwenRef(native_id=candidate.image_token_id))
    bos = vocabulary.pack(cv.StructuralRef(local_id=ev.TOKEN_IDS[ev.END_DOCUMENT]))
    ids = [placeholder] * _VISUAL_TOKENS + [bos, *target_tokens[:-1]]
    batch = TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=torch.tensor([ids]),
        composite_attention_mask=torch.ones(1, len(ids), dtype=torch.long),
        image_grid_thw=torch.tensor([[1, 1, _VISUAL_TOKENS]]),
    )
    with torch.inference_mode():
        hidden, prefix_len = model.encode_hidden(batch)

    anchored = [n for n in raw.node_states if n.anchor is not None]
    assert anchored, "the minimal document opens nodes, so anchors must exist"
    for node in anchored:
        event = (
            node.open_event_index if node.open_event_index is not None else node.leaf_event_index
        )
        expected = hidden[0, prefix_len + _VISUAL_TOKENS + event]
        assert torch.allclose(node.anchor, expected, atol=1e-5), (node.node_type, event)


def test_typed_decode_is_off_by_default():
    vocabulary = _vocabulary()
    raw = _decode_page(use_kv_cache=True, target_tokens=_packed_minimal_document(vocabulary))
    assert raw.typed_predictions == ()


def test_typed_decode_runs_the_heads_on_the_decoded_anchors():
    """`DecodeConfig(typed_decode=True)` fills `typed_predictions` with
    exactly what `typed_decode.decode_typed` gives for the same anchors."""
    from unflatten.model.typed_decode import decode_typed

    vocabulary = _vocabulary()
    target_tokens = _packed_minimal_document(vocabulary)
    model, candidate = _build_model(vocabulary)
    _patch_scripted_head(model, target_tokens, vocabulary.ranges)
    torch.manual_seed(2)
    raw = decode_free_running(
        model=model,
        controller=_controller(vocabulary),
        vocabulary=vocabulary,
        visual_features=torch.randn(1, _VISUAL_TOKENS, _VISUAL_DIM),
        image_grid_thw=torch.tensor([[1, 1, _VISUAL_TOKENS]]),
        image_token_id=candidate.image_token_id,
        config=DecodeConfig(
            capability_profile_id=CAPABILITY_PROFILE_ID, max_steps=10, typed_decode=True
        ),
    )

    assert raw.typed_predictions
    assert {p.node_type for p in raw.typed_predictions} == {"section"}
    assert raw.typed_predictions == decode_typed(model, raw.node_states)
