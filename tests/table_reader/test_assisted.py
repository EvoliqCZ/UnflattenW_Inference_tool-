"""The drafter and the checked loop against plain greedy `generate`, on a tiny random Qwen3-VL (CPU,
float32). No real page, no downloaded weights."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from transformers import DynamicCache, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from unflatten.table_reader import assisted
from unflatten.table_reader.assisted import Drafter, ReadCounts, generate_checked

IMAGE, VIDEO, V_START, V_END = 196, 197, 198, 199  # the last four ids of the vocabulary
VOCAB = 200
CAP = 96
GRID_A = (1, 4, 8)  # pre-merge patch grid; merge 2x2 -> 8 visual tokens
GRID_B = (1, 4, 12)  # 12 visual tokens: other `rope_deltas` than GRID_A


@pytest.fixture(scope="module")
def model():
    """Seed and `initializer_range` chosen for a varied greedy answer (59 distinct tokens in 96);
    `test_tiny_model_answer_is_varied` holds that."""
    config = Qwen3VLConfig(
        text_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=VOCAB,
            initializer_range=0.2,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        ),
        vision_config=dict(
            depth=2,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=32,
            spatial_merge_size=2,
            patch_size=2,
            temporal_patch_size=1,
            deepstack_visual_indexes=[0],
        ),
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=V_START,
        vision_end_token_id=V_END,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        tiny = Qwen3VLForConditionalGeneration(config).eval()
    tiny.generation_config.eos_token_id = None
    tiny.generation_config.pad_token_id = 0
    return tiny


def _inputs(grid=GRID_A, seed=5):
    """What the processor returns for one image."""
    patches = grid[0] * grid[1] * grid[2]
    ids = torch.tensor([[1, 2, V_START] + [IMAGE] * (patches // 4) + [V_END, 3, 4, 5]])
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": (ids == IMAGE).long(),
        "pixel_values": torch.randn(patches, 12, generator=torch.Generator().manual_seed(seed)),
        "image_grid_thw": torch.tensor([grid]),
    }


def _greedy(model, inputs, cap=CAP, **kwargs) -> list[int]:
    ids = model.generate(**inputs, max_new_tokens=cap, do_sample=False, **kwargs)
    return ids[0, inputs["input_ids"].shape[1] :].tolist()


def _checked(model, inputs, sources=(), cap=CAP, eos=()):
    return generate_checked(
        model, inputs, drafter=Drafter(sources), max_new_tokens=cap, eos_token_ids=eos
    )


def _partly_wrong(answer):
    return [(t + 1) % IMAGE if i % 5 == 4 else t for i, t in enumerate(answer)]


def _all_wrong(answer):
    """Every token of the answer, each followed by one the answer never holds."""
    unused = next(t for t in range(IMAGE) if t not in answer)
    return [x for t in answer for x in (t, unused)]


def test_tiny_model_answer_is_varied(model):
    answer = _greedy(model, _inputs())
    assert len(answer) == CAP
    assert len(set(answer)) > 30


def test_generate_checked_no_sources_equals_generate(model):
    inputs = _inputs()
    expected = _greedy(model, inputs)
    answer, counts = _checked(model, inputs)
    assert answer == expected
    assert counts.tokens == len(expected)
    assert 0 < counts.passes <= len(expected) - 1


def test_generate_checked_perfect_draft_equals_generate_in_few_passes(model):
    inputs = _inputs()
    expected = _greedy(model, inputs)
    answer, counts = _checked(model, inputs, [expected])
    assert answer == expected
    assert counts.passes <= len(expected) / 16 + 3
    assert counts.tokens == len(expected)
    assert counts.accepted == counts.drafted > 0
    # every token is the prefill's one, an accepted draft token or a pass's own one
    assert 1 + counts.accepted + counts.passes == counts.tokens


def test_generate_checked_wrong_draft_equals_generate(model):
    inputs = _inputs()
    expected = _greedy(model, inputs)
    answer, counts = _checked(model, inputs, [_all_wrong(expected)])
    assert answer == expected
    assert counts.drafted - counts.accepted > 100


def test_generate_checked_partly_right_draft_equals_generate(model):
    inputs = _inputs()
    expected = _greedy(model, inputs)
    answer, counts = _checked(model, inputs, [_partly_wrong(expected)])
    assert answer == expected
    assert counts.accepted > 30
    assert counts.drafted > counts.accepted
    assert counts.passes < len(expected) / 2


def test_generate_checked_rejected_tokens_leave_cache(model):
    """Before every pass the cache holds the prompt and the answer up to the pending token."""
    inputs = _inputs()
    prompt = inputs["input_ids"].shape[1]
    expected = _greedy(model, inputs)
    seen = []

    def record(module, args, kwargs):
        past = kwargs["past_key_values"].get_seq_length()
        seen.append((past, kwargs["input_ids"][0].tolist()))

    hook = model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        answer, counts = _checked(model, inputs, [_partly_wrong(expected)])
    finally:
        hook.remove()
    assert answer == expected
    assert counts.passes == len(seen) - 1
    for past, fed in seen[1:]:
        assert fed[0] == expected[past - prompt]


def test_generate_checked_end_token_inside_draft_stops_there(model):
    inputs = _inputs()
    full = _greedy(model, inputs)
    end = next(i for i in range(20, CAP) if full[i] not in full[:i])
    eos = [full[end]]
    expected = _greedy(model, inputs, eos_token_id=eos)
    assert expected == full[: end + 1]
    answer, counts = _checked(model, inputs, [full], eos=eos)
    assert answer == expected
    assert counts.tokens == end + 1
    assert counts.drafted > counts.accepted  # the draft went on past the end token


@pytest.mark.parametrize("cap", [1, 2, 20, 34])
def test_generate_checked_cap_inside_draft_returns_exactly_cap(model, cap):
    inputs = _inputs()
    full = _greedy(model, inputs)
    expected = _greedy(model, inputs, cap=cap)
    answer, counts = _checked(model, inputs, [full], cap=cap)
    assert answer == expected
    assert len(answer) == counts.tokens == cap
    assert counts.drafted <= max(cap - 2, 0)


def test_generate_checked_second_image_after_first_equals_generate(model):
    first, second = _inputs(GRID_A), _inputs(GRID_B, seed=6)
    expected_second = _greedy(model, second)
    deltas_second = model.model.rope_deltas.clone()
    expected_first = _greedy(model, first)
    assert not torch.equal(model.model.rope_deltas, deltas_second)
    assert _checked(model, first, [expected_first])[0] == expected_first
    assert _checked(model, second, [expected_second])[0] == expected_second


def test_generate_checked_leaves_no_cache_on_model(model, monkeypatch):
    inputs = _inputs()
    expected = _greedy(model, inputs)
    caches = []

    class Watched(DynamicCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            caches.append(weakref.ref(self))

    monkeypatch.setattr(assisted, "DynamicCache", Watched)
    gc.disable()  # a cache held by a reference cycle must show
    try:
        _checked(model, inputs, [expected])
        assert len(caches) == 1
        assert caches[0]() is None
    finally:
        gc.enable()
    assert _greedy(model, inputs) == expected


def test_generate_checked_two_rows_raises(model):
    inputs = _inputs()
    inputs["input_ids"] = inputs["input_ids"].repeat(2, 1)
    with pytest.raises(ValueError, match="batch of one"):
        _checked(model, inputs)


def test_read_counts_is_frozen():
    counts = ReadCounts(passes=1, tokens=2, drafted=3, accepted=0)
    with pytest.raises(AttributeError):
        counts.passes = 2


def test_propose_prefers_longer_match():
    drafter = Drafter([[6, 7, 0, 5, 6, 8]])
    assert drafter.propose([5, 6], 31) == [8]
    # two tokens of the answer itself beat one token of a source
    assert Drafter([[2, 7]]).propose([1, 2, 3, 1, 2], 31) == [3, 1, 2]


def test_propose_prefers_source_at_equal_length():
    assert Drafter([[3, 9]]).propose([3, 4, 3], 31) == [9]


def test_propose_uses_latest_place_in_answer():
    assert Drafter([]).propose([1, 10, 1, 11, 1], 31) == [11, 1]


def test_propose_answer_grown_between_calls_indexes_the_new_tokens():
    drafter = Drafter([])
    answer = [1, 2]
    assert drafter.propose(answer, 31) == []
    answer += [3, 1]
    assert drafter.propose(answer, 31) == [2, 3, 1]


def test_propose_follows_the_last_used_place():
    drafter = Drafter([[1, 10, 1, 11, 1, 12]])
    assert drafter.propose([1], 31) == [10, 1, 11, 1, 12]
    drafter.accept(0)  # nothing taken: the place stays
    assert drafter.propose([1], 31) == [10, 1, 11, 1, 12]
    drafter.accept(3)
    assert drafter.propose([1], 31) == [12]  # the nearest at or after
    drafter.accept(1)
    assert drafter.propose([1], 31) == [12]  # nothing after: the nearest before


def test_propose_limit_cuts_draft():
    drafter = Drafter([list(range(100))])
    assert drafter.propose([0], 5) == [1, 2, 3, 4, 5]
    assert drafter.propose([0], 1000) == list(range(1, 32))
    assert drafter.propose([0], 0) == []
    assert drafter.propose([0], -1) == []


@pytest.mark.parametrize(
    ("sources", "answer"),
    [([[1, 2]], [3]), ([[1, 3]], [3]), ([], [3]), ([[1, 2]], [])],
)
def test_propose_no_match_is_empty(sources, answer):
    assert Drafter(sources).propose(answer, 31) == []
