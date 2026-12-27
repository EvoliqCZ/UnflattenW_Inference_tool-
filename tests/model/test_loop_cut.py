"""`loop-cut.v0` and `loop-cut.v1`: detector, cut choice and closure on hand-built token streams."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

import pytest

from unflatten.model import composite_grammar as cg
from unflatten.model import composite_vocab as cv
from unflatten.model import events_vocab as ev
from unflatten.model import loop_cut as lc
from unflatten.model.capability_profile import (
    STANDALONE_V1_CAPABILITY_PROFILE,
    STANDALONE_V1_PROFILE_ID,
)
from unflatten.model.grammar_controller import build_controller_for_profile

from .loop_guard_v2_fixtures import make_vocabulary, pack, qwen

VOCAB = make_vocabulary()
CONTROLLER = build_controller_for_profile(VOCAB, STANDALONE_V1_CAPABILITY_PROFILE)

FB, SO, SC, EF, PO, PC, RN, RNC, TB, TE, TO, TC, RO, RC, CO, CC = (
    pack(name, VOCAB)
    for name in (
        "FRAGMENT_BEGIN",
        "SECTION_OPEN",
        "SECTION_CLOSE",
        "END_FRAGMENT",
        "PARAGRAPH_OPEN",
        "PARAGRAPH_CLOSE",
        "RUN_OPEN",
        "RUN_CLOSE",
        "TEXT_BEGIN",
        "TEXT_END",
        "TABLE_OPEN",
        "TABLE_CLOSE",
        "ROW_OPEN",
        "ROW_CLOSE",
        "CELL_OPEN",
        "CELL_CLOSE",
    )
)
LO, LIO, LIC, PB, TAB = (
    pack(name, VOCAB)
    for name in ("LIST_OPEN", "LIST_ITEM_OPEN", "LIST_ITEM_CLOSE", "PAGE_BREAK", "TAB")
)
BB = VOCAB.pack(cv.ByteControlRef("byte_begin"))
BE = VOCAB.pack(cv.ByteControlRef("byte_end"))


def byte(value: int) -> int:
    return VOCAB.pack(cv.ByteValueRef(value))


def para(*q: int) -> list[int]:
    return [PO, RN, TB, *(qwen(i, VOCAB) for i in q), TE, RNC, PC]


A, B, C, D, E = para(0, 1), para(2), para(3), para(4), para(5)
HEAD = [FB, SO, *A, *B]
NESTED = [TO, RO, CO, PO, PC, CC, RC, TC]
ROW = [RO, CO, *para(3), CC, RC]
Q1, Q2 = qwen(2, VOCAB), qwen(3, VOCAB)

#: Streams `plan_cut` accepts; each ends in the middle of a copy.
STREAMS = {
    "paragraphs": [*HEAD, *C * 10, *C[:4]],
    "shifted": [FB, SO, *A, *para(2, 7), *para(3, 7) * 10, *para(3, 7)[:4]],
    "two_loops": [*HEAD, *C * 10, *D, *E * 10, *E[:4]],
    "text_only": [FB, SO, *A, PO, RN, TB, *[Q1, Q2] * 40],
    "rows": [FB, SO, *A, TO, *ROW * 30, *ROW[:4]],
    "nested_table": [FB, SO, TO, RO, CO, *A, *NESTED * 10, *NESTED[:3]],
}

POLICY_NUMBERS = {
    "period_max": 64,
    "min_copies": 3,
    "min_region_tokens": 12,
    "chain_gap_max_tokens": 8,
    "min_kept_text_tokens": 2,
}


def payload(**overrides) -> dict:
    return {
        "schema": lc.POLICY_SCHEMA,
        "policy_id": lc.POLICY_ID,
        "status": "PROPOSED",
        "decision": "DEC-103",
        "semantics": lc.POLICY_SEMANTICS,
        **POLICY_NUMBERS,
        **overrides,
    }


@pytest.fixture
def make_policy(tmp_path):
    def _make(**overrides) -> lc.LoopCutPolicy:
        path = tmp_path / f"loop-cut-{len(list(tmp_path.iterdir()))}.json"
        path.write_text(json.dumps(payload(**overrides)))
        return lc.load_loop_cut_policy(path)

    return _make


@pytest.fixture
def policy(make_policy):
    return make_policy()


def plan(tokens, policy, controller=CONTROLLER) -> lc.CutPlan:
    return lc.plan_cut(
        tokens,
        controller=controller,
        vocabulary=VOCAB,
        capability_profile_id=STANDALONE_V1_PROFILE_ID,
        policy=policy,
    )


def refusal(tokens, policy, controller=CONTROLLER) -> str:
    with pytest.raises(lc.LoopCutRefused) as info:
        plan(tokens, policy, controller)
    return info.value.reason


# -- policy ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "sha256"),
    [
        (
            lc.POLICY_V0_PATH,
            "sha256:1823f61cfa6fccedb04d42e43df04e501a30cd5354e0dbf302e374eab3479e2c",
        ),
        (
            lc.POLICY_V1_PATH,
            "sha256:bd04d83d465a66a5d8b37ef2322f1cd20eaf4d43a8e5021e5c02756bc724463e",
        ),
    ],
)
def test_parse_loop_cut_policy_packaged_file_is_ratified_with_pinned_sha256(path, sha256):
    policy = lc.load_loop_cut_policy(path)
    assert policy.status == "RATIFIED"
    assert policy.sha256 == sha256
    assert (
        policy.period_max,
        policy.min_copies,
        policy.min_region_tokens,
        policy.chain_gap_max_tokens,
        policy.min_kept_text_tokens,
    ) == (1536, 3, 128, 64, 32)


@pytest.mark.parametrize("field", sorted(POLICY_NUMBERS))
@pytest.mark.parametrize("bad", [None, 0, -1, True, 1.5])
def test_parse_loop_cut_policy_missing_or_non_positive_number_raises_value_error(field, bad):
    obj = payload(**{field: bad})
    if bad is None:
        del obj[field]
    with pytest.raises(ValueError, match=field):
        lc.parse_loop_cut_policy(obj, origin="t")


@pytest.mark.parametrize("field", ["schema", "policy_id", "semantics", "status"])
def test_parse_loop_cut_policy_wrong_identity_field_raises_value_error(field):
    with pytest.raises(ValueError, match=field):
        lc.parse_loop_cut_policy(payload(**{field: "other"}), origin="t")


# -- detector -------------------------------------------------------------------


def test_find_regions_plain_text_without_repetition_returns_empty(policy):
    tokens = [FB, SO, *A, *B, *C, *D, *E]
    assert lc.find_regions(tokens, policy) == ()


def test_find_regions_block_repeated_to_the_end_starts_at_the_shared_tail_before_the_first_copy(
    policy,
):
    tokens = [*HEAD, *C * 10]
    (region,) = lc.find_regions(tokens, policy)
    # every paragraph ends with TE RNC PC, so the periodic run starts in B's tail
    assert region.start == len(HEAD) - 3
    assert region.period == len(C)


def test_find_regions_repeated_rows_with_different_text_returns_empty(policy):
    rows = [t for i in range(8) for t in (RO, CO, *para(i), CC, RC)]
    assert lc.find_regions([FB, SO, TO, *rows], policy) == ()


def test_find_regions_second_loop_overlapping_the_first_is_clipped_to_its_end(policy):
    first, second = lc.find_regions([*HEAD, *C * 10, *E * 10], policy)
    assert second.start == first.end
    assert second.period == len(E)


def test_never_ending_chain_region_not_reaching_the_end_returns_empty(policy):
    tokens = [*HEAD, *C * 10, *D, *E, *para(6)]
    regions = lc.find_regions(tokens, policy)
    assert regions
    assert lc.never_ending_chain(regions, len(tokens), policy) == ()


def test_never_ending_chain_two_loops_with_short_gap_returns_first_loop_first(policy):
    tokens = [*HEAD, *C * 10, *D, *E * 10]
    chain = lc.never_ending_chain(lc.find_regions(tokens, policy), len(tokens), policy)
    assert len(chain) == 2
    # every paragraph ends with TE RNC PC, so the periodic run starts in B's tail
    assert chain[0].start == len(HEAD) - 3


def test_never_ending_chain_earlier_loop_behind_long_gap_is_not_joined(policy):
    head = [*HEAD, *C * 10, *D, *para(6), *para(7)]
    tokens = [*head, *E * 10]
    regions = lc.find_regions(tokens, policy)
    chain = lc.never_ending_chain(regions, len(tokens), policy)
    assert len(regions) == 2
    assert chain == regions[1:]


# -- cut and closure ------------------------------------------------------------


def test_plan_cut_loop_of_paragraphs_keeps_exactly_one_copy_and_closes_section(policy):
    cut = plan(STREAMS["paragraphs"], policy)
    assert cut.tokens == (*HEAD, *C, SC, EF)
    assert cut.closers_appended == 2
    assert cut.cut_at == len(HEAD) + len(C)
    assert (cut.period, cut.chain_regions) == (len(C), 1)
    assert cut.text_tokens_kept == 4
    assert cut.tokens_at_cap == len(STREAMS["paragraphs"])


def test_plan_cut_start_shifted_by_shared_block_tail_still_keeps_whole_first_copy(policy):
    cut = plan(STREAMS["shifted"], policy)
    assert cut.loop_start < 2 + len(A) + len(para(2, 7))
    assert cut.tokens == (FB, SO, *A, *para(2, 7), *para(3, 7), SC, EF)


def test_plan_cut_two_loops_cuts_at_the_first(policy):
    cut = plan(STREAMS["two_loops"], policy)
    assert cut.chain_regions == 2
    assert cut.tokens == (*HEAD, *C, SC, EF)


def test_plan_cut_text_only_loop_inside_one_run_appends_text_end_and_closes(policy):
    cut = plan(STREAMS["text_only"], policy)
    assert cut.tokens == (FB, SO, *A, PO, RN, TB, Q1, Q2, TE, RNC, PC, SC, EF)
    assert cut.closers_appended == 5


def test_plan_cut_loop_of_rows_closes_row_table_section(policy):
    cut = plan(STREAMS["rows"], policy)
    assert cut.tokens == (FB, SO, *A, TO, *ROW, TC, SC, EF)


def test_plan_cut_cell_ending_with_nested_table_drops_that_child_and_closes_cell(policy):
    cut = plan(STREAMS["nested_table"], policy)
    assert cut.tokens == (FB, SO, TO, RO, CO, *A, CC, RC, TC, SC, EF)
    assert cut.closers_appended == 5


def test_plan_cut_cell_holding_only_a_nested_table_leaves_no_empty_container(policy):
    cut = plan([FB, SO, *A, TO, RO, CO, *NESTED * 10], policy)
    assert cut.tokens == (FB, SO, *A, SC, EF)


def test_plan_cut_cut_inside_byte_frame_moves_left_of_the_frame(policy):
    head = [FB, SO, PO, RN, TB, Q1, Q2, BB, byte(0x41), BE, Q1]
    block = [BB, byte(0xC3), byte(0xA9), BE, Q1]
    cut = plan([*head, *block * 10], policy)
    assert cut.cut_at == len(head)
    assert cut.tokens == (*head, TE, RNC, PC, SC, EF)
    assert cut.text_tokens_kept == 4


@dataclass(frozen=True, slots=True)
class _NoSectionClose(cg.CompositeGrammarController):
    def _structural_domain(self, state):
        ids = cg.CompositeGrammarController._structural_domain(self, state)
        return tuple(i for i in ids if i != ev.TOKEN_IDS["SECTION_CLOSE"])


def test_plan_cut_nothing_closable_raises_refused_closure_failed(policy):
    broken = _NoSectionClose(
        vocabulary=CONTROLLER.vocabulary,
        capability_profile_id=CONTROLLER.capability_profile_id,
        structural_profile=CONTROLLER.structural_profile,
        capability_excluded_local_ids=CONTROLLER.capability_excluded_local_ids,
    )
    assert refusal(STREAMS["paragraphs"], policy, broken) == "closure_failed"


@dataclass(frozen=True, slots=True)
class _NoEndFragment(cg.CompositeGrammarController):
    def _structural_domain(self, state):
        ids = cg.CompositeGrammarController._structural_domain(self, state)
        return tuple(i for i in ids if i != ev.TOKEN_IDS["END_FRAGMENT"])


def test_plan_cut_terminator_withheld_raises_refused_closure_failed(policy):
    broken = _NoEndFragment(
        vocabulary=CONTROLLER.vocabulary,
        capability_profile_id=CONTROLLER.capability_profile_id,
        structural_profile=CONTROLLER.structural_profile,
        capability_excluded_local_ids=CONTROLLER.capability_excluded_local_ids,
    )
    assert refusal(STREAMS["paragraphs"], policy, broken) == "closure_failed"


def test_plan_cut_floor_lost_only_by_a_closure_retry_raises_refused_closure_failed(policy):
    table = [TO, RO, CO, *para(1, 2), CC, RC, TC]
    assert refusal([FB, SO, TO, RO, CO, *table * 10], policy) == "closure_failed"


def test_plan_cut_first_copy_ending_like_the_previous_block_drops_that_paragraph(policy):
    x, y, z = para(1), para(7), para(3)
    cut = plan([FB, SO, *A, *x, *y, *[*z, *y] * 10], policy)
    # deliberate (rule 4): the dropped y is already in the kept text
    assert cut.tokens == (FB, SO, *A, *x, *y, *z, SC, EF)


@pytest.mark.parametrize(
    "tokens",
    [
        # four empty paragraphs then text: legal under guard arm r4 only
        [FB, SO, *A, *[PO, PC] * 4, *para(6), *C * 10],
        # a byte frame closed before its scalar is complete
        [FB, SO, PO, RN, TB, BB, byte(0xC3), BE, *[Q1, Q2] * 40],
    ],
    ids=["empty_paragraph_bound", "byte_frame"],
)
def test_plan_cut_stream_illegal_for_the_controller_raises_refused_closure_failed(tokens, policy):
    assert refusal(tokens, policy) == "closure_failed"


def _runaway_table() -> list[int]:
    """584 tokens: 35 rows of distinct text, then 9 empty rows of four cells
    (162 tokens, a repetition of its own)."""
    text_rows = [t for i in range(35) for t in (RO, CO, *para(i % 8, i // 8), CC, RC)]
    empty_row = [RO, *[CO, PO, PC, CC] * 4, RC]
    return [TO, *text_rows, *empty_row * 9, TC]


# offset of the step cap inside a copy; the empty rows are at 421..582
@pytest.mark.parametrize("phase", [30, 200, 450, 560, 583])
def test_plan_cut_long_block_holding_empty_rows_keeps_exactly_one_copy(phase):
    block = _runaway_table()
    assert len(block) == 584
    rng = random.Random(0)
    pad = (4608 - 8 - phase) % len(block)
    head = [FB, SO, *para(*(rng.randrange(8) for _ in range(pad)))]
    tokens = (head + block * 8)[:4608]
    assert len(tokens) == 4608 and (4608 - len(head)) % len(block) == phase
    cut = plan_v1(tokens, lc.load_loop_cut_policy())
    assert cut.tokens == (*head, *block, SC, EF)


def item(q: int) -> list[int]:
    return [LIO, *para(q), LIC]


def test_plan_cut_retry_dropping_text_before_the_loop_raises_refused_closure_failed(policy):
    # the cell ends with a list, so it can only close without the whole list
    tokens = [FB, SO, *A, TO, RO, CO, LO, *item(2), *item(3), *item(4), *item(5) * 10]
    assert refusal(tokens, policy) == "closure_failed"


@pytest.mark.parametrize("image", ["INLINE_IMAGE", "FLOATING_IMAGE"])
def test_plan_cut_retry_dropping_images_before_the_loop_raises_refused_closure_failed(
    image, policy
):
    # the retry drops the whole nested table: its text is all loop, its images are not
    img = pack(image, VOCAB)
    image_rows = [t for n in (1, 2, 3) for t in (RO, CO, PO, *[img] * n, PC, CC, RC)]
    empty_row = [RO, CO, PO, PC, CC, RC]
    tokens = [FB, SO, *A, TO, RO, CO, *para(6), TO, *image_rows, *empty_row * 10]
    assert refusal(tokens, policy) == "closure_failed"


def test_plan_cut_page_break_loop_in_a_cell_drops_the_break_and_keeps_the_text(policy):
    cut = plan([FB, SO, TO, RO, CO, *A, *[PB] * 40], policy)
    assert cut.tokens == (FB, SO, TO, RO, CO, *A, CC, RC, TC, SC, EF)


def test_plan_cut_resumed_cell_that_cannot_close_is_suspended():
    controller = cg.CompositeGrammarController(
        vocabulary=VOCAB,
        capability_profile_id="test-resume",
        structural_profile=CONTROLLER.structural_profile,
    )
    frames = ("document", "section", "table", "row", "cell")
    resumed = [pack(f"RESUME_NODE({t})", VOCAB) for t in frames]
    suspends = [pack(f"SUSPEND_NODE({t})", VOCAB) for t in reversed(frames)]
    head = [FB, *resumed, *A]
    cut = lc.plan_cut(
        [*head, *NESTED * 10],
        controller=controller,
        vocabulary=VOCAB,
        capability_profile_id="test-resume",
        policy=lc.parse_loop_cut_policy(payload(), origin="t"),
    )
    assert cut.tokens == (*head, *NESTED, *suspends, EF)


@pytest.mark.parametrize("name", sorted(STREAMS))
def test_plan_cut_appends_only_closers(name, policy):
    cut = plan(STREAMS[name], policy)
    assert cut.tokens[: cut.cut_at] == tuple(STREAMS[name][: cut.cut_at])
    appended = cut.tokens[cut.cut_at :]
    assert len(appended) == cut.closers_appended
    names = {i: n for n, i in ev.TOKEN_IDS.items()}
    allowed = {"TEXT_END", "END_FRAGMENT", "END_DOCUMENT", *ev.SUSPEND_TOKEN.values()}
    for token in appended:
        closer = names[VOCAB.unpack(token).local_id]
        assert closer in allowed or closer.endswith("_CLOSE"), closer


@pytest.mark.parametrize("name", sorted(STREAMS))
def test_plan_cut_result_replays_to_terminated(name, policy):
    cut = plan(STREAMS[name], policy)
    state = cg.replay(CONTROLLER, STANDALONE_V1_PROFILE_ID, map(VOCAB.unpack, cut.tokens))
    assert state.mode == "terminated"


def test_plan_cut_no_repetition_raises_refused_no_repetition(policy):
    tokens = [FB, SO, *(t for i in range(40) for t in para(i % 8, i // 8))]
    assert refusal(tokens, policy) == "no_repetition"


def test_plan_cut_loop_from_page_start_raises_refused_below_floor(make_policy):
    assert refusal(STREAMS["paragraphs"], make_policy(min_kept_text_tokens=5)) == "below_floor"


# -- loop-cut.v1: a tail without letters or digits (RFC004-ERRATA-027) ------------

#: Text of the fixture vocabulary's Qwen ids: 0-3 are words, 4 and up are filler marks.
FILLER = {4: "\u00ad", 5: "\u2010", 6: "\u2013\u2013", 7: "\ufffd"}


def decode_text(ids) -> str:
    return "".join(FILLER.get(i, "slovo") for i in ids)


@pytest.fixture
def policy_v1(make_policy):
    return make_policy(
        policy_id="loop-cut.v1", semantics="loop-cut-semantics/2", filler_tail_min_tokens=20
    )


def irregular(n: int, *, marks=(4, 5, 6)) -> list[int]:
    """`n` filler tokens in an order that never repeats itself exactly."""
    rng = random.Random(7)
    return [qwen(rng.choice(marks), VOCAB) for _ in range(n)]


def plan_v1(tokens, policy) -> lc.CutPlan:
    return lc.plan_cut(
        tokens,
        controller=CONTROLLER,
        vocabulary=VOCAB,
        capability_profile_id=STANDALONE_V1_PROFILE_ID,
        policy=policy,
        decode_text=decode_text,
    )


def test_load_loop_cut_policy_default_is_v1_with_the_numbers_of_v0():
    v0, v1 = lc.load_loop_cut_policy(lc.POLICY_V0_PATH), lc.load_loop_cut_policy()
    assert (v0.policy_id, v0.filler_tail_min_tokens) == ("loop-cut.v0", None)
    assert (v1.policy_id, v1.status, v1.filler_tail_min_tokens) == ("loop-cut.v1", "RATIFIED", 256)
    for field in POLICY_NUMBERS:
        assert getattr(v0, field) == getattr(v1, field)


@pytest.mark.parametrize(
    "overrides",
    [
        {"filler_tail_min_tokens": 20},  # v0 has no such number
        {"policy_id": "loop-cut.v1"},  # v1 with v0's semantics
        {"policy_id": "loop-cut.v1", "semantics": "loop-cut-semantics/2"},  # number missing
        {
            "policy_id": "loop-cut.v1",
            "semantics": "loop-cut-semantics/2",
            "filler_tail_min_tokens": 0,
        },
    ],
)
def test_parse_loop_cut_policy_version_and_filler_number_must_agree(overrides):
    with pytest.raises(ValueError):
        lc.parse_loop_cut_policy(payload(**overrides), origin="t")


def test_plan_cut_irregular_filler_to_the_cap_is_cut_only_by_v1(policy, policy_v1):
    text = [*HEAD, PO, RN, TB, Q1, Q2]
    tokens = [*text, *irregular(200)]
    assert refusal(tokens, policy) == "no_repetition"
    cut = plan_v1(tokens, policy_v1)
    assert cut.loop_start == len(text)
    assert cut.tokens[: cut.cut_at] == (*text, tokens[len(text)])
    assert cut.tokens[cut.cut_at :] == (TE, RNC, PC, SC, EF)


def test_plan_cut_v1_exact_run_before_the_filler_tail_joins_the_chain(policy_v1):
    # soft hyphens, then one word, then the irregular tail: the known page's shape
    text = [*HEAD, PO, RN, TB, Q1, Q2]
    tokens = [*text, *[qwen(4, VOCAB)] * 30, Q1, *irregular(200)]
    assert plan_v1(tokens, policy_v1).loop_start == len(text)


def test_plan_cut_v1_exact_loop_inside_the_tail_does_not_move_the_cut_right(policy, policy_v1):
    text = [*HEAD, PO, RN, TB, Q1, Q2]
    tokens = [*text, *irregular(200), *[qwen(4, VOCAB), qwen(5, VOCAB)] * 20]
    assert plan(tokens, policy).loop_start > len(text) + 100
    assert plan_v1(tokens, policy_v1).loop_start == len(text)


@pytest.mark.parametrize("name", sorted(STREAMS))
def test_plan_cut_v1_streams_v0_already_cuts_stay_the_same(name, policy, policy_v1):
    assert plan_v1(STREAMS[name], policy_v1) == plan(STREAMS[name], policy)


@pytest.mark.parametrize(
    "tail",
    [
        [*irregular(100), Q1],  # a word at the very end
        [*irregular(15)],  # shorter than the policy's number
        [*irregular(100), BB, VOCAB.pack(cv.ByteValueRef(0xC3))],  # raw bytes: text
        [*irregular(100), TAB, *irregular(15)],  # a leaf ends the tail
    ],
    ids=["word_last", "short", "bytes", "leaf"],
)
def test_plan_cut_v1_tail_that_is_not_filler_stays_failed(tail, policy_v1):
    tokens = [*HEAD, PO, RN, TB, Q1, Q2, *tail]
    with pytest.raises(lc.LoopCutRefused, match="no_repetition"):
        plan_v1(tokens, policy_v1)


def test_plan_cut_v1_partial_characters_that_decode_to_a_letter_are_not_filler(policy_v1):
    tokens = [*HEAD, PO, RN, TB, Q1, Q2, *irregular(200, marks=(4, 5, 7))]

    def joined(ids):  # one id alone is an incomplete character, together they are a letter
        return "\u4e00" * len(ids) if len(ids) > 1 else decode_text(ids)

    with pytest.raises(lc.LoopCutRefused, match="no_repetition"):
        lc.plan_cut(
            tokens,
            controller=CONTROLLER,
            vocabulary=VOCAB,
            capability_profile_id=STANDALONE_V1_PROFILE_ID,
            policy=policy_v1,
            decode_text=joined,
        )


def test_plan_cut_v1_page_of_filler_only_raises_refused_below_floor(policy_v1):
    with pytest.raises(lc.LoopCutRefused, match="below_floor"):
        plan_v1([FB, SO, PO, RN, TB, *irregular(200)], policy_v1)


def test_plan_cut_v1_without_a_text_decoder_raises_value_error(policy_v1):
    with pytest.raises(ValueError, match="decode_text"):
        plan([*HEAD, PO, RN, TB, Q1, Q2, *irregular(200)], policy_v1)


def test_plan_cut_v1_exact_loop_that_begins_before_the_filler_tail_keeps_v0_result(
    policy, policy_v1
):
    tokens = [*HEAD, *para(4, 5) * 20]  # an exact loop that is a filler tail too
    assert plan_v1(tokens, policy_v1) == plan(tokens, policy)


def test_plan_cut_v1_too_little_text_before_the_tail_falls_back_to_v0_result(make_policy):
    numbers = {"min_kept_text_tokens": 6}
    v1 = make_policy(
        policy_id="loop-cut.v1",
        semantics="loop-cut-semantics/2",
        filler_tail_min_tokens=20,
        **numbers,
    )
    text = [FB, SO, PO, RN, TB, Q1, Q2, Q1]
    loop = [qwen(4, VOCAB), qwen(5, VOCAB)] * 20
    tokens = [*text, *irregular(200), *loop]
    assert plan_v1(tokens, v1) == plan(tokens, make_policy(**numbers))
    # without an exact loop at the cap there is nothing to fall back to
    with pytest.raises(lc.LoopCutRefused, match="below_floor"):
        plan_v1([*text, *irregular(200)], v1)
