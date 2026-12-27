from __future__ import annotations

from unflatten.layout_expert import plan
from unflatten.layout_expert.plan import plan_tables


def test_plan_matches_by_half_of_the_smaller_box_one_to_one():
    moe = [("a", (0, 0, 100, 100)), ("b", (0, 0, 100, 100))]
    expert = [(0, 0, 100, 100), (0, 0, 60, 100)]
    p = plan_tables(moe, expert)
    # best overlap first: a <-> expert 0; b then takes expert 1 (inter 6000 >= half of 6000)
    assert p.matched == {"a": 0, "b": 1}
    assert p.new == () and p.skipped == ()


def test_plan_small_overlap_below_half_does_not_match():
    p = plan_tables([("a", (0, 0, 100, 100))], [(60, 0, 160, 100)])
    assert p.matched == {}
    assert p.skipped == (0,)


def test_plan_box_sharing_under_a_tenth_with_every_table_is_new():
    p = plan_tables([("a", (0, 0, 100, 100))], [(0, 95, 100, 195), (300, 300, 400, 400)])
    assert p.new == (0, 1) and p.skipped == () and p.matched == {}


def test_plan_box_overlapping_a_table_it_does_not_match_is_skipped():
    moe = [("a", (0, 0, 100, 100))]
    expert = [(0, 0, 100, 100), (0, 0, 100, 100)]
    p = plan_tables(moe, expert)
    assert p.matched == {"a": 0}
    assert p.skipped == (1,)


def test_plan_constants_are_pinned():
    assert plan.TABLE_MATCH_MIN_SHARE == 0.5
    assert plan.NEW_TABLE_MAX_TABLE_OVERLAP == 0.1


def test_plan_empty_inputs():
    assert plan_tables([], []).matched == {}
    p = plan_tables([], [(0, 0, 5, 5)])
    assert p.new == (0,)


def test_plan_match_at_exactly_half_of_the_smaller_box_is_matched():
    p = plan_tables([("a", (0, 0, 100, 100))], [(50, 0, 150, 100)])
    assert p.matched == {"a": 0}


def test_plan_box_sharing_exactly_a_tenth_with_a_table_is_skipped():
    p = plan_tables([("a", (0, 0, 100, 100))], [(0, 90, 100, 190)])
    assert p.skipped == (0,) and p.new == ()
