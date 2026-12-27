"""`story-retry.v0` (PROPOSED, default off): a finished decode whose header/footer holds more
than `threshold` tokens is decoded a second time with that story kind banned; kinds that were
short are kept. The pattern comes from the model's own first decode (never from gold).
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import story_retry as sr  # noqa: E402
from unflatten.model.capability_profile import (  # noqa: E402
    STANDALONE_V1_PROFILE_ID,
    V15_HYPERLINK_FLAT_PROFILE_ID,
)
from unflatten.model.free_running_decode import (  # noqa: E402
    DecodeConfig,
    decode_free_running,
)

from .loop_guard_v2_fixtures import pack, qwen  # noqa: E402
from .test_loop_guard_v3_default_unchanged import CONTROLLER, EF, FB, PC, PO, SC, SO, VOCAB

HO, HC, FO, FC = (
    pack(n, VOCAB) for n in ("HEADER_OPEN", "HEADER_CLOSE", "FOOTER_OPEN", "FOOTER_CLOSE")
)
RUNO, RUNC, TB, TE = (pack(n, VOCAB) for n in ("RUN_OPEN", "RUN_CLOSE", "TEXT_BEGIN", "TEXT_END"))
Q = qwen(3, VOCAB)
PARA = [PO, RUNO, TB, Q, TE, RUNC, PC]  # one non-empty paragraph, 7 tokens
POLICY = "story-retry.v0"


class _Page:
    """Decided from the last accepted token only. Wants `FB SO`, then `header` paragraphs in a
    header (then closes it), `footer` paragraphs in a footer, then `body` body paragraphs, then
    `SC EF`. When the story open it wants is banned it falls back to the body (`PO` ranked
    second). `forever_without_header` never ends a body that has no header (so the retry, which
    bans the header, exceeds `max_steps`)."""

    def __init__(self, *, header=0, footer=0, body=2, forever_without_header=False):
        self.accepted: list[int] = []
        self.header, self.footer, self.body = header, footer, body
        self.forever_without_header = forever_without_header

    def encode_prefix(self, batch):
        self.accepted = []  # a new decode starts here (the retry reuses this object)
        return None, torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        self.accepted.append(int(new_token_id))
        return state, torch.zeros(1, 1)

    def _in_story(self):
        opens = [i for i, t in enumerate(self.accepted) if t in (HO, FO)]
        if not opens:
            return None
        i = opens[-1]
        closed = any(t in (HC, FC) for t in self.accepted[i:])
        return None if closed else (self.accepted[i], i)

    def _plan(self):
        acc, last = self.accepted, (self.accepted[-1] if self.accepted else None)
        if last is None:
            return [FB]
        if last == FB:
            return [SO]
        story = self._in_story()
        paragraphs = acc.count(PC)
        if last == SO:
            if self.header:
                return [HO, PO]
            if self.footer:
                return [FO, PO]
            return [PO]
        if last in (HO, FO):
            return [PO]
        if last in (HC, FC):
            if last == HC and self.footer and FO not in acc:
                return [FO, PO]
            return [PO]
        if last == PC:
            if story is not None:
                kind, _ = story
                n_story = sum(1 for t in acc[story[1] :] if t == PC)
                limit = self.header if kind == HO else self.footer
                return [HC if kind == HO else FC] if n_story >= limit else [PO]
            body_done = paragraphs >= self.header + self.footer + self.body
            forever = self.forever_without_header and HO not in acc
            if body_done and not forever:
                return [SC]
            return [PO]
        if last == SC:
            return [EF]
        return {PO: [RUNO], RUNO: [TB], TB: [Q], Q: [TE], TE: [RUNC], RUNC: [PC]}[last]

    def composite_head(self, hidden):
        logits = torch.zeros(1, VOCAB.ranges.total_count)
        for rank, packed in enumerate(self._plan()):
            logits[0, packed] = 100.0 - 50 * rank
        return logits


def _policy(tmp_path, *, threshold=20, status="PROPOSED", **overrides):
    obj = json.loads(sr.POLICY_PATH.read_text())
    obj.update(threshold_tokens=threshold, status=status, **overrides)
    path = tmp_path / "story_retry_policy.json"
    path.write_text(json.dumps(obj))
    return str(path)


def _run(model, *, policy_path=None, loop_guard="v2", max_steps=4096):
    return decode_free_running(
        model=model,
        controller=CONTROLLER,
        vocabulary=VOCAB,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=DecodeConfig(
            capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID,
            max_steps=max_steps,
            loop_guard=loop_guard,
            story_retry=POLICY if policy_path is not None else None,
            story_retry_policy_path=policy_path,
        ),
    )


def _record(raw) -> dict:
    (record,) = [i for i in raw.issues if isinstance(i, dict) and i["kind"] == "story_retry"]
    return record


def _kinds(raw):
    return {"H": HO in raw.accepted_tokens, "F": FO in raw.accepted_tokens}


# -- pure functions ------------------------------------------------------------------


def test_story_lengths_counts_tokens_strictly_inside_each_story():
    stream = [FB, SO, HO, *PARA, HC, FO, *PARA, *PARA, FC, *PARA, SC, EF]
    assert sr.story_lengths(stream, VOCAB) == [("header", 7), ("footer", 14)]


def test_story_lengths_counts_an_unclosed_story_to_the_end_of_the_stream():
    assert sr.story_lengths([FB, SO, HO, *PARA], VOCAB) == [("header", 7)]


def test_retry_pattern_none_when_every_story_is_within_the_threshold():
    assert sr.retry_pattern([("header", 20), ("footer", 3)], 20) is None


def test_retry_pattern_drops_only_the_over_long_kind():
    p = sr.retry_pattern([("header", 5), ("footer", 99)], 20)
    assert (p.has_header, p.has_footer, p.source) == (True, False, sr.PATTERN_SOURCE)


def test_retry_pattern_for_a_lone_over_long_header_bans_both():
    p = sr.retry_pattern([("header", 99)], 20)
    assert (p.has_header, p.has_footer) == (False, False)


@pytest.mark.parametrize("bad", [0, -1, True, "20", 2.5])
def test_policy_rejects_a_threshold_that_is_not_a_positive_integer(tmp_path, bad):
    with pytest.raises(ValueError, match="threshold_tokens"):
        sr.load_story_retry_policy(_policy(tmp_path, threshold=bad))


def test_packaged_policy_is_proposed_with_a_null_threshold():
    policy = sr.load_story_retry_policy()
    assert policy.status == "PROPOSED" and policy.threshold_tokens is None


# -- config ----------------------------------------------------------------------------


def test_config_default_is_off():
    config = DecodeConfig(capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID)
    assert config.story_retry is None and config.story_retry_policy_path is None


def test_config_refuses_a_null_threshold():
    with pytest.raises(ValueError, match="no threshold is frozen"):
        DecodeConfig(capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID, story_retry=POLICY)


def test_config_refuses_a_non_standalone_profile(tmp_path):
    with pytest.raises(ValueError, match="standalone-page"):
        DecodeConfig(
            capability_profile_id="word-core-v0",
            story_retry=POLICY,
            story_retry_policy_path=_policy(tmp_path),
        )


def test_config_refuses_an_unknown_policy_id(tmp_path):
    with pytest.raises(ValueError, match="story_retry must be"):
        DecodeConfig(
            capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID,
            story_retry="story-retry.v9",
            story_retry_policy_path=_policy(tmp_path),
        )


def test_config_refuses_to_combine_with_a_page_start_policy(tmp_path):
    with pytest.raises(ValueError, match="page_start_policy"):
        DecodeConfig(
            capability_profile_id=V15_HYPERLINK_FLAT_PROFILE_ID,
            page_start_policy="page-start-story.v0",
            story_retry=POLICY,
            story_retry_policy_path=_policy(tmp_path),
        )


def test_config_accepts_the_other_standalone_profile(tmp_path):
    DecodeConfig(
        capability_profile_id=STANDALONE_V1_PROFILE_ID,
        story_retry=POLICY,
        story_retry_policy_path=_policy(tmp_path),
    )


# -- decode ----------------------------------------------------------------------------
