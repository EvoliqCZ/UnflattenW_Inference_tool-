"""Property tests: the Grammar Controller can never be walked into an
illegal or unbalanced state by choosing only from allowed_events()."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from unflatten.model import events_vocab as ev
from unflatten.model.grammar import allowed_events, fresh, step

MAX_STEPS = 300

PROFILES = ("word-core-v0", "word-visual-v1")

_OPEN_BY_TOKEN = {v: k for k, v in ev.OPEN_TOKEN.items()}
_CLOSE_BY_TOKEN = {v: k for k, v in ev.CLOSE_TOKEN.items()}
_RESUME_BY_TOKEN = {v: k for k, v in ev.RESUME_TOKEN.items()}
_SUSPEND_BY_TOKEN = {v: k for k, v in ev.SUSPEND_TOKEN.items()}
_LEAF_BY_TOKEN = {v: k for k, v in ev.LEAF_TOKEN.items()}

_FRAGMENT_ONLY_TOKENS = (
    set(ev.RESUME_TOKEN.values())
    | set(ev.SUSPEND_TOKEN.values())
    | {"FRAGMENT_BEGIN", "END_FRAGMENT"}
)


def _walk(draw_index, start_token=None, profile="word-core-v0"):
    """Random walk guided only by allowed_events; returns the token list."""
    state = fresh(profile)
    tokens = []
    if start_token is not None:
        tokens.append(start_token)
        state = step(state, start_token)
    for step_no in range(MAX_STEPS):
        allowed = sorted(allowed_events(state))
        if not allowed:
            break
        token = allowed[draw_index(step_no, len(allowed))]
        tokens.append(token)
        state = step(state, token)
    return tokens, state


def _check_masks_mode_pure(tokens, profile="word-core-v0"):
    """Replay `tokens` asserting mode purity of every mask along the way:
    document walks never expose fragment-protocol tokens, fragment walks
    never expose END_DOCUMENT."""
    state = fresh(profile)
    mode = None
    for token in tokens:
        if mode is None and token in ("DOCUMENT_OPEN", "FRAGMENT_BEGIN"):
            mode = "fragment" if token == "FRAGMENT_BEGIN" else "document"
        state = step(state, token)
        allowed = allowed_events(state)
        if mode == "document":
            assert not (allowed & _FRAGMENT_ONLY_TOKENS), (token, sorted(allowed))
        elif mode == "fragment":
            assert "END_DOCUMENT" not in allowed, (token, sorted(allowed))


def _check_balance(tokens, profile="word-core-v0"):
    """Decode a token walk back to a type stack and assert it is a legal
    (possibly incomplete) tree serialization at every prefix. Mode-aware:
    a document walk may only terminate with END_DOCUMENT, a fragment walk
    only with END_FRAGMENT, and fragment-protocol tokens never appear in
    document mode."""
    stack = []  # [node_type, resumed, child_count]
    text_open = False
    terminated = False
    mode = None
    for token in tokens:
        assert token in ev.TOKENS
        assert not terminated
        if mode is None:
            mode = "fragment" if token == "FRAGMENT_BEGIN" else "document"
        if token in _FRAGMENT_ONLY_TOKENS:
            assert mode == "fragment", f"fragment token {token} in document mode"
        if token in _LEAF_BY_TOKEN:
            leaf = _LEAF_BY_TOKEN[token]
            if leaf == "note_ref":
                assert not any(f[0] in ("footnote", "endnote") for f in stack), (
                    f"note_ref inside a note body over stack {stack}"
                )
            if stack:
                stack[-1][2] += 1
        elif token in _OPEN_BY_TOKEN:
            opened = _OPEN_BY_TOKEN[token]
            if opened == "table" and profile == "word-core-v0":
                assert not any(f[0] == "table" for f in stack), "nested table under v0"
            if stack:
                stack[-1][2] += 1
            stack.append([opened, False, 0])
        elif token in _CLOSE_BY_TOKEN:
            assert not text_open
            assert stack and stack[-1][0] == _CLOSE_BY_TOKEN[token], (
                f"unbalanced close {token} over stack {stack}"
            )
            frame = stack.pop()
            if frame[0] == "hyperlink" and not frame[1]:
                assert frame[2] >= 1, "empty hyperlink closed (schema minItems 1)"
        elif token in _RESUME_BY_TOKEN:
            resumed = _RESUME_BY_TOKEN[token]
            if not stack:
                # resume chains are anchored: only the document frame may
                # be resumed at empty stack
                assert resumed == "document", f"unanchored resume {token}"
            stack.append([resumed, True, 0])
        elif token in _SUSPEND_BY_TOKEN:
            assert not text_open
            assert stack and stack[-1][0] == _SUSPEND_BY_TOKEN[token]
            stack.pop()
        elif token == "TEXT_BEGIN":
            assert stack and stack[-1][0] == "run" and not text_open
            text_open = True
        elif token == "TEXT_END":
            assert text_open
            text_open = False
        elif token == "END_DOCUMENT":
            assert mode == "document", "END_DOCUMENT in fragment mode"
            assert not stack and not text_open
            terminated = True
        elif token == "END_FRAGMENT":
            assert mode == "fragment", "END_FRAGMENT in document mode"
            assert not stack and not text_open
            terminated = True
        elif token == "FRAGMENT_BEGIN":
            assert not stack
    if terminated:
        assert not stack
    if profile == "word-core-v0":
        # nested-table invariant on the residual stack too
        assert sum(1 for f in stack if f[0] == "table") <= 1


@pytest.mark.parametrize("profile", PROFILES)
@settings(max_examples=200, deadline=None)
@given(st.data())
def test_random_walks_never_raise_and_stay_balanced(profile, data):
    def draw_index(step_no, n):
        return data.draw(st.integers(0, n - 1), label=f"step{step_no}")

    tokens, state = _walk(draw_index, profile=profile)
    _check_balance(tokens, profile)
    # terminal states allow nothing; non-terminal states allow only alphabet tokens
    assert allowed_events(state) <= ev.TOKENS


@pytest.mark.parametrize("profile", PROFILES)
@settings(max_examples=200, deadline=None)
@given(st.data())
def test_fragment_walks_never_raise_and_stay_balanced(profile, data):
    """Fragment-mode fuzz profile: every walk starts FRAGMENT_BEGIN so the
    resume/suspend protocol itself is exercised, not just document mode."""

    def draw_index(step_no, n):
        return data.draw(st.integers(0, n - 1), label=f"step{step_no}")

    tokens, state = _walk(draw_index, start_token="FRAGMENT_BEGIN", profile=profile)
    _check_balance(tokens, profile)
    _check_masks_mode_pure(tokens, profile)
    assert allowed_events(state) <= ev.TOKENS


@pytest.mark.parametrize("profile", PROFILES)
@settings(max_examples=200, deadline=None)
@given(st.data())
def test_alphabet_closure_no_unknown_token_ever_allowed(profile, data):
    """No reachable state ever allows a token outside the alphabet, or one
    outside the ACTIVE PROFILE's node types — under word-core-v0 that is
    still nothing hyperlink-like — and no mask outside fragment mode ever
    contains fragment-protocol tokens."""
    eligible = ev.node_types(profile)
    ineligible = (frozenset(ev.CONTAINER_TYPES) | frozenset(ev.LEAF_TYPES)) - eligible
    forbidden = {ev.OPEN_TOKEN[t] for t in ineligible if t in ev.OPEN_TOKEN}
    forbidden |= {ev.CLOSE_TOKEN[t] for t in ineligible if t in ev.CLOSE_TOKEN}
    forbidden |= {ev.LEAF_TOKEN[t] for t in ineligible if t in ev.LEAF_TOKEN}
    forbidden |= {ev.RESUME_TOKEN[t] for t in ineligible if t in ev.RESUME_TOKEN}
    forbidden |= {ev.SUSPEND_TOKEN[t] for t in ineligible if t in ev.SUSPEND_TOKEN}
    state = fresh(profile)
    mode = None
    for step_no in range(60):
        allowed = sorted(allowed_events(state))
        if not allowed:
            break
        for token in allowed:
            assert token in ev.TOKENS
            assert "PAGE_OPEN" not in token
            assert token not in forbidden, (profile, token)
        if mode == "document":
            assert not (set(allowed) & _FRAGMENT_ONLY_TOKENS)
        elif mode == "fragment":
            assert "END_DOCUMENT" not in allowed
        token = allowed[data.draw(st.integers(0, len(allowed) - 1), label=f"s{step_no}")]
        if mode is None and token in ("DOCUMENT_OPEN", "FRAGMENT_BEGIN"):
            mode = "fragment" if token == "FRAGMENT_BEGIN" else "document"
        state = step(state, token)


@pytest.mark.parametrize("profile", PROFILES)
def test_greedy_close_walk_terminates(profile):
    """Preferring closing/terminating tokens always reaches a terminal
    state well within budget (no dead ends, no forced infinite opens)."""
    priority = ["END_DOCUMENT", "END_FRAGMENT", "TEXT_END", "DOCUMENT_CLOSE"]
    state = fresh(profile)
    state = step(state, "DOCUMENT_OPEN")
    for _ in range(MAX_STEPS):
        allowed = allowed_events(state)
        if not allowed:
            return
        for want in priority:
            if want in allowed:
                state = step(state, want)
                break
        else:
            closes = sorted(t for t in allowed if t.endswith("_CLOSE"))
            if closes:
                state = step(state, closes[0])
            elif "PARAGRAPH_OPEN" in allowed:
                # e.g. a cell cannot close before it holds a paragraph,
                # and a hyperlink cannot close while it is empty
                state = step(state, "PARAGRAPH_OPEN")
            elif "TAB" in allowed:
                state = step(state, "TAB")
            else:
                state = step(state, sorted(allowed)[0])
    raise AssertionError("greedy close walk did not terminate within budget")


@pytest.mark.parametrize("profile", PROFILES)
def test_greedy_fragment_walk_terminates(profile):
    """Same termination guarantee for fragment mode, through a resume chain."""
    for prefix in (
        ["FRAGMENT_BEGIN"],
        ["FRAGMENT_BEGIN", "RESUME_NODE(document)"],
        ["FRAGMENT_BEGIN", "RESUME_NODE(document)", "RESUME_NODE(section)"],
    ):
        state = fresh(profile)
        for token in prefix:
            state = step(state, token)
        for _ in range(MAX_STEPS):
            allowed = allowed_events(state)
            if not allowed:
                break
            for want in ("END_FRAGMENT", "TEXT_END"):
                if want in allowed:
                    state = step(state, want)
                    break
            else:
                suspends = sorted(t for t in allowed if t.startswith("SUSPEND_NODE("))
                closes = sorted(t for t in allowed if t.endswith("_CLOSE"))
                if suspends:
                    state = step(state, suspends[0])
                elif closes:
                    state = step(state, closes[0])
                elif "PARAGRAPH_OPEN" in allowed:
                    state = step(state, "PARAGRAPH_OPEN")
                else:
                    state = step(state, sorted(allowed)[0])
        else:
            raise AssertionError(f"greedy fragment walk did not terminate: {prefix}")
        assert allowed_events(state) == frozenset()
