"""`loop-cut.v1`: a page from the tokens decoded before a never-ending repetition.

Input is the accepted tokens of a `DecodeMaxStepsExceeded`. The module finds
where the repetition that lasts to the cap begins, keeps one copy of the
repeated block and closes the open nodes with grammar closers. It never adds an
opening token, a leaf or text, and runs no decoder forward.
`cut_hypothesis` builds the hypothesis of the cut page (RFC004-ERRATA-024).

Policy numbers live only in the policy files. `loop-cut.v0`
(`loop_cut_policy.json`, DEC-103) finds exact repetition. `loop-cut.v1`
(`loop_cut_policy_v1.json`, RFC004-ERRATA-027, DEC-106), the one in use, also
ends the text at a tail to the cap that holds no letter and no digit.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from unflatten.ast.canonical_json import to_canonical_json
from unflatten.model import composite_grammar as cg
from unflatten.model import events_vocab as ev
from unflatten.model.composite_vocab import (
    ByteControlRef,
    CompositeVocabulary,
    QwenRef,
    StructuralRef,
    TokenRef,
)
from unflatten.model.exact_text import ByteFrameInvalid
from unflatten.model.free_running_decode import DecodeMaxStepsExceeded
from unflatten.model.node_lifecycle import NodeLifecycleTracker, NodeState
from unflatten.model.prediction_ir import RawDocumentHypothesis
from unflatten.model.region_decode import decode_regions
from unflatten.model.typed_decode import decode_typed

POLICY_V0_PATH = Path(__file__).with_name("loop_cut_policy.json")
POLICY_V1_PATH = Path(__file__).with_name("loop_cut_policy_v1.json")
POLICY_PATH = POLICY_V1_PATH
POLICY_SCHEMA = "loop-cut-policy/1"
POLICY_ID = "loop-cut.v0"
POLICY_SEMANTICS = "loop-cut-semantics/1"
POLICY_V1_ID = "loop-cut.v1"
_SEMANTICS = {POLICY_ID: POLICY_SEMANTICS, POLICY_V1_ID: "loop-cut-semantics/2"}
ISSUE_KIND = "loop_cut"
COUNT_PREFIX = "loop_cut:"
REFUSAL_REASONS = (
    "no_repetition",
    "below_floor",
    "closure_failed",
    "anchor_missing",
    "visual_hidden_missing",
    "policy_not_ratified",
)

_NUMBERS = (
    "period_max",
    "min_copies",
    "min_region_tokens",
    "chain_gap_max_tokens",
    "min_kept_text_tokens",
)
_NAMES = {local_id: name for name, local_id in ev.TOKEN_IDS.items()}
_LEAVES = frozenset(ev.LEAF_TOKEN.values())
_IMAGES = frozenset(ev.LEAF_TOKEN[t] for t in ("inline_image", "floating_image"))
_OPENERS = frozenset((*ev.OPEN_TOKEN.values(), *ev.RESUME_TOKEN.values(), ev.TEXT_BEGIN))


# -- policy ----------------------------------------------------------------------


@dataclass(frozen=True)
class LoopCutPolicy:
    path: str
    policy_id: str
    sha256: str
    status: str
    period_max: int
    min_copies: int
    min_region_tokens: int
    chain_gap_max_tokens: int
    min_kept_text_tokens: int
    #: `loop-cut.v1` only: the fewest text tokens of a tail without letters or digits.
    filler_tail_min_tokens: int | None = None


def loop_cut_policy_sha256(obj: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(to_canonical_json(obj)).hexdigest()


def parse_loop_cut_policy(obj: Mapping[str, Any], *, origin: str) -> LoopCutPolicy:
    """Validate a policy object; `ValueError` naming `origin` and the field."""
    policy_id = obj.get("policy_id")
    if policy_id not in _SEMANTICS:
        raise ValueError(
            f"{origin}: policy_id must be one of {list(_SEMANTICS)}, got {policy_id!r}"
        )
    for field, expected in (("schema", POLICY_SCHEMA), ("semantics", _SEMANTICS[policy_id])):
        if obj.get(field) != expected:
            raise ValueError(f"{origin}: {field} must be {expected!r}, got {obj.get(field)!r}")
    status = obj.get("status")
    if status not in ("PROPOSED", "RATIFIED"):
        raise ValueError(f"{origin}: status must be PROPOSED or RATIFIED, got {status!r}")
    numbers = _NUMBERS
    if policy_id == POLICY_V1_ID:
        numbers = (*_NUMBERS, "filler_tail_min_tokens")
    elif "filler_tail_min_tokens" in obj:
        raise ValueError(f"{origin}: filler_tail_min_tokens is not a number of {policy_id}")
    for field in numbers:
        value = obj.get(field)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{origin}: {field} must be a positive integer, got {value!r}")
    return LoopCutPolicy(
        path=origin,
        policy_id=policy_id,
        sha256=loop_cut_policy_sha256(obj),
        status=status,
        **{field: obj[field] for field in numbers},
    )


@functools.lru_cache(maxsize=8)
def _load_policy_file(path: str) -> LoopCutPolicy:
    try:
        obj = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"loop cut policy {path} cannot be read: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"loop cut policy {path} must hold a JSON object")
    return parse_loop_cut_policy(obj, origin=path)


def load_loop_cut_policy(path: Path | str | None = None) -> LoopCutPolicy:
    """Load (memoised per path) `path`, or `POLICY_PATH` as it is at call time."""
    return _load_policy_file(str(POLICY_PATH if path is None else path))


class LoopCutRefused(ValueError):
    """The page is not cut; it fails as it would without this policy."""

    def __init__(self, reason: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown loop cut refusal reason {reason!r}")
        super().__init__(f"loop cut refused: {reason}")
        self.reason = reason


# -- detector ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Region:
    """`tokens[i] == tokens[i + period]` for `start <= i < end - period`."""

    start: int
    end: int
    period: int


def _long_enough(region: Region, policy: LoopCutPolicy) -> bool:
    needed = max(policy.min_copies * region.period, policy.min_region_tokens)
    return region.end - region.start >= needed


def find_regions(tokens: Sequence[int], policy: LoopCutPolicy) -> tuple[Region, ...]:
    """Non-overlapping repetition regions, left to right."""
    values = np.asarray(tokens, dtype=np.int64)
    candidates: list[Region] = []
    for period in range(1, min(policy.period_max, len(values) - 1) + 1):
        equal = values[:-period] == values[period:]
        edges = np.flatnonzero(np.diff(np.concatenate(([False], equal, [False]))))
        for first, past in edges.reshape(-1, 2).tolist():
            region = Region(first, past + period, period)
            if _long_enough(region, policy):
                candidates.append(region)

    regions: list[Region] = []
    while candidates:
        chosen = min(candidates, key=lambda r: (r.start, r.period))
        regions.append(chosen)
        clipped = (Region(max(r.start, chosen.end), r.end, r.period) for r in candidates)
        candidates = [r for r in clipped if _long_enough(r, policy)]
    return tuple(regions)


def never_ending_chain(
    regions: Sequence[Region], n_tokens: int, policy: LoopCutPolicy
) -> tuple[Region, ...]:
    """The regions that run into the cap with no real gap, first region first."""
    gap = policy.chain_gap_max_tokens
    if not regions or n_tokens - regions[-1].end > gap:
        return ()
    first = len(regions) - 1
    while first > 0 and regions[first].start - regions[first - 1].end <= gap:
        first -= 1
    return tuple(regions[first:])


def filler_tail_start(
    refs: Sequence[TokenRef], decode_text: Callable[[Sequence[int]], str], policy: LoopCutPolicy
) -> int | None:
    """Where the tail to the cap without a letter or a digit begins, at its first text token;
    `None` when it is too short. Opening and closing tokens may lie between the filler; a leaf
    (an image, a field) and raw bytes end the tail."""
    text: list[int] = []
    start, filler = len(refs), {}
    for index in range(len(refs) - 1, -1, -1):
        ref = refs[index]
        if isinstance(ref, QwenRef):
            if ref.native_id not in filler:
                piece = decode_text([ref.native_id])
                filler[ref.native_id] = not any(char.isalnum() for char in piece)
            if not filler[ref.native_id]:
                break
            text.append(ref.native_id)
            start = index
        elif not isinstance(ref, StructuralRef) or _NAMES[ref.local_id] in _LEAVES:
            break
    if len(text) < policy.filler_tail_min_tokens:
        return None
    # tokens that are parts of one character say what they are only together
    if any(char.isalnum() for char in decode_text(text[::-1])):
        return None
    return start


def _chains(
    tokens: Sequence[int],
    refs: Sequence[TokenRef],
    policy: LoopCutPolicy,
    decode_text: Callable[[Sequence[int]], str] | None,
) -> tuple[tuple[Region, ...], ...]:
    """The chains to cut at, first choice first; `loop-cut.v1` keeps `v0`'s chain as the second."""
    regions = find_regions(tokens, policy)
    chain = never_ending_chain(regions, len(tokens), policy)
    exact = (chain,) if chain else ()
    if policy.filler_tail_min_tokens is None:
        return exact
    if decode_text is None:
        raise ValueError(f"{policy.policy_id} needs decode_text")
    tail = filler_tail_start(refs, decode_text, policy)
    if tail is None or (chain and chain[0].start <= tail):
        return exact
    before = (Region(r.start, min(r.end, tail), r.period) for r in regions if r.start < tail)
    joined = [r for r in before if _long_enough(r, policy)]
    with_tail = never_ending_chain([*joined, Region(tail, len(tokens), 1)], len(tokens), policy)
    return (with_tail, *exact)


# -- cut and closure ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CutPlan:
    tokens: tuple[int, ...]  # kept prefix + closers
    cut_at: int
    closers_appended: int
    loop_start: int
    period: int
    copies: int
    chain_regions: int
    text_tokens_kept: int
    tokens_at_cap: int


#: One `(open index, last child's first index or None)` per open grammar frame.
type _Frames = tuple[tuple[int, int | None], ...]


def _advance(
    controller: cg.CompositeGrammarController,
    state: cg.CompositeGrammarState,
    frames: _Frames,
    index: int,
    ref: TokenRef,
) -> tuple[cg.CompositeGrammarState, _Frames]:
    state = controller.step(state, ref)
    depth = len(state.structural_state.stack)
    if depth < len(frames):
        return state, frames[:-1]
    opened = depth > len(frames)
    leaf = isinstance(ref, StructuralRef) and _NAMES[ref.local_id] in _LEAVES
    if frames and (opened or leaf):
        frames = (*frames[:-1], (frames[-1][0], index))
    return state, (*frames, (index, None)) if opened else frames


def _tidy(trail: Sequence[tuple[cg.CompositeGrammarState, _Frames]], refs, cut: int) -> int:
    """Move `cut` left out of a byte frame and off trailing opening tokens."""
    while cut > 0 and trail[cut][0].mode == "byte":
        cut -= 1
    while cut > 0:
        last = refs[cut - 1]
        if isinstance(last, StructuralRef) and _NAMES[last.local_id] in _OPENERS:
            cut -= 1
        elif isinstance(last, ByteControlRef) and last.kind == "byte_begin":
            cut -= 1
        else:
            break
    return cut


def _text_tokens(refs: Sequence[TokenRef]) -> int:
    return sum(
        isinstance(ref, QwenRef) or (isinstance(ref, ByteControlRef) and ref.kind == "byte_end")
        for ref in refs
    )


def _content_tokens(refs: Sequence[TokenRef]) -> int:
    """Text tokens plus image leaves: what a closure retry must not take away."""
    return _text_tokens(refs) + sum(
        isinstance(ref, StructuralRef) and _NAMES[ref.local_id] in _IMAGES for ref in refs
    )


def _next_closer(
    controller: cg.CompositeGrammarController, state: cg.CompositeGrammarState
) -> StructuralRef | None:
    if state.mode == "text":
        return StructuralRef(local_id=ev.TOKEN_IDS[ev.TEXT_END])
    names: list[str | None] = []
    stack = state.structural_state.stack
    if stack:
        top = stack[-1].node_type
        names = [ev.CLOSE_TOKEN[top], ev.SUSPEND_TOKEN.get(top)]
    legal = controller.allowed(state).structural_local_ids
    for name in (*names, ev.END_FRAGMENT, ev.END_DOCUMENT):
        if name is not None and ev.TOKEN_IDS[name] in legal:
            return StructuralRef(local_id=ev.TOKEN_IDS[name])
    return None


def _close(
    controller: cg.CompositeGrammarController,
    state: cg.CompositeGrammarState,
    frames: _Frames,
    index: int,
) -> tuple[list[TokenRef], _Frames | None]:
    """`(closers, None)` when they terminate the stream; `(closers, frames)`
    when the top frame of `frames` has no legal closer."""
    closers: list[TokenRef] = []
    while state.mode != "terminated":
        ref = _next_closer(controller, state)
        if ref is None:
            return closers, frames
        state, frames = _advance(controller, state, frames, index + len(closers), ref)
        closers.append(ref)
    return closers, None


def plan_cut(
    tokens: Sequence[int],
    *,
    controller: cg.CompositeGrammarController,
    vocabulary: CompositeVocabulary,
    capability_profile_id: str,
    policy: LoopCutPolicy,
    decode_text: Callable[[Sequence[int]], str] | None = None,
) -> CutPlan:
    """Choose the cut and close it; `LoopCutRefused` when the page stays failed.
    `decode_text` (native token ids to text) is needed by `loop-cut.v1` only."""
    refs = [vocabulary.unpack(token) for token in tokens]
    refused = LoopCutRefused("no_repetition")
    for chain in _chains(tokens, refs, policy, decode_text):
        try:
            return _plan_at(
                chain,
                tokens,
                refs,
                controller=controller,
                vocabulary=vocabulary,
                capability_profile_id=capability_profile_id,
                policy=policy,
            )
        except LoopCutRefused as exc:
            refused = exc
    raise refused


def _plan_at(
    chain: tuple[Region, ...],
    tokens: Sequence[int],
    refs: Sequence[TokenRef],
    *,
    controller: cg.CompositeGrammarController,
    vocabulary: CompositeVocabulary,
    capability_profile_id: str,
    policy: LoopCutPolicy,
) -> CutPlan:
    """Cut at the first region of `chain` and close; `LoopCutRefused` when that gives no page."""
    start, period = chain[0].start, chain[0].period

    state, frames = controller.fresh(capability_profile_id), ()
    trail = [(state, frames)]
    try:
        for index, ref in enumerate(refs):
            state, frames = _advance(controller, state, frames, index, ref)
            trail.append((state, frames))
    except (cg.CompositeGrammarViolation, ByteFrameInvalid) as exc:
        # e.g. a stream decoded under a guard arm that widens the grammar
        raise LoopCutRefused("closure_failed") from exc

    # One whole copy, extended to the end of the block: the periodic start may
    # sit inside the previous block's shared tail.
    window = [
        (len(trail[i][1]), i)
        for i in range(start + period, start + 2 * period)
        if trail[i][0].mode == "structure"
    ]
    cut = min(window)[1] if window else start + period

    content_before_loop = _content_tokens(refs[:start])
    retried = False
    while True:
        cut = _tidy(trail, refs, cut)
        text_kept = _text_tokens(refs[:cut])
        # a retry may drop repeated content only, never what the page had before
        if retried and _content_tokens(refs[:cut]) < content_before_loop:
            raise LoopCutRefused("closure_failed")
        if text_kept < policy.min_kept_text_tokens:
            # after a retry it is the closure that removed the text
            raise LoopCutRefused("closure_failed" if retried else "below_floor")
        closers, stuck = _close(controller, *trail[cut], cut)
        if stuck is None:
            break
        if not stuck:
            raise LoopCutRefused("closure_failed")
        opened_at, last_child = stuck[-1]
        cut = opened_at if last_child is None else last_child
        retried = True
        if cut <= 0:
            raise LoopCutRefused("closure_failed")

    try:
        cg.replay(controller, capability_profile_id, [*refs[:cut], *closers])
    except (cg.IncompleteCompositeStream, cg.CompositeGrammarViolation) as exc:
        raise LoopCutRefused("closure_failed") from exc

    return CutPlan(
        tokens=(*tokens[:cut], *(vocabulary.pack(ref) for ref in closers)),
        cut_at=cut,
        closers_appended=len(closers),
        loop_start=start,
        period=period,
        copies=(chain[0].end - start) // period,
        chain_regions=len(chain),
        text_tokens_kept=text_kept,
        tokens_at_cap=len(tokens),
    )


# -- hypothesis -------------------------------------------------------------------


def _event_index(state: NodeState) -> int | None:
    """The token that created the node: exactly one of the three is set."""
    for index in (state.open_event_index, state.leaf_event_index, state.resume_event_index):
        if index is not None:
            return index
    return None


def _node_key(state: NodeState) -> tuple[str, str, int | None]:
    return state.node_type, state.slot_kind, _event_index(state)


def _prefix_states(
    exc: DecodeMaxStepsExceeded, plan: CutPlan, vocabulary: CompositeVocabulary
) -> tuple[NodeState, ...]:
    """The tracker replayed over the cut stream, with the decode's own anchors."""
    anchors = {
        index: state.anchor
        for state in exc.node_states
        if (index := _event_index(state)) is not None and index < plan.cut_at
    }
    tracker = NodeLifecycleTracker()
    for index, token in enumerate(plan.tokens):
        ref = vocabulary.unpack(token)
        if isinstance(ref, StructuralRef):
            tracker.apply_structural_token(
                _NAMES[ref.local_id], event_index=index, anchor=anchors.get(index)
            )
    decoded = {state.local_node_id: state for state in exc.node_states}
    for state in tracker.states:
        old = decoded.get(state.local_node_id)
        if state.anchor is None or old is None or _node_key(old) != _node_key(state):
            raise LoopCutRefused("anchor_missing")
    return tracker.states


def cut_hypothesis(
    exc: DecodeMaxStepsExceeded,
    *,
    model: Any,
    controller: cg.CompositeGrammarController,
    vocabulary: CompositeVocabulary,
    capability_profile_id: str,
    image_grid_thw: torch.Tensor,
    typed_decode: bool,
    region_decode: bool,
    policy: LoopCutPolicy | None = None,
    decode_text: Callable[[Sequence[int]], str] | None = None,
) -> RawDocumentHypothesis:
    """The page up to the never-ending repetition (RFC004-ERRATA-024); the
    heads run over the decode's own anchors, the decoder does not run.
    `LoopCutRefused` when the page stays failed. The policy status is the
    caller's to check."""
    policy = policy or load_loop_cut_policy()
    plan = plan_cut(
        exc.accepted_tokens,
        controller=controller,
        vocabulary=vocabulary,
        capability_profile_id=capability_profile_id,
        policy=policy,
        decode_text=decode_text,
    )
    states = _prefix_states(exc, plan, vocabulary)
    typed = decode_typed(model, states) if typed_decode else ()
    regions = ()
    if region_decode:
        if exc.visual_hidden is None:
            raise LoopCutRefused("visual_hidden_missing")
        regions = decode_regions(
            model.node_visual_aligner,
            states,
            visual_hidden=exc.visual_hidden[0],
            image_grid_thw=image_grid_thw,
        )
    record = {
        "kind": ISSUE_KIND,
        "policy_id": policy.policy_id,
        "policy_status": policy.status,
        "policy_sha256": policy.sha256,
        "model_terminated": False,
        "tokens_at_cap": plan.tokens_at_cap,
        "loop_start": plan.loop_start,
        "period": plan.period,
        "copies": plan.copies,
        "chain_regions": plan.chain_regions,
        "cut_at": plan.cut_at,
        "tokens_dropped": plan.tokens_at_cap - plan.cut_at,
        "closers_appended": plan.closers_appended,
        "text_tokens_kept": plan.text_tokens_kept,
    }
    decode_records = (
        exc.loop_guard_record,
        exc.page_start_record,
        exc.story_length_cap_record,
    )
    return RawDocumentHypothesis(
        accepted_tokens=plan.tokens,
        node_states=states,
        typed_predictions=typed,
        region_predictions=regions,
        terminated=True,
        issues=(*(entry for entry in decode_records if entry is not None), record),
    )


def cut_record(raw: RawDocumentHypothesis) -> Mapping[str, Any] | None:
    """The hypothesis's `loop_cut` issue, `None` for a page that was not cut."""
    for issue in raw.issues:
        if isinstance(issue, Mapping) and issue.get("kind") == ISSUE_KIND:
            return issue
    return None
