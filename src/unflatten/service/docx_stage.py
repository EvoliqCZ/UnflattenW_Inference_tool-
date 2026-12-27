"""Diagnostic Word stage (design D4/D18, G1/G2/G4/G5/G9; plan T5, P8/P9).

`build_diagnostic_docx` re-projects the ALREADY-sealed Prediction IR hypothesis
through the service's one ratified chain -- the opt-in policies
`headless-defaults.v0` (RFC004-ERRATA-003), `table-geometry.v0`,
`story-kind-dedup.v0` and `recovered-image-materialization.v0`
(RFC004-ERRATA-004; DEC-044 Dodatok B/D), and since DEC-077 (2026-10-16,
RFC004-ERRATA-011) `run-typography-snap.v0`, `image-region-snap.v0`,
`tab-stops-from-regions.v0` and `leader-fill.v1` (which replaces `leader-fill.v0`
of DEC-059 in the service chain), and since DEC-088 (2026-12-16, RFC004-ERRATA-013)
`table-grid-from-geometry.v0` first of all, always all of them, never per request,
in `run.process_model_page`'s own chain order -- and the strict AST
builder/renderer; it never re-decodes. Its import surface is the closed
allowlist `run.process_model_page` / `decode.seal_page` / the policy
modules' `apply`/`POLICY_ID`/`POLICY_STATUS`: no direct import of `unflatten.renderer`
and no call to `compile_docx` anywhere in this module
(`test_renderer_separation.py`'s positive assert for this file). The renderer
only ever runs inside `promotion.promote`, itself only reachable through
`run.process_model_page`.

A page cut at its repetition (`loop-cut.v1`) arrives as an ordinary hypothesis
with a `loop_cut` issue; `_mark_loop_cut` reads that record and marks the
result. The stage itself never cuts; a multi-page document it cannot produce
with the cut pages is built once more without them.

**G1, the IR-safety rule this module exists to keep:** every failure here --
typed page outcome, a builder/renderer axis that never reaches
`render_ready`, or a genuinely unexpected exception -- is caught at THIS
module's boundary (`except Exception` is deliberate here: the diagnostic
Word chain is exactly the "map internal errors to a public outcome" boundary) and turned into a
`DocxStageResult(produced=False, ...)`. The caller (`worker.py`) always still
has the already-sealed Prediction IR bytes; this module never touches them.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from unflatten.eval.builder_chain import headless_defaults as hd
from unflatten.eval.builder_chain import image_region_snap as irs
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval.builder_chain import leader_fill_v1 as lf1
from unflatten.eval.builder_chain import oversized_story_to_body as osb
from unflatten.eval.builder_chain import recovered_image_materialization as rim
from unflatten.eval.builder_chain import run_typography_snap as rts
from unflatten.eval.builder_chain import section_geometry_snap as sgs
from unflatten.eval.builder_chain import story_dedup as sd
from unflatten.eval.builder_chain import story_from_repetition as sfr
from unflatten.eval.builder_chain import tab_stops_from_regions as tsr
from unflatten.eval.builder_chain import table_geometry as tg
from unflatten.eval.builder_chain import table_grid_from_geometry as tgg
from unflatten.eval.builder_chain import table_reader_replace as trr
from unflatten.eval.builder_chain import table_repair as trp
from unflatten.eval.builder_chain.run import (
    merge_input_for_service,
    process_model_page,
    process_model_pages,
)
from unflatten.eval import sealed_pages as sealed
from unflatten.eval.page_sealing import seal_page
from unflatten.model.loop_cut import (
    COUNT_PREFIX as LOOP_CUT_COUNT_PREFIX,
)
from unflatten.model.loop_cut import (
    cut_record,
    load_loop_cut_policy,
)
from unflatten.table_reader import draft as reader_draft

LOGGER = logging.getLogger(__name__)

_PAGE_STREAM_OUTCOMES = frozenset({"PageStreamInvalid", "AssemblyInvariantViolation"})

#: The chain policies the service applies, in the order `run.process_model_page`
#: applies them (DEC-044 Dodatok B/D, DEC-059, DEC-077, DEC-088): table-grid-from-geometry ->
#: headless-defaults ->
#: run-typography-snap -> image-region-snap -> tab-stops-from-regions -> table-geometry ->
#: (assemble) -> story-dedup -> leader-fill.v1 -> recovered-image. Readiness requires every
#: one RATIFIED, and `docx_chain["policies"]` reports every one, so adding a
#: policy here is a governance change, not a flag.
SERVICE_CHAIN_POLICIES = (tgg, hd, rts, irs, tsr, tg, sd, lf1, rim)
#: DEC-044 Dodatok D §1 (B1): the multi-page chain applies the same nine
#: policies as the single-page chain plus `section-geometry-snap.v0` (DEC-089,
#: RFC004-ERRATA-014: after table-geometry, before story-dedup; multi-page only, it joins
#: page seams into one section). `image-region-snap` and
#: `recovered_image_materialization` need a per-page raster, which
#: `build_diagnostic_docx_multi` passes to `process_model_pages` as `rasters`
#: aligned with the sealed pages (`None` for a page without a PNG).
MULTI_PAGE_CHAIN_POLICIES = (tgg, hd, rts, irs, tsr, tg, sgs, sd, lf1, rim)
#: `ChainRow` field carrying each policy's counts (`None` there means "off").
_ROW_COUNTS_FIELD = {
    tgg.POLICY_ID: "table_grid_geometry_counts",
    hd.POLICY_ID: "policy_counts",
    rts.POLICY_ID: "run_typography_snap_counts",
    irs.POLICY_ID: "image_region_snap_counts",
    tsr.POLICY_ID: "tab_stops_counts",
    tg.POLICY_ID: "geometry_counts",
    sgs.POLICY_ID: "section_geometry_snap_counts",
    sd.POLICY_ID: "story_dedup_counts",
    lf1.POLICY_ID: "leader_fill_v1_counts",
    rim.POLICY_ID: "recovered_image_counts",
    trr.POLICY_ID: "table_reader_counts",
    lem.POLICY_ID: "layout_expert_counts",
    osb.POLICY_ID: "oversized_story_counts",
    sfr.POLICY_ID: "story_repetition_counts",
}


def _with_reader_policy(policies: tuple[Any, ...], table_reader: Any) -> tuple[Any, ...]:
    """`table-reader-replace.v0` (RATIFIED, DEC-093; off unless weights are given) joins the policy
    entries only when a reader is passed; without one the output is unchanged."""
    return policies if table_reader is None else (*policies, trr)


NO_RASTER_COUNT = lem.COUNT_PREFIX + "no_raster"


def _with_expert_policy(
    policies: tuple[Any, ...], table_reader: Any, layout_expert: Any
) -> tuple[Any, ...]:
    """`layout-expert-merge.v0` (RATIFIED E2 of RFC004-ERRATA-016; DEC-094 addendum A, off unless
    expert weights are given) joins the policy entries after the reader's. It cuts tables for the
    reader and inserts what the reader reads, so an expert without a reader is refused."""
    if layout_expert is None:
        return policies
    if table_reader is None:
        raise ValueError("layout_expert needs a table_reader: its tables are read by the reader")
    return (*policies, lem)


def story_rules_refusal() -> str | None:
    """Why the header/footer rules may not be turned on, else `None`: both
    `oversized-story-to-body.v0` and `story-from-repetition.v0` must be RATIFIED (DEC-100), also
    for a single-page job."""
    pending = [p for p in (osb, sfr) if p.POLICY_STATUS != "RATIFIED"]
    if not pending:
        return None
    named = ", ".join(f"{p.POLICY_ID} is {p.POLICY_STATUS}" for p in pending)
    return (
        f"--story-rules/UNFLATTEN_STORY_RULES=on is refused: {named}; "
        "ratify both before enabling them in the service"
    )


def _with_story_policies(
    policies: tuple[Any, ...], story_rules: bool, *, multi_page: bool
) -> tuple[Any, ...]:
    """The header/footer rules join the policy entries last, and only with the flag on
    (`story-from-repetition.v0` compares pages, so it is multi-page only)."""
    if not story_rules:
        return policies
    refusal = story_rules_refusal()
    if refusal is not None:
        raise ValueError(refusal)
    return (*policies, osb, sfr) if multi_page else (*policies, osb)


def _reading(table_reader: Any) -> contextlib.AbstractContextManager[Any]:
    """The shared reader's per-job session (`table_reader.reading()`); a reader with its own
    model has none. It closes before the chain runs, which needs only the vocabulary and the
    tokenizer."""
    reading = getattr(table_reader, "reading", None)
    return contextlib.nullcontext() if reading is None else reading()


#: the reader's own counts (`TableReader.draft_counts`); each is in the record, 0 when absent
_DRAFT_COUNTS = (
    "passes", "tokens", "drafted", "accepted", "tables_with_draft", "tables_without_draft",
)
_DRAFT_PREFIX = "table_reader_draft:"


class _Drafting:
    """`table-reader-draft.v0` of one job, on when the reader's `draft` is: the pages' drafts,
    the counts and the `docx_chain.policies` entry. Numbers only: a draft is document text."""

    def __init__(self, table_reader: Any, runtime: Any) -> None:
        self.on = bool(getattr(table_reader, "draft", False))
        if self.on and reader_draft.POLICY_STATUS != "RATIFIED":
            raise ValueError(
                "--table-reader-draft/UNFLATTEN_TABLE_READER_DRAFT=on is refused: "
                f"{reader_draft.POLICY_ID} is {reader_draft.POLICY_STATUS}"
            )
        self._reader = table_reader
        self._runtime = runtime
        self._counts: Mapping[str, int] = {}
        self._errors = 0
        if self.on:
            table_reader.take_draft_counts()  # the reader outlives a job that failed

    def page(self, page: Any, png: bytes | None) -> tuple[str, ...]:
        """The drafts of one page to be read; `()` when there is nothing to draft. A failure is
        counted once for the page and never raised: the page is then read without a draft."""
        if (
            not self.on
            or png is None
            or page.outcome != "terminated"
            or not any(s.node_type == "table" for s in page.node_states or ())
        ):
            return ()
        try:
            return reader_draft.page_tables_html(
                page, vocabulary=self._runtime.vocabulary, tokenizer=self._runtime.tokenizer
            )
        except Exception as exc:  # noqa: BLE001 -- a bad draft must not fail the job
            # the type only: the message can carry document text
            LOGGER.warning("table_reader_draft_not_built exc_type=%s", type(exc).__name__)
            self._errors += 1
            return ()

    def take(self) -> None:
        """After the job's last read."""
        if self.on:
            self._counts = self._reader.take_draft_counts()

    def add_entry(self, chain: dict[str, Any]) -> None:
        if not self.on:
            return
        record = reader_draft.policy_record()
        counts = {
            name: record[name] for name in ("max_draft", "longest_match", "shortest_match")
        }
        counts.update({name: self._counts.get(name, 0) for name in _DRAFT_COUNTS})
        counts["draft_error"] = self._errors
        chain["policies"].append({
            "policy_id": record["policy_id"],
            "policy_status": record["status"],
            "counts": {_DRAFT_PREFIX + name: value for name, value in counts.items()},
        })


def _read_page_with_expert(
    table_reader: Any, layout_expert: Any, page: Any, png: bytes | None,
    expert_page: Any | None = None, drafts: tuple[str, ...] = (), table_repair: bool = False,
) -> tuple[list[Any], list[Any], Any]:
    """`(every reading, the readings for table-reader-replace.v0, the page's MergeInput)`.
    Without the expert (or without a raster) it is the plain reader call and no MergeInput. The
    MergeInput is built only by `merge_input_for_service`, which asks the story guard and keeps
    the new-table readings out of `table_reader_replace`. A given `expert_page` is the one the
    worker already got from its single per-page expert run (VC-1 native, DECIDED owner 21. 12.);
    without one the expert detects here, as before. `drafts` goes to the reader when not
    empty. `table_repair` (`table-repair.v0`, off by default) goes to the reader and the
    MergeInput; without the expert it does nothing."""
    drafted: dict[str, Any] = {"drafts": drafts} if drafts else {}
    if layout_expert is None or png is None:
        readings = list(table_reader.read_page(page, png, **drafted))
        return readings, readings, None
    if expert_page is None:
        expert_page = layout_expert.detect(png)
    repaired: dict[str, Any] = {"repair": True} if table_repair else {}
    readings = list(
        table_reader.read_page(
            page, png, expert_tables=[b.box_px for b in expert_page.of("table")], **drafted,
            **repaired,
        )
    )
    merge, rest = merge_input_for_service(expert_page, readings, table_repair=table_repair)
    return readings, list(rest), merge


def _reader_chain(
    policies: tuple[Any, ...], chain: dict[str, Any], table_reader: Any,
    readings: list[tuple[int | None, Any]], layout_expert: Any = None, no_raster: int = 0,
) -> dict[str, Any]:
    """Adds `weights_sha256` to the reader's policy entry and the job-scoped
    `docx_chain["table_reader"]` list. The status API serves docx_chain on every poll, so the
    entries carry no document text: never the html."""
    for entry in chain.get("policies", []):
        if entry["policy_id"] == trr.POLICY_ID:
            entry["weights_sha256"] = table_reader.weights_sha256
        elif entry["policy_id"] == lem.POLICY_ID and layout_expert.weights_sha256 is not None:
            # unset while the expert never loaded (`expert_error` in its counts says why)
            entry["weights_sha256"] = layout_expert.weights_sha256
        if entry["policy_id"] == lem.POLICY_ID and no_raster:
            # the expert was configured but never ran on these pages: neither a sha nor
            # `expert_error` says so, so the count does (four distinguishable states)
            entry["counts"] = {**entry["counts"], NO_RASTER_COUNT: no_raster}
    chain["table_reader"] = [
        {
            **({"page_index": page_index} if page_index is not None else {}),
            "local_node_id": r.local_node_id,
            "box_px": list(r.crop.box_px) if r.crop is not None else None,
            "source": r.crop.source if r.crop is not None else None,
            "hit_limit": r.hit_limit,
            "error": r.error,
        }
        for page_index, r in readings
    ]
    return chain


def _add_repair_entry(chain: dict[str, Any], on: bool) -> None:
    """`table-repair.v0` in `docx_chain.policies`, only for a job that ran with it; a job that
    ended with `DOCX_CHAIN_ERROR` inside the chain has no entry. The rules have no counts of
    their own (`counts` is empty): C1, C2 and R1 show only through the crops and the ordinary
    counts of the reader and the expert."""
    if on:
        record = trp.policy_record()
        chain["policies"].append(
            {"policy_id": record["policy_id"], "policy_status": record["status"], "counts": {}}
        )


class InMemoryRasterSource:
    """The one page raster a diagnostic job ever owns (design G2/G4 step 2):
    served from memory, never from disk. `run._recover_resources` is the
    sole caller, and calls `.read(document_bundle_id, page_index)` at most
    once per region prediction -- refuses any other bundle id or page
    index outright rather than silently returning the one page it has."""

    def __init__(self, job_id: str, png_bytes: bytes) -> None:
        self._job_id = job_id
        self._png_bytes = png_bytes

    def read(self, document_bundle_id: str, page_index: int) -> bytes:
        if document_bundle_id != self._job_id:
            raise ValueError("InMemoryRasterSource refuses a raster read for a foreign bundle")
        if isinstance(page_index, bool) or not isinstance(page_index, int) or page_index != 0:
            raise ValueError("InMemoryRasterSource serves only the one page at index 0")
        return self._png_bytes


@dataclass(frozen=True, slots=True)
class DocxStageResult:
    """The diagnostic Word chain's outcome (design D4/G9). `docx_bytes` is
    set if and only if `produced` is `True`; `docx_chain` follows the G9
    table (`None` only when the chain never ran at all -- never returned by
    this module, which is only ever called once a chain run was requested)."""

    produced: bool
    docx_bytes: bytes | None
    reason_codes: tuple[str, ...]
    docx_chain: dict[str, Any]


def _decode_provenance(runtime: Any) -> tuple[str, dict[str, Any] | None]:
    """`(decode_fn_identity, speculator_provenance)` of the decode that produced
    a page (RFC005-ERRATA-019 E5). A runtime without the candidate attributes
    (a fake, an older runtime) reads as today's plain decode."""
    candidate = getattr(runtime, "candidate_runtime", None)
    return (
        getattr(candidate, "decode_fn_identity", "decode_free_running"),
        getattr(candidate, "speculator_provenance", None),
    )


def _compression_provenance(runtime: Any, prepared: Any) -> dict[str, Any] | None:
    """Hashes and counts of the VC-1 plan a page ran (`None` for a runtime without a
    compressor, and for a fake that has no such attribute)."""
    provenance = getattr(runtime, "compression_provenance", None)
    return None if provenance is None else provenance(prepared)


_COMPRESSOR_PLAN_KINDS = ("region", "all_protected", "plain_1x2")


def _compressor_chain(provenances: Sequence[dict[str, Any] | None]) -> dict[str, Any] | None:
    """`docx_chain["visual_compressor"]`: the identity hashes, the number of decoded pages per
    plan kind and the token sums over them. Numbers and hashes only (privacy). `None` when no
    page ran a compressor."""
    found = [p for p in provenances if p is not None]
    if not found:
        return None
    pages = dict.fromkeys(_COMPRESSOR_PLAN_KINDS, 0)
    for p in found:
        pages[p["plan"]] += 1
    return {
        "profile": found[0]["profile"],
        "weights_sha256": found[0]["weights_sha256"],
        "layout_checkpoint_sha256": found[0]["layout_checkpoint_sha256"],
        "pages": pages,
        "visual_tokens": sum(p["visual_tokens"] for p in found),
        "kept_tokens": sum(p["kept_tokens"] for p in found),
    }


def _loop_guard_detail(
    raw_issues: tuple[Any, ...],
    *,
    prefill_chunk_tokens: int | None = None,
    speculator: dict[str, Any] | None = None,
    visual_compressor: dict[str, Any] | None = None,
) -> str | None:
    """`seal_page`'s `detail` (design G4): the loop_guard issue entry a
    terminated decode carries on `RawDocumentHypothesis.issues`, JSON-encoded
    in the same shape `s2_gate.decode._loop_guard_detail` uses, plus (W0-11)
    `prefill_chunk_tokens` when that decode used chunked prefill -- so a
    diagnostic Word output produced under chunking is distinguishable from
    one produced by the single-pass prefix. `None` only when the decode
    carried no loop-guard issue AND chunking was off (today's behaviour,
    unchanged)."""
    payload: dict[str, Any] = {}
    for issue in raw_issues:
        if not isinstance(issue, dict):
            continue
        kind = issue.get("kind")
        if kind not in ("loop_guard_v1", "loop_guard_v2", "loop_guard_v3"):
            continue
        payload["loop_guard"] = {"loop_guard_v1": "v1", "loop_guard_v2": "v2"}.get(kind, "v3")
        payload["loop_guard_counters"] = issue.get("counters")
        if kind == "loop_guard_v3":
            payload["loop_guard_v3_policy_sha256"] = issue.get("policy_sha256")
            payload["loop_guard_v3_arm"] = issue.get("arm")
        if kind in ("loop_guard_v2", "loop_guard_v3"):
            payload["loop_guard_caps_sha256"] = issue.get("caps_sha256")
            payload["loop_guard_interventions"] = issue.get("interventions")
        break
    if prefill_chunk_tokens is not None:
        payload["prefill_chunk_tokens"] = prefill_chunk_tokens
    if speculator is not None:
        payload["speculator"] = speculator
    if visual_compressor is not None:
        payload["visual_compressor"] = visual_compressor
    return json.dumps(payload, sort_keys=True) if payload else None


def diagnostic_docx_capability(runtime: Any) -> bool:
    """D10's fail-closed conjunction, pure over an already-loaded runtime --
    no I/O, no side effects. A runtime this cannot fully inspect (a missing
    attribute) reads as `False`, never raises: capability is proven present,
    never assumed."""
    try:
        decode_policy = runtime.decode_policy
        return bool(
            runtime.tokenizer is not None
            and decode_policy.typed_decode
            and decode_policy.region_decode
            # v3 (DEC-055, worker override only) wraps v2 unchanged
            and decode_policy.loop_guard in ("v2", "v3")
            and runtime.eval_cache_identity
            and runtime.component_lock_hash
            and runtime.selection_policy_hash
            and all(
                policy.POLICY_STATUS == "RATIFIED"
                for policy in (*SERVICE_CHAIN_POLICIES, *MULTI_PAGE_CHAIN_POLICIES)
            )
        )
    except AttributeError:
        return False


def _policy_entries(
    counts_by_policy: dict[str, dict[str, int]],
    *,
    policies: tuple[Any, ...] = SERVICE_CHAIN_POLICIES,
) -> list[dict[str, Any]]:
    """`docx_chain["policies"]` (DEC-044 Dodatok B): one entry per applied
    policy, `counts` always a dict (`{}` = ran, nothing to edit)."""
    return [
        {
            "policy_id": policy.POLICY_ID,
            "policy_status": policy.POLICY_STATUS,
            "counts": counts_by_policy[policy.POLICY_ID],
        }
        for policy in policies
    ]


def _collapse_invisible_empty_paragraphs(
    page: sealed.PageDecodeResult,
) -> tuple[sealed.PageDecodeResult, dict[str, int]]:
    """Reconcile invisible model spacers before diagnostic assembly only.

    A childless paragraph has no run font. With single spacing, Word gives
    it a reader-default full line in addition to its explicit before/after
    spacing. Repeated invisible model spacers can therefore push a page's
    final text into a mostly empty, vertically centered continuation page.

    Require a direct section child, no content of any kind, implicit single
    spacing and at least 95% `abstain_not_visible` confidence. Keep the node,
    its before/after spacing and all other predictions; only its implicit
    line box becomes one twip. Explicit line heights and visible, uncertain,
    table, story and content-bearing paragraphs retain their semantics.
    The sealed input is never mutated. Counts are attached to the diagnostic
    chain separately from the common builder policies.
    """
    regions = {region.local_node_id: region for region in getattr(page, "region_predictions", ())}
    if not regions:  # nothing to reconcile: only a confident abstention of a region counts
        return page, {}
    states = {state.local_node_id: state for state in getattr(page, "node_states", ()) or ()}
    if not states:
        return page, {}
    parents = {state.parent_local_node_id for state in states.values()}
    values = {
        (prediction["local_node_id"], prediction["pointer"]): prediction["value"]
        for prediction in getattr(page, "typed_predictions", ())
    }
    mode_pointer = "/layout/spacing/line/mode"
    eligible: set[str] = set()
    for node_id, state in states.items():
        parent = states.get(state.parent_local_node_id)
        region = regions.get(node_id)
        if (
            state.node_type == "paragraph"
            and parent is not None and parent.node_type == "section"
            and node_id not in parents
            and region is not None and region.node_type == "paragraph"
            and region.alignment_status == "abstain_not_visible"
            and not region.regions and region.confidence_ppm >= 950_000
            and values.get((node_id, mode_pointer)) == "single"
        ):
            eligible.add(node_id)
    if not eligible:
        return page, {}
    value_pointer = "/layout/spacing/line/value_mpt"
    predictions = []
    for prediction in page.typed_predictions:
        if prediction["local_node_id"] in eligible:
            if prediction["pointer"] == value_pointer:
                continue  # replaced below
            if prediction["pointer"] == mode_pointer:
                prediction = {**prediction, "value": "exact"}
        predictions.append(prediction)
    for node_id in sorted(eligible):
        predictions.append({
            "head_id": "diagnostic.invisible-empty-paragraph-line.v0",
            "local_node_id": node_id, "node_type": "paragraph",
            "pointer": value_pointer, "value": 50,
        })
    return replace(page, typed_predictions=tuple(predictions)), {
        "invisible_empty_paragraph_line_collapsed": len(eligible),
    }


def _require_policies_ran(
    row: Any, *, policies: tuple[Any, ...] = SERVICE_CHAIN_POLICIES
) -> dict[str, dict[str, int]]:
    """Every policy the service requested must have run: `run.py` reports an
    applied policy as a dict (`{}` when it edited nothing) and an off policy
    as `None`. A `None` here is a broken chain, never "nothing to edit"."""
    counts_by_policy: dict[str, dict[str, int]] = {}
    for policy in policies:
        counts = getattr(row, _ROW_COUNTS_FIELD[policy.POLICY_ID], None)
        if counts is None:
            raise ValueError(f"chain policy {policy.POLICY_ID} was requested but did not run")
        counts_by_policy[policy.POLICY_ID] = dict(counts)
    return counts_by_policy


def _docx_chain_from_row(
    row: Any,
    *,
    policies: tuple[Any, ...] = SERVICE_CHAIN_POLICIES,
    error_class: str | None = None,
    reconstruction_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """G9's table, projected from a `ChainRow` (`run.process_model_page`/
    `run.process_model_pages`) whose policies `_require_policies_ran`
    already checked."""
    counts_by_policy = _require_policies_ran(row, policies=policies)
    chain: dict[str, Any] = {
        "policy_id": hd.POLICY_ID,
        "policy_status": hd.POLICY_STATUS,
        "page_outcome": row.page_outcome,
    }
    if row.policy_counts:
        chain["policy_counts"] = row.policy_counts
    chain["policies"] = _policy_entries(counts_by_policy, policies=policies)
    if row.profile is not None:
        chain["profile"] = row.profile
    if row.envelope is not None:
        chain["ast_status"] = row.envelope.axes.ast_status
        chain["renderer_status"] = row.envelope.renderer.status
        codes: set[str] = set()
        for branch_name in ("ast", "renderer"):
            branch = getattr(row.envelope, branch_name, None)
            report = getattr(branch, "failure_report", None) or {}
            for issue in report.get("issues", ()):
                pointer = issue.get("node_property_pointer") or issue.get("ast_pointer") or "/"
                codes.add(f"{issue['code']}|{pointer}")
                for code in issue.get("details", {}).get("renderer_codes", ()):
                    codes.add(f"{code}|{pointer}")
        if codes:
            chain["failure_codes"] = sorted(codes)
    if getattr(row, "assembler_summary", None) is not None:
        chain["assembler"] = row.assembler_summary
    if error_class is not None:
        chain["error_class"] = error_class
    _record_layout_reconstruction(chain, reconstruction_counts)
    return chain


def _with_compressor(
    chain: dict[str, Any], provenances: Sequence[dict[str, Any] | None]
) -> dict[str, Any]:
    summary = _compressor_chain(provenances)
    if summary is not None:
        chain["visual_compressor"] = summary
    return chain


def _record_layout_reconstruction(
    chain: dict[str, Any], counts: Mapping[str, int] | None,
) -> None:
    if counts:
        chain["reconstruction"] = {
            "policy_id": "invisible-empty-paragraph-line.v0",
            "counts": dict(sorted(counts.items())),
        }


def _partial_docx_chain(
    page: Any, exc: Exception, *, reconstruction_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """P8: partial policy counts for `DOCX_CHAIN_ERROR`, recomputed here
    (never inside `run.py`, which stays unchanged) via second, pure
    `tgg.apply` / `hd.apply` / `tg.apply` calls over the SAME page `seal_page` already
    sealed, in chain order. `story-kind-dedup.v0` and
    `recovered-image-materialization.v0` both edit the assembled document,
    which a failed chain never yields: on, nothing edited (`{}`), exactly as
    `run.py` reports an unreached page. Without a page no policy ever ran, so
    no counts and no `policies` are reported."""
    chain: dict[str, Any] = {
        "policy_id": hd.POLICY_ID,
        "policy_status": hd.POLICY_STATUS,
        "page_outcome": "error",
        "error_class": type(exc).__name__,
    }
    if page is not None:
        try:
            edited, tgg_counted = tgg.apply(page)
            edited, hd_counted = hd.apply(edited)
            edited, rts_counted = rts.apply(edited)
            edited, tsr_counted = tsr.apply(edited)
            _, tg_counted = tg.apply(edited)
        except Exception:
            return chain
        hd_counts = dict(sorted(hd_counted.items()))
        if hd_counts:
            chain["policy_counts"] = hd_counts
        # `image-region-snap.v0` needs the page raster, which this boundary does
        # not hold: reported as "on, nothing edited" like the post-assembly policies.
        chain["policies"] = _policy_entries({
            tgg.POLICY_ID: dict(sorted(tgg_counted.items())),
            hd.POLICY_ID: hd_counts,
            rts.POLICY_ID: dict(sorted(rts_counted.items())),
            irs.POLICY_ID: {},
            tsr.POLICY_ID: dict(sorted(tsr_counted.items())),
            tg.POLICY_ID: dict(sorted(tg_counted.items())),
            sd.POLICY_ID: {},
            lf1.POLICY_ID: {},
            rim.POLICY_ID: {},
        })
    _record_layout_reconstruction(chain, reconstruction_counts)
    return chain


def _with_loop_cut_entry(chain: dict[str, Any], counts: dict[str, int]) -> dict[str, Any]:
    policy = load_loop_cut_policy()
    entry = {
        "policy_id": policy.policy_id,
        "policy_status": policy.status,
        "counts": counts,
    }
    return {**chain, "policies": [*chain["policies"], entry]}


def _mark_loop_cut[R: (DocxStageResult, MultiPageDocxStageResult)](
    result: R, raws: Sequence[Any], on: bool
) -> R:
    """Marks a Word that holds a cut page (`loop-cut.v1`): the policy entry in `docx_chain`
    (listed whenever the switch is on, `{}` without a cut) and the job's reason code, on a
    produced and a not-produced result alike. Off and uncut, `result` is returned untouched."""
    records = [
        record for raw in raws if raw is not None if (record := cut_record(raw)) is not None
    ]
    chain = result.docx_chain
    if on and "policies" in chain:
        counts: dict[str, int] = {}
        if records:
            totals = {
                "pages_cut": len(records),
                "tokens_kept": sum(r["cut_at"] for r in records),
                "tokens_dropped": sum(r["tokens_dropped"] for r in records),
                "closers_appended": sum(r["closers_appended"] for r in records),
            }
            counts = {LOOP_CUT_COUNT_PREFIX + name: value for name, value in totals.items()}
        chain = _with_loop_cut_entry(chain, counts)
    elif not records:
        return result
    reasons = result.reason_codes
    if records:
        reasons = (*reasons, "DOCX_PAGE_CUT_AT_LOOP")
    return replace(result, docx_chain=chain, reason_codes=reasons)


def build_diagnostic_docx(
    raw: Any,
    prepared: Any,
    png_bytes: bytes,
    *,
    runtime: Any,
    job_id: str,
    work_dir: Path,
    max_docx_bytes: int,
    expected_prediction_ir_hash: str,
    table_reader: Any = None,
    layout_expert: Any = None,
    expert_page: Any | None = None,
    story_rules: bool = False,
    loop_cut: bool = False,
    table_repair: bool = False,
) -> DocxStageResult:
    """`_build_diagnostic_docx`, marked when the page was cut (`_mark_loop_cut`)."""
    result = _build_diagnostic_docx(
        raw, prepared, png_bytes, runtime=runtime, job_id=job_id, work_dir=work_dir,
        max_docx_bytes=max_docx_bytes, expected_prediction_ir_hash=expected_prediction_ir_hash,
        table_reader=table_reader, layout_expert=layout_expert, expert_page=expert_page,
        story_rules=story_rules, table_repair=table_repair,
    )
    return _mark_loop_cut(result, [raw], loop_cut)


def _build_diagnostic_docx(
    raw: Any,
    prepared: Any,
    png_bytes: bytes,
    *,
    runtime: Any,
    job_id: str,
    work_dir: Path,
    max_docx_bytes: int,
    expected_prediction_ir_hash: str,
    table_reader: Any = None,
    layout_expert: Any = None,
    expert_page: Any | None = None,
    story_rules: bool = False,
    table_repair: bool = False,
) -> DocxStageResult:
    """Run the diagnostic Word chain over an already-sealed hypothesis.

    `expected_prediction_ir_hash` (plan P9): `seal_page`'s own
    `prediction_ir_hash` must equal the Prediction IR artifact this worker
    attempt already published -- any mismatch is `DOCX_CHAIN_ERROR`, never a
    silently-diverging Word document."""
    page: Any = None
    policies = _with_story_policies(
        _with_expert_policy(
            _with_reader_policy(SERVICE_CHAIN_POLICIES, table_reader), table_reader, layout_expert
        ),
        story_rules,
        multi_page=False,
    )
    story_kwargs: dict[str, Any] = {"oversized_story_to_body": True} if story_rules else {}
    readings: list[Any] = []
    drafting = _Drafting(table_reader, runtime)
    has_raster = png_bytes is not None
    provenance: list[dict[str, Any] | None] = []
    reconstruction_counts: dict[str, int] = {}

    def _chain(row: Any, **kw: Any) -> dict[str, Any]:
        chain = _docx_chain_from_row(
            row, policies=policies, reconstruction_counts=reconstruction_counts, **kw
        )
        if table_reader is not None:
            chain = _reader_chain(
                policies, chain, table_reader, [(None, r) for r in readings], layout_expert,
                int(layout_expert is not None and not has_raster),
            )
            _add_repair_entry(chain, table_repair and layout_expert is not None)
            drafting.add_entry(chain)
        return _with_compressor(chain, provenance)

    try:
        provenance.append(_compression_provenance(runtime, prepared))
        page = seal_page(
            document_bundle_id=job_id,
            hypothesis=raw,
            eval_cache_identity=runtime.eval_cache_identity,
            visual_features=prepared.visual_features,
            component_lock_hash=runtime.component_lock_hash,
            selection_policy_hash=runtime.selection_policy_hash,
            decode_fn_identity=_decode_provenance(runtime)[0],
            max_steps=runtime.decode_policy.max_steps,
            detail=_loop_guard_detail(
                raw.issues,
                prefill_chunk_tokens=runtime.decode_policy.prefill_chunk_tokens,
                speculator=_decode_provenance(runtime)[1],
                visual_compressor=provenance[0],
            ),
        )
        if page.prediction_ir_hash != expected_prediction_ir_hash:
            raise ValueError(
                "seal_page prediction_ir_hash does not match the published Prediction IR"
            )
        page, reconstruction_counts = _collapse_invisible_empty_paragraphs(page)
        raster_source = InMemoryRasterSource(job_id, png_bytes)
        reader_kwargs: dict[str, Any] = {}
        if table_reader is not None:
            drafts = drafting.page(page, png_bytes)
            with _reading(table_reader):
                readings, for_reader, merge = _read_page_with_expert(
                    table_reader, layout_expert, page, png_bytes, expert_page, drafts,
                    table_repair,
                )
            drafting.take()
            reader_kwargs["table_readings"] = for_reader
            if layout_expert is not None:
                reader_kwargs["layout_expert"] = merge
        row = process_model_page(
            page,
            vocabulary=runtime.vocabulary,
            tokenizer=runtime.tokenizer,
            raster_source=raster_source,
            render_dir=work_dir,
            table_grid_from_geometry=True,
            headless_defaults=True,
            run_typography_snap=True,
            image_region_snap=True,
            tab_stops_from_regions=True,
            table_geometry=True,
            story_dedup=True,
            leader_fill_v1=True,
            recovered_image_materialization=True,
            **reader_kwargs,
            **story_kwargs,
        )
        _require_policies_ran(row, policies=policies)
    except Exception as exc:  # module boundary (design D4/G1): IR is never lost
        return DocxStageResult(
            produced=False,
            docx_bytes=None,
            reason_codes=("DOCX_CHAIN_ERROR",),
            docx_chain=_with_compressor(
                _partial_docx_chain(page, exc, reconstruction_counts=reconstruction_counts),
                provenance,
            ),
        )

    if row.page_outcome in _PAGE_STREAM_OUTCOMES:
        return DocxStageResult(
            produced=False,
            docx_bytes=None,
            reason_codes=("DOCX_PAGE_STREAM_INVALID",),
            docx_chain=_chain(row),
        )
    if row.page_outcome != "terminated":
        return DocxStageResult(
            produced=False,
            docx_bytes=None,
            reason_codes=("DOCX_PAGE_NOT_TERMINATED",),
            docx_chain=_chain(row),
        )
    envelope = row.envelope
    if envelope is None or envelope.axes.ast_status != "strict_valid":
        return DocxStageResult(
            produced=False,
            docx_bytes=None,
            reason_codes=("DOCX_AST_NOT_STRICT",),
            docx_chain=_chain(row),
        )
    substituted = _font_substitution_only(envelope.renderer)
    docx_path = envelope.renderer.docx_path
    if substituted:
        # the approximation branch never carries the path (RFC004:2978); the
        # chain wrote it where `_render_request` names it: `<job_id>.docx`
        docx_path = work_dir / f"{job_id.replace('/', '__')}.docx"
        if not docx_path.is_file():
            docx_path = None
    elif envelope.renderer.status != "render_ready":
        docx_path = None
    if docx_path is None:
        return DocxStageResult(
            produced=False,
            docx_bytes=None,
            reason_codes=("DOCX_RENDER_NOT_READY",),
            docx_chain=_chain(row),
        )

    try:
        work_root = work_dir.resolve(strict=True)
        resolved = docx_path.resolve(strict=True)
        resolved.relative_to(work_root)
        if not resolved.is_file():
            raise ValueError("diagnostic docx path is not a regular file under the work dir")
        size = resolved.stat().st_size
        if size > max_docx_bytes:
            return DocxStageResult(
                produced=False,
                docx_bytes=None,
                reason_codes=("DOCX_OUTPUT_TOO_LARGE",),
                docx_chain=_chain(row),
            )
        docx_bytes = resolved.read_bytes()
    except (OSError, ValueError) as exc:
        return DocxStageResult(
            produced=False,
            docx_bytes=None,
            reason_codes=("DOCX_CHAIN_ERROR",),
            docx_chain=_chain(row, error_class=type(exc).__name__),
        )
    chain = _chain(row)
    reasons: tuple[str, ...] = ("HEADLESS_DEFAULTS_V0_APPLIED",)
    if substituted:
        chain["renderer_approximations"] = sorted(FONT_SUBSTITUTION_CODES)
        reasons += ("DOCX_FONT_SUBSTITUTED",)
    return DocxStageResult(
        produced=True, docx_bytes=docx_bytes, reason_codes=reasons, docx_chain=chain,
    )


#: DEC-044 Dodatok C (owner 2026-09-26): the only renderer approximation a
#: published diagnostic Word may carry is a metric-compatible font
#: substitution (Calibri -> Carlito). Anything else stays withheld.
FONT_SUBSTITUTION_CODES = frozenset({"FONT_FALLBACK"})


def _font_substitution_only(renderer: Any) -> bool:
    """`approximation_required` whose every renderer issue is a font
    substitution; an empty or unknown gate report is never read as one."""
    if getattr(renderer, "status", None) != "approximation_required":
        return False
    gate = getattr(renderer, "renderer_gate_report", None) or {}
    codes = [code for codes in gate.get("issue_codes_by_severity", {}).values() for code in codes]
    return bool(codes) and set(codes) <= FONT_SUBSTITUTION_CODES


@dataclass(frozen=True, slots=True)
class PageAttempt:
    """One page's decode attempt, already timed by the worker (design B1).
    `raw`/`prepared` are present iff the page's decode actually terminated;
    `error_code` is present iff it did not (`raw is None`)."""

    index: int
    seconds: float
    raw: Any | None = None
    prepared: Any | None = None
    error_code: str | None = None
    png_bytes: bytes | None = None
    #: the `ExpertPage` of the worker's single per-page expert run, if there was one
    expert_page: Any | None = None


@dataclass(frozen=True, slots=True)
class PageResult:
    """One page's outcome for the service's `pages[]` status field."""

    index: int
    state: str  # "succeeded" | "failed"
    error_code: str | None
    decode_steps: int | None
    seconds: float


@dataclass(frozen=True, slots=True)
class MultiPageDocxStageResult:
    """The multi-page counterpart of `DocxStageResult` (design B1): `pages`
    always carries one `PageResult` per INPUT page, in order, regardless of
    whether the merged document was produced -- a failed merge still reports
    every page's own decode outcome."""

    produced: bool
    docx_bytes: bytes | None
    reason_codes: tuple[str, ...]
    docx_chain: dict[str, Any]
    pages: tuple[PageResult, ...]


def build_diagnostic_docx_multi(
    attempts: Sequence[PageAttempt],
    *,
    runtime: Any,
    job_id: str,
    work_dir: Path,
    max_docx_bytes: int,
    table_reader: Any = None,
    layout_expert: Any = None,
    story_rules: bool = False,
    loop_cut: bool = False,
    table_repair: bool = False,
) -> MultiPageDocxStageResult:
    """`_build_diagnostic_docx_multi`, marked when a page was cut (`_mark_loop_cut`).

    A cut page must not cost the other pages their Word: when the build with it is not produced,
    the document is built once more with every cut page returned to what it is without the cut, a
    page that failed with `MODEL_DECODE_MAX_STEPS`. If that build is produced it is the result
    (no page in its Word is cut, so no reason code); otherwise the first result stands."""
    options: dict[str, Any] = {
        "runtime": runtime, "job_id": job_id, "max_docx_bytes": max_docx_bytes,
        "table_reader": table_reader, "layout_expert": layout_expert, "story_rules": story_rules,
        "table_repair": table_repair,
    }
    result = _build_diagnostic_docx_multi(attempts, work_dir=work_dir, **options)
    cut = {a.index for a in attempts if a.raw is not None and cut_record(a.raw) is not None}
    if cut and not result.produced:
        returned = [
            replace(
                a, raw=None, prepared=None, expert_page=None,
                error_code="MODEL_DECODE_MAX_STEPS",
            )
            if a.index in cut else a
            for a in attempts
        ]
        # its own directory: a file the first build left can never be picked up
        retry_dir = work_dir / "without-cut-pages"
        try:
            retry_dir.mkdir(mode=0o700)
        except OSError as exc:
            LOGGER.warning("docx_stage_cut_retry_not_run exc_type=%s", type(exc).__name__)
        else:
            second = _build_diagnostic_docx_multi(returned, work_dir=retry_dir, **options)
            LOGGER.info(
                "docx_stage_cut_retry pages_cut=%d first=%s second=%s produced=%s",
                len(cut), ",".join(result.reason_codes), ",".join(second.reason_codes),
                second.produced,
            )
            if second.produced:
                if not loop_cut or "policies" not in second.docx_chain:
                    return second
                counts = {LOOP_CUT_COUNT_PREFIX + "pages_returned_to_failed": len(cut)}
                return replace(second, docx_chain=_with_loop_cut_entry(second.docx_chain, counts))
    return _mark_loop_cut(result, [a.raw for a in attempts], loop_cut)


def _build_diagnostic_docx_multi(
    attempts: Sequence[PageAttempt],
    *,
    runtime: Any,
    job_id: str,
    work_dir: Path,
    max_docx_bytes: int,
    table_reader: Any = None,
    layout_expert: Any = None,
    story_rules: bool = False,
    table_repair: bool = False,
) -> MultiPageDocxStageResult:
    """DEC-044 Dodatok D §1 (B1): the multi-page counterpart of
    `build_diagnostic_docx`. Each already-decoded page is sealed (`seal_page`,
    same as the single-page chain) independently; a page whose decode never
    terminated, or whose own `seal_page` call fails, becomes a `"failed"`
    `PageResult` and a non-`"terminated"` `sealed.PageDecodeResult` for
    `run.process_model_pages` -- which itself turns that into a placeholder
    paragraph rather than dropping the page (module boundary, same G1 IR
    safety rule as the single-page chain: a page failure here never touches
    the already-published per-page Prediction IR artifacts)."""
    if not attempts:
        raise ValueError("build_diagnostic_docx_multi requires at least one page attempt")
    policies = _with_story_policies(
        _with_expert_policy(
            _with_reader_policy(MULTI_PAGE_CHAIN_POLICIES, table_reader),
            table_reader, layout_expert,
        ),
        story_rules,
        multi_page=True,
    )
    story_kwargs: dict[str, Any] = (
        {"oversized_story_to_body": True, "story_from_repetition": True} if story_rules else {}
    )
    sealed_pages: list[Any] = []
    rasters: list[bytes | None] = []
    read_indexes: list[int | None] = []  # attempt index of each really sealed page, else None
    expert_pages: dict[int, Any] = {}
    provenance: list[dict[str, Any] | None] = []
    page_results: list[PageResult] = []
    for attempt in sorted(attempts, key=lambda a: a.index):
        bundle_id = f"{job_id}#{attempt.index}"
        if attempt.raw is None:
            page_results.append(
                PageResult(attempt.index, "failed", attempt.error_code, None, attempt.seconds)
            )
            sealed_pages.append(
                sealed.PageDecodeResult(
                    document_bundle_id=bundle_id, outcome=attempt.error_code or "failed"
                )
            )
            rasters.append(attempt.png_bytes)
            read_indexes.append(None)
            continue
        try:
            compression = _compression_provenance(runtime, attempt.prepared)
            page = seal_page(
                document_bundle_id=bundle_id,
                hypothesis=attempt.raw,
                eval_cache_identity=runtime.eval_cache_identity,
                visual_features=attempt.prepared.visual_features,
                component_lock_hash=runtime.component_lock_hash,
                selection_policy_hash=runtime.selection_policy_hash,
                decode_fn_identity=_decode_provenance(runtime)[0],
                max_steps=runtime.decode_policy.max_steps,
                detail=_loop_guard_detail(
                    attempt.raw.issues,
                    prefill_chunk_tokens=runtime.decode_policy.prefill_chunk_tokens,
                    speculator=_decode_provenance(runtime)[1],
                    visual_compressor=compression,
                ),
            )
        except Exception:  # module boundary (design D4/G1): one page's own error
            page_results.append(
                PageResult(attempt.index, "failed", "DOCX_CHAIN_ERROR", None, attempt.seconds)
            )
            sealed_pages.append(
                sealed.PageDecodeResult(document_bundle_id=bundle_id, outcome="error")
            )
            rasters.append(attempt.png_bytes)
            read_indexes.append(None)
            continue
        sealed_pages.append(page)
        rasters.append(attempt.png_bytes)
        read_indexes.append(attempt.index)
        provenance.append(compression)
        if attempt.expert_page is not None:
            expert_pages[attempt.index] = attempt.expert_page
        page_results.append(
            PageResult(
                attempt.index, "succeeded", None, len(attempt.raw.accepted_tokens), attempt.seconds
            )
        )
    pages_tuple = tuple(page_results)
    reader_kwargs: dict[str, Any] = {}
    all_readings: list[tuple[int | None, Any]] = []
    no_raster = [0]  # sealed pages the configured expert never ran on
    drafting = _Drafting(table_reader, runtime)
    reconstruction_counts: dict[str, int] = {}

    def _chain(row: Any, **kw: Any) -> dict[str, Any]:
        chain = _docx_chain_from_row(
            row, policies=policies, reconstruction_counts=reconstruction_counts, **kw
        )
        if table_reader is not None:
            chain = _reader_chain(
                policies, chain, table_reader, all_readings, layout_expert, no_raster[0]
            )
            _add_repair_entry(chain, table_repair and layout_expert is not None)
            drafting.add_entry(chain)
        return _with_compressor(chain, provenance)

    try:
        for index, page in enumerate(sealed_pages):
            sealed_pages[index], counts = _collapse_invisible_empty_paragraphs(page)
            for name, count in counts.items():
                reconstruction_counts[name] = reconstruction_counts.get(name, 0) + count
        if table_reader is not None:
            per_page: list[Any] = []
            merges: list[Any] = []
            with _reading(table_reader):
                for page, png, page_index in zip(sealed_pages, rasters, read_indexes, strict=True):
                    if page_index is None:
                        per_page.append(None)
                        merges.append(None)
                        continue
                    page_readings, for_reader, merge = _read_page_with_expert(
                        table_reader, layout_expert, page, png, expert_pages.get(page_index),
                        drafting.page(page, png), table_repair,
                    )
                    per_page.append(for_reader)
                    merges.append(merge)
                    if layout_expert is not None and merge is None:
                        no_raster[0] += 1
                    all_readings.extend((page_index, r) for r in page_readings)
            drafting.take()
            reader_kwargs["table_readings"] = per_page
            if layout_expert is not None:
                reader_kwargs["layout_expert"] = merges
        row = process_model_pages(
            sealed_pages,
            vocabulary=runtime.vocabulary,
            tokenizer=runtime.tokenizer,
            document_id=job_id,
            render_dir=work_dir,
            table_grid_from_geometry=True,
            headless_defaults=True,
            run_typography_snap=True,
            tab_stops_from_regions=True,
            table_geometry=True,
            story_dedup=True,
            leader_fill_v1=True,
            rasters=rasters,
            image_region_snap=True,
            recovered_image_materialization=True,
            section_geometry_snap=True,
            **reader_kwargs,
            **story_kwargs,
        )
        if row.page_outcome in _PAGE_STREAM_OUTCOMES:
            return MultiPageDocxStageResult(
                produced=False, docx_bytes=None, reason_codes=("DOCX_PAGE_STREAM_INVALID",),
                docx_chain=_chain(row), pages=pages_tuple,
            )
        if row.page_outcome != "terminated":
            return MultiPageDocxStageResult(
                produced=False, docx_bytes=None, reason_codes=("DOCX_PAGE_NOT_TERMINATED",),
                docx_chain=_chain(row), pages=pages_tuple,
            )
        envelope = row.envelope
        if envelope is None or envelope.axes.ast_status != "strict_valid":
            return MultiPageDocxStageResult(
                produced=False, docx_bytes=None, reason_codes=("DOCX_AST_NOT_STRICT",),
                docx_chain=_chain(row), pages=pages_tuple,
            )
        substituted = _font_substitution_only(envelope.renderer)
        docx_path = envelope.renderer.docx_path
        if substituted:
            docx_path = work_dir / f"{job_id.replace('/', '__')}.docx"
            if not docx_path.is_file():
                docx_path = None
        elif envelope.renderer.status != "render_ready":
            docx_path = None
        if docx_path is None:
            return MultiPageDocxStageResult(
                produced=False, docx_bytes=None, reason_codes=("DOCX_RENDER_NOT_READY",),
                docx_chain=_chain(row), pages=pages_tuple,
            )
        try:
            work_root = work_dir.resolve(strict=True)
            resolved = docx_path.resolve(strict=True)
            resolved.relative_to(work_root)
            if not resolved.is_file():
                raise ValueError("diagnostic docx path is not a regular file under the work dir")
            size = resolved.stat().st_size
            if size > max_docx_bytes:
                return MultiPageDocxStageResult(
                    produced=False, docx_bytes=None, reason_codes=("DOCX_OUTPUT_TOO_LARGE",),
                    docx_chain=_chain(row), pages=pages_tuple,
                )
            docx_bytes = resolved.read_bytes()
        except (OSError, ValueError) as exc:
            return MultiPageDocxStageResult(
                produced=False, docx_bytes=None, reason_codes=("DOCX_CHAIN_ERROR",),
                docx_chain=_chain(row, error_class=type(exc).__name__),
                pages=pages_tuple,
            )
        chain = _chain(row)
        reasons: tuple[str, ...] = ("HEADLESS_DEFAULTS_V0_APPLIED",)
        if substituted:
            chain["renderer_approximations"] = sorted(FONT_SUBSTITUTION_CODES)
            reasons += ("DOCX_FONT_SUBSTITUTED",)
        return MultiPageDocxStageResult(
            produced=True, docx_bytes=docx_bytes, reason_codes=reasons, docx_chain=chain,
            pages=pages_tuple,
        )
    except Exception as exc:  # module boundary: sealed per-page IR remains usable
        return MultiPageDocxStageResult(
            produced=False,
            docx_bytes=None,
            reason_codes=("DOCX_CHAIN_ERROR",),
            docx_chain=_with_compressor(
                {
                    "policy_id": hd.POLICY_ID,
                    "policy_status": hd.POLICY_STATUS,
                    "page_outcome": "error",
                    "error_class": type(exc).__name__,
                },
                provenance,
            ),
            pages=pages_tuple,
        )
