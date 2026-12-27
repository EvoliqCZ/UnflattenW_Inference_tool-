"""Separately supervised CLI for the single-GPU diagnostic worker."""

from __future__ import annotations

import argparse
import io
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from unflatten import layout_expert
from unflatten.eval.builder_chain import layout_expert_merge as lem
from unflatten.eval.builder_chain import table_reader_replace as trr
from unflatten.eval.builder_chain import table_repair as trp
from unflatten.layout_expert.runtime import LayoutExpert, verify_weights
from unflatten.model.candidate_runtime import (
    KV_CACHE_MODES,
    SERVICE_SPECULATORS,
    DecodePolicy,
    RuntimeIdentityPin,
    attach_bundle_drafter,
    load_candidate_runtime,
    speculator_refusal,
)
from unflatten.model.loop_cut import load_loop_cut_policy
from unflatten.model.quantization.auto_policy import load_auto_policy, resolve_auto_quantization
from unflatten.model.quantization.spec import QuantizationSpec
from unflatten.model.speculative import dflash2
from unflatten.model.speculative.dflash import DflashDrafterStale
from unflatten.service.artifact_store import ArtifactStore
from unflatten.service.device_memory import cuda_memory_info
from unflatten.service.docx_stage import diagnostic_docx_capability, story_rules_refusal
from unflatten.service.engines.native import NativeEngine
from unflatten.service.inference_engine import (
    EngineId,
    EngineRegistry,
    InferenceEngine,
)
from unflatten.service.job_store import JobStore
from unflatten.service.job_store_types import ModelCommandConflict
from unflatten.service.model_bundle import (
    ALLOWLIST_FILENAME,
    BACKBONE_DIRNAME,
    CAPS_FILENAME,
    COMPONENT_LOCK_FILENAME,
    DECODE_POLICY_FILENAME,
    ModelBundleInvalid,
    checkpoint_path,
    drafter_weights_path,
    layout_expert_base_dir_next_to,
    layout_expert_weights_path,
    manifest_sha256,
    require_bundle_compressor_loaded,
    sparse_model_dir,
    table_reader_weights_path,
    verify_bundle,
    visual_compressor_spec,
    visual_feature_tap_from_identities,
)
from unflatten.service.model_commands import (
    ConfigurationRefused,
    EngineUnavailable,
    ModelCommandExecutor,
)
from unflatten.service.model_runtime import DiagnosticModelRuntime, attach_bundle_table_reader
from unflatten.service.model_variants import (
    SERVICE_DEFAULT_KV_CACHE_MODE,
    is_variant_downloaded,
    resolve_default_variant,
    static_kv_reserve_mib,
    variant_fit_reason,
)
from unflatten.service.models_config import (
    ModelsConfigInvalid,
    is_published,
    load_models_config,
)
from unflatten.service.pdf_sandbox import PdfSandbox
from unflatten.service.policy import DEFAULT_RUNTIME_POLICY_PATH, load_runtime_policy
from unflatten.service.retention import JobStoreRetentionRepository, RetentionSweeper
from unflatten.service.speculator_choice import speculator_state
from unflatten.service.worker import DiagnosticWorker
from unflatten.table_reader import draft as reader_draft
from unflatten.table_reader.runtime import TableReader
from unflatten.table_reader.shared import BaseWeightsUnusable

LOGGER = logging.getLogger(__name__)


_STORY_RULES = ("off", "on")
_LOOP_CUT = ("off", "on")
_TABLE_READER = ("off", "on")
_TABLE_READER_DRAFT = ("off", "on")
_TABLE_REPAIR = ("off", "on")
#: Exit code of a worker whose resident base weights are not the originals; the restart reloads
#: the model from the bundle.
_EXIT_BASE_WEIGHTS_UNUSABLE = 3


def _deepstack_from_env() -> bool | None:
    """`None` when `UNFLATTEN_DEEPSTACK` is unset or empty (the bundle decides), else today's
    reading: "1" is on, anything else ("0") is off."""
    raw = os.environ.get("UNFLATTEN_DEEPSTACK")
    return raw == "1" if raw else None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the fenced diagnostic GPU worker")
    parser.add_argument("--job-db", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=DEFAULT_RUNTIME_POLICY_PATH)
    parser.add_argument("--sandbox-image", required=True)
    parser.add_argument("--sandbox-runtime", choices=("docker", "podman"), default="podman")
    parser.add_argument("--sandbox-allow-rootful", action="store_true")
    parser.add_argument(
        "--model-bundle",
        type=Path,
        default=None,
        help="D7 self-contained model bundle directory; mutually exclusive with "
        "--models-config, one of the two is required",
    )
    parser.add_argument(
        "--model-bundle-sha256",
        default=None,
        help="optional pin on the bundle manifest's own sha256 (UNFLATTEN_MODEL_BUNDLE_SHA256); "
        "ignored when --models-config resolves an hf source (its own "
        "bundle_manifest_sha256 is used instead)",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=os.environ.get("UNFLATTEN_MODELS_CONFIG") or None,
        help="DEC-044 Dodatok D §1 models variants config (UNFLATTEN_MODELS_CONFIG); "
        "mutually exclusive with --model-bundle. This worker still loads exactly ONE "
        "resident variant at startup (--variant, default the config's default_variant) "
        "-- it does not switch variants between jobs of a running process.",
    )
    parser.add_argument(
        "--variant",
        default=None,
        help="variant_id to load from --models-config; defaults to its default_variant",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=None,
        help="cache directory for --models-config hf source downloads "
        "(defaults to huggingface_hub's own default, honouring HF_HOME)",
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--attention-implementation", default="sdpa")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker-id", default="worker_gpu_0")
    parser.add_argument("--idle-seconds", type=float, default=1.0)
    parser.add_argument(
        "--precision",
        choices=("bf16", "int8", "fp8", "int4", "auto"),
        default=os.environ.get("UNFLATTEN_PRECISION", "bf16"),
        help="decoder weight precision to load (UNFLATTEN_PRECISION); "
        "default bf16 is today's byte-identical behaviour. Must match the "
        "model bundle's own precision identity -- a mismatch is refused. "
        "'auto' resolves from measured free VRAM/compute capability at "
        "startup (quantization.auto_policy) and ignores --kv-cache.",
    )
    parser.add_argument(
        "--kv-cache",
        choices=("bf16", "fp8"),
        default=os.environ.get("UNFLATTEN_KV_CACHE", "bf16"),
        help="KV cache storage dtype (UNFLATTEN_KV_CACHE); default bf16 is "
        "today's byte-identical behaviour",
    )
    parser.add_argument(
        "--kv-cache-mode",
        choices=KV_CACHE_MODES,
        # `or`: an env_file exports a present-but-empty variable.
        default=os.environ.get("UNFLATTEN_KV_CACHE_MODE") or SERVICE_DEFAULT_KV_CACHE_MODE,
        help="what backs the decode's KV cache (UNFLATTEN_KV_CACHE_MODE); default "
        "'static_graph' (owner decisions 2026-09-29: preallocated StaticKVCache plus "
        "piecewise CUDA graphs for the q=1 step, identical output, up to ~650 MiB "
        "more VRAM). 'static' is the same cache without graphs; 'bf16_dynamic' is "
        "the pre-2026-09-29 behaviour; see CandidateRuntime.kv_cache_mode.",
    )
    parser.add_argument(
        "--speculator",
        choices=SERVICE_SPECULATORS,
        # `or`: an env_file exports a present-but-empty variable.
        default=os.environ.get("UNFLATTEN_SPECULATOR") or None,
        help="speculative decode (UNFLATTEN_SPECULATOR); unset = the bundle decides: "
        "'ngram' for a bundle that carries its own table reader, else 'off'. 'off' = the "
        "plain decode, bit-identical (DEC-096, RFC005-ERRATA-019). 'ngram' drafts with the "
        "grammar-walk n-gram speculator and verifies on the split-causal graph; needs "
        "kv-cache-mode static_graph and a loop guard other than v1. 'ngram+dflash2' adds "
        "the DFlash 2 drafter the bundle carries (RFC005-ERRATA-021): refused until that "
        "policy is RATIFIED and for a bundle without a drafter; it also needs the loop "
        "guard the drafter was trained under (v3 r2, the default).",
    )
    parser.add_argument(
        "--deepstack",
        action="store_true",
        default=_deepstack_from_env(),
        help="DEC-056: run a bundle whose checkpoint was trained with DeepStack (v16). Unset "
        "(no flag; UNFLATTEN_DEEPSTACK absent or empty) = a bundle that carries its own table "
        "reader decides by its identities.visual_feature_tap, any other bundle runs without. "
        "UNFLATTEN_DEEPSTACK=1 is on, 0 is off. A contradiction with the bundle is refused in "
        "both directions.",
    )
    parser.add_argument(
        "--fp8-shared-input-quant",
        action=argparse.BooleanOptionalAction,
        default=_env_bool_or_raw(_FP8_SHARED_INPUT_QUANT_ENV),
        help="fp8 decoder only: q/k/v and gate/up share one activation "
        f"quantization ({_FP8_SHARED_INPUT_QUANT_ENV}); default ON for an fp8 "
        "decoder, off otherwise (owner 2026-09-30). Output is bit-identical "
        "(docs/runs/fp8-qkv-fusion-2026-09-29.md). An explicit "
        "--fp8-shared-input-quant is refused with a non-fp8 --precision; a non-fp8 "
        "variant resolved at load time (models config, auto) loads unshared and the "
        "load log line says so.",
    )
    parser.add_argument(
        "--loop-guard",
        choices=LOOP_GUARD_OVERRIDES,
        # `or`: an env_file exports a present-but-empty variable.
        default=os.environ.get("UNFLATTEN_LOOP_GUARD") or SERVICE_DEFAULT_LOOP_GUARD,
        help="loop guard for the decode (UNFLATTEN_LOOP_GUARD); default 'v3' with arm "
        "'r2' (DEC-055 frozen criteria passed, docs/runs/loop-guard-v3-2026-09-29.md). "
        "'bundle' keeps the model bundle's own decode_policy value (today 'v2'); 'v2' "
        "forces v2.",
    )
    parser.add_argument(
        "--loop-guard-v3-arm",
        default=os.environ.get("UNFLATTEN_LOOP_GUARD_V3_ARM") or None,
        help="loop guard v3 arm, e.g. 'r1' or 'r2+r4' (UNFLATTEN_LOOP_GUARD_V3_ARM); "
        "only with --loop-guard v3; unset = the service default "
        f"'{SERVICE_DEFAULT_LOOP_GUARD_V3_ARM}'.",
    )
    parser.add_argument(
        "--engines",
        default=os.environ.get("UNFLATTEN_ENGINES", "native"),
        help="comma-separated InferenceEngine ids this worker may run a variant "
        "under (UNFLATTEN_ENGINES); 'native' is always the reference engine. A "
        "non-native engine stays unavailable until its parity gate is proven "
        "(design §17.5).",
    )
    parser.add_argument(
        "--table-reader-weights",
        type=Path,
        default=None,
        metavar="FINAL_PT",
        help="enable `table-reader-replace.v0` in the Word chain with these arm L weights "
        "(DEC-092 step 2), for a bundle without its own reader. Refused unless the policy is "
        "RATIFIED (DEC-093); also refused next to a bundle that carries a table reader.",
    )
    parser.add_argument(
        "--table-reader",
        choices=_TABLE_READER,
        # `or`: an env_file exports a present-but-empty variable.
        default=os.environ.get("UNFLATTEN_TABLE_READER") or None,
        help="the table reader a bundle carries, on the resident base model "
        "(UNFLATTEN_TABLE_READER); unset = on for such a bundle. 'off' = not built, so the "
        "layout expert merge is off too. 'on' is refused for a bundle without a reader.",
    )
    parser.add_argument(
        "--table-reader-draft",
        choices=_TABLE_READER_DRAFT,
        default=os.environ.get("UNFLATTEN_TABLE_READER_DRAFT") or None,
        help="`table-reader-draft.v0` (UNFLATTEN_TABLE_READER_DRAFT): the table reader checks "
        "tokens copied from the main model's own tables (RATIFIED, DEC-105). Unset = on for a "
        "bundle that carries a reader, else off; 'on' is refused without a table reader.",
    )
    parser.add_argument(
        "--table-repair",
        choices=_TABLE_REPAIR,
        default=os.environ.get("UNFLATTEN_TABLE_REPAIR") or None,
        help="`table-repair.v0` (UNFLATTEN_TABLE_REPAIR): three rules that keep table readings "
        "the Word chain would otherwise lose. Unset = on for a bundle that carries its own "
        "table reader once the policy is RATIFIED, else off. 'on' is refused until it is, and "
        "without a table reader and a layout expert.",
    )
    parser.add_argument(
        "--layout-expert-weights",
        type=Path,
        default=None,
        metavar="EMA_PT",
        help="enable `layout-expert-merge.v0` in the Word chain with these layout expert weights "
        "(DEC-094 addendum A; the expert is experimental: it did not pass its own quality "
        "gate). Needs --table-reader-weights and the pinned sha256; off without this flag.",
    )
    parser.add_argument(
        "--story-rules",
        choices=_STORY_RULES,
        # `or`: an env_file exports a present-but-empty variable.
        default=os.environ.get("UNFLATTEN_STORY_RULES") or None,
        help="header/footer rules in the Word chain (UNFLATTEN_STORY_RULES): "
        "`oversized-story-to-body.v0` and, for multi-page jobs, `story-from-repetition.v0`. "
        "Unset = the bundle decides: on for a bundle that carries its own table reader, else "
        "off. On is refused until both policies are RATIFIED.",
    )
    parser.add_argument(
        "--loop-cut",
        choices=_LOOP_CUT,
        default=os.environ.get("UNFLATTEN_LOOP_CUT") or None,
        help="`loop-cut.v1` (UNFLATTEN_LOOP_CUT): a page that repeats itself, or writes only "
        "marks, to the step cap gives a Word of what came before that, marked as incomplete. "
        "Unset = the bundle decides: on for a bundle that carries its own table reader, else "
        "off. On is refused until the policy is RATIFIED.",
    )
    return parser


_FP8_SHARED_INPUT_QUANT_ENV = "UNFLATTEN_FP8_SHARED_INPUT_QUANT"
_ENV_TRUE = frozenset({"1", "true", "yes", "on"})
_ENV_FALSE = frozenset({"", "0", "false", "no", "off"})


def _env_bool_or_raw(name: str) -> bool | str | None:
    """`True`/`False` for a recognised value of environment variable `name`,
    `None` (= the built-in default) when it is unset or empty, else the raw
    string -- argparse never validates a default, so `main` refuses a
    non-bool explicitly."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    value = raw.strip().lower()
    if value in _ENV_TRUE:
        return True
    if value in _ENV_FALSE:
        return False
    return raw


#: Loop guards `--loop-guard` may select; "bundle" keeps the bundle's own value.
LOOP_GUARD_OVERRIDES = ("bundle", "v2", "v3")
#: DEC-055: arm r2 passed all three frozen criteria on 42 val_iid pages
#: (`docs/runs/loop-guard-v3-2026-09-29.md`), so the service decodes with it by
#: default.
SERVICE_DEFAULT_LOOP_GUARD = "v3"
SERVICE_DEFAULT_LOOP_GUARD_V3_ARM = "r2"


def apply_loop_guard_override(
    decode_policy: DecodePolicy, loop_guard: str | None, loop_guard_v3_arm: str | None
) -> DecodePolicy:
    """DEC-055 switch: `None` returns `decode_policy` unchanged (the bundle's
    frozen value); otherwise the loop guard (and v3 arm) are replaced and
    the override is logged, so a v3 worker is never mistaken for the bundle's
    frozen policy."""
    if loop_guard in (None, "bundle"):
        return decode_policy
    if loop_guard == "v3" and loop_guard_v3_arm is None:
        loop_guard_v3_arm = SERVICE_DEFAULT_LOOP_GUARD_V3_ARM
    LOGGER.info(
        "worker_loop_guard_override bundle=%s override=%s v3_arm=%s",
        decode_policy.loop_guard,
        loop_guard,
        loop_guard_v3_arm,
    )
    return replace(decode_policy, loop_guard=loop_guard, loop_guard_v3_arm=loop_guard_v3_arm)


#: `{engine_id: factory}` a worker may name in `--engines`. `native` is always
#: importable and `parity_status="reference"` (§17.5).
_ENGINE_FACTORIES: dict[EngineId, Callable[[], InferenceEngine]] = {
    "native": NativeEngine,
}


def _parse_engines(engines_arg: str) -> tuple[EngineId, ...]:
    """Validate `--engines`/`UNFLATTEN_ENGINES` against the known engine ids,
    preserving the given order. Raises on an empty or unknown name -- a
    worker never silently drops an engine the operator named."""
    names = tuple(name.strip() for name in engines_arg.split(",") if name.strip())
    if not names:
        raise ValueError("--engines must name at least one engine")
    unknown = [name for name in names if name not in _ENGINE_FACTORIES]
    if unknown:
        raise ValueError(f"--engines names unknown engine(s): {unknown}")
    return names


def _build_engine_registry(engines_arg: str) -> EngineRegistry:
    names = _parse_engines(engines_arg)
    return EngineRegistry(factories={name: _ENGINE_FACTORIES[name] for name in names})


def _refuse_speculator_before_load(
    speculator: str,
    *,
    kv_cache_mode: str,
    prefill_chunk_tokens: int | None,
    loop_guard: str | None,
    by_default: bool = False,
) -> None:
    """Fail closed before any load: a speculator the runtime cannot honour
    (`candidate_runtime.speculator_refusal`) is rejected, never left inactive. `by_default`:
    the bundle turned it on, so the message names the switch that turns it off."""
    message = speculator_refusal(
        speculator,
        kv_cache_mode=kv_cache_mode,
        prefill_chunk_tokens=prefill_chunk_tokens,
        loop_guard=loop_guard,
    )
    if message is not None:
        if by_default:
            message += "; this bundle turns the speculator on by default, run with --speculator off"
        raise ConfigurationRefused(message)


def _load_speculator(speculator: str) -> str:
    """What the runtime is loaded with: the hybrid's drafter is attached to an `ngram` runtime."""
    return "ngram" if speculator == "ngram+dflash2" else speculator


def _refuse_reader_flags_for_bundle(args: argparse.Namespace, bundle_reader: Path | None) -> None:
    """One source of the table reader: a bundle that carries one (`bundle_reader`) takes no
    `--table-reader-weights`, and a bundle without one cannot honour `--table-reader on`. A draft
    needs a reader from either source. Raised before any weight is loaded."""
    if args.table_reader_draft == "on" and (
        args.table_reader == "off" if bundle_reader is not None
        else args.table_reader_weights is None
    ):
        raise ConfigurationRefused(
            "--table-reader-draft on/UNFLATTEN_TABLE_READER_DRAFT=on needs a table reader, and "
            "this worker would have none"
        )
    if bundle_reader is None:
        if args.table_reader == "on":
            raise ConfigurationRefused(
                "--table-reader on/UNFLATTEN_TABLE_READER=on needs a bundle that carries a table "
                "reader, and this bundle carries none"
            )
        return
    if args.table_reader_weights is not None:
        raise ConfigurationRefused(
            "--table-reader-weights/UNFLATTEN_TABLE_READER_WEIGHTS is not accepted with a bundle "
            "that carries its own table reader: remove it"
        )


def _refuse_repair_flag_for_bundle(
    args: argparse.Namespace, bundle_reader: Path | None, compressor: object | None
) -> None:
    """`table-repair.v0` edits what the reader and the layout expert give: an explicit `on` needs
    both (a compressor bundle carries its own expert). Raised before any weight is loaded."""
    if args.table_repair != "on":
        return
    reader = (
        args.table_reader != "off" if bundle_reader is not None
        else args.table_reader_weights is not None
    )
    if not reader or (compressor is None and args.layout_expert_weights is None):
        raise ConfigurationRefused(
            "--table-repair on/UNFLATTEN_TABLE_REPAIR=on needs a table reader and a layout "
            "expert, and this worker would not have both"
        )


def _bundle_defaults(
    args: argparse.Namespace, *, one_package: bool, drafter: bool = False
) -> tuple[str, bool, bool, bool, bool, bool]:
    """`(speculator, story_rules, reader_on, loop_cut, draft, repair)` for the bundle being
    loaded: an explicit value wins, an unset switch is on only for a one-package bundle (one that
    carries a reader). `draft` and `repair` are the bundle's reader's: unset, each stays off
    while its policy is not RATIFIED. So does the `drafter` a one-package bundle may carry."""
    hybrid = drafter and dflash2.POLICY_STATUS == "RATIFIED"
    speculator = args.speculator or (
        "ngram+dflash2" if hybrid else "ngram" if one_package else "off"
    )
    story_rules = one_package if args.story_rules is None else args.story_rules == "on"
    reader_on = one_package and args.table_reader != "off"
    loop_cut = one_package if args.loop_cut is None else args.loop_cut == "on"
    draft = reader_on and (
        reader_draft.POLICY_STATUS == "RATIFIED"
        if args.table_reader_draft is None else args.table_reader_draft == "on"
    )
    repair = reader_on and (
        trp.POLICY_STATUS == "RATIFIED"
        if args.table_repair is None else args.table_repair == "on"
    )
    return speculator, story_rules, reader_on, loop_cut, draft, repair


def _refuse_unratified_bundle_policies(
    *, story_rules: bool, reader_on: bool, loop_cut: bool
) -> None:
    """A policy the bundle would turn on must be RATIFIED; the message names the policy and the
    switch that turns it off."""
    if reader_on:
        for policy in (trr, lem):
            if policy.POLICY_STATUS != "RATIFIED":
                raise ConfigurationRefused(
                    f"{policy.POLICY_ID} is {policy.POLICY_STATUS}; ratify before enabling in "
                    "the service, or run with --table-reader off"
                )
    if story_rules:
        refusal = story_rules_refusal()
        if refusal is not None:
            raise ConfigurationRefused(f"{refusal}; or run with --story-rules off")
    if loop_cut:
        cut_policy = load_loop_cut_policy()
        if cut_policy.status != "RATIFIED":
            raise ConfigurationRefused(
                f"{cut_policy.policy_id} is {cut_policy.status}; ratify before enabling in "
                "the service, or run with --loop-cut off"
            )


def main(argv: list[str] | None = None) -> int:
    """Load one resident model from a verified bundle, then process jobs
    serially until interrupted."""
    args = _parser().parse_args(argv)
    if args.idle_seconds <= 0:
        raise ValueError("idle-seconds must be positive")
    if args.kv_cache_mode not in KV_CACHE_MODES:
        # argparse never checks a default (here: the environment) against
        # `choices`, so a typo in UNFLATTEN_KV_CACHE_MODE lands here.
        raise ValueError(
            "--kv-cache-mode/UNFLATTEN_KV_CACHE_MODE must be one of "
            f"{list(KV_CACHE_MODES)}, got {args.kv_cache_mode!r}"
        )
    if args.speculator is not None and args.speculator not in SERVICE_SPECULATORS:
        # argparse never checks a default (here: the environment) against `choices`.
        raise ValueError(
            "--speculator/UNFLATTEN_SPECULATOR must be one of "
            f"{list(SERVICE_SPECULATORS)}, got {args.speculator!r}"
        )
    if args.speculator == "ngram+dflash2" and dflash2.POLICY_STATUS != "RATIFIED":
        raise ValueError(
            "--speculator/UNFLATTEN_SPECULATOR=ngram+dflash2 is refused: "
            f"{dflash2.POLICY_ID} is {dflash2.POLICY_STATUS}; ratify before enabling it in "
            "the service"
        )
    # Before the sandbox or any load. An unset speculator, `--loop-guard bundle` and
    # the bundle's prefill chunking are only known once the bundle is read;
    # `_load_variant` refuses those cases before the model load.
    _refuse_speculator_before_load(
        _load_speculator(args.speculator or "off"),
        kv_cache_mode=args.kv_cache_mode,
        prefill_chunk_tokens=None,
        loop_guard=args.loop_guard,
    )
    if args.fp8_shared_input_quant is not None and not isinstance(
        args.fp8_shared_input_quant, bool
    ):
        raise ValueError(
            f"{_FP8_SHARED_INPUT_QUANT_ENV} must be one of "
            f"{sorted(_ENV_TRUE | _ENV_FALSE)}, got {args.fp8_shared_input_quant!r}"
        )
    if (
        args.fp8_shared_input_quant is True
        and args.precision not in ("fp8", "auto")
        and (args.models_config is None)
    ):
        raise ValueError(
            f"--fp8-shared-input-quant needs an fp8 decoder, got --precision {args.precision!r}"
        )
    if args.loop_guard not in (None, *LOOP_GUARD_OVERRIDES):
        raise ValueError(
            "--loop-guard/UNFLATTEN_LOOP_GUARD must be one of "
            f"{list(LOOP_GUARD_OVERRIDES)}, got {args.loop_guard!r}"
        )
    if args.loop_guard_v3_arm is not None and args.loop_guard != "v3":
        raise ValueError("--loop-guard-v3-arm/UNFLATTEN_LOOP_GUARD_V3_ARM needs --loop-guard v3")
    if args.loop_guard == "v3":
        from unflatten.model.loop_guard_v3 import load_loop_guard_v3_policy, resolve_arm

        resolve_arm(
            load_loop_guard_v3_policy(),
            args.loop_guard_v3_arm or SERVICE_DEFAULT_LOOP_GUARD_V3_ARM,
        )
    if args.table_reader is not None and args.table_reader not in _TABLE_READER:
        # argparse never checks a default (here: the environment) against `choices`.
        raise ValueError(
            "--table-reader/UNFLATTEN_TABLE_READER must be one of "
            f"{list(_TABLE_READER)}, got {args.table_reader!r}"
        )
    if args.table_reader == "off" and args.table_reader_weights is not None:
        raise ValueError(
            "--table-reader off/UNFLATTEN_TABLE_READER=off contradicts "
            "--table-reader-weights/UNFLATTEN_TABLE_READER_WEIGHTS: remove one of them"
        )
    if args.table_reader_weights is not None:
        if not args.table_reader_weights.is_file():
            raise ValueError(
                f"--table-reader-weights {args.table_reader_weights} is not an existing file"
            )
        if trr.POLICY_STATUS != "RATIFIED":
            raise ValueError(
                "table-reader-replace.v0 is PROPOSED; ratify before enabling in the service"
            )
    if args.layout_expert_weights is not None:
        if not args.layout_expert_weights.is_file():
            raise ValueError(
                f"--layout-expert-weights {args.layout_expert_weights} is not an existing file"
            )
        # "needs --table-reader-weights" moved to `_load_variant`: it holds only for a bundle
        # WITHOUT a compressor (a compressor bundle refuses this flag altogether).
        if args.table_reader_weights is not None and lem.POLICY_STATUS != "RATIFIED":
            raise ValueError(
                "layout-expert-merge.v0 is PROPOSED; ratify before enabling in the service"
            )
        verify_weights(args.layout_expert_weights)  # ValueError naming both hashes
    if args.story_rules is not None and args.story_rules not in _STORY_RULES:
        # argparse never checks a default (here: the environment) against `choices`.
        raise ValueError(
            "--story-rules/UNFLATTEN_STORY_RULES must be one of "
            f"{list(_STORY_RULES)}, got {args.story_rules!r}"
        )
    if args.story_rules == "on":
        refusal = story_rules_refusal()
        if refusal is not None:
            raise ValueError(refusal)
    if args.loop_cut is not None and args.loop_cut not in _LOOP_CUT:
        raise ValueError(
            "--loop-cut/UNFLATTEN_LOOP_CUT must be one of "
            f"{list(_LOOP_CUT)}, got {args.loop_cut!r}"
        )
    if args.loop_cut == "on":
        cut_policy = load_loop_cut_policy()
        if cut_policy.status != "RATIFIED":
            raise ValueError(
                f"--loop-cut/UNFLATTEN_LOOP_CUT=on is refused: {cut_policy.policy_id} is "
                f"{cut_policy.status}; ratify before enabling it in the service"
            )
    if args.table_reader_draft is not None and args.table_reader_draft not in _TABLE_READER_DRAFT:
        raise ValueError(
            "--table-reader-draft/UNFLATTEN_TABLE_READER_DRAFT must be one of "
            f"{list(_TABLE_READER_DRAFT)}, got {args.table_reader_draft!r}"
        )
    if args.table_reader_draft == "on" and reader_draft.POLICY_STATUS != "RATIFIED":
        raise ValueError(
            "--table-reader-draft/UNFLATTEN_TABLE_READER_DRAFT=on is refused: "
            f"{reader_draft.POLICY_ID} is {reader_draft.POLICY_STATUS}; ratify before enabling "
            "it in the service"
        )
    if args.table_repair is not None and args.table_repair not in _TABLE_REPAIR:
        raise ValueError(
            "--table-repair/UNFLATTEN_TABLE_REPAIR must be one of "
            f"{list(_TABLE_REPAIR)}, got {args.table_repair!r}"
        )
    if args.table_repair == "on" and trp.POLICY_STATUS != "RATIFIED":
        raise ValueError(
            "--table-repair/UNFLATTEN_TABLE_REPAIR=on is refused: "
            f"{trp.POLICY_ID} is {trp.POLICY_STATUS}; ratify before enabling it in the service"
        )
    if (args.model_bundle is None) == (args.models_config is None):
        raise ValueError("exactly one of --model-bundle or --models-config is required")
    engine_registry = _build_engine_registry(args.engines)
    policy = load_runtime_policy(args.policy)
    sandbox = PdfSandbox(
        policy=policy,
        image=args.sandbox_image,
        runtime=args.sandbox_runtime,
        allow_rootful=args.sandbox_allow_rootful,
    )
    # G7: do not load a model or claim an untrusted PDF job when the OCI
    # runtime is rootful without explicit authorization, unrooted, or running
    # an image with the wrong scanner identity.
    sandbox.require_ready()
    jobs = JobStore(
        args.job_db,
        lease_duration_seconds=policy["lease_duration_seconds"],
        max_attempts=policy["max_attempts"],
        global_active_jobs=policy["global_active_jobs"],
        active_jobs_per_principal=policy["active_jobs_per_principal"],
    )
    jobs.initialize()
    # design §4.2 "Reštart workera uprostred": a `running` model command whose
    # heartbeat went stale (the previous worker process died mid-download or
    # mid-load) must be requeued before this process claims anything.
    jobs.requeue_stale_model_commands(
        now=time.time(), stale_after=2 * policy["heartbeat_interval_seconds"]
    )

    readiness_writer = None
    variants_by_id: dict[str, Any] = {}
    if args.models_config is not None:
        config = load_models_config(args.models_config)
        variants_by_id = {variant["variant_id"]: variant for variant in config["variants"]}
        requested_variant_id = args.variant or config["default_variant"]
        if requested_variant_id == "auto":
            # design §4.2 "Štartovací auto-load": an explicit --variant always
            # wins over "auto" (plan note 6 / item A.6) -- this branch is only
            # reached when the operator did not name a variant and either the
            # config's own default_variant or --variant itself is "auto".
            readiness_writer = jobs.claim_readiness_writer(
                worker_id=args.worker_id, now=time.time()
            )
            facts = _measure_own_device_facts(args.device)
            if facts is not None:
                jobs.publish_model_state(
                    readiness_writer, resident_variant=None, now=time.time(), **facts
                )

            def publish_startup(now: float) -> None:
                snapshot = sandbox.readiness()
                jobs.publish_readiness(
                    readiness_writer,
                    worker_ready=False,
                    sandbox_ready=snapshot["ready"] is True,
                    diagnostic_docx_ready=False,
                    now=now,
                    available_engines=engine_registry.available(),
                    sandbox_rootful=(
                        snapshot["rootless"] is False and snapshot["runtime_kind"] == "docker"
                    ),
                )

            publish_startup(time.time())
            bootstrap_provider = _BootstrapModelProvider(args, policy)
            bootstrap_executor = ModelCommandExecutor(
                jobs=jobs,
                worker_id=args.worker_id,
                cache_dir=args.hf_cache_dir,
                variants=variants_by_id,
                model_provider=bootstrap_provider,
                heartbeat_interval_seconds=policy["heartbeat_interval_seconds"],
                publish_readiness=publish_startup,
            )
            # Downloads and cache deletion do not need an admissible GPU.
            # Service them even when the subsequent cold load cannot fit.
            while bootstrap_executor.run_once(kinds=("download", "delete")):
                pass
            resolved_variant_id = _resolve_auto_variant(args, config, engine_registry, jobs)
            if resolved_variant_id is None:
                code = "MODEL_ENGINE_UNAVAILABLE" if facts is None else "MODEL_VARIANT_DOES_NOT_FIT"
                for variant in config["variants"]:
                    if is_published(variant):
                        jobs.record_model_startup_failure(
                            variant_id=variant["variant_id"], error_code=code, now=time.time()
                        )
                raise SystemExit(
                    "--variant auto: no configured variant fits this worker's available "
                    "engines and measured VRAM; see the model status for its error"
                )
            # Resume queued/stale download commands before adding a different
            # startup kind for the same variant. A load already queued by the
            # user may satisfy startup itself.
            automatic_load_queued = False
            while bootstrap_provider.loaded is None:
                if bootstrap_executor.run_once():
                    continue
                if automatic_load_queued:
                    break
                try:
                    jobs.enqueue_model_command(
                        kind="load",
                        variant_id=resolved_variant_id,
                        requested_by="worker",
                        now=time.time(),
                    )
                except ModelCommandConflict:
                    # A UI download may arrive between draining the queue and
                    # this enqueue. Execute it, then retry. A live command
                    # owned by another worker must not cause a busy loop.
                    if not bootstrap_executor.run_once():
                        raise SystemExit("--variant auto: another model command is active")
                    continue
                automatic_load_queued = True
            if bootstrap_provider.loaded is None:
                raise SystemExit(
                    f"--variant auto: startup load of {resolved_variant_id!r} failed -- "
                    "see the model_commands row for its error_code"
                )
            loaded = bootstrap_provider.loaded
            # Do not leave an invisible owner of the initial model in main().
            bootstrap_provider.loaded = None
            del bootstrap_provider, bootstrap_executor
        else:
            loaded = _load_variant(args, policy, selected_variant=None)
    else:
        loaded = _load_variant(args, policy, selected_variant=None)
    model = loaded.model
    docx_capable = loaded.docx_capable

    # Owner 21. 12. ("layout expert ma byt tiez nativny"): a compressor bundle carries its own
    # layout expert. One instance per weights file, shared with the worker, loaded NOW so a broken
    # expert stops the start instead of turning every page into a fallback page.
    bundle_experts = _BundleExperts(args.device)
    boot_expert_weights = getattr(model, "layout_expert_weights", None)
    if boot_expert_weights is not None:
        bundle_experts.load(boot_expert_weights)

    artifact_store = ArtifactStore(args.artifact_root)
    if readiness_writer is None:
        readiness_writer = jobs.claim_readiness_writer(worker_id=args.worker_id, now=time.time())
    _publish_model_state(
        jobs, readiness_writer, args.device, loaded.selected_variant, model=model
    )

    def publish_readiness(now: float) -> None:
        sandbox_snapshot = sandbox.readiness()
        model_ready = model_provider is None or model_provider.is_loaded
        jobs.publish_readiness(
            readiness_writer,
            worker_ready=model_ready,
            sandbox_ready=sandbox_snapshot["ready"] is True,
            diagnostic_docx_ready=docx_capable and model_ready,
            now=now,
            available_engines=engine_registry.available(),
            sandbox_rootful=(
                sandbox_snapshot["rootless"] is False
                and sandbox_snapshot["runtime_kind"] == "docker"
            ),
        )

    model_provider: _SwitchingModelProvider | None = None
    model_arg: DiagnosticModelRuntime | None = model
    command_executor: ModelCommandExecutor | None = None
    if args.models_config is not None:
        # DEC-044 Dodatok D §1 fix (2026-09-27): only a `--models-config`
        # worker can ever be asked for a variant other than the one it
        # booted with -- `--model-bundle` keeps the single fixed `model=`.
        model_provider = _SwitchingModelProvider(
            args=args,
            policy=policy,
            jobs=jobs,
            readiness_writer=readiness_writer,
            initial=loaded,
            engine_registry=engine_registry,
            bundle_experts=bundle_experts,
        )
        model_arg = None
        # design §4.2: the persistent executor for commands enqueued after
        # startup (download/load/delete via the API) -- run in the main loop
        # before `worker.run_once()`.
        command_executor = ModelCommandExecutor(
            jobs=jobs,
            worker_id=args.worker_id,
            cache_dir=args.hf_cache_dir,
            variants=variants_by_id,
            model_provider=model_provider,
            heartbeat_interval_seconds=policy["heartbeat_interval_seconds"],
            publish_readiness=publish_readiness,
        )

    component_lock_hash = loaded.identities["component_lock_hash"]
    # The provider (or `model_arg`) now owns the resident model. main()'s own
    # references would keep the boot model on the GPU for the whole process,
    # so a later switch could never free it (live 2026-09-27: switching
    # fp8 -> int4 -> fp8 ran out of memory with the old model still resident).
    del loaded, model
    worker = DiagnosticWorker(
        worker_id=args.worker_id,
        jobs=jobs,
        artifacts=artifact_store,
        sandbox=sandbox,
        model=model_arg,
        model_provider=model_provider,
        policy=policy,
        component_lock_hash=component_lock_hash,
        work_root=args.work_root,
        readiness_heartbeat=publish_readiness,
        diagnostic_docx_capable=docx_capable,
        table_reader=(
            TableReader(
                args.table_reader_weights, device=args.device,
                draft=args.table_reader_draft == "on",
            )
            if args.table_reader_weights is not None
            else None
        ),
        layout_expert=(
            LayoutExpert(args.layout_expert_weights, device=args.device)
            if args.layout_expert_weights is not None
            else None
        ),
        layout_expert_for_bundle=bundle_experts.get,
        story_rules=None if args.story_rules is None else args.story_rules == "on",
        loop_cut=None if args.loop_cut is None else args.loop_cut == "on",
        table_repair=None if args.table_repair is None else args.table_repair == "on",
    )
    sweeper = RetentionSweeper(
        store=artifact_store,
        repository=JobStoreRetentionRepository(
            jobs=jobs, store=artifact_store, work_root=args.work_root
        ),
        policy=policy,
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        while True:
            sweeper.sweep(now=time.time())
            # A worker that loses sandbox readiness must not claim a job. The
            # invocation gate provides a second check for changes after this
            # probe and before PDF execution.
            if sandbox.readiness()["ready"] is not True:
                publish_readiness(time.time())
                time.sleep(args.idle_seconds)
                continue
            if command_executor is not None:
                # design §4.2: model commands run before the job claim so a
                # queued switch takes effect for the *next* job, not the one
                # already in flight.
                command_executor.run_once()
                model_provider.release_failed_switch()
            if model_provider is not None and not model_provider.is_loaded:
                publish_readiness(time.time())
                time.sleep(args.idle_seconds)
                continue
            claimed = worker.run_once()
            if model_provider is not None:  # a job can switch the model too
                model_provider.release_failed_switch()
            if claimed:
                _log_gpu_memory()
            else:
                time.sleep(args.idle_seconds)
    except KeyboardInterrupt:
        return 0
    except BaseWeightsUnusable:
        LOGGER.error("worker_base_weights_unusable")
        return _EXIT_BASE_WEIGHTS_UNUSABLE


@dataclass(frozen=True, slots=True)
class SelectedVariant:
    """A `--models-config` variant resolved to a local bundle directory."""

    variant_id: str
    precision: str
    kv_cache: str
    manifest_sha256: str | None
    #: (T22, design §17.5) the `InferenceEngine` id this variant names in the
    #: models config, default "native" -- carried through so
    #: `_SwitchingModelProvider` can refuse a switch fail-closed instead of
    #: silently loading the wrong engine.
    engine: EngineId = "native"


def _resolve_model_bundle_dir(
    args: argparse.Namespace, *, variant_id: str | None = None
) -> tuple[Path, SelectedVariant | None]:
    """`--model-bundle` keeps today's behaviour unchanged. `--models-config`
    resolves ONE variant (`variant_id`, else `--variant`, else the config's
    `default_variant`) to a bundle directory and returns it alongside the
    variant identity `_resolve_quantization` and the manifest sha256 pin
    need.

    (design §4.2 "Sieť", T32) an `hf` source variant must already be
    downloaded locally -- this function never calls `snapshot_download`
    itself. A not-yet-downloaded `hf` variant is refused fail-closed; only a
    `download`/`load` model command through `ModelCommandExecutor` may fetch
    one (the `--variant auto` startup path in `main()` does exactly that
    before the first call here)."""
    if args.models_config is None:
        return args.model_bundle, None
    config = load_models_config(args.models_config)
    resolved_variant_id = variant_id or args.variant or config["default_variant"]
    variants = {variant["variant_id"]: variant for variant in config["variants"]}
    if resolved_variant_id not in variants:
        raise ValueError(
            f"models config {args.models_config} names no variant {resolved_variant_id!r}"
        )
    variant = variants[resolved_variant_id]
    if not is_published(variant):
        raise ModelsConfigInvalid(
            f"models config variant {resolved_variant_id!r} is not published "
            f"(availability {variant['availability']!r}); it has nothing to load"
        )
    if "bundle" in variant:
        bundle_dir = Path(variant["bundle"])
        manifest_sha256_pin = None
    else:
        source = variant["source"]
        downloaded, _size = is_variant_downloaded(variant, cache_dir=args.hf_cache_dir)
        if not downloaded:
            raise ModelsConfigInvalid(
                f"models config variant {resolved_variant_id!r} source is not downloaded "
                "locally; a 'load' model command must download it first"
            )
        bundle_dir = _hf_cached_snapshot_dir(source, cache_dir=args.hf_cache_dir)
        manifest_sha256_pin = source["bundle_manifest_sha256"]
    return bundle_dir, SelectedVariant(
        variant_id=resolved_variant_id,
        precision=variant["precision"],
        kv_cache=variant["kv_cache"],
        manifest_sha256=manifest_sha256_pin,
        engine=variant["engine"],
    )


def _hf_cached_snapshot_dir(source: Mapping[str, Any], *, cache_dir: Path | None) -> Path:
    """Resolve an already-downloaded `hf` source variant to its local cache
    snapshot directory -- reads the same `scan_cache_dir` view
    `is_variant_downloaded` already checked and never calls
    `snapshot_download` (design §4.2 "Sieť")."""
    from huggingface_hub import scan_cache_dir

    info = scan_cache_dir(cache_dir)
    for repo in info.repos:
        if repo.repo_id != source["repo_id"]:
            continue
        for revision in repo.revisions:
            if revision.commit_hash == source["revision"]:
                snapshot_dir = revision.snapshot_path
                return snapshot_dir / source["subfolder"] if "subfolder" in source else snapshot_dir
    raise ModelsConfigInvalid(
        f"hf source {source['repo_id']!r}@{source['revision']!r} vanished from the local "
        "cache between the download check and the snapshot lookup"
    )


@dataclass(frozen=True, slots=True)
class LoadedVariant:
    """One resolved, verified, loaded model, ready to hand to the worker."""

    model: DiagnosticModelRuntime
    docx_capable: bool
    identities: dict
    selected_variant: SelectedVariant | None


def bind_bundle_loop_guard_caps(model_bundle_dir: Path) -> None:
    """Decode with the loop guard v2 caps the bundle carries. `verify_bundle`
    has already checked that file against the manifest's pinned sha256; the
    runtime otherwise reads the caps file of the code tree, which is only
    right for a bundle whose caps happen to equal that file."""
    from unflatten.model import loop_guard_v2_caps

    caps_path = model_bundle_dir / CAPS_FILENAME
    if not caps_path.is_file():
        raise FileNotFoundError(f"model bundle has no {CAPS_FILENAME}: {caps_path}")
    loop_guard_v2_caps.CAPS_PATH = caps_path


def bind_bundle_backbone(
    model_bundle_dir: Path, identities: Mapping[str, Any], *, model_id: str, revision: str
) -> None:
    """DEC-050 §3: a bundle that carries `backbone/` is self-contained. The
    loaders resolve the base model as `model_id@revision` from the HF hub
    cache, so give them a cache view whose snapshot IS the bundle's
    `backbone/` (files already verified by `verify_bundle`). A bundle
    without a carried backbone keeps using the HF cache as before."""
    import tempfile

    import huggingface_hub.constants as hf_constants

    if identities.get("backbone") is None:
        return
    backbone_dir = model_bundle_dir / BACKBONE_DIRNAME
    if not backbone_dir.is_dir():
        raise FileNotFoundError(
            f"model bundle has no {BACKBONE_DIRNAME}/ directory: {backbone_dir}"
        )
    cache_root = Path(tempfile.mkdtemp(prefix="unflatten-bundle-hf-"))
    model_dirname = f"models--{model_id.replace('/', '--')}"
    # The view replaces the cache for the whole process, so keep its other models reachable: the
    # layout expert of a compressor bundle builds its network from a base model in that cache.
    for cached in Path(hf_constants.HF_HUB_CACHE).glob("models--*"):
        if cached.name != model_dirname:
            (cache_root / cached.name).symlink_to(cached.resolve(), target_is_directory=True)
    snapshot = cache_root / model_dirname / "snapshots" / revision
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(backbone_dir.resolve(), target_is_directory=True)
    hf_constants.HF_HUB_CACHE = str(cache_root)


class _DeepStackRefused(ModelBundleInvalid, ConfigurationRefused):
    """The DeepStack switch contradicts the bundle."""


def require_bundle_deepstack_matches(identities: Mapping[str, Any], *, deepstack: bool) -> None:
    """DEC-056 point 2, before any weight is loaded: the bundle's
    `identities.visual_feature_tap` (absent == `pooler_output`, every v15b
    bundle) must match the worker's `--deepstack`. `load_candidate_runtime`
    re-checks the checkpoint's own stamped tap after this."""
    tap = visual_feature_tap_from_identities(identities)
    if deepstack != (tap != "pooler_output"):
        raise _DeepStackRefused(
            f"bundle visual_feature_tap {tap!r} but the worker runs with "
            f"--deepstack={deepstack} (--deepstack / UNFLATTEN_DEEPSTACK) -- a bundle trained "
            "without DeepStack never runs with it, and one trained with it never without"
        )


def _refuse_expert_flags_for_bundle(
    args: argparse.Namespace, compressor: tuple[Path, Mapping[str, Any]] | None
) -> None:
    """Owner 21. 12. (DECIDED): the layout expert of a compressor bundle comes from the bundle.
    PROPOSED (agent's choice, owner not asked): `--layout-expert-weights` is refused next to a
    compressor bundle, whichever file it names -- one rule, so there is never a second expert to
    choose between. Variant: accept the flag when the file is the bundle's own expert (same sha256).
    Consequence: one `--models-config` worker cannot hold a plain variant with the DEC-097 merge
    (flag + reader) AND a compressor variant; a switch to the compressor variant is refused.
    It needs no table reader. A bundle WITHOUT a compressor keeps today's rule: the flag needs the
    table reader. Raised before any weight is loaded."""
    expert_weights = getattr(args, "layout_expert_weights", None)
    reader_weights = getattr(args, "table_reader_weights", None)
    if compressor is None:
        if expert_weights is not None and reader_weights is None:
            raise ConfigurationRefused("--layout-expert-weights needs --table-reader-weights")
        return
    block = compressor[1]
    if block["layout_checkpoint_sha256"] != layout_expert.EXPECTED_WEIGHTS_SHA256:
        raise ModelBundleInvalid(
            "bundle visual compressor names a layout checkpoint other than the pinned expert"
        )
    if expert_weights is not None:
        raise ConfigurationRefused(
            "--layout-expert-weights is not accepted with a bundle that carries a visual "
            "compressor: the bundle carries its own layout expert and that is the only source"
        )
    if reader_weights is not None and lem.POLICY_STATUS != "RATIFIED":
        raise ConfigurationRefused(
            "layout-expert-merge.v0 is PROPOSED; ratify before enabling in the service"
        )


def _load_variant(
    args: argparse.Namespace,
    policy,
    *,
    selected_variant: SelectedVariant | None,
) -> LoadedVariant:
    """Resolve (if `selected_variant` is None, from `--model-bundle` or
    `--models-config`'s default), verify, and load ONE variant. Shared by
    startup and `_SwitchingModelProvider` so a later switch runs exactly the
    same verification path as the first load -- never a shortcut."""
    if selected_variant is None:
        model_bundle_dir, selected_variant = _resolve_model_bundle_dir(args)
    else:
        model_bundle_dir, selected_variant = _resolve_model_bundle_dir(
            args, variant_id=selected_variant.variant_id
        )
    quantization = _resolve_quantization(args, selected_variant)
    # --model-bundle-sha256 pins the single --model-bundle; it must never be
    # applied to another variant's bundle (live 2026-09-27: switching fp8 -> int4
    # verified the int4 bundle against the fp8 pin and failed ModelBundleInvalid).
    if selected_variant is not None:
        expected_manifest_sha256 = selected_variant.manifest_sha256
    else:
        expected_manifest_sha256 = args.model_bundle_sha256
    manifest = verify_bundle(
        model_bundle_dir,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_precision_spec_hash=quantization.spec_hash,
    )
    identities = manifest["identities"]
    bundle_reader = table_reader_weights_path(model_bundle_dir, manifest)
    one_package = bundle_reader is not None
    # unset: a one-package bundle's own tap decides; any other bundle stays off, as before
    deepstack = args.deepstack
    if deepstack is None:
        tap = visual_feature_tap_from_identities(identities)
        deepstack = one_package and tap != "pooler_output"
    require_bundle_deepstack_matches(identities, deepstack=deepstack)
    compressor = visual_compressor_spec(model_bundle_dir, manifest)
    _refuse_expert_flags_for_bundle(args, compressor)
    _refuse_reader_flags_for_bundle(args, bundle_reader)
    _refuse_repair_flag_for_bundle(args, bundle_reader, compressor)
    drafter_weights = drafter_weights_path(model_bundle_dir, manifest)
    speculator, story_rules, reader_on, loop_cut, draft, repair = _bundle_defaults(
        args, one_package=one_package, drafter=drafter_weights is not None
    )
    if speculator == "ngram+dflash2" and drafter_weights is None:
        raise ConfigurationRefused(
            "--speculator ngram+dflash2 needs a bundle that carries a drafter, and this "
            "bundle carries no drafter; run with --speculator ngram"
        )
    _refuse_unratified_bundle_policies(
        story_rules=story_rules, reader_on=reader_on, loop_cut=loop_cut
    )
    bind_bundle_loop_guard_caps(model_bundle_dir)
    bind_bundle_backbone(
        model_bundle_dir,
        identities,
        model_id=args.model_id,
        revision=args.revision,
    )
    # Only an fp8 decoder can share its input quantization. An explicit
    # non-fp8 --precision was already refused in `main`; a non-fp8 variant
    # resolved here (models-config switch, auto) loads unshared instead --
    # a switch has already freed the resident model, so refusing would
    # leave the worker with none. The log line below records both values.
    fp8_shared_input_quant = (
        args.fp8_shared_input_quant is not False and quantization.decoder_precision == "fp8"
    )
    decode_block = _load_decode_policy_block(model_bundle_dir)
    decode_policy = DecodePolicy(
        loop_guard=decode_block["decode"].get("loop_guard"),
        max_steps=decode_block["decode"]["max_steps"],
        typed_decode=decode_block["decode"]["typed_decode"],
        region_decode=decode_block["decode"]["region_decode"],
        selection_policy_hash=decode_block["selection_policy_hash"],
        # W0-11: absent in every bundle written before this flag existed --
        # `.get` keeps loading them with today's byte-identical decode.
        prefill_chunk_tokens=decode_block["decode"].get("prefill_chunk_tokens"),
    )
    decode_policy = apply_loop_guard_override(
        decode_policy, getattr(args, "loop_guard", None), getattr(args, "loop_guard_v3_arm", None)
    )
    # DECIDED (owner): `--speculator ngram` is NOT refused together with a compressor bundle.
    # The 100-page DEC-096 gate with the compressor on FAILED (22. 12.); n-gram and the compressor
    # stay on together by the owner's exception (DEC-096 addendum A). Do not add a refusal here.
    _refuse_speculator_before_load(
        _load_speculator(speculator),
        kv_cache_mode=args.kv_cache_mode,
        prefill_chunk_tokens=decode_policy.prefill_chunk_tokens,
        loop_guard=decode_policy.loop_guard,
        by_default=args.speculator is None,
    )
    weights_path = checkpoint_path(model_bundle_dir)
    if selected_variant is not None and selected_variant.manifest_sha256 is not None:
        # Verified HF snapshots use links into the immutable blob cache. Resolve
        # only this pinned source; the runtime still O_NOFOLLOW-opens the regular
        # blob and checks its raw SHA-256 before deserializing any weights.
        weights_path = weights_path.resolve(strict=True)
    candidate = load_candidate_runtime(
        checkpoint_path=weights_path,
        component_lock_path=model_bundle_dir / COMPONENT_LOCK_FILENAME,
        allowlist_path=model_bundle_dir / ALLOWLIST_FILENAME,
        tokenizer_artifact_set_hash=identities["tokenizer_artifact_set_hash"],
        pin=RuntimeIdentityPin(
            model_id=args.model_id,
            revision=args.revision,
            attention_implementation=args.attention_implementation,
            checkpoint_sha256=identities["checkpoint_sha256"],
            component_lock_hash=identities["component_lock_hash"],
        ),
        device=args.device,
        decode_policy=decode_policy,
        caps_sha256_pin=identities["loop_guard_v2_caps_sha256"],
        decode_steps_hard_ceiling=policy["decode_steps_hard_ceiling"],
        quantization=quantization,
        kv_cache_mode=args.kv_cache_mode,
        speculator=_load_speculator(speculator),
        **({"deepstack": True} if deepstack else {}),
        fp8_shared_input_quant=fp8_shared_input_quant,
        # DEC-087 addendum K: a MoE bundle carries its trained sparse model.
        **(
            {"sparse_model_dir": sparse}
            if (sparse := sparse_model_dir(model_bundle_dir, manifest)) is not None
            else {}
        ),
        # DEC-095 addendum A: a bundle that names a compressor decodes through it (the same
        # argument `NativeEngine.load` passes; a bundle without one gets today's call).
        **({"visual_compressor": compressor} if compressor is not None else {}),
    )
    require_bundle_compressor_loaded(identities, candidate)
    if speculator == "ngram+dflash2":
        try:
            candidate = attach_bundle_drafter(candidate, drafter_weights, manifest=manifest)
        except (
            DflashDrafterStale,
            dflash2.RehearsalCheckpointRefused,
            dflash2.Dflash2CheckpointInvalid,
        ) as exc:
            raise ConfigurationRefused(
                f"the bundle's drafter does not fit this worker: {exc}; run with "
                "--speculator ngram"
            ) from exc
    model = DiagnosticModelRuntime(candidate)
    expert_weights = layout_expert_weights_path(model_bundle_dir, manifest)
    if expert_weights is not None:
        model.layout_expert_weights = expert_weights
    if reader_on:
        attach_bundle_table_reader(
            model, bundle_reader, device=args.device, **({"draft": True} if draft else {})
        )
    model.story_rules_default = one_package
    model.loop_cut_default = one_package
    model.table_repair_default = repair
    model.speculator_locked = args.speculator is not None
    docx_capable = diagnostic_docx_capability(model)
    compressor_identity = getattr(candidate, "visual_compressor_identity", None)
    drafter = getattr(candidate, "drafter", None)
    LOGGER.info(
        "worker_model_bundle_loaded bundle=%s manifest_sha256=%s diagnostic_docx_ready=%s "
        "variant=%s kv_cache_mode=%s kv_cache_effective=%s speculator=%s "
        "fp8_shared_input_quant=%s fp8_shared_input_quant_requested=%s table_reader=%s "
        "story_rules_default=%s loop_cut_default=%s table_reader_draft=%s table_repair=%s "
        "drafter=%s visual_compressor=%s",
        model_bundle_dir,
        manifest_sha256(model_bundle_dir),
        docx_capable,
        selected_variant.variant_id if selected_variant is not None else None,
        args.kv_cache_mode,
        candidate.kv_cache_effective(),
        candidate.speculator,
        fp8_shared_input_quant,
        args.fp8_shared_input_quant is True,
        "shared" if reader_on else "off" if one_package else "none",
        one_package,
        one_package,
        # an explicit `on` without a reader was refused above
        "on" if draft or args.table_reader_draft == "on" else "off",
        "on" if repair or args.table_repair == "on" else "off",
        drafter.weights_sha256.removeprefix("sha256:")[:12] if drafter is not None else "none",
        compressor_identity.weights_sha256[:12] if compressor_identity is not None else "none",
    )
    return LoadedVariant(
        model=model,
        docx_capable=docx_capable,
        identities=identities,
        selected_variant=selected_variant,
    )


def _measure_own_device_facts(device: str) -> dict[str, Any] | None:
    """This process's own measured VRAM/compute capability, `None` without a
    CUDA device. `--variant auto` resolves against this (design §4.2
    "Štartovací auto-load": "vlastné merania") rather than
    `jobs.model_state()`, which is unpublished before any worker has ever
    run."""
    import torch

    if not torch.cuda.is_available():
        return None
    free_bytes, total_bytes = cuda_memory_info(device)
    capability = torch.cuda.get_device_capability(device)
    return {
        "free_vram_mib": free_bytes / (1024 * 1024),
        "total_vram_mib": total_bytes / (1024 * 1024),
        "compute_capability": capability,
    }


def _resolve_auto_variant(
    args: argparse.Namespace,
    config: Mapping[str, Any],
    engine_registry: EngineRegistry,
    jobs: JobStore,
) -> str | None:
    """`--variant auto` (design §4.2 + §17.5/§17.6 item A.6): resolve among
    variants whose engine is available on this worker's `--engines`, using
    this process's own measured device facts. `resolve_default_variant`'s
    signature takes one `config` and has no engine concept, so the
    unavailable-engine variants are filtered out of `config['variants']`
    before the call (plan note 6) rather than inside it. Returns `None` when
    nothing fits or there is no CUDA device to measure."""
    available = set(engine_registry.available())
    candidates = [variant for variant in config["variants"] if variant["engine"] in available]
    if not candidates:
        return None
    device_facts = _measure_own_device_facts(args.device)
    if device_facts is None:
        return None
    variant_id, _source = resolve_default_variant(
        {**config, "variants": candidates},
        user_default=jobs.get_setting("default_variant"),
        model_state=device_facts,
    )
    if variant_id is None:
        return None
    chosen = next(v for v in candidates if v["variant_id"] == variant_id)
    if variant_fit_reason(
        chosen["precision"], chosen["kv_cache"],
        free_vram_mib=device_facts["free_vram_mib"],
        compute_capability=device_facts["compute_capability"],
        measured_peak_mib=chosen.get("measured_peak_mib"),
    ) is not None:
        return None
    return variant_id


class _BootstrapModelProvider:
    """One-shot `ModelProvider` for the `--variant auto` startup `load`
    command (design §4.2 "Štartovací auto-load"): runs the real
    `_load_variant` verification chain exactly once, through
    `ModelCommandExecutor`, and remembers the result so `main()` can hand it
    straight to `DiagnosticWorker`/`_SwitchingModelProvider` instead of
    loading the model twice."""

    def __init__(self, args: argparse.Namespace, policy: Mapping[str, Any]) -> None:
        self._args = args
        self._policy = policy
        self.loaded: LoadedVariant | None = None

    def ensure_loaded(self, variant_id: str | None) -> DiagnosticModelRuntime:
        self.loaded = _load_variant(
            self._args,
            self._policy,
            selected_variant=SelectedVariant(
                variant_id=variant_id, precision="", kv_cache="", manifest_sha256=None
            ),
        )
        return self.loaded.model


def _free_gpu_memory() -> None:
    import gc

    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _blank_page_png() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")
    return buffer.getvalue()


class _BundleExperts:
    """The layout experts of compressor bundles, one `LayoutExpert` per weights file (owner
    21. 12.: the expert comes from the bundle). Shared by `main` (boot model), the worker (per job)
    and `_SwitchingModelProvider` (switch): a switch loads the new bundle's expert before it
    reports success and `release_all` drops every cached instance, so a plain variant does not
    keep ~314 MiB of detector on the GPU. Safe to release at a switch: it runs between jobs, and the
    worker holds its expert only for the length of a job."""

    def __init__(self, device: str) -> None:
        self._device = device
        self._experts: dict[Path, LayoutExpert] = {}

    def get(self, weights: Path) -> LayoutExpert:
        if weights not in self._experts:
            # `weights` comes from a verified bundle, so its sibling base directory does too.
            self._experts[weights] = LayoutExpert(
                weights, device=self._device, base_dir=layout_expert_base_dir_next_to(weights)
            )
        return self._experts[weights]

    def load(self, weights: Path) -> str:
        """Load the expert and run one detection on a blank page: an expert that loads but fails
        on every forward would silently turn every page into `all_protected`."""
        expert = self.get(weights)
        digest = expert.load()
        error = expert.detect_raw(_blank_page_png()).error
        if error is not None:  # the exception class name only
            raise RuntimeError(f"layout expert cannot run: {error}")
        return digest

    def release_all(self) -> None:
        self._experts.clear()
        _free_gpu_memory()


class _SwitchingModelProvider:
    """DEC-044 Dodatok D §1 fix (2026-09-27): the real live-switching
    `ModelProvider` for a `--models-config` worker. Assumes every variant in
    one models config shares the same `component_lock_hash` (same base
    checkpoint, only quantization differs) -- `DiagnosticWorker` pins that
    hash once at construction, so a config mixing architectures would need
    a design change here, not just a new variant entry.

    (T22 fold, design §17.5): tracks the resident model as a `(variant_id,
    engine)` pair via an `EngineRegistry`. Switching to a variant whose
    `engine` is not in the registry's `available()` set -- or names anything
    other than 'native', the only engine `_load_variant` loads -- is refused
    fail-closed rather than silently running the wrong engine."""

    def __init__(
        self,
        *,
        args: argparse.Namespace,
        policy,
        jobs: JobStore,
        readiness_writer,
        initial: LoadedVariant,
        engine_registry: EngineRegistry | None = None,
        bundle_experts: _BundleExperts | None = None,
    ) -> None:
        self._bundle_experts = bundle_experts
        self._switch_failed = False
        self._args = args
        self._policy = policy
        self._jobs = jobs
        self._readiness_writer = readiness_writer
        self._loaded: LoadedVariant | None = initial
        self._fallback_variant = (
            initial.selected_variant.variant_id if initial.selected_variant is not None else None
        )
        self._component_lock_hash = initial.identities["component_lock_hash"]
        self._engine_registry = engine_registry or EngineRegistry(
            factories={"native": NativeEngine}
        )
        self._resident: tuple[str | None, InferenceEngine] | None = self._wrap(initial)

    def _wrap(self, loaded: LoadedVariant) -> tuple[str | None, InferenceEngine]:
        variant = loaded.selected_variant
        variant_id = variant.variant_id if variant is not None else None
        engine_id: EngineId = variant.engine if variant is not None else "native"
        if engine_id not in self._engine_registry.available():
            raise ConfigurationRefused(
                f"variant {variant_id!r} names engine {engine_id!r}, which is not "
                "available on this worker (--engines)"
            )
        if engine_id != "native":
            raise ConfigurationRefused(
                f"variant {variant_id!r} names engine {engine_id!r}; only 'native' "
                "variant loading is implemented"
            )
        return (variant_id, NativeEngine.from_loaded(loaded.model))

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    def ensure_loaded(self, variant_id: str | None) -> DiagnosticModelRuntime:
        current_id = self._resident[0] if self._resident is not None else None
        if self._loaded is not None and (variant_id is None or variant_id == current_id):
            return self._loaded.model
        target = variant_id or self._fallback_variant
        if target is None:
            raise EngineUnavailable("no model variant selected")
        LOGGER.info("worker_model_switch_started from_variant=%s to_variant=%s", current_id, target)
        started = time.time()
        self._free_resident_model()
        self._switch_failed = True  # until the switch succeeds: see `release_failed_switch`
        loaded = _load_variant(
            self._args,
            self._policy,
            selected_variant=SelectedVariant(
                variant_id=target, precision="", kv_cache="", manifest_sha256=None
            ),
        )
        if loaded.identities["component_lock_hash"] != self._component_lock_hash:
            raise ConfigurationRefused(
                f"variant {target!r} has a different component_lock_hash than the worker "
                "was constructed with; a models config must name variants of one architecture"
            )
        expert_weights = getattr(loaded.model, "layout_expert_weights", None)
        if expert_weights is not None and self._bundle_experts is not None:
            # A compressor bundle decodes only with its expert: load it NOW so a broken expert
            # fails this switch (the command reports the error, readiness stays "not loaded")
            # instead of failing the first job. Nothing stays resident on a failure.
            try:
                self._bundle_experts.load(expert_weights)
            except RuntimeError:
                del loaded
                self._bundle_experts.release_all()
                raise
        resident = self._wrap(loaded)
        self._loaded = loaded
        self._resident = resident
        self._fallback_variant = target
        self._switch_failed = False
        self._publish_state()
        LOGGER.info(
            "worker_model_switch_finished from_variant=%s to_variant=%s seconds=%.1f",
            current_id,
            target,
            time.time() - started,
        )
        return loaded.model

    def release_failed_switch(self) -> None:
        """Free what a failed switch had already loaded. Only for after the switch's exception
        has been handled: until then its traceback still holds the model."""
        if self._switch_failed:
            self._switch_failed = False
            _free_gpu_memory()

    def _free_resident_model(self) -> None:
        resident = self._resident
        self._resident = None
        self._loaded = None
        if resident is not None:
            resident[1].unload()
        if self._bundle_experts is not None:
            self._bundle_experts.release_all()
        self._publish_state()

    def _publish_state(self) -> None:
        _publish_model_state(
            self._jobs,
            self._readiness_writer,
            self._args.device,
            self._loaded.selected_variant if self._loaded is not None else None,
            model=self._loaded.model if self._loaded is not None else None,
        )


def _publish_model_state(
    jobs: JobStore,
    readiness_writer,
    device: str,
    selected_variant: SelectedVariant | None,
    *,
    model: DiagnosticModelRuntime | None = None,
) -> None:
    """Publishes the resident `model`'s speed-up choices (`None`: nothing to choose), then
    best-effort device facts (design GET /v1/models): a process without a CUDA
    device (e.g. a CPU-only smoke test) publishes no device facts --
    `JobStore.model_state()` then correctly reports unknown rather than a
    fabricated zero."""
    import torch

    jobs.publish_speculator_state(readiness_writer, speculator_state(model), now=time.time())
    if not torch.cuda.is_available():
        return
    free_bytes, total_bytes = cuda_memory_info(device)
    capability = torch.cuda.get_device_capability(device)
    jobs.publish_model_state(
        readiness_writer,
        resident_variant=selected_variant.variant_id if selected_variant is not None else None,
        free_vram_mib=free_bytes / (1024 * 1024),
        total_vram_mib=total_bytes / (1024 * 1024),
        compute_capability=capability,
        now=time.time(),
    )


def _resolve_quantization(
    args: argparse.Namespace, selected_variant: SelectedVariant | None
) -> QuantizationSpec:
    """`--precision bf16/int8/fp8/int4` picks that spec directly (today's
    behaviour, byte-identical for the `bf16` default). `--precision auto`
    instead measures THIS process's real free VRAM and compute capability
    (`torch.cuda.mem_get_info`/`get_device_capability` on `args.device`) and
    resolves through `quantization.auto_policy` -- general across GPUs, not
    keyed on one card. `--kv-cache` is ignored under `auto` (the policy
    decides both halves together). A `--models-config` selected variant fixes
    the precision/kv_cache directly, ignoring `--precision`/`--kv-cache`."""
    if selected_variant is not None:
        return QuantizationSpec(
            decoder_precision=selected_variant.precision,
            kv_cache_dtype=selected_variant.kv_cache,
        )
    if args.precision != "auto":
        return QuantizationSpec(decoder_precision=args.precision, kv_cache_dtype=args.kv_cache)
    import torch

    free_bytes, total_bytes = cuda_memory_info(args.device)
    capability = torch.cuda.get_device_capability(args.device)
    spec = resolve_auto_quantization(
        free_vram_bytes=free_bytes,
        total_vram_bytes=total_bytes,
        compute_capability=capability,
        extra_reserve_mib=static_kv_reserve_mib(args.kv_cache_mode, load_auto_policy()),
    )
    LOGGER.info(
        "worker_auto_precision_resolved decoder_precision=%s kv_cache_dtype=%s "
        "free_vram_mib=%.1f total_vram_mib=%.1f compute_capability=%s",
        spec.decoder_precision,
        spec.kv_cache_dtype,
        free_bytes / (1024 * 1024),
        total_bytes / (1024 * 1024),
        capability,
    )
    return spec


def _load_decode_policy_block(bundle_dir: Path) -> dict:
    import json

    return json.loads((bundle_dir / DECODE_POLICY_FILENAME).read_text(encoding="utf-8"))


def _log_gpu_memory() -> None:
    """P6: `worker_gpu_memory max_allocated_mib=…` after each claimed job --
    the number the D16/D11 acceptance run closes VRAM OPEN against."""
    import torch

    if not torch.cuda.is_available():
        return
    max_allocated_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    LOGGER.info("worker_gpu_memory max_allocated_mib=%.1f", max_allocated_mib)


if __name__ == "__main__":
    raise SystemExit(main())
