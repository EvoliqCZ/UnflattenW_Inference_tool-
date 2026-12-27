from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from unflatten.model.composite_vocab import CompositeVocabulary


class ExportGuardUnsupported(NotImplementedError):
    """The bundle's loop guard has no stateless veto/observe replay here."""


def frozen_tables(model: Any) -> dict[str, torch.Tensor]:
    """The target's packed-vocabulary input embedding and post-bridge output
    projection (``structural | qwen | byte`` order, ``CompositeDecodeHead``) as
    fp32 CPU tensors. The Qwen LM head has no bias, so its rows get zeros."""
    head = model.composite_head

    def fp32(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().to("cpu", torch.float32)

    qwen_rows = head.qwen_lm_head_weight.shape[0]
    embedding = torch.cat([
        fp32(head.structural.embedding.weight),
        fp32(head.qwen_embedding_weight),
        fp32(head.byte_fallback.embedding.weight),
    ])
    weight = torch.cat([
        fp32(head.structural.output.weight),
        fp32(head.qwen_lm_head_weight),
        fp32(head.byte_fallback.output.weight),
    ])
    bias = torch.cat([
        fp32(head.structural.output.bias),
        torch.zeros(qwen_rows),
        fp32(head.byte_fallback.output.bias),
    ])
    if embedding.shape[0] != head.ranges.total_count or weight.shape != embedding.shape:
        raise ValueError(
            f"frozen tables {tuple(embedding.shape)}/{tuple(weight.shape)} do not match "
            f"the packed vocabulary ({head.ranges.total_count} rows)"
        )
    return {"embedding": embedding, "head_weight": weight, "head_bias": bias}


def frozen_tables_sha256(tables: Mapping[str, torch.Tensor]) -> str:
    """Identity of a set of tables: per name (sorted) the name, dtype, shape and
    the raw element bytes -- independent of how ``torch.save`` lays out a file."""
    digest = hashlib.sha256()
    for name in sorted(tables):
        tensor = tables[name].detach().to("cpu").contiguous()
        digest.update(f"{name}\0{tensor.dtype}\0{list(tensor.shape)}\0".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return f"sha256:{digest.hexdigest()}"


@dataclass(frozen=True, slots=True)
class GuardSpec:
    """The loop guard an export replays: identity for the binding, a per-page
    factory, and whether the grammar controller must be the R4 variant."""

    loop_guard: str | None
    v3_arm: str | None
    policy_sha256: str | None
    caps_sha256: str | None
    factory: Callable[[], Any] | None
    force_content: bool


def resolve_guard(decode_policy: Any, vocabulary: CompositeVocabulary) -> GuardSpec:
    """The guard a service decode under ``decode_policy`` runs (None, v2 or v3,
    built by the free-running decode's own builders); v1 refuses by name.

    v3 takes its arm from ``decode_policy.loop_guard_v3_arm`` (the policy's
    default arm when None) and its policy file through
    ``loop_guard_v3.load_loop_guard_v3_policy``."""
    name = decode_policy.loop_guard
    if name is None:
        return GuardSpec(None, None, None, None, None, False)
    from unflatten.model.loop_guard_v2_caps import load_loop_guard_v2_caps

    caps_sha256 = load_loop_guard_v2_caps().sha256
    if name == "v2":
        from unflatten.model.free_running_decode import LoopGuardV2

        caps = load_loop_guard_v2_caps()
        return GuardSpec(
            "v2", None, None, caps_sha256,
            lambda: LoopGuardV2(ranges=vocabulary.ranges, caps=caps), False,
        )
    if name == "v3":
        from unflatten.model.free_running_decode import _build_loop_guard_v3
        from unflatten.model.loop_guard_v3 import load_loop_guard_v3_policy, resolve_arm

        policy = load_loop_guard_v3_policy()
        arm = resolve_arm(policy, decode_policy.loop_guard_v3_arm)
        config = SimpleNamespace(loop_guard_v3_arm=arm.name)
        return GuardSpec(
            "v3", arm.name, policy.sha256, caps_sha256,
            lambda: _build_loop_guard_v3(config, vocabulary), arm.force_content,
        )
    raise ExportGuardUnsupported(
        f"loop guard {name!r} is not replayed by the export; the policy must be none, v2 or v3"
    )
