from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from unflatten.model.visual_compression.contracts import (
    BudgetReport,
    CompressedVisualMemory,
    OriginalTokenAlignment,
    VisualMemory,
    retention_map_to_alignment,
)


@dataclass(frozen=True)
class GridMergePlan:
    """`groups[g]` lists the original token indices merged into compressed
    token `g` (row-major over the merged grid; an odd edge replicates its
    last row/column so every group has the same size). `retention_map[n]` is
    the group original token `n` belongs to (RFC004-ERRATA-005 E5 semantics).
    `representative[g]` is the group's top-left original token, whose mRoPE
    position the compressed token inherits.

    A region plan (:func:`region_merge_plan`) also sets `singles` (protected
    original tokens that bypass the merge, ascending; `groups` then holds only
    the merged groups) and `order` (output slot -> row of
    `cat([merged, singles])`, so slots follow the anchors). Both `None` is the
    plain grid plan; `retention_map` and `representative` always describe the
    final output slots."""

    groups: Tensor
    retention_map: Tensor
    representative: Tensor
    out_hw: tuple[int, int]
    singles: Tensor | None = None
    order: Tensor | None = None


def grid_merge_plan(merged_h: int, merged_w: int, stride: tuple[int, int]) -> GridMergePlan:
    sh, sw = stride
    if sh < 1 or sw < 1 or merged_h < 1 or merged_w < 1:
        raise ValueError(f"invalid grid {merged_h}x{merged_w} or stride {stride}")
    out_h, out_w = math.ceil(merged_h / sh), math.ceil(merged_w / sw)
    rows = torch.arange(out_h).view(-1, 1, 1, 1) * sh + torch.arange(sh).view(1, 1, -1, 1)
    cols = torch.arange(out_w).view(1, -1, 1, 1) * sw + torch.arange(sw).view(1, 1, 1, -1)
    rows = rows.clamp(max=merged_h - 1).expand(out_h, out_w, sh, sw)
    cols = cols.clamp(max=merged_w - 1).expand(out_h, out_w, sh, sw)
    groups = (rows * merged_w + cols).reshape(out_h * out_w, sh * sw)
    r = torch.arange(merged_h).view(-1, 1)
    c = torch.arange(merged_w).view(1, -1)
    retention_map = ((r // sh) * out_w + (c // sw)).reshape(-1)
    return GridMergePlan(
        groups=groups,
        retention_map=retention_map,
        representative=groups[:, 0].clone(),
        out_hw=(out_h, out_w),
    )


def region_merge_plan(
    merged_h: int, merged_w: int, stride: tuple[int, int], protected: Tensor
) -> GridMergePlan:
    """Grid plan in which every group that touches a protected token is
    split into single tokens. Output slots follow the anchors (first member
    of a merged group, the token itself for a single) in ascending order, so
    the compressed sequence stays in raster order."""
    base = grid_merge_plan(merged_h, merged_w, stride)
    keep = protected.to(torch.bool).reshape(-1).cpu()
    if keep.shape[0] != merged_h * merged_w:
        raise ValueError(
            f"protected mask has {keep.shape[0]} entries for a {merged_h}x{merged_w} grid"
        )
    if not bool(keep.any()):
        return base
    hit = keep[base.groups].any(dim=1)
    groups = base.groups[~hit]
    singles = torch.unique(base.groups[hit].reshape(-1))
    anchors = torch.cat([groups[:, 0], singles])
    order = torch.argsort(anchors, stable=True)
    slot = torch.empty_like(order)
    slot[order] = torch.arange(order.numel())
    retention = torch.empty(merged_h * merged_w, dtype=torch.long)
    retention[groups.reshape(-1)] = slot[: groups.shape[0]].repeat_interleave(groups.shape[1])
    retention[singles] = slot[groups.shape[0] :]
    return GridMergePlan(
        groups=groups,
        retention_map=retention,
        representative=anchors[order],
        out_hw=(0, 0),
        singles=singles,
        order=order,
    )


class GridMergeCompressor(nn.Module):
    """Rehearsal `visual_compressor`: fixed stride grid merge with a learned
    merge function. `level_dims` adds one correction per DeepStack level, zero at
    init. Output identical to bypass at stride 1x1; plain group
    mean at init for any stride (zero-init scorer and residual)."""

    def __init__(
        self,
        d_model: int,
        *,
        stride: tuple[int, int],
        hidden: int = 1024,
        level_dims: Sequence[int] = (),
    ) -> None:
        super().__init__()
        if d_model <= 0 or hidden <= 0:
            raise ValueError(f"d_model and hidden must be positive, got {d_model}, {hidden}")
        self.d_model = d_model
        self.stride = (int(stride[0]), int(stride[1]))
        group = self.stride[0] * self.stride[1]
        self.score_norm = nn.LayerNorm(d_model)
        self.score = nn.Linear(d_model, 1)
        self.delta_norm = nn.LayerNorm(group * d_model)
        self.delta_in = nn.Linear(group * d_model, hidden)
        self.delta_out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            for linear in (self.score, self.delta_out):
                linear.weight.zero_()
                linear.bias.zero_()
        # One zero-initialised correction per DeepStack level; absent without
        # `level_dims`, so the state_dict keys stay today's ten.
        self.level_deltas = nn.ModuleList()
        for dim in level_dims:
            last = nn.Linear(hidden, dim)
            with torch.no_grad():
                last.weight.zero_()
                last.bias.zero_()
            self.level_deltas.append(
                nn.Sequential(
                    nn.LayerNorm(group * dim), nn.Linear(group * dim, hidden), nn.GELU(), last
                )
            )
        self._plans: dict[tuple[int, int], GridMergePlan] = {}

    @property
    def policy_version(self) -> str:
        return f"vc1-rehearsal-grid-merge-{self.stride[0]}x{self.stride[1]}"

    def plan(self, merged_hw: tuple[int, int], protected: Tensor | None = None) -> GridMergePlan:
        """The grid plan (cached), or, with a `protected` mask over the merged
        grid, a fresh region plan (not cached: it belongs to one page)."""
        if protected is not None:
            return region_merge_plan(*merged_hw, self.stride, protected)
        if merged_hw not in self._plans:
            self._plans[merged_hw] = grid_merge_plan(*merged_hw, self.stride)
        return self._plans[merged_hw]

    def merge(self, tokens: Tensor, plan: GridMergePlan) -> Tensor:
        """`tokens`: `(n_tokens, d_model)` -> `(n_groups, d_model)`, same dtype."""
        groups = plan.groups.to(tokens.device)
        grouped = tokens.float()[groups]  # (M, k, D)
        n_groups, k, d = grouped.shape
        if n_groups == 0:  # every token protected: nothing to merge
            return tokens.new_zeros((0, d))
        weights = torch.softmax(self.score(self.score_norm(grouped)).squeeze(-1), dim=-1)
        pooled = (weights.unsqueeze(-1) * grouped).sum(dim=1)
        delta = self.delta_out(
            F.gelu(self.delta_in(self.delta_norm(grouped.reshape(n_groups, k * d))))
        )
        return (pooled + delta).to(tokens.dtype)

    def group_weights(self, tokens: Tensor, plan: GridMergePlan) -> Tensor:
        """`(n_groups, k)` merge weights of the main visual tokens -- the same
        softmax `merge` applies (uniform at init)."""
        grouped = tokens.float()[plan.groups.to(tokens.device)]
        return torch.softmax(self.score(self.score_norm(grouped)).squeeze(-1), dim=-1)

    def merge_levels(
        self, levels: Sequence[Tensor], plan: GridMergePlan, weights: Tensor
    ) -> tuple[Tensor, ...]:
        """Each DeepStack level `(n_tokens, hidden)` -> `(n_groups, hidden)`
        with the SAME group plan and weights as the main tokens, so row `g`
        of every level describes the same page area as compressed token `g`.
        Without `level_dims` a level is a plain weighted mean of its group;
        with them, level `i` also gets `level_deltas[i]` of its flattened
        group (zero at init). Only merged groups are corrected."""
        if len(self.level_deltas) and len(levels) != len(self.level_deltas):
            raise ValueError(
                f"got {len(levels)} DeepStack levels, compressor has "
                f"{len(self.level_deltas)} level corrections"
            )
        merged = []
        for i, level in enumerate(levels):
            grouped = level.float()[plan.groups.to(level.device)]
            pooled = (weights.to(level.device).unsqueeze(-1) * grouped).sum(dim=1)
            if len(self.level_deltas):
                n_groups, k, d = grouped.shape
                pooled = pooled + self.level_deltas[i](grouped.reshape(n_groups, k * d))
            merged.append(pooled.to(level.dtype))
        return tuple(merged)

    def assemble(self, merged: Tensor, source: Tensor, plan: GridMergePlan) -> Tensor:
        """Output rows in anchor order: `merged` for a plain plan, else the
        merged rows and bit copies of `source[plan.singles]`."""
        if plan.order is None:
            return merged
        rows = torch.cat([merged, source[plan.singles.to(source.device)].to(merged.dtype)])
        return rows[plan.order.to(rows.device)]

    def compress(
        self,
        memory: VisualMemory,
        *,
        merged_hw: tuple[int, int],
        protected: Tensor | None = None,
        plan: GridMergePlan | None = None,
    ) -> CompressedVisualMemory:
        """`protected`: bool mask over the merged grid; its tokens stay single
        and bypass the merge. `plan` lets the caller pass the one plan object
        it built for this page (it must come from the same `protected`)."""
        batch, n_tokens, _ = memory.tokens.shape
        if batch != 1:
            raise ValueError(f"GridMergeCompressor supports batch == 1, got {batch}")
        if merged_hw[0] * merged_hw[1] != n_tokens:
            raise ValueError(f"merged grid {merged_hw} does not hold {n_tokens} visual tokens")
        if bool(memory.key_padding_mask.any()):
            raise ValueError("GridMergeCompressor expects an unpadded single page")
        if plan is None:
            plan = self.plan(merged_hw, protected)
        tokens = memory.tokens[0]
        coarse = self.assemble(self.merge(tokens, plan), tokens, plan).unsqueeze(0)
        n_groups = coarse.shape[1]
        risk_map = torch.zeros(1, n_tokens, dtype=torch.long)
        bypassed = 0
        if protected is not None:
            risk_map = protected.to(torch.long).reshape(1, n_tokens).cpu()
            bypassed = int(risk_map.sum())
        elif plan.singles is not None:  # a region plan without its mask: read the plan
            risk_map[0, plan.singles] = 1
            bypassed = int(plan.singles.numel())
        coarse_memory = VisualMemory(
            tokens=coarse,
            key_padding_mask=torch.zeros(1, n_groups, dtype=torch.bool, device=coarse.device),
            page_ordinals=memory.page_ordinals,
        )
        return CompressedVisualMemory(
            coarse_memory=coarse_memory,
            protected_detail=memory,
            risk_map=risk_map,
            retention_map=plan.retention_map,
            budget_report=BudgetReport(
                original_token_count=n_tokens,
                compressed_token_count=n_groups,
                bypassed_region_count=bypassed,
                policy_version=self.policy_version,
            ),
        )

    def expand_alignment(self, retention_map: Tensor) -> OriginalTokenAlignment:
        return retention_map_to_alignment(retention_map)




def merged_grid_hw(image_grid_thw: Tensor, n_tokens: int) -> tuple[int, int]:
    """Post-spatial-merge `(h, w)` of one image, same derivation as
    `vc0_run.crop_prepared_visual_prefix`."""
    grid_t, grid_h, grid_w = (int(v) for v in image_grid_thw[0].tolist())
    merge_area, remainder = divmod(grid_t * grid_h * grid_w, n_tokens)
    merge = math.isqrt(merge_area)
    if grid_t != 1 or remainder or merge * merge != merge_area or grid_h % merge or grid_w % merge:
        raise ValueError(
            f"visual tokens={n_tokens} and grid_thw={(grid_t, grid_h, grid_w)} do not form "
            "a single-frame rectangular spatial-merge grid"
        )
    return grid_h // merge, grid_w // merge


def remap_positions(
    full_positions: Tensor, *, representative: Tensor, n_visual: int, rope_deltas: Tensor
) -> tuple[Tensor, Tensor]:
    """Positions of the compressed composite range: each compressed visual
    token takes its representative's full-sequence mRoPE id, every later
    position keeps its own full-sequence id. The continuation delta grows by
    the number of removed tokens, so `encode_step`'s `rope_deltas +
    composite_len` lands exactly where the uncompressed sequence would."""
    rep = representative.to(full_positions.device)
    positions = torch.cat(
        [full_positions[:, :, :n_visual][:, :, rep], full_positions[:, :, n_visual:]], dim=-1
    )
    return positions, rope_deltas + (n_visual - rep.shape[0])


def compressed_merge_inputs(
    model: Any,
    compressor: GridMergeCompressor,
    batch: Any,
    *,
    sink: dict[str, Any] | None = None,
    protected: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, int, Tensor | None, int]:
    """Drop-in replacement for `QwenDenseCandidateModel._merge_inputs` with
    the compressor inserted after `visual_memory` (the §15 slot the model's
    own dormant `_apply_post_encoder_compressor` uses). Same 6-tuple.

    Positions come from ONE native `inject_visual` call over the ORIGINAL
    sequence and grid, then :func:`remap_positions`; the compressed visual
    block replaces the contiguous placeholder block at the front of the
    composite range (asserted, not assumed). `protected` (bool mask over the
    merged grid) keeps those tokens single; the plan is built once here and
    that one object feeds the compressor, the sink and the positions."""
    from unflatten.model.candidate_model import _native_id_view
    from unflatten.model.visual_compression.contracts import VisualMemory as ContractMemory

    if batch.visual_features.shape[0] != 1:
        raise ValueError("compressed_merge_inputs supports a single page (batch == 1)")
    memory_batch = model.visual_memory(
        batch.visual_features, valid_lengths=batch.visual_valid_lengths
    )
    tokens = memory_batch.memory
    n_visual = tokens.shape[1]
    ids = batch.composite_input_ids
    placeholder = ids[0, 0]
    if not bool((ids[:, :n_visual] == placeholder).all()) or bool(
        (ids[:, n_visual:] == placeholder).any()
    ):
        raise ValueError("visual placeholders must be one contiguous block at the front")
    merged_hw = merged_grid_hw(batch.image_grid_thw, n_visual)
    plan = compressor.plan(merged_hw, protected)
    compressed = compressor.compress(
        ContractMemory(
            tokens=tokens,
            key_padding_mask=memory_batch.key_padding_mask,
            page_ordinals=torch.zeros(1, dtype=torch.long, device=tokens.device),
        ),
        merged_hw=merged_hw,
        protected=protected,
        plan=plan,
    )
    coarse = compressed.coarse_memory.tokens
    n_kept = coarse.shape[1]
    if sink is not None:
        sink["retention_map"] = compressed.retention_map
        sink["budget_report"] = compressed.budget_report
        sink["plan"] = plan
        sink["group_weights"] = compressor.group_weights(tokens[0], plan)
    context = model.document_context_encoder(
        coarse, key_padding_mask=compressed.coarse_memory.key_padding_mask
    )
    full_embeds = model.composite_head.embed_packed(ids)
    injected = model._inject_visual(
        inputs_embeds=full_embeds,
        visual_embeds=tokens[~memory_batch.key_padding_mask],
        native_id_sequence=_native_id_view(ids, model.ranges),
        image_grid_thw=batch.image_grid_thw,
        attention_mask=batch.composite_attention_mask,
    )
    composite_embeds = torch.cat(
        [coarse.to(injected.inputs_embeds.dtype), injected.inputs_embeds[:, n_visual:]], dim=1
    )
    mask = batch.composite_attention_mask
    composite_mask = torch.cat([mask[:, :1].expand(-1, n_kept), mask[:, n_visual:]], dim=1)

    context_len = context.shape[1]
    merged_embeds = torch.cat([context, composite_embeds], dim=1)
    merged_mask = torch.cat(
        [torch.ones(context.shape[:2], dtype=mask.dtype, device=context.device), composite_mask],
        dim=1,
    )
    position_ids = None
    rope_deltas = None
    if injected.position_ids is not None:
        composite_positions, rope_deltas = remap_positions(
            injected.position_ids,
            representative=plan.representative,
            n_visual=n_visual,
            rope_deltas=injected.rope_deltas,
        )
        context_positions = (
            torch.arange(context_len, device=merged_embeds.device).view(1, 1, -1).expand(3, 1, -1)
        )
        position_ids = torch.cat([context_positions, composite_positions + context_len], dim=-1)
    return merged_embeds, merged_mask, position_ids, context_len, rope_deltas, n_kept


def compressed_deepstack_kwargs(
    model: Any, compressor: GridMergeCompressor, batch: Any, context_len: int, sink: dict[str, Any]
) -> dict[str, Any]:
    """`_deepstack_decode_kwargs` for the COMPRESSED sequence: the model's
    own checks and levels first (the class method, so both mismatches are
    still refused), then each level merged to `n_kept` rows and the mask cut
    to `n_kept` visual positions. `{}` for a model without DeepStack.
    `sink` must come from the `compressed_merge_inputs` call for this page."""
    full = type(model)._deepstack_decode_kwargs(model, batch, context_len)
    if not full:
        return {}
    plan = sink.get("plan")
    weights = sink.get("group_weights")
    n_visual = batch.visual_features.shape[1]
    if plan is None or weights is None or plan.retention_map.shape[0] != n_visual:
        raise ValueError(
            f"no merge plan for this page ({n_visual} visual tokens): "
            "compressed_merge_inputs must run first with the same sink"
        )
    n_kept = plan.representative.shape[0]
    mask = full["visual_pos_masks"]
    return {
        "visual_pos_masks": torch.cat(
            [mask[:, : context_len + n_kept], mask[:, context_len + n_visual :]], dim=1
        ),
        "deepstack_visual_embeds": tuple(
            compressor.assemble(merged_level, full_level, plan)
            for merged_level, full_level in zip(
                compressor.merge_levels(full["deepstack_visual_embeds"], plan, weights),
                full["deepstack_visual_embeds"],
                strict=True,
            )
        ),
    }


@contextlib.contextmanager
def compressed_decoding(
    model: Any, compressor: GridMergeCompressor, *, protected: Tensor | None = None
) -> Iterator[dict[str, Any]]:
    """Route every prefix build of `model` through the compressor for the
    duration: `_merge_inputs` is replaced, and the region-decode visual
    hidden state is expanded back to the ORIGINAL token count through
    `retention_map` (E5 `expand_alignment`), because `decode_regions` reads
    it against the original `image_grid_thw`. On a DeepStack model
    `_deepstack_decode_kwargs` is replaced too, so the mask and every level
    follow the merged sequence. Instance attributes only; on exit each one
    is restored to what was there before (an existing instance attribute,
    such as a bench timer) or removed. `protected` is the bool mask over the
    merged grid of the page(s) decoded inside the block; a mask of another
    size raises `ValueError` when the prefix is built."""
    sink: dict[str, Any] = {}
    patched = ("_merge_inputs", "encode_prefix_with_visual_hidden", "_deepstack_decode_kwargs")
    saved = {name: vars(model)[name] for name in patched if name in vars(model)}
    original_prefix = model.encode_prefix_with_visual_hidden

    def merge_inputs(batch: Any) -> Any:
        return compressed_merge_inputs(model, compressor, batch, sink=sink, protected=protected)

    def prefix_with_visual_hidden(batch: Any, **kwargs: Any) -> Any:
        state, last_hidden, visual_hidden = original_prefix(batch, **kwargs)
        index = sink["retention_map"].to(visual_hidden.device)
        return state, last_hidden, visual_hidden[:, index]

    def deepstack_decode_kwargs(batch: Any, context_len: int) -> dict[str, Any]:
        return compressed_deepstack_kwargs(model, compressor, batch, context_len, sink)

    model._merge_inputs = merge_inputs
    model.encode_prefix_with_visual_hidden = prefix_with_visual_hidden
    model._deepstack_decode_kwargs = deepstack_decode_kwargs
    try:
        yield sink
    finally:
        for name in patched:
            if name in saved:
                setattr(model, name, saved[name])
            else:
                delattr(model, name)
