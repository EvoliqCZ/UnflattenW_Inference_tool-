"""`DflashConfig(variant="dflash2")`: the DFlash 2 drafter backbone (dormant, DEC-047).

Algorithm after DFlash 2 as published in SpecForge (`DFlash2DraftModel`,
`DFlashGroupedConv`; github.com/inclusionAI/ubtree @ ac8e77187d63d4996e2994f2eaec4ba6acedf00a,
MIT, Copyright (c) 2026 The DeepSpec Authors). Only the described formulas are used; no code
was copied or run. ``dspark_v2.py`` is untouched and stays the LiquidAI DSpark variant.

**One layout for training and decoding (plan D2).** Every sequence is
``[prefix window (W, right-aligned, left-padded), context (1), block (B)]``:

- the context row is ``RMSNorm(W_c [tap_1; ...; tap_m])`` (as in ``dspark_v2``),
- block rows all start as ``mask_embedding`` (slot 0 is the anchor slot),
- attention is causal; a padded prefix position is nobody's key except its own (its diagonal
  is always allowed, otherwise a row that sees no key gives ``NaN`` in SDPA and the ``NaN``
  reaches the gradient through ``0 * NaN``),
- in every layer the in-block convolution wraps each sublayer (attention and MLP) and acts on
  the block rows only; prefix and context rows never pass through it.

The class also carries the frozen target tables: the output head reads the unary logits and the
selector reads the frozen input embedding. For decoding, :func:`share_target_tables` replaces the
drafter's own two copies by reads of the main model's composite head.

**Selector (plan D3, F2/F4).** For every drafted block position the top-k tokens of the unary
logits are reranked by ``score[c] = unary[c] + sum_r (W_h h)_r * P[p]_r * S[c]_r`` where ``p`` is
the predecessor token (the anchor at position 1, the token chosen one position earlier after
that), and ``P[tok] = MLP_pred(E[tok])``, ``S[tok] = MLP_succ(E[tok])`` over the frozen input
embedding ``E``. ``S`` starts at exactly zero, so a fresh selector returns the unary logits. The
form is the bigram selector of UBTree (``ubtree_bigram_selector_state`` maps it tensor by tensor,
verified against the formula only, never by loading it into SpecForge).

**A predecessor id below zero means "label unavailable"** (``LABEL_UNAVAILABLE = -1``). It is
clamped to zero for the lookup and the correction of that position is then masked to exactly
zero, so such a position contributes nothing (never row 0 of the table, never row -1).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import torch
from torch import nn

from unflatten.model import weights_file
from unflatten.model.hashing import domain_hash
from unflatten.model.speculative.dflash import (
    DflashConfig,
    DflashDrafterStale,
    assert_drafter_compatible,
    dflash_config_payload,
)
from unflatten.model.speculative.dspark_v2 import RMSNorm, _SwiGLU

if TYPE_CHECKING:
    from unflatten.model.composite_head import CompositeDecodeHead
    from unflatten.model.speculative.drafter import DecoderSnapshot
    from unflatten.model.speculative.drafter_target import TargetIdentity

logger = logging.getLogger(__name__)

#: Qwen rows the shared readout casts to fp32 at once.
READOUT_CHUNK_ROWS: Final = 8192


class InBlockConv(nn.Module):
    """Grouped dynamic depthwise convolution inside one draft block.

    Algorithm after DFlash 2 (SpecForge `DFlashGroupedConv`, MIT,
    github.com/inclusionAI/ubtree@ac8e7718). Slot j mixes with slots j-1..j-(taps-1) of the
    SAME block; slots before the block start count as zero. A fresh module is the identity.
    """

    def __init__(self, d_model: int, block_size: int, taps: int, group_size: int) -> None:
        super().__init__()
        if not 1 <= taps <= block_size:
            raise ValueError(
                f"conv_kernel_size must be in [1, block_size={block_size}], got {taps}"
            )
        if group_size < 1 or d_model % group_size:
            raise ValueError(f"conv_group_size={group_size} must divide d_model={d_model}")
        self.taps, self.group_size, self.num_groups = taps, group_size, d_model // group_size
        base = torch.zeros(2, taps, d_model)  # [input/output side, tap, channel]
        base[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(d_model, 2 * taps * self.num_groups, bias=False)
        nn.init.zeros_(self.kernel_projection.weight)

    def _convolve(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        n, block, d = x.shape
        grouped = x.reshape(n, block, self.num_groups, self.group_size)
        kernel = self.base_kernel[side].view(1, 1, self.taps, self.num_groups, self.group_size)
        kernel = kernel + delta.unsqueeze(-1)  # delta: (n, block, taps, groups)
        out = kernel[:, :, 0] * grouped
        for tap in range(1, self.taps):
            shifted = nn.functional.pad(grouped[:, : block - tap], (0, 0, 0, 0, tap, 0))
            out = out + kernel[:, :, tap] * shifted
        return out.reshape(n, block, d)

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = self.kernel_projection(x).view(*x.shape[:-1], 2, self.taps, self.num_groups)
        return self._convolve(x, coeff[..., 0, :, :], 0), coeff[..., 1, :, :]

    def finish(self, y: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self._convolve(y, delta, 1)


class _MaskedGQAAttention(nn.Module):
    """Grouped-query self-attention with a per-row boolean mask (True = may attend).

    Same parameter names as ``dspark_v2._GQAAttention``, which cannot take a per-row mask."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, *, allowed: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        groups = self.n_heads // self.n_kv_heads

        def split(t: torch.Tensor, heads: int) -> torch.Tensor:
            return t.view(batch, seq, heads, self.head_dim).transpose(1, 2)

        q = split(self.q_proj(x), self.n_heads)
        k = split(self.k_proj(x), self.n_kv_heads).repeat_interleave(groups, dim=1)
        v = split(self.v_proj(x), self.n_kv_heads).repeat_interleave(groups, dim=1)
        out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        out = out.transpose(1, 2).reshape(batch, seq, self.n_heads * self.head_dim)
        return self.o_proj(out)


class _DFlash2Layer(nn.Module):
    """Pre-norm layer: conv -> attention -> conv -> residual, then the same around the FFN.

    The convolutions act on the block rows (the last ``block_size`` rows) only."""

    def __init__(self, config: DflashConfig) -> None:
        super().__init__()
        d = config.d_model
        self.block_size = config.block_size
        self.attn_norm = RMSNorm(d)
        self.attn = _MaskedGQAAttention(
            d, config.dspark_v2_n_heads, config.dspark_v2_n_kv_heads, config.dspark_v2_head_dim
        )
        self.ffn_norm = RMSNorm(d)
        self.ffn = _SwiGLU(d, config.dspark_v2_ffn_intermediate)
        self.attention_conv = InBlockConv(
            d, config.block_size, config.dflash2_conv_kernel_size, config.dflash2_conv_group_size
        )
        self.mlp_conv = InBlockConv(
            d, config.block_size, config.dflash2_conv_kernel_size, config.dflash2_conv_group_size
        )

    def forward(self, x: torch.Tensor, *, allowed: torch.Tensor) -> torch.Tensor:
        start = x.shape[1] - self.block_size
        h = self.attn_norm(x)
        conv_in, delta = self.attention_conv.prepare(h[:, start:])
        a = self.attn(torch.cat([h[:, :start], conv_in], dim=1), allowed=allowed)
        a = torch.cat([a[:, :start], self.attention_conv.finish(a[:, start:], delta)], dim=1)
        x = x + a
        h = self.ffn_norm(x)
        conv_in, delta = self.mlp_conv.prepare(h[:, start:])
        f = self.ffn(torch.cat([h[:, :start], conv_in], dim=1))
        f = torch.cat([f[:, :start], self.mlp_conv.finish(f[:, start:], delta)], dim=1)
        return x + f


def pack_prefix_windows(
    prefixes: Sequence[Sequence[int]], window: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-aligned (left-padded) windows of the last ``window`` tokens of each prefix.

    Returns ``(windows (N, window) long, lengths (N,) long)``; pad ids are 0."""
    windows = torch.zeros(len(prefixes), window, dtype=torch.long)
    lengths = torch.zeros(len(prefixes), dtype=torch.long)
    for row, prefix in enumerate(prefixes):
        tail = list(prefix)[-window:]
        lengths[row] = len(tail)
        if tail:
            windows[row, window - len(tail) :] = torch.tensor(tail, dtype=torch.long)
    return windows, lengths


class TokenFactorMLP(nn.Module):
    """``output_projection(silu(input_projection(x)))``, no biases (UBTree token factor)."""

    def __init__(self, embedding_dim: int, width: int, rank: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(embedding_dim, width, bias=False)
        self.output_projection = nn.Linear(width, rank, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_projection(nn.functional.silu(self.input_projection(x)))


class TiedTokenFactorizer(nn.Module):
    """Predecessor and successor factors of a token, both ``MLP(E[token])``.

    The successor output projection starts at zero so a fresh selector adds nothing."""

    def __init__(self, embedding_dim: int, width: int, rank: int) -> None:
        super().__init__()
        self.predecessor_mlp = TokenFactorMLP(embedding_dim, width, rank)
        self.successor_mlp = TokenFactorMLP(embedding_dim, width, rank)
        nn.init.zeros_(self.successor_mlp.output_projection.weight)

    @torch.no_grad()
    def materialize(
        self, embedding_weight: torch.Tensor, chunk_rows: int = 4096
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(P, S)``, each ``(vocab, rank)``, for the whole vocabulary in chunks of
        ``chunk_rows`` (decoding, export). Training reads only the rows of the tokens it uses."""
        dtype = self.predecessor_mlp.input_projection.weight.dtype
        predecessor, successor = [], []
        for start in range(0, embedding_weight.shape[0], chunk_rows):
            rows = embedding_weight[start : start + chunk_rows].to(dtype)
            predecessor.append(self.predecessor_mlp(rows))
            successor.append(self.successor_mlp(rows))
        return torch.cat(predecessor), torch.cat(successor)


class TopKPathSelector(nn.Module):
    """Reranks the top-k candidates of a block position given the predecessor token."""

    def __init__(self, d_model: int, embedding_dim: int, rank: int, width: int) -> None:
        super().__init__()
        self.hidden_projection = nn.Linear(d_model, rank, bias=False)
        self.tied_token_factorizer = TiedTokenFactorizer(embedding_dim, width, rank)

    def scores(
        self,
        *,
        hidden: torch.Tensor,
        unary: torch.Tensor,
        candidate_ids: torch.Tensor,
        predecessor_ids: torch.Tensor,
        embedding_weight: torch.Tensor,
    ) -> torch.Tensor:
        """``hidden (..., d)``, ``unary (..., K)``, ``candidate_ids (..., K)``,
        ``predecessor_ids (...)`` -> ``(..., K)``. A predecessor id < 0 leaves ``unary`` as is.
        The output dtype follows ``unary``."""
        factorizer = self.tied_token_factorizer
        dtype = self.hidden_projection.weight.dtype
        valid = predecessor_ids >= 0
        predecessor_rows = embedding_weight[predecessor_ids.clamp(min=0)].to(dtype)
        candidate_rows = embedding_weight[candidate_ids].to(dtype)
        gate = self.hidden_projection(hidden.to(dtype)) * factorizer.predecessor_mlp(
            predecessor_rows
        )
        correction = torch.einsum(
            "...r,...kr->...k", gate, factorizer.successor_mlp(candidate_rows)
        )
        correction = torch.where(valid.unsqueeze(-1), correction, torch.zeros_like(correction))
        return unary + correction.to(unary.dtype)


def _first_argmax(scores: torch.Tensor) -> torch.Tensor:
    """Index of the first maximum along the last dim (candidates are sorted by unary logit, so
    the first one is the higher-unary candidate on a tie). Deterministic over the order it is
    given; the order ``topk`` returns for tied logits is not documented as stable across devices."""
    top = scores.max(dim=-1, keepdim=True).values
    positions = torch.arange(scores.shape[-1], device=scores.device)
    return torch.where(scores == top, positions, scores.shape[-1]).min(dim=-1).values


@dataclass(frozen=True, slots=True)
class DraftLattice:
    """Candidate grid of one block for a future tree builder.

    ``edge_logits[t, p, c]`` scores candidate ``c`` of position ``t`` given predecessor
    ``candidate_ids[t - 1, p]``. At ``t == 0`` the predecessor is the anchor: only row ``p == 0``
    is real, the other rows are ``-inf``."""

    anchor: int
    candidate_ids: torch.Tensor  # (B-1, K) int64, descending by unary logit
    unary_logits: torch.Tensor  # (B-1, K) float32
    edge_logits: torch.Tensor  # (B-1, K, K) float32


def greedy_path(lattice: DraftLattice) -> tuple[int, ...]:
    """Anchor followed by the best-scoring path (first maximum on a tie)."""
    tokens = [lattice.anchor]
    row = 0
    for t in range(lattice.candidate_ids.shape[0]):
        row = int(_first_argmax(lattice.edge_logits[t, row]))
        tokens.append(int(lattice.candidate_ids[t, row]))
    return tuple(tokens)


@dataclass(frozen=True, slots=True)
class DFlash2TrainingOutput:
    unary_logits: torch.Tensor  # (N, B-1, V)
    candidate_ids: torch.Tensor  # (N, B-1, K)
    candidate_scores: torch.Tensor  # (N, B-1, K)
    predecessor_valid: torch.Tensor  # (N, B-1) bool; False = predecessor id was < 0


class DFlash2Drafter(nn.Module):
    """See module docstring. ``config.variant`` must be ``"dflash2"``.

    The frozen target tables are required: the token embedding feeds the prefix rows and (Task 6)
    the selector, the output head reads out the unary logits."""

    def __init__(
        self,
        config: DflashConfig,
        *,
        frozen_token_embedding_weight: torch.Tensor,
        frozen_output_head_weight: torch.Tensor,
        frozen_output_head_bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if config.variant != "dflash2":
            raise ValueError(
                f"DFlash2Drafter requires config.variant='dflash2', got {config.variant!r}"
            )
        self.config = config
        self.context_proj = nn.Linear(
            config.hidden_dim * config.n_tap_inputs, config.d_model, bias=False
        )
        self.context_norm = RMSNorm(config.d_model)
        self.token_embedding = nn.Embedding.from_pretrained(
            frozen_token_embedding_weight, freeze=True
        )
        self.mask_embedding = nn.Parameter(torch.zeros(config.d_model))
        self.layers = nn.ModuleList(_DFlash2Layer(config) for _ in range(config.dspark_v2_n_layers))
        self.selector = TopKPathSelector(
            config.d_model,
            config.d_model,  # the prefix rows are token embeddings, so the width is d_model
            config.dflash2_selector_rank,
            config.dflash2_factorizer_hidden_width,
        )
        self.output_head = nn.Linear(
            config.d_model, config.vocab_size, bias=frozen_output_head_bias is not None
        )
        with torch.no_grad():
            self.output_head.weight.copy_(frozen_output_head_weight)
            if frozen_output_head_bias is not None:
                self.output_head.bias.copy_(frozen_output_head_bias)
        self.output_head.weight.requires_grad_(False)
        if frozen_output_head_bias is not None:
            self.output_head.bias.requires_grad_(False)

    def _attention_mask(self, prefix_lengths: torch.Tensor, window: int) -> torch.Tensor:
        """``(N, 1, S, S)`` bool, True = may attend. Causal; padded prefix positions are keys
        for nobody but themselves (their own diagonal stays allowed, see module docstring)."""
        seq = window + 1 + self.config.block_size
        device = prefix_lengths.device
        causal = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=device))
        position = torch.arange(seq, device=device)
        key_is_pad = position.unsqueeze(0) < (window - prefix_lengths).unsqueeze(1)  # (N, S)
        allowed = causal.unsqueeze(0) & ~key_is_pad.unsqueeze(1)
        return (allowed | torch.eye(seq, dtype=torch.bool, device=device)).unsqueeze(1)

    def block_states(
        self,
        *,
        hidden_taps: torch.Tensor,
        prefix_windows: torch.Tensor,
        prefix_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Hidden states of the ``block_size`` block rows, ``(N, block_size, d_model)``.

        ``hidden_taps`` is ``(N, n_taps, hidden_dim)``; ``prefix_windows`` ``(N, W)`` holds the
        last ``prefix_lengths`` tokens right-aligned (see :func:`pack_prefix_windows`)."""
        window = self.config.dspark_prefix_window
        if window is None:  # config validation forbids this; keeps the type narrow
            raise ValueError("DFlash2Drafter requires config.dspark_prefix_window")
        if prefix_windows.shape[1] != window:
            raise ValueError(
                f"prefix_windows must be {window} wide (config.dspark_prefix_window), "
                f"got {prefix_windows.shape[1]}"
            )
        device = self.mask_embedding.device
        lengths = prefix_lengths.to(device)
        if bool(((lengths < 0) | (lengths > window)).any()):
            raise ValueError(f"prefix_lengths must lie in [0, {window}]")
        dtype = self.context_proj.weight.dtype
        batch = hidden_taps.shape[0]
        block = self.config.block_size
        flat_taps = hidden_taps.to(device=device, dtype=dtype).reshape(batch, -1)
        context = self.context_norm(self.context_proj(flat_taps)).unsqueeze(1)
        # Padded positions hold whatever id the caller packed; the mask makes them invisible.
        prefix = self.token_embedding(prefix_windows.to(device)).to(dtype)
        blocks = self.mask_embedding.to(dtype).view(1, 1, -1).expand(batch, block, -1)
        sequence = torch.cat([prefix, context, blocks], dim=1)
        allowed = self._attention_mask(lengths, window)
        for layer in self.layers:
            sequence = layer(sequence, allowed=allowed)
        return sequence[:, -block:, :]

    def _resolve_top_k(self, top_k: int | None) -> int:
        k = self.config.dflash2_selector_top_k if top_k is None else top_k
        if not 1 <= k <= self.config.vocab_size:
            raise ValueError(f"top_k must be in [1, vocab_size={self.config.vocab_size}], got {k}")
        return k

    def forward_training_blocks(
        self,
        *,
        hidden_taps: torch.Tensor,
        prefix_windows: torch.Tensor,
        prefix_lengths: torch.Tensor,
        predecessor_ids: torch.Tensor,
        top_k: int | None = None,
    ) -> DFlash2TrainingOutput:
        """Teacher-forced pass. ``predecessor_ids`` ``(N, B-1)``: the anchor at column 0, the
        label of the previous position after that; an id < 0 marks an unavailable label (see
        module docstring) and that position's scores equal its unary logits."""
        k = self._resolve_top_k(top_k)
        h = self.block_states(
            hidden_taps=hidden_taps, prefix_windows=prefix_windows, prefix_lengths=prefix_lengths
        )[:, 1:, :]
        if predecessor_ids.shape != h.shape[:2]:
            raise ValueError(
                f"predecessor_ids must be {tuple(h.shape[:2])}, got {tuple(predecessor_ids.shape)}"
            )
        unary = self.output_head(h)
        top = unary.topk(k, dim=-1)
        pred = predecessor_ids.to(h.device)
        scores = self.selector.scores(
            hidden=h, unary=top.values, candidate_ids=top.indices, predecessor_ids=pred,
            embedding_weight=self.token_embedding.weight,
        )
        return DFlash2TrainingOutput(unary, top.indices, scores, pred >= 0)

    @torch.no_grad()
    def draft_blocks(
        self,
        *,
        hidden_taps: torch.Tensor,
        prefix_windows: torch.Tensor,
        prefix_lengths: torch.Tensor,
        first_tokens: torch.Tensor,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Greedy walk over the reranked candidates, ``(N, B)``; column 0 is the anchor."""
        k = self._resolve_top_k(top_k)
        h = self.block_states(
            hidden_taps=hidden_taps, prefix_windows=prefix_windows, prefix_lengths=prefix_lengths
        )[:, 1:, :]
        top = self.output_head(h).topk(k, dim=-1)  # one full readout for the whole block
        previous = first_tokens.to(h.device).long()
        columns = [previous]
        for t in range(h.shape[1]):
            scores = self.selector.scores(
                hidden=h[:, t], unary=top.values[:, t], candidate_ids=top.indices[:, t],
                predecessor_ids=previous, embedding_weight=self.token_embedding.weight,
            )
            choice = _first_argmax(scores)
            previous = top.indices[:, t].gather(1, choice.unsqueeze(1)).squeeze(1)
            columns.append(previous)
        return torch.stack(columns, dim=1)

    def _single_example(
        self, hidden_taps: tuple[torch.Tensor, ...], prefix_tokens: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        window = self.config.dspark_prefix_window
        if window is None:
            raise ValueError("DFlash2Drafter requires config.dspark_prefix_window")
        device = self.mask_embedding.device
        taps = torch.stack([tap.reshape(-1).to(device=device) for tap in hidden_taps]).unsqueeze(0)
        windows, lengths = pack_prefix_windows([prefix_tokens], window)
        return taps, windows.to(device), lengths.to(device)

    def draft_block(
        self,
        *,
        hidden_taps: tuple[torch.Tensor, ...],
        prefix_tokens: tuple[int, ...],
        first_token: int,
        top_k: int | None = None,
    ) -> tuple[int, ...]:
        """Single-example wrapper over :meth:`draft_blocks`; anchor first, ``block_size`` ids."""
        taps, windows, lengths = self._single_example(hidden_taps, prefix_tokens)
        first = torch.tensor([first_token], dtype=torch.long, device=taps.device)
        out = self.draft_blocks(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths, first_tokens=first,
            top_k=top_k,
        )
        return tuple(int(t) for t in out[0].tolist())

    @torch.no_grad()
    def draft_lattice(
        self,
        *,
        hidden_taps: tuple[torch.Tensor, ...],
        prefix_tokens: tuple[int, ...],
        first_token: int,
        top_k: int | None = None,
    ) -> DraftLattice:
        k = self._resolve_top_k(top_k)
        taps, windows, lengths = self._single_example(hidden_taps, prefix_tokens)
        h = self.block_states(
            hidden_taps=taps, prefix_windows=windows, prefix_lengths=lengths
        )[0, 1:, :]
        top = self.output_head(h).topk(k, dim=-1)
        positions = h.shape[0]
        edges = torch.full((positions, k, k), float("-inf"), dtype=torch.float32, device=h.device)
        embedding = self.token_embedding.weight
        for t in range(positions):
            if t == 0:
                anchor = torch.tensor(first_token, dtype=torch.long, device=h.device)
                edges[0, 0] = self.selector.scores(
                    hidden=h[0], unary=top.values[0], candidate_ids=top.indices[0],
                    predecessor_ids=anchor, embedding_weight=embedding,
                ).float()
                continue
            edges[t] = self.selector.scores(
                hidden=h[t].expand(k, -1), unary=top.values[t].expand(k, -1),
                candidate_ids=top.indices[t].expand(k, -1), predecessor_ids=top.indices[t - 1],
                embedding_weight=embedding,
            ).float()
        return DraftLattice(first_token, top.indices, top.values.float(), edges)


def estimate_dflash2_trainable_parameters(config: DflashConfig) -> int:
    """Trainable parameters of :class:`DFlash2Drafter` (frozen target tables are not counted).

    Includes the path selector (hidden projection plus the two token-factor MLPs)."""
    d, taps = config.d_model, config.dflash2_conv_kernel_size
    groups = d // config.dflash2_conv_group_size
    heads, kv, hd = config.dspark_v2_n_heads, config.dspark_v2_n_kv_heads, config.dspark_v2_head_dim
    attention = d * heads * hd + 2 * d * kv * hd + heads * hd * d
    ffn = 3 * d * config.dspark_v2_ffn_intermediate
    conv = 2 * taps * d + d * 2 * taps * groups
    layer = 2 * d + attention + ffn + 2 * conv
    context = config.hidden_dim * config.n_tap_inputs * d + d  # projection + RMSNorm
    rank, width = config.dflash2_selector_rank, config.dflash2_factorizer_hidden_width
    selector = d * rank + 2 * (d * width + width * rank)
    return context + d + config.dspark_v2_n_layers * layer + selector  # + mask_embedding


_UBTREE_PREFIX = "bigram_selector."


def ubtree_bigram_selector_state(drafter: DFlash2Drafter) -> dict[str, torch.Tensor]:
    """Our selector as the state of UBTree's ``bigram_selector`` (key names and shapes read from
    SpecForge @ ac8e7718; checked against the score formula only). The depth scales are zero
    logarithms, so ``alpha_t = lambda_t = 1`` and the UBTree score equals ours."""
    state = {
        _UBTREE_PREFIX + name: tensor.detach().clone()
        for name, tensor in drafter.selector.state_dict().items()
    }
    weight = drafter.selector.hidden_projection.weight
    for name in ("unary_log_scale", "correction_log_scale"):
        state[f"{_UBTREE_PREFIX}depth_conditioner.{name}"] = torch.zeros(
            drafter.config.block_size - 1, dtype=weight.dtype, device=weight.device
        )
    return state


# ---------------------------------------------------------------------------
# decode adapter, checkpoint loader and the drafter's own compatibility hash (plan task 10)
# ---------------------------------------------------------------------------

DFLASH2_COMPATIBILITY_DOMAIN: Final = "unflatten.speculative.dflash2-compatibility/v1"
SPECULATOR_PROFILE_DFLASH2: Final = "dflash2-block-selector.v0"
#: The drafter a bundle carries, used by the service as `ngram+dflash2` only once RATIFIED
#: (the DEC-096 100-page gate comes first). Until then such a bundle runs as without it.
POLICY_ID: Final = "bundle-drafter.v0"
POLICY_STATUS: Final = "PROPOSED"
ERRATUM: Final = "docs/rfc/RFC005-ERRATA-021.md"
ACCEPTANCE_ALGORITHM: Final = "exact_greedy"
_RUN_CLASSES: Final = ("rehearsal", "formal")


class RehearsalCheckpointRefused(RuntimeError):
    """The checkpoint is not a deliverable (a rehearsal, or a run that did not end as one)."""


class Dflash2CheckpointInvalid(ValueError):
    """The checkpoint lacks a field or contradicts itself."""


def dflash2_drafter_target_compatibility_hash(
    identity: TargetIdentity, config: DflashConfig, *, drafter_weights_sha256: str
) -> str:
    """One hash over the whole target identity (``identity_hash_payload``, so a field added to
    ``TargetIdentity`` later is covered without touching this function; the layout expert only
    when there is one, so a bypass drafter hashes as before), the drafter's architecture, the
    acceptance algorithm and the sha256 of the checkpoint file. It is the value a runtime
    carries in its speculator provenance."""
    from unflatten.model.speculative.drafter_target import identity_hash_payload

    return domain_hash(
        DFLASH2_COMPATIBILITY_DOMAIN,
        {
            "target_identity": identity_hash_payload(identity),
            "drafter_config": dflash_config_payload(config),
            "acceptance_algorithm": ACCEPTANCE_ALGORITHM,
            "drafter_weights_sha256": drafter_weights_sha256,
        },
    )


@dataclass(frozen=True, slots=True)
class LoadedDFlash2Drafter:
    model: DFlash2Drafter
    config: DflashConfig
    compatibility_hash: str
    weights_sha256: str
    run_class: str
    #: What the checkpoint was bound to; the runtime checks it against what it can see.
    deliverable: bool
    target_identity: TargetIdentity
    decode_policy_hash: str
    taps_binding_hash: str


def _plain(value: Any) -> Any:
    """JSON round trip, so a tuple and a list compare equal."""
    return json.loads(json.dumps(value, sort_keys=True))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


_PAYLOAD_KEYS: Final = ("config", "trainable_state", "run_manifest")
_MANIFEST_FIELDS: Final = (
    "run_class", "deliverable", "target_identity", "taps_binding_hash", "decode_policy_hash",
    "export_mode", "hidden_taps", "dtype", "loop_guard", "loop_guard_v3_arm",
    "loop_guard_policy_sha256", "frozen_tables_sha256", "drafter_config",
)


def check_dflash2_checkpoint(
    payload: Mapping[str, Any],
    *,
    target_identity: TargetIdentity,
    source: Path | str = "the drafter checkpoint",
    allow_rehearsal: bool = False,
) -> DflashConfig:
    """The checks of :func:`load_dflash2_drafter` that need no frozen tables, over the payload
    of a trainer file (``source`` names it in the messages). Returns its config."""
    from unflatten.model.speculative.drafter_target import taps_binding_hash_v2

    absent = [key for key in _PAYLOAD_KEYS if key not in payload]
    if absent:
        raise Dflash2CheckpointInvalid(f"{source} has no {absent} (not a trainer file)")
    manifest = payload["run_manifest"]
    absent = [name for name in _MANIFEST_FIELDS if name not in manifest]
    if absent:
        raise Dflash2CheckpointInvalid(f"run manifest of {source} lacks {absent}")

    run_class, deliverable = manifest["run_class"], manifest["deliverable"]
    if run_class not in _RUN_CLASSES:
        raise Dflash2CheckpointInvalid(
            f"run_class {run_class!r} is not one of {_RUN_CLASSES}"
        )
    if deliverable is not (run_class == "formal"):
        raise Dflash2CheckpointInvalid(
            f"deliverable={deliverable!r} contradicts run_class={run_class!r}"
        )
    if not deliverable and not allow_rehearsal:
        raise RehearsalCheckpointRefused(
            f"{source} was written by a {run_class!r} run (deliverable=false); "
            "it is not a delivered drafter"
        )

    # Compared as stored: building the class first would fill in the default of a field that
    # did not exist when the checkpoint was written and make every older checkpoint differ.
    if _plain(payload["config"]) != _plain(manifest["drafter_config"]):
        raise Dflash2CheckpointInvalid("config differs from run manifest drafter_config")
    try:
        # a safetensors file holds JSON lists where the trainer's config has tuples
        config = DflashConfig(**{
            name: tuple(value) if isinstance(value, list) else value
            for name, value in payload["config"].items()
        })
    except TypeError as error:
        raise Dflash2CheckpointInvalid(f"config does not fit DflashConfig: {error}") from error
    if tuple(config.dspark_hidden_taps) != tuple(manifest["hidden_taps"]):
        raise Dflash2CheckpointInvalid(
            f"config dspark_hidden_taps {tuple(config.dspark_hidden_taps)} differs from the "
            f"manifest hidden_taps {tuple(manifest['hidden_taps'])}: the drafter would read "
            "other layers than it was trained on"
        )
    if _plain(manifest["target_identity"]) != _plain(asdict(target_identity)):
        raise DflashDrafterStale(
            f"{source} was trained for another target identity than the one given"
        )
    expected_binding = taps_binding_hash_v2(
        target_identity, hidden_taps=tuple(manifest["hidden_taps"]), final_tap=True,
        dtype=manifest["dtype"], export_mode=manifest["export_mode"],
    )
    if manifest["taps_binding_hash"] != expected_binding:
        raise DflashDrafterStale(
            f"taps binding {manifest['taps_binding_hash']!r} does not follow from the "
            f"target identity and the export fields of the manifest ({expected_binding!r})"
        )
    return config


def load_dflash2_drafter(
    checkpoint: Path,
    *,
    frozen_tables: Mapping[str, torch.Tensor],
    target_identity: TargetIdentity,
    device: str,
    allow_rehearsal: bool = False,
) -> LoadedDFlash2Drafter:
    """A trained drafter for ``target_identity`` from a file the trainer wrote.

    Refuses, by the checkpoint's own manifest (never by its file name): a checkpoint that is not
    a deliverable (:class:`RehearsalCheckpointRefused`, unless ``allow_rehearsal``), one that
    lacks a field or contradicts itself (:class:`Dflash2CheckpointInvalid`), and one bound to
    another target, taps, or frozen tables (:class:`DflashDrafterStale`). The identity is
    compared field by field over ``dataclasses.asdict``, so a field added to
    ``TargetIdentity`` later makes older checkpoints stale without a list to update."""
    from unflatten.model.speculative.frozen_tables import frozen_tables_sha256

    weights_sha256 = _file_sha256(checkpoint)
    payload = weights_file.load(checkpoint)
    config = check_dflash2_checkpoint(
        payload, target_identity=target_identity, source=checkpoint,
        allow_rehearsal=allow_rehearsal,
    )
    manifest = payload["run_manifest"]
    run_class, deliverable = manifest["run_class"], manifest["deliverable"]
    if manifest["frozen_tables_sha256"] != frozen_tables_sha256(frozen_tables):
        raise DflashDrafterStale("the frozen tables given are not the ones the drafter trained on")

    model = DFlash2Drafter(
        config, frozen_token_embedding_weight=frozen_tables["embedding"],
        frozen_output_head_weight=frozen_tables["head_weight"],
        frozen_output_head_bias=frozen_tables.get("head_bias"),
    )
    result = model.load_state_dict(payload["trainable_state"], strict=False)
    frozen = {"token_embedding.weight", "output_head.weight", "output_head.bias"}
    if result.unexpected_keys or not set(result.missing_keys) <= frozen:
        raise Dflash2CheckpointInvalid(
            f"trainable state does not fit the model: missing {result.missing_keys}, "
            f"unexpected {result.unexpected_keys}"
        )
    model.requires_grad_(False)
    model.to(device).eval()
    return LoadedDFlash2Drafter(
        model=model, config=config,
        compatibility_hash=dflash2_drafter_target_compatibility_hash(
            target_identity, config, drafter_weights_sha256=weights_sha256
        ),
        weights_sha256=weights_sha256, run_class=run_class, deliverable=deliverable,
        target_identity=target_identity, decode_policy_hash=manifest["decode_policy_hash"],
        taps_binding_hash=manifest["taps_binding_hash"],
    )


class _SharedEmbedding(nn.Module):
    """``token_embedding`` over the main model's tables, fp32 rows in packed order
    ``structural | qwen | byte``. ``weight[ids]`` is the same lookup (the selector indexes it)."""

    def __init__(self, head: CompositeDecodeHead) -> None:
        super().__init__()
        self._head = (head,)  # a tuple, so the head is not registered as a submodule

    @property
    def weight(self) -> _SharedEmbedding:
        return self

    def __getitem__(self, ids: torch.Tensor) -> torch.Tensor:
        return self(ids)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """``CompositeDecodeHead.embed_packed`` without its device-to-host syncs: this runs
        twice per drafted position."""
        head = self._head[0]
        ranges = head.ranges
        outside_qwen = torch.cat(
            [head.structural.embedding.weight, head.byte_fallback.embedding.weight]
        ).float()
        is_qwen = (ids >= ranges.qwen_start) & (ids < ranges.byte_control_start)
        qwen_ids = (ids - ranges.qwen_start).clamp(0, ranges.qwen_count - 1)
        other_ids = torch.where(ids < ranges.qwen_start, ids, ids - ranges.qwen_count)
        # a Qwen id has no row in the small table; row 0 stands in and is discarded
        other_ids = torch.where(is_qwen, 0, other_ids)
        return torch.where(
            is_qwen.unsqueeze(-1),
            nn.functional.embedding(qwen_ids, head.qwen_embedding_weight).float(),
            nn.functional.embedding(other_ids, outside_qwen),
        )


class _SharedOutputHead(nn.Module):
    """``output_head`` over the main model's tables: fp32 logits in packed order, with the
    structural and byte biases (the Qwen LM head has none)."""

    def __init__(self, head: CompositeDecodeHead) -> None:
        super().__init__()
        self._head = (head,)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        head = self._head[0]
        h = hidden.float()

        def readout(linear: nn.Linear) -> torch.Tensor:
            return nn.functional.linear(h, linear.weight.float(), linear.bias.float())

        qwen = [
            nn.functional.linear(h, rows.float())
            for rows in head.qwen_lm_head_weight.split(READOUT_CHUNK_ROWS)
        ]
        return torch.cat(
            [readout(head.structural.output), *qwen, readout(head.byte_fallback.output)], dim=-1
        )


def share_target_tables(
    drafter: LoadedDFlash2Drafter, composite_head: CompositeDecodeHead
) -> LoadedDFlash2Drafter:
    """``drafter`` (changed in place) without its own token tables: it reads ``composite_head``
    at every call and its remaining weights move to the head's device. For decoding only.

    Only the sizes can be checked here; that the head's values are the ones the drafter trained
    on is what :func:`load_dflash2_drafter` and :func:`assert_drafter_fits_runtime` bind."""
    held = (drafter.config.vocab_size, drafter.config.d_model)
    given = (composite_head.ranges.total_count, composite_head.d_model)
    if held != given:
        raise DflashDrafterStale(
            f"the drafter has token tables of (rows, width) {held}, the composite head {given}"
        )
    model = drafter.model
    model.token_embedding = _SharedEmbedding(composite_head)
    model.output_head = _SharedOutputHead(composite_head)
    # after the replacement, so no vocabulary-sized tensor is copied to the device
    model.to(composite_head.structural.embedding.weight.device).eval()
    return drafter


def assert_drafter_fits_runtime(
    drafter: LoadedDFlash2Drafter,
    *,
    checkpoint_sha256: str,
    tokenizer_artifact_set_hash: str,
    deepstack: bool,
    sparse: bool,
    precision: str,
    decode_policy_hash: str,
    compressor: Any | None,
) -> None:
    """Raise unless ``drafter`` is a delivered drafter bound to the runtime described by the
    arguments: what a runtime can tell about itself, read from its own model and load settings
    (``sparse``: the model holds a sparse adapter; ``precision``: its decoder precision), never
    from the identity the caller handed to :func:`load_dflash2_drafter`.

    A rehearsal or undelivered drafter raises :class:`RehearsalCheckpointRefused` whatever
    ``allow_rehearsal`` the loader was given; every other mismatch raises
    :class:`DflashDrafterStale`.

    ``compressor`` (required, so a caller cannot forget it): the runtime's own
    ``CompressorIdentity`` (``None``: it reads pages through the ``bypass`` profile). A ``bypass``
    drafter never saw compressed taps, and a VC-1 drafter never saw bypass taps; a VC-1 drafter
    attaches to a compressor runtime only when its profile, compressor, layout expert,
    compression ratio and merge plan are the runtime's and its sparse source checkpoint is the
    one the compressor was trained against."""
    from unflatten.model import events_vocab
    from unflatten.model.speculative.drafter_target import (
        compressor_parent_sha256,
        compressor_target_fields,
        normalise_sha256,
    )

    if drafter.run_class != "formal" or not drafter.deliverable:
        raise RehearsalCheckpointRefused(
            f"the drafter is from a {drafter.run_class!r} run (deliverable="
            f"{drafter.deliverable}); only a delivered drafter attaches to a runtime"
        )
    assert_drafter_compatible(
        expected_hash=drafter.compatibility_hash,
        current_hash=dflash2_drafter_target_compatibility_hash(
            drafter.target_identity, drafter.config,
            drafter_weights_sha256=drafter.weights_sha256,
        ),
    )
    identity = drafter.target_identity
    if identity.structural_vocabulary_hash != events_vocab.TOKEN_MAP_HASH:
        raise DflashDrafterStale(
            f"the drafter was trained on structural token map "
            f"{identity.structural_vocabulary_hash!r}, this build has "
            f"{events_vocab.TOKEN_MAP_HASH!r}"
        )
    if identity.checkpoint_sha256 != checkpoint_sha256:
        raise DflashDrafterStale(
            f"the drafter belongs to target checkpoint {identity.checkpoint_sha256!r}, "
            f"this runtime holds {checkpoint_sha256!r}"
        )
    if identity.tokenizer_artifact_set_hash != tokenizer_artifact_set_hash:
        raise DflashDrafterStale("the drafter was trained against another tokenizer artifact set")
    if (identity.visual_feature_tap != "pooler_output") != deepstack:
        raise DflashDrafterStale(
            f"the drafter's visual feature tap {identity.visual_feature_tap!r} does not match a "
            f"runtime with deepstack={deepstack}"
        )
    if (identity.sparse_source_checkpoint_sha256 is not None) != sparse:
        raise DflashDrafterStale(
            "the drafter's target identity "
            f"{'names' if identity.sparse_source_checkpoint_sha256 else 'has no'} a sparse "
            f"model, this runtime's model {'is' if sparse else 'is not'} sparse"
        )
    if identity.precision != precision:
        raise DflashDrafterStale(
            f"the drafter was trained on decoder precision {identity.precision!r}, this "
            f"runtime decodes in {precision!r}"
        )
    if compressor is not None:
        if identity.visual_profile_id == "bypass":
            raise DflashDrafterStale(
                "the drafter was trained behind the 'bypass' visual profile, this runtime "
                "reads the page through a visual compressor"
            )
        for name, wanted in compressor_target_fields(compressor).items():
            held = getattr(identity, name)
            if held is None or normalise_sha256(held) != wanted:
                raise DflashDrafterStale(
                    f"the drafter was trained with {name} {held!r}, this runtime's visual "
                    f"compressor has {wanted!r}"
                )
        parent = compressor_parent_sha256(compressor)
        held_parent = identity.sparse_source_checkpoint_sha256
        if held_parent is None or normalise_sha256(held_parent) != parent:
            raise DflashDrafterStale(
                f"the drafter's sparse_source_checkpoint_sha256 is {held_parent!r}, this "
                f"runtime's visual compressor was trained against {parent!r}"
            )
    elif identity.visual_profile_id != "bypass":
        raise DflashDrafterStale(
            f"the drafter was trained behind visual profile {identity.visual_profile_id!r}; "
            "a runtime reads the page through the 'bypass' profile only"
        )
    if drafter.decode_policy_hash != decode_policy_hash:
        raise DflashDrafterStale(
            "the drafter was trained under another decode policy (loop guard, typed or region "
            f"decode, vocabulary or capability profile): {drafter.decode_policy_hash!r} vs "
            f"{decode_policy_hash!r}"
        )


class DFlash2SpeculativeDrafter:
    """`drafter.SpeculativeDrafter` over a :class:`DFlash2Drafter`.

    The block starts at the primary's own next token (the anchor), so its first token is the
    one the verify step compares first. The taps come from a ``TapCapture`` of the same
    decode (``taps_after``). A failed draft is fail-closed: nothing is proposed, the error is
    kept in ``last_error`` and the verification decides on its own, exactly as for the other
    drafters. Drafting does not move the primary's state beyond the ``next_token`` call the
    n-gram drafter makes too (and ``hidden_before`` when the config asks for the final tap)."""

    def __init__(
        self,
        *,
        model: DFlash2Drafter,
        primary: Any,
        taps_after: Callable[[int], torch.Tensor],
    ) -> None:
        self._model = model
        self._primary = primary
        self._taps_after = taps_after
        #: See `DflashSpeculativeDrafter.last_error`.
        self.last_error: BaseException | None = None

    def _inputs(
        self, snapshot: DecoderSnapshot
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...], int] | None:
        committed = snapshot.committed_tokens
        if not committed:
            return None
        anchor = self._primary.next_token(committed)
        if not isinstance(anchor, int):
            return None
        taps = tuple(self._taps_after(len(committed)))
        if self._model.config.dspark_final_tap:
            taps = (*taps, self._primary.hidden_before(committed)[0])
        return taps, committed, anchor

    def draft(self, snapshot: DecoderSnapshot) -> tuple[int, ...]:
        try:
            inputs = self._inputs(snapshot)
            if inputs is None:
                return ()
            taps, committed, anchor = inputs
            return self._model.draft_block(
                hidden_taps=taps, prefix_tokens=committed, first_token=anchor
            )
        except Exception as exc:  # noqa: BLE001 -- fail-closed, see DflashSpeculativeDrafter.draft
            self.last_error = exc
            logger.exception("dflash2 drafter draft failed; fail-closed to primary decode")
            return ()

    def lattice(self, snapshot: DecoderSnapshot) -> DraftLattice | None:
        """The candidate grid of the same draft, for a future tree builder; ``None`` when
        nothing can be proposed (same fail-closed rule as :meth:`draft`)."""
        try:
            inputs = self._inputs(snapshot)
            if inputs is None:
                return None
            taps, committed, anchor = inputs
            return self._model.draft_lattice(
                hidden_taps=taps, prefix_tokens=committed, first_token=anchor
            )
        except Exception as exc:  # noqa: BLE001 -- fail-closed, see DflashSpeculativeDrafter.draft
            self.last_error = exc
            logger.exception("dflash2 drafter lattice failed; fail-closed to primary decode")
            return None
