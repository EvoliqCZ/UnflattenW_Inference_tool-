from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from unflatten.model.sparse_expert_adapter.adapter import (
    RoutingResult,
    SparseExpertAdapter,
    _build_eligibility_mask,
    _deterministic_top_k,
)

TRAINING_PROFILE = "rl48-top1-pre-softmax-fp32-v1"
#: Opt-in second pilot profile: same fp32 pre-selection softmax semantics, but
#: routes to two specialists per token. The top-1 profile above stays the default
#: and is byte-identical; nothing constructs this profile unless a RATIFIED policy
#: names it explicitly (DEC-087 addendum B).
TRAINING_PROFILE_TOP2 = "rl48-top2-pre-softmax-fp32-v1"
SUPPORTED_TRAINING_PROFILES = frozenset({TRAINING_PROFILE, TRAINING_PROFILE_TOP2})


def eligible_probabilities(routing: RoutingResult) -> torch.Tensor:
    """Full eligible softmax, with finite, zero-gradient shared-only rows."""
    available = routing.eligibility_mask.any(dim=-1, keepdim=True)
    masked = routing.logits.float().masked_fill(~routing.eligibility_mask, float("-inf"))
    safe = torch.where(available, masked, torch.zeros_like(masked))
    return torch.softmax(safe, dim=-1) * routing.eligibility_mask


class TrainingSparseExpertAdapter(SparseExpertAdapter):
    """Shared + selected-token experts, pre-selection fp32 softmax at top-1."""

    def __init__(self, manifest, *, profile: str | None = None):
        # The profile is derived from the manifest's top_k unless a caller pins
        # it explicitly. Both profiles share the same fp32 pre-selection routing;
        # only the number of selected specialists differs (1 vs 2).
        if profile is None:
            profile = {
                1: TRAINING_PROFILE,
                2: TRAINING_PROFILE_TOP2,
            }.get(manifest.top_k, "")
        if profile not in SUPPORTED_TRAINING_PROFILES:
            raise ValueError(f"unsupported training profile {profile!r}")
        expected_top_k = 1 if profile == TRAINING_PROFILE else 2
        if manifest.top_k != expected_top_k:
            raise ValueError(f"{profile} requires top_k={expected_top_k}, got {manifest.top_k}")
        super().__init__(manifest)
        self.profile = profile
        self._routing_capture: list[RoutingResult] | None = None

    @classmethod
    def from_step0(cls, adapter: SparseExpertAdapter) -> TrainingSparseExpertAdapter:
        """Copy all weights; never reset experts on a training resume."""
        reference = next(adapter.shared_expert.parameters())
        # Construction must not advance the caller's training RNG stream.
        with torch.random.fork_rng(devices=[]):
            result = cls(adapter.manifest).to(device=reference.device, dtype=reference.dtype)
        result.load_state_dict(adapter.state_dict(), strict=True)
        result.router.float()
        return result

    def route(
        self, hidden: torch.Tensor, *, context: str | Sequence[str] | None = None
    ) -> RoutingResult:
        if hidden.shape[-1] != self.d_model:
            raise ValueError(f"router hidden width must be {self.d_model}")
        eligibility = _build_eligibility_mask(
            self.manifest, context, hidden.shape[:-1], hidden.device
        )
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            logits = F.linear(hidden.float(), self.router.linear.weight.float())
            selected, _ = _deterministic_top_k(
                logits, eligibility, self.router.tie_break_rank, self.manifest.top_k
            )
            routing = RoutingResult(self.expert_ids, logits, eligibility, selected, logits)
            weights = eligible_probabilities(routing) * selected
        return RoutingResult(self.expert_ids, logits, eligibility, selected, weights)

    @contextmanager
    def capture_routing(self) -> Iterator[list[RoutingResult]]:
        """Capture the actual forward's decisions; release graph ownership on exit."""
        if self._routing_capture is not None:
            raise RuntimeError("routing capture cannot be nested")
        records: list[RoutingResult] = []
        self._routing_capture = records
        try:
            yield records
        finally:
            self._routing_capture = None

    def forward(
        self, hidden: torch.Tensor, *, context: str | Sequence[str] | None = None
    ) -> torch.Tensor:
        routing = self.route(hidden, context=context)
        if self._routing_capture is not None:
            self._routing_capture.append(routing)
        if self.manifest.alpha_shared == 1:
            out = self.shared_expert(hidden, residual_only=False)
        else:
            out = hidden + self.manifest.alpha_shared * self.shared_expert(hidden)
        flat_hidden = hidden.reshape(-1, self.d_model)
        flat_out = out.reshape(-1, self.d_model)
        selected = routing.selected.reshape(-1, len(self.expert_ids))
        weights = routing.weights.reshape_as(selected)
        if flat_hidden.shape[0] == 1 and not torch.is_grad_enabled():
            # One-row inference step: apply every specialist and keep the result
            # where selected. Same fp adds as index_add on one row, no host sync.
            for index, specialist in enumerate(self.specialists):
                delta = specialist(flat_hidden)
                contribution = delta.float() * weights[:, index, None]
                flat_out = torch.where(
                    selected[:, index, None], flat_out + contribution.to(out.dtype), flat_out
                )
            return flat_out.reshape_as(hidden)
        for index, specialist in enumerate(self.specialists):
            rows = torch.where(selected[:, index])[0]
            if rows.numel():
                delta = specialist(flat_hidden.index_select(0, rows))
                contribution = delta.float() * weights[rows, index, None]
                flat_out = flat_out.index_add(0, rows, contribution.to(out.dtype))
        return flat_out.reshape_as(hidden)
