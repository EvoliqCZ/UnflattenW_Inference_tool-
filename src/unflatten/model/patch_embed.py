from __future__ import annotations

from typing import Any

import torch


def optimize_patch_embed(tower: torch.nn.Module) -> bool:
    """Rewrite the tower's patch convolution, wherever it lives.

    Qwen3-VL exposes it as `patch_embed.proj`; the Qwen2-VL-derived towers
    nest it one deeper as `patch_embed.patchifier.proj`. Must run AFTER
    the module is on its device: the rewrite closes over the weight
    tensor, so doing it first leaves a CPU tensor behind.
    """
    for name, module in tower.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if "patch" not in leaf:
            continue
        if isinstance(module, torch.nn.modules.conv._ConvNd):
            if _conv_as_matmul(module):
                return True
        elif patch_embed_as_matmul(module):
            return True
    return False


def patch_embed_as_matmul(patch_embed: Any) -> bool:
    """Replace a stride==kernel patch convolution with its matmul form.

    The convolution is a non-overlapping patch projection and the
    processors hand over already-flattened patches, so it is exactly
    `x @ W.reshape(out, -1).T + b`. Identical output; on builds with no
    fast kernel for it the convolution costs ~23 s per page and the
    matmul 0.2 ms. Returns False when the module has no such conv.
    """
    conv = getattr(patch_embed, "proj", None)
    if not isinstance(conv, torch.nn.modules.conv._ConvNd):
        return False
    return _conv_as_matmul(conv, host=patch_embed)


def _conv_as_matmul(conv: Any, host: Any = None) -> bool:
    """Install the matmul forward on `host` (default: the conv itself)."""
    patch_embed = host if host is not None else conv
    if conv.stride != conv.kernel_size:
        return False
    weight = conv.weight.reshape(conv.weight.shape[0], -1)
    bias = conv.bias

    features = weight.shape[1]

    def forward(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        flat = hidden_states.reshape(-1, features).to(weight.dtype)
        out = flat @ weight.T
        if bias is not None:
            out = out + bias
        if hidden_states.dim() > 2:
            # Called in place of the convolution itself: the caller expects
            # conv output rank, with the (1, 1) spatial slot a stride==kernel
            # patch always produces. Returning the flat form silently
            # corrupts a downstream `.flatten(-2).squeeze(-1)`.
            out = out.reshape(*out.shape, *([1] * (hidden_states.dim() - 2)))
        return out

    patch_embed.forward = forward
    return True
