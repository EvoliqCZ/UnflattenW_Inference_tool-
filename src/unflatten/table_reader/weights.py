"""How arm L's saved LoRA state is put back into Qwen3-VL-4B (DEC-092 / RFC005-ERRATA-016 E2).

Ported with unchanged constants and logic from `ops/table-reader-20261217/reader_weights.py`
(`target_linears`, `merge_lora_state`, `TARGETS`, `RANK`, `ALPHA`, `BLOCKS`; sha256 in the plan's
Sources table). Arm L is LoRA rank 64, alpha 128 on the 7 linears of every language-model block;
the saved file holds only `lora_A`/`lora_B`. For reading, it is merged into the bf16 base weights:
W + scaling * B @ A, computed in fp32 and cast back."""

from __future__ import annotations

import torch

TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
RANK, ALPHA = 64, 128.0
BLOCKS = 36


def language_model(model):
    return model.model.language_model


def target_linears(model):
    """[(name, parent, attribute, nn.Linear)] for the 7 x 36 closed targets, in a fixed order."""
    out = []
    layers = language_model(model).layers
    if len(layers) != BLOCKS:
        raise ValueError(f"expected {BLOCKS} language blocks, got {len(layers)}")
    for i, layer in enumerate(layers):
        for t in TARGETS:
            parent_name, attr = t.split(".")
            parent = getattr(layer, parent_name)
            out.append((f"layers.{i}.{t}", parent, attr, getattr(parent, attr)))
    return out


def merge_lora_state(model, state):
    """Add scaling * B @ A into the plain bf16 linears (no wrapper)."""
    targets = target_linears(model)
    names = {f"{n}.lora_{k}" for n, *_ in targets for k in "AB"}
    if set(state) != names:
        raise ValueError("LoRA state does not match the 7 x 36 targets")
    scaling = ALPHA / RANK
    with torch.no_grad():
        for name, _, _, linear in targets:
            device = linear.weight.device
            a, b = state[f"{name}.lora_A"].to(device), state[f"{name}.lora_B"].to(device)
            linear.weight.copy_((linear.weight.float() + scaling * (b @ a)).to(linear.weight.dtype))
