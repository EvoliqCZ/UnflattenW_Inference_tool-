"""The drafter reads the main model's token tables instead of holding two copies of its own."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tests.model.speculative._dflash2_checkpoint import (  # noqa: E402
    DIM,
    WINDOW,
    bypass_identity,
    config,
)
from unflatten.model.composite_head import CompositeDecodeHead  # noqa: E402
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.speculative import dflash2  # noqa: E402
from unflatten.model.speculative.dflash import DflashDrafterStale  # noqa: E402
from unflatten.model.speculative.dflash2 import (  # noqa: E402
    DFlash2Drafter,
    LoadedDFlash2Drafter,
    share_target_tables,
)
from unflatten.model.speculative.frozen_tables import frozen_tables  # noqa: E402

QWEN = 40
PREFIX = (1, 80, 369 - 1, 90, 111 + 3)  # structural, Qwen and byte ids


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Several Qwen chunks with a remainder."""
    monkeypatch.setattr(dflash2, "READOUT_CHUNK_ROWS", 16)


def _head(*, qwen_count: int = QWEN, d_model: int = DIM, seed: int = 5) -> CompositeDecodeHead:
    """A real composite head with a tied bf16 Qwen table, as on the real model."""
    torch.manual_seed(seed)
    qwen = torch.randn(qwen_count, d_model).to(torch.bfloat16)
    return CompositeDecodeHead(
        d_model=d_model, ranges=packed_ranges(qwen_count),
        qwen_embedding_weight=qwen, qwen_lm_head_weight=qwen,
    ).eval()


def _own(head: CompositeDecodeHead) -> LoadedDFlash2Drafter:
    """A drafter holding its own fp32 copy of ``head``'s tables; same backbone on every call."""
    cfg = config(vocab_size=head.ranges.total_count)
    tables = frozen_tables(SimpleNamespace(composite_head=head))
    torch.manual_seed(3)
    model = DFlash2Drafter(
        cfg, frozen_token_embedding_weight=tables["embedding"],
        frozen_output_head_weight=tables["head_weight"],
        frozen_output_head_bias=tables["head_bias"],
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                scale = 0.5 if name.startswith("selector.") else 0.2
                param.copy_(scale * torch.randn_like(param))
    model.requires_grad_(False)
    model.eval()
    return LoadedDFlash2Drafter(
        model=model, config=cfg, compatibility_hash="sha256:" + "1" * 64,
        weights_sha256="sha256:" + "2" * 64, run_class="formal", deliverable=True,
        target_identity=bypass_identity(), decode_policy_hash="sha256:" + "3" * 64,
        taps_binding_hash="sha256:" + "4" * 64,
    )


def _taps(cfg) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(11)
    return tuple(torch.randn(cfg.hidden_dim, generator=gen) for _ in range(cfg.n_tap_inputs))


def _lattice(drafter: LoadedDFlash2Drafter, first: int = 7):
    return drafter.model.draft_lattice(
        hidden_taps=_taps(drafter.config), prefix_tokens=PREFIX[-WINDOW:], first_token=first
    )


def test_share_target_tables_same_draft_as_own_tables() -> None:
    head = _head()
    own, shared = _own(head), share_target_tables(_own(head), head)

    for first in (0, 7, 75, 111, head.ranges.total_count - 1):
        kwargs = {
            "hidden_taps": _taps(own.config), "prefix_tokens": PREFIX, "first_token": first
        }
        assert shared.model.draft_block(**kwargs) == own.model.draft_block(**kwargs)
        expected, got = _lattice(own, first), _lattice(shared, first)
        assert torch.equal(got.candidate_ids, expected.candidate_ids)
        torch.testing.assert_close(got.edge_logits, expected.edge_logits)


def test_share_target_tables_logits_match_own_tables_in_fp32() -> None:
    head = _head()
    own, shared = _own(head), share_target_tables(_own(head), head)
    hidden = torch.randn(2, 3, DIM, generator=torch.Generator().manual_seed(1))

    got = shared.model.output_head(hidden)

    assert got.dtype == torch.float32
    torch.testing.assert_close(got, own.model.output_head(hidden))
    ids = torch.arange(head.ranges.total_count)
    assert torch.equal(shared.model.token_embedding(ids), own.model.token_embedding(ids))


def test_share_target_tables_adds_no_vocabulary_sized_tensor() -> None:
    head = _head()
    head_keys = set(head.state_dict())
    loaded = _own(head)

    shared = share_target_tables(loaded, head)

    assert shared is loaded
    rows = head.ranges.total_count
    model = shared.model
    held = [*model.parameters(), *model.buffers(), *model.state_dict().values()]
    assert not [t for t in held if rows in t.shape or head.ranges.qwen_count in t.shape]
    assert all(module is not head for module in shared.model.modules())
    shared.model.to(torch.float64)
    assert set(head.state_dict()) == head_keys
    assert head.structural.embedding.weight.dtype == torch.float32
    assert head.qwen_lm_head_weight.dtype == torch.bfloat16


def test_share_target_tables_moves_the_remaining_weights_to_the_head_device() -> None:
    head = _head()
    loaded = _own(head)

    shared = share_target_tables(loaded, head.to("meta"))

    assert {p.device.type for p in shared.model.parameters()} == {"meta"}


def test_share_target_tables_follows_in_place_restore_of_the_head() -> None:
    head, other = _head(), _head(seed=9)
    shared = share_target_tables(_own(head), head)
    before = _lattice(shared)

    with torch.no_grad():
        head.qwen_lm_head_weight.copy_(other.qwen_lm_head_weight)  # tied: embedding too
        head.structural.embedding.weight.copy_(other.structural.embedding.weight)
        head.byte_fallback.output.bias.copy_(other.byte_fallback.output.bias)

    expected, got = _lattice(_own(head)), _lattice(shared)
    assert not torch.equal(got.unary_logits, before.unary_logits)
    assert torch.equal(got.candidate_ids, expected.candidate_ids)
    torch.testing.assert_close(got.edge_logits, expected.edge_logits)


@pytest.mark.parametrize("other", [{"qwen_count": QWEN + 1}, {"d_model": DIM * 2}])
def test_share_target_tables_other_vocabulary_refused(other: dict[str, int]) -> None:
    loaded = _own(_head())
    embedding = loaded.model.token_embedding

    with pytest.raises(DflashDrafterStale):
        share_target_tables(loaded, _head(**other))

    assert loaded.model.token_embedding is embedding
