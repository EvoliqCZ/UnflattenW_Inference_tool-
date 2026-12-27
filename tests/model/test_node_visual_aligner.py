"""T3 head: ``NodeVisualAlignerHead`` — cross-attention from the node anchor
onto the page's visual tokens, then ppm box regression + 3-class status
(``spec-node-visual-aligner-design.md`` §5.1(d), variant (d) — the design's
chosen output; §5.2 for why abstention is a status class, never a box).

Pinned here (the red side of the T3/T4 loop):

- exact child/parameter ownership: four top-level modules
  ``query`` / ``attention`` / ``bbox_head`` / ``status_head``, 5 265 927
  parameters at d_model 2560, zero-initialized 2-D position embeddings,
  biased linears, affine-free LayerNorm inside the attention sub-module;
- forward contract: ``(B, 4)`` bbox logits + ``(B, 3)`` status logits,
  ``(1, 3)`` grid broadcast, per-row ``(B, 3)`` grids, half-precision pass;
- masking: tokens at or past the packed visual step count cannot influence
  the output (adversarial padding invariance);
- ``decode_bbox``: sigmoid·10⁶ → int ``(cx, cy, w, h)`` → half-open
  ``[x1, y1, x2, y2)`` that the region codec accepts for **every** input,
  with exact zero/center/saturation behavior;
- fail-closed geometry validation: every invalid input shape is a named
  ``ValueError``, never a silent fallback.
"""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from unflatten.model.node_visual_aligner import (  # noqa: E402
    DEFAULT_D_ALIGN,
    DEFAULT_NUM_HEADS,
    STATUS_COUNT,
    STATUS_VOCABULARY,
    NodeVisualAlignerHead,
    NodeVisualAlignerOutput,
    decode_bbox,
)
from unflatten.model.region_codec import PPM_MAX, _validate_bbox  # noqa: E402

_D = 64  # small d_model for the shape/masking/geometry tests
_GRID_8X8 = torch.tensor([[1, 8, 8]])  # (1,3); merged 4x4 -> 16 packed steps


def _head() -> NodeVisualAlignerHead:
    return NodeVisualAlignerHead(_D)


def _anchor(b: int = 2, d: int = _D) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    return torch.randn(b, d, generator=gen)


def _visual(s: int = 16, b: int = 2, d: int = _D) -> torch.Tensor:
    gen = torch.Generator().manual_seed(2)
    return torch.randn(b, s, d, generator=gen)


# --------------------------------------------------------------------------
# Construction and parameter ownership
# --------------------------------------------------------------------------


class TestConstruction:
    def test_defaults(self):
        assert DEFAULT_D_ALIGN == 512
        assert DEFAULT_NUM_HEADS == 8
        head = NodeVisualAlignerHead(2560)
        assert head.d_align == 512
        assert head.num_heads == 8

    def test_top_level_children_exact(self):
        head = _head()
        assert {name for name, _ in head.named_children()} == {
            "query",
            "attention",
            "bbox_head",
            "status_head",
        }

    def test_state_dict_belongs_to_four_owned_modules(self):
        keys = set(NodeVisualAlignerHead(2560).state_dict())
        assert {k.split(".", 1)[0] for k in keys} == {
            "query",
            "attention",
            "bbox_head",
            "status_head",
        }

    def test_parameter_count_d2560_exact(self):
        # Design §5.1(d): 5 265 927 parameters at d_model 2560, split
        # exactly as the four owned modules prescribe.
        head = NodeVisualAlignerHead(2560)
        expected = {
            "query": 2560 * 512 + 512,  # 1 311 232
            # key + value (each 2560*512 + 512), out (2560*512 + 2560),
            # pos_row + pos_col (512 each), norm(0) = 3 936 768
            "attention": (2560 * 512 + 512) * 2 + (2560 * 512 + 2560) + 512 * 2,
            "bbox_head": 2560 * 4 + 4,  # 10 244
            "status_head": 2560 * 3 + 3,  # 7 683
        }
        for child, count in expected.items():
            actual = sum(
                p.numel() for p in getattr(head, child).parameters()
            )
            assert actual == count, f"{child}: {actual} != {count}"
        assert sum(p.numel() for p in head.parameters()) == 5_265_927

    def test_attention_submodule_children(self):
        attn = _head().attention
        assert {name for name, _ in attn.named_children()} == {
            "key",
            "value",
            "out",
            "norm",
        }
        # The (row, col) position embeddings are parameters, not modules.
        assert "pos_row" in attn._parameters
        assert "pos_col" in attn._parameters
        assert isinstance(attn.norm, torch.nn.LayerNorm)
        assert attn.norm.elementwise_affine is False
        assert sum(p.numel() for p in attn.norm.parameters()) == 0
        assert attn.pos_row.shape == (512,)
        assert attn.pos_col.shape == (512,)
        # Zero-init: a nonzero position embedding would inject a 2-D bias
        # that the mask tests below cannot distinguish from weight drift.
        assert torch.count_nonzero(attn.pos_row) == 0
        assert torch.count_nonzero(attn.pos_col) == 0

    def test_all_linears_biased(self):
        head = _head()
        for module in (
            head.query,
            head.attention.key,
            head.attention.value,
            head.attention.out,
            head.bbox_head,
            head.status_head,
        ):
            assert isinstance(module, torch.nn.Linear)
            assert module.bias is not None, f"{module} must be biased"

    def test_d_align_not_divisible_by_heads_rejected(self):
        with pytest.raises(ValueError):
            NodeVisualAlignerHead(2560, d_align=100, num_heads=8)


# --------------------------------------------------------------------------
# Forward contract
# --------------------------------------------------------------------------


class TestForwardShapes:
    def test_output_types_and_shapes(self):
        out = _head()(_anchor(), _visual(), _GRID_8X8)
        assert isinstance(out, NodeVisualAlignerOutput)
        assert out.bbox_logits.shape == (2, 4)
        assert out.status_logits.shape == (2, 3)
        assert out.bbox_logits.dtype == torch.float32
        assert out.status_logits.dtype == torch.float32

    def test_grid_thw_one_row_broadcasts(self):
        head = _head()
        anchor, visual = _anchor(), _visual()
        out1 = head(anchor, visual, _GRID_8X8)
        out2 = head(anchor, visual, _GRID_8X8.expand(2, 3))
        assert torch.equal(out1.bbox_logits, out2.bbox_logits)
        assert torch.equal(out1.status_logits, out2.status_logits)

    def test_per_row_grid_matches_single_row(self):
        head = _head()
        anchor, visual = _anchor(), _visual()
        grid_b = torch.tensor([[1, 8, 8], [1, 4, 16]])  # 16 steps each
        out_b = head(anchor, visual, grid_b)
        out_single = head(anchor[1:2], visual[1:2], torch.tensor([[1, 4, 16]]))
        assert torch.allclose(
            out_b.bbox_logits[1], out_single.bbox_logits[0], atol=1e-6
        )
        assert torch.allclose(
            out_b.status_logits[1], out_single.status_logits[0], atol=1e-6
        )

    def test_output_finite_for_finite_inputs(self):
        out = _head()(_anchor(), _visual(), _GRID_8X8)
        assert torch.isfinite(out.bbox_logits).all()
        assert torch.isfinite(out.status_logits).all()

    def test_half_precision_pass(self):
        head = _head().to(torch.bfloat16)
        out = head(
            _anchor().to(torch.bfloat16),
            _visual().to(torch.bfloat16),
            _GRID_8X8,
        )
        assert out.bbox_logits.dtype == torch.bfloat16
        assert out.status_logits.dtype == torch.bfloat16
        assert torch.isfinite(out.bbox_logits.float()).all()

    def test_output_is_frozen_dataclass(self):
        out = NodeVisualAlignerOutput(
            bbox_logits=torch.zeros(1, 4),
            status_logits=torch.zeros(1, 3),
        )
        assert [f.name for f in dataclasses.fields(out)] == [
            "bbox_logits",
            "status_logits",
        ]
        with pytest.raises(dataclasses.FrozenInstanceError):
            out.bbox_logits = torch.zeros(1, 4)


# --------------------------------------------------------------------------
# Masking: packed steps beyond grid_thw must not be visible
# --------------------------------------------------------------------------


class TestMasking:
    def test_adversarial_padding_cannot_change_output(self):
        # grid (1, 8, 8) -> 4x4 merged -> 16 packed steps. The second half
        # of the visual buffer is adversarial junk: if the key mask is
        # broken, the attention (and thus both outputs) must move far
        # beyond float noise.
        head = _head()
        anchor = _anchor()
        good = _visual(16)
        junk_gen = torch.Generator().manual_seed(99)
        junk = torch.randn(2, 16, _D, generator=junk_gen) * 100.0
        padded = torch.cat([good, junk], dim=1)
        out_good = head(anchor, good, _GRID_8X8)
        out_padded = head(anchor, padded, _GRID_8X8)
        assert torch.allclose(
            out_good.bbox_logits, out_padded.bbox_logits, atol=1e-5
        )
        assert torch.allclose(
            out_good.status_logits, out_padded.status_logits, atol=1e-5
        )

    def test_single_token_grid_masks_all_but_first(self):
        # grid (1, 2, 2) -> 1x1 merged -> 1 packed step.
        head = _head()
        anchor = _anchor()
        good = _visual(1)
        junk = torch.full((2, 8, _D), 1000.0)
        out1 = head(anchor, good, torch.tensor([[1, 2, 2]]))
        out2 = head(
            anchor, torch.cat([good, junk], dim=1), torch.tensor([[1, 2, 2]])
        )
        assert torch.allclose(
            out1.bbox_logits, out2.bbox_logits, atol=1e-5
        )
        assert torch.allclose(
            out1.status_logits, out2.status_logits, atol=1e-5
        )


# --------------------------------------------------------------------------
# visual_row: many anchors attend to one shared visual row
# --------------------------------------------------------------------------


class TestVisualRow:
    """24.9.: S4 v15b ran out of GPU memory in `alignment_losses` -- every
    region got its own copy of the page's whole visual span (≈600 regions ×
    8 580 steps × d_model = 38.8 GiB). `visual_row` lets n anchors share R
    visual rows; it must equal the duplicated-visual forward exactly."""

    _GRIDS = torch.tensor([[1, 8, 8], [1, 4, 4]])  # 16 and 4 packed steps
    _ROWS = torch.tensor([0, 1, 0, 0, 1])

    def _duplicated_and_shared(self, head, requires_grad=False):
        anchor = _anchor(5).requires_grad_(requires_grad)
        visual = _visual(16, b=2).requires_grad_(requires_grad)
        dup = head(anchor, visual[self._ROWS], self._GRIDS[self._ROWS])
        shared = head(anchor, visual, self._GRIDS, visual_row=self._ROWS)
        return anchor, visual, dup, shared

    def test_visual_row_matches_duplicated_visual(self):
        _anchor_, _visual_, dup, shared = self._duplicated_and_shared(_head())
        assert torch.allclose(dup.bbox_logits, shared.bbox_logits, atol=1e-6)
        assert torch.allclose(dup.status_logits, shared.status_logits, atol=1e-6)

    def test_visual_row_gradients_match_duplicated_visual(self):
        head = _head()
        with torch.no_grad():  # zero-initialized pos bias would hide its gradient path
            head.attention.pos_row.normal_()
            head.attention.pos_col.normal_()
        grads = []
        for pick in ("dup", "shared"):
            head.zero_grad()
            anchor, visual, dup, shared = self._duplicated_and_shared(head, requires_grad=True)
            out = dup if pick == "dup" else shared
            (out.bbox_logits.sum() + out.status_logits.sum()).backward()
            grads.append(
                [anchor.grad.clone(), visual.grad.clone()]
                + [p.grad.clone() for p in head.parameters()]
            )
        for a, b in zip(*grads, strict=True):
            assert torch.allclose(a, b, atol=1e-5)

    def test_visual_row_masks_each_row_by_its_own_grid(self):
        head = _head()
        anchor, visual = _anchor(5), _visual(16, b=2)
        junk = visual.clone()
        junk[1, 4:] = 1000.0  # row 1 has 4 packed steps; the rest is padding
        out = head(anchor, visual, self._GRIDS, visual_row=self._ROWS)
        out_junk = head(anchor, junk, self._GRIDS, visual_row=self._ROWS)
        assert torch.allclose(out.bbox_logits, out_junk.bbox_logits, atol=1e-5)

    @pytest.mark.parametrize(
        "rows",
        [
            torch.tensor([0, 1, 2, 0, 1]),  # out of range
            torch.tensor([0, -1, 0, 0, 1]),  # negative
            torch.tensor([0, 1, 0, 0]),  # wrong length
            torch.tensor([[0, 1, 0, 0, 1]]),  # not 1-D
            torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0]),  # not integer
        ],
    )
    def test_invalid_visual_row_rejected(self, rows):
        with pytest.raises(ValueError):
            _head()(_anchor(5), _visual(16, b=2), self._GRIDS, visual_row=rows)


# --------------------------------------------------------------------------
# decode_bbox: sigmoid·10⁶ -> int (cx, cy, w, h) -> [x1, y1, x2, y2)
# --------------------------------------------------------------------------


class TestDecodeBbox:
    def test_zero_logits_center_full_box(self):
        boxes = decode_bbox(torch.zeros(3, 4))
        assert boxes.dtype == torch.long
        assert boxes.tolist() == [
            [250_000, 250_000, 750_000, 750_000]
        ] * 3

    def test_positive_saturation_full_page(self):
        boxes = decode_bbox(torch.full((1, 4), 30.0))
        assert boxes.tolist() == [[0, 0, PPM_MAX, PPM_MAX]]

    def test_negative_saturation_clamped_to_one_ppm(self):
        boxes = decode_bbox(torch.full((1, 4), -30.0))
        assert boxes.tolist() == [[0, 0, 1, 1]]

    def test_center_clamped_to_page_edges(self):
        # (cx, cy, w, h) = (0, 0, 100, 200): the center sits on the page
        # edge, so x1/y1 must clamp to 0 instead of going negative.
        logits = torch.tensor(
            [
                [torch.logit(torch.tensor(0.0)), torch.logit(torch.tensor(0.0)),
                 torch.logit(torch.tensor(1e-4)), torch.logit(torch.tensor(2e-4))]
            ]
        )
        assert decode_bbox(logits).tolist() == [[0, 0, 100, 200]]
        # And the opposite corner: (cx, cy) = (10⁶, 10⁶) clamps the top
        # edge down — x1 against PPM_MAX - w = 999 900, y1 against
        # PPM_MAX - h = 999 800 (the size, not the center, decides).
        logits = torch.tensor(
            [
                [float("inf"), float("inf"),
                 torch.logit(torch.tensor(1e-4)), torch.logit(torch.tensor(2e-4))]
            ]
        )
        assert decode_bbox(logits).tolist() == [
            [999_900, 999_800, PPM_MAX, PPM_MAX]
        ]

    def test_decode_always_codec_legal(self):
        # The decoder must never hand the codec a degenerate or out-of-range
        # box: every decoded row is half-open with strictly positive area.
        gen = torch.Generator().manual_seed(7)
        logits = torch.randn(500, 4, generator=gen) * 6.0
        boxes = decode_bbox(logits)
        assert boxes.dtype == torch.long
        for row in boxes.tolist():
            _validate_bbox(row)  # raises ValueError on any violation


# --------------------------------------------------------------------------
# Status vocabulary (design §5.2 / Q6: three trained classes, no fourth)
# --------------------------------------------------------------------------


class TestStatusVocabulary:
    def test_vocabulary_exact(self):
        assert STATUS_VOCABULARY == (
            "region",
            "abstain_not_visible",
            "abstain_container",
        )
        assert STATUS_COUNT == 3

    def test_status_logits_have_one_logit_per_class(self):
        out = _head()(_anchor(), _visual(), _GRID_8X8)
        assert out.status_logits.shape[1] == len(STATUS_VOCABULARY)


# --------------------------------------------------------------------------
# Fail-closed geometry validation
# --------------------------------------------------------------------------


class TestInvalidGeometry:
    def _forward(self, anchor, visual, grid):
        return _head()(anchor, visual, grid)

    def test_anchor_must_be_2d(self):
        with pytest.raises(ValueError):
            self._forward(_anchor().reshape(-1), _visual(), _GRID_8X8)

    def test_anchor_wrong_hidden_dim(self):
        with pytest.raises(ValueError):
            self._forward(torch.randn(2, 33), _visual(), _GRID_8X8)

    def test_anchor_must_be_float(self):
        with pytest.raises(ValueError):
            self._forward(_anchor().long(), _visual(), _GRID_8X8)

    def test_visual_must_be_3d(self):
        with pytest.raises(ValueError):
            self._forward(_anchor(), _visual().reshape(2, -1), _GRID_8X8)

    def test_visual_wrong_hidden_dim(self):
        with pytest.raises(ValueError):
            self._forward(_anchor(), torch.randn(2, 16, 33), _GRID_8X8)

    def test_visual_empty_rejected(self):
        with pytest.raises(ValueError):
            self._forward(_anchor(), torch.randn(2, 0, _D), _GRID_8X8)

    def test_anchor_visual_batch_mismatch(self):
        with pytest.raises(ValueError):
            self._forward(_anchor(2), _visual(16, b=3), _GRID_8X8)

    def test_grid_must_be_2d(self):
        with pytest.raises(ValueError):
            self._forward(_anchor(), _visual(), _GRID_8X8.squeeze(0))  # (3,)

    def test_grid_batch_mismatch(self):
        # (1, 3) broadcasts; a row count that is neither 1 nor the batch
        # is a fail-closed error.
        with pytest.raises(ValueError):
            self._forward(
                _anchor(2),
                _visual(b=2),
                torch.tensor([[1, 8, 8], [1, 8, 8], [1, 8, 8]]),
            )

    def test_grid_must_be_integer(self):
        with pytest.raises(ValueError):
            self._forward(
                _anchor(), _visual(), _GRID_8X8.unsqueeze(0).float()
            )

    def test_grid_t_must_be_one(self):
        with pytest.raises(ValueError):
            self._forward(
                _anchor(), _visual(), torch.tensor([[2, 8, 8]])
            )

    def test_grid_rows_per_row_inconsistent_t(self):
        with pytest.raises(ValueError):
            self._forward(
                _anchor(), _visual(), torch.tensor([[1, 8, 8], [2, 8, 8]])
            )

    @pytest.mark.parametrize("grid", [[1, 7, 8], [1, 8, 9], [1, 0, 8], [1, 8, 0]])
    def test_grid_dimensions_invalid(self, grid):
        with pytest.raises(ValueError):
            self._forward(_anchor(), _visual(), torch.tensor(grid))

    def test_negative_grid_rejected(self):
        with pytest.raises(ValueError):
            self._forward(_anchor(), _visual(), torch.tensor([[-1, 8, 8]]))

    def test_packed_steps_exceed_visual_length(self):
        # (1, 64, 64) -> 32x32 merged -> 1024 packed steps > 16 available.
        with pytest.raises(ValueError):
            self._forward(
                _anchor(), _visual(), torch.tensor([[1, 64, 64]])
            )
