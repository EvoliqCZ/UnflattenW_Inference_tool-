"""Free-running NodeVisualAligner region decoding."""

from __future__ import annotations

import pytest

from unflatten.model.node_lifecycle import NodeState
from unflatten.model.node_visual_aligner import NodeVisualAlignerHead, NodeVisualAlignerOutput
from unflatten.model.region_codec import PPM_MAX
from unflatten.model.region_decode import decode_regions

torch = pytest.importorskip("torch")


def test_decode_regions_emits_one_closed_hypothesis_per_anchor() -> None:
    torch.manual_seed(0)
    head = NodeVisualAlignerHead(d_model=4, d_align=4, num_heads=2)
    nodes = (
        NodeState("opened", "opened_node", "paragraph", None, anchor=torch.ones(4)),
        NodeState("unanchored", "opened_node", "section", None),
    )
    predictions = decode_regions(
        head,
        nodes,
        visual_hidden=torch.ones(3, 4),
        image_grid_thw=torch.tensor([[1, 2, 6]]),
    )
    assert len(predictions) == 1
    prediction = predictions[0]
    assert prediction.local_node_id == "opened"
    assert prediction.node_type == "paragraph"
    assert prediction.alignment_status in {"region", "abstain_not_visible", "abstain_container"}
    if prediction.alignment_status == "region":
        assert prediction.regions[0].continuation == "complete"
    else:
        assert prediction.regions == ()


def test_abstained_node_emits_no_region() -> None:
    head = NodeVisualAlignerHead(d_model=4, d_align=4, num_heads=2)
    with torch.no_grad():
        head.status_head.weight.zero_()
        head.status_head.bias.copy_(torch.tensor([-10.0, 10.0, 0.0]))
    prediction = decode_regions(
        head,
        (NodeState("n", "opened_node", "paragraph", None, anchor=torch.ones(4)),),
        visual_hidden=torch.ones(3, 4),
        image_grid_thw=torch.tensor([[1, 2, 6]]),
    )[0]
    assert prediction.alignment_status == "abstain_not_visible"
    assert prediction.regions == ()


def test_decode_regions_is_inference_only_after_s4_unfreezes_aligner() -> None:
    """Inference tensors from the decoder must never enter an autograd save."""
    head = NodeVisualAlignerHead(d_model=4, d_align=4, num_heads=2).requires_grad_(True)
    with torch.inference_mode():
        retained_visual = torch.ones(3, 4)
    with torch.enable_grad():
        predictions = decode_regions(
            head,
            (NodeState("n", "opened_node", "paragraph", None, anchor=torch.ones(4)),),
            visual_hidden=retained_visual,
            image_grid_thw=torch.tensor([[1, 2, 6]]),
        )
    assert len(predictions) == 1
    assert all(parameter.requires_grad for parameter in head.parameters())


@pytest.mark.parametrize("steps", [2, 4])
def test_decode_refuses_retained_visual_rows_not_exactly_the_page_grid(steps: int) -> None:
    head = NodeVisualAlignerHead(d_model=4, d_align=4, num_heads=2)
    with pytest.raises(ValueError, match="does not exactly match decoded grid"):
        decode_regions(
            head,
            (NodeState("n", "opened_node", "paragraph", None, anchor=torch.ones(4)),),
            visual_hidden=torch.ones(steps, 4),
            image_grid_thw=torch.tensor([[1, 2, 6]]),
        )


def test_decode_regions_shares_one_visual_row_across_anchors(monkeypatch) -> None:
    """25.9.: the interim decode of checkpoint 27 915 ran out of GPU memory in
    the aligner -- every anchored node got its own keys/values over the whole
    visual span. The page's span goes in ONCE, `visual_row` maps each anchor
    to it, and the hypotheses equal the per-anchor forward's."""
    torch.manual_seed(0)
    head = NodeVisualAlignerHead(d_model=8, d_align=8, num_heads=2)
    nodes = tuple(
        NodeState(f"n{i}", "opened_node", "paragraph", None, anchor=torch.randn(8))
        for i in range(5)
    )
    visual = torch.randn(12, 8)
    grid = torch.tensor([[1, 6, 8]])
    captured = {}
    forward = head.forward

    def capture(anchor, visual_hidden, grid_thw, **kwargs):
        captured["rows"] = visual_hidden.shape[0]
        captured["visual_row"] = kwargs.get("visual_row")
        return forward(anchor, visual_hidden, grid_thw, **kwargs)

    reference = head(
        torch.stack([n.anchor for n in nodes]), visual.unsqueeze(0).expand(5, -1, -1), grid
    )
    monkeypatch.setattr(head, "forward", capture)
    predictions = decode_regions(head, nodes, visual_hidden=visual, image_grid_thw=grid)
    assert captured["rows"] == 1
    assert captured["visual_row"].tolist() == [0, 0, 0, 0, 0]
    expected = torch.softmax(reference.status_logits, dim=-1).argmax(dim=-1).tolist()
    statuses = ("region", "abstain_not_visible", "abstain_container")
    assert [
        p.alignment_status if p.alignment_status != "abstain_degenerate" else "region"
        for p in predictions
    ] == [statuses[i] for i in expected]


class _FixedOutputHead:
    """A head whose forward ignores its inputs: the test controls the logits."""

    def __init__(self, bbox_logits, status_logits) -> None:
        self._output = NodeVisualAlignerOutput(bbox_logits=bbox_logits, status_logits=status_logits)

    def __call__(self, anchor, visual_hidden, grid_thw, **kwargs) -> NodeVisualAlignerOutput:
        return self._output


def test_region_confidence_is_status_softmax_and_ignores_bbox_quality() -> None:
    """Handoff 2026-09-26 §7/§10: `confidence_ppm` is the softmax of the
    status logits alone. Two decodes with identical status logits and
    different boxes carry the same confidence, so a confidence threshold
    says nothing about where the box is (no IoU certificate)."""
    status_logits = torch.tensor([[4.0, -2.0, -2.0]])
    nodes = (NodeState("n", "opened_node", "inline_image", None, anchor=torch.ones(4)),)

    def decode(bbox_logits):
        return decode_regions(
            _FixedOutputHead(bbox_logits, status_logits),
            nodes,
            visual_hidden=torch.ones(3, 4),
            image_grid_thw=torch.tensor([[1, 2, 6]]),
        )[0]

    centred = decode(torch.tensor([[0.0, 0.0, 0.0, 0.0]]))
    corner = decode(torch.tensor([[-3.0, -3.0, -2.0, -2.0]]))

    assert centred.alignment_status == corner.alignment_status == "region"
    assert centred.regions[0].bbox_ppm != corner.regions[0].bbox_ppm
    assert centred.confidence_ppm == corner.confidence_ppm
    expected = int(round(float(torch.softmax(status_logits, dim=-1)[0, 0]) * PPM_MAX))
    assert centred.confidence_ppm == expected
