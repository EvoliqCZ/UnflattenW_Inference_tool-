"""Real stub-model conversion, strict reload and failure-before-activation checks."""

from __future__ import annotations

import hashlib
import importlib
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from unflatten.model.candidate_loader import build_stub_qwen_candidate
from unflatten.model.candidate_model import QwenDenseCandidateModel, TeacherForcedBatch
from unflatten.model.composite_vocab import packed_ranges
from unflatten.model.hashing import domain_hash
from unflatten.model.sparse_expert_adapter.manifest import ExpertRole, SparseExpertAdapterManifest

SOURCE = {
    "checkpoint_id": "ckpt_" + "a" * 64,
    "checkpoint_sha256": "sha256:" + "b" * 64,
    "visual_feature_tap": "pooler_output",
}


def _api():
    return importlib.import_module("unflatten.model.sparse_expert_adapter.step0_conversion")


def _model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        candidate = build_stub_qwen_candidate(
            visual_hidden_size=6, hidden_size=8, vocab_size=12, seed=3
        )
        ranges = packed_ranges(12)
        model = QwenDenseCandidateModel(
            decode=candidate.decode,
            inject_visual=candidate.inject_visual,
            visual_dim=6,
            d_model=8,
            ranges=ranges,
            qwen_embedding_weight=candidate.embed_tokens.weight,
            qwen_lm_head_weight=candidate.lm_head_weight,
            dense_adapter_layers=2,
        ).eval()
        model._conversion_test_candidate = candidate
        batch = TeacherForcedBatch(
            visual_features=torch.randn(1, 4, 6),
            composite_input_ids=torch.tensor(
                [[ranges.qwen_start + candidate.image_token_id] * 4 + [ranges.qwen_start + 1]]
            ),
            composite_attention_mask=torch.ones(1, 5, dtype=torch.long),
            image_grid_thw=torch.tensor([[1, 1, 4]]),
        )
    return model, batch


def _manifest():
    return SparseExpertAdapterManifest(
        d_model=8,
        hidden_multiplier=4,
        layers=2,
        dropout=0.0,
        top_k=1,
        alpha_shared=1.0,
        specialist_roles=(
            ExpertRole("structure", "structure_flow"),
            ExpertRole("text", "text_ocr"),
        ),
        insertion_point="adapter_stack",
    )


def _save(model, path):
    return _api().save_step0_conversion(
        model,
        path,
        source_identity=SOURCE,
        candidate=model._conversion_test_candidate,
        manifest=_manifest(),
        seed=41,
    )


def _rewrite_weights(path, change):
    """Make a content-consistent but semantically invalid overlay, not just a bad checksum."""
    weights = load_file(str(path / "adapter.safetensors"))
    change(weights)
    save_file(weights, str(path / "adapter.safetensors"))
    doc = json.loads((path / "conversion.json").read_text())
    doc["weights_sha256"] = (
        "sha256:" + hashlib.sha256((path / "adapter.safetensors").read_bytes()).hexdigest()
    )
    doc.pop("artifact_hash")
    doc["artifact_hash"] = domain_hash("unflatten.moe-step0-conversion/v1", doc)
    (path / "conversion.json").write_text(json.dumps(doc))


def test_roundtrip_preserves_common_weights_logits_and_activates_sparse(tmp_path):
    model, batch = _model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.inference_mode():
        expected = model(batch).clone()
    document = _save(model, tmp_path / "overlay")
    assert model.sparse_adapter is None
    assert model.architecture_variant.expert_adapter.mode == "dense"
    loaded = _api().load_step0_conversion(
        model,
        tmp_path / "overlay",
        source_identity=SOURCE,
        candidate=model._conversion_test_candidate,
    )
    assert loaded["artifact_hash"] == document["artifact_hash"]
    assert loaded["training_ready"] is False
    assert model.architecture_variant.expert_adapter.mode == "sparse"
    assert not any(p.requires_grad for p in model.parameters())
    assert not model.training
    calls = []
    hook = model.sparse_adapter.register_forward_hook(lambda *_: calls.append(True))
    with torch.inference_mode():
        actual = model(batch)
    hook.remove()
    assert calls
    assert torch.equal(actual, expected)
    for name, weight in before.items():
        assert torch.equal(model.state_dict()[name], weight), name
    assert set(p.name for p in (tmp_path / "overlay").iterdir()) == {
        "conversion.json",
        "adapter.safetensors",
    }


def test_save_preserves_rng_and_copies_trained_specialist_internals(tmp_path):
    model, _ = _model()
    rng_before = torch.random.get_rng_state().clone()
    _save(model, tmp_path / "overlay")
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    state = load_file(str(tmp_path / "overlay/adapter.safetensors"))
    assert torch.equal(
        state["specialists.0.blocks.0.up.weight"], model.dense_adapter.layers[0].up.weight
    )
    assert torch.count_nonzero(state["specialists.0.blocks.0.down.weight"]) == 0
    assert torch.count_nonzero(state["specialists.1.blocks.1.down.bias"]) == 0


def test_modified_common_base_is_rejected_before_activation(tmp_path):
    model, _ = _model()
    _save(model, tmp_path / "overlay")
    with torch.no_grad():
        next(model.composite_head.parameters()).add_(0.01)
    with pytest.raises(ValueError, match="source model"):
        _api().load_step0_conversion(
            model,
            tmp_path / "overlay",
            source_identity=SOURCE,
            candidate=model._conversion_test_candidate,
        )
    assert model.sparse_adapter is None


def test_modified_frozen_nonpersistent_weight_is_rejected(tmp_path):
    model, _ = _model()
    _save(model, tmp_path / "overlay")
    with torch.no_grad():
        model.composite_head.qwen_lm_head_weight.add_(0.01)
    with pytest.raises(ValueError, match="source model"):
        _api().load_step0_conversion(
            model,
            tmp_path / "overlay",
            source_identity=SOURCE,
            candidate=model._conversion_test_candidate,
        )
    assert model.sparse_adapter is None


def test_modified_external_frozen_decoder_is_rejected(tmp_path):
    model, batch = _model()
    _save(model, tmp_path / "overlay")
    with torch.inference_mode():
        before = model(batch).clone()
        candidate = model._conversion_test_candidate
        weight = next(v for k, v in candidate.named_parameters.items() if "language_model" in k)
        weight.add_(0.1)
        assert not torch.equal(before, model(batch))
    with pytest.raises(ValueError, match="source model"):
        _api().load_step0_conversion(
            model,
            tmp_path / "overlay",
            source_identity=SOURCE,
            candidate=model._conversion_test_candidate,
        )
    assert model.sparse_adapter is None


def test_changed_image_token_configuration_is_rejected(tmp_path):
    model, _ = _model()
    _save(model, tmp_path / "overlay")
    model.image_token_id = 7
    with pytest.raises(ValueError, match="source model"):
        _api().load_step0_conversion(
            model,
            tmp_path / "overlay",
            source_identity=SOURCE,
            candidate=model._conversion_test_candidate,
        )
    assert model.sparse_adapter is None


def test_changed_deepstack_configuration_is_rejected(tmp_path):
    model, _ = _model()
    _save(model, tmp_path / "overlay")
    model.deepstack = True
    with pytest.raises(ValueError, match="source model"):
        _api().load_step0_conversion(
            model,
            tmp_path / "overlay",
            source_identity=SOURCE,
            candidate=model._conversion_test_candidate,
        )
    assert model.sparse_adapter is None


def test_changed_source_identity_is_rejected_before_activation(tmp_path):
    model, _ = _model()
    _save(model, tmp_path / "overlay")
    wrong = {**SOURCE, "checkpoint_sha256": "sha256:" + "c" * 64}
    with pytest.raises(ValueError, match="source identity"):
        _api().load_step0_conversion(
            model,
            tmp_path / "overlay",
            source_identity=wrong,
            candidate=model._conversion_test_candidate,
        )
    assert model.sparse_adapter is None


def test_misdeclared_visual_source_cannot_be_saved(tmp_path):
    model, _ = _model()
    wrong = {**SOURCE, "visual_feature_tap": "pooler_output+deepstack:5,11,17"}
    with pytest.raises(ValueError, match="source model"):
        _api().save_step0_conversion(
            model,
            tmp_path / "overlay",
            source_identity=wrong,
            candidate=model._conversion_test_candidate,
            manifest=_manifest(),
            seed=41,
        )
    assert not (tmp_path / "overlay").exists()


def test_existing_destination_is_never_overwritten(tmp_path):
    model, _ = _model()
    path = tmp_path / "overlay"
    _save(model, path)
    before = (path / "conversion.json").read_bytes()
    with pytest.raises(FileExistsError):
        _save(model, path)
    assert (path / "conversion.json").read_bytes() == before


def test_corrupt_weights_are_rejected_before_activation(tmp_path):
    model, _ = _model()
    path = tmp_path / "overlay"
    _save(model, path)
    with (path / "adapter.safetensors").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="weights checksum"):
        _api().load_step0_conversion(
            model, path, source_identity=SOURCE, candidate=model._conversion_test_candidate
        )
    assert model.sparse_adapter is None


@pytest.mark.parametrize(
    "mutation", ["missing", "extra", "nonzero", "nonfinite", "dtype", "shared"]
)
def test_semantically_invalid_expert_weights_are_rejected(tmp_path, mutation):
    model, _ = _model()
    path = tmp_path / "overlay"
    _save(model, path)

    def change(state):
        key = "specialists.0.blocks.0.down.weight"
        if mutation == "missing":
            state.pop(key)
        elif mutation == "extra":
            state["undeclared.weight"] = torch.ones(1)
        elif mutation == "nonzero":
            state[key].fill_(0.01)
        elif mutation == "nonfinite":
            state["router.linear.weight"].fill_(float("nan"))
        elif mutation == "dtype":
            state[key] = state[key].double()
        else:
            state["shared_expert.blocks.0.up.weight"].add_(0.01)

    _rewrite_weights(path, change)
    with pytest.raises(ValueError):
        _api().load_step0_conversion(
            model, path, source_identity=SOURCE, candidate=model._conversion_test_candidate
        )
    assert model.sparse_adapter is None


def test_sparse_branch_remains_live_after_step_zero(tmp_path):
    model, batch = _model()
    _save(model, tmp_path / "overlay")
    _api().load_step0_conversion(
        model,
        tmp_path / "overlay",
        source_identity=SOURCE,
        candidate=model._conversion_test_candidate,
    )
    with torch.inference_mode():
        before = model(batch).clone()
        for specialist in model.sparse_adapter.specialists:
            specialist.blocks[-1].down.bias.fill_(0.1)
        after = model(batch)
    assert not torch.equal(before, after)


def test_invalid_manifest_fails_without_creating_destination(tmp_path):
    model, _ = _model()
    wrong = SparseExpertAdapterManifest(
        d_model=16,
        hidden_multiplier=4,
        layers=2,
        dropout=0.0,
        top_k=1,
        alpha_shared=1.0,
        specialist_roles=(ExpertRole("a", "text_ocr"),),
        insertion_point="adapter_stack",
    )
    with pytest.raises(ValueError):
        _api().save_step0_conversion(
            model,
            tmp_path / "overlay",
            source_identity=SOURCE,
            candidate=model._conversion_test_candidate,
            manifest=wrong,
            seed=41,
        )
    assert not (tmp_path / "overlay").exists()
