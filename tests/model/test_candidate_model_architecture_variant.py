"""W6-1 (DEC-047): `CandidateArchitectureVariant` wiring inside
`QwenDenseCandidateModel`.

Every assertion here runs on `candidate_loader.build_stub_qwen_candidate`
(fast, offline, deterministic, CPU-only) -- no gradient runs, matching
DEC-047 condition 5.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.model.reasoning.conftest import FixtureReasoningModule  # noqa: E402
from unflatten.model.candidate_architecture_variant import (  # noqa: E402
    CandidateArchitectureVariant,
    ExpertAdapterVariant,
    PostEncoderCompressorVariant,
    ReasoningVariant,
)
from unflatten.model.candidate_loader import build_stub_qwen_candidate  # noqa: E402
from unflatten.model.candidate_model import (  # noqa: E402
    QwenDenseCandidateModel,
    TeacherForcedBatch,
)
from unflatten.model.composite_vocab import packed_ranges  # noqa: E402
from unflatten.model.reasoning import registry as reasoning_registry  # noqa: E402
from unflatten.model.sparse_expert_adapter.manifest import (  # noqa: E402
    ExpertRole,
    SparseExpertAdapterManifest,
)
from unflatten.model.visual_compression.adaptive_v0 import (  # noqa: E402
    AdaptiveVisualMemoryPolicy,
)

_VISUAL_DIM = 6
_D_MODEL = 8
_QWEN_VOCAB_SIZE = 12
_SEED = 0

#: Pinned literal, captured on master (pre-W6-1) via
#: `sorted(model.state_dict().keys())` -- see this test module's own
#: `test_default_variant_state_dict_key_hash_matches_pre_variant_pin`
#: docstring for how it was captured. If a FUTURE, unrelated change to the
#: dense candidate legitimately moves this hash, re-capture it the same way
#: on a commit that does NOT touch `candidate_architecture_variant.py`.
_PRE_VARIANT_STATE_DICT_KEY_COUNT = 991
_PRE_VARIANT_STATE_DICT_KEY_HASH = (
    "89da1d4ebbaa0f82acf01af186a7cc49e1a2912ae18ec86777d882fdcc9cec83"
)

_SPEC_ID = "reasoning.fixture_family.v0"


@pytest.fixture(autouse=True)
def _clean_reasoning_registry():
    reasoning_registry._unregister_all_for_tests()
    yield
    reasoning_registry._unregister_all_for_tests()


def _candidate():
    return build_stub_qwen_candidate(
        visual_hidden_size=_VISUAL_DIM,
        hidden_size=_D_MODEL,
        vocab_size=_QWEN_VOCAB_SIZE,
        seed=_SEED,
    )


def _build_model(candidate, ranges, variant=None):
    torch.manual_seed(_SEED + 1)
    return QwenDenseCandidateModel(
        decode=candidate.decode,
        inject_visual=candidate.inject_visual,
        visual_dim=_VISUAL_DIM,
        d_model=_D_MODEL,
        ranges=ranges,
        qwen_embedding_weight=candidate.embed_tokens.weight,
        qwen_lm_head_weight=candidate.lm_head_weight,
        variant=variant,
    )


def _one_page_batch(candidate, ranges, *, visual_tokens=3):
    torch.manual_seed(7)
    visual_features = torch.randn(1, visual_tokens, _VISUAL_DIM)
    image_placeholder_id = ranges.qwen_start + candidate.image_token_id
    composite_input_ids = torch.full((1, visual_tokens), image_placeholder_id, dtype=torch.long)
    composite_attention_mask = torch.ones(1, visual_tokens, dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 1, visual_tokens]])
    return TeacherForcedBatch(
        visual_features=visual_features,
        composite_input_ids=composite_input_ids,
        composite_attention_mask=composite_attention_mask,
        image_grid_thw=image_grid_thw,
    )


def _sparse_manifest(**overrides) -> SparseExpertAdapterManifest:
    kwargs = dict(
        d_model=_D_MODEL,
        hidden_multiplier=4,  # DenseExpertAdapter's own default -- from_dense requires a match.
        layers=1,
        dropout=0.0,
        top_k=1,
        alpha_shared=1.0,
        specialist_roles=(ExpertRole("e0", "table_grid"),),
        insertion_point="node_level_bank",
    )
    kwargs.update(overrides)
    return SparseExpertAdapterManifest(**kwargs)


class TestDefaultVariantIsUnchanged:
    def test_state_dict_key_hash_matches_pre_variant_pin(self):
        """Captured on master (pre-W6-1) with:
        `sorted(model.state_dict().keys())` -> `hashlib.sha256("\\n".join(keys))`
        for this exact stub-candidate construction -- proves the default
        variant's module tree is byte-identical, so an existing checkpoint
        (e.g. v15b) still strict-loads into this model unchanged."""
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = _build_model(candidate, ranges, variant=None)
        keys = sorted(model.state_dict().keys())
        assert len(keys) == _PRE_VARIANT_STATE_DICT_KEY_COUNT
        digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
        assert digest == _PRE_VARIANT_STATE_DICT_KEY_HASH

    def test_none_and_default_instance_variant_give_identical_forward(self):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model_none = _build_model(candidate, ranges, variant=None)
        model_default = _build_model(candidate, ranges, variant=CandidateArchitectureVariant())
        model_none.eval()
        model_default.eval()
        batch = _one_page_batch(candidate, ranges)
        assert torch.equal(model_none(batch), model_default(batch))

    def test_default_variant_sparse_and_compressor_slots_are_none(self):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = _build_model(candidate, ranges)
        assert model.sparse_adapter is None
        assert model.sparse_reasoning_adapter is None
        assert model.post_encoder_compressor_module is None


class TestSparseExpertAdapterVariant:
    def test_step0_model_output_equals_dense_model_exactly(self):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        dense_model = _build_model(candidate, ranges, variant=None)
        sparse_model = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                expert_adapter=ExpertAdapterVariant(
                    mode="sparse", sparse_manifest=_sparse_manifest()
                )
            ),
        )
        dense_model.eval()
        sparse_model.eval()
        batch = _one_page_batch(candidate, ranges)
        assert torch.equal(dense_model(batch), sparse_model(batch))

    def test_sparse_adapter_is_built_from_the_models_own_dense_adapter(self):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        model = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                expert_adapter=ExpertAdapterVariant(
                    mode="sparse", sparse_manifest=_sparse_manifest()
                )
            ),
        )
        assert model.sparse_adapter is not None
        for (_, dense_param), (_, shared_param) in zip(
            model.dense_adapter.layers.named_parameters(),
            model.sparse_adapter.shared_expert.blocks.named_parameters(),
        ):
            assert torch.equal(dense_param, shared_param)

    def test_dense_checkpoint_warm_starts_the_sparse_arm(self):
        """A dense-shaped checkpoint loads into the dense-shaped parts (here:
        `dense_adapter` itself, since `SparseExpertAdapter.from_dense` is
        built from exactly that module), and the resulting sparse model's
        step-0 output still equals a dense model trained from that same
        checkpoint."""
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        trained_dense = _build_model(candidate, ranges, variant=None)
        with torch.no_grad():
            for param in trained_dense.dense_adapter.parameters():
                param.add_(1.0)  # simulate a "trained" checkpoint, away from init
        checkpoint_state = trained_dense.dense_adapter.state_dict()

        fresh_dense = _build_model(candidate, ranges, variant=None)
        fresh_dense.dense_adapter.load_state_dict(checkpoint_state)

        sparse_model = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                expert_adapter=ExpertAdapterVariant(
                    mode="sparse", sparse_manifest=_sparse_manifest()
                )
            ),
        )
        sparse_model.dense_adapter.load_state_dict(checkpoint_state)
        sparse_model.sparse_adapter.shared_expert.blocks.load_state_dict(
            sparse_model.dense_adapter.layers.state_dict()
        )

        fresh_dense.eval()
        sparse_model.eval()
        batch = _one_page_batch(candidate, ranges)
        assert torch.equal(fresh_dense(batch), sparse_model(batch))


class TestReasoningVariant:
    def test_reasoning_requires_sparse_expert_adapter(self):
        with pytest.raises(Exception, match="sparse"):
            CandidateArchitectureVariant(
                reasoning=ReasoningVariant(enabled=True, spec_id=_SPEC_ID, attach_point="token")
            )

    def test_step0_reasoning_on_equals_reasoning_off(self):
        reasoning_registry.register(_SPEC_ID, lambda: FixtureReasoningModule(d_model=_D_MODEL))
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        manifest = _sparse_manifest()
        sparse_off = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                expert_adapter=ExpertAdapterVariant(mode="sparse", sparse_manifest=manifest)
            ),
        )
        sparse_on = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                expert_adapter=ExpertAdapterVariant(mode="sparse", sparse_manifest=manifest),
                reasoning=ReasoningVariant(
                    enabled=True, spec_id=_SPEC_ID, attach_point="token"
                ),
            ),
        )
        sparse_off.eval()
        sparse_on.eval()
        batch = _one_page_batch(candidate, ranges)
        assert torch.equal(sparse_off(batch), sparse_on(batch))


class TestPostEncoderCompressorVariant:
    def test_step0_adaptive_v0_equals_bypass(self):
        candidate = _candidate()
        ranges = packed_ranges(_QWEN_VOCAB_SIZE)
        bypass_model = _build_model(candidate, ranges, variant=None)
        policy = AdaptiveVisualMemoryPolicy(
            policy_version="test-v0",
            retention_ratio={
                "protected": 1,
                "high": 2,
                "medium": 2,
                "low": 2,
                "uncertain": 2,
            },
        )
        adaptive_model = _build_model(
            candidate,
            ranges,
            variant=CandidateArchitectureVariant(
                post_encoder_compressor=PostEncoderCompressorVariant(
                    profile="adaptive_v0", policy=policy
                )
            ),
        )
        bypass_model.eval()
        adaptive_model.eval()
        batch = _one_page_batch(candidate, ranges)
        assert torch.equal(bypass_model(batch), adaptive_model(batch))


class TestPreEncoderCompressorVariant:
    """`pre_encoder_compressor` acts BEFORE the vision encoder -- outside
    `QwenDenseCandidateModel`'s own input contract (it starts from an
    already-computed `visual_features` tensor). This config slot is data
    only; `build()` constructs the profile directly, matching
    `visual_compression.pre_encoder`'s own step-0 identity proof."""

    def test_default_variant_builds_the_bypass_compressor(self):
        from unflatten.model.visual_compression.pre_encoder import BypassPreEncoderCompressor

        compressor = CandidateArchitectureVariant().pre_encoder_compressor.build()
        assert isinstance(compressor, BypassPreEncoderCompressor)


#: Dormant stage trainers (DEC-047) that construct a variant arm. Adding one here
#: is a deliberate review step: the module must gate every gradient path behind
#: a stage ratification record.
_STAGE_TRAINERS_ALLOWED_TO_BUILD_ARMS = ("s6_train.py",)

# Explicit inference-only conversion; it freezes the model and does not run an optimizer.
_NO_GRADIENT_CONVERSION_MODULES = ("step0_conversion.py",)

#: RFC007 -- the ONE
#: exception for production paths: the v16 dense fine-tune (`s4_train`) and
#: the runtime (`candidate_runtime`) may build the level router, but only
#: through `level_router/variant_switch.py`, and only in the exact shape
#: `variant=level_router_variant(...)`, which is `None` (today's model)
#: unless a frozen manifest / a checkpoint names a ratified router policy.
#: `variant_switch.py` is the only new module allowed to import the config.
_LEVEL_ROUTER_SWITCH_MODULE = "variant_switch.py"
_PRODUCTION_PATHS_ALLOWED_THE_LEVEL_ROUTER_SWITCH = ("s4_train.py", "candidate_runtime.py")
_LEVEL_ROUTER_SWITCH_CALL = re.compile(r"variant=level_router_variant\(")


class TestNoProductionReferencesTheVariant:

    def test_no_production_construction_passes_a_variant_keyword(self):
        """A cruder, independent check: no `QwenDenseCandidateModel(...)`
        call site outside `candidate_model.py` and this test package uses
        the `variant=` keyword."""
        repo_root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            ["grep", "-rl", "QwenDenseCandidateModel(", "--include=*.py", str(repo_root / "src")],
            capture_output=True,
            text=True,
        )
        call_sites = [line for line in result.stdout.splitlines() if line.strip()]
        for path in call_sites:
            if Path(path).name in {"candidate_model.py", *_STAGE_TRAINERS_ALLOWED_TO_BUILD_ARMS}:
                continue
            text = Path(path).read_text(encoding="utf-8")
            if Path(path).name in _PRODUCTION_PATHS_ALLOWED_THE_LEVEL_ROUTER_SWITCH:
                # every `variant=` must be the RFC007 switch call, nothing else
                switch_calls = len(_LEVEL_ROUTER_SWITCH_CALL.findall(text))
                assert text.count("variant=") == switch_calls == 1, (
                    f"{path} may pass variant= only as variant=level_router_variant(...)"
                )
                continue
            assert "variant=" not in text, f"{path} passes variant= to QwenDenseCandidateModel"

    def test_level_router_switch_is_none_without_a_policy(self):
        """The production exception above is byte-neutral by construction:
        no policy -> `None` -> today's dense model."""
        from unflatten.model.level_router.variant_switch import level_router_variant

        assert level_router_variant(None) is None
