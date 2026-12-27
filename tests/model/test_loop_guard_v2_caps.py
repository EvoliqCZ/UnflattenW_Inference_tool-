"""DEC-036 loop guard v2, task T1: the frozen caps file -- lazy loader,
validation, canonical hash, profile binding and the staleness check
(`docs/plans/spec-loop-guard-v2-design.md` §3)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from unflatten.model import loop_guard_v2_caps as caps_mod  # noqa: E402
from unflatten.model.capability_profile import STANDALONE_V1_PROFILE_ID  # noqa: E402
from unflatten.model.free_running_decode import DecodeConfig, decode_free_running  # noqa: E402

from .loop_guard_v2_fixtures import (  # noqa: E402
    TARGET_IDENTITY,
    caps_payload,
    make_vocabulary,
    pack,
    use_caps,
    write_caps,
)


def test_load_loop_guard_v2_caps_valid_file_loads(tmp_path, monkeypatch) -> None:
    use_caps(monkeypatch, write_caps(tmp_path, caps_payload(text_run_cap=7, periodic_cap={6: 3})))

    caps = caps_mod.load_loop_guard_v2_caps()

    assert caps.text_run_cap == 7
    assert caps.periodic_cap[6] == 3
    assert caps.periodic_cap[1] == 2
    assert sorted(caps.periodic_cap) == list(range(1, 33))
    assert caps.close_recovery_variant == "B"
    assert caps.capability_profile_id == STANDALONE_V1_PROFILE_ID
    assert caps.sha256.startswith("sha256:")


def test_load_loop_guard_v2_caps_missing_period_raises(tmp_path, monkeypatch) -> None:
    payload = caps_payload()
    del payload["periodic_cap"]["17"]
    use_caps(monkeypatch, write_caps(tmp_path, payload))

    with pytest.raises(ValueError, match="17"):
        caps_mod.load_loop_guard_v2_caps()


def test_load_loop_guard_v2_caps_extra_period_raises(tmp_path, monkeypatch) -> None:
    payload = caps_payload()
    payload["periodic_cap"]["33"] = 1
    use_caps(monkeypatch, write_caps(tmp_path, payload))

    with pytest.raises(ValueError, match="33"):
        caps_mod.load_loop_guard_v2_caps()


@pytest.mark.parametrize("bad", [-1, 2.5, "3", True, None])
def test_load_loop_guard_v2_caps_non_integer_or_negative_cap_raises(tmp_path, monkeypatch, bad):
    payload = caps_payload()
    payload["periodic_cap"]["5"] = bad
    use_caps(monkeypatch, write_caps(tmp_path, payload))

    with pytest.raises(ValueError, match="periodic_cap"):
        caps_mod.load_loop_guard_v2_caps()


def test_load_loop_guard_v2_caps_negative_text_run_cap_raises(tmp_path, monkeypatch) -> None:
    use_caps(monkeypatch, write_caps(tmp_path, caps_payload(text_run_cap=-1)))

    with pytest.raises(ValueError, match="text_run_cap"):
        caps_mod.load_loop_guard_v2_caps()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "loop-guard-v2-caps/0"),
        ("guard", "v1"),
        ("semantics", "loop-guard-v2-semantics/0"),
        ("close_recovery_variant", "D"),
        ("period_max", 16),
    ],
)
def test_load_loop_guard_v2_caps_wrong_header_field_raises(tmp_path, monkeypatch, field, value):
    payload = caps_payload()
    payload[field] = value
    use_caps(monkeypatch, write_caps(tmp_path, payload))

    with pytest.raises(ValueError, match=field):
        caps_mod.load_loop_guard_v2_caps()


def test_load_loop_guard_v2_caps_missing_target_identity_raises(tmp_path, monkeypatch) -> None:
    payload = caps_payload()
    del payload["source"]["target_identity"]
    use_caps(monkeypatch, write_caps(tmp_path, payload))

    with pytest.raises(ValueError, match="target_identity"):
        caps_mod.load_loop_guard_v2_caps()


def test_loop_guard_v2_caps_sha256_key_reorder_and_whitespace_keep_the_hash(tmp_path) -> None:
    payload = caps_payload()
    reordered = dict(reversed(list(payload.items())))
    reordered["periodic_cap"] = dict(reversed(list(payload["periodic_cap"].items())))
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(payload, indent=1))
    b.write_text(json.dumps(reordered, separators=(",", ":")))
    assert a.read_bytes() != b.read_bytes()

    assert caps_mod.load_loop_guard_v2_caps(a).sha256 == caps_mod.load_loop_guard_v2_caps(b).sha256


@pytest.mark.parametrize(
    "edit",
    [
        lambda p: p.update(text_run_cap=p["text_run_cap"] + 1),
        lambda p: p["periodic_cap"].update({"9": p["periodic_cap"]["9"] + 1}),
        lambda p: p.update(close_recovery_variant="A"),
    ],
    ids=["text_run_cap", "periodic_cap_9", "close_recovery_variant"],
)
def test_loop_guard_v2_caps_sha256_moves_with_every_edit(tmp_path, edit) -> None:
    base = caps_payload()
    edited = caps_payload()
    edit(edited)
    h_base = caps_mod.load_loop_guard_v2_caps(write_caps(tmp_path, base, "base.json")).sha256
    h_edit = caps_mod.load_loop_guard_v2_caps(write_caps(tmp_path, edited, "edit.json")).sha256

    assert h_base != h_edit


def test_loop_guard_v2_caps_sha256_moves_with_semantics(tmp_path) -> None:
    """`semantics` sits inside the hashed object (design §3), so the hash
    names the rules as well as the numbers. The loader refuses an unknown
    value, so the hash function is exercised directly here."""
    base = caps_payload()
    edited = caps_payload()
    edited["semantics"] = "loop-guard-v2-semantics/2"

    assert caps_mod.loop_guard_v2_caps_sha256(base) != caps_mod.loop_guard_v2_caps_sha256(edited)


def test_decode_config_v2_refuses_a_non_standalone_profile(tmp_path, monkeypatch) -> None:
    use_caps(monkeypatch, write_caps(tmp_path, caps_payload()))

    with pytest.raises(ValueError, match="loop_guard"):
        DecodeConfig(capability_profile_id="s2-typed-widened-v1", loop_guard="v2")


def test_decode_config_v2_refuses_caps_measured_under_another_profile(
    tmp_path, monkeypatch
) -> None:
    use_caps(monkeypatch, write_caps(tmp_path, caps_payload(profile="s2-typed-widened-v1")))

    with pytest.raises(ValueError, match="s2-typed-widened-v1"):
        DecodeConfig(capability_profile_id=STANDALONE_V1_PROFILE_ID, loop_guard="v2")


def test_decode_config_v2_accepts_matching_caps(tmp_path, monkeypatch) -> None:
    use_caps(monkeypatch, write_caps(tmp_path, caps_payload()))

    config = DecodeConfig(capability_profile_id=STANDALONE_V1_PROFILE_ID, loop_guard="v2")

    assert config.loop_guard == "v2"


class _ScriptedModel:
    """Emits `script[i]` at step i -- enough to drive a short, legal,
    terminating decode without a real model."""

    def __init__(self, *, total: int, script: list[int]):
        self.total = total
        self.script = script
        self.step = 0

    def encode_prefix(self, batch):
        return None, torch.zeros(1, 1)

    def encode_step(self, state, new_token_id):
        self.step += 1
        return state, torch.zeros(1, 1)

    def composite_head(self, hidden):
        logits = torch.zeros(1, self.total)
        logits[0, self.script[self.step]] = 100.0
        return logits


def _decode(config: DecodeConfig):
    from unflatten.model.capability_profile import STANDALONE_V1_CAPABILITY_PROFILE
    from unflatten.model.grammar_controller import build_controller_for_profile

    vocabulary = make_vocabulary()
    controller = build_controller_for_profile(vocabulary, STANDALONE_V1_CAPABILITY_PROFILE)
    script = [pack(n, vocabulary) for n in ("FRAGMENT_BEGIN", "SECTION_OPEN", "SECTION_CLOSE")]
    script.append(pack("END_FRAGMENT", vocabulary))
    return decode_free_running(
        model=_ScriptedModel(total=vocabulary.ranges.total_count, script=script),
        controller=controller,
        vocabulary=vocabulary,
        visual_features=torch.zeros(1, 1, 1),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
        image_token_id=0,
        config=config,
    )


def test_missing_caps_file_v1_decode_runs_and_v2_refuses_naming_the_path(
    tmp_path, monkeypatch
) -> None:
    missing = tmp_path / "does-not-exist.json"
    use_caps(monkeypatch, missing)

    raw = _decode(DecodeConfig(capability_profile_id=STANDALONE_V1_PROFILE_ID, loop_guard="v1"))
    assert raw.terminated is True
    raw_none = _decode(DecodeConfig(capability_profile_id=STANDALONE_V1_PROFILE_ID))
    assert raw_none.terminated is True

    with pytest.raises(ValueError, match="does-not-exist.json"):
        DecodeConfig(capability_profile_id=STANDALONE_V1_PROFILE_ID, loop_guard="v2")


def test_import_does_not_read_the_caps_file() -> None:
    """M1c: a fresh interpreter importing the decode module with the caps
    path pointing nowhere must succeed -- the load is lazy (design §3)."""
    import subprocess
    import sys

    code = (
        "import pathlib, unflatten.model.loop_guard_v2_caps as c\n"
        "assert not c._LOADED, c._LOADED\n"
        "import unflatten.model.free_running_decode\n"
        "assert not c._LOADED, c._LOADED\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Staleness (design §3): caps bind to the train cache's target identity
# ---------------------------------------------------------------------------


def _eval_identity(**overrides):
    return {**TARGET_IDENTITY, "split": "val_iid", **overrides}


def test_refuse_unless_caps_bind_matching_identity_passes(tmp_path) -> None:
    caps = caps_mod.load_loop_guard_v2_caps(write_caps(tmp_path, caps_payload()))

    caps_mod.refuse_unless_caps_bind(caps, _eval_identity())


@pytest.mark.parametrize("key", caps_mod.CAPS_BINDING_KEYS)
def test_refuse_unless_caps_bind_one_key_changed_raises_stale(tmp_path, key) -> None:
    caps = caps_mod.load_loop_guard_v2_caps(write_caps(tmp_path, caps_payload()))

    with pytest.raises(caps_mod.LoopGuardCapsStale, match=key):
        caps_mod.refuse_unless_caps_bind(caps, _eval_identity(**{key: "changed"}))


def test_refuse_unless_caps_bind_missing_key_raises_stale(tmp_path) -> None:
    caps = caps_mod.load_loop_guard_v2_caps(write_caps(tmp_path, caps_payload()))
    identity = _eval_identity()
    del identity["qwen_text_allowlist_hash"]

    with pytest.raises(caps_mod.LoopGuardCapsStale, match="qwen_text_allowlist_hash"):
        caps_mod.refuse_unless_caps_bind(caps, identity)


def test_loop_guard_caps_stale_is_a_value_error() -> None:
    assert issubclass(caps_mod.LoopGuardCapsStale, ValueError)


def test_caps_binding_keys_pin_design_section_3() -> None:
    assert caps_mod.CAPS_BINDING_KEYS == (
        "dataset_release_root_hash",
        "training_target_materializer_hash",
        "capability_profile_hash",
        "composite_grammar_hash",
        "composite_vocabulary_hash",
        "qwen_text_allowlist_hash",
        "target_projector_version",
        "target_bundle_schema_version",
    )
