"""Tests for the `unflatten.assembly.policy` skeleton (assembler design §3, T1)."""

from __future__ import annotations

import re

import pytest

from unflatten.assembly import policy


def test_rule_ids_are_the_design_rule_classes() -> None:
    assert policy.RULE_IDS == ("SEC", "PARA", "TABLE", "ROW", "LIST", "ITEM", "RUN", "STORY")


def test_assembly_policy_hash_is_stable_sha256() -> None:
    first = policy.assembly_policy_hash()

    assert re.fullmatch(r"sha256:[0-9a-f]{64}", first)
    assert policy.assembly_policy_hash() == first


@pytest.mark.parametrize(
    ("name", "value"),
    [("ASSEMBLY_POLICY_VERSION", "9.9.9"), ("RULE_IDS", ("SEC", "PARA"))],
)
def test_assembly_policy_hash_changes_with_policy_content(
    monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    before = policy.assembly_policy_hash()
    monkeypatch.setattr(policy, name, value)

    assert policy.assembly_policy_hash() != before
