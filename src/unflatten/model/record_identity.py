from __future__ import annotations

import hashlib
from typing import Any

from unflatten.ast.canonical_json import to_canonical_json


def domain_hash(domain: str, payload: Any) -> str:
    """`H(domain, payload)` serialized as `sha256:<64 lowercase hex>`."""
    return f"sha256:{_digest_hex(domain, payload)}"


def _digest_hex(domain: str, payload: Any) -> str:
    if not isinstance(domain, str) or not domain:
        raise ValueError(f"domain must be a non-empty string, got {domain!r}")
    return hashlib.sha256(to_canonical_json([domain, payload])).hexdigest()
