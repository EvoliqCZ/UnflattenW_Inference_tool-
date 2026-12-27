"""RFC004 §3.1 domain-separated CBOR hashing golden vectors."""

from __future__ import annotations

import hashlib

import pytest

from unflatten.model import record_identity as rfc003_identity
from unflatten.model.cbor import CborProfileError
from unflatten.model.hashing import domain_hash, make_id


class TestDomainHash:
    def test_golden_int_payload(self):
        # sha256(b"rfc004.test.v0\x00" + b"\x00")
        assert (
            domain_hash("rfc004.test.v0", 0)
            == "sha256:41a2e17e34aaa08e03423e5ae0b8b9744ba1da2174012585825062b86b4b740a"
        )

    def test_golden_text_payload(self):
        # sha256(b"rfc004.test.v0\x00" + b"\x61\x61")
        assert (
            domain_hash("rfc004.test.v0", "a")
            == "sha256:e1a54ab10b59f93bb60c851428be0361eede35410e4563b38a8d1ed72e913765"
        )

    def test_golden_map_payload(self):
        # sha256(b"rfc004.test.v0\x00" + b"\xa2\x61\x62\x01\x62\x61\x61\x02")
        assert (
            domain_hash("rfc004.test.v0", {"b": 1, "aa": 2})
            == "sha256:afec27a94d1b5e6bf0f9f0bbae264fec330346c34824adc1456d409ddb00e0fb"
        )

    def test_domain_prefix_is_exact_utf8_plus_nul(self):
        expected = hashlib.sha256("dömain".encode() + b"\x00" + b"\xf6").hexdigest()
        assert domain_hash("dömain", None) == f"sha256:{expected}"

    def test_domain_must_be_nonempty_str(self):
        with pytest.raises(ValueError):
            domain_hash("", 1)
        with pytest.raises(ValueError):
            domain_hash(b"rfc004.test.v0", 1)  # type: ignore[arg-type]

    def test_domain_with_embedded_nul_rejected(self):
        # An embedded NUL would make (domain, payload) framing ambiguous.
        with pytest.raises(ValueError):
            domain_hash("rfc004\x00evil", 1)

    def test_invalid_payload_propagates_profile_error(self):
        with pytest.raises(CborProfileError):
            domain_hash("rfc004.test.v0", 1.5)


class TestMakeId:
    def test_same_digest_as_domain_hash(self):
        h = domain_hash("rfc004.test.v0", 0)
        assert make_id("model", "rfc004.test.v0", 0) == "model_" + h.removeprefix("sha256:")


class TestDomainSeparationFromRfc003:
    def test_cbor_world_differs_from_jcs_world(self):
        """RFC004-native identities use the §3.1 CBOR profile; RFC003 dataset
        identities use RFC 8785 JCS. Same domain + same int-only payload must
        yield different digests — the two serialization worlds never collide.
        """
        domain, payload = "x", 1
        rfc004 = domain_hash(domain, payload)
        rfc003 = rfc003_identity.domain_hash(domain, payload)
        assert rfc004 != rfc003
        assert rfc004 == "sha256:152b9d0cd5b48b2974a122816afe6df8f545897e61e0fa4fc4f106fd1c6e9377"
        assert rfc003 == "sha256:59402b0471b497c05ad760c869c511f92a9fbdc78b7f4c51703964d9321bc031"
