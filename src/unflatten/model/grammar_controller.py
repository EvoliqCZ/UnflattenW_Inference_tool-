from __future__ import annotations

from unflatten.model import composite_grammar as cg
from unflatten.model import composite_vocab as cv
from unflatten.model.capability_profile import CapabilityProfile
from unflatten.model.capability_profile import (
    # `as`-aliased: no longer used inside this module (every internal
    # caller now reads `.profile_id` off a `CapabilityProfile` object,
    # 2026-09-10 review item 2), but re-exported explicitly because
    # several tests import it as `s1_runner.PRIMARY_S1_PROFILE_ID`.
    PRIMARY_S1_PROFILE_ID as PRIMARY_S1_PROFILE_ID,
)


def build_controller_for_profile(
    vocabulary: cv.CompositeVocabulary,
    capability_profile: CapabilityProfile,
) -> cg.CompositeGrammarController:
    """The grammar controller bound to `capability_profile`.

    Every field is read off the profile object, never restated here --
    DEC-007 D1.1 forbids editing a profile, and a controller built from
    hand-copied ids would decode under a different capability set than the
    one the run declares while still naming its `profile_id`.

    Generalises `build_primary_s1_controller` (kept as the S1-bound
    special case): decode and decode-hypothesis-replay must be able to
    bind to whichever profile the cache/checkpoint under evaluation
    actually names (DEC-024; 2026-09-10 review item 2), not always
    `PRIMARY_S1_CAPABILITY_PROFILE`.
    """
    return cg.CompositeGrammarController(
        vocabulary=vocabulary,
        capability_profile_id=capability_profile.profile_id,
        structural_profile=capability_profile.ast_profile,
        capability_excluded_local_ids=capability_profile.excluded_structural_local_ids,
    )
