from __future__ import annotations


LABEL_ORIGIN: frozenset[str] = frozenset(
    {
        "synthetic_generator",
        "docx_importer_resolved",
        "renderer_derived",
        "mapping_deterministic",
        "human_authored",
        "human_verified",
        "model_proposed",
        "imputed_for_render",
    }
)
