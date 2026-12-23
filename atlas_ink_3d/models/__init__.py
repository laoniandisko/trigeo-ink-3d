"""Standalone MIT-clean model loaders for AtlasInk3D (zero external repo dependencies)."""
from __future__ import annotations

__all__ = [
    "AtlasReaderV5MIT",
    "Hybrid3D2DTeacher",
    "WindingSurfaceModelV2",
    "load_atlas_reader_v5_mit",
    "load_hybrid_3d2d_teacher",
    "normalize_robust_mad",
]


def __getattr__(name: str):
    if name in ("Hybrid3D2DTeacher", "load_hybrid_3d2d_teacher", "normalize_robust_mad"):
        from atlas_ink_3d.models import hybrid_3d2d
        return getattr(hybrid_3d2d, name)
    if name == "WindingSurfaceModelV2":
        from atlas_ink_3d.models.wsm_v2 import WindingSurfaceModelV2
        return WindingSurfaceModelV2
    if name in ("AtlasReaderV5MIT", "load_atlas_reader_v5_mit"):
        from atlas_ink_3d.models import reader_v5_mit
        return getattr(reader_v5_mit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
