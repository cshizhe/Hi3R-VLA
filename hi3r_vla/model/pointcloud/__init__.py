"""Hi3R-VLA point-cloud backbone and memory adapters."""

from importlib import import_module

from .image_adapters import ImageResidualAdapter, UtoniaImageAdapters
from .point_pyramid import PointFeatureProjector

__all__ = [
    "ImageResidualAdapter",
    "PointFeatureProjector",
    "UtoniaImageAdapters",
    "Hi3RUtonia",
]

# Lazy: these modules import flash-attn through ``..attention``.
_LAZY = {
    "Hi3RUtonia": ".utonia_backbone",
}


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(name)
