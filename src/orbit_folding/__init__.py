"""Geometric Orbit Representatives for Unaligned 3D Tokenization.

Chair of Multimodal Machine Learning, ScaDS.AI Dresden/Leipzig.
Contact: Xiang Chen <xiang.chen@uni-leipzig.de>. SPDX-License-Identifier: MIT.

Common entry points are available from the package root and are imported on
first use, so ``import orbit_folding`` does not load PyTorch::

    from orbit_folding import representative_frame, random_rotations, load_model
"""

from importlib import import_module

__version__ = "0.1.0"

_EXPORTS = {
    "representative_frame": "geometry",
    "random_rotations": "geometry",
    "load_model": "checkpoints",
    "encode_observation": "inference",
    "decode_observation": "inference",
}
__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
