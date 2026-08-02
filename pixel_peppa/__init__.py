"""Deterministic, strict pixel-permutation Peppa-style portraits."""

from .main import build_portrait
from .verify import verify_permutation

__all__ = ["build_portrait", "verify_permutation"]
__version__ = "1.0.0"
