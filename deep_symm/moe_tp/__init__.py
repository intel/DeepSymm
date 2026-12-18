"""MoE Expert Parallelism fusion kernels."""

from .. import _C
from .symm_buffer import SymmBuffer, SymmHandle


def get_available_backends() -> list[str]:
    return _C.get_available_backends()


def get_preferred_backend() -> str:
    return _C.get_preferred_backend()


__all__ = [
    "SymmBuffer",
    "SymmHandle",
    "get_available_backends",
    "get_preferred_backend",
]
