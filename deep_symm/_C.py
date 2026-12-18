"""Python bridge for native kernels exposed as deep_symm._C.xxxx."""

from __future__ import annotations

from typing import Any

import torch

try:
    import deep_symm_cpp  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    deep_symm_cpp = None

try:
    import deep_symm_ring_attn_cpp  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    deep_symm_ring_attn_cpp = None


def _resolve(name: str):
    # Try direct attribute on the native extension first
    if deep_symm_cpp is not None and hasattr(deep_symm_cpp, name):
        return getattr(deep_symm_cpp, name)

    # Ring attention kernels live in their own CRI-only extension so multi-AOT
    # builds (e.g. XPU_AOT_TARGETS=cri,bmg) can ship CRI ring attention without
    # compiling Xe3P/FP4 kernels for BMG.
    if deep_symm_ring_attn_cpp is not None and hasattr(deep_symm_ring_attn_cpp, name):
        return getattr(deep_symm_ring_attn_cpp, name)

    # Try nested _C submodule (legacy layout)
    if deep_symm_cpp is not None and hasattr(deep_symm_cpp, "_C") and hasattr(deep_symm_cpp._C, name):
        return getattr(deep_symm_cpp._C, name)

    # Compatibility fallback to Torch op namespace.
    if hasattr(torch.ops, "symm_mem") and hasattr(torch.ops.symm_mem, name):
        return getattr(torch.ops.symm_mem, name)

    raise AttributeError(f"deep_symm._C has no attribute '{name}'")


def get_available_backends() -> list[str]:
    if deep_symm_cpp is not None and hasattr(deep_symm_cpp, "get_available_backends"):
        return list(deep_symm_cpp.get_available_backends())
    # Default backends supported by the native module (lowercase as expected by C++)
    return ["ipc", "ishmem"]


def get_preferred_backend() -> str:
    if deep_symm_cpp is not None and hasattr(deep_symm_cpp, "get_preferred_backend"):
        return str(deep_symm_cpp.get_preferred_backend())
    return "ipc"


def create_symmetric_memory(kind: str):
    """Create a native SymmetricMemory instance (IPC or ISHMEM)."""
    if deep_symm_cpp is None:
        raise RuntimeError("Native extension 'deep_symm_cpp' not available.")
    if hasattr(deep_symm_cpp, "create_symmetric_memory"):
        return deep_symm_cpp.create_symmetric_memory(kind)
    if hasattr(deep_symm_cpp, "_C"):
        return deep_symm_cpp._C.create_symmetric_memory(kind)
    raise RuntimeError("create_symmetric_memory not found in native extension")


def get_or_create_symmetric_memory(kind: str, params, min_size_bytes: int = 0):
    """Create or reuse a native SymmetricMemory instance from native cache."""
    if deep_symm_cpp is None:
        raise RuntimeError("Native extension 'deep_symm_cpp' not available.")
    if hasattr(deep_symm_cpp, "get_or_create_symmetric_memory"):
        return deep_symm_cpp.get_or_create_symmetric_memory(kind, params, min_size_bytes)
    if hasattr(deep_symm_cpp, "_C"):
        return deep_symm_cpp._C.get_or_create_symmetric_memory(kind, params, min_size_bytes)
    raise RuntimeError("get_or_create_symmetric_memory not found in native extension")


def __getattr__(name: str) -> Any:
    return _resolve(name)
