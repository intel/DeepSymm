"""DeepSymm EP v2: port of DeepEP V2 expert-parallel dispatch / combine to Intel XPU (PCIe peers).

Built only with `DEEPSYMM_ENABLE_EP_V2=1` (native extension `deep_ep_v2_cpp`).
"""

import os

# The extension links against libtorch: load torch before any submodule imports `deep_ep_v2_cpp`
import torch  # noqa: F401

import deep_ep_v2_cpp as _C  # isort:skip


def init_jit(library_root: str = None):
    """Initialize the DeepJIT runtime for the EP v2 kernels.

    The device kernel headers live under ``<library_root>/csrc/modules``; by default the library root is the source tree
    containing this package, and ``EP_V2_JIT_LIBRARY_ROOT`` overrides it. ``get_jit()`` lazily constructs the runtime
    on first use.
    """
    if library_root is None:
        library_root = os.getenv("EP_V2_JIT_LIBRARY_ROOT") or os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        # An installed wheel has no source tree; use the kernel headers bundled with the package
        if not os.path.isdir(os.path.join(library_root, "csrc", "modules", "ep_v2")):
            library_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_jit_root")
    _C.init_jit(library_root)


init_jit()
