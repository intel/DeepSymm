"""High-level attention API.

Use attn_fp8_mixed/attn_mxfp4/sage_v2 for local attention, phhybrid for
per-head hybrid attention (BF16 outlier heads plus quantized main heads), and
ring_attn_ipc_forward for distributed attention. MX APIs accept BF16 inputs or
packed inputs with all three scales. Low-level producers and round functions are
available only through the quantization, fp8_mixed, mxfp4, mxfp8, and ring_attn
submodules.
"""

from .fp8_mixed import attn_fp8_mixed
from .mxfp4 import attn_mxfp4
from .mxfp8 import sage_v2
from .phhybrid import phhybrid, phhybrid_ring_round, sageattn_phhybrid
from .ring_attn import (
    ring_attn_fmha,
    ring_attn_ipc_clear_cache,
    ring_attn_ipc_forward,
    ring_attn_ipc_transport_mode,
)

__all__ = [
    "attn_fp8_mixed",
    "attn_mxfp4",
    "sage_v2",
    "phhybrid",
    "phhybrid_ring_round",
    "sageattn_phhybrid",
    "ring_attn_fmha",
    "ring_attn_ipc_clear_cache",
    "ring_attn_ipc_forward",
    "ring_attn_ipc_transport_mode",
]

# Deprecated compatibility alias; use sage_v2 in new code.
attn_mxfp8 = sage_v2
