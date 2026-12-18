"""ElasticBuffer compatibility for vLLM's DeepEP V2 prepare/finalize path."""

import os
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

import deep_ep_v2_cpp as _C
import torch

from ..utils.event import EventOverlap
from .ep import EPBuffer, EPHandle

DEFAULT_UNLISTED_NUM_SMS = 20


def ensure_vllm_deep_ep_module() -> ModuleType:
    """Expose the vLLM DeepEP compatibility namespace on XPU."""
    module = sys.modules.get("deep_ep")
    if module is not None:
        return module

    shim = ModuleType("deep_ep")
    shim.__spec__ = ModuleSpec("deep_ep", loader=None)
    shim.Buffer = EPBuffer
    shim.Config = object
    shim.ElasticBuffer = VllmElasticBufferAdapter
    shim.EPBuffer = EPBuffer
    shim.EPHandle = EPHandle
    shim.EventOverlap = EventOverlap
    sys.modules["deep_ep"] = shim
    return shim


class VllmElasticBufferAdapter:
    """Adapt vLLM's ElasticBuffer calls to DeepSymm's EPBuffer."""

    def __init__(self, group, **kwargs):
        kwargs.setdefault("num_gpu_timeout_secs", int(os.environ.get("EP_DIAG_GPU_TIMEOUT_SECS", "3")))
        if os.environ.get("EP_DIAG_MULTI_REDUCTION"):
            kwargs["allow_multiple_reduction"] = True

        self._buffer = EPBuffer(group, **kwargs)
        self._last_dispatch = None

    @property
    def rank_idx(self):
        return self._buffer.rank_idx

    @property
    def num_ranks(self):
        return self._buffer.num_ranks

    @property
    def num_allocated_qps(self):
        return self._buffer.num_allocated_qps

    @property
    def num_max_tokens_per_rank(self):
        return self._buffer.num_max_tokens_per_rank

    def _shape_is_tuned(
        self, *, num_tokens: int, hidden: int, num_experts: int, num_topk: int, is_combine: bool, use_fp8: bool
    ) -> bool:
        try:
            num_sms = self._buffer.get_theoretical_num_sms(
                num_tokens,
                hidden,
                num_experts,
                num_topk,
                is_combine=is_combine,
                use_fp8=use_fp8,
            )
        except AssertionError:
            return False
        return num_sms > 0

    def _resolve_unlisted_num_sms(self) -> int:
        max_cores = _C.get_num_xe_cores()
        configured = int(os.environ.get("DEEPSYMM_UNLISTED_NUM_SMS", DEFAULT_UNLISTED_NUM_SMS))
        return min(max(configured, 1), max_cores)

    def dispatch(self, *args, **kwargs):
        if kwargs.get("num_sms", 0) == 0:
            x = kwargs["x"] if "x" in kwargs else args[0]
            topk_idx = kwargs["topk_idx"] if "topk_idx" in kwargs else args[1]
            num_experts = kwargs.get("num_experts")
            data, sf = x if isinstance(x, tuple) else (x, None)
            is_mxfp4 = hasattr(torch, "float4_e2m1fn_x2") and data.dtype == torch.float4_e2m1fn_x2
            logical_hidden = data.shape[1] * 2 if is_mxfp4 else data.shape[1]
            spec = {
                "num_tokens": topk_idx.shape[0],
                "hidden": logical_hidden,
                "num_experts": num_experts,
                "num_topk": topk_idx.shape[1],
                "is_combine": False,
                "use_fp8": sf is not None,
            }
            if not self._shape_is_tuned(**spec):
                kwargs = dict(kwargs, num_sms=self._resolve_unlisted_num_sms())

        result = self._buffer.dispatch(*args, **kwargs)
        _, _, _, handle, _ = result
        self._last_dispatch = (handle.num_experts, handle.topk_idx.shape[1], handle.num_sms)
        return result

    def combine(self, *args, **kwargs):
        if kwargs.get("num_sms", 0) == 0:
            x = kwargs["x"] if "x" in kwargs else args[0]
            handle = kwargs["handle"] if "handle" in kwargs else args[1]
            num_tokens, num_topk = handle.topk_idx.shape
            spec = {
                "num_tokens": num_tokens,
                "hidden": x.shape[1],
                "num_experts": handle.num_experts,
                "num_topk": num_topk,
                "is_combine": True,
                "use_fp8": False,
            }
            if not self._shape_is_tuned(**spec):
                kwargs = dict(kwargs, num_sms=self._resolve_unlisted_num_sms())

        return self._buffer.combine(*args, **kwargs)

    def get_theoretical_num_sms(self, num_experts, num_topk):
        """Report the Xe-core count used by the last matching dispatch."""
        if self._last_dispatch is None or self._last_dispatch[:2] != (num_experts, num_topk):
            raise ValueError("Run dispatch for this expert count and top-k before querying its SMS count")
        return self._last_dispatch[2]

    def get_theoretical_num_qps(self):
        return self._buffer.get_theoretical_num_qps()

    @staticmethod
    def get_buffer_size_hint(*args, **kwargs):
        return EPBuffer.get_buffer_size_hint(*args, **kwargs)

    def get_logical_domain_size(self):
        return self._buffer.get_logical_domain_size()

    def get_physical_domain_size(self):
        return self._buffer.get_physical_domain_size()

    def destroy(self):
        self._buffer.destroy()
        self._last_dispatch = None
