from typing import Any

# noinspection PyUnresolvedReferences
import deep_ep_v2_cpp as _C
import torch


def get_comm_stream(buffer: Any) -> torch.Stream:
    """Return DeepEP's communication stream."""
    ts: torch.Stream = _C.get_comm_stream()
    return torch.xpu.Stream(stream_id=ts.stream_id, device_index=ts.device_index, device_type=ts.device_type)
