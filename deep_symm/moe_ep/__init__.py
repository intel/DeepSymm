"""MoE Expert Parallelism dispatch/combine (XPU port of DeepEP)."""

import torch  # noqa: I001  # usort: skip

from . import _C as _C
from ._C import Config as Config
from .buffer import Buffer as Buffer
from .utils import EventOverlap as EventOverlap

# TODO: original deepep topk_idx_t is configurable we currently set it as int64 for XPU, need to investigate other dtype when free
topk_idx_t = torch.int64
