#!/bin/bash
export XPU_AOT_TARGETS=cri,bmg
export TORCH_XPU_ARCH_LIST=cri,bmg
python setup.py build_ext --inplace
