# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared setup for the CuTe DSL tests."""

import pytest

from nvmath.device.common_cuda import ComputeCapability, get_current_device_cc

# CuTe DSL supports compute capability 8.0 (Ampere) and newer, while the device APIs
# themselves accept 7.0 and newer.
CUTEDSL_MIN_CC = ComputeCapability(8, 0)


def skip_if_cutedsl_unsupported() -> None:
    """Skip the calling module without CuTe DSL, without a GPU, or on a too old GPU."""
    pytest.importorskip("cutlass.cute")
    cp = pytest.importorskip("cupy")
    try:
        device_count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        device_count = 0
    # get_current_device_cc() queries device 0, so skip before it on hosts without a GPU.
    if device_count == 0:
        pytest.skip("CuTe DSL tests require a CUDA device", allow_module_level=True)
    if get_current_device_cc() < CUTEDSL_MIN_CC:
        pytest.skip(f"CuTe DSL requires compute capability {CUTEDSL_MIN_CC} or newer", allow_module_level=True)
