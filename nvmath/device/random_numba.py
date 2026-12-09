# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["c_ext_shim_source", "register_device_apis", "states_arg_handlers"]

from numba.cuda.cudadecl import register_global
from numba.types import Function

from nvmath.device import curand_kernel_numba as curand_kernel
from nvmath.device.random_states_numba import states_arg_handlers

c_ext_shim_source = curand_kernel.c_ext_shim_source  # type: ignore[attr-defined]


def register_device_apis(device_apis):
    """Register numba-cuda typing for the device APIs, keyed by their cuRAND names."""

    for curand_name, device_api in device_apis.items():
        register_global(device_api, Function(getattr(curand_kernel, f"_typing_{curand_name}")))
