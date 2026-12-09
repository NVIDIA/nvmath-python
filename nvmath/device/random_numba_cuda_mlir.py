# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["register_device_apis", "states_arg_handlers"]

import numpy as np
from numba_cuda_mlir import types
from numba_cuda_mlir.extending import overload, refresh_registries, typing_registry

from nvmath.device import curand_kernel_numba_cuda_mlir as curand_kernel
from nvmath.device.common_numba_cuda_mlir import passthrough
from nvmath.device.random_states_numba_cuda_mlir import states_arg_handlers


def register_device_apis(device_apis):
    """Register numba-cuda-mlir typing for the device APIs, keyed by their cuRAND names."""

    for curand_name, device_api in device_apis.items():
        # TODO: https://github.com/NVIDIA/numba-cuda-mlir/issues/458, then replace with
        # typing_registry.register_global(
        #     device_api, types.Function(getattr(curand_kernel, f"_typing_{curand_name}"))
        # )

        _register_arg_casting_overloads(device_api, curand_name)

    refresh_registries(include_uninitialized_cuda=False)


# ==========================
# Argument casting workaround
# ==========================


def _converters(template, args):
    candidates = [case for case in template.cases if len(case.args) == len(args)]
    if not candidates:
        return None

    selected = None
    for case in candidates:
        if case.args == args:
            selected = case
            break

    if selected is None:
        for case in candidates:
            numeric_only = all(
                formal == actual or (isinstance(formal, types.Number) and isinstance(actual, types.Number))
                for formal, actual in zip(case.args, args, strict=True)
            )
            if numeric_only:
                selected = case
                break

    if selected is None:
        return None

    converters = []
    for formal, actual in zip(selected.args, args, strict=True):
        if formal == actual:
            converters.append(passthrough)
        else:
            converters.append(np.dtype(formal.name).type)

    return converters


def _register_arg_casting_overloads(device_api, curand_name):
    function = getattr(curand_kernel, curand_name)
    template = getattr(curand_kernel, f"_typing_{curand_name}")

    # Fixed arity per overload: numba-cuda-mlir does not inline *args overloads.
    for nargs in sorted({len(case.args) for case in template.cases}):
        match nargs:
            case 1:

                @overload(device_api, strict=False, inline="always", typing_registry=typing_registry)
                def ol_1(a0):
                    if (cs := _converters(template, (a0,))) is None:
                        return None

                    c0 = cs[0]
                    return lambda a0: function(c0(a0))

            case 2:

                @overload(device_api, strict=False, inline="always", typing_registry=typing_registry)
                def ol_2(a0, a1):
                    if (cs := _converters(template, (a0, a1))) is None:
                        return None

                    c0, c1 = cs
                    return lambda a0, a1: function(c0(a0), c1(a1))

            case 3:

                @overload(device_api, strict=False, inline="always", typing_registry=typing_registry)
                def ol_3(a0, a1, a2):
                    if (cs := _converters(template, (a0, a1, a2))) is None:
                        return None

                    c0, c1, c2 = cs
                    return lambda a0, a1, a2: function(c0(a0), c1(a1), c2(a2))

            case 4:

                @overload(device_api, strict=False, inline="always", typing_registry=typing_registry)
                def ol_4(a0, a1, a2, a3):
                    if (cs := _converters(template, (a0, a1, a2, a3))) is None:
                        return None

                    c0, c1, c2, c3 = cs
                    return lambda a0, a1, a2, a3: function(c0(a0), c1(a1), c2(a2), c3(a3))

            case _:
                raise NotImplementedError(f"{curand_name} with {nargs} arguments is not supported by the workaround.")
