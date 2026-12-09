# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["states_arg_handlers"]

import operator

from llvmlite import ir
from numba import types
from numba.core.typing.templates import AbstractTemplate, signature
from numba.cuda.cudadecl import register_global
from numba.cuda.cudaimpl import lower
from numba.extending import models, register_model, typeof_impl

from nvmath.device import curand_kernel_numba as curand_kernel
from nvmath.device.random_states import (
    curandStatesMRG32k3a,
    curandStatesPhilox4_32_10,
    curandStatesScrambledSobol32,
    curandStatesScrambledSobol64,
    curandStatesSobol32,
    curandStatesSobol64,
    curandStatesTest,
    curandStatesXORWOW,
)


def register_curand_states(CurandStates):
    """Register Numba typing and lowering for a boxed curand states object.
    Should invoke after creating the numba types for each curand state.
    """

    state_ty = getattr(curand_kernel, f"_type_{CurandStates.state_name}")
    curandStateDtype = CurandStates.dtype

    class CurandStatePointer(types.Type):
        def __init__(self, name):
            self.dtype = state_ty
            super().__init__(name=name)

    curand_state_pointer = CurandStatePointer(CurandStates.__name__ + "*")

    @typeof_impl.register(CurandStates)
    def typeof_curand_states(val, c):
        return curand_state_pointer

    @register_global(operator.getitem)
    class CurandStatesPointerGetItem(AbstractTemplate):
        def generic(self, args, kws):
            assert not kws
            [ptr, idx] = args
            if ptr == curand_state_pointer:
                return signature(types.CPointer(state_ty), curand_state_pointer, types.int64)

    register_model(CurandStatePointer)(models.PointerModel)

    @lower(operator.getitem, curand_state_pointer, types.int64)
    def lower_curand_states_getitem(context, builder, sig, args):
        [ptr, idx] = args

        # Working out my own GEP
        ptrint = builder.ptrtoint(ptr, ir.IntType(64))
        itemsize = curandStateDtype.itemsize
        offset = builder.mul(idx, context.get_constant(types.int64, itemsize))
        ptrint = builder.add(ptrint, offset)
        ptr = builder.inttoptr(ptrint, ptr.type)
        return ptr

    # Argument handling. When a CurandStatePointer is passed into a kernel, we
    # really only need to pass the pointer to the data, not the whole underlying
    # array structure. Our handler here transforms these arguments into a uint64
    # holding the pointer.

    class CurandStateArgHandler:
        def prepare_args(self, ty, val, **kwargs):
            if ty == curand_state_pointer:
                return types.uint64, val.data
            else:
                return ty, val

    return CurandStateArgHandler()


states_arg_handlers = [
    register_curand_states(curandStatesTest),
    register_curand_states(curandStatesXORWOW),
    register_curand_states(curandStatesMRG32k3a),
    register_curand_states(curandStatesSobol32),
    register_curand_states(curandStatesScrambledSobol32),
    register_curand_states(curandStatesSobol64),
    register_curand_states(curandStatesScrambledSobol64),
    register_curand_states(curandStatesPhilox4_32_10),
]
