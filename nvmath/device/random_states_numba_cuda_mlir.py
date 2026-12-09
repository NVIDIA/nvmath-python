# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["states_arg_handlers"]

import operator

from numba_cuda_mlir import models
from numba_cuda_mlir._mlir.dialects import arith, llvm
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir.extending import lowering_registry, refresh_registries, typing_registry
from numba_cuda_mlir.lowering_utilities import GEP_DYNAMIC_INDEX, convert
from numba_cuda_mlir.models import register_model
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.extending import typeof_impl
from numba_cuda_mlir.numba_cuda.typing import signature
from numba_cuda_mlir.numba_cuda.typing.templates import AbstractTemplate

from nvmath.device import curand_kernel_numba_cuda_mlir as curand_kernel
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
    """Register numba-cuda-mlir typing and lowering for a boxed curand states object.
    Should invoke after creating the numba-cuda-mlir types for each curand state.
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

    @typing_registry.register_global(operator.getitem)
    class CurandStatesPointerGetItem(AbstractTemplate):
        def generic(self, args, kws):
            assert not kws
            [ptr, idx] = args
            if ptr == curand_state_pointer and isinstance(idx, types.Integer):
                return signature(types.CPointer(state_ty), curand_state_pointer, idx)

    register_model(CurandStatePointer)(models.CPointerModel)

    @lowering_registry.lower(operator.getitem, curand_state_pointer, types.Integer)
    def lower_curand_states_getitem(builder, target, args, kws):
        [ptr_var, idx_var] = args
        ptr = builder.load_var(ptr_var)
        idx = convert(builder.load_var(idx_var), T.i64(), signed=builder.get_numba_type(idx_var.name).signed)

        offset = arith.muli(idx, arith.constant(T.i64(), curandStateDtype.itemsize))
        state_ptr = llvm.getelementptr(llvm.PointerType.get(), ptr, [offset], [GEP_DYNAMIC_INDEX], T.i8(), None)
        builder.store_var(target, state_ptr)

    # Argument handling. When a CurandStatePointer is passed into a kernel, we
    # really only need to pass the pointer to the data, not the whole underlying
    # array structure. Our handler here transforms these arguments into a uint64
    # holding the pointer.

    class CurandStateArgHandler:
        def prepare_args(self, ty, val, **kwargs):
            if ty == curand_state_pointer:
                return ty, val.data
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

refresh_registries(include_uninitialized_cuda=False)
