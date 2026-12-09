# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from functools import cache

import numpy as np
from numba_cuda_mlir._mlir.dialects import llvm
from numba_cuda_mlir.compiler import declare_device
from numba_cuda_mlir.extending import lowering_registry, overload_method, type_callable, typing_registry
from numba_cuda_mlir.lowering_utilities import memref_data_pointer
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.cudadrv.linkable_code import LTOIR, Fatbin

from nvmath.device.common_cuda import get_default_code_type
from nvmath.device.common_numba_cuda_mlir import HostDescriptorBase, get_value_ptr, register_dummy_type
from nvmath.device.nvcompdx import Compressor, compile_compressor_execute

from .nvcompdx_backend import _COMPRESSOR_DEFINITION_ARGS, _COMPRESSOR_TRAITS, get_universal_fatbin


class CompressorType(HostDescriptorBase):
    """
    Type class associated with the `nvcompdx.Compressor`.
    """

    def __init__(self, compressor: Compressor) -> None:
        assert isinstance(compressor, Compressor)
        super().__init__(compressor, _COMPRESSOR_DEFINITION_ARGS, "Compressor")


register_dummy_type(CompressorType, Compressor, _COMPRESSOR_DEFINITION_ARGS + _COMPRESSOR_TRAITS)


@cache
def _universal_fatbin() -> Fatbin:
    # The fatbin contains LTO-IR, so it must be linked once per kernel. A single object
    # lets numba-cuda-mlir deduplicate it when several compressors are used in one kernel.
    return Fatbin(get_universal_fatbin())


# ==========================
# Pointer helpers
# ==========================
#
# The nvCOMPDx device function takes untyped (void*) buffers. All pointers lower to the
# same opaque `!llvm.ptr`, so passing every buffer as `void*` keeps a single declaration of
# the symbol regardless of the array dtypes. Optional buffers given as None become nullptr.


def _is_none(ty) -> bool:
    return ty is None or ty == types.none or isinstance(ty, types.Omitted)


def _ptr_or_null(arr):
    raise RuntimeError("_ptr_or_null must be called inside a jitted kernel.")


@type_callable(_ptr_or_null)
def _type_ptr_or_null(context):
    def typer(arr):
        if isinstance(arr, types.Array) or _is_none(arr):
            return types.voidptr
        return None

    return typer


@lowering_registry.lower(_ptr_or_null, types.Array)
def _lower_ptr_or_null_array(lower_ctx, target, args, kwargs) -> None:
    (arr,) = args
    lower_ctx.store_var(target, memref_data_pointer(lower_ctx.load_var(arr)))


@lowering_registry.lower(_ptr_or_null, types.none)
def _lower_ptr_or_null_none(lower_ctx, target, args, kwargs) -> None:
    lower_ctx.store_var(target, llvm.mlir_zero(llvm.PointerType.get()))


# ==========================
# execute()
# ==========================


def _check_buffer(name: str, value, optional: bool) -> None:
    if isinstance(value, types.Array) or (optional and _is_none(value)):
        return
    expected = "an array or None" if optional else "an array"
    raise TypeError(f"{name} must be {expected} ; got {value}")


def _check_required(name: str, value, size_group: int) -> None:
    if _is_none(value) and size_group > 0:
        raise ValueError(f"{name} is required: the compressor needs {size_group} bytes of {name} scratch; got None")


# Inlined like the cuSOLVERDx overloads: numba-cuda-mlir forwards only the LTO-IR of
# non-inlined callees to the kernel link, which would drop the universal fatbin.
@overload_method(CompressorType, "execute", strict=False, inline="always", typing_registry=typing_registry)
def ol_execute(compressor_numba, input, output, input_size, output_size, shmem=None, tmp=None):
    if not isinstance(compressor_numba, CompressorType):
        return

    _check_buffer("input", input, optional=False)
    _check_buffer("output", output, optional=True)
    if not isinstance(input_size, types.Integer):
        raise TypeError(f"input_size must be an integer ; got {input_size}")
    if not isinstance(output_size, types.Array) or output_size.dtype != types.uint64:
        raise TypeError(f"output_size must be a uint64 array ; got {output_size}")
    _check_buffer("shmem", shmem, optional=True)
    _check_buffer("tmp", tmp, optional=True)

    compressor = compressor_numba.host_descriptor
    if _is_none(output) and compressor.direction != "decompress":
        raise TypeError("output may be None only for decompression, to query the decompressed size")
    # As in C++, the scratch buffers are required whenever the compressor needs them.
    _check_required("shmem", shmem, compressor.shmem_size_group)
    _check_required("tmp", tmp, compressor.tmp_size_group)

    code, symbol = compile_compressor_execute(compressor, code_type=get_default_code_type())

    # void symbol(const void* input, void* output, const unsigned long long* input_size,
    #             unsigned long long* output_size, unsigned char* shmem, unsigned char* tmp)
    sig = types.void(
        types.voidptr,
        types.voidptr,
        types.CPointer(types.uint64),
        types.voidptr,
        types.voidptr,
        types.voidptr,
    )
    device_func = declare_device(symbol, sig, link=[LTOIR(code.data), _universal_fatbin()], abi="c")

    def impl(_, input, output, input_size, output_size, shmem=None, tmp=None):
        device_func(
            _ptr_or_null(input),
            _ptr_or_null(output),
            get_value_ptr(np.uint64(input_size)),
            _ptr_or_null(output_size),
            _ptr_or_null(shmem),
            _ptr_or_null(tmp),
        )

    return impl
