# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
CuTe DSL support for :class:`nvmath.device.Compressor`.

Importing this module makes ``compressor.execute(...)`` callable inside ``@cute.kernel``
functions. The nvCOMPDx device function is generated as LTO-IR by libmathdx and
declared as a C-ABI external symbol through ``cute.ffi``. The LTO-IR calls into the
pre-compiled algorithm implementations shipped in the universal nvCOMPDx fatbin, which is
linked as an additional library of the kernel.

The compressor traits (``shmem_size_group``, ``max_comp_chunk_size``, ...) are plain
Python integers, so they can be used directly inside CuTe DSL kernels.
"""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm

from nvmath.device.common_cuda import get_default_code_type
from nvmath.device.common_cutedsl import (
    add_link_library,
    check_storage,
    generic_llvm_ptr,
    ltoir_link_source,
    null_llvm_ptr,
    overload_method,
)
from nvmath.device.nvcompdx import Compressor, compile_compressor_execute
from nvmath.device.nvcompdx_backend import get_universal_fatbin

_BUFFER_TYPES = (cute.Tensor, cute.Pointer)

_MEMSPACE_NAMES = {cutlass.AddressSpace.smem: "shared", cutlass.AddressSpace.gmem: "global"}


def _check_buffer(name: str, value, *, optional: bool, memspace=None) -> None:
    if value is None and optional:
        return
    if not isinstance(value, _BUFFER_TYPES):
        expected = "a cute.Tensor, a cute.Pointer or None" if optional else "a cute.Tensor or a cute.Pointer"
        raise TypeError(f"{name} must be {expected}; got {type(value).__name__}")
    if memspace is not None and value.memspace != memspace:
        raise ValueError(f"{name} must be in {_MEMSPACE_NAMES[memspace]} memory; got memory space {value.memspace}")


def _element_type(value):
    return value.element_type if isinstance(value, cute.Tensor) else value.dtype


def _is_integer(value) -> bool:
    if isinstance(value, bool | cutlass.Boolean):
        return False
    return isinstance(value, int | cutlass.Integer)


def _is_64bit_integer_type(element_type) -> bool:
    # CuTe DSL integers are signless once they cross the @cute.jit boundary (a Uint64
    # pointer argument arrives as Int64), so both signednesses are accepted.
    is_integer_type = isinstance(element_type, type) and issubclass(element_type, cutlass.Integer)
    return is_integer_type and getattr(element_type, "width", None) == 64


def _check_required(name: str, value, size_group: int) -> None:
    if value is None and size_group > 0:
        raise ValueError(f"{name} is required: the compressor needs {size_group} bytes of {name} scratch; got None")


def _check_bytes(name: str, value, min_bytes: int) -> None:
    """
    Check that a tensor with a static layout is contiguous and holds at least
    ``min_bytes`` bytes. Pointers and dynamic layouts cannot be checked while tracing.
    """
    if not isinstance(value, cute.Tensor):
        return
    element_bytes = max(getattr(value.element_type, "width", 8) // 8, 1)
    check_storage(name, value, -(-min_bytes // element_bytes))


def _output_capacity(compressor: Compressor) -> int:
    """
    The bytes an output buffer must hold: ``max_comp_chunk_size`` for compression, and
    ``max_uncomp_chunk_size`` for decompression when it was given (0 otherwise, as the
    decompressed size is not known while tracing).
    """
    if compressor.direction == "compress":
        return compressor.max_comp_chunk_size
    return compressor.max_uncomp_chunk_size or 0


def _ptr_or_null(value):
    return null_llvm_ptr() if value is None else generic_llvm_ptr(value)


@overload_method(Compressor, "execute")
def execute(
    compressor: Compressor,
    input: cute.Tensor | cute.Pointer,
    output: cute.Tensor | cute.Pointer | None,
    input_size,
    output_size: cute.Tensor | cute.Pointer,
    shmem: cute.Tensor | cute.Pointer | None = None,
    tmp: cute.Tensor | cute.Pointer | None = None,
) -> None:
    """
    Compress or decompress a single chunk inside a ``@cute.kernel``. Must be called by
    all threads of the warp or block, depending on ``compressor.execution``.

    Buffers may be tensors or pointers of any element type; only their data pointer is
    passed to nvCOMPDx and all sizes are in bytes. Pointers make it easy to address a
    single element of a larger tensor, e.g. ``sizes.iterator + chunk``.

    Args:
        compressor (Compressor): The compressor to execute.
        input: The input chunk.
        output: The output chunk. For decompression, it may be ``None`` to only query
            the decompressed size.
        input_size: The size of the input chunk in bytes, a Python or CuTe DSL integer.
        output_size: A ``cutlass.Uint64`` (or ``cutlass.Int64``) tensor or pointer whose
            first element receives the size of the output chunk in bytes.
        shmem: The shared memory scratch buffer of at least
            ``compressor.shmem_size_group`` bytes. May be ``None`` only when that size is
            zero.
        tmp: The global memory scratch buffer of at least ``compressor.tmp_size_group``
            bytes. May be ``None`` only when that size is zero.

    Tensors with a static layout must be contiguous and hold at least the required number
    of bytes: ``shmem_size_group`` and ``tmp_size_group`` for the scratch buffers,
    ``max_comp_chunk_size`` for the compression output, ``max_uncomp_chunk_size`` for the
    decompression output (when the decompressor was given one), ``input_size`` for the
    input (when it is a Python integer), and 8 bytes for ``output_size``. Pointers and
    tensors with a dynamic layout cannot be checked while tracing.

    Raises:
        TypeError: If an argument has the wrong type, or ``output`` is ``None`` for
            compression.
        ValueError: If ``shmem`` is not in shared memory or ``tmp`` is not in global
            memory, a scratch buffer the compressor needs is ``None``, or a tensor with a
            static layout is not contiguous or too small.
    """
    _check_buffer("input", input, optional=False)
    _check_buffer("output", output, optional=True)
    if not _is_integer(input_size):
        raise TypeError(f"input_size must be an integer; got {type(input_size).__name__}")
    _check_buffer("output_size", output_size, optional=False)
    if not _is_64bit_integer_type(_element_type(output_size)):
        raise TypeError(
            f"output_size must be a 64-bit integer (Uint64) tensor or pointer; got element type {_element_type(output_size)}"
        )
    _check_buffer("shmem", shmem, optional=True, memspace=cutlass.AddressSpace.smem)
    _check_buffer("tmp", tmp, optional=True, memspace=cutlass.AddressSpace.gmem)
    if output is None and compressor.direction != "decompress":
        raise TypeError("output may be None only for decompression, to query the decompressed size")
    # As in C++, the scratch buffers are required whenever the compressor needs them.
    _check_required("shmem", shmem, compressor.shmem_size_group)
    _check_required("tmp", tmp, compressor.tmp_size_group)
    # nvCOMPDx receives only the data pointers, so buffers with a static layout must be
    # contiguous and large enough.
    # A Python integer input_size is known while tracing, so the input must cover it.
    _check_bytes("input", input, input_size if isinstance(input_size, int) else 0)
    _check_bytes("output", output, _output_capacity(compressor))
    _check_bytes("output_size", output_size, 8)
    _check_bytes("shmem", shmem, compressor.shmem_size_group)
    _check_bytes("tmp", tmp, compressor.tmp_size_group)

    code, symbol = compile_compressor_execute(compressor, code_type=get_default_code_type())

    # The input size is passed by pointer.
    input_size_storage = cute.make_rmem_tensor((1,), cutlass.Uint64)
    input_size_storage[0] = cutlass.Uint64(input_size)

    # void symbol(const void* input, void* output, const unsigned long long* input_size,
    #             unsigned long long* output_size, unsigned char* shmem, unsigned char* tmp)
    device_func = cute.ffi(
        name=symbol,
        params_types=[llvm.PointerType.get()] * 6,
        source=ltoir_link_source(symbol, code.data),
    )
    device_func(
        generic_llvm_ptr(input),
        _ptr_or_null(output),
        generic_llvm_ptr(input_size_storage),
        generic_llvm_ptr(output_size),
        _ptr_or_null(shmem),
        _ptr_or_null(tmp),
    )
    add_link_library("nvcompdx_universal", get_universal_fatbin(), "fatbin")
