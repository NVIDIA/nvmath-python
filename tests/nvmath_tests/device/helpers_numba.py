# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import ctypes

from cuda.bindings import driver as cudadrv

from .utils.common_axes import Compiler


def _get_cufunc(compiler: Compiler, kernel, *args):
    if compiler == Compiler.numba_cuda:
        from numba.cuda.typing import typeof as cuda_typeof

        return kernel.compile(tuple(cuda_typeof.typeof(a) for a in args)).library.get_cufunc()
    if compiler == Compiler.numba_cuda_mlir:
        from numba_cuda_mlir.numba_cuda.typing import typeof as cuda_typeof

        compiled = kernel.compile(tuple(cuda_typeof.typeof(a) for a in args))
        compiled._ensure_kernel_attrs()
        return compiled._code_library.get_cufunc()
    raise ValueError(f"Unknown compiler: {compiler}")


def set_max_dynamic_shared_size_bytes(compiler: Compiler, kernel, max_dynamic_smem_size, *args):
    """Opt in to dynamic shared memory above 48 KB (same as the device examples)."""
    cufunc = _get_cufunc(compiler, kernel, *args)
    # numba-cuda has two bindings backends, see NUMBA_CUDA_USE_NVIDIA_BINDING.
    if isinstance(cufunc.handle, ctypes.c_void_p):
        handle = cufunc.handle.value
    elif isinstance(cufunc.handle, cudadrv.CUkernel):
        err, handle = cudadrv.cuKernelGetFunction(cufunc.handle)
        if err != cudadrv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuKernelGetFunction failed: {err}")
    elif isinstance(cufunc.handle, cudadrv.CUfunction):
        handle = cufunc.handle
    else:
        raise RuntimeError(f"Unsupported cufunc.handle type: {type(cufunc.handle)}")

    (err,) = cudadrv.cuFuncSetAttribute(
        handle,
        cudadrv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        max_dynamic_smem_size,
    )
    if err != cudadrv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuFuncSetAttribute failed: {err}")


def run_and_time(compiler: Compiler, kernel, grid_dim, block_dim, shared_memory_size, ncycles, *args):
    cuda = compiler.runtime
    set_max_dynamic_shared_size_bytes(compiler, kernel, shared_memory_size, *args)
    stream = cuda.stream()
    start, stop = cuda.event(), cuda.event()
    cuda.synchronize()

    # warmup + jit
    kernel[grid_dim, block_dim, stream, shared_memory_size](*args)
    stream.synchronize()

    # time
    start.record(stream)
    for _ in range(ncycles):
        kernel[grid_dim, block_dim, stream, shared_memory_size](*args)
    stop.record(stream)
    stream.synchronize()

    time_ms = cuda.event_elapsed_time(start, stop) / ncycles
    return time_ms
