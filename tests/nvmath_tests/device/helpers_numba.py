# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import ctypes

from cuda.bindings import driver as cudadrv
from numba import cuda
from numba.cuda.typing import typeof as cuda_typeof


def set_max_dynamic_shared_size_bytes(kernel, max_dynamic_smem_size, *args):
    """Opt in to dynamic shared memory above 48 KB (same as the device examples)."""
    cufunc = kernel.compile(tuple(cuda_typeof.typeof(a) for a in args)).library.get_cufunc()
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


def run_and_time(kernel, grid_dim, block_dim, shared_memory_size, ncycles, *args):
    ## Numba
    set_max_dynamic_shared_size_bytes(kernel, shared_memory_size, *args)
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


@cuda.jit(device=True, forceinline=True)
def shared_store_3d(smem, gmem, bid, M, N, BLOCK_SIZE):
    for index in range(cuda.threadIdx.x, M * N, BLOCK_SIZE):
        row = index % M
        col = index // M
        # smem is in fortran order
        # gmem is in fortran order
        gmem[bid, row, col] = smem[row + col * M]


@cuda.jit(device=True, forceinline=True)
def shared_load_3d(gmem, smem, bid, M, N, BLOCK_SIZE):
    for index in range(cuda.threadIdx.x, M * N, BLOCK_SIZE):
        row = index % M
        col = index // M
        # smem is in fortran order
        # gmem is in fortran order
        smem[row + col * M] = gmem[bid, row, col]
