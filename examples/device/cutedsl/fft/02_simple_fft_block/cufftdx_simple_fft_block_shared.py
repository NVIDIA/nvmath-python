# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# CuTe DSL version of the Numba example
# examples/device/numba_cuda/fft/02_simple_fft_block/cufftdx_simple_fft_block_shared.py
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/cuFFTDx/02_simple_fft_block/simple_fft_block_shared.cu
#
# The FFT data is held in shared memory and `fft.execute` is called with the shared
# memory tensor only. CuTe DSL has no complex element type: complex values are stored
# as interleaved (real, imag) pairs in tensors of the real precision type.
#

import cupy as cp
import cutlass
import cutlass.cute as cute
import numpy as np
from cutlass.cute.runtime import from_dlpack
from cutlass.memory import SmemAllocator

from nvmath.device import FFT


def main():
    fft = FFT(
        fft_type="c2c",
        size=128,
        precision=np.float32,
        direction="forward",
        elements_per_thread=8,
        ffts_per_block=2,
        execution="Block",
    )

    size = fft.size
    elements_per_thread = fft.elements_per_thread
    stride = fft.stride
    block_dim = fft.block_dim
    # Shared memory must hold all FFTs of the block, and at least the cuFFTDx workspace.
    shared_memory_size = max(fft.shared_memory_size, np.complex64(1.0).itemsize * size * fft.ffts_per_block)

    @cute.kernel
    def kernel(data: cute.Tensor):
        shared_mem = SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_layout(shared_memory_size // 4), byte_alignment=16
        )

        tid, local_fft_id, _ = cute.arch.thread_idx()

        # The FFTs of the block are stored one after another in shared memory.
        ffts = fft.ffts_per_block
        smem_data = cute.make_tensor(shared_mem.iterator, cute.make_layout((ffts, 2 * size), stride=(2 * size, 1)))

        # Copy with the cuFFTDx data distribution, a (thread, value) -> (fft, real index)
        # layout over the (ffts_per_block, 2 * size) tile: thread (tid, local_fft_id)
        # copies the complex elements tid + i * stride, i < elements_per_thread, as
        # (real, imag) pairs.
        tv_layout = cute.make_layout(
            ((stride, ffts), (2, elements_per_thread)),
            stride=((2 * ffts, 1), (ffts, 2 * stride * ffts)),
        )
        # Each copy moves one (real, imag) pair.
        copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=64)
        tiled_copy = cute.make_tiled_copy(copy_atom, tv_layout, (ffts, 2 * size))
        thr_copy = tiled_copy.get_slice(tid + local_fft_id * block_dim.x)

        thread_gmem = thr_copy.partition_S(data)
        thread_smem = thr_copy.partition_D(smem_data)

        cute.copy(tiled_copy, thread_gmem, thread_smem)

        cute.arch.sync_threads()

        fft.execute(shared_mem)

        cute.arch.sync_threads()

        cute.copy(tiled_copy, thread_smem, thread_gmem)

    @cute.jit
    def launch(data: cute.Tensor):
        kernel(data).launch(
            grid=(1, 1, 1),
            block=(block_dim.x, block_dim.y, block_dim.z),
            smem=shared_memory_size,
        )

    data = np.empty((fft.ffts_per_block, size), dtype=np.complex64)
    for i in range(fft.ffts_per_block * size):
        data.flat[i] = i - 1j * i

    print("input [1st FFT]:")
    for i in range(size):
        print(f"{data[0, i].real} {data[0, i].imag}")

    data_d = cp.asarray(data.view(np.float32))

    # CuPy allocations are 256-byte aligned; the alignment enables vectorized copies.
    launch(from_dlpack(data_d, assumed_align=16))
    cp.cuda.Device().synchronize()

    data_test = cp.asnumpy(data_d).view(np.complex64)

    print("output [1st FFT]:")
    for i in range(size):
        print(f"{data_test[0, i].real} {data_test[0, i].imag}")

    data_ref = np.fft.fft(data, axis=-1)
    error = np.linalg.norm(data_test - data_ref) / np.linalg.norm(data_ref)
    assert error < 1e-5

    print("Success")


if __name__ == "__main__":
    main()
