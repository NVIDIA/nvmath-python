# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# CuTe DSL version of the Numba example
# examples/device/numba_cuda/fft/01_simple_fft_thread/cufftdx_simple_fft_thread.py
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/cuFFTDx/01_simple_fft_thread/simple_fft_thread.cu
#
# CuTe DSL has no complex element type: complex values are stored as interleaved
# (real, imag) pairs in tensors of the real precision type.
#

import cupy as cp
import cutlass
import cutlass.cute as cute
import numpy as np
from cutlass.cute.runtime import from_dlpack

from nvmath.device import FFT


def main():
    threads_count = 4

    fft = FFT(fft_type="c2c", size=8, precision=np.float64, direction="forward", execution="Thread")

    elements_per_thread = fft.elements_per_thread

    @cute.kernel
    def kernel(data: cute.Tensor):
        local_fft_id, _, _ = cute.arch.thread_idx()

        # Each thread computes a whole FFT: a (thread, value) -> (fft, real index) layout
        # over the (threads_count, 2 * size) tile gives thread t row t, with each complex
        # value stored as a (real, imag) pair.
        tv_layout = cute.make_layout((threads_count, 2 * elements_per_thread), stride=(1, threads_count))
        # Each copy moves one (real, imag) pair.
        copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float64, num_bits_per_copy=128)
        tiled_copy = cute.make_tiled_copy(copy_atom, tv_layout, (threads_count, 2 * fft.size))
        thr_copy = tiled_copy.get_slice(local_fft_id)

        thread_gmem = thr_copy.partition_S(data)
        thread_data = cute.make_rmem_tensor_like(thread_gmem)

        cute.copy(tiled_copy, thread_gmem, thread_data)

        fft.execute(thread_data)

        cute.copy(tiled_copy, thread_data, thread_gmem)

    @cute.jit
    def launch(data: cute.Tensor):
        kernel(data).launch(grid=(1, 1, 1), block=(threads_count, 1, 1))

    data = np.zeros((threads_count, fft.size), dtype=np.complex128)
    for i in range(threads_count):
        for j in range(fft.size):
            val = i * fft.size + j
            data[i, j] = val - 1j * val

    print("input [1st FFT]:")
    for i in range(fft.size):
        print(f"{data[0, i].real} {data[0, i].imag}")

    data_d = cp.asarray(data.view(np.float64))

    # CuPy allocations are 256-byte aligned; the alignment enables vectorized copies.
    launch(from_dlpack(data_d, assumed_align=16))
    cp.cuda.Device().synchronize()

    data_test = cp.asnumpy(data_d).view(np.complex128)

    print("output [1st FFT]:")
    for i in range(fft.size):
        print(f"{data_test[0, i].real} {data_test[0, i].imag}")

    data_ref = np.fft.fft(data, axis=-1)
    error = np.linalg.norm(data_test - data_ref) / np.linalg.norm(data_ref)
    assert error < 1e-5
    print("Success")


if __name__ == "__main__":
    main()
