# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import math
import os
import warnings

import numpy as np
import pytest
from cuda import pathfinder

from nvmath.device import FFT

from ..helpers import fft_conv_perf_GFlops, print_aligned_table
from .helpers import random_complex, set_device, smallest_multiple, time_check_cupy

try:
    import cupy
except ImportError:
    cupy = None
import argparse

from .cpp_conv import FFTConvCpp
from .helpers_cpp import _read_version_defines, get_cufftdx_headers_version, get_libmathdx_cufftdx_version
from .numba_conv import FFTConvNumba
from .utils.common_axes import Compiler, all_compiler_params
from .utils.seeding import seeder  # noqa: F401

pytestmark = pytest.mark.usefixtures("seeder")

MIN_FREE_DEVICE_MEMORY = 12 * 1024**3

TEST_CASES = [
    (4, np.float32),
    (8, np.float32),
    (16, np.float32),
    (32, np.float32),
    (64, np.float32),
    (128, np.float32),
    (256, np.float32),
    (512, np.float32),
    (1024, np.float32),
    (2048, np.float32),
    (4096, np.float32),
    (4, np.float64),
    (8, np.float64),
    (16, np.float64),
    (32, np.float64),
    (64, np.float64),
    (128, np.float64),
    (256, np.float64),
    (512, np.float64),
    (1024, np.float64),
    (2048, np.float64),
]


def release_device_memory(compiler: Compiler):
    """Release memory cached by cupy and numba."""
    compiler.runtime.current_context().deallocations.clear()
    cupy.fft.config.get_plan_cache().clear()
    cupy.get_default_memory_pool().free_all_blocks()


def run_conv_perf(compiler: Compiler, test_cases):
    cols = [
        "size",
        "batch",
        "precision",
        "cupy [ms]",
        "Numba [ms]",
        "Nb+vec [ms]",
        "C++ [ms]",
        "cupy [GFlop/s]",
        "Numba [GFlop/s]",
        "Nb+vec [GFlop/s]",
        "C++ [GFlop/s]",
    ]

    data = []

    SM = set_device()
    ncycles = 10

    if cupy is None:
        pytest.skip("cupy is not available")

    # Each array is 64M complex elements (1 GiB in fp64), the peak is ~8 GiB.
    release_device_memory(compiler)
    free_memory, _ = cupy.cuda.runtime.memGetInfo()
    if free_memory < MIN_FREE_DEVICE_MEMORY:
        pytest.skip(f"needs {MIN_FREE_DEVICE_MEMORY / 2**30:.0f} GiB of free device memory, {free_memory / 2**30:.1f} GiB free")

    # The C++ kernel uses the block sizes suggested by libmathdx. They are only valid for
    # the cuFFTDx version bundled in libmathdx, so compare against C++ only when the
    # cuFFTDx headers have the same version.
    headers_version = get_cufftdx_headers_version()
    libmathdx_version = get_libmathdx_cufftdx_version()
    compare_cpp = headers_version == libmathdx_version
    if not compare_cpp:
        warnings.warn(
            f"Skipping the CUDA C++ comparison: cuFFTDx headers {headers_version} do not match "
            f"the cuFFTDx {libmathdx_version} bundled in libmathdx",
            stacklevel=1,
        )
    else:
        cudart_include = pathfinder.find_nvidia_header_directory("cudart")
        (cudart_version,) = _read_version_defines(os.path.join(cudart_include, "cuda_runtime_api.h"), ["CUDART_VERSION"])

        if cudart_version <= 12020:
            compare_cpp = False
            warnings.warn(
                f"Skipping the CUDA C++ comparison: CUDA runtime headers {cudart_version} are too old",
                stacklevel=1,
            )

    for size, precision in test_cases:
        # Figure out EPT/BPB
        BASE = FFT(
            fft_type="c2c",
            size=size,
            precision=precision,
            direction="forward",
            elements_per_thread="suggested",
            ffts_per_block="suggested",
            execution="Block",
            sm=SM,
        )

        ffts_per_block = BASE.ffts_per_block
        elements_per_thread = BASE.elements_per_thread
        min_batch = (1024 * 1024 * 64) // size
        batch = smallest_multiple(min_batch, ffts_per_block)
        assert batch % ffts_per_block == 0
        assert batch >= min_batch

        print(
            f"Numba vs cupy host APIs vs CUDA C++ (convolution), batch = {batch}, size = {size}, precision = {precision}, "
            f"bpb = {ffts_per_block}, ept = {elements_per_thread}"
        )

        # Drop the previous case's arrays before allocating new ones.
        input = filter = reference = None
        release_device_memory(compiler)

        #
        # cupy
        #
        input = random_complex((batch, size), precision, module=cupy)
        filter = random_complex((batch, size), precision, module=cupy)
        fun = lambda input, filter: cupy.fft.ifft(cupy.fft.fft(input, axis=-1) * filter, norm="forward", axis=-1)
        reference = fun(input, filter)

        t_cupy_ms = time_check_cupy(fun, reference, ncycles, input, filter)
        release_device_memory(compiler)

        #
        # Numba
        #
        numba_test = FFTConvNumba(
            compiler=compiler,
            size=size,
            precision=precision,
            fft_type="c2c",
            ffts_per_block=ffts_per_block,
            elements_per_thread=elements_per_thread,
            use_vectorized_load_store=False,
        )
        t_numba = numba_test.run(input=input, filter=filter, reference=reference, ncycles=ncycles)
        release_device_memory(compiler)

        #
        # Numba vectorized
        #
        numba_vectorized_test = FFTConvNumba(
            compiler=compiler,
            size=size,
            precision=precision,
            fft_type="c2c",
            ffts_per_block=ffts_per_block,
            elements_per_thread=elements_per_thread,
            use_vectorized_load_store=True,
        )
        t_numba_vectorized = numba_vectorized_test.run(input=input, filter=filter, reference=reference, ncycles=ncycles)
        release_device_memory(compiler)

        #
        # CUDA C++
        #
        if compare_cpp:
            test = FFTConvCpp(
                size=size,
                precision=precision,
                fft_type="c2c",
                sm=SM,
                ffts_per_block=ffts_per_block,
                elements_per_thread=elements_per_thread,
            )
            t_cpp = test.run(input=input, filter=filter, reference=reference, ncycles=ncycles)
            release_device_memory(compiler)
        else:
            t_cpp = {"time_ms": math.nan}

        data.append(
            {
                "size": size,
                "batch": batch,
                "precision": precision,
                "cupy [ms]": t_cupy_ms["time_ms"],
                "cupy [GFlop/s]": fft_conv_perf_GFlops(size, batch, t_cupy_ms["time_ms"]),
                "Numba [ms]": t_numba["time_ms"],
                "Numba [GFlop/s]": fft_conv_perf_GFlops(size, batch, t_numba["time_ms"]),
                "Nb+vec [ms]": t_numba_vectorized["time_ms"],
                "Nb+vec [GFlop/s]": fft_conv_perf_GFlops(size, batch, t_numba_vectorized["time_ms"]),
                "C++ [ms]": t_cpp["time_ms"],
                "C++ [GFlop/s]": fft_conv_perf_GFlops(size, batch, t_cpp["time_ms"]),
            }
        )

    print_aligned_table(cols, data)


@pytest.mark.parametrize("compiler", all_compiler_params())
def test(compiler):
    run_conv_perf(compiler, TEST_CASES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--precision", type=str, default="float32")
    parser.add_argument("--compiler", type=Compiler, choices=list(Compiler), default=Compiler.numba_cuda)
    args = parser.parse_args()

    size = args.size
    PREC_MAP = {"float32": np.float32, "float64": np.float64}
    precision = PREC_MAP[args.precision]

    run_conv_perf(args.compiler, [(size, precision)])
