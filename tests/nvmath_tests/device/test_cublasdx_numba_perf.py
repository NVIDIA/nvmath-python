# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

try:
    import cupy
except ImportError:
    cupy = None

from nvmath.device import TransposeMode
from nvmath.device.common_cuda import ComputeCapability

from ..helpers import print_aligned_table
from .cpp_gemm_batched import MatmulBatchedCpp
from .cpp_gemm_loop import MatmulLoopCpp
from .helpers import random_real, set_device, time_check_cupy
from .helpers_cpp import get_cccl_version, get_cutlass_version
from .numba_gemm_batched import NumbaGemmBatched
from .numba_gemm_loop import NumbaGemmLoop
from .utils.common_axes import all_compiler_params
from .utils.seeding import seeder  # noqa: F401

# NVBug: 7112555
_CUTLASS_VERSION = get_cutlass_version()
_CCCL_VERSION = get_cccl_version()
pytestmark = [
    pytest.mark.skipif(
        _CUTLASS_VERSION < (4, 3, 0) and _CCCL_VERSION >= (3, 2, 0),
        reason=(
            f"CUTLASS {'.'.join(map(str, _CUTLASS_VERSION))} headers do not compile with NVRTC "
            f"and CCCL {'.'.join(map(str, _CCCL_VERSION))} (needs CUTLASS 4.3+ for CCCL 3.2+)"
        ),
    ),
    pytest.mark.usefixtures("seeder"),
]


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_batched_gemm_perf(compiler):
    TEST_CASES = [
        ((8, 8, 8), 65536, 1),
        ((8, 8, 8), 65536, 10),
        ((8, 8, 8), 65536, 100),
        ((8, 16, 8), 65536, 1),
        ((8, 16, 8), 65536, 10),
        ((8, 16, 8), 65536, 100),
        ((16, 16, 8), 65536, 1),
        ((16, 16, 8), 65536, 10),
        ((16, 16, 8), 65536, 100),
        ((32, 32, 64), 65536, 1),
        ((32, 32, 64), 65536, 10),
        ((32, 32, 64), 65536, 100),
    ]

    cols = ["m", "n", "k", "batch", "repeat", "cupy [ms]", "Numba [ms]", "C++ [ms]"]

    data = []

    for size, batch, repeat in TEST_CASES:
        print(f"Numba vs cupy host APIs (batched gemms), size {size}, batch {batch}, repeat {repeat}")

        m, n, k = size
        ncycles = 1
        SM = set_device()
        if SM.major * 100 + SM.minor * 10 not in {900, 1000, 1030, 1100}:
            SM = ComputeCapability(SM.major, SM.minor)

        if cupy is None:
            pytest.skip("cupy is not available")
        a = random_real((batch, m, k), np.float32, module=cupy)
        b = random_real((batch, k, n), np.float32, module=cupy)
        reference = cupy.einsum("bmk,bkn->bmn", a, b)

        def fun(a, b, repeat=repeat):
            for _ in range(repeat):
                out = cupy.einsum("bmk,bkn->bmn", a, b)
            return out

        t_cupy = time_check_cupy(fun, reference, ncycles, a, b)
        t_cpp = MatmulBatchedCpp(size=size, precision=np.float32, data_type="real", sm=SM, block_size=32, repeat=repeat).run(
            a=a, b=b, reference=reference, ncycles=ncycles
        )
        t_numba = NumbaGemmBatched(
            compiler=compiler, size=size, precision=np.float32, data_type="real", block_size=32, repeat=repeat
        ).run(a=a, b=b, reference=reference, ncycles=ncycles)

        data.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "batch": batch,
                "repeat": repeat,
                "cupy [ms]": t_cupy["time_ms"],
                "Numba [ms]": t_numba["time_ms"],
                "C++ [ms]": t_cpp["time_ms"],
            }
        )

    print_aligned_table(cols, data)


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_gemm_loop_perf(compiler):
    TEST_CASES = [((4, 4, 4), 100000), ((8, 8, 8), 100000), ((16, 16, 16), 100000), ((32, 32, 32), 10000)]

    cols = ["m", "n", "k", "repeat", "Numba [ms]", "C++ [ms]"]

    data = []

    for size, repeat in TEST_CASES:
        print(f"Numba vs CUDA C++ (gemm loop), size = {size}, repeat = {repeat}")

        SM = set_device()
        if SM.major * 100 + SM.minor * 10 not in {900, 1000, 1030, 1100}:
            SM = ComputeCapability(SM.major, SM.minor)
        m, n, k = size
        block_size = 128
        trans = TransposeMode("non_transposed", "non_transposed")
        if cupy is None:
            pytest.skip("cupy is not available")
        a = cupy.ones((m, k), dtype=np.float32)
        b = cupy.ones((k, n), dtype=np.float32)
        reference = a.dot(b)

        args = {
            "size": (m, n, k),
            "precision": np.float32,
            "data_type": "real",
            "transpose_mode": trans,
            "block_size": block_size,
        }

        run_args = {"a": a, "b": b, "reference": reference, "ncycles": 10}

        mm_cpp = MatmulLoopCpp(**args, sm=SM, repeat=repeat).run(**run_args)
        mm_cpp_2 = MatmulLoopCpp(**args, sm=SM, repeat=2 * repeat).run(**run_args)

        print("------------------------------")

        mm_numba = NumbaGemmLoop(compiler, **args, repeat=repeat).run(**run_args)
        mm_numba_2 = NumbaGemmLoop(compiler, **args, repeat=2 * repeat).run(**run_args)

        print("------------------------------")

        time_cpp_ms = mm_cpp_2["time_ms"] - mm_cpp["time_ms"]
        time_numba_ms = mm_numba_2["time_ms"] - mm_numba["time_ms"]

        print("> CUDA C++ ", time_cpp_ms)
        print("> Numba ", time_numba_ms)

        data.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "repeat": repeat,
                "Numba [ms]": time_numba_ms,
                "C++ [ms]": time_cpp_ms,
            }
        )

    print_aligned_table(cols, data)
