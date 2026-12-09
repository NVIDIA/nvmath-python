# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/cuSolverDx/01_Linear_Solve/getrf_wo_pivot_block.cu
#

# This example demonstrates using cuSolverDx API to perform
# LU factorization without pivoting on a general MxN matrix.

import sys
import warnings
from pathlib import Path

import numpy as np
from numba_cuda_mlir import cuda

from nvmath.device import LUSolver

# Add parent directory to sys.path to access common libraries
sys.path.append(str(Path(__file__).resolve().parents[4]))
sys.path.append(str(Path(__file__).resolve().parents[3]))

from common import prepare_random_matrix, verify_relative_error  # type: ignore[misc, import-not-found]
from common_numba_cuda_mlir import load_to_shared_strided, store_from_shared_strided  # type: ignore[misc, import-not-found]

warnings.filterwarnings("ignore", module="numba")

_PREC_TABLE = {
    np.float32: 1e-4,
    np.float64: 1e-6,
}
_ABS_ERR = 1e-8


def main():
    solver = LUSolver(
        size=(60, 64),
        precision=np.float64,
        data_type="real",
        execution="Block",
        block_dim=(256, 1, 1),
        arrangement=("col_major", "col_major"),
    )

    n_a = solver.a_size()

    @cuda.jit
    def getrf_kernel(a, info):
        smem_a = cuda.shared.array(n_a, dtype=solver.value_type)

        load_to_shared_strided(a, smem_a, solver.a_shape, solver.a_strides())
        cuda.syncthreads()

        solver.factorize(smem_a, info)
        cuda.syncthreads()

        store_from_shared_strided(smem_a, a, solver.a_shape, solver.a_strides())

    a = prepare_random_matrix(
        solver.a_shape,
        solver.precision,
        is_complex=False,
        is_hermitian=False,
        is_diag_dom=True,  # Diagonal dominance ensures stability without pivoting
    )

    a_d = cuda.to_device(a)
    info_d = cuda.device_array(solver.info_shape, dtype=solver.info_type)

    getrf_kernel[1, solver.block_dim](a_d, info_d)
    cuda.synchronize()

    info_result = info_d.copy_to_host()
    a_result = a_d.copy_to_host()

    print(f"after cuSolverDx getrf kernel: info = {info_result[0]}")

    if info_result[0] != 0:
        raise RuntimeError(f"{info_result[0]}-th parameter is wrong")

    lower = np.tril(a_result)[:, :, : solver.m]
    u = np.triu(a_result)[:, : solver.n, :]
    idx = np.arange(min(solver.m, solver.n))
    lower[:, idx, idx] = 1
    a_recreated = lower @ u

    error = verify_relative_error(a_recreated[0], a[0], _PREC_TABLE[solver.precision], _ABS_ERR, solver)
    print(f"Success: LU factorization completed without errors; reconstruction error = {error}")


if __name__ == "__main__":
    main()
