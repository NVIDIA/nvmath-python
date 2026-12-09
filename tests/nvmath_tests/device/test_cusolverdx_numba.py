# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import importlib
from collections.abc import Sequence

import numpy as np
import pytest
import scipy

from nvmath.device import (
    CholeskySolver,
    LeastSquaresSolver,
    LQFactorize,
    LQMultiply,
    LUPivotSolver,
    LUSolver,
    QRFactorize,
    QRMultiply,
    Solver,
    TriangularSolver,
    compile_solver_execute,
)
from nvmath.device.cusolverdx_backend import _ENABLE_CUSOLVERDX_0_4

from .cusolverdx_common import (
    load_strided_2d,
    load_strided_3d,
    load_strided_3d_thread,
    prepare_random_matrix,
    store_strided_2d,
    store_strided_3d,
    store_strided_3d_thread,
    verify_relative_error,
    verify_triangular_relative_error,
)
from .helpers import requires_ctk
from .utils.common_axes import all_compiler_params
from .utils.seeding import seeder  # noqa: F401

pytestmark = [requires_ctk((12, 6, 85)), pytest.mark.usefixtures("seeder")]  # CTK 12.6 Update 3

_PREC_TABLE = {
    np.float32: 1e-4,
    np.float64: 1e-6,
}
_ABS_ERR = 1e-8
_BATCHES_PER_BLOCK = 3

# ======================================
# Helpers
# ======================================


def reconstruct_qr(a: np.ndarray, tau: np.ndarray, n_rows: int, tau_size: int) -> np.ndarray:
    r = np.triu(a)
    q = np.identity(n_rows, dtype=a.dtype)

    for i in range(tau_size):
        v = np.zeros((n_rows, 1), dtype=a.dtype)
        v[i, 0] = 1.0
        v[i + 1 :, 0] = a[i + 1 :, i]

        q = q @ (np.identity(n_rows, dtype=a.dtype) - tau[i] * (v @ v.T.conj()))

    return q, q @ r


def reconstruct_lq(a: np.ndarray, tau: np.ndarray, n_cols: int, tau_size: int) -> np.ndarray:
    lower = np.tril(a)
    q = np.identity(n_cols, dtype=a.dtype)

    for i in range(tau_size - 1, -1, -1):
        v = np.zeros((n_cols, 1), dtype=a.dtype)
        v[i, 0] = 1.0
        v[i + 1 :, 0] = a[i, i + 1 :].T.conj()

        q = q @ (np.identity(n_cols, dtype=a.dtype) - tau[i] * (v @ v.T.conj())).T.conj()

    return q, lower @ q


def _axis_combinations(n_cases: int, axes: Sequence[Sequence]) -> list[tuple]:
    """
    Pick n_cases so every pair of binary-axis values appears at least
    once (pairwise).

    See https://en.wikipedia.org/wiki/Orthogonal_array_testing
    """
    _XOR_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    n_cases = min(n_cases, 2 ** len(axes))

    for axis in axes:
        assert len(axis) == 2

    assert len(axes) <= 4 + len(_XOR_PAIRS)

    cases = []
    for i in range(n_cases):
        bits = [(i >> k) & 1 for k in range(4)]
        case = []

        for binary_count, axis in enumerate(axes):
            if binary_count < 4:
                idx = bits[binary_count]
            else:
                a, b = _XOR_PAIRS[binary_count - 4]
                idx = bits[a] ^ bits[b]
            case.append(axis[idx])

        cases.append(tuple(case))

    return cases


# ======================================
# Load/Store tests
# ======================================


@pytest.mark.parametrize(
    "storage",
    [
        (32, 32, 32, "col_major"),
        (17, 21, 23, "col_major"),
        (8, 8, 9, "row_major"),
        (3, 3, 5, "row_major"),
        (20, 24, 33, "col_major"),
    ],
)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_load_store(compiler, storage):
    cuda = compiler.runtime
    m, n, ld, arr = storage
    batches = 1

    a = prepare_random_matrix(shape=(batches, m, n), dtype=np.float32, is_hermitian=True, is_diag_dom=True)
    a_d = cuda.to_device(a)
    b = np.zeros((batches, m, n), dtype=np.float32)
    b_d = cuda.to_device(b)

    @cuda.jit
    def f(a, b):
        smem = cuda.shared.array(shape=(0,), dtype=np.byte, alignment=16)
        a_shared = smem.view(np.float32)
        if arr == "col_major":
            strides = (m * ld, 1, ld)
        else:
            strides = (n * ld, ld, 1)
        load_strided_3d(a, a_shared, (batches, m, n), strides)
        store_strided_3d(a_shared, b, (batches, m, n), strides)

    f[1, m * n, 0, m * n * 4 * 3](a_d, b_d)
    cuda.synchronize()
    b_h = b_d.copy_to_host()
    assert np.linalg.norm(b_h - a) == 0.0


# ======================================
# Cholesky
# ======================================


_POTRF_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((5, 5), None), ((5, 5), (7, 9))],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("col_major", "row_major")],
        ["real", "complex"],
        ["upper", "lower"],
        [None, "suggested"],
    ],
)
# Not covered in generated cases:
# complex Hermitian + compiletime_ld + custom ld, both fill modes
_POTRF_CASES.append(
    ("compiletime_ld", ((5, 5), (7, 9)), np.float64, ("col_major", "row_major"), "complex", "upper", "suggested")
)
_POTRF_CASES.append(
    ("compiletime_ld", ((5, 5), (7, 9)), np.float64, ("col_major", "row_major"), "complex", "lower", "suggested")
)


@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,fill_mode,block_dim", _POTRF_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_func_potrf(compiler, api, storage, precision, arrangement, data_type, fill_mode, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage
    solver = CholeskySolver(
        size=size,
        execution="Block",
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        fill_mode=fill_mode,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )
    assert solver._factorize.block_dim == solver._solve.block_dim
    assert solver._factorize.batches_per_block == solver._solve.batches_per_block
    assert solver._factorize.leading_dimensions == solver._solve.leading_dimensions

    n_a = solver.a_size()

    @cuda.jit
    def f(a, info):
        a_shared = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, a_shared, solver.a_shape, solver.a_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.factorize(a_shared, info)
        else:
            solver.factorize(a_shared, info, lda=solver.lda)
        cuda.syncthreads()

        store_strided_3d(a_shared, a, solver.a_shape, solver.a_strides())

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
        is_positive_definite=True,
    )

    a_d = cuda.to_device(a)
    info_d = cuda.device_array(solver.info_shape, dtype=solver.info_type)

    f[1, solver.block_dim](a_d, info_d)
    cuda.synchronize()

    info_result = info_d.copy_to_host()
    a_result = a_d.copy_to_host()

    for batch in range(solver.batches_per_block):
        assert info_result[batch] == 0
        numpy_result = scipy.linalg.cholesky(a[batch], lower=(solver.fill_mode == "lower"))
        verify_triangular_relative_error(
            a_result[batch], numpy_result, _PREC_TABLE[solver.precision], _ABS_ERR, solver, solver.fill_mode
        )


_POTRS_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((9, 9, 9), None), ((9, 9, 9), (11, 13))],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("col_major", "row_major")],
        ["real", "complex"],
        ["upper", "lower"],
        [None, "suggested"],
    ],
)
# Not covered in generated cases:
# complex Hermitian solve + compiletime_ld + custom ld, both fill modes
_POTRS_CASES.append(
    ("compiletime_ld", ((9, 9, 9), (11, 13)), np.float64, ("col_major", "row_major"), "complex", "upper", "suggested")
)
_POTRS_CASES.append(
    ("compiletime_ld", ((9, 9, 9), (11, 13)), np.float64, ("col_major", "row_major"), "complex", "lower", "suggested")
)


@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,fill_mode,block_dim", _POTRS_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_func_potrs(compiler, api, storage, precision, arrangement, data_type, fill_mode, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage
    solver = CholeskySolver(
        size=size,
        execution="Block",
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        fill_mode=fill_mode,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )
    assert solver._factorize.block_dim == solver._solve.block_dim
    assert solver._factorize.batches_per_block == solver._solve.batches_per_block
    assert solver._factorize.leading_dimensions == solver._solve.leading_dimensions

    n_a = solver.a_size()
    n_b = solver.b_size()

    @cuda.jit
    def f(a, b):
        smem_a = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(n_b, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, solver.a_shape, solver.a_strides())
        load_strided_3d(b, smem_b, solver.b_shape, solver.b_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.solve(smem_a, smem_b)
        else:
            solver.solve(smem_a, smem_b, lda=solver.lda, ldb=solver.ldb)
        cuda.syncthreads()

        store_strided_3d(smem_b, b, solver.b_shape, solver.b_strides())

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
        is_positive_definite=True,
    )
    b = prepare_random_matrix(
        solver.b_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )

    a_factorized = a.copy()
    for batch in range(solver.batches_per_block):
        a_factorized[batch] = scipy.linalg.cholesky(a[batch], lower=(solver.fill_mode == "lower"))

    a_d = cuda.to_device(a_factorized)
    b_d = cuda.to_device(b)
    f[1, solver.block_dim](a_d, b_d)
    cuda.synchronize()
    b_result = b_d.copy_to_host()

    for batch in range(solver.batches_per_block):
        scipy_sol = scipy.linalg.cho_solve((a_factorized[batch], solver.fill_mode == "lower"), b[batch])
        verify_relative_error(b_result[batch], scipy_sol, _PREC_TABLE[solver.precision], _ABS_ERR, solver)


# ======================================
# LU
# ======================================


@pytest.mark.parametrize("api", ["runtime_ld", "compiletime_ld"])
@pytest.mark.parametrize("size", [(7, 5), (11, 7), (11, 3), (7, 13), (17, 21), (23, 33), (2, 8), (8, 2)])
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_lu_solver_factorize_only_solve_fail(compiler, api, size):
    cuda = compiler.runtime
    solver = LUSolver(
        size=size,
        execution="Block",
        precision=np.float32,
    )
    n_a = solver.a_size()
    n_b = solver.b_size()

    @cuda.jit
    def solve(a, b, info):
        smem_a = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(n_b, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, solver.a_shape, solver.a_strides())
        load_strided_3d(b, smem_b, solver.b_shape, solver.b_strides())
        cuda.syncthreads()

        solver.factorize(smem_a, info)
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.solve(smem_a, smem_b)
        else:
            solver.solve(smem_a, smem_b, lda=solver.lda, ldb=solver.ldb)
        cuda.syncthreads()

        store_strided_3d(smem_b, b, solver.b_shape, solver.b_strides())

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
    )
    b = prepare_random_matrix(
        solver.b_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    info_d = cuda.device_array(solver.info_shape, dtype=solver.info_type)

    with pytest.raises(
        RuntimeError,
        match=(
            "Device function: solve is not available with this configuration: Operation is permitted only for square matrices"
        ),
    ):
        solve[1, solver.block_dim](a_d, b_d, info_d)
        cuda.synchronize()


_LU_FACTORIZE_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((8, 12), None), ((8, 12), (13, 13))],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("row_major", "row_major")],
        ["real", "complex"],
        [None, "suggested"],
    ],
)
# Not covered in generated cases:
# complex + compiletime_ld + custom ld
_LU_FACTORIZE_CASES.append(
    ("compiletime_ld", ((8, 12), (13, 13)), np.float64, ("row_major", "row_major"), "complex", "suggested")
)


@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,block_dim", _LU_FACTORIZE_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_lu_solver_factorize(compiler, api, storage, precision, arrangement, data_type, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    solver = LUSolver(
        execution="Block",
        size=size,
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        transpose_mode="non_transposed",
        block_dim=block_dim,
    )
    if solver._solve is not None:
        assert solver._factorize.block_dim == solver._solve.block_dim
        assert solver._factorize.batches_per_block == solver._solve.batches_per_block
        assert solver._factorize.leading_dimensions == solver._solve.leading_dimensions
    n_a = solver.a_size()

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_diag_dom=True,
        is_complex=(solver.data_type == "complex"),
    )

    @cuda.jit
    def factorize(a, info):
        a_shared = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, a_shared, solver.a_shape, solver.a_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.factorize(a_shared, info)
        else:
            solver.factorize(a_shared, info, lda=solver.lda)
        cuda.syncthreads()

        store_strided_3d(a_shared, a, solver.a_shape, solver.a_strides())

    a_d = cuda.to_device(a)
    info_d = cuda.device_array(solver.info_shape, dtype=solver.info_type)

    factorize[1, solver.block_dim](a_d, info_d)
    cuda.synchronize()

    info_result = info_d.copy_to_host()
    a_result = a_d.copy_to_host()

    lower = np.tril(a_result)[:, :, : solver.m]
    u = np.triu(a_result)[:, : solver.n, :]
    idx = np.arange(min(solver.m, solver.n))
    lower[:, idx, idx] = 1
    a_recreated = lower @ u

    for batch in range(solver.batches_per_block):
        assert info_result[batch] == 0
        verify_relative_error(a_recreated[batch], a[batch], _PREC_TABLE[solver.precision], _ABS_ERR, solver)


_LU_SOLVER_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((11, 11, 7), None), ((11, 11, 7), (13, 13))],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("col_major", "row_major")],
        ["real", "complex"],
        ["non_transposed", "transposed"],
        [None, "suggested"],
    ],
)

# Not covered in generated cases:
# conj_transposed + multi-RHS (k=7) + compiletime_ld + custom ld
_LU_SOLVER_CASES.append(
    ("compiletime_ld", ((11, 11, 7), (13, 13)), np.float64, ("col_major", "row_major"), "complex", "transposed", "suggested")
)
_LU_SOLVER_CASES.append(
    (
        "compiletime_ld",
        ((11, 11, 7), (13, 13)),
        np.float64,
        ("col_major", "row_major"),
        "complex",
        "non_transposed",
        "suggested",
    )
)


@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,transpose_mode,block_dim", _LU_SOLVER_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_lu_solver(compiler, api, storage, precision, arrangement, data_type, transpose_mode, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    if transpose_mode == "transposed" and data_type == "complex":
        transpose_mode = "conj_transposed"

    solver = LUSolver(
        size=size,
        execution="Block",
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        transpose_mode=transpose_mode,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )
    assert solver._factorize.block_dim == solver._solve.block_dim
    assert solver._factorize.batches_per_block == solver._solve.batches_per_block
    assert solver._factorize.leading_dimensions == solver._solve.leading_dimensions

    n_a = solver.a_size()
    n_b = solver.b_size()

    @cuda.jit
    def factorize(a, info):
        a_shared = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, a_shared, solver.a_shape, solver.a_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.factorize(a_shared, info)
        else:
            solver.factorize(a_shared, info, lda=solver.lda)
        cuda.syncthreads()

        store_strided_3d(a_shared, a, solver.a_shape, solver.a_strides())

    @cuda.jit
    def solve(a, b):
        smem_a = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(n_b, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, solver.a_shape, solver.a_strides())
        load_strided_3d(b, smem_b, solver.b_shape, solver.b_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.solve(smem_a, smem_b)
        else:
            solver.solve(smem_a, smem_b, lda=solver.lda, ldb=solver.ldb)
        cuda.syncthreads()

        store_strided_3d(smem_b, b, solver.b_shape, solver.b_strides())

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
    )
    b = prepare_random_matrix(
        solver.b_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )

    if transpose_mode != "non_transposed":
        a_transposed = np.ascontiguousarray(a.conj().transpose(0, 2, 1))
    else:
        a_transposed = a.copy()

    a_d = cuda.to_device(a_transposed)
    info_d = cuda.device_array(solver.info_shape, dtype=solver.info_type)

    factorize[1, solver.block_dim](a_d, info_d)
    cuda.synchronize()

    info_result = info_d.copy_to_host()
    a_result = a_d.copy_to_host()

    lower = np.tril(a_result)
    u = np.triu(a_result)
    idx = np.arange(min(solver.m, solver.n))
    lower[:, idx, idx] = 1
    a_recreated = lower @ u

    if transpose_mode != "non_transposed":
        a_recreated = np.ascontiguousarray(a_recreated.conj().transpose(0, 2, 1))

    for batch in range(solver.batches_per_block):
        assert info_result[batch] == 0
        verify_relative_error(a_recreated[batch], a[batch], _PREC_TABLE[solver.precision], _ABS_ERR, solver)

    b_d = cuda.to_device(b)
    solve[1, solver.block_dim](a_d, b_d)
    cuda.synchronize()
    b_result = b_d.copy_to_host()

    for batch in range(solver.batches_per_block):
        b_recreated = np.matmul(a[batch], b_result[batch])
        verify_relative_error(b_recreated, b[batch], _PREC_TABLE[solver.precision], _ABS_ERR, solver)


# ======================================
# Triangular
# ======================================


_TRIANGULAR_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((17, 19), None), ((7, 9), (11, 13))],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("col_major", "row_major")],
        ["real", "complex"],
        ["upper", "lower"],
        ["non_transposed", "transposed"],
        ["left", "right"],
        ["non_unit", "unit"],
        [None, "suggested"],
    ],
)
# Not covered in generated cases:
# 5-way (data x fill x trans x side x diag) corners, both pairs
_TRIANGULAR_CASES.append(
    (
        "compiletime_ld",
        ((7, 9), (11, 13)),
        np.float64,
        ("col_major", "row_major"),
        "complex",
        "upper",
        "transposed",
        "right",
        "unit",
        "suggested",
    )
)
_TRIANGULAR_CASES.append(
    (
        "runtime_ld",
        ((7, 9), (11, 13)),
        np.float64,
        ("col_major", "row_major"),
        "complex",
        "lower",
        "transposed",
        "left",
        "unit",
        "suggested",
    )
)
_TRIANGULAR_CASES.append(
    (
        "compiletime_ld",
        ((17, 19), None),
        np.float32,
        ("col_major", "col_major"),
        "real",
        "upper",
        "non_transposed",
        "right",
        "unit",
        None,
    )
)
_TRIANGULAR_CASES.append(
    (
        "runtime_ld",
        ((17, 19), None),
        np.float32,
        ("col_major", "col_major"),
        "real",
        "lower",
        "transposed",
        "right",
        "non_unit",
        None,
    )
)


@pytest.mark.parametrize(
    "api,storage,precision,arrangement,data_type,fill_mode,transpose_mode,side,diag,block_dim",
    _TRIANGULAR_CASES,
)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_triangular_solver(
    compiler, api, storage, precision, arrangement, data_type, fill_mode, transpose_mode, side, diag, block_dim
):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    if transpose_mode == "transposed" and data_type == "complex":
        transpose_mode = "conj_transposed"

    solver = TriangularSolver(
        size=size,
        execution="Block",
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        side=side,
        fill_mode=fill_mode,
        diag=diag,
        transpose_mode=transpose_mode,
        block_dim=block_dim,
    )

    n_a = solver.a_size()
    n_b = solver.b_size()

    @cuda.jit
    def f(a, b):
        smem_a = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(n_b, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, solver.a_shape, solver.a_strides())
        load_strided_3d(b, smem_b, solver.b_shape, solver.b_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.solve(smem_a, smem_b)
        else:
            solver.solve(smem_a, smem_b, lda=solver.lda, ldb=solver.ldb)
        cuda.syncthreads()

        store_strided_3d(smem_b, b, solver.b_shape, solver.b_strides())

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )
    b = prepare_random_matrix(
        solver.b_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    f[1, solver.block_dim](a_d, b_d)

    cuda.synchronize()
    b_result = b_d.copy_to_host()

    scipy_trans = 0 if solver.transpose_mode == "non_transposed" else 1 if solver.transpose_mode == "transposed" else 2
    for batch in range(solver.batches_per_block):
        if side == "left":
            scipy_sol = scipy.linalg.solve_triangular(
                a[batch],
                b[batch],
                lower=(solver.fill_mode == "lower"),
                trans=scipy_trans,
                unit_diagonal=(solver.diag == "unit"),
            )
        else:
            # x @ A = B
            # <=>
            # A^T @ x^T = B^T
            scipy_sol = scipy.linalg.solve_triangular(
                a[batch].T,
                b[batch].T,
                lower=(solver.fill_mode == "upper"),  # Note: A is transposed!
                trans=scipy_trans,
                unit_diagonal=(solver.diag == "unit"),
            ).T

        verify_relative_error(b_result[batch], scipy_sol, _PREC_TABLE[solver.precision], _ABS_ERR, solver)


# ======================================
# LU with partial pivoting
# ======================================


@pytest.mark.parametrize("api", ["runtime_ld", "compiletime_ld"])
@pytest.mark.parametrize("size", [(7, 5), (11, 7), (11, 3), (7, 13), (17, 21), (23, 33), (2, 8), (8, 2)])
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_lu_partial_pivot_solver_factorize_only_solve_fail(compiler, api, size):
    cuda = compiler.runtime
    solver = LUPivotSolver(
        size=size,
        execution="Block",
        precision=np.float32,
    )
    n_a = solver.a_size()
    n_b = solver.b_size()

    @cuda.jit
    def solve(a, b, ipiv, info):
        smem_a = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(n_b, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, solver.a_shape, solver.a_strides())
        load_strided_3d(b, smem_b, solver.b_shape, solver.b_strides())
        cuda.syncthreads()

        solver.factorize(smem_a, ipiv, info)
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.solve(smem_a, ipiv, smem_b)
        else:
            solver.solve(smem_a, ipiv, smem_b, lda=solver.lda, ldb=solver.ldb)
        cuda.syncthreads()

        store_strided_3d(smem_b, b, solver.b_shape, solver.b_strides())

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
    )
    b = prepare_random_matrix(
        solver.b_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    ipiv_d = cuda.device_array(solver.ipiv_shape, dtype=solver.ipiv_type)
    info_d = cuda.device_array(solver.info_shape, dtype=solver.info_type)

    with pytest.raises(
        RuntimeError,
        match=(
            "Device function: solve is not available with this configuration: Operation is permitted only for square matrices"
        ),
    ):
        solve[1, solver.block_dim](a_d, b_d, ipiv_d, info_d)
        cuda.synchronize()


_LU_PIVOT_FACTORIZE_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((3, 5), None), ((3, 5), (7, 7))],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("row_major", "row_major")],
        ["real", "complex"],
        [None, "suggested"],
    ],
)
# Not covered in generated cases:
# complex + compiletime_ld + custom ld
_LU_PIVOT_FACTORIZE_CASES.append(
    ("compiletime_ld", ((3, 5), (7, 7)), np.float64, ("row_major", "row_major"), "complex", "suggested")
)


@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,block_dim", _LU_PIVOT_FACTORIZE_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_lu_pivot_solver_factorize(compiler, api, storage, precision, arrangement, data_type, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    solver = LUPivotSolver(
        execution="Block",
        size=size,
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        transpose_mode="non_transposed",
        block_dim=block_dim,
    )
    if solver._solve is not None:
        assert solver._factorize.block_dim == solver._solve.block_dim
        assert solver._factorize.batches_per_block == solver._solve.batches_per_block
        assert solver._factorize.leading_dimensions == solver._solve.leading_dimensions
    n_a = solver.a_size()

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )

    @cuda.jit
    def factorize(a, info, ipiv):
        a_shared = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, a_shared, solver.a_shape, solver.a_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.factorize(a_shared, ipiv, info)
        else:
            solver.factorize(a_shared, ipiv, info, lda=solver.lda)
        cuda.syncthreads()

        store_strided_3d(a_shared, a, solver.a_shape, solver.a_strides())

    a_d = cuda.to_device(a)
    info_d = cuda.device_array(solver.info_shape, dtype=solver.info_type)
    ipiv_d = cuda.device_array(solver.ipiv_shape, dtype=solver.ipiv_type)

    factorize[1, solver.block_dim](a_d, info_d, ipiv_d)
    cuda.synchronize()

    info_result = info_d.copy_to_host()
    a_result = a_d.copy_to_host()
    ipiv_result = ipiv_d.copy_to_host()

    lower = np.tril(a_result)[:, :, : solver.m]
    u = np.triu(a_result)[:, : solver.n, :]
    idx = np.arange(min(solver.m, solver.n))
    lower[:, idx, idx] = 1
    a_recreated = lower @ u

    for batch in range(solver.batches_per_block):
        assert info_result[batch] == 0

        for i in range(min(solver.m, solver.n) - 1, -1, -1):
            pivot = ipiv_result[batch, i] - 1

            if pivot != i:
                temp = a_recreated[batch, i, :].copy()
                a_recreated[batch, i, :] = a_recreated[batch, pivot, :]
                a_recreated[batch, pivot, :] = temp

        verify_relative_error(a_recreated[batch], a[batch], _PREC_TABLE[solver.precision], _ABS_ERR, solver)


_LU_PIVOT_SOLVER_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((7, 7), None), ((7, 7, 3), (11, 11))],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("row_major", "row_major")],
        ["real", "complex"],
        ["non_transposed", "transposed"],
        [None, "suggested"],
    ],
)
# Not covered in generated cases:
# batched k=3 + conj_transposed + compiletime_ld + row_major
_LU_PIVOT_SOLVER_CASES.append(
    ("compiletime_ld", ((7, 7, 3), (11, 11)), np.float64, ("row_major", "row_major"), "complex", "transposed", "suggested")
)
_LU_PIVOT_SOLVER_CASES.append(
    ("compiletime_ld", ((7, 7, 3), (11, 11)), np.float64, ("row_major", "row_major"), "complex", "non_transposed", "suggested")
)


@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,transpose_mode,block_dim", _LU_PIVOT_SOLVER_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_lu_pivot_solver(compiler, api, storage, precision, arrangement, data_type, transpose_mode, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    if transpose_mode == "transposed" and data_type == "complex":
        transpose_mode = "conj_transposed"

    solver = LUPivotSolver(
        execution="Block",
        size=size,
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        transpose_mode=transpose_mode,
        block_dim=block_dim,
    )
    assert solver._factorize.block_dim == solver._solve.block_dim
    assert solver._factorize.batches_per_block == solver._solve.batches_per_block
    assert solver._factorize.leading_dimensions == solver._solve.leading_dimensions

    assert solver.m == solver.n
    n_a = solver.a_size()
    n_b = solver.b_size()

    @cuda.jit
    def factorize(a, info, ipiv):
        a_shared = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, a_shared, solver.a_shape, solver.a_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.factorize(a_shared, ipiv, info)
        else:
            solver.factorize(a_shared, ipiv, info, lda=solver.lda)
        cuda.syncthreads()

        store_strided_3d(a_shared, a, solver.a_shape, solver.a_strides())

    @cuda.jit
    def solve(a, b, ipiv):
        smem_a = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(n_b, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, solver.a_shape, solver.a_strides())
        load_strided_3d(b, smem_b, solver.b_shape, solver.b_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.solve(smem_a, ipiv, smem_b)
        else:
            solver.solve(smem_a, ipiv, smem_b, lda=solver.lda, ldb=solver.ldb)
        cuda.syncthreads()

        store_strided_3d(smem_b, b, solver.b_shape, solver.b_strides())

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
    )
    b = prepare_random_matrix(
        solver.b_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )

    if transpose_mode != "non_transposed":
        a_transposed = np.ascontiguousarray(a.conj().transpose(0, 2, 1))
    else:
        a_transposed = a.copy()

    a_d = cuda.to_device(a_transposed)
    info_d = cuda.device_array(solver.info_shape, dtype=solver.info_type)
    ipiv_d = cuda.device_array(solver.ipiv_shape, dtype=solver.ipiv_type)

    factorize[1, solver.block_dim](a_d, info_d, ipiv_d)
    cuda.synchronize()

    info_result = info_d.copy_to_host()
    a_result = a_d.copy_to_host()
    ipiv_result = ipiv_d.copy_to_host()

    lower = np.tril(a_result)
    u = np.triu(a_result)
    idx = np.arange(solver.m)
    lower[:, idx, idx] = 1
    a_recreated = lower @ u

    for batch in range(solver.batches_per_block):
        assert info_result[batch] == 0

        for i in range(solver.m - 1, -1, -1):
            pivot = ipiv_result[batch, i] - 1

            if pivot != i:
                temp = a_recreated[batch, i, :].copy()
                a_recreated[batch, i, :] = a_recreated[batch, pivot, :]
                a_recreated[batch, pivot, :] = temp

    if transpose_mode != "non_transposed":
        a_recreated = np.ascontiguousarray(a_recreated.conj().transpose(0, 2, 1))

    for batch in range(solver.batches_per_block):
        verify_relative_error(a_recreated[batch], a[batch], _PREC_TABLE[solver.precision], _ABS_ERR, solver)

    b_d = cuda.to_device(b)
    solve[1, solver.block_dim](a_d, b_d, ipiv_d)
    cuda.synchronize()
    b_result = b_d.copy_to_host()

    for batch in range(solver.batches_per_block):
        b_recreated = np.matmul(a[batch], b_result[batch])
        verify_relative_error(b_recreated, b[batch], _PREC_TABLE[solver.precision], _ABS_ERR, solver)


# ======================================
# Ortoghonal Factorizer Tests
# ======================================


def get_size_multiplty_qrlq(size: Sequence[int], operation: str, side: str) -> tuple[int, int, int]:
    m, n, k = size

    if operation == "qr":
        size_multiply = (m, k, n) if side == "left" else (k, m, n)
    elif operation == "lq":
        size_multiply = (n, k, m) if side == "left" else (k, n, m)

    return size_multiply


def _qrlq_cases(operation: str, side: str, storages: list) -> list[tuple]:
    base = _axis_combinations(
        16,
        [
            ["runtime_ld", "compiletime_ld"],
            storages,
            [np.float64, np.float32],
            [("col_major", "col_major"), ("row_major", "row_major")],
            ["real", "complex"],
            ["non_transposed", "transposed"],
        ],
    )
    return [(operation, side, *cases) for cases in base]


_QR_LEFT_CASES = _qrlq_cases("qr", "left", [((14, 13, 19), None), ((21, 13, 11), (23, 23))])
_QR_RIGHT_CASES = _qrlq_cases("qr", "right", [((21, 13, 11), None), ((14, 13, 19), (24, 24))])
_LQ_LEFT_CASES = _qrlq_cases("lq", "left", [((11, 17, 5), None), ((11, 17, 5), (23, 23))])
_LQ_RIGHT_CASES = _qrlq_cases("lq", "right", [((11, 17, 5), None), ((11, 17, 5), (24, 24))])

_QRLQ_CASES = _QR_LEFT_CASES + _QR_RIGHT_CASES + _LQ_LEFT_CASES + _LQ_RIGHT_CASES


@pytest.mark.parametrize(
    "operation,side,api,storage,precision,arrangement,data_type,transpose_mode",
    _QRLQ_CASES,
)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_qrlq(compiler, operation, side, api, storage, precision, arrangement, data_type, transpose_mode):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    size_multiply = get_size_multiplty_qrlq(size, operation, side)
    if transpose_mode == "transposed" and data_type == "complex":
        transpose_mode = "conj_transposed"

    factorizer_class = QRFactorize if operation == "qr" else LQFactorize
    factorizer = factorizer_class(
        execution="Block",
        size=size,
        precision=precision,
        arrangement=arrangement[0] if arrangement is not None else None,
        leading_dimension=leading_dimensions[0] if leading_dimensions is not None else None,
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
    )

    multiplier_class = QRMultiply if operation == "qr" else LQMultiply
    multiplier = multiplier_class(
        size=size_multiply,
        execution="Block",
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        transpose_mode=transpose_mode,
        side=side,
        block_dim=factorizer.block_dim,
    )

    q_generate = (
        Solver(
            function="ungqr" if operation == "qr" else "unglq",
            execution="Block",
            size=(size[0], size[1], min(size[0], size[1])),
            precision=precision,
            arrangement=(arrangement[0],) if arrangement is not None else None,
            leading_dimensions=(leading_dimensions[0],) if leading_dimensions is not None else None,
            data_type=data_type,
            batches_per_block=_BATCHES_PER_BLOCK,
        )
        if _ENABLE_CUSOLVERDX_0_4
        else None
    )

    n_a = factorizer.a_size()
    n_c = multiplier.c_size()
    n_tau = factorizer.tau_size

    a = prepare_random_matrix(
        factorizer.a_shape,
        dtype=factorizer.precision,
        is_complex=(factorizer.data_type == "complex"),
    )

    c = prepare_random_matrix(
        multiplier.c_shape,
        dtype=factorizer.precision,
        is_complex=(factorizer.data_type == "complex"),
    )

    # no-op when cuSOLVERDx < 0.4.2 so numba-cuda-mlir does not type a dead branch
    # see: https://github.com/NVIDIA/numba-cuda-mlir/issues/109
    if q_generate is None:

        @cuda.jit(device=True)
        def generate_q(smem_a, smem_tau):
            pass

    else:

        @cuda.jit(device=True)
        def generate_q(smem_a, smem_tau):
            if api == "compiletime_ld":
                q_generate.execute(smem_a, smem_tau)
            else:
                q_generate.execute(smem_a, q_generate.lda, smem_tau)

    @cuda.jit
    def kernel(a, q, c, tau):
        smem_a = cuda.shared.array(n_a, dtype=factorizer.value_type, alignment=16)
        smem_c = cuda.shared.array(n_c, dtype=factorizer.value_type, alignment=16)
        smem_tau = cuda.shared.array(n_tau, dtype=factorizer.value_type, alignment=16)

        load_strided_3d(a, smem_a, factorizer.a_shape, factorizer.a_strides())
        load_strided_3d(c, smem_c, multiplier.c_shape, multiplier.c_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            factorizer.factorize(smem_a, smem_tau)
        elif api == "runtime_ld":
            factorizer.factorize(smem_a, smem_tau, lda=factorizer.lda)
        cuda.syncthreads()

        store_strided_3d(smem_a, a, factorizer.a_shape, factorizer.a_strides())
        store_strided_2d(smem_tau, tau, factorizer.tau_shape, factorizer.tau_strides)
        cuda.syncthreads()

        if api == "compiletime_ld":
            multiplier.multiply(smem_a, smem_tau, smem_c)
        else:
            multiplier.multiply(smem_a, smem_tau, smem_c, lda=multiplier.lda, ldc=multiplier.ldb)
        cuda.syncthreads()

        store_strided_3d(smem_c, c, multiplier.c_shape, multiplier.c_strides())

        generate_q(smem_a, smem_tau)
        cuda.syncthreads()
        store_strided_3d(smem_a, q, factorizer.a_shape, factorizer.a_strides())

    a_d = cuda.to_device(a)
    q_d = cuda.device_array(factorizer.a_shape, dtype=a.dtype)
    c_d = cuda.to_device(c)
    tau_d = cuda.device_array(factorizer.tau_shape, dtype=a.dtype)

    kernel[1, factorizer.block_dim](a_d, q_d, c_d, tau_d)
    cuda.synchronize()

    a_result = a_d.copy_to_host()
    c_result = c_d.copy_to_host()
    tau_result = tau_d.copy_to_host()
    q_result = q_d.copy_to_host()

    for batch in range(factorizer.batches_per_block):
        assert operation in {"qr", "lq"}

        if operation == "qr":
            q, a_recreated = reconstruct_qr(a_result[batch], tau_result[batch], factorizer.m, factorizer.tau_shape[1])
        else:
            q, a_recreated = reconstruct_lq(a_result[batch], tau_result[batch], factorizer.n, factorizer.tau_shape[1])

        verify_relative_error(a_recreated, a[batch], _PREC_TABLE[factorizer.precision], _ABS_ERR, factorizer)

        if _ENABLE_CUSOLVERDX_0_4:
            verify_relative_error(
                q_result[batch], q[: factorizer.m, : factorizer.n], _PREC_TABLE[factorizer.precision], _ABS_ERR, factorizer
            )

        if transpose_mode != "non_transposed":
            q = q.T.conj()
        host_c_result = q @ c[batch] if side == "left" else c[batch] @ q

        verify_relative_error(c_result[batch], host_c_result, _PREC_TABLE[factorizer.precision], _ABS_ERR, multiplier)


# ======================================
# Least squares (gels)
# ======================================


_GELS_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((17, 11, 5), (18, 18)), ((11, 17, 5), None)],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("row_major", "row_major")],
        ["real", "complex"],
        ["non_transposed", "transposed"],
        [None, "suggested"],
    ],
)
# Not covered in generated cases:
# both is_overdetermined branches with conj_transposed + row_major
_GELS_CASES.append(
    ("compiletime_ld", ((11, 17, 5), None), np.float64, ("row_major", "row_major"), "complex", "transposed", "suggested")
)
_GELS_CASES.append(
    ("compiletime_ld", ((17, 11, 5), (18, 18)), np.float64, ("row_major", "row_major"), "complex", "transposed", "suggested")
)


@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,transpose_mode,block_dim", _GELS_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_func_gels(compiler, api, storage, precision, arrangement, data_type, transpose_mode, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    if transpose_mode == "transposed" and data_type == "complex":
        transpose_mode = "conj_transposed"

    solver = LeastSquaresSolver(
        size=size,
        execution="Block",
        precision=precision,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        transpose_mode=transpose_mode,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )

    n_a = solver.a_size()
    n_bx = solver.bx_size()
    n_tau = solver.tau_size

    is_transposed = transpose_mode != "non_transposed"
    is_overdetermined = (solver.m >= solver.n and not is_transposed) or (solver.m < solver.n and is_transposed)

    a = prepare_random_matrix(
        solver.a_shape,
        dtype=precision,
        is_complex=(data_type == "complex"),
        is_diag_dom=True,
    )

    a_pre_op = np.ascontiguousarray(a.conj().transpose(0, 2, 1)) if is_transposed else a

    b = prepare_random_matrix(
        (solver.batches_per_block, max(solver.m, solver.n), solver.k),
        dtype=precision,
        is_complex=(data_type == "complex"),
    )

    @cuda.jit
    def kernel(a, tau, b):
        smem_a = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        smem_bx = cuda.shared.array(n_bx, dtype=solver.value_type, alignment=16)
        smem_tau = cuda.shared.array(n_tau, dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, solver.a_shape, solver.a_strides())
        load_strided_3d(b, smem_bx, solver.b_shape, solver.bx_strides())
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.solve(smem_a, smem_tau, smem_bx)
        else:
            solver.solve(smem_a, smem_tau, smem_bx, lda=solver.lda, ldb=solver.ldb)
        cuda.syncthreads()

        store_strided_3d(smem_a, a, solver.a_shape, solver.a_strides())
        store_strided_3d(smem_bx, b, solver.x_shape, solver.bx_strides())
        store_strided_2d(smem_tau, tau, solver.tau_shape, solver.tau_strides)

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    tau_d = cuda.device_array(solver.tau_shape, dtype=a.dtype)

    kernel[1, solver.block_dim](a_d, tau_d, b_d)
    cuda.synchronize()

    a_result = a_d.copy_to_host()
    b_result = b_d.copy_to_host()
    tau_result = tau_d.copy_to_host()

    rhs = b[:, : solver.b_shape[1], :]
    sol = b_result[:, : solver.x_shape[1], :]
    if is_transposed:
        a_result = np.ascontiguousarray(a_result.conj().transpose(0, 2, 1))

    for sample_idx in range(solver.batches_per_block):
        if is_overdetermined:
            _, a_reconstruct = reconstruct_qr(
                a_result[sample_idx], tau_result[sample_idx], solver.n if is_transposed else solver.m, solver.tau_shape[1]
            )
        else:
            _, a_reconstruct = reconstruct_lq(
                a_result[sample_idx], tau_result[sample_idx], solver.m if is_transposed else solver.n, solver.tau_shape[1]
            )
        verify_relative_error(a_reconstruct, a_pre_op[sample_idx], _PREC_TABLE[precision], _ABS_ERR, solver)

        if is_overdetermined:
            normal_eq_residual = a_pre_op[sample_idx].T.conj() @ ((a_pre_op[sample_idx] @ sol[sample_idx]) - rhs[sample_idx])
            verify_relative_error(
                normal_eq_residual,
                np.zeros_like(normal_eq_residual),
                _PREC_TABLE[precision],
                5e-4,
                solver,
            )
        else:
            verify_relative_error(
                rhs[sample_idx],
                a_pre_op[sample_idx] @ sol[sample_idx],
                _PREC_TABLE[precision],
                _ABS_ERR,
                solver,
            )


# ======================================
# Tridiagonal eigenvalue solver (htev)
# ======================================


_HTEV_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [(5, None), (11, 13)],
        [np.float64, np.float32],
        ["col_major", "row_major"],
        ["no_vectors", "all_vectors"],
        [None, "suggested"],
    ],
)
_HTEV_CASES.append(("compiletime_ld", (11, 13), np.float64, "row_major", "multiply_vectors", "suggested"))
_HTEV_CASES.append(("runtime_ld", (5, None), np.float32, "col_major", "multiply_vectors", None))


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="htev requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,storage,precision,arrangement,job,block_dim", _HTEV_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_htev(compiler, api, storage, precision, arrangement, job, block_dim):
    cuda = compiler.runtime
    size, leading_dimension = storage

    solver = Solver(
        function="htev",
        size=(size,),
        execution="Block",
        precision=precision,
        job=job,
        arrangement=(arrangement,),
        batches_per_block=_BATCHES_PER_BLOCK,
        leading_dimensions=(leading_dimension,) if leading_dimension is not None else None,
        block_dim=block_dim,
    )

    d_shape = (solver.batches_per_block, solver.m)
    d_strides = (solver.m, 1)
    d_n = solver.batches_per_block * solver.m

    e_shape = (solver.batches_per_block, solver.m - 1)
    e_strides = (solver.m - 1, 1)
    e_n = solver.batches_per_block * (solver.m - 1)

    v_shape = (solver.batches_per_block, solver.m, solver.m)
    v_strides = (
        (solver.lda * solver.m, solver.lda, 1)
        if solver.a_arrangement == "row_major"
        else (solver.lda * solver.m, 1, solver.lda)
    )
    v_n = v_strides[0] * solver.batches_per_block

    info_shape = (solver.batches_per_block,)
    calculate_vectors = job != "no_vectors"

    @cuda.jit
    def kernel(d, e, v, info):
        smem_d = cuda.shared.array(shape=(d_n,), dtype=solver.value_type, alignment=16)
        smem_e = cuda.shared.array(shape=(e_n,), dtype=solver.value_type, alignment=16)
        smem_v = cuda.shared.array(shape=(v_n,), dtype=solver.value_type, alignment=16)

        load_strided_2d(d, smem_d, d_shape, d_strides)
        load_strided_2d(e, smem_e, e_shape, e_strides)
        load_strided_3d(v, smem_v, v_shape, v_strides)
        cuda.syncthreads()

        if not calculate_vectors:
            solver.execute(smem_d, smem_e, info)
        else:
            if api == "compiletime_ld":
                solver.execute(smem_d, smem_e, smem_v, info)
            else:
                solver.execute(smem_d, smem_e, smem_v, solver.lda, info)

        cuda.syncthreads()
        store_strided_2d(smem_d, d, d_shape, d_strides)
        store_strided_3d(smem_v, v, v_shape, v_strides)

    a_tridiag = prepare_random_matrix(
        (solver.batches_per_block, solver.m, solver.m),
        dtype=precision,
        is_complex=False,
    )
    d = a_tridiag.diagonal(axis1=1, axis2=2).copy()
    e = a_tridiag[:, 1:, :-1].diagonal(axis1=1, axis2=2).copy()
    v = np.zeros((solver.batches_per_block, solver.m, solver.m), dtype=solver.value_type)
    for b in range(solver.batches_per_block):
        v[b] = np.eye(solver.m, dtype=solver.value_type)

    d_d = cuda.to_device(np.ascontiguousarray(d))
    e_d = cuda.to_device(np.ascontiguousarray(e))
    v_d = cuda.to_device(v)
    info_d = cuda.device_array(info_shape, dtype=solver.info_type)

    kernel[1, solver.block_dim](d_d, e_d, v_d, info_d)
    cuda.synchronize()

    d_result = d_d.copy_to_host()
    v_result = v_d.copy_to_host()
    info_h = info_d.copy_to_host()

    for batch in range(solver.batches_per_block):
        assert info_h[batch] == 0

        w_ref, _ = scipy.linalg.eigh_tridiagonal(d[batch], e[batch])
        verify_relative_error(d_result[batch], w_ref, _PREC_TABLE[precision], _ABS_ERR, solver)

        if job != "no_vectors":
            a_batch = np.diag(d[batch]) + np.diag(e[batch], 1) + np.diag(e[batch], -1)
            v_batch = v_result[batch]

            av = a_batch @ v_batch
            vl = v_batch * d_result[batch]
            verify_relative_error(av, vl, _PREC_TABLE[precision], _ABS_ERR, solver)

            gram = v_batch.conj().T @ v_batch
            verify_relative_error(gram, np.eye(solver.m, dtype=v_batch.dtype), _PREC_TABLE[precision], _ABS_ERR, solver)


# ======================================
# Tridiagonal solver (gtsv_no_pivot)
# ======================================


_GTSV_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((5, 5, 3), None), ((11, 11, 7), (13, 13))],
        [np.float64, np.float32],
        ["col_major", "row_major"],
        ["real", "complex"],
        [None, "suggested"],
    ],
)
_GTSV_CASES.append(("compiletime_ld", ((11, 11, 7), (13, 13)), np.float64, "row_major", "complex", "suggested"))


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="gtsv_no_pivot requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,block_dim", _GTSV_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_tridiagonal_solver(compiler, api, storage, precision, arrangement, data_type, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    solver = Solver(
        function="gtsv_no_pivot",
        size=size,
        execution="Block",
        precision=precision,
        arrangement=(arrangement, arrangement),
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        leading_dimensions=leading_dimensions,
        block_dim=block_dim,
    )

    dl_shape = (solver.batches_per_block, solver.n - 1)
    dl_strides = (solver.n - 1, 1)
    dl_n = solver.batches_per_block * (solver.n - 1)

    d_shape = (solver.batches_per_block, solver.n)
    d_strides = (solver.n, 1)
    d_n = solver.batches_per_block * solver.n

    du_shape = (solver.batches_per_block, solver.n - 1)
    du_strides = (solver.n - 1, 1)
    du_n = solver.batches_per_block * (solver.n - 1)

    b_shape = (solver.batches_per_block, solver.n, solver.k)
    b_strides = (
        (solver.ldb * solver.k, 1, solver.ldb)
        if solver.b_arrangement != "row_major"
        else (solver.ldb * solver.n, solver.ldb, 1)
    )
    b_n = b_strides[0] * solver.batches_per_block

    info_shape = (solver.batches_per_block,)

    @cuda.jit
    def kernel(dl, d, du, b, info):
        smem_dl = cuda.shared.array(shape=(dl_n,), dtype=solver.value_type, alignment=16)
        smem_d = cuda.shared.array(shape=(d_n,), dtype=solver.value_type, alignment=16)
        smem_du = cuda.shared.array(shape=(du_n,), dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(shape=(b_n,), dtype=solver.value_type, alignment=16)

        load_strided_2d(dl, smem_dl, dl_shape, dl_strides)
        load_strided_2d(d, smem_d, d_shape, d_strides)
        load_strided_2d(du, smem_du, du_shape, du_strides)
        load_strided_3d(b, smem_b, b_shape, b_strides)
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.execute(smem_dl, smem_d, smem_du, smem_b, info)
        else:
            solver.execute(smem_dl, smem_d, smem_du, smem_b, solver.ldb, info)
        cuda.syncthreads()

        store_strided_3d(smem_b, b, b_shape, b_strides)

    a = prepare_random_matrix(
        (solver.batches_per_block, solver.n, solver.n),
        dtype=solver.precision,
        is_complex=solver.data_type == "complex",
        is_diag_dom=True,
    )

    dl = a[:, 1:, :-1].diagonal(axis1=1, axis2=2).copy()
    d = a.diagonal(axis1=1, axis2=2).copy()
    du = a[:, :-1, 1:].diagonal(axis1=1, axis2=2).copy()

    b = prepare_random_matrix(
        (solver.batches_per_block, solver.n, solver.k),
        dtype=solver.precision,
        is_complex=solver.data_type == "complex",
    )

    dl_d = cuda.to_device(np.ascontiguousarray(dl))
    d_d = cuda.to_device(np.ascontiguousarray(d))
    du_d = cuda.to_device(np.ascontiguousarray(du))
    b_d = cuda.to_device(b)
    info_d = cuda.device_array(info_shape, dtype=solver.info_type)

    kernel[1, solver.block_dim](dl_d, d_d, du_d, b_d, info_d)
    cuda.synchronize()

    info_h = info_d.copy_to_host()
    b_result = b_d.copy_to_host().reshape(b_shape)

    for batch in range(solver.batches_per_block):
        assert info_h[batch] == 0

        ab = np.zeros((3, solver.n), dtype=b.dtype)
        ab[0, 1:] = du[batch, :]
        ab[1, :] = d[batch, :]
        ab[2, :-1] = dl[batch, :]
        ref_batch = scipy.linalg.solve_banded((1, 1), ab, b[batch])

        verify_relative_error(
            b_result[batch],
            ref_batch,
            _PREC_TABLE[precision],
            _ABS_ERR,
            solver,
        )


_HEEV_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((5, 5), None), ((7, 7), 9)],
        [np.float64, np.float32],
        ["col_major", "row_major"],
        ["real", "complex"],
        ["upper", "lower"],
        ["no_vectors", "overwrite_vectors"],
        [None, "suggested"],
    ],
)
_HEEV_CASES.append(
    ("compiletime_ld", ((7, 7), 9), np.float64, "row_major", "complex", "upper", "overwrite_vectors", "suggested")
)
_HEEV_CASES.append(
    ("compiletime_ld", ((7, 7), 9), np.float64, "row_major", "complex", "lower", "overwrite_vectors", "suggested")
)


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="heev requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,fill_mode,job,block_dim", _HEEV_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_func_heev(compiler, api, storage, precision, arrangement, data_type, fill_mode, job, block_dim):
    cuda = compiler.runtime
    size, leading_dimension = storage
    solver = Solver(
        function="heev",
        size=size,
        execution="Block",
        precision=precision,
        arrangement=(arrangement,),
        leading_dimensions=(leading_dimension,) if leading_dimension is not None else None,
        data_type=data_type,
        fill_mode=fill_mode,
        job=job,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )

    a_shape = (solver.batches_per_block, solver.m, solver.n)
    a_strides = (
        (solver.lda * solver.n, 1, solver.lda)
        if solver.a_arrangement == "col_major"
        else (solver.lda * solver.m, solver.lda, 1)
    )
    a_n = a_strides[0] * solver.batches_per_block

    lambda_shape = (solver.batches_per_block, solver.m)
    lambda_strides = (solver.m, 1)
    lambda_n = solver.batches_per_block * solver.m

    workspace_n = solver.workspace_size
    info_shape = (solver.batches_per_block,)

    @cuda.jit
    def kernel(a, lambda_out, info):
        smem_a = cuda.shared.array(shape=(a_n,), dtype=solver.value_type, alignment=16)
        smem_lambda = cuda.shared.array(shape=(lambda_n,), dtype=solver.precision)
        smem_workspace = cuda.shared.array(shape=(workspace_n,), dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, a_shape, a_strides)
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.execute(smem_a, smem_lambda, smem_workspace, info)
        else:
            solver.execute(smem_a, solver.lda, smem_lambda, smem_workspace, info)
        cuda.syncthreads()

        store_strided_3d(smem_a, a, a_shape, a_strides)
        store_strided_2d(smem_lambda, lambda_out, lambda_shape, lambda_strides)

    a = prepare_random_matrix(
        a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
        is_hermitian=True,
    )

    a_d = cuda.to_device(a)
    lambda_d = cuda.to_device(np.ones(lambda_shape, dtype=solver.precision))
    info_d = cuda.device_array(info_shape, dtype=solver.info_type)

    kernel[1, solver.block_dim](a_d, lambda_d, info_d)
    cuda.synchronize()

    a_result = a_d.copy_to_host()
    lambda_result = lambda_d.copy_to_host()
    info_result = info_d.copy_to_host()

    for batch in range(solver.batches_per_block):
        assert info_result[batch] == 0

        w_ref, _ = scipy.linalg.eigh(a[batch], lower=(solver.fill_mode == "lower"))
        verify_relative_error(lambda_result[batch], w_ref, _PREC_TABLE[solver.precision], _ABS_ERR, solver)

        if job == "overwrite_vectors":
            v_test = a_result[batch]
            av = a[batch] @ v_test
            vl = v_test * lambda_result[batch]
            verify_relative_error(av, vl, _PREC_TABLE[solver.precision], _ABS_ERR, solver)

            gram = v_test.conj().T @ v_test
            verify_relative_error(gram, np.eye(solver.m, dtype=v_test.dtype), _PREC_TABLE[solver.precision], _ABS_ERR, solver)


# ======================================
# Generalized Hermitian eigenproblems
# ======================================


_HEGST_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [(5, None), (8, (11, 11))],
        [np.float64, np.float32],
        ["col_major", "row_major"],
        ["real", "complex"],
        ["upper", "lower"],
        [1, 2],
        [None, "suggested"],
    ],
)
_HEGST_CASES.append(("compiletime_ld", (8, None), np.float64, "col_major", "real", "lower", 3, None))
_HEGST_CASES.append(("runtime_ld", (8, None), np.float64, "row_major", "complex", "upper", 3, "suggested"))
_HEGST_CASES.append(("compiletime_ld", (16, None), np.float64, "col_major", "complex", "lower", 3, "suggested"))
_HEGST_CASES.append(("compiletime_ld", (2, None), np.float64, "col_major", "real", "upper", 1, None))
_HEGST_CASES.append(("runtime_ld", (8, None), np.float64, "col_major", "complex", "lower", None, None))


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="hegst requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,fill_mode,eig_type,block_dim", _HEGST_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_hegst(compiler, api, storage, precision, arrangement, data_type, fill_mode, eig_type, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    solver = Solver(
        function="hegst",
        size=(size,),
        execution="Block",
        precision=precision,
        arrangement=(arrangement,),
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        fill_mode=fill_mode,
        eig_type=eig_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )

    matrix_shape = (solver.batches_per_block, solver.m, solver.m)
    a_strides = (
        (solver.lda * solver.m, 1, solver.lda)
        if solver.a_arrangement == "col_major"
        else (solver.lda * solver.m, solver.lda, 1)
    )
    b_strides = (
        (solver.ldb * solver.m, 1, solver.ldb)
        if solver.b_arrangement == "col_major"
        else (solver.ldb * solver.m, solver.ldb, 1)
    )
    a_n = a_strides[0] * solver.batches_per_block
    b_n = b_strides[0] * solver.batches_per_block

    workspace_n = max(1, solver.workspace_size)

    @cuda.jit
    def kernel(a, b):
        smem_a = cuda.shared.array(shape=(a_n,), dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(shape=(b_n,), dtype=solver.value_type, alignment=16)
        smem_workspace = cuda.shared.array(shape=(workspace_n,), dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, matrix_shape, a_strides)
        load_strided_3d(b, smem_b, matrix_shape, b_strides)
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.execute(smem_a, smem_b, smem_workspace)
        else:
            solver.execute(smem_a, solver.lda, smem_b, solver.ldb, smem_workspace)
        cuda.syncthreads()

        store_strided_3d(smem_a, a, matrix_shape, a_strides)
        store_strided_3d(smem_b, b, matrix_shape, b_strides)

    is_complex = solver.data_type == "complex"
    a = prepare_random_matrix(matrix_shape, dtype=solver.precision, is_complex=is_complex, is_hermitian=True)
    b_definite = prepare_random_matrix(
        matrix_shape, dtype=solver.precision, is_complex=is_complex, is_hermitian=True, is_diag_dom=True
    )

    factor = np.linalg.cholesky(b_definite)
    b = np.ascontiguousarray(factor if fill_mode == "lower" else factor.conj().transpose(0, 2, 1))

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)

    kernel[1, solver.block_dim](a_d, b_d)
    cuda.synchronize()

    a_result = a_d.copy_to_host()
    b_result = b_d.copy_to_host()

    ref_eig_type = 1 if eig_type is None else eig_type
    identity = np.eye(solver.m, dtype=a.dtype)
    for batch in range(solver.batches_per_block):
        lower = factor[batch]
        lower_inv = scipy.linalg.solve_triangular(lower, identity, lower=True)

        if ref_eig_type == 1:
            ref = lower_inv @ a[batch] @ lower_inv.conj().T
        else:
            ref = lower.conj().T @ a[batch] @ lower

        verify_triangular_relative_error(
            a_result[batch], ref, _PREC_TABLE[solver.precision], _ABS_ERR, solver, fill_mode=fill_mode
        )
        verify_relative_error(b_result[batch], b[batch], _PREC_TABLE[solver.precision], _ABS_ERR, solver)


_HEGV_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [(5, None), (8, (11, 11))],
        [np.float64, np.float32],
        ["col_major", "row_major"],
        ["real", "complex"],
        ["upper", "lower"],
        ["no_vectors", "overwrite_vectors"],
        [1, 2],
        [None, "suggested"],
    ],
)
_HEGV_CASES.append(("compiletime_ld", (8, None), np.float64, "col_major", "real", "lower", "overwrite_vectors", 3, None))
_HEGV_CASES.append(("runtime_ld", (8, None), np.float64, "row_major", "complex", "upper", "no_vectors", 3, "suggested"))
_HEGV_CASES.append(
    ("compiletime_ld", (16, None), np.float64, "col_major", "complex", "lower", "overwrite_vectors", 3, "suggested")
)
_HEGV_CASES.append(("compiletime_ld", (2, None), np.float64, "col_major", "real", "upper", "overwrite_vectors", 1, None))
_HEGV_CASES.append(("runtime_ld", (8, None), np.float64, "col_major", "complex", "lower", "overwrite_vectors", None, None))


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="hegv requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,fill_mode,job,eig_type,block_dim", _HEGV_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_hegv(compiler, api, storage, precision, arrangement, data_type, fill_mode, job, eig_type, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    solver = Solver(
        function="hegv",
        size=(size,),
        execution="Block",
        precision=precision,
        arrangement=(arrangement,),
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        fill_mode=fill_mode,
        job=job,
        eig_type=eig_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )

    matrix_shape = (solver.batches_per_block, solver.m, solver.m)
    a_strides = (
        (solver.lda * solver.m, 1, solver.lda)
        if solver.a_arrangement == "col_major"
        else (solver.lda * solver.m, solver.lda, 1)
    )
    b_strides = (
        (solver.ldb * solver.m, 1, solver.ldb)
        if solver.b_arrangement == "col_major"
        else (solver.ldb * solver.m, solver.ldb, 1)
    )
    a_n = a_strides[0] * solver.batches_per_block
    b_n = b_strides[0] * solver.batches_per_block

    lambda_shape = (solver.batches_per_block, solver.m)
    lambda_strides = (solver.m, 1)
    lambda_n = solver.batches_per_block * solver.m

    workspace_n = max(1, solver.workspace_size)
    info_shape = (solver.batches_per_block,)

    @cuda.jit
    def kernel(a, b, lambda_out, info):
        smem_a = cuda.shared.array(shape=(a_n,), dtype=solver.value_type, alignment=16)
        smem_b = cuda.shared.array(shape=(b_n,), dtype=solver.value_type, alignment=16)
        smem_lambda = cuda.shared.array(shape=(lambda_n,), dtype=solver.precision)
        smem_workspace = cuda.shared.array(shape=(workspace_n,), dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, matrix_shape, a_strides)
        load_strided_3d(b, smem_b, matrix_shape, b_strides)
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.execute(smem_a, smem_b, smem_lambda, smem_workspace, info)
        else:
            solver.execute(smem_a, solver.lda, smem_b, solver.ldb, smem_lambda, smem_workspace, info)
        cuda.syncthreads()

        store_strided_3d(smem_a, a, matrix_shape, a_strides)
        store_strided_2d(smem_lambda, lambda_out, lambda_shape, lambda_strides)

    is_complex = solver.data_type == "complex"
    a = prepare_random_matrix(matrix_shape, dtype=solver.precision, is_complex=is_complex, is_hermitian=True)
    b = prepare_random_matrix(matrix_shape, dtype=solver.precision, is_complex=is_complex, is_hermitian=True, is_diag_dom=True)

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    lambda_d = cuda.to_device(np.ones(lambda_shape, dtype=solver.precision))
    info_d = cuda.device_array(info_shape, dtype=solver.info_type)

    kernel[1, solver.block_dim](a_d, b_d, lambda_d, info_d)
    cuda.synchronize()

    a_result = a_d.copy_to_host()
    lambda_result = lambda_d.copy_to_host()
    info_result = info_d.copy_to_host()

    ref_eig_type = 1 if eig_type is None else eig_type
    for batch in range(solver.batches_per_block):
        assert info_result[batch] == 0

        w_ref, _ = scipy.linalg.eigh(a[batch], b[batch], lower=(fill_mode == "lower"), type=ref_eig_type)
        verify_relative_error(lambda_result[batch], w_ref, _PREC_TABLE[solver.precision], _ABS_ERR, solver)

        if job == "overwrite_vectors":
            v_test = a_result[batch]
            vl = v_test * lambda_result[batch]

            if ref_eig_type == 1:
                lhs, rhs = a[batch] @ v_test, b[batch] @ vl
            elif ref_eig_type == 2:
                lhs, rhs = a[batch] @ (b[batch] @ v_test), vl
            else:
                lhs, rhs = b[batch] @ (a[batch] @ v_test), vl

            verify_relative_error(lhs, rhs, _PREC_TABLE[solver.precision], _ABS_ERR, solver)


# ======================================
# Modified LU factorization
# ======================================


_MODIFIED_LU_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((8, 8), None), ((8, 4), (13,))],
        [np.float64, np.float32],
        ["col_major", "row_major"],
        ["real", "complex"],
        [None, "suggested"],
    ],
)

_MODIFIED_LU_CASES.append(("compiletime_ld", ((16, 16), None), np.float64, "col_major", "complex", "suggested"))
_MODIFIED_LU_CASES.append(("runtime_ld", ((16, 8), None), np.float64, "col_major", "complex", None))
_MODIFIED_LU_CASES.append(("compiletime_ld", ((12, 12), None), np.float32, "col_major", "complex", None))
_MODIFIED_LU_CASES.append(("compiletime_ld", ((2, 1), None), np.float32, "col_major", "real", None))


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="modified_lu requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,block_dim", _MODIFIED_LU_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_modified_lu(compiler, api, storage, precision, arrangement, data_type, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    solver = Solver(
        function="modified_lu",
        size=size,
        execution="Block",
        precision=precision,
        arrangement=(arrangement,),
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )

    min_mn = min(solver.m, solver.n)

    q_shape = (solver.batches_per_block, solver.m, solver.n)
    q_strides = (
        (solver.lda * solver.m, solver.lda, 1)
        if solver.a_arrangement == "row_major"
        else (solver.lda * solver.n, 1, solver.lda)
    )
    q_n = q_strides[0] * solver.batches_per_block

    s_shape = (solver.batches_per_block, min_mn)
    s_strides = (min_mn, 1)
    s_n = solver.batches_per_block * min_mn

    @cuda.jit
    def kernel(q, s):
        smem_q = cuda.shared.array(shape=(q_n,), dtype=solver.value_type, alignment=16)
        smem_s = cuda.shared.array(shape=(s_n,), dtype=solver.value_type, alignment=16)

        load_strided_3d(q, smem_q, q_shape, q_strides)
        cuda.syncthreads()

        if api == "compiletime_ld":
            solver.execute(smem_q, smem_s)
        else:
            solver.execute(smem_q, solver.lda, smem_s)
        cuda.syncthreads()

        store_strided_3d(smem_q, q, q_shape, q_strides)
        store_strided_2d(smem_s, s, s_shape, s_strides)

    a = prepare_random_matrix(
        q_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )
    q = np.ascontiguousarray(np.linalg.qr(a)[0])

    q_d = cuda.to_device(q)
    s_d = cuda.device_array(s_shape, dtype=q.dtype)

    kernel[1, solver.block_dim](q_d, s_d)
    cuda.synchronize()

    q_result = q_d.copy_to_host()
    s_result = s_d.copy_to_host()

    idx = np.arange(min_mn)
    for batch in range(solver.batches_per_block):
        lower = np.tril(q_result[batch][:, :min_mn], -1)
        lower[idx, idx] = 1
        upper = np.triu(q_result[batch][:min_mn, :])

        # Q = LU + S
        q_recreated = lower @ upper
        q_recreated[idx, idx] += s_result[batch]

        verify_relative_error(q_recreated, q[batch], _PREC_TABLE[solver.precision], _ABS_ERR, solver)


# ======================================
# Bidiagonal singular value solver
# ======================================


_BDSVD_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [(8, None), (8, (11, 13))],
        [np.float64, np.float32],
        [("col_major", "col_major"), ("row_major", "row_major")],
        [("no_vectors", "no_vectors"), ("all_vectors", "all_vectors")],
        [None, "suggested"],
    ],
)
_BDSVD_CASES.append(
    ("compiletime_ld", (8, None), np.float64, ("col_major", "col_major"), ("multiply_vectors", "multiply_vectors"), None)
)
_BDSVD_CASES.append(("compiletime_ld", (8, None), np.float32, ("col_major", "col_major"), ("no_vectors", "all_vectors"), None))
_BDSVD_CASES.append(("runtime_ld", (12, None), np.float32, ("col_major", "col_major"), ("all_vectors", "no_vectors"), None))
_BDSVD_CASES.append(
    ("compiletime_ld", (16, None), np.float32, ("col_major", "col_major"), ("some_vectors", "some_vectors"), "suggested")
)
_BDSVD_CASES.append(
    ("runtime_ld", (16, (17, 19)), np.float64, ("col_major", "row_major"), ("all_vectors", "all_vectors"), "suggested")
)
_BDSVD_CASES.append(
    ("compiletime_ld", (32, None), np.float64, ("col_major", "col_major"), ("no_vectors", "no_vectors"), "suggested")
)
_BDSVD_CASES.append(("compiletime_ld", (2, None), np.float64, ("col_major", "col_major"), ("all_vectors", "all_vectors"), None))


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="bdsvd requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,storage,precision,arrangement,job,block_dim", _BDSVD_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_bdsvd(compiler, api, storage, precision, arrangement, job, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    if job == ("no_vectors", "no_vectors") and api == "runtime_ld":
        pytest.skip("Runtime leading dimensions are supported only when singular vectors are requested")

    solver = Solver(
        function="bdsvd",
        size=(size,),
        execution="Block",
        precision=precision,
        job=job,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )

    job_u, job_vt = solver.job
    calculate_u = job_u != "no_vectors"
    calculate_vt = job_vt != "no_vectors"
    calculate_vectors = calculate_u or calculate_vt

    d_shape = (solver.batches_per_block, solver.m)
    d_strides = (solver.m, 1)
    d_n = solver.batches_per_block * solver.m

    e_shape = (solver.batches_per_block, solver.m - 1)
    e_strides = (solver.m - 1, 1)
    e_n = solver.batches_per_block * (solver.m - 1)

    u_size = solver.m if calculate_u else 1
    ldu = solver.lda if calculate_u else 1
    u_shape = (solver.batches_per_block, u_size, u_size)
    u_strides = (ldu * u_size, ldu, 1) if solver.a_arrangement == "row_major" else (ldu * u_size, 1, ldu)
    u_n = u_strides[0] * solver.batches_per_block

    vt_size = solver.m if calculate_vt else 1
    ldvt = solver.ldb if calculate_vt else 1
    vt_shape = (solver.batches_per_block, vt_size, vt_size)
    vt_strides = (ldvt * vt_size, ldvt, 1) if solver.b_arrangement == "row_major" else (ldvt * vt_size, 1, ldvt)
    vt_n = vt_strides[0] * solver.batches_per_block

    info_shape = (solver.batches_per_block,)

    @cuda.jit
    def kernel(d, e, u, vt, info):
        smem_d = cuda.shared.array(shape=(d_n,), dtype=solver.value_type, alignment=16)
        smem_e = cuda.shared.array(shape=(e_n,), dtype=solver.value_type, alignment=16)
        smem_u = cuda.shared.array(shape=(u_n,), dtype=solver.value_type, alignment=16)
        smem_vt = cuda.shared.array(shape=(vt_n,), dtype=solver.value_type, alignment=16)

        load_strided_2d(d, smem_d, d_shape, d_strides)
        load_strided_2d(e, smem_e, e_shape, e_strides)
        load_strided_3d(u, smem_u, u_shape, u_strides)
        load_strided_3d(vt, smem_vt, vt_shape, vt_strides)
        cuda.syncthreads()

        if not calculate_vectors:
            solver.execute(smem_d, smem_e, info)
        else:
            if api == "compiletime_ld":
                solver.execute(smem_d, smem_e, smem_u, smem_vt, info)
            else:
                solver.execute(smem_d, smem_e, smem_u, solver.lda, smem_vt, solver.ldb, info)
        cuda.syncthreads()

        store_strided_2d(smem_d, d, d_shape, d_strides)
        store_strided_3d(smem_u, u, u_shape, u_strides)
        store_strided_3d(smem_vt, vt, vt_shape, vt_strides)

    a_bidiag = prepare_random_matrix(
        (solver.batches_per_block, solver.m, solver.m),
        dtype=precision,
        is_complex=False,
    )
    d = a_bidiag.diagonal(axis1=1, axis2=2).copy()
    e = a_bidiag[:, :-1, 1:].diagonal(axis1=1, axis2=2).copy()

    u = np.zeros(u_shape, dtype=precision)
    vt = np.zeros(vt_shape, dtype=precision)
    for batch in range(solver.batches_per_block):
        u[batch] = np.eye(u_size, dtype=precision)
        vt[batch] = np.eye(vt_size, dtype=precision)

    d_d = cuda.to_device(np.ascontiguousarray(d))
    e_d = cuda.to_device(np.ascontiguousarray(e))
    u_d = cuda.to_device(u)
    vt_d = cuda.to_device(vt)
    info_d = cuda.device_array(info_shape, dtype=solver.info_type)

    kernel[1, solver.block_dim](d_d, e_d, u_d, vt_d, info_d)
    cuda.synchronize()

    s_result = d_d.copy_to_host()
    u_result = u_d.copy_to_host()
    vt_result = vt_d.copy_to_host()
    info_h = info_d.copy_to_host()

    for batch in range(solver.batches_per_block):
        assert info_h[batch] == 0

        b_batch = np.diag(d[batch]) + np.diag(e[batch], 1)
        s_ref = np.linalg.svd(b_batch, compute_uv=False)
        verify_relative_error(s_result[batch], s_ref, _PREC_TABLE[precision], _ABS_ERR, solver)

        if calculate_u:
            gram = u_result[batch].conj().T @ u_result[batch]
            verify_relative_error(gram, np.eye(solver.m, dtype=gram.dtype), _PREC_TABLE[precision], _ABS_ERR, solver)

        if calculate_vt:
            gram = vt_result[batch] @ vt_result[batch].conj().T
            verify_relative_error(gram, np.eye(solver.m, dtype=gram.dtype), _PREC_TABLE[precision], _ABS_ERR, solver)

        if calculate_u and calculate_vt:
            b_recreated = u_result[batch] @ np.diag(s_result[batch]) @ vt_result[batch]
            verify_relative_error(b_recreated, b_batch, _PREC_TABLE[precision], _ABS_ERR, solver)


# ======================================
# General singular value solver (gesvd)
# ======================================


_GESVD_CASES = _axis_combinations(
    16,
    [
        ["runtime_ld", "compiletime_ld"],
        [((8, 8), None), ((8, 4), (11, 13, 13))],
        [np.float64, np.float32],
        [("col_major", "col_major", "col_major"), ("row_major", "row_major", "row_major")],
        ["real", "complex"],
        [("no_vectors", "no_vectors"), ("some_vectors", "some_vectors")],
        [None, "suggested"],
    ],
)

_GESVD_CASES.append(
    (
        "compiletime_ld",
        ((8, 8), None),
        np.float32,
        ("row_major", "row_major", "row_major"),
        "real",
        ("all_vectors", "all_vectors"),
        None,
    )
)
_GESVD_CASES.append(
    (
        "runtime_ld",
        ((8, 8), None),
        np.float64,
        ("col_major", "col_major", "col_major"),
        "real",
        ("all_vectors", "all_vectors"),
        "suggested",
    )
)
_GESVD_CASES.append(
    (
        "runtime_ld",
        ((8, 4), None),
        np.float64,
        ("col_major", "row_major", "col_major"),
        "complex",
        ("some_vectors", "some_vectors"),
        "suggested",
    )
)
_GESVD_CASES.append(
    (
        "compiletime_ld",
        ((8, 4), None),
        np.float32,
        ("col_major", "col_major", "col_major"),
        "complex",
        ("no_vectors", "no_vectors"),
        None,
    )
)
_GESVD_CASES.append(
    (
        "compiletime_ld",
        ((8, 8), None),
        np.float64,
        ("col_major", "col_major", "col_major"),
        "complex",
        ("no_vectors", "some_vectors"),
        None,
    )
)
_GESVD_CASES.append(
    (
        "compiletime_ld",
        ((8, 4), None),
        np.float32,
        ("col_major", "col_major", "col_major"),
        "real",
        ("overwrite_vectors", "some_vectors"),
        None,
    )
)
_GESVD_CASES.append(
    (
        "compiletime_ld",
        ((4, 8), None),
        np.float64,
        ("col_major", "col_major", "col_major"),
        "real",
        ("some_vectors", "overwrite_vectors"),
        None,
    )
)
_GESVD_CASES.append(
    (
        "compiletime_ld",
        ((12, 8), None),
        np.float32,
        ("col_major", "col_major", "col_major"),
        "real",
        ("some_vectors", "some_vectors"),
        "suggested",
    )
)
_GESVD_CASES.append(
    (
        "compiletime_ld",
        ((2, 2), None),
        np.float32,
        ("col_major", "col_major", "col_major"),
        "real",
        ("some_vectors", "some_vectors"),
        None,
    )
)


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="gesvd requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,storage,precision,arrangement,data_type,job,block_dim", _GESVD_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_gesvd(compiler, api, storage, precision, arrangement, data_type, job, block_dim):
    cuda = compiler.runtime
    size, leading_dimensions = storage

    solver = Solver(
        function="gesvd",
        size=size,
        execution="Block",
        precision=precision,
        job=job,
        arrangement=arrangement,
        leading_dimensions=leading_dimensions,
        data_type=data_type,
        batches_per_block=_BATCHES_PER_BLOCK,
        block_dim=block_dim,
    )

    job_u, job_vt = solver.job
    min_mn = min(solver.m, solver.n)
    calculate_u = job_u in {"all_vectors", "some_vectors"}
    calculate_vt = job_vt in {"all_vectors", "some_vectors"}
    calculate_vectors = job_u != "no_vectors" or job_vt != "no_vectors"

    a_shape = (solver.batches_per_block, solver.m, solver.n)
    a_strides = (
        (solver.lda * solver.m, solver.lda, 1)
        if solver.a_arrangement == "row_major"
        else (solver.lda * solver.n, 1, solver.lda)
    )
    a_n = a_strides[0] * solver.batches_per_block

    sigma_shape = (solver.batches_per_block, min_mn)
    sigma_strides = (min_mn, 1)
    sigma_n = solver.batches_per_block * min_mn

    u_rows = solver.m if calculate_u else 1
    u_cols = (solver.m if job_u == "all_vectors" else min_mn) if calculate_u else 1
    ldu = solver.ldb if calculate_u else 1
    u_shape = (solver.batches_per_block, u_rows, u_cols)
    u_strides = (ldu * u_rows, ldu, 1) if solver.b_arrangement == "row_major" else (ldu * u_cols, 1, ldu)
    u_n = u_strides[0] * solver.batches_per_block

    vt_rows = (solver.n if job_vt == "all_vectors" else min_mn) if calculate_vt else 1
    vt_cols = solver.n if calculate_vt else 1
    ldvt = solver.ldc if calculate_vt else 1
    vt_shape = (solver.batches_per_block, vt_rows, vt_cols)
    vt_strides = (ldvt * vt_rows, ldvt, 1) if solver.c_arrangement == "row_major" else (ldvt * vt_cols, 1, ldvt)
    vt_n = vt_strides[0] * solver.batches_per_block

    workspace_n = max(1, solver.workspace_size)
    info_shape = (solver.batches_per_block,)

    @cuda.jit
    def kernel(a, sigma, u, vt, info):
        smem_a = cuda.shared.array(shape=(a_n,), dtype=solver.value_type, alignment=16)
        smem_sigma = cuda.shared.array(shape=(sigma_n,), dtype=solver.precision)
        smem_u = cuda.shared.array(shape=(u_n,), dtype=solver.value_type, alignment=16)
        smem_vt = cuda.shared.array(shape=(vt_n,), dtype=solver.value_type, alignment=16)
        smem_workspace = cuda.shared.array(shape=(workspace_n,), dtype=solver.value_type, alignment=16)

        load_strided_3d(a, smem_a, a_shape, a_strides)
        load_strided_3d(u, smem_u, u_shape, u_strides)
        load_strided_3d(vt, smem_vt, vt_shape, vt_strides)
        cuda.syncthreads()

        if not calculate_vectors:
            if api == "compiletime_ld":
                solver.execute(smem_a, smem_sigma, smem_workspace, info)
            else:
                solver.execute(smem_a, solver.lda, smem_sigma, smem_workspace, info)
        else:
            if api == "compiletime_ld":
                solver.execute(smem_a, smem_sigma, smem_u, smem_vt, smem_workspace, info)
            else:
                solver.execute(smem_a, solver.lda, smem_sigma, smem_u, solver.ldb, smem_vt, solver.ldc, smem_workspace, info)
        cuda.syncthreads()

        store_strided_3d(smem_a, a, a_shape, a_strides)
        store_strided_2d(smem_sigma, sigma, sigma_shape, sigma_strides)
        store_strided_3d(smem_u, u, u_shape, u_strides)
        store_strided_3d(smem_vt, vt, vt_shape, vt_strides)

    a = prepare_random_matrix(
        a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
    )

    a_d = cuda.to_device(a)
    sigma_d = cuda.device_array(sigma_shape, dtype=solver.precision)
    u_d = cuda.to_device(np.zeros(u_shape, dtype=a.dtype))
    vt_d = cuda.to_device(np.zeros(vt_shape, dtype=a.dtype))
    info_d = cuda.device_array(info_shape, dtype=solver.info_type)

    kernel[1, solver.block_dim](a_d, sigma_d, u_d, vt_d, info_d)
    cuda.synchronize()

    a_result = a_d.copy_to_host()
    sigma_result = sigma_d.copy_to_host()
    u_result = u_d.copy_to_host()
    vt_result = vt_d.copy_to_host()
    info_h = info_d.copy_to_host()

    for batch in range(solver.batches_per_block):
        assert info_h[batch] == 0

        s_ref = np.linalg.svd(a[batch], compute_uv=False)
        verify_relative_error(sigma_result[batch], s_ref, _PREC_TABLE[precision], _ABS_ERR, solver)

        if calculate_u:
            u_batch = u_result[batch][:, :min_mn]
        elif job_u == "overwrite_vectors":
            u_batch = a_result[batch][:, :min_mn]
        else:
            u_batch = None

        if calculate_vt:
            vt_batch = vt_result[batch][:min_mn, :]
        elif job_vt == "overwrite_vectors":
            vt_batch = a_result[batch][:min_mn, :]
        else:
            vt_batch = None

        if u_batch is not None:
            gram = u_batch.conj().T @ u_batch
            verify_relative_error(gram, np.eye(min_mn, dtype=gram.dtype), _PREC_TABLE[precision], _ABS_ERR, solver)

        if vt_batch is not None:
            gram = vt_batch @ vt_batch.conj().T
            verify_relative_error(gram, np.eye(min_mn, dtype=gram.dtype), _PREC_TABLE[precision], _ABS_ERR, solver)

        if u_batch is not None and vt_batch is not None:
            a_recreated = u_batch @ np.diag(sigma_result[batch]) @ vt_batch
            verify_relative_error(a_recreated, a[batch], _PREC_TABLE[precision], _ABS_ERR, solver)


# ======================================
# Thread execution
# ======================================

_THREAD_EXECUTION_THREADS = 8


_THREAD_POTRF_CASES = _axis_combinations(
    8,
    [
        ["runtime_ld", "compiletime_ld"],
        [np.float64, np.float32],
        ["col_major", "row_major"],
        ["real", "complex"],
        ["upper", "lower"],
    ],
)


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="Thread execution requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,precision,arrangement,data_type,fill_mode", _THREAD_POTRF_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_thread_execution_cholesky(compiler, api, precision, arrangement, data_type, fill_mode):
    cuda = compiler.runtime

    solver = CholeskySolver(
        size=(5, 5),
        execution="Thread",
        precision=precision,
        arrangement=(arrangement, arrangement),
        data_type=data_type,
        fill_mode=fill_mode,
    )
    assert solver.execution == "Thread"
    assert solver.block_dim is None
    assert solver.batches_per_block is None

    a_shape = (_THREAD_EXECUTION_THREADS, solver.m, solver.n)
    a_strides = solver.a_strides()
    a_n = a_strides[0] * _THREAD_EXECUTION_THREADS

    @cuda.jit
    def f(a, info):
        smem = cuda.shared.array(shape=(a_n,), dtype=solver.value_type, alignment=16)
        tid = cuda.threadIdx.x
        base = tid * a_strides[0]

        load_strided_3d_thread(a, smem, tid, a_shape, a_strides)

        if api == "compiletime_ld":
            solver.factorize(smem[base:], info[tid:])
        else:
            solver.factorize(smem[base:], info[tid:], lda=solver.lda)

        store_strided_3d_thread(smem, a, tid, a_shape, a_strides)

    a = prepare_random_matrix(
        a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
        is_positive_definite=True,
    )

    a_d = cuda.to_device(a)
    info_d = cuda.device_array((_THREAD_EXECUTION_THREADS,), dtype=solver.info_type)

    f[1, _THREAD_EXECUTION_THREADS](a_d, info_d)
    cuda.synchronize()

    a_result = a_d.copy_to_host()
    info_result = info_d.copy_to_host()

    for thread in range(_THREAD_EXECUTION_THREADS):
        assert info_result[thread] == 0

        numpy_result = scipy.linalg.cholesky(a[thread], lower=(fill_mode == "lower"))

        verify_triangular_relative_error(
            a_result[thread], numpy_result, _PREC_TABLE[solver.precision], _ABS_ERR, solver, fill_mode
        )


_THREAD_HEEV_CASES = _axis_combinations(
    8,
    [
        ["runtime_ld", "compiletime_ld"],
        [np.float64, np.float32],
        ["col_major", "row_major"],
        ["real", "complex"],
        ["upper", "lower"],
        ["no_vectors", "overwrite_vectors"],
    ],
)


@pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="heev requires libmathdx >= 0.4.2")
@pytest.mark.parametrize("api,precision,arrangement,data_type,fill_mode,job", _THREAD_HEEV_CASES)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_thread_execution_heev(compiler, api, precision, arrangement, data_type, fill_mode, job):
    cuda = compiler.runtime

    solver = Solver(
        function="heev",
        size=(5, 5),
        execution="Thread",
        precision=precision,
        arrangement=(arrangement,),
        data_type=data_type,
        fill_mode=fill_mode,
        job=job,
    )
    assert solver.execution == "Thread"
    assert solver.block_dim is None
    assert solver.batches_per_block is None

    m = solver.m
    a_shape = (_THREAD_EXECUTION_THREADS, solver.m, solver.n)
    a_strides = (
        (solver.lda * solver.n, 1, solver.lda)
        if solver.a_arrangement == "col_major"
        else (solver.lda * solver.m, solver.lda, 1)
    )
    a_n = a_strides[0] * _THREAD_EXECUTION_THREADS
    lambda_n = _THREAD_EXECUTION_THREADS * m
    workspace_per_thread = max(solver.workspace_size, 1)
    workspace_n = _THREAD_EXECUTION_THREADS * workspace_per_thread

    @cuda.jit
    def kernel(a, lambda_out, info):
        smem_a = cuda.shared.array(shape=(a_n,), dtype=solver.value_type, alignment=16)
        smem_lambda = cuda.shared.array(shape=(lambda_n,), dtype=solver.precision)
        smem_workspace = cuda.shared.array(shape=(workspace_n,), dtype=solver.value_type, alignment=16)

        tid = cuda.threadIdx.x
        a_base = tid * a_strides[0]
        lambda_base = tid * m
        workspace_base = tid * workspace_per_thread

        load_strided_3d_thread(a, smem_a, tid, a_shape, a_strides)

        if api == "compiletime_ld":
            solver.execute(smem_a[a_base:], smem_lambda[lambda_base:], smem_workspace[workspace_base:], info[tid:])
        else:
            solver.execute(smem_a[a_base:], solver.lda, smem_lambda[lambda_base:], smem_workspace[workspace_base:], info[tid:])

        store_strided_3d_thread(smem_a, a, tid, a_shape, a_strides)

        for i in range(m):
            lambda_out[tid, i] = smem_lambda[lambda_base + i]

    a = prepare_random_matrix(
        a_shape,
        dtype=solver.precision,
        is_complex=(solver.data_type == "complex"),
        is_diag_dom=True,
        is_hermitian=True,
    )

    a_d = cuda.to_device(a)
    lambda_d = cuda.to_device(np.ones((_THREAD_EXECUTION_THREADS, m), dtype=solver.precision))
    info_d = cuda.device_array((_THREAD_EXECUTION_THREADS,), dtype=solver.info_type)

    kernel[1, _THREAD_EXECUTION_THREADS](a_d, lambda_d, info_d)
    cuda.synchronize()

    a_result = a_d.copy_to_host()
    lambda_result = lambda_d.copy_to_host()
    info_result = info_d.copy_to_host()

    for thread in range(_THREAD_EXECUTION_THREADS):
        assert info_result[thread] == 0

        w_ref, _ = scipy.linalg.eigh(a[thread], lower=(fill_mode == "lower"))
        verify_relative_error(lambda_result[thread], w_ref, _PREC_TABLE[solver.precision], _ABS_ERR, solver)

        if job == "overwrite_vectors":
            v_test = a_result[thread]
            av = a[thread] @ v_test
            vl = v_test * lambda_result[thread]
            verify_relative_error(av, vl, _PREC_TABLE[solver.precision], _ABS_ERR, solver)

            gram = v_test.conj().T @ v_test
            verify_relative_error(gram, np.eye(m, dtype=v_test.dtype), _PREC_TABLE[solver.precision], _ABS_ERR, solver)


# ======================================
# Linking
# ======================================


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_link_same_descriptor_two_signatures_single_kernel(compiler, monkeypatch):
    cuda = compiler.runtime
    solver = Solver(
        function="potrf", size=(8, 8), precision=np.float32, execution="Block", fill_mode="lower", block_dim="suggested"
    )
    a_shape = (solver.batches_per_block, solver.m, solver.n)
    a_strides = (solver.lda * solver.n, 1, solver.lda)
    n_a = a_strides[0] * solver.batches_per_block
    info_shape = (solver.batches_per_block,)

    module_suffix = {"numba_cuda": "numba", "numba_cuda_mlir": "numba_cuda_mlir"}[compiler.name]
    module = importlib.import_module(f"nvmath.device.cusolverdx_{module_suffix}")
    symbols = []

    def spy(*args, **kwargs):
        code, symbol = compile_solver_execute(*args, **kwargs)
        symbols.append(symbol)
        return code, symbol

    monkeypatch.setattr(module, "compile_solver_execute", spy)

    @cuda.jit
    def f(a, info0, info1):
        a0 = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        a1 = cuda.shared.array(n_a, dtype=solver.value_type, alignment=16)
        load_strided_3d(a, a0, a_shape, a_strides)
        load_strided_3d(a, a1, a_shape, a_strides)
        cuda.syncthreads()
        solver.execute(a0, np.int32(solver.lda), info0)
        solver.execute(a1, np.int64(solver.lda), info1)
        cuda.syncthreads()
        store_strided_3d(a0, a, a_shape, a_strides)

    a = prepare_random_matrix(a_shape, dtype=solver.precision, is_diag_dom=True, is_positive_definite=True)
    a_d = cuda.to_device(a)
    info0_d = cuda.device_array(info_shape, dtype=solver.info_type)
    info1_d = cuda.device_array(info_shape, dtype=solver.info_type)

    f[1, solver.block_dim](a_d, info0_d, info1_d)
    cuda.synchronize()

    # Both calls compile the same libmathdx descriptor, so its LTO-IR must be linked once.
    assert len(symbols) >= 2 and len(set(symbols)) == 1

    a_result = a_d.copy_to_host()
    assert np.all(info0_d.copy_to_host() == 0) and np.all(info1_d.copy_to_host() == 0)
    reference = scipy.linalg.cholesky(a[0], lower=True)
    verify_triangular_relative_error(a_result[0], reference, _PREC_TABLE[solver.precision], _ABS_ERR, solver, "lower")


# ======================================
# Regressions
# ======================================


@pytest.mark.parametrize(
    "execution, batches_per_block",
    [
        pytest.param("Block", 2, id="block"),
        pytest.param(
            "Thread",
            None,
            id="thread",
            marks=pytest.mark.skipif(not _ENABLE_CUSOLVERDX_0_4, reason="Thread execution requires libmathdx >= 0.4.2"),
        ),
    ],
)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_least_squares_bx_size_in_kernel(compiler, execution, batches_per_block):
    cuda = compiler.runtime
    solver = LeastSquaresSolver(size=(8, 4, 1), precision=np.float32, execution=execution, batches_per_block=batches_per_block)
    ldb = solver.ldb + 3

    @cuda.jit
    def f(out):
        out[0] = solver.bx_size()
        out[1] = solver.bx_size(ldb=ldb)

    out = cuda.device_array(2, dtype=np.int64)
    f[1, 1](out)
    cuda.synchronize()

    expected = (16, 22) if execution == "Block" else (8, 11)
    assert tuple(out.copy_to_host()) == expected
