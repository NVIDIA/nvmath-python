# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import os
import re
import subprocess
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from cuda import pathfinder

from nvmath.device import (
    Dim3,
    Matmul,
    TransposeMode,
    axpby,
    clear,
    complex32,
    complex64,
    complex128,
    copy,
    copy_fragment,
    copy_wait,
    make_fragment_like,
    make_tensor,
)
from nvmath.device.common_cuda import ComputeCapability
from nvmath.device.cublasdx import DevicePipeline
from nvmath.device.cublasdx_backend import MAX_ALIGNMENT, Arrangement, Precision

from .helpers import (
    _TOLERANCE,
    SM80,
    random_complex,
    random_int,
    random_real,
    requires_pipeline,
    set_device,
    show_MM_traits,
    skip_nvbug_5218000,
    time_this,
)
from .utils.common_axes import Compiler, all_compiler_params
from .utils.seeding import seeder  # noqa: F401

pytestmark = pytest.mark.usefixtures("seeder")


def flip_if(shape, trans):
    assert len(shape) == 2
    assert trans in ["transposed", "conj_transposed", "non_transposed"]
    if trans == "transposed" or trans == "conj_transposed":
        return (shape[1], shape[0])
    elif trans == "non_transposed":
        return (shape[0], shape[1])
    else:
        raise AssertionError()


@pytest.mark.parametrize(
    "shape,block_size,block_dim,data_type,trans,arrangement,precision,np_type,nvmath_type,explicit_ld",
    [
        # Various data_types and T/N/C
        (
            (16, 4, 2),
            32,
            None,
            "complex",
            ("conj_transposed", "conj_transposed"),
            None,
            np.float32,
            np.complex64,
            complex64,
            True,
        ),
        (
            (4, 8, 2),
            32,
            None,
            "complex",
            ("conj_transposed", "conj_transposed"),
            None,
            np.float32,
            np.complex64,
            complex64,
            False,
        ),
        (
            (16, 32, 2),
            32,
            None,
            "complex",
            ("non_transposed", "non_transposed"),
            None,
            np.float16,
            np.dtype([("x", np.float16), ("y", np.float16)]),
            complex32,
            False,
        ),
        (
            (4, 32, 8),
            32,
            None,
            "complex",
            ("non_transposed", "non_transposed"),
            None,
            np.float16,
            np.dtype([("x", np.float16), ("y", np.float16)]),
            complex32,
            False,
        ),
        (
            (4, 16, 2),
            128,
            None,
            "complex",
            ("non_transposed", "non_transposed"),
            None,
            np.float32,
            np.complex64,
            complex64,
            False,
        ),
        (
            (2, 2, 32),
            256,
            None,
            "complex",
            ("non_transposed", "non_transposed"),
            None,
            np.float64,
            np.complex128,
            complex128,
            True,
        ),
        (
            (16, 16, 16),
            32,
            None,
            "real",
            ("non_transposed", "non_transposed"),
            None,
            np.float32,
            np.float32,
            np.float32,
            False,
        ),
        ((8, 8, 8), 32, None, "real", ("transposed", "non_transposed"), None, np.float64, np.float64, np.float64, False),
        (
            (16, 16, 16),
            32,
            None,
            "real",
            ("non_transposed", "non_transposed"),
            None,
            np.float16,
            np.float16,
            np.float16,
            False,
        ),
        ((2, 2, 2), 64, None, "real", ("non_transposed", "transposed"), None, np.float32, np.float32, np.float32, True),
        ((2, 4, 2), 64, None, "real", ("transposed", "transposed"), None, np.float64, np.float64, np.float64, True),
        ((8, 16, 4), 64, None, "real", ("non_transposed", "transposed"), None, np.float64, np.float64, np.float64, True),
        ((2, 16, 32), 64, None, "real", ("transposed", "non_transposed"), None, np.float64, np.float64, np.float64, True),
        # arrangement
        ((2, 4, 8), 64, None, "real", None, ("row_major", "row_major", "row_major"), np.float32, np.float32, np.float32, True),
        ((2, 4, 8), 64, None, "real", None, ("row_major", "row_major", "col_major"), np.float32, np.float32, np.float32, True),
        ((2, 4, 8), 64, None, "real", None, ("row_major", "col_major", "col_major"), np.float32, np.float32, np.float32, True),
        ((2, 4, 8), 64, None, "real", None, ("col_major", "col_major", "col_major"), np.float32, np.float32, np.float32, True),
        # precision
        (
            (2, 4, 8),
            64,
            None,
            "real",
            None,
            ("col_major", "col_major", "col_major"),
            (np.float16, np.float16, np.float32),
            (np.float16, np.float16, np.float32),
            (np.float16, np.float16, np.float32),
            True,
        ),
        (
            (2, 4, 8),
            64,
            None,
            "real",
            None,
            ("col_major", "col_major", "col_major"),
            (np.int8, np.int8, np.int32),
            (np.int8, np.int8, np.int32),
            (np.int8, np.int8, np.int32),
            True,
        ),
        (
            (2, 4, 8),
            64,
            None,
            "real",
            None,
            ("col_major", "col_major", "col_major"),
            (np.uint8, np.uint8, np.uint32),
            (np.uint8, np.uint8, np.uint32),
            (np.uint8, np.uint8, np.uint32),
            True,
        ),
        # Non powers of 2 sizes
        ((5, 8, 13), 33, None, "real", ("non_transposed", "transposed"), None, np.float16, np.float16, np.float16, False),
        ((3, 64, 1), 37, None, "real", ("transposed", "transposed"), None, np.float64, np.float64, np.float64, False),
        ((1, 1, 1), 63, None, "real", ("non_transposed", "transposed"), None, np.float64, np.float64, np.float64, False),
        ((7, 5, 3), 127, None, "real", ("transposed", "non_transposed"), None, np.float32, np.float32, np.float32, False),
        ((7, 5, 3), 1023, None, "real", ("transposed", "non_transposed"), None, np.float32, np.float32, np.float32, False),
        # 2D+ block_dim
        (
            (15, 17, 19),
            None,
            (32, 1, 1),
            "real",
            ("transposed", "non_transposed"),
            None,
            np.float32,
            np.float32,
            np.float32,
            False,
        ),
        (
            (1, 59, 1),
            None,
            (33, 1, 1),
            "real",
            ("transposed", "non_transposed"),
            None,
            np.float32,
            np.float32,
            np.float32,
            False,
        ),
        (
            (59, 1, 1),
            None,
            (1023, 1, 1),
            "real",
            ("transposed", "non_transposed"),
            None,
            np.float32,
            np.float32,
            np.float32,
            False,
        ),
        (
            (1, 1, 17),
            None,
            (4, 16, 1),
            "real",
            ("transposed", "non_transposed"),
            None,
            np.float32,
            np.float32,
            np.float32,
            False,
        ),
        (
            (1, 1, 17),
            None,
            (4, 4, 4),
            "real",
            ("transposed", "non_transposed"),
            None,
            np.float32,
            np.float32,
            np.float32,
            False,
        ),
        (
            (3, 3, 3),
            None,
            (5, 7, 3),
            "real",
            ("transposed", "non_transposed"),
            None,
            np.float32,
            np.float32,
            np.float32,
            False,
        ),
    ],
)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_matmul(
    compiler,
    shape,
    block_size,
    block_dim,
    data_type,
    trans,
    arrangement,
    precision,
    np_type,
    nvmath_type,
    explicit_ld,
):
    cuda = compiler.runtime
    skip_nvbug_5218000(precision, size=shape, dynamic_ld=explicit_ld)

    a_precision = precision[0] if isinstance(precision, Sequence) else precision
    b_precision = precision[1] if isinstance(precision, Sequence) else precision
    c_precision = precision[2] if isinstance(precision, Sequence) else precision

    m, n, k = shape

    SM = set_device()
    if SM.major * 100 + SM.minor * 10 not in {900, 1000, 1030, 1100}:
        SM = ComputeCapability(SM.major, SM.minor)
    MM: Matmul = time_this(
        "matmul codegen",
        Matmul,
        size=(m, n, k),
        data_type=data_type,
        precision=precision,
        transpose_mode=trans,
        arrangement=arrangement,
        block_size=block_size,
        block_dim=block_dim,
        execution="Block",
    )
    show_MM_traits(MM)

    a_value_type = MM.a_value_type
    b_value_type = MM.b_value_type
    c_value_type = MM.c_value_type

    assert MM.size == (m, n, k)
    if trans:
        assert MM.transpose_mode == TransposeMode(*trans)
    else:
        assert MM.transpose_mode is None
    if arrangement:
        assert MM.arrangement == Arrangement(*arrangement)
    else:
        assert MM.arrangement is None
    assert MM.a_value_type == (nvmath_type[0] if isinstance(nvmath_type, Sequence) else nvmath_type)
    assert MM.b_value_type == (nvmath_type[1] if isinstance(nvmath_type, Sequence) else nvmath_type)
    assert MM.c_value_type == (nvmath_type[2] if isinstance(nvmath_type, Sequence) else nvmath_type)
    assert MM.a_dim == flip_if((m, k), trans[0] if trans else "non_transposed")
    assert MM.b_dim == flip_if((k, n), trans[1] if trans else "non_transposed")
    assert MM.c_dim == (m, n)
    assert MM.a_size == m * k
    assert MM.b_size == k * n
    assert MM.c_size == m * n

    # There is a dedicated test for shared memory size
    assert MM.get_shared_storage_size() > 0

    if block_size is not None:
        assert MM.block_dim == (block_size, 1, 1)
    elif block_dim is not None:
        assert MM.block_dim == Dim3(*block_dim)
    assert MM.max_threads_per_block <= 1024
    assert MM.sm == SM

    a_size = MM.a_size
    b_size = MM.b_size
    c_size = MM.c_size
    block_dim = MM.block_dim

    if data_type == "real":
        alpha = 3.0
        beta = -2.0
        if issubclass(c_precision, np.unsignedinteger):
            beta = 2.0
    else:
        alpha = 1.0 + 2.0j
        beta = 3.0 + 4.0j

    lda, ldb, ldc = MM.leading_dimension.a, MM.leading_dimension.b, MM.leading_dimension.c

    A_TRANS_CONJ = trans and trans[0] in {"transposed", "conj_transposed"}
    B_TRANS_CONJ = trans and trans[1] in {"transposed", "conj_transposed"}

    A_ROW_MAJOR = arrangement and arrangement[0] == "row_major"
    B_ROW_MAJOR = arrangement and arrangement[1] == "row_major"
    C_ROW_MAJOR = arrangement and arrangement[2] == "row_major"

    @cuda.jit(launch_bounds=(MM.block_size, 1))
    def f(a_global, b_global, c_global):
        # Input/output
        a_smem = cuda.shared.array(shape=(a_size,), dtype=a_value_type)
        b_smem = cuda.shared.array(shape=(b_size,), dtype=b_value_type)
        c_smem = cuda.shared.array(shape=(c_size,), dtype=c_value_type)

        if cuda.threadIdx.x == 0 and cuda.threadIdx.y == 0 and cuda.threadIdx.z == 0:
            if A_TRANS_CONJ:  # A is k x m, col-major-lda
                for j in range(m):
                    for i in range(k):
                        a_smem[j * lda + i] = a_global[i, j]  # k x m
            else:  # A is m x k, col-major-lda
                for j in range(k):
                    for i in range(m):
                        if A_ROW_MAJOR:
                            a_smem[i * lda + j] = a_global[i, j]  # m x k
                        else:
                            a_smem[j * lda + i] = a_global[i, j]  # m x k
            if B_TRANS_CONJ:  # B is n x k, col-major-ldc
                for j in range(k):
                    for i in range(n):
                        b_smem[j * ldb + i] = b_global[i, j]  # n x k
            else:  # B is k x n, col-major-ldc
                for j in range(n):
                    for i in range(k):
                        if B_ROW_MAJOR:
                            b_smem[i * ldb + j] = b_global[i, j]  # k x n
                        else:
                            b_smem[j * ldb + i] = b_global[i, j]  # k x n
            for j in range(n):
                for i in range(m):
                    if C_ROW_MAJOR:
                        c_smem[i * ldc + j] = c_global[i, j]  # m x n
                    else:
                        c_smem[j * ldc + i] = c_global[i, j]  # m x n
        cuda.syncthreads()

        # Execute FFT
        if explicit_ld:
            MM.execute(alpha, a_smem, lda, b_smem, ldb, beta, c_smem, ldc)
        else:
            MM.execute(alpha, a_smem, b_smem, beta, c_smem)

        cuda.syncthreads()
        if cuda.threadIdx.x == 0 and cuda.threadIdx.y == 0 and cuda.threadIdx.z == 0:
            for j in range(n):
                for i in range(m):
                    if C_ROW_MAJOR:
                        c_global[i, j] = c_smem[i * ldc + j]
                    else:
                        c_global[i, j] = c_smem[j * ldc + i]

    generate = random_real if data_type == "real" else random_complex
    if issubclass(a_precision, np.integer):
        generate = random_int

    if trans and trans[0] != "non_transposed":
        a = generate((k, m), a_precision)
    else:
        a = generate((m, k), a_precision)

    if trans and trans[1] != "non_transposed":
        b = generate((n, k), b_precision)
    else:
        b = generate((k, n), b_precision)

    c = generate((m, n), c_precision)

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    c_d = cuda.to_device(c)
    print("Input (a): ", a)
    print("Input (b): ", b)
    print("Input (c): ", c)

    t0 = time.time()
    f[1, block_dim](a_d, b_d, c_d)
    t1 = time.time()
    print("Numba codegen time ", t1 - t0)
    cuda.synchronize()

    c_test = c_d.copy_to_host()

    if not trans or trans[0] == "non_transposed":
        a_ref = a
    elif trans[0] == "conj_transposed":
        a_ref = a.conj().T
    else:
        assert trans[0] == "transposed"
        a_ref = a.T

    if not trans or trans[1] == "non_transposed":
        b_ref = b
    elif trans[1] == "conj_transposed":
        b_ref = b.conj().T
    else:
        assert trans[1] == "transposed"
        b_ref = b.T

    if a_precision != c_precision or b_precision != c_precision:
        c_ref = (
            np.dtype(c.dtype).type(alpha) * (a_ref.astype(c_precision) @ b_ref.astype(c_precision))
            + np.dtype(c.dtype).type(beta) * c
        )
    else:
        c_ref = alpha * (a_ref @ b_ref) + beta * c

    print("Output test: ", c_test)
    print("Output ref: ", c_ref)

    # https://github.com/NVIDIA/CUDALibrarySamples/blob/main/cuBLAS/Emulation/gemm_grading/grade_blas3.cpp
    bound = abs(alpha) * (np.abs(a_ref.astype(c.dtype)) @ np.abs(b_ref.astype(c.dtype))) + abs(beta) * np.abs(c)
    error = np.max(np.abs(c_test - c_ref) / np.where(bound > 0, bound, 1))
    assert np.linalg.norm(c_test) > 0 and np.linalg.norm(c_ref) > 0
    max_error = (
        0
        if issubclass(c_precision, np.integer)
        else max(_TOLERANCE[p] for p in precision)
        if isinstance(precision, Sequence)
        else _TOLERANCE[precision]
    )
    assert error <= max_error


def test_valid():
    base_kwargs = {
        "size": (8, 4, 16),
        "data_type": "real",
        "precision": np.float32,
        "transpose_mode": TransposeMode("transposed", "non_transposed"),
        "execution": "Block",
        "sm": SM80.cc,
    }
    base_MM = Matmul(**base_kwargs)

    count = 0
    for (bd,) in base_MM.valid("block_dim"):
        MM0 = Matmul(**base_kwargs, block_dim=bd)
        assert isinstance(MM0, Matmul)
        MM1 = Matmul(**base_kwargs, block_dim=bd)
        assert isinstance(MM1, Matmul)
        count += 1

    assert count > 0


@pytest.mark.parametrize(
    "tensor_types",
    [
        ("smem_a", "smem_b", "smem_c"),
        ("smem_a", "smem_b", "rmem_c"),
        ("smem_a", "smem_b", "suggested_smem_c"),
        ("suggested_smem_a", "suggested_smem_b", "suggested_smem_c"),
        ("suggested_smem_a", "suggested_smem_b", "suggested_rmem_c"),
    ],
)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_opaque_tensor(compiler, tensor_types):
    cuda = compiler.runtime
    m, n, k = 4, 2, 8
    block_size = 64
    precision = Precision(np.float32, np.float32, np.float64)

    assert precision.a == precision.b
    MM = Matmul(
        size=(m, n, k),
        precision=precision,
        data_type="real",
        arrangement=("col_major", "row_major", "row_major"),
        execution="Block",
        block_size=block_size,
    )

    is_suggested_a = "suggested" in tensor_types[0]
    is_suggested_b = "suggested" in tensor_types[1]
    is_suggested_c = "suggested" in tensor_types[2]

    is_rmem_c = "rmem" in tensor_types[2]

    @cuda.jit()
    def f(alpha, a, b, beta, c, output):
        # Workaround to set shared memory alignment = 16 bytes (size of c64).
        smem = cuda.shared.array(shape=(0,), dtype=np.complex64).view(precision.a)
        smem_a_buffer, smem = smem[: MM.a_size], smem[MM.a_size :]
        smem_b_buffer, smem = smem[: MM.b_size], smem[MM.b_size :]

        gmem_a = make_tensor(a, MM.get_layout_gmem_a())
        gmem_b = make_tensor(b, MM.get_layout_gmem_b())
        gmem_c = make_tensor(c, MM.get_layout_gmem_c())
        gmem_output = make_tensor(output, MM.get_layout_gmem_c())

        layout_a = MM.suggest_layout_smem_a() if is_suggested_a else MM.get_layout_smem_a()
        layout_b = MM.suggest_layout_smem_b() if is_suggested_b else MM.get_layout_smem_b()

        smem_a = make_tensor(smem_a_buffer, layout_a)
        smem_b = make_tensor(smem_b_buffer, layout_b)

        copy(gmem_a, smem_a, alignment=16)
        copy(gmem_b, smem_b, alignment=16)
        copy_wait()

        if not is_rmem_c:
            smem_c_buffer = smem.view(precision.c)
            layout_c = MM.suggest_layout_smem_c() if is_suggested_c else MM.get_layout_smem_c()
            smem_c = make_tensor(smem_c_buffer, layout_c)

            copy(gmem_c, smem_c, alignment=16)
            copy_wait()

            MM.execute(alpha, smem_a, smem_b, beta, smem_c)

            cuda.syncthreads()

            copy(smem_c, gmem_output, alignment=16)

            copy_wait()

            return

        rmem_c_compute_buffer = cuda.local.array(shape=(MM.c_size,), dtype=MM.c_value_type)
        layout_c = MM.suggest_layout_rmem_c() if is_suggested_c else MM.get_layout_rmem_c()
        rmem_c_compute = make_tensor(rmem_c_compute_buffer, layout_c)

        clear(rmem_c_compute)

        MM.execute(smem_a, smem_b, rmem_c_compute)

        rmem_c_buffer = cuda.local.array(shape=(MM.c_size,), dtype=MM.c_value_type)
        rmem_c = make_tensor(rmem_c_buffer, layout_c)

        copy_fragment(gmem_c, rmem_c)
        axpby(alpha, rmem_c_compute, beta, rmem_c)
        copy_fragment(rmem_c, gmem_output)

    a = random_real(MM.a_dim, precision.a, order="F")
    b = random_real(MM.b_dim, precision.b, order="C")
    c = random_real(MM.c_dim, precision.c, order="C")
    output = np.empty_like(c)

    alpha = 2.0
    beta = 3.0

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    c_d = cuda.to_device(c)
    output_d = cuda.to_device(output)

    f[1, MM.block_dim, 0, MM.get_shared_storage_size()](alpha, a_d, b_d, beta, c_d, output_d)
    cuda.synchronize()

    data_test = output_d.copy_to_host()
    data_ref = alpha * a.astype(precision.c) @ b.astype(precision.c) + beta * c

    error = np.linalg.norm(data_test - data_ref) / np.linalg.norm(data_ref)
    assert error < 1e-2


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_copy_negative_cases(compiler):
    """Test error handling in copy and copy_fragment functions"""
    cuda = compiler.runtime
    TypingError = compiler.typing_error

    m, n, k = 4, 2, 8
    block_size = 64
    precision = Precision(np.float32, np.float32, np.float32)

    MM = Matmul(
        size=(m, n, k),
        precision=precision,
        data_type="real",
        arrangement=("col_major", "row_major", "row_major"),
        execution="Block",
        block_size=block_size,
    )

    # Test 1: copy_fragment used with non-rmem tensor
    with pytest.raises(TypingError, match="copy_fragment is only supported for rmem tensors"):

        @cuda.jit
        def test_copy_fragment_on_smem(a, output):
            smem_buffer = cuda.shared.array(shape=(MM.a_size,), dtype=precision.a)
            gmem_a = make_tensor(a, MM.get_layout_gmem_a())
            smem_a = make_tensor(smem_buffer, MM.get_layout_smem_a())

            # This should raise error: copy_fragment on smem
            copy_fragment(gmem_a, smem_a)

        a_test = np.zeros(MM.a_dim, dtype=precision.a)
        output_test = np.zeros(MM.a_dim, dtype=precision.a)
        test_copy_fragment_on_smem[1, MM.block_dim](a_test, output_test)

    # Test 2: copy used with rmem tensor
    with pytest.raises(TypingError, match="copy is not supported for rmem tensors"):

        @cuda.jit
        def test_copy_on_rmem(c):
            gmem_c = make_tensor(c, MM.get_layout_gmem_c())
            rmem_buffer = cuda.local.array(shape=(MM.c_size,), dtype=MM.c_value_type)
            rmem_c = make_tensor(rmem_buffer, MM.suggest_layout_rmem_c())

            # This should raise error: copy on rmem
            copy(gmem_c, rmem_c)

        c_test = np.zeros(MM.c_dim, dtype=precision.c)
        test_copy_on_rmem[1, MM.block_dim](c_test)


@pytest.mark.skip("Blas partition_like_C is not yet implemented")
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_make_fragment_like_C(compiler):
    cuda = compiler.runtime
    MM = Matmul(
        size=(2, 2, 2),
        data_type="real",
        precision=np.float32,
        arrangement=("col_major", "col_major", "col_major"),
        execution="Block",
    )

    c_size = MM.suggest_layout_rmem_c().size
    assert c_size == 1

    @cuda.jit()
    def kernel(c):
        gmem_c = make_tensor(c, MM.get_layout_gmem_c())
        accumulator = MM.suggest_accumulator()
        c_frag = accumulator.partition_like_C(gmem_c)

        if accumulator.is_thread_active():
            for i in range(c_size):
                if (not accumulator.is_predicated()) or accumulator.is_index_in_bounds(i):
                    c_frag[i] = c_frag[i] * 2

    a = np.arange(4, dtype=np.float32).reshape((2, 2))
    kernel[1, MM.block_dim](a)
    expected = np.arange(4, dtype=np.float32).reshape((2, 2)) * 2
    assert np.allclose(a, expected)


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_lto_symbol_duplicate(compiler):
    """
    Test that two different MM(...) function overloads points to the same LTO
    symbol without causing a duplicate symbol error at link time.

    Two local arrays have different type (ndim is different), so that triggers
    overload resolution twice in Numba.
    """
    cuda = compiler.runtime
    alpha, beta = 1.1, 1.2
    m, n, k = 4, 2, 8
    block_size = 64
    precision = np.float32

    MM = Matmul(
        size=(m, n, k),
        precision=precision,
        data_type="real",
        arrangement=("col_major", "row_major", "row_major"),
        execution="Block",
        block_size=block_size,
    )

    @cuda.jit
    def f(a, b, c):
        shared_a1 = cuda.shared.array(shape=(MM.a_size,), dtype=MM.a_value_type)
        shared_a1[0] = a[0, 0]
        shared_a2 = cuda.shared.array(shape=MM.a_dim, dtype=MM.a_value_type)
        shared_a2[0, 0] = a[0, 0]
        cuda.syncthreads()
        MM.execute(alpha, shared_a1, b, beta, c)
        MM.execute(alpha, shared_a2, b, beta, c)

    a = np.ones(shape=MM.a_dim, dtype=MM.a_value_type)
    b = np.ones(shape=MM.b_dim, dtype=MM.b_value_type)
    c = np.ones(shape=MM.c_dim, dtype=MM.c_value_type)
    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    c_d = cuda.to_device(c)

    f[1, MM.block_size](a_d, b_d, c_d)


def _inspect_sass_str(specialization) -> str:
    sass = specialization.inspect_sass()
    if not isinstance(sass, str):
        assert len(sass) == 1
        sass = list(sass.values())[0]
    assert isinstance(sass, str) and sass.strip()
    return sass


def _ensure_no_calls(sass_str: str, tmp_path, name: str) -> None:
    calls = [line.strip() for line in sass_str.splitlines() if re.search(r"\bCALL\b", line)]
    if not calls:
        return

    dump = tmp_path / f"{name}.sass"
    dump.write_text(sass_str)

    shown = "\n".join(calls[:10])
    omitted = f"\n... and {len(calls) - 10} more" if len(calls) > 10 else ""
    raise AssertionError(f"SASS contains {len(calls)} CALL instruction(s):\n{shown}{omitted}\nFull SASS: {dump}")


def _is_nvdisasm_from_ctk13() -> bool:
    nvdisasm_path = pathfinder.find_nvidia_binary_utility("nvdisasm")

    if not nvdisasm_path:
        return False
    try:
        output = subprocess.check_output([nvdisasm_path, "--version"], stderr=subprocess.STDOUT, text=True)
        return "V13." in output or "Release 13." in output
    except Exception:
        return False


skip_pre_sm75_nvdisasm13 = pytest.mark.skipif(
    set_device() < ComputeCapability(7, 5) and _is_nvdisasm_from_ctk13(),
    reason="nvdisasm from ctk13 is unsupported on pre sm7.5",
)


@skip_pre_sm75_nvdisasm13
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_ensure_proper_linking(compiler, tmp_path, monkeypatch):
    cuda = compiler.runtime
    # We validate LLVM declarations for cublasDx device symbols
    # and require no CALLs in SASS,  because even small
    # IR prototype/type mismatches (named vs anonymous tensor structs,
    # void vs i8* return) can block inlining and yield
    # wrong stack-size metadata. When that happens, generated machine
    # code may similar, but launch-time stack allocation can be underestimated
    # failing at runtime and performance degradation may occur.

    MM = Matmul(
        size=(128, 128, 32),
        precision=(np.float16, np.float16, np.float32),
        data_type="real",
        arrangement=("col_major", "row_major", "row_major"),
        execution="Block",
        block_size=256,
    )

    a_layout = MM.suggest_layout_smem_a()
    b_layout = MM.suggest_layout_smem_b()

    @cuda.jit
    def f(a, b, c):
        smem = cuda.shared.array(shape=(0,), dtype=np.float16, alignment=16)

        smem_a_buffer, smem = smem[: a_layout.cosize], smem[a_layout.cosize :]
        smem_b_buffer, smem = smem[: b_layout.cosize], smem[b_layout.cosize :]

        gmem_a = make_tensor(a, MM.get_layout_gmem_a())
        gmem_b = make_tensor(b, MM.get_layout_gmem_b())
        gmem_c = make_tensor(c, MM.get_layout_gmem_c())

        smem_a = make_tensor(smem_a_buffer, a_layout)
        smem_b = make_tensor(smem_b_buffer, b_layout)

        accumulator = MM.suggest_accumulator()

        copy(gmem_a, smem_a)
        copy(gmem_b, smem_b)
        copy_wait()

        MM.execute(smem_a, smem_b, accumulator)

        rmem_c = accumulator.get_results()
        rmem_c_fp64 = make_fragment_like(rmem_c, np.float64)
        for i in range(rmem_c.layout.cosize):
            rmem_c_fp64[i] = np.float64(rmem_c[i])

        rmem_d_fp64 = accumulator.make_partition_and_copy(gmem_c)

        axpby(2.0, rmem_c_fp64, 3.0, rmem_d_fp64)
        copy_fragment(rmem_d_fp64, gmem_c)

    a = random_real(MM.a_dim, np.float16, order="F")
    b = random_real(MM.b_dim, np.float16, order="C")
    c = random_real(MM.c_dim, np.float64, order="C")

    specialization = f.specialize(a, b, c)

    # 1. Verify proper void return types and argument names

    if compiler == Compiler.numba_cuda:
        llvm_modules = specialization.inspect_llvm()
        assert len(llvm_modules) == 1

        ir_str = list(llvm_modules.values())[0]
        assert isinstance(ir_str, str) and ir_str.strip()

        # declare void @"cublasdx_axpby_a4af1ab167eb098"(
        #     i8* %".1",
        #     %"struct.libmathdx_tensor_0s_0s" %".2",
        #     i8* %".3",
        #     %"struct.libmathdx_tensor_0s_0s" %".4",
        #     )
        m = re.search(r'declare void @"cublasdx_axpby[^"]+"\([^)]*\)', ir_str)
        assert m and m.group(0).count("i8*") == 2 and m.group(0).count("libmathdx_tensor_0s_0s") == 2

        # declare void @"cublasdx_copy_wait_7326a7c2a36b8197"()
        assert re.search(r'declare void @"cublasdx_copy_wait[^"]+"\(\)', ir_str)

        # declare void @"cublasdx_execute_34096a650c58ab3a"(
        #     %"struct.libmathdx_tensor_0s_0s" %".1",
        #     %"struct.libmathdx_tensor_0s_0s" %".2",
        #     %"struct.libmathdx_tensor_0s_0s" %".3",
        #     )
        m = re.search(r'declare void @"cublasdx_execute[^"]+"\([^)]*\)', ir_str)
        assert m and m.group(0).count("libmathdx_tensor_0s_0s") == 3

        # declare void @"cublasdx_create_c6f1a3210d6192d"(
        #     %"struct.libmathdx_tensor_0s_0s" %".1",
        #     )
        m = re.search(r'declare void @"cublasdx_create[^"]+"\([^)]*\)', ir_str)
        assert m and m.group(0).count("libmathdx_tensor_0s_0s") == 1

        # declare void @"cublasdx_zero_f322503a3b2529e4"(
        #     %"struct.libmathdx_tensor_0s_0s" %".1")
        m = re.search(r'declare void @"cublasdx_zero[^"]+"\([^)]*\)', ir_str)
        assert m and m.group(0).count("libmathdx_tensor_0s_0s") == 1

        # declare void @"cublasdx_copy_f92c23388277eb6e"(
        #     %"struct.libmathdx_tensor_0s_0s" %".1",
        #     %"struct.libmathdx_tensor_0s_0s" %".2",
        #     )
        assert re.search(
            r'declare void @"cublasdx_copy_(?!wait)[^"]+"\(%"struct\.libmathdx_tensor_0s_0s" %"\.1", '
            r'%"struct\.libmathdx_tensor_0s_0s" %"\.2"\)',
            ir_str,
        )
    else:
        llvm_modules = specialization.inspect_llvm()
        assert len(llvm_modules) == 1

        ir_str = list(llvm_modules.values())[0]
        assert isinstance(ir_str, str) and ir_str.strip()

        # declare void @cublasdx_axpby_a4af1ab167eb098(
        #     i8*,
        #     %struct.libmathdx_tensor_0s_0s,
        #     i8*,
        #     %struct.libmathdx_tensor_0s_0s,
        #     )
        # pointers are i8* below sm_100 and opaque (ptr) on sm_100+
        m = re.search(r"declare void @cublasdx_axpby[^(]+\([^)]*\)", ir_str)
        assert m and len(re.findall(r"i8\*|\bptr\b", m.group(0))) == 2
        assert m and m.group(0).count("libmathdx_tensor_0s_0s") == 2

        # declare void @cublasdx_copy_wait_7326a7c2a36b8197()
        assert re.search(r"declare void @cublasdx_copy_wait[^(]+\(\)", ir_str)

        # declare void @cublasdx_execute_34096a650c58ab3a(
        #     %struct.libmathdx_tensor_0s_0s,
        #     %struct.libmathdx_tensor_0s_0s,
        #     %struct.libmathdx_tensor_0s_0s,
        #     )
        m = re.search(r"declare void @cublasdx_execute[^(]+\([^)]*\)", ir_str)
        assert m and m.group(0).count("libmathdx_tensor_0s_0s") == 3

        # declare void @cublasdx_create_c6f1a3210d6192d(
        #     %struct.libmathdx_tensor_0s_0s,
        #     )
        m = re.search(r"declare void @cublasdx_create[^(]+\([^)]*\)", ir_str)
        assert m and m.group(0).count("libmathdx_tensor_0s_0s") == 1

        # declare void @cublasdx_zero_f322503a3b2529e4(
        #     %struct.libmathdx_tensor_0s_0s)
        m = re.search(r"declare void @cublasdx_zero[^(]+\([^)]*\)", ir_str)
        assert m and m.group(0).count("libmathdx_tensor_0s_0s") == 1

        # declare void @cublasdx_copy_f92c23388277eb6e(
        #     %struct.libmathdx_tensor_0s_0s,
        #     %struct.libmathdx_tensor_0s_0s,
        #     )
        assert re.search(
            r"declare void @cublasdx_copy_(?!wait)[^(]+\(%struct\.libmathdx_tensor_0s_0s, "
            r"%struct\.libmathdx_tensor_0s_0s\)",
            ir_str,
        )

    # 2. Ensure everything was properly inlined:
    # TODO(numba-cuda-mlir): REMOVE once inspect_sass resolves
    # nvdisasm via cuda.pathfinder instead of bare $PATH.
    nvdisasm_path = pathfinder.find_nvidia_binary_utility("nvdisasm")
    if nvdisasm_path is not None:
        monkeypatch.setenv("PATH", f"{Path(nvdisasm_path).parent}{os.pathsep}{os.environ.get('PATH', '')}")
    _ensure_no_calls(_inspect_sass_str(specialization), tmp_path, f"linking_{compiler.name}")


@requires_pipeline()
@skip_pre_sm75_nvdisasm13
@pytest.mark.parametrize(
    "compiler",
    all_compiler_params(),
)
def test_ensure_proper_linking_pipeline(compiler, tmp_path):
    cuda = compiler.runtime
    m, n, k = 256, 256, 64
    tile_m, tile_n, tile_k = 128, 128, 32
    block_size = 128
    pipeline_depth = 2

    alpha, beta = 2.0, 3.0

    MM = Matmul(
        size=(tile_m, tile_n, tile_k),
        precision=(np.float16, np.float16, np.float32),
        data_type="real",
        arrangement=("row_major", "col_major", "row_major"),
        alignment=MAX_ALIGNMENT,
        execution="Block",
        block_size=block_size,
        with_pipeline=True,
        enable_input_streaming=True,
    )

    @cuda.jit(extensions=compiler.pipeline_extensions, launch_bounds=(MM.block_size, 1))
    def matmul_kernel(alpha, beta, c, device_pipeline: DevicePipeline):
        smem = cuda.shared.array(shape=(0,), dtype=np.byte, alignment=device_pipeline.buffer_alignment)

        blockIdx = cuda.blockIdx
        c_tile = c[blockIdx.x * tile_m : (blockIdx.x + 1) * tile_m, blockIdx.y * tile_n : (blockIdx.y + 1) * tile_n]
        gmem_c = make_tensor(c_tile, MM.get_layout_gmem_c(n))

        tile_pipeline = device_pipeline.get_tile(smem, blockIdx.x, blockIdx.y)

        accumulator = tile_pipeline.get_accumulator()
        tile_pipeline.execute(accumulator)
        accumulator.finish_accumulation()

        if accumulator.is_thread_active():
            d_frag = accumulator.make_partition_and_copy(gmem_c)
            axpby(alpha, accumulator.get_results(), beta, d_frag)
            accumulator.partition_and_copy(d_frag, gmem_c)

        tile_pipeline._del()

    a = random_real((m, k), MM.a_value_type, order="C")
    b = random_real((k, n), MM.b_value_type, order="F")
    c = random_real((m, n), MM.c_value_type, order="C")

    a_d = cuda.to_device(a)
    b_d = cuda.to_device(b)
    c_d = cuda.to_device(c)

    device_pipeline = MM.suggest_device_pipeline(pipeline_depth, a_d, b_d)

    specialization = matmul_kernel.specialize(alpha, beta, c_d, device_pipeline)

    if compiler == Compiler.numba_cuda:
        llvm_modules = specialization.inspect_llvm()
        assert len(llvm_modules) == 1

        ir_str = list(llvm_modules.values())[0]
        assert isinstance(ir_str, str) and ir_str.strip()

        # declare void @"cublasdx_init_pipeline_..."(
        #     %"struct.libmathdx_pipeline" %".1",
        #     %"struct.libmathdx_pipeline" %".2",
        #     i8* %".3",
        #     i32* %".4",
        #     i32* %".5"
        #     )
        m_creates = re.findall(r'declare void @"cublasdx_create[^"]+"\([^)]*\)', ir_str)
        assert [m for m in m_creates if m.count("libmathdx_pipeline") == 2 and "libmathdx_tensor" not in m]

        # Accumulator from tile_pipeline.get_accumulator():
        # declare void @"cublasdx_create_..."(
        #     %"struct.libmathdx_pipeline" %".1",
        #     %"struct.libmathdx_tensor_0s_0s" %".2"
        #     )
        assert [m for m in m_creates if m.count("libmathdx_pipeline") == 1 and m.count("libmathdx_tensor_0s_0s") == 1]

        # declare void @"cublasdx_tile_pipeline_execute_..."(
        #     %"struct.libmathdx_pipeline" %".1",
        #     %"struct.libmathdx_tensor_0s_0s" %".2"
        #     )
        m_exec = [
            m for m in re.findall(r'declare void @"cublasdx_execute[^"]+"\([^)]*\)', ir_str) if "libmathdx_pipeline" in m
        ][0]
        assert m_exec and m_exec.count("libmathdx_pipeline") == 1
        assert m_exec and m_exec.count("libmathdx_tensor_0s_0s") == 1
    else:
        llvm_modules = specialization.inspect_llvm()
        assert len(llvm_modules) == 1

        ir_str = list(llvm_modules.values())[0]
        assert isinstance(ir_str, str) and ir_str.strip()

        # declare void @cublasdx_init_pipeline_...(
        #     %struct.libmathdx_pipeline,
        #     %struct.libmathdx_pipeline,
        #     i8* / ptr,
        #     i8* / ptr,
        #     i8* / ptr
        #     )
        m_creates = re.findall(r"declare void @cublasdx_create[^(]+\([^)]*\)", ir_str)
        assert [m for m in m_creates if m.count("libmathdx_pipeline") == 2 and "libmathdx_tensor" not in m]

        # Accumulator from tile_pipeline.get_accumulator():
        # declare void @cublasdx_create_...(
        #     %struct.libmathdx_pipeline,
        #     %struct.libmathdx_tensor_0s_0s
        #     )
        assert [m for m in m_creates if m.count("libmathdx_pipeline") == 1 and m.count("libmathdx_tensor_0s_0s") == 1]

        # declare void @cublasdx_tile_pipeline_execute_...(
        #     %struct.libmathdx_pipeline,
        #     %struct.libmathdx_tensor_0s_0s
        #     )
        m_exec = [m for m in re.findall(r"declare void @cublasdx_execute[^(]+\([^)]*\)", ir_str) if "libmathdx_pipeline" in m][
            0
        ]
        assert m_exec and m_exec.count("libmathdx_pipeline") == 1
        assert m_exec and m_exec.count("libmathdx_tensor_0s_0s") == 1


@requires_pipeline()
@pytest.mark.parametrize(
    "compiler",
    all_compiler_params(),
)
@pytest.mark.parametrize("container", ["cupy", "torch", "numba"])
def test_device_pipeline_dlpack(compiler, container):
    cuda = compiler.runtime

    if container == "cupy":
        try:
            import cupy as cp

            asarray = cp.asarray
        except ImportError:
            pytest.skip("cupy is not installed")
    elif container == "torch":
        try:
            import torch

            def asarray(x):
                return torch.from_numpy(x).cuda()
        except ImportError:
            pytest.skip("torch is not installed")
    elif container == "numba":
        asarray = cuda.to_device

    m, n, k = 256, 256, 64
    tile_m, tile_n, tile_k = 128, 128, 32
    block_size = 128
    pipeline_depth = 2

    alpha, beta = 2.0, 3.0

    MM = Matmul(
        size=(tile_m, tile_n, tile_k),
        precision=(np.float16, np.float16, np.float32),
        data_type="real",
        arrangement=("row_major", "col_major", "row_major"),
        alignment=MAX_ALIGNMENT,
        execution="Block",
        block_size=block_size,
        with_pipeline=True,
        enable_input_streaming=True,
    )

    @cuda.jit(extensions=compiler.pipeline_extensions, launch_bounds=(MM.block_size, 1))
    def matmul_kernel(alpha, beta, c, device_pipeline: DevicePipeline):
        smem = cuda.shared.array(shape=(0,), dtype=np.byte, alignment=device_pipeline.buffer_alignment)

        blockIdx = cuda.blockIdx
        c_tile = c[blockIdx.x * tile_m : (blockIdx.x + 1) * tile_m, blockIdx.y * tile_n : (blockIdx.y + 1) * tile_n]
        gmem_c = make_tensor(c_tile, MM.get_layout_gmem_c(n))

        tile_pipeline = device_pipeline.get_tile(smem, blockIdx.x, blockIdx.y)

        accumulator = tile_pipeline.get_accumulator()
        tile_pipeline.execute(accumulator)
        accumulator.finish_accumulation()

        if accumulator.is_thread_active():
            d_frag = accumulator.make_partition_and_copy(gmem_c)
            axpby(alpha, accumulator.get_results(), beta, d_frag)
            accumulator.partition_and_copy(d_frag, gmem_c)

        tile_pipeline._del()

    a = asarray(random_real((m, k), MM.a_value_type, order="C"))
    b = asarray(random_real((k, n), MM.b_value_type, order="F"))
    c = asarray(random_real((m, n), MM.c_value_type, order="C"))

    # Test initialization with arrays (which use __dlpack__)
    device_pipeline = MM.suggest_device_pipeline(pipeline_depth, a, b)

    # Pass the pipeline to the Numba kernel
    matmul_kernel[((m + tile_m - 1) // tile_m, (n + tile_n - 1) // tile_n), block_size, 0, device_pipeline.buffer_size](
        alpha, beta, c, device_pipeline
    )
    cuda.synchronize()


@requires_pipeline()
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_pipeline_suggest_accumulator_negative(compiler):
    """Pipelined Matmul must source its accumulator from the tile pipeline."""
    cuda = compiler.runtime
    TypingError = compiler.typing_error

    MM = Matmul(
        size=(128, 128, 32),
        precision=(np.float16, np.float16, np.float32),
        data_type="real",
        arrangement=("row_major", "col_major", "row_major"),
        execution="Block",
        block_size=128,
        with_pipeline=True,
        enable_input_streaming=True,
    )

    with pytest.raises(TypingError, match=r"use tile_pipeline.get_accumulator\(\) instead"):

        @cuda.jit
        def kernel():
            MM.suggest_accumulator()

        kernel[1, MM.block_dim]()


@requires_pipeline()
@pytest.mark.parametrize(
    "compiler",
    all_compiler_params(),
)
def test_pipeline_accumulator_partitioner(compiler):
    """Partitioner queries on a pipelined accumulator are answered by the accumulator
    instance from tile_pipeline.get_accumulator(), not by the BLAS."""
    cuda = compiler.runtime
    m, n, k = 256, 256, 64
    tile_m, tile_n, tile_k = 128, 128, 32
    block_size = 128
    pipeline_depth = 2

    alpha, beta = 2.0, 3.0

    MM = Matmul(
        size=(tile_m, tile_n, tile_k),
        precision=(np.float16, np.float16, np.float32),
        data_type="real",
        arrangement=("row_major", "col_major", "row_major"),
        alignment=MAX_ALIGNMENT,
        execution="Block",
        block_size=block_size,
        with_pipeline=True,
        enable_input_streaming=True,
    )
    frag_size = MM.suggest_layout_rmem_c().size

    @cuda.jit(extensions=compiler.pipeline_extensions, launch_bounds=(MM.block_size, 1))
    def matmul_kernel(alpha, beta, c, device_pipeline: DevicePipeline):
        smem = cuda.shared.array(shape=(0,), dtype=np.byte, alignment=device_pipeline.buffer_alignment)

        blockIdx = cuda.blockIdx
        c_tile = c[blockIdx.x * tile_m : (blockIdx.x + 1) * tile_m, blockIdx.y * tile_n : (blockIdx.y + 1) * tile_n]

        tile_pipeline = device_pipeline.get_tile(smem, blockIdx.x, blockIdx.y)

        accumulator = tile_pipeline.get_accumulator()
        tile_pipeline.execute(accumulator)
        accumulator.finish_accumulation()

        # Manual epilogue through is_thread_active / is_predicated / is_index_in_bounds /
        # map_fragment_index instead of the partitioned copies.
        if accumulator.is_thread_active():
            results = accumulator.get_results()
            for i in range(frag_size):
                if not accumulator.is_predicated() or accumulator.is_index_in_bounds(i):
                    row, col = accumulator.map_fragment_index(i)
                    c_tile[row, col] = alpha * results[i] + beta * c_tile[row, col]

        tile_pipeline._del()

    a = random_real((m, k), MM.a_value_type, order="C")
    b = random_real((k, n), MM.b_value_type, order="F")
    c = random_real((m, n), MM.c_value_type, order="C")
    reference = alpha * (a.astype(np.float32) @ b.astype(np.float32)) + beta * c

    a_d, b_d, c_d = cuda.to_device(a), cuda.to_device(b), cuda.to_device(c)
    device_pipeline = MM.suggest_device_pipeline(pipeline_depth, a_d, b_d)

    matmul_kernel[(m // tile_m, n // tile_n), block_size, 0, device_pipeline.buffer_size](alpha, beta, c_d, device_pipeline)
    cuda.synchronize()

    np.testing.assert_allclose(c_d.copy_to_host(), reference, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_blas_type_does_not_trigger_transpose_mode_deprecation(compiler):
    """Building the Numba type for a Matmul must not read deprecated transpose_mode."""
    # Import lazily: each backend module requires its own compiler to be installed.
    if compiler == Compiler.numba_cuda:
        from nvmath.device.cublasdx_numba import BlasType
    else:
        from nvmath.device.cublasdx_numba_cuda_mlir import BlasType

    MM = Matmul(
        size=(24, 8, 48),
        precision=np.float32,
        data_type="real",
        arrangement=("col_major", "col_major", "col_major"),
        execution="Block",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        BlasType(MM)


# ==============================================
# Regressions
# ==============================================


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_execute_rejects_tensors_from_other_matmul(compiler):
    cuda = compiler.runtime
    kwargs = {"precision": np.float32, "data_type": "real", "arrangement": ("col_major",) * 3, "block_size": 32}
    MM = Matmul(size=(8, 8, 8), **kwargs)
    other = Matmul(size=(16, 8, 8), **kwargs)

    @cuda.jit
    def kernel(a, b, c):
        smem_a = make_tensor(cuda.shared.array(shape=(other.a_size,), dtype=np.float32), other.get_layout_smem_a())
        smem_b = make_tensor(cuda.shared.array(shape=(other.b_size,), dtype=np.float32), other.get_layout_smem_b())
        smem_c = make_tensor(cuda.shared.array(shape=(other.c_size,), dtype=np.float32), other.get_layout_smem_c())
        gmem_c = make_tensor(c, other.get_layout_gmem_c())

        copy(make_tensor(a, other.get_layout_gmem_a()), smem_a)
        copy(make_tensor(b, other.get_layout_gmem_b()), smem_b)
        copy(gmem_c, smem_c)
        copy_wait()

        MM.execute(1.0, smem_a, smem_b, 0.0, smem_c)
        cuda.syncthreads()

        copy(smem_c, gmem_c)
        copy_wait()

    a = random_real(other.a_dim, np.float32, order="F")
    b = random_real(other.b_dim, np.float32, order="F")
    c_d = cuda.to_device(np.zeros(other.c_dim, dtype=np.float32, order="F"))

    with pytest.raises(compiler.typing_error, match="same Matmul"):
        kernel[1, other.block_dim](cuda.to_device(a), cuda.to_device(b), c_d)
        np.testing.assert_allclose(c_d.copy_to_host(), a @ b, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_get_accumulator_partitioner_matches_layout(compiler):
    cuda = compiler.runtime
    MM = Matmul(
        size=(32, 32, 32),
        precision=(np.float16, np.float16, np.float32),
        data_type="real",
        arrangement=("row_major", "col_major", "col_major"),
        block_size=64,
    )
    frag_size = MM.get_layout_rmem_c().size

    @cuda.jit
    def kernel(c, out):
        accumulator = MM.get_accumulator()
        gmem_c = make_tensor(c, MM.get_layout_gmem_c())
        frag = accumulator.make_partition_and_copy(gmem_c)

        if accumulator.is_thread_active():
            for i in range(frag_size):
                if not accumulator.is_predicated() or accumulator.is_index_in_bounds(i):
                    row, col = accumulator.map_fragment_index(i)
                    out[row, col] = frag[i]

    c = np.arange(MM.c_size, dtype=np.float32).reshape(MM.c_dim, order="F")
    out_d = cuda.to_device(np.full(MM.c_dim, -1, dtype=np.float32, order="F"))

    kernel[1, MM.block_dim](cuda.to_device(c), out_d)

    np.testing.assert_array_equal(out_d.copy_to_host(), c)


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_execute_rejects_swapped_operands(compiler):
    cuda = compiler.runtime
    MM = Matmul(size=(8, 8, 8), precision=np.float32, data_type="real", arrangement=("col_major",) * 3, block_size=32)

    @cuda.jit
    def kernel(a, b, c):
        smem_a = make_tensor(cuda.shared.array(shape=(MM.a_size,), dtype=np.float32), MM.get_layout_smem_a())
        smem_b = make_tensor(cuda.shared.array(shape=(MM.b_size,), dtype=np.float32), MM.get_layout_smem_b())
        smem_c = make_tensor(cuda.shared.array(shape=(MM.c_size,), dtype=np.float32), MM.get_layout_smem_c())
        gmem_c = make_tensor(c, MM.get_layout_gmem_c())

        copy(make_tensor(a, MM.get_layout_gmem_a()), smem_a)
        copy(make_tensor(b, MM.get_layout_gmem_b()), smem_b)
        copy(gmem_c, smem_c)
        copy_wait()

        MM.execute(1.0, smem_b, smem_a, 0.0, smem_c)
        cuda.syncthreads()

        copy(smem_c, gmem_c)
        copy_wait()

    a = random_real(MM.a_dim, np.float32, order="F")
    b = random_real(MM.b_dim, np.float32, order="F")
    c_d = cuda.to_device(np.zeros(MM.c_dim, dtype=np.float32, order="F"))

    with pytest.raises(compiler.typing_error, match="A, B, C order"):
        kernel[1, MM.block_dim](cuda.to_device(a), cuda.to_device(b), c_d)
        np.testing.assert_allclose(c_d.copy_to_host(), a @ b, rtol=1e-4, atol=1e-4)
