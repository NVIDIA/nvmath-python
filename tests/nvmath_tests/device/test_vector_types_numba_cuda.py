# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# These tests exercise the numba-cuda-only vector type API of ``nvmath.device``, which is
# only exported when numba-cuda is installed. The module is not collected otherwise (see
# conftest.py). Tests that also cover numba-cuda-mlir live in test_vector_types_numba.py.

import numpy as np
import pytest
from numba import cuda, types

from nvmath.device import (
    complex32,
    complex64,
    complex128,
    float16x2,
    float16x2_type,
    float16x4,
    float16x4_type,
    float32x2,
    float32x2_type,
    float32x4,
    float32x4_type,
    float64x2,
    float64x2_type,
    float64x4,
    float64x4_type,
    half2,
    half4,
    np_float16x2,
    np_float16x4,
    uint32x4,
    uint32x4_type,
)


# Tests we can use the types to build arrays and read to/from global arrays
# built with Numba basic complex dtypes
@pytest.mark.parametrize(
    "numpy_type,numba_type,numba_fe_type",
    [
        (np.complex128, float64x2_type, float64x2),
        (np.complex128, float32x2_type, float32x2),
        (np.complex64, float64x2_type, float64x2),
        (np.complex64, float32x2_type, float32x2),
    ],
)
def test_complex_numpy_numba_interop(numpy_type, numba_type, numba_fe_type):
    print(f"Test for {numpy_type} <-> {numba_type}")

    @cuda.jit
    def f(input, output1, output2):
        lmem = cuda.local.array(shape=(4,), dtype=numba_type)
        smem = cuda.shared.array(shape=(4,), dtype=numba_type)

        for i in range(4):
            lmem[i] = input[i]
            smem[i] = lmem[i]
            output1[i] = smem[i]
            output2[i] = numba_fe_type(smem[i].x, smem[i].y)

    input = np.array([3.14 + 2.71j, -3.71 - 2.71j, 3.71 - 9.84j, -45.58 - 987j], dtype=numpy_type)
    output1 = np.zeros_like(input)
    output2 = np.zeros_like(input)

    f[1, 1](input, output1, output2)
    cuda.synchronize()

    assert np.allclose(input, output1)
    assert np.allclose(input, output2)


np_float32x2 = np.dtype([("x", np.float32), ("y", np.float32)], align=True)
np_float32x4 = np.dtype([("x", np.float32), ("y", np.float32), ("z", np.float32), ("w", np.float32)], align=True)
np_float64x2 = np.dtype([("x", np.float64), ("y", np.float64)], align=True)
np_float64x4 = np.dtype([("x", np.float64), ("y", np.float64), ("z", np.float64), ("w", np.float64)], align=True)
np_uint32x4 = np.dtype([("x", np.uint32), ("y", np.uint32), ("z", np.uint32), ("w", np.uint32)], align=True)

FLOAT64X2_INPUT = np.array(
    [(3.14, 2.71), (2.71, 42), (1.0, -100), (-1.0, 1.0)],
    dtype=np_float64x2,
)
FLOAT64X4_INPUT = np.array(
    [
        (3.14, 2.71, -0.1, 0.1),
        (2.71, 42, 3.0, 4.0),
        (1.0, -100, 1000, -10000),
        (-1.0, 1.0, 0, 0),
    ],
    dtype=np_float64x4,
)
UINT32X4_INPUT = np.array(
    [(0, 1, 2, 3), (4, 5, 6, 7), (2**32 - 1, 42, 100, 999), (1234, 5678, 9012, 3456)],
    dtype=np_uint32x4,
)


# Test we can build types from numpy dtypes
@pytest.mark.parametrize(
    "size,input,numba_type,numba_fe_type",
    [
        (2, FLOAT64X2_INPUT.astype(np_float16x2), float16x2_type, float16x2),
        (4, FLOAT64X4_INPUT.astype(np_float16x4), float16x4_type, float16x4),
        (2, FLOAT64X2_INPUT.astype(np_float32x2), float32x2_type, float32x2),
        (4, FLOAT64X4_INPUT.astype(np_float32x4), float32x4_type, float32x4),
        (2, FLOAT64X2_INPUT, float64x2_type, float64x2),
        (4, FLOAT64X4_INPUT, float64x4_type, float64x4),
        (4, UINT32X4_INPUT, uint32x4_type, uint32x4),
    ],
)
def test_dtypes_numpy_numba_interop(size, input, numba_type, numba_fe_type):
    print(f"Test for {input.dtype} <-> {numba_type}")

    @cuda.jit
    def f(input, output):
        for i in range(4):
            v = input[i]
            if size == 2:
                w = numba_fe_type(v.x, v.y)
                output[i].x = w.x
                output[i].y = w.y
            elif size == 4:
                w = numba_fe_type(v.x, v.y, v.z, v.w)
                output[i].x = w.x
                output[i].y = w.y
                output[i].z = w.z
                output[i].w = w.w

    output = np.zeros_like(input)

    f[1, 1](input, output)
    cuda.synchronize()

    assert np.array_equal(input, output)


@pytest.mark.parametrize(
    "numba_type,count,bitwidth,numba_basic_type",
    [
        (float16x2_type, 2, 2 * 16, types.float16),
        (float16x4_type, 4, 4 * 16, types.float16),
        (float32x2_type, 2, 2 * 32, types.float32),
        (float32x4_type, 4, 4 * 32, types.float32),
        (float64x2_type, 2, 2 * 64, types.float64),
        (float64x4_type, 4, 4 * 64, types.float64),
        (uint32x4_type, 4, 4 * 32, types.uint32),
    ],
)
def test_vector_types(numba_type, count, bitwidth, numba_basic_type):
    print(f"Test for {numba_type}")
    assert numba_type.bitwidth == bitwidth
    assert numba_type.count == count
    assert numba_type.dtype == numba_basic_type


def test_views():
    @cuda.jit
    def f(input, output):
        v0 = input.view(np.float16)
        v1 = cuda.local.array(shape=(4 * 7,), dtype=np.float16)
        v2 = v1.view(float16x2_type)
        v3 = v2.view(float16x4_type)
        v4 = output.view(float16x4_type)

        for j in range(7):
            for i in range(4):
                v1[4 * j + i] = v0[4 * j + i]

            for i in range(2):
                v2[2 * j + i] = float16x2(v1[4 * j + 2 * i], v1[4 * j + 2 * i + 1])

            v3[j] = float16x4(v2[2 * j].x, v2[2 * j].y, v2[2 * j + 1].x, v2[2 * j + 1].y)
            v4[j] = v3[j]

    input = np.linspace(0.0, 3.14, 4 * 7, dtype=np.float16)
    output = np.zeros_like(input)
    f[1, 1](input, output)
    cuda.synchronize()

    assert np.allclose(input, output)


def test_views_vector_load_store():
    input = np.linspace(0.0, 3.14, 4, dtype=np.float16)
    output = np.zeros_like(input)

    # Ensure that we get the right vectorized version with float16x4 types
    @cuda.jit
    def f_vectorized(input, output):
        input4 = input.view(float16x4_type)
        output4 = output.view(float16x4_type)
        output4[0] = input4[0]

    f_vectorized[1, 1](input, output)
    cuda.synchronize()
    assert np.allclose(input, output)

    ptx = [v for k, v in f_vectorized.inspect_asm().items()]
    assert len(ptx) == 1
    ptx = ptx[0]

    assert "ld.global.u64" in ptx or "ld.global.b64" in ptx
    assert "st.global.u64" in ptx or "st.global.b64" in ptx

    assert "ld.global.u16" not in ptx or "ld.global.b16" not in ptx
    assert "ld.global.u16" not in ptx or "st.global.b16" not in ptx

    # Ensure that we *don't* get the right vectorized version without
    @cuda.jit
    def f_non_vectorized(input, output):
        for i in range(4):
            output[i] = input[i]

    f_non_vectorized[1, 1](input, output)
    cuda.synchronize()
    assert np.allclose(input, output)

    ptx = [v for k, v in f_non_vectorized.inspect_asm().items()]
    assert len(ptx) == 1
    ptx = ptx[0]

    assert "ld.global.u64" not in ptx or "ld.global.b64" not in ptx
    assert "st.global.u64" not in ptx or "st.global.b64" not in ptx

    assert "ld.global.u16" in ptx or "ld.global.b16" in ptx
    assert "st.global.u16" in ptx or "st.global.b16" in ptx


@pytest.mark.parametrize(
    "dtype, expected_alignment",
    [
        (complex32, 4),
        (complex64, 8),
        (complex128, 16),
        (half2, 4),
        (half4, 8),
    ],
)
def test_numba_type_alignment(dtype, expected_alignment):
    @cuda.jit
    def copy(a, b):
        av = a.view(dtype)
        bv = b.view(dtype)
        bv[0] = av[0]

    a = np.zeros(1, dtype=dtype)
    b = np.zeros(1, dtype=dtype)

    copy[1, 1](a, b)

    ptx = [v for k, v in copy.inspect_asm().items()]
    assert len(ptx) == 1
    ptx = ptx[0]

    print(ptx)

    if expected_alignment < 16:
        expected_ld_st_inst = f"global.u{expected_alignment * 8}"
        expected_ld_st_inst_b = f"global.b{expected_alignment * 8}"
    else:
        expected_ld_st_inst = f"global.v2.u{expected_alignment * 4}"
        expected_ld_st_inst_b = f"global.v2.b{expected_alignment * 4}"

    assert "ld." + expected_ld_st_inst in ptx or "ld." + expected_ld_st_inst_b in ptx
    assert "st." + expected_ld_st_inst in ptx or "st." + expected_ld_st_inst_b in ptx
