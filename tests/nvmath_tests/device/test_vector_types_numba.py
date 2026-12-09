# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import inspect

import numpy as np
import pytest

from nvmath.device import (
    complex32,
    complex64,
    complex128,
    half2,
    half4,
    np_float16x2,
    np_float16x4,
)

from .utils.common_axes import Compiler, all_compiler_params


def _native_vec_for(compiler, dtype):
    if compiler == Compiler.numba_cuda:
        from nvmath.device import (
            float16x2,
            float16x2_type,
            float16x4,
            float16x4_type,
            float32x2,
            float32x2_type,
            float64x2,
            float64x2_type,
        )

        return {
            complex32: (float16x2, float16x2_type),
            complex64: (float32x2, float32x2_type),
            complex128: (float64x2, float64x2_type),
            half2: (float16x2, float16x2_type),
            half4: (float16x4, float16x4_type),
        }[dtype]
    if compiler == Compiler.numba_cuda_mlir:
        from numba_cuda_mlir.cuda.vector_types import float16x2, float16x4, float32x2, float64x2

        return {
            complex32: (float16x2, float16x2),
            complex64: (float32x2, float32x2),
            complex128: (float64x2, float64x2),
            half2: (float16x2, float16x2),
            half4: (float16x4, float16x4),
        }[dtype]
    raise ValueError(f"Unknown compiler: {compiler}")


@pytest.mark.parametrize("compiler", all_compiler_params())
@pytest.mark.parametrize(
    "dtype, real_np_dtype, four_args",
    [
        (complex32, np.float16, False),
        (complex64, np.float32, False),
        (complex128, np.float64, False),
        (half2, np.float16, False),
        (half4, np.float16, True),
    ],
)
def test_underlying_abstraction_storage_interop(compiler, dtype, real_np_dtype, four_args):
    cuda = compiler.runtime
    native_ctor, native_dtype = _native_vec_for(compiler, dtype)

    @cuda.jit
    def kernel(out_a, out_b):
        # Direction: native -> abstraction
        native_slot_a = cuda.local.array(shape=(1,), dtype=native_dtype)
        if four_args:
            native_slot_a[0] = dtype(1.0, 2.0, 3.0, 4.0)
        else:
            native_slot_a[0] = dtype(1.0, 2.0)
        abstraction_slot_a = cuda.local.array(shape=(1,), dtype=dtype)
        abstraction_slot_a[0] = native_slot_a[0]
        out_a.view(dtype)[0] = abstraction_slot_a[0]

        # Direction: abstraction -> native
        abstraction_slot_b = cuda.local.array(shape=(1,), dtype=dtype)
        if four_args:
            abstraction_slot_b[0] = native_ctor(5.0, 6.0, 7.0, 8.0)
        else:
            abstraction_slot_b[0] = native_ctor(5.0, 6.0)
        native_slot_b = cuda.local.array(shape=(1,), dtype=native_dtype)
        native_slot_b[0] = abstraction_slot_b[0]
        out_b.view(dtype)[0] = native_slot_b[0]

    out_a = np.zeros(1, dtype=dtype)
    out_b = np.zeros(1, dtype=dtype)
    kernel[1, 1](out_a, out_b)
    cuda.synchronize()

    if np.issubdtype(out_a.dtype, np.complexfloating):
        assert out_a[0] == 1.0 + 2.0j
        assert out_b[0] == 5.0 + 6.0j
    elif four_args:
        assert np.allclose(out_a.view(np.float16), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16))
        assert np.allclose(out_b.view(np.float16), np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float16))
    else:
        assert np.allclose(out_a.view(real_np_dtype), np.array([1.0, 2.0], dtype=real_np_dtype))
        assert np.allclose(out_b.view(real_np_dtype), np.array([5.0, 6.0], dtype=real_np_dtype))


@pytest.mark.parametrize("compiler", all_compiler_params())
@pytest.mark.parametrize(
    "dtype, expected_host_dtype",
    [
        (complex32, np_float16x2),
        (complex64, np.complex64),
        (complex128, np.complex128),
        (half2, np_float16x2),
        (half4, np_float16x4),
    ],
)
def test_numba_type(compiler, dtype, expected_host_dtype):
    cuda = compiler.runtime
    HOST_COMPLEX = inspect.isclass(expected_host_dtype) and issubclass(expected_host_dtype, np.complexfloating)
    FOUR_ARGS = expected_host_dtype == np_float16x4

    @cuda.jit
    def kernel(a):
        smem = cuda.shared.array(shape=(1,), dtype=dtype)
        if FOUR_ARGS:
            smem[0] = dtype(3.14, 2.71, -1.0, 1.0)
        else:
            smem[0] = dtype(3.14, 2.71)
        a.view(dtype)[0] = smem[0]

    a = np.zeros(1, dtype=dtype)
    assert a.dtype == expected_host_dtype

    kernel[1, 1](a)

    if HOST_COMPLEX:
        assert a[0] == 3.14 + 2.71j
    elif FOUR_ARGS:
        assert np.allclose(a.view(np.float16), np.array([3.14, 2.71, -1.0, 1.0], dtype=np.float16))
    else:
        assert np.allclose(a.view(np.float16), np.array([3.14, 2.71], dtype=np.float16))


@pytest.mark.parametrize("compiler", all_compiler_params())
@pytest.mark.parametrize(
    "complex_dtype, np_complex_ctor",
    [
        (complex64, np.complex64),
        (complex128, np.complex128),
    ],
)
def test_np_complex_cast_from_native_vector(compiler, complex_dtype, np_complex_ctor):
    cuda = compiler.runtime
    native_ctor, _ = _native_vec_for(compiler, complex_dtype)

    @cuda.jit
    def kernel(out):
        v = native_ctor(1.0, 2.0)
        out[0] = np_complex_ctor(v) / 4.0

    out = np.zeros(2, dtype=np_complex_ctor)
    kernel[1, 1](out)
    cuda.synchronize()
    assert out[0] == np_complex_ctor(0.25 + 0.5j)


@pytest.mark.parametrize("compiler", all_compiler_params())
@pytest.mark.parametrize(
    "complex_dtype, np_complex_ctor",
    [
        (complex64, np.complex64),
        (complex128, np.complex128),
    ],
)
def test_np_complex_cast(compiler, complex_dtype, np_complex_ctor):
    cuda = compiler.runtime

    @cuda.jit
    def kernel(in_arr, out_arr):
        tmp = cuda.local.array(shape=(1,), dtype=complex_dtype)
        tmp[0] = in_arr[0]
        tmp[0] = np_complex_ctor(tmp[0]) / 4.0
        out_arr[0] = tmp[0]

    in_arr = np.array([1.0 + 2.0j], dtype=np_complex_ctor)
    out_arr = np.zeros(1, dtype=np_complex_ctor)
    kernel[1, 1](in_arr, out_arr)
    cuda.synchronize()
    assert out_arr[0] == np_complex_ctor(0.25 + 0.5j)
