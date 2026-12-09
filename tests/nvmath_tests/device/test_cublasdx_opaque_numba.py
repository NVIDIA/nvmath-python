# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from collections import namedtuple

import numpy as np
import pytest

from nvmath.device import Matmul, axpby, clear, copy, copy_fragment, copy_wait, make_fragment_like, make_tensor
from nvmath.device.cublasdx_backend import Precision
from nvmath.device.types import complex32, complex64, complex128

from .helpers import _TOLERANCE, random_complex, random_real
from .utils.common_axes import Compiler, all_compiler_params
from .utils.seeding import seeder  # noqa: F401

pytestmark = pytest.mark.usefixtures("seeder")

MMCase = namedtuple("MMCase", ["size", "data_type", "precision", "arrangement"])

_MM_CASES = [
    MMCase((24, 40, 16), "real", Precision(np.float16, np.float16, np.float32), ("col_major", "row_major", "row_major")),
    MMCase((5, 7, 3), "real", Precision(np.float64, np.float64, np.float64), ("row_major", "col_major", "row_major")),
    MMCase((16, 8, 24), "complex", Precision(np.float16, np.float16, np.float16), ("col_major", "col_major", "col_major")),
    MMCase((12, 20, 8), "complex", Precision(np.float32, np.float32, np.float64), ("col_major", "row_major", "col_major")),
    MMCase((2, 16, 32), "complex", Precision(np.float64, np.float64, np.float64), ("row_major", "row_major", "row_major")),
]

_MM_IDS = [f"{c.data_type}_{np.dtype(c.precision.a).name}_{'x'.join(map(str, c.size))}" for c in _MM_CASES]

_COMPLEX_OF = {np.float16: complex32, np.float32: complex64, np.float64: complex128}


def _make_mm(case: MMCase):
    return Matmul(
        size=case.size,
        precision=case.precision,
        data_type=case.data_type,
        arrangement=case.arrangement,
        execution="Block",
        block_size=64,
    )


def _value_np_dtype(case: MMCase, real_dtype):
    return _COMPLEX_OF[real_dtype] if case.data_type == "complex" else real_dtype


def _gmem_view_dtype(compiler, case: MMCase, real_dtype):
    if case.data_type != "complex":
        return None
    if real_dtype == np.float16 or compiler == Compiler.numba_cuda:
        return _COMPLEX_OF[real_dtype]
    return None


def _gmem_tensor_factory(compiler, case: MMCase, real_dtype):
    cuda = compiler.runtime
    view_dtype = _gmem_view_dtype(compiler, case, real_dtype)

    if view_dtype is None:

        @cuda.jit(device=True, inline="always")
        def make_gmem_tensor(arr, layout):
            return make_tensor(arr, layout)
    else:

        @cuda.jit(device=True, inline="always")
        def make_gmem_tensor(arr, layout):
            return make_tensor(arr.view(view_dtype), layout)

    return make_gmem_tensor


def _is_c32(case: MMCase, real_dtype) -> bool:
    return case.data_type == "complex" and real_dtype == np.float16


def _run(cuda, case: MMCase, size, real_dtype, launch, *, scale=1.0, roundtrip=False, host_is_tensor=False):
    if host_is_tensor and _is_c32(case, real_dtype):
        src = random_real((2 * size,), np.float16)
    elif case.data_type == "complex":
        src = random_complex((size,), real_dtype)
    else:
        src = random_real((size,), real_dtype)

    src_d = cuda.to_device(src)
    if roundtrip:
        result_d = cuda.to_device(np.zeros_like(src))
        launch(src_d, result_d)
    else:
        result_d = src_d
        launch(src_d)
    cuda.synchronize()

    tol = _TOLERANCE[real_dtype]
    np.testing.assert_allclose(result_d.copy_to_host(), src * scale, rtol=tol, atol=tol)


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_get_set_rejected_outside_rmem(compiler):
    cuda = compiler.runtime
    TypingError = compiler.typing_error

    mm_case = _MM_CASES[0]
    MM = _make_mm(mm_case)
    size = MM.a_size
    np_dtype = _value_np_dtype(mm_case, mm_case.precision.a)

    with pytest.raises(TypingError):

        @cuda.jit
        def gmem_get_set(data):
            t = make_tensor(data, MM.get_layout_gmem_a())
            t[0] = t[0] * 2.0

        gmem_get_set[1, 1](cuda.to_device(np.zeros(size, np_dtype)))

    with pytest.raises(TypingError):

        @cuda.jit
        def smem_get_set(data):
            buf = cuda.shared.array(size, np_dtype)
            t = make_tensor(buf, MM.get_layout_smem_a())
            t[0] = t[0] * 2.0

        smem_get_set[1, 1](cuda.to_device(np.zeros(size, np_dtype)))


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_make_tensor_rmem_get_set(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    size, real_dtype = MM.c_size, mm_case.precision.c
    np_dtype = _value_np_dtype(mm_case, real_dtype)

    @cuda.jit
    def kernel(data):
        buf = cuda.local.array(size, np_dtype)

        for i in range(size):
            buf[i] = data[i]

        t = make_tensor(buf, MM.get_layout_rmem_c())

        for i in range(size):
            t[i] = t[i] * 2.0

        for i in range(size):
            data[i] = buf[i]

    _run(cuda, mm_case, size, real_dtype, lambda d: kernel[1, 1](d), scale=2.0)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_clear_rmem(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    real_dtype = mm_case.precision.c
    size = MM.get_layout_rmem_c().cosize
    np_dtype = _value_np_dtype(mm_case, real_dtype)

    @cuda.jit
    def kernel(data):
        buf = cuda.local.array(size, np_dtype)

        for i in range(size):
            buf[i] = data[i]

        t = make_tensor(buf, MM.get_layout_rmem_c())

        clear(t)

        for i in range(size):
            data[i] = buf[i]

    _run(cuda, mm_case, size, real_dtype, lambda d: kernel[1, 1](d), scale=0.0)


@pytest.mark.parametrize("compiler", all_compiler_params())
def test_copy_wait(compiler):
    cuda = compiler.runtime

    @cuda.jit
    def kernel(data):
        copy_wait()
        data[0] = 1.0

    data_d = cuda.to_device(np.zeros(1, np.float32))

    kernel[1, 1](data_d)
    cuda.synchronize()

    np.testing.assert_array_equal(data_d.copy_to_host(), np.ones(1, np.float32))


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_copy_gmem_smem_roundtrip(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    size, real_dtype = MM.a_size, mm_case.precision.a
    np_dtype = _value_np_dtype(mm_case, real_dtype)
    make_gmem_tensor = _gmem_tensor_factory(compiler, mm_case, real_dtype)

    @cuda.jit
    def kernel(src, dst):
        smem = cuda.shared.array(size, np_dtype)

        g_in = make_gmem_tensor(src, MM.get_layout_gmem_a())
        s = make_tensor(smem, MM.get_layout_smem_a())
        g_out = make_gmem_tensor(dst, MM.get_layout_gmem_a())

        copy(g_in, s)
        copy_wait()
        copy(s, g_out)
        copy_wait()

    _run(cuda, mm_case, size, real_dtype, lambda s, d: kernel[1, MM.block_dim](s, d), roundtrip=True, host_is_tensor=True)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_copy_fragment_gmem_rmem_roundtrip(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    size, real_dtype = MM.c_size, mm_case.precision.c
    cosize = MM.get_layout_rmem_c().cosize
    np_dtype = _value_np_dtype(mm_case, real_dtype)
    make_gmem_tensor = _gmem_tensor_factory(compiler, mm_case, real_dtype)

    @cuda.jit
    def kernel(src, dst):
        rbuf = cuda.local.array(cosize, np_dtype)

        g_in = make_gmem_tensor(src, MM.get_layout_gmem_c())
        r = make_tensor(rbuf, MM.get_layout_rmem_c())
        g_out = make_gmem_tensor(dst, MM.get_layout_gmem_c())

        copy_fragment(g_in, r)
        copy_fragment(r, g_out)

    _run(cuda, mm_case, size, real_dtype, lambda s, d: kernel[1, MM.block_dim](s, d), roundtrip=True, host_is_tensor=True)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_axpby_rmem(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    real_dtype = mm_case.precision.c
    size = MM.get_layout_rmem_c().cosize
    np_dtype = _value_np_dtype(mm_case, real_dtype)
    a, b = 2.0, 3.0

    if mm_case.data_type == "complex":
        a, b = a + 0j, b + 0j

    # TODO(numba-cuda-mlir): pass a/b as kernel args,
    # captured complex constants fail to lower in casts.
    @cuda.jit
    def kernel(a, xd, b, yd):
        xbuf = cuda.local.array(size, np_dtype)
        ybuf = cuda.local.array(size, np_dtype)

        for i in range(size):
            xbuf[i] = xd[i]
            ybuf[i] = yd[i]

        x = make_tensor(xbuf, MM.get_layout_rmem_c())
        y = make_tensor(ybuf, MM.get_layout_rmem_c())

        axpby(a, x, b, y)

        for i in range(size):
            yd[i] = ybuf[i]

    generate = random_complex if mm_case.data_type == "complex" else random_real
    x = generate((size,), real_dtype)
    y = generate((size,), real_dtype)

    x_d = cuda.to_device(x)
    y_d = cuda.to_device(y)

    kernel[1, 1](a, x_d, b, y_d)
    cuda.synchronize()

    tol = _TOLERANCE[real_dtype]
    np.testing.assert_allclose(y_d.copy_to_host(), a * x + b * y, rtol=tol, atol=tol)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_make_fragment_like_rmem(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    real_dtype = mm_case.precision.c
    cosize = MM.get_layout_rmem_c().cosize
    np_dtype = _value_np_dtype(mm_case, real_dtype)

    @cuda.jit
    def kernel(data):
        buf = cuda.local.array(cosize, np_dtype)

        for i in range(cosize):
            buf[i] = data[i]

        t = make_tensor(buf, MM.get_layout_rmem_c())
        frag = make_fragment_like(t, np_dtype)

        for i in range(cosize):
            frag[i] = t[i] * 2.0

        for i in range(cosize):
            data[i] = frag[i]

    _run(cuda, mm_case, cosize, real_dtype, lambda d: kernel[1, 1](d), scale=2.0)


# ==============================================
# Accumulator tests
# ==============================================

_ORDER = {"col_major": "F", "row_major": "C"}


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_suggest_accumulator_clear(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    real_dtype = mm_case.precision.c
    size = MM.c_size
    make_gmem_tensor = _gmem_tensor_factory(compiler, mm_case, real_dtype)

    @cuda.jit
    def kernel(data):
        gmem_c = make_gmem_tensor(data, MM.get_layout_gmem_c())
        acc = MM.suggest_accumulator()
        acc.clear()
        copy_fragment(acc.get_results(), gmem_c)

    _run(cuda, mm_case, size, real_dtype, lambda d: kernel[1, MM.block_dim](d), scale=0.0, host_is_tensor=True)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_get_accumulator_clear(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    real_dtype = mm_case.precision.c
    size = MM.c_size
    make_gmem_tensor = _gmem_tensor_factory(compiler, mm_case, real_dtype)

    @cuda.jit
    def kernel(data):
        gmem_c = make_gmem_tensor(data, MM.get_layout_gmem_c())
        acc = MM.get_accumulator()
        acc.clear()
        copy_fragment(acc.get_results(), gmem_c)

    _run(cuda, mm_case, size, real_dtype, lambda d: kernel[1, MM.block_dim](d), scale=0.0, host_is_tensor=True)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_partition_and_copy_roundtrip(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    real_dtype = mm_case.precision.c
    size = MM.c_size
    make_gmem_tensor = _gmem_tensor_factory(compiler, mm_case, real_dtype)

    @cuda.jit
    def kernel(src, dst):
        g_in = make_gmem_tensor(src, MM.get_layout_gmem_c())
        g_out = make_gmem_tensor(dst, MM.get_layout_gmem_c())
        acc = MM.suggest_accumulator()
        frag = acc.make_empty_fragment()
        acc.partition_and_copy(g_in, frag)
        acc.partition_and_copy(frag, g_out)

    _run(cuda, mm_case, size, real_dtype, lambda s, d: kernel[1, MM.block_dim](s, d), roundtrip=True, host_is_tensor=True)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_make_partition_and_copy_roundtrip(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    real_dtype = mm_case.precision.c
    size = MM.c_size
    make_gmem_tensor = _gmem_tensor_factory(compiler, mm_case, real_dtype)

    @cuda.jit
    def kernel(src, dst):
        g_in = make_gmem_tensor(src, MM.get_layout_gmem_c())
        g_out = make_gmem_tensor(dst, MM.get_layout_gmem_c())
        acc = MM.suggest_accumulator()
        frag = acc.make_partition_and_copy(g_in)
        acc.partition_and_copy(frag, g_out)

    _run(cuda, mm_case, size, real_dtype, lambda s, d: kernel[1, MM.block_dim](s, d), roundtrip=True, host_is_tensor=True)


def _c32_to_complex128(flat, dim, order):
    return (flat[0::2].astype(np.complex128) + 1j * flat[1::2].astype(np.complex128)).reshape(dim, order=order)


def _gemm_operand(case: MMCase, dim, real_dtype, order):
    if _is_c32(case, real_dtype):
        size = int(np.prod(dim))
        flat = random_real((2 * size,), np.float16)
        return flat, _c32_to_complex128(flat, dim, order)
    if case.data_type == "complex":
        ref = random_complex(dim, real_dtype, order=order)
        return ref, ref
    ref = random_real(dim, real_dtype, order=order)
    return ref, ref


def _decode_output(case: MMCase, host, dim, real_dtype, order):
    if _is_c32(case, real_dtype):
        return _c32_to_complex128(host, dim, order)
    return host


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_execute_accumulator(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    pa, pb, pc = mm_case.precision.a, mm_case.precision.b, mm_case.precision.c
    arr = mm_case.arrangement
    na, nb = _value_np_dtype(mm_case, pa), _value_np_dtype(mm_case, pb)
    make_a = _gmem_tensor_factory(compiler, mm_case, pa)
    make_b = _gmem_tensor_factory(compiler, mm_case, pb)
    make_c = _gmem_tensor_factory(compiler, mm_case, pc)

    @cuda.jit
    def kernel(a, b, c):
        smem_a_buf = cuda.shared.array(MM.a_size, dtype=na, alignment=16)
        smem_b_buf = cuda.shared.array(MM.b_size, dtype=nb, alignment=16)

        gmem_a = make_a(a, MM.get_layout_gmem_a())
        gmem_b = make_b(b, MM.get_layout_gmem_b())
        gmem_c = make_c(c, MM.get_layout_gmem_c())

        smem_a = make_tensor(smem_a_buf, MM.suggest_layout_smem_a())
        smem_b = make_tensor(smem_b_buf, MM.suggest_layout_smem_b())

        copy(gmem_a, smem_a, alignment=16)
        copy(gmem_b, smem_b, alignment=16)
        copy_wait()

        acc = MM.suggest_accumulator()
        MM.execute(smem_a, smem_b, acc)
        copy_fragment(acc.get_results(), gmem_c)

    a_buf, a_ref = _gemm_operand(mm_case, MM.a_dim, pa, _ORDER[arr[0]])
    b_buf, b_ref = _gemm_operand(mm_case, MM.b_dim, pb, _ORDER[arr[1]])
    c_buf, _ = _gemm_operand(mm_case, MM.c_dim, pc, _ORDER[arr[2]])
    out_buf = np.zeros_like(c_buf)

    a_d = cuda.to_device(a_buf)
    b_d = cuda.to_device(b_buf)
    out_d = cuda.to_device(out_buf)

    kernel[1, MM.block_dim](a_d, b_d, out_d)
    cuda.synchronize()

    hi = np.complex128 if mm_case.data_type == "complex" else np.float64
    result = _decode_output(mm_case, out_d.copy_to_host(), MM.c_dim, pc, _ORDER[arr[2]]).astype(hi)
    ref = a_ref.astype(hi) @ b_ref.astype(hi)

    rel = np.linalg.norm(result - ref) / np.linalg.norm(ref)
    assert rel < 1e-2


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_is_thread_active(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)

    @cuda.jit
    def kernel(data):
        acc = MM.suggest_accumulator()
        if cuda.threadIdx.x == 0:
            data[0] = 1.0 if acc.is_thread_active() else 0.0

    d = cuda.to_device(np.full(1, -1.0, np.float32))
    kernel[1, MM.block_dim](d)
    cuda.synchronize()
    assert d.copy_to_host()[0] in (0.0, 1.0)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_is_predicated(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)

    @cuda.jit
    def kernel(data):
        acc = MM.suggest_accumulator()
        if cuda.threadIdx.x == 0:
            data[0] = 1.0 if acc.is_predicated() else 0.0

    d = cuda.to_device(np.full(1, -1.0, np.float32))
    kernel[1, MM.block_dim](d)
    cuda.synchronize()
    assert d.copy_to_host()[0] in (0.0, 1.0)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_is_index_in_bounds(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)

    @cuda.jit
    def kernel(data):
        acc = MM.suggest_accumulator()
        if cuda.threadIdx.x == 0:
            data[0] = 1.0 if acc.is_index_in_bounds(0) else 0.0

    d = cuda.to_device(np.full(1, -1.0, np.float32))
    kernel[1, MM.block_dim](d)
    cuda.synchronize()
    assert d.copy_to_host()[0] in (0.0, 1.0)


@pytest.mark.parametrize("mm_case", _MM_CASES, ids=_MM_IDS)
@pytest.mark.parametrize("compiler", all_compiler_params())
def test_map_fragment_index(compiler, mm_case):
    cuda = compiler.runtime
    MM = _make_mm(mm_case)
    m, n, _ = mm_case.size

    @cuda.jit
    def kernel(data):
        acc = MM.suggest_accumulator()
        if cuda.threadIdx.x == 0:
            i, j = acc.map_fragment_index(0)
            data[0] = i
            data[1] = j

    d = cuda.to_device(np.full(2, -1, np.int32))
    kernel[1, MM.block_dim](d)
    cuda.synchronize()
    out = d.copy_to_host()
    assert 0 <= out[0] < m and 0 <= out[1] < n
