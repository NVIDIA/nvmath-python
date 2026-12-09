# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from nvmath.device import FFT

from .helpers_cutedsl import skip_if_cutedsl_unsupported

skip_if_cutedsl_unsupported()

import cupy as cp  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass.cute.runtime import from_dlpack  # noqa: E402
from cutlass.memory import SmemAllocator  # noqa: E402

from .helpers import _TOLERANCE, random_complex, random_real  # noqa: E402
from .utils.seeding import seeder  # noqa: E402, F401

pytestmark = pytest.mark.usefixtures("seeder")

CUTE_TYPE = {np.float16: cutlass.Float16, np.float32: cutlass.Float32, np.float64: cutlass.Float64}
PRECISIONS = [np.float16, np.float32, np.float64]


def _batching(precision) -> int:
    """Number of FFTs computed together: cuFFTDx batches two FFTs in half precision."""
    return 2 if precision == np.float16 else 1


def _components(precision, is_complex: bool) -> int:
    """Number of real scalars per FFT element in the device layout."""
    return _batching(precision) * (2 if is_complex else 1)


def _pack(array: np.ndarray, precision, is_complex: bool) -> "cp.ndarray":
    """
    Upload ``(batch, n)`` FFT data in the cuFFTDx device layout, one row per group of
    batched FFTs. Each element is ``(re, im)`` in single and double precision, and
    ``(re0, re1, im0, im1)`` (complex) or ``(r0, r1)`` (real) in half precision.
    """
    batch, n = array.shape
    groups = array.reshape(batch // _batching(precision), _batching(precision), n)
    parts = [groups[:, j] for j in range(_batching(precision))]
    if is_complex:
        parts = [p.real for p in parts] + [p.imag for p in parts]
    packed = np.stack(parts, axis=-1).astype(precision)
    return cp.asarray(packed.reshape(packed.shape[0], -1))


def _unpack(array: "cp.ndarray", precision, is_complex: bool) -> np.ndarray:
    """Inverse of :func:`_pack`: return the ``(batch, n)`` FFT data."""
    batching = _batching(precision)
    host = cp.asnumpy(array).astype(np.float64)
    host = host.reshape(host.shape[0], -1, _components(precision, is_complex))
    values = host[..., :batching] + 1j * host[..., batching:] if is_complex else host
    # (groups, n, batching) -> (groups * batching, n)
    return np.moveaxis(values, -1, 1).reshape(-1, host.shape[1])


def _relative_error(test, ref) -> float:
    return np.linalg.norm(test - ref) / np.linalg.norm(ref)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize(
    "fft_type,direction,size",
    [
        ("c2c", "forward", 16),
        ("c2c", "inverse", 32),
        ("r2c", "forward", 16),
        ("c2r", "inverse", 16),
    ],
)
def test_thread(fft_type, direction, size, precision):
    fft = FFT(size=size, precision=precision, fft_type=fft_type, direction=direction, execution="Thread")
    batch = _batching(precision)
    element_type = CUTE_TYPE[precision]
    storage_elements = fft.storage_size * _components(precision, is_complex=True)
    complex_size = size // 2 + 1
    is_input_complex = fft_type != "r2c"
    is_output_complex = fft_type != "c2r"

    # Real values occupy consecutive slots of the storage; complex values are interleaved.
    input_size = complex_size if fft_type == "c2r" else size
    output_size = complex_size if fft_type == "r2c" else size
    input_elements = input_size * _components(precision, is_input_complex)
    output_elements = output_size * _components(precision, is_output_complex)

    @cute.kernel
    def kernel(inp: cute.Tensor, out: cute.Tensor):
        thread_data = cute.make_rmem_tensor((storage_elements,), element_type)
        for i in cutlass.range(input_elements, unroll_full=True):
            thread_data[i] = inp[0, i]
        fft.execute(thread_data)
        for i in cutlass.range(output_elements, unroll_full=True):
            out[0, i] = thread_data[i]

    @cute.jit
    def host(inp: cute.Tensor, out: cute.Tensor):
        kernel(inp, out).launch(grid=(1, 1, 1), block=(1, 1, 1))

    if fft_type == "c2c":
        input_h = random_complex((batch, size), precision)
        output_ref = np.fft.fft(input_h) if direction == "forward" else np.fft.ifft(input_h, norm="forward")
    elif fft_type == "r2c":
        input_h = random_real((batch, size), precision)
        output_ref = np.fft.rfft(input_h)
    else:
        output_ref = random_real((batch, size), precision)
        input_h = np.fft.rfft(output_ref, norm="forward")

    input_d = _pack(input_h, precision, is_input_complex)
    output_d = cp.zeros((1, output_elements), dtype=precision)
    host(from_dlpack(input_d), from_dlpack(output_d))
    cp.cuda.Device().synchronize()

    output_test = _unpack(output_d, precision, is_output_complex)
    assert _relative_error(output_test, output_ref) < _TOLERANCE[precision]


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("api_kind", ["thread", "smem"])
@pytest.mark.parametrize("size", [64, 128])
def test_block_c2c(size, api_kind, precision):
    batching = _batching(precision)
    ffts_per_block = 2 * batching
    num_batches = 3 * ffts_per_block

    fft = FFT(
        size=size,
        precision=precision,
        fft_type="c2c",
        direction="forward",
        execution="Block",
        ffts_per_block=ffts_per_block,
    )
    element_type = CUTE_TYPE[precision]
    elements_per_thread = fft.elements_per_thread
    stride = fft.stride
    # Real scalars per FFT element (a group of batched FFTs in half precision).
    comp = _components(precision, is_complex=True)
    storage_elements = comp * fft.storage_size
    block_dim = fft.block_dim
    # Each threadIdx.y handles one group of batched FFTs.
    groups_per_block = ffts_per_block // batching
    is_smem = api_kind == "smem"
    shared_memory_size = fft.shared_memory_size
    if is_smem:
        # The shared memory API keeps the whole batch of FFTs in shared memory.
        shared_memory_size = max(shared_memory_size, ffts_per_block * size * 2 * np.dtype(precision).itemsize)
    smem_elements = shared_memory_size // np.dtype(precision).itemsize

    @cute.kernel
    def kernel(inp: cute.Tensor, out: cute.Tensor):
        tx, ty, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        group = bx * groups_per_block + ty

        allocator = SmemAllocator()
        smem = allocator.allocate_tensor(element_type, cute.make_layout(smem_elements), byte_alignment=16)

        if cutlass.const_expr(is_smem):
            for i in cutlass.range_constexpr(elements_per_thread):
                idx = i * stride + tx
                if idx < size:
                    for c in cutlass.range_constexpr(comp):
                        smem[comp * (ty * size + idx) + c] = inp[group, comp * idx + c]
            cute.arch.sync_threads()
            fft.execute(smem)
            cute.arch.sync_threads()
            for i in cutlass.range_constexpr(elements_per_thread):
                idx = i * stride + tx
                if idx < size:
                    for c in cutlass.range_constexpr(comp):
                        out[group, comp * idx + c] = smem[comp * (ty * size + idx) + c]
        else:
            thread_data = cute.make_rmem_tensor((storage_elements,), element_type)
            for i in cutlass.range_constexpr(elements_per_thread):
                idx = i * stride + tx
                if idx < size:
                    for c in cutlass.range_constexpr(comp):
                        thread_data[comp * i + c] = inp[group, comp * idx + c]
            fft.execute(thread_data, smem)
            for i in cutlass.range_constexpr(elements_per_thread):
                idx = i * stride + tx
                if idx < size:
                    for c in cutlass.range_constexpr(comp):
                        out[group, comp * idx + c] = thread_data[comp * i + c]

    @cute.jit
    def host(inp: cute.Tensor, out: cute.Tensor):
        kernel(inp, out).launch(
            grid=(num_batches // ffts_per_block, 1, 1),
            block=(block_dim.x, block_dim.y, block_dim.z),
            smem=shared_memory_size,
        )

    input_h = random_complex((num_batches, size), precision)
    output_ref = np.fft.fft(input_h, axis=-1)
    input_d = _pack(input_h, precision, is_complex=True)
    output_d = cp.zeros_like(input_d)
    host(from_dlpack(input_d), from_dlpack(output_d))
    cp.cuda.Device().synchronize()

    output_test = _unpack(output_d, precision, is_complex=True)
    assert _relative_error(output_test, output_ref) < _TOLERANCE[precision]


def _trace(fft, body):
    """Compile a single-thread kernel that runs ``body(fft)``."""

    @cute.kernel
    def kernel():
        body(fft)

    @cute.jit
    def host():
        kernel().launch(grid=(1, 1, 1), block=(1, 1, 1))

    cute.compile(host)


def test_execute_outside_kernel():
    fft = FFT(size=16, precision=np.float32, fft_type="c2c", direction="forward", execution="Thread")
    with pytest.raises(RuntimeError, match="should not be called directly"):
        fft.execute(None)


def test_execute_in_host_code():
    fft = FFT(size=16, precision=np.float32, fft_type="c2c", direction="forward", execution="Thread")

    @cute.jit
    def host():
        fft.execute(cute.make_rmem_tensor((2 * fft.storage_size,), cutlass.Float32))

    with pytest.raises(RuntimeError, match="must be called from a @cute.kernel"):
        cute.compile(host)


def test_wrong_element_type():
    fft = FFT(size=16, precision=np.float32, fft_type="c2c", direction="forward", execution="Thread")

    def body(fft):
        fft.execute(cute.make_rmem_tensor((2 * fft.storage_size,), cutlass.Float64))

    with pytest.raises(TypeError, match="element type must be Float32"):
        _trace(fft, body)


def test_smem_with_thread_execution():
    fft = FFT(size=16, precision=np.float32, fft_type="c2c", direction="forward", execution="Thread")

    def body(fft):
        thread_data = cute.make_rmem_tensor((2 * fft.storage_size,), cutlass.Float32)
        fft.execute(thread_data, thread_data)

    with pytest.raises(ValueError, match="smem may be passed only for 'Block' execution"):
        _trace(fft, body)


def test_block_without_smem_requires_shared_memory():
    fft = FFT(size=64, precision=np.float32, fft_type="c2c", direction="forward", execution="Block")

    def body(fft):
        fft.execute(cute.make_rmem_tensor((2 * fft.storage_size,), cutlass.Float32))

    with pytest.raises(ValueError, match="must be a shared memory tensor"):
        _trace(fft, body)


def test_thread_data_too_small():
    fft = FFT(size=16, precision=np.float32, fft_type="c2c", direction="forward", execution="Thread")

    def body(fft):
        fft.execute(cute.make_rmem_tensor((2 * fft.storage_size - 1,), cutlass.Float32))

    with pytest.raises(ValueError, match=f"thread_data must hold at least {2 * fft.storage_size} elements"):
        _trace(fft, body)


def test_thread_data_not_contiguous():
    fft = FFT(size=16, precision=np.float32, fft_type="c2c", direction="forward", execution="Thread")

    def body(fft):
        layout = cute.make_layout((fft.storage_size, 2), stride=(1, 2 * fft.storage_size))
        fft.execute(cute.make_rmem_tensor(layout, cutlass.Float32))

    with pytest.raises(ValueError, match="thread_data must have a contiguous layout"):
        _trace(fft, body)


def test_smem_workspace_too_small():
    fft = FFT(size=64, precision=np.float32, fft_type="c2c", direction="forward", execution="Block")

    def body(fft):
        thread_data = cute.make_rmem_tensor((2 * fft.storage_size,), cutlass.Float32)
        smem = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout(4), byte_alignment=16)
        fft.execute(thread_data, smem)

    with pytest.raises(ValueError, match="smem must hold at least"):
        _trace(fft, body)
