# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for nvCOMPDx device functions called from numba-cuda-mlir kernels.

The kernels follow the CUDALibrarySamples nvCOMPDx examples: the data is split into
chunks, each chunk is (de)compressed by one warp (``'Warp'`` execution) or one block
(``'Block'`` execution), and every chunk gets its own slice of the scratch buffers.
"""

import math

import numpy as np
import pytest

from nvmath.device import Compressor

from .helpers import NVCOMPDX_EXECUTIONS, NVCOMPDX_SUPPORTED_CONFIGS, has_nvcompdx_support
from .utils.common_axes import Compiler
from .utils.seeding import seeder  # noqa: F401

pytestmark = [
    pytest.mark.usefixtures("seeder"),
    pytest.mark.skipif(not has_nvcompdx_support(), reason="nvCOMPDx requires CUDA 13 and libmathdx >= 0.4.2"),
    pytest.mark.skipif(not Compiler.numba_cuda_mlir.is_available, reason="numba-cuda-mlir is not available"),
]

WARP_SIZE = 32
CHUNK_SIZE = 1 << 14


@pytest.fixture(scope="module")
def cuda():
    return Compiler.numba_cuda_mlir.runtime


def round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def sentinel(cuda, shape, dtype):
    """
    An output buffer filled with a sentinel (the largest value of ``dtype``), so that the
    checks cannot pass on stale or zero-initialized memory.
    """
    return cuda.to_device(np.full(shape, np.iinfo(dtype).max, dtype=dtype))


def make_data(data_type, num_elements: int) -> np.ndarray:
    """Compressible data: a small alphabet with runs, so both LZ4 and ANS shrink it."""
    if np.dtype(data_type).kind == "f":
        values = np.random.randint(-8, 8, size=num_elements).astype(data_type) / data_type(4)
    else:
        values = np.random.randint(0, 16, size=num_elements).astype(data_type)
    values[::7] = values[0]
    return values


def make_pair(algorithm, data_type, chunk_size=CHUNK_SIZE, **execution_kwargs):
    comp = Compressor(algorithm, data_type, "compress", max_uncomp_chunk_size=chunk_size, **execution_kwargs)
    decomp = Compressor(algorithm, data_type, "decompress", max_uncomp_chunk_size=chunk_size, **execution_kwargs)
    return comp, decomp


def group_size(compressor: Compressor) -> int:
    """Number of threads working on one chunk."""
    if compressor.execution == "Warp":
        return WARP_SIZE
    if compressor.block_dim is not None:
        return math.prod(compressor.block_dim)
    return compressor.block_warp[0] * WARP_SIZE


def split_into_chunks(cuda, data: np.ndarray, compressor: Compressor, chunk_size: int):
    """
    Return the device chunks (one row per chunk, padded to the input alignment) and the
    per-chunk sizes in bytes. The last chunk may be partial.
    """
    raw = data.view(np.uint8)
    num_chunks = (raw.size + chunk_size - 1) // chunk_size
    stride = round_up(chunk_size, compressor.input_alignment)
    chunks = np.zeros((num_chunks, stride), dtype=np.uint8)
    sizes = np.zeros(num_chunks, dtype=np.uint64)
    for i in range(num_chunks):
        part = raw[i * chunk_size : (i + 1) * chunk_size]
        chunks[i, : part.size] = part
        sizes[i] = part.size
    return cuda.to_device(chunks), sizes


def scratch(cuda, size: int, alignment: int, num_groups: int):
    """A global scratch buffer with one aligned row per group (at least one byte wide)."""
    return cuda.device_array((num_groups, max(round_up(size, alignment), 1)), dtype=np.uint8)


def build_warp_kernels(cuda, comp, decomp, chunks_per_block):
    """Warp execution: each warp processes one chunk, several chunks per block."""
    comp_shm_stride = round_up(comp.shmem_size_group, comp.shmem_alignment)
    decomp_shm_stride = round_up(decomp.shmem_size_group, decomp.shmem_alignment)

    @cuda.jit
    def comp_kernel(uncomp_chunks, uncomp_sizes, comp_chunks, comp_sizes, tmp):
        chunk = (cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x) // WARP_SIZE
        local = cuda.threadIdx.x // WARP_SIZE
        if chunk >= uncomp_chunks.shape[0]:
            return
        shmem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        comp.execute(
            uncomp_chunks[chunk],
            comp_chunks[chunk],
            uncomp_sizes[chunk],
            comp_sizes[chunk:],
            shmem[local * comp_shm_stride :],
            tmp[chunk],
        )

    @cuda.jit
    def decomp_kernel(comp_chunks, comp_sizes, decomp_chunks, decomp_sizes, tmp):
        chunk = (cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x) // WARP_SIZE
        local = cuda.threadIdx.x // WARP_SIZE
        if chunk >= comp_chunks.shape[0]:
            return
        shmem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        decomp.execute(
            comp_chunks[chunk],
            decomp_chunks[chunk],
            comp_sizes[chunk],
            decomp_sizes[chunk:],
            shmem[local * decomp_shm_stride :],
            tmp[chunk],
        )

    def launch(kernel, compressor, shm_stride, num_chunks, *args):
        blocks = (num_chunks + chunks_per_block - 1) // chunks_per_block
        kernel[blocks, chunks_per_block * WARP_SIZE, 0, shm_stride * chunks_per_block](*args)

    return (
        lambda num_chunks, *args: launch(comp_kernel, comp, comp_shm_stride, num_chunks, *args),
        lambda num_chunks, *args: launch(decomp_kernel, decomp, decomp_shm_stride, num_chunks, *args),
    )


def build_block_kernels(cuda, comp, decomp):
    """Block execution: each block processes one chunk."""

    @cuda.jit
    def comp_kernel(uncomp_chunks, uncomp_sizes, comp_chunks, comp_sizes, tmp):
        chunk = cuda.blockIdx.x
        shmem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        comp.execute(uncomp_chunks[chunk], comp_chunks[chunk], uncomp_sizes[chunk], comp_sizes[chunk:], shmem, tmp[chunk])

    @cuda.jit
    def decomp_kernel(comp_chunks, comp_sizes, decomp_chunks, decomp_sizes, tmp):
        chunk = cuda.blockIdx.x
        shmem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        decomp.execute(comp_chunks[chunk], decomp_chunks[chunk], comp_sizes[chunk], decomp_sizes[chunk:], shmem, tmp[chunk])

    block = comp.block_dim if comp.block_dim is not None else (group_size(comp), 1, 1)

    def launch(kernel, compressor, num_chunks, *args):
        kernel[num_chunks, block, 0, compressor.shmem_size_group](*args)

    return (
        lambda num_chunks, *args: launch(comp_kernel, comp, num_chunks, *args),
        lambda num_chunks, *args: launch(decomp_kernel, decomp, num_chunks, *args),
    )


def round_trip(cuda, comp, decomp, data, chunk_size=CHUNK_SIZE, chunks_per_block=4):
    if comp.execution == "Warp":
        run_comp, run_decomp = build_warp_kernels(cuda, comp, decomp, chunks_per_block)
    else:
        run_comp, run_decomp = build_block_kernels(cuda, comp, decomp)

    uncomp_chunks, uncomp_sizes = split_into_chunks(cuda, data, comp, chunk_size)
    num_chunks = uncomp_chunks.shape[0]

    # Compress
    comp_stride = round_up(comp.max_comp_chunk_size, max(comp.output_alignment, decomp.input_alignment))
    comp_chunks = sentinel(cuda, (num_chunks, comp_stride), np.uint8)
    comp_sizes = sentinel(cuda, num_chunks, np.uint64)
    comp_tmp = scratch(cuda, comp.tmp_size_group, comp.tmp_alignment, num_chunks)
    run_comp(num_chunks, uncomp_chunks, cuda.to_device(uncomp_sizes), comp_chunks, comp_sizes, comp_tmp)

    comp_sizes_host = comp_sizes.copy_to_host()
    assert np.all(comp_sizes_host > 0)
    assert np.all(comp_sizes_host <= comp.max_comp_chunk_size)

    # Decompress
    decomp_stride = round_up(chunk_size, decomp.output_alignment)
    decomp_chunks = sentinel(cuda, (num_chunks, decomp_stride), np.uint8)
    decomp_sizes = sentinel(cuda, num_chunks, np.uint64)
    decomp_tmp = scratch(cuda, decomp.tmp_size_group, decomp.tmp_alignment, num_chunks)
    run_decomp(num_chunks, comp_chunks, comp_sizes, decomp_chunks, decomp_sizes, decomp_tmp)

    decomp_sizes_host = decomp_sizes.copy_to_host()
    np.testing.assert_array_equal(decomp_sizes_host, uncomp_sizes)

    decomp_chunks_host = decomp_chunks.copy_to_host()
    restored = np.concatenate([decomp_chunks_host[i, : int(s)] for i, s in enumerate(decomp_sizes_host)])
    np.testing.assert_array_equal(restored.view(data.dtype), data)
    return comp_sizes_host


@pytest.mark.parametrize("algorithm, data_type", NVCOMPDX_SUPPORTED_CONFIGS)
@pytest.mark.parametrize("execution_kwargs", NVCOMPDX_EXECUTIONS)
def test_round_trip(cuda, algorithm, data_type, execution_kwargs):
    comp, decomp = make_pair(algorithm, data_type, **execution_kwargs)
    # 5.5 chunks: several groups per launch and a partial last chunk.
    num_elements = (11 * CHUNK_SIZE // 2) // np.dtype(data_type).itemsize
    data = make_data(data_type, num_elements)

    comp_sizes = round_trip(cuda, comp, decomp, data)

    # The data is compressible.
    assert comp_sizes.sum() < data.nbytes


@pytest.mark.parametrize("chunk_size", [256, 1 << 12, 1 << 16])
def test_round_trip_chunk_sizes(cuda, chunk_size):
    comp, decomp = make_pair("lz4", np.uint8, chunk_size=chunk_size, execution="Warp")
    data = make_data(np.uint8, 3 * chunk_size + 17)
    round_trip(cuda, comp, decomp, data, chunk_size=chunk_size, chunks_per_block=2)


def test_incompressible_data(cuda):
    comp, decomp = make_pair("lz4", np.uint8, execution="Warp")
    data = np.random.randint(0, 256, size=2 * CHUNK_SIZE, dtype=np.uint8)
    comp_sizes = round_trip(cuda, comp, decomp, data)
    # Incompressible chunks grow, but stay within the bound.
    assert np.all(comp_sizes >= CHUNK_SIZE)


def test_compress_and_decompress_in_one_kernel(cuda):
    """Two descriptors in one kernel link the universal fatbin only once."""
    comp, decomp = make_pair("lz4", np.uint8, execution="Warp")
    assert decomp.tmp_size_group == 0  # tmp is omitted and defaults to None
    shm_size = max(comp.shmem_size_group, decomp.shmem_size_group)

    @cuda.jit
    def kernel(uncomp, uncomp_size, comp_buf, comp_size, tmp, decomp_buf, decomp_size):
        shmem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        comp.execute(uncomp, comp_buf, uncomp_size, comp_size, shmem, tmp)
        cuda.syncwarp()
        decomp.execute(comp_buf, decomp_buf, comp_size[0], decomp_size, shmem)

    data = make_data(np.uint8, CHUNK_SIZE)
    comp_buf = sentinel(cuda, comp.max_comp_chunk_size, np.uint8)
    comp_size = sentinel(cuda, 1, np.uint64)
    tmp = cuda.device_array(comp.tmp_size_group, dtype=np.uint8)
    decomp_buf = sentinel(cuda, CHUNK_SIZE, np.uint8)
    decomp_size = sentinel(cuda, 1, np.uint64)

    kernel[1, WARP_SIZE, 0, shm_size](cuda.to_device(data), data.nbytes, comp_buf, comp_size, tmp, decomp_buf, decomp_size)

    assert 0 < comp_size.copy_to_host()[0] < data.nbytes
    assert decomp_size.copy_to_host()[0] == data.nbytes
    np.testing.assert_array_equal(decomp_buf.copy_to_host(), data)


def test_decompressed_size_query(cuda):
    """With output=None, decompression only reports the decompressed size."""
    comp, decomp = make_pair("lz4", np.uint16, execution="Warp")
    assert comp.shmem_size_group == 0  # None is passed as the shared scratch buffer
    assert decomp.tmp_size_group == 0  # None is passed as the global scratch buffer

    @cuda.jit
    def comp_kernel(uncomp, uncomp_size, comp_buf, comp_size, tmp):
        comp.execute(uncomp, comp_buf, uncomp_size, comp_size, None, tmp)

    @cuda.jit
    def query_kernel(comp_buf, comp_size, decomp_size):
        shmem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        decomp.execute(comp_buf, None, comp_size[0], decomp_size, shmem, None)

    data = make_data(np.uint16, 3000)
    comp_buf = sentinel(cuda, comp.max_comp_chunk_size, np.uint8)
    comp_size = sentinel(cuda, 1, np.uint64)
    tmp = cuda.device_array(comp.tmp_size_group, dtype=np.uint8)
    comp_kernel[1, WARP_SIZE](cuda.to_device(data), data.nbytes, comp_buf, comp_size, tmp)

    decomp_size = sentinel(cuda, 1, np.uint64)
    query_kernel[1, WARP_SIZE, 0, decomp.shmem_size_group](comp_buf, comp_size, decomp_size)
    assert decomp_size.copy_to_host()[0] == data.nbytes


def test_typed_buffers(cuda):
    """Buffers of any dtype are accepted; the sizes are always in bytes."""
    comp, decomp = make_pair("lz4", np.uint32, execution="Warp")
    assert comp.shmem_size_group == 0  # None is passed as the shared scratch buffer
    assert decomp.tmp_size_group == 0  # None is passed as the global scratch buffer

    @cuda.jit
    def kernel(uncomp, uncomp_size, comp_buf, comp_size, tmp, decomp_buf, decomp_size):
        shmem = cuda.shared.array(0, dtype=np.uint64, alignment=16)
        comp.execute(uncomp, comp_buf, uncomp_size, comp_size, None, tmp)
        cuda.syncwarp()
        decomp.execute(comp_buf, decomp_buf, comp_size[0], decomp_size, shmem, None)

    data = make_data(np.uint32, CHUNK_SIZE // 4)
    comp_buf = sentinel(cuda, comp.max_comp_chunk_size // 4 + 1, np.uint32)
    comp_size = sentinel(cuda, 1, np.uint64)
    tmp = cuda.device_array(comp.tmp_size_group // 8, dtype=np.uint64)
    decomp_buf = sentinel(cuda, data.shape, data.dtype)
    decomp_size = sentinel(cuda, 1, np.uint64)

    kernel[1, WARP_SIZE, 0, decomp.shmem_size_group](
        cuda.to_device(data), data.nbytes, comp_buf, comp_size, tmp, decomp_buf, decomp_size
    )

    assert decomp_size.copy_to_host()[0] == data.nbytes
    np.testing.assert_array_equal(decomp_buf.copy_to_host(), data)


def compress_chunks(cuda, comp, decomp, data, chunk_size):
    """Compress ``data`` with block execution. Return the device chunks and their sizes."""
    run_comp, _ = build_block_kernels(cuda, comp, decomp)
    uncomp_chunks, uncomp_sizes = split_into_chunks(cuda, data, comp, chunk_size)
    num_chunks = uncomp_chunks.shape[0]

    comp_stride = round_up(comp.max_comp_chunk_size, max(comp.output_alignment, decomp.input_alignment))
    comp_chunks = sentinel(cuda, (num_chunks, comp_stride), np.uint8)
    comp_sizes = sentinel(cuda, num_chunks, np.uint64)
    tmp = scratch(cuda, comp.tmp_size_group, comp.tmp_alignment, num_chunks)
    run_comp(num_chunks, uncomp_chunks, cuda.to_device(uncomp_sizes), comp_chunks, comp_sizes, tmp)
    return comp_chunks, comp_sizes


def test_fused_decompress_reduce(cuda):
    """
    Decompress into shared memory and reduce in the same kernel, following the
    ans_gpu_decompression_reduction sample. The decompressed chunk is placed in dynamic
    shared memory, right after the decompressor scratch buffer.
    """
    chunk_size = 1 << 12
    comp, decomp = make_pair("ans", np.uint8, chunk_size=chunk_size, execution="Block", block_warp=(4, True))
    assert decomp.tmp_size_group == 0  # None is passed as the global scratch buffer
    block_size = group_size(comp)
    output_offset = round_up(decomp.shmem_size_group, decomp.output_alignment)

    @cuda.jit
    def decomp_reduce_kernel(comp_chunks, comp_sizes, decomp_sizes, result):
        chunk = cuda.blockIdx.x
        smem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        output = smem[output_offset : output_offset + chunk_size]

        decomp.execute(comp_chunks[chunk], output, comp_sizes[chunk], decomp_sizes[chunk:], smem, None)
        cuda.syncthreads()

        thread_sum = 0
        for i in range(cuda.threadIdx.x, decomp_sizes[chunk], block_size):
            thread_sum += output[i]
        cuda.atomic.add(result, 0, thread_sum)

    data = make_data(np.uint8, 6 * chunk_size)
    comp_chunks, comp_sizes = compress_chunks(cuda, comp, decomp, data, chunk_size)
    num_chunks = comp_chunks.shape[0]

    result = cuda.to_device(np.zeros(1, dtype=np.int64))
    decomp_sizes = sentinel(cuda, num_chunks, np.uint64)
    decomp_reduce_kernel[num_chunks, block_size, 0, output_offset + chunk_size](comp_chunks, comp_sizes, decomp_sizes, result)
    assert np.all(decomp_sizes.copy_to_host() == chunk_size)
    assert result.copy_to_host()[0] == data.astype(np.int64).sum()


def test_ans_decompress_preserves_static_shared_memory(cuda):
    """
    The decompressor scratch buffer in dynamic shared memory must not overlap the static
    shared arrays of the same kernel.
    """
    chunk_size = 1 << 12
    comp, decomp = make_pair("ans", np.uint8, chunk_size=chunk_size, execution="Block", block_warp=(4, True))
    assert decomp.tmp_size_group == 0  # None is passed as the global scratch buffer
    block_size = group_size(comp)
    guard_size = 64

    @cuda.jit
    def kernel(comp_chunks, comp_sizes, decomp_chunks, decomp_sizes, guard_out):
        smem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        guard = cuda.shared.array(guard_size, dtype=np.int64, alignment=16)
        for i in range(cuda.threadIdx.x, guard_size, cuda.blockDim.x):
            guard[i] = i
        cuda.syncthreads()
        decomp.execute(comp_chunks[0], decomp_chunks[0], comp_sizes[0], decomp_sizes, smem, None)
        cuda.syncthreads()
        for i in range(cuda.threadIdx.x, guard_size, cuda.blockDim.x):
            guard_out[i] = guard[i]

    data = make_data(np.uint8, chunk_size)
    comp_chunks, comp_sizes = compress_chunks(cuda, comp, decomp, data, chunk_size)
    decomp_chunks = sentinel(cuda, (1, chunk_size), np.uint8)
    decomp_sizes = sentinel(cuda, 1, np.uint64)
    guard_out = sentinel(cuda, guard_size, np.int64)
    kernel[1, block_size, 0, decomp.shmem_size_group](comp_chunks, comp_sizes, decomp_chunks, decomp_sizes, guard_out)

    np.testing.assert_array_equal(decomp_chunks.copy_to_host()[0], data)
    np.testing.assert_array_equal(guard_out.copy_to_host(), np.arange(guard_size))


def test_traits_in_kernel(cuda):
    comp = Compressor("ans", np.uint8, "compress", "Block", block_warp=(2, False), max_uncomp_chunk_size=CHUNK_SIZE)

    @cuda.jit
    def kernel(out):
        out[0] = comp.shmem_size_group
        out[1] = comp.tmp_size_group
        out[2] = comp.max_comp_chunk_size
        out[3] = comp.shmem_alignment
        out[4] = comp.tmp_alignment
        out[5] = comp.input_alignment
        out[6] = comp.output_alignment
        out[7] = comp.max_uncomp_chunk_size

    out = sentinel(cuda, 8, np.int64)
    kernel[1, 1](out)
    expected = [
        comp.shmem_size_group,
        comp.tmp_size_group,
        comp.max_comp_chunk_size,
        comp.shmem_alignment,
        comp.tmp_alignment,
        comp.input_alignment,
        comp.output_alignment,
        comp.max_uncomp_chunk_size,
    ]
    np.testing.assert_array_equal(out.copy_to_host(), expected)


@pytest.mark.parametrize(
    "case, error, match",
    [
        ("output_size_dtype", TypeError, "output_size must be a uint64 array"),
        ("output_none_compress", TypeError, "output may be None only for decompression"),
        ("input_scalar", TypeError, "input must be an array"),
        ("input_size_array", TypeError, "input_size must be an integer"),
        ("input_size_bool", TypeError, "input_size must be an integer"),
        ("tmp_missing", ValueError, "tmp is required"),
        ("shmem_missing", ValueError, "shmem is required"),
    ],
)
def test_invalid_arguments(cuda, case, error, match):
    # LZ4 compression needs a global scratch buffer, LZ4 decompression a shared one.
    comp = Compressor("lz4", np.uint8, "compress", "Warp", max_uncomp_chunk_size=CHUNK_SIZE)
    decomp = Compressor("lz4", np.uint8, "decompress", "Warp", max_uncomp_chunk_size=CHUNK_SIZE)
    assert comp.tmp_size_group > 0 and decomp.shmem_size_group > 0

    if case == "output_size_dtype":

        @cuda.jit
        def kernel(buf, sizes32):
            comp.execute(buf, buf, 1, sizes32, None, buf)

        args = (cuda.device_array(16, np.uint8), cuda.device_array(1, np.uint32))
    elif case == "output_none_compress":

        @cuda.jit
        def kernel(buf, sizes):
            comp.execute(buf, None, 1, sizes, None, buf)

        args = (cuda.device_array(16, np.uint8), cuda.device_array(1, np.uint64))
    elif case == "input_scalar":

        @cuda.jit
        def kernel(buf, sizes):
            comp.execute(1, buf, 1, sizes, None, buf)

        args = (cuda.device_array(16, np.uint8), cuda.device_array(1, np.uint64))
    elif case == "input_size_array":

        @cuda.jit
        def kernel(buf, sizes):
            comp.execute(buf, buf, sizes, sizes, None, buf)

        args = (cuda.device_array(16, np.uint8), cuda.device_array(1, np.uint64))
    elif case == "input_size_bool":

        @cuda.jit
        def kernel(buf, sizes):
            comp.execute(buf, buf, True, sizes, None, buf)

        args = (cuda.device_array(16, np.uint8), cuda.device_array(1, np.uint64))
    elif case == "tmp_missing":

        @cuda.jit
        def kernel(buf, sizes):
            # Both scratch buffers default to None.
            comp.execute(buf, buf, 1, sizes)

        args = (cuda.device_array(16, np.uint8), cuda.device_array(1, np.uint64))
    else:

        @cuda.jit
        def kernel(buf, sizes):
            decomp.execute(buf, buf, 1, sizes, None, None)

        args = (cuda.device_array(16, np.uint8), cuda.device_array(1, np.uint64))

    # Exceptions raised while typing the overload propagate unchanged.
    with pytest.raises(error, match=match):
        kernel[1, WARP_SIZE](*args)
