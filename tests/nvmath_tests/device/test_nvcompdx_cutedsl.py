# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for nvCOMPDx device functions called from CuTe DSL kernels.

The data is split into chunks, each chunk is (de)compressed by one warp (``'Warp'``
execution) or one block (``'Block'`` execution), and every chunk gets its own slice of the
scratch buffers.
"""

import math

import numpy as np
import pytest

from nvmath.device import Compressor

from .helpers import NVCOMPDX_EXECUTIONS, NVCOMPDX_SUPPORTED_CONFIGS, has_nvcompdx_support
from .helpers_cutedsl import skip_if_cutedsl_unsupported
from .utils.seeding import seeder  # noqa: F401

skip_if_cutedsl_unsupported()

import cupy as cp  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass.cute.runtime import from_dlpack  # noqa: E402
from cutlass.memory import SmemAllocator  # noqa: E402

pytestmark = [
    pytest.mark.skipif(not has_nvcompdx_support(), reason="nvCOMPDx requires CUDA 13 and libmathdx >= 0.4.2"),
    pytest.mark.usefixtures("seeder"),
]

WARP_SIZE = 32
CHUNK_SIZE = 1 << 14


def round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def as_tensor(array: "cp.ndarray") -> cute.Tensor:
    """Wrap a CuPy array as a CuTe tensor. CuPy allocations are 256-byte aligned."""
    return from_dlpack(array, assumed_align=16)


def synchronize() -> None:
    cp.cuda.Device().synchronize()


def sentinel(shape, dtype) -> "cp.ndarray":
    """
    An output buffer filled with a sentinel (the largest value of ``dtype``), so that the
    checks cannot pass on stale or zero-initialized memory.
    """
    return cp.full(shape, np.iinfo(dtype).max, dtype=dtype)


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


def split_into_chunks(data: np.ndarray, compressor: Compressor, chunk_size: int):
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
    return cp.asarray(chunks), sizes


def scratch(size: int, alignment: int, num_groups: int) -> "cp.ndarray":
    """A global scratch buffer with one aligned row per group (at least one byte wide)."""
    return cp.empty((num_groups, max(round_up(size, alignment), 1)), dtype=np.uint8)


def run_chunks(compressor, inp, in_sizes, out, out_sizes, tmp, chunks_per_block=4):
    """
    (De)compress every row of ``inp`` into the matching row of ``out``. ``in_sizes`` and
    ``out_sizes`` are ``uint64`` arrays with one entry per chunk, ``tmp`` has one scratch
    row per chunk. With ``'Warp'`` execution, each block processes ``chunks_per_block``
    chunks and the shared memory scratch buffer is split between its warps.
    """
    num_chunks = inp.shape[0]
    is_warp = compressor.execution == "Warp"
    groups_per_block = chunks_per_block if is_warp else 1
    shm_stride = round_up(compressor.shmem_size_group, compressor.shmem_alignment)
    smem_size = shm_stride * groups_per_block
    if is_warp:
        block = (WARP_SIZE * groups_per_block, 1, 1)
    elif compressor.block_dim is not None:
        block = tuple(compressor.block_dim)
    else:
        block = (group_size(compressor), 1, 1)

    @cute.kernel
    def kernel(inp_t: cute.Tensor, in_sizes_t: cute.Tensor, out_t: cute.Tensor, out_sizes_t: cute.Tensor, tmp_t: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        local = tidx // WARP_SIZE if cutlass.const_expr(is_warp) else 0
        chunk = bidx * groups_per_block + local

        shmem = None
        if cutlass.const_expr(smem_size > 0):
            smem = SmemAllocator().allocate_tensor(cutlass.Uint8, cute.make_layout(smem_size), byte_alignment=16)
            shmem = smem.iterator + local * shm_stride

        if chunk < num_chunks:
            compressor.execute(
                inp_t[chunk, None],
                out_t[chunk, None],
                in_sizes_t[chunk],
                out_sizes_t.iterator + chunk,
                shmem,
                tmp_t[chunk, None],
            )

    @cute.jit
    def host(inp_t: cute.Tensor, in_sizes_t: cute.Tensor, out_t: cute.Tensor, out_sizes_t: cute.Tensor, tmp_t: cute.Tensor):
        kernel(inp_t, in_sizes_t, out_t, out_sizes_t, tmp_t).launch(
            grid=((num_chunks + groups_per_block - 1) // groups_per_block, 1, 1), block=block, smem=smem_size
        )

    host(as_tensor(inp), as_tensor(in_sizes), as_tensor(out), as_tensor(out_sizes), as_tensor(tmp))
    synchronize()


def compress_chunks(comp, decomp, data, chunk_size=CHUNK_SIZE, chunks_per_block=4):
    """Compress ``data``. Return the device chunks, their sizes and the input sizes."""
    uncomp_chunks, uncomp_sizes = split_into_chunks(data, comp, chunk_size)
    num_chunks = uncomp_chunks.shape[0]

    comp_stride = round_up(comp.max_comp_chunk_size, max(comp.output_alignment, decomp.input_alignment))
    comp_chunks = sentinel((num_chunks, comp_stride), np.uint8)
    comp_sizes = sentinel((num_chunks,), np.uint64)
    tmp = scratch(comp.tmp_size_group, comp.tmp_alignment, num_chunks)
    run_chunks(comp, uncomp_chunks, cp.asarray(uncomp_sizes), comp_chunks, comp_sizes, tmp, chunks_per_block)
    return comp_chunks, comp_sizes, uncomp_sizes


def round_trip(comp, decomp, data, chunk_size=CHUNK_SIZE, chunks_per_block=4):
    comp_chunks, comp_sizes, uncomp_sizes = compress_chunks(comp, decomp, data, chunk_size, chunks_per_block)
    num_chunks = comp_chunks.shape[0]

    comp_sizes_host = cp.asnumpy(comp_sizes)
    assert np.all(comp_sizes_host > 0)
    assert np.all(comp_sizes_host <= comp.max_comp_chunk_size)

    decomp_stride = round_up(chunk_size, decomp.output_alignment)
    decomp_chunks = sentinel((num_chunks, decomp_stride), np.uint8)
    decomp_sizes = sentinel((num_chunks,), np.uint64)
    tmp = scratch(decomp.tmp_size_group, decomp.tmp_alignment, num_chunks)
    run_chunks(decomp, comp_chunks, comp_sizes, decomp_chunks, decomp_sizes, tmp, chunks_per_block)

    decomp_sizes_host = cp.asnumpy(decomp_sizes)
    np.testing.assert_array_equal(decomp_sizes_host, uncomp_sizes)

    decomp_chunks_host = cp.asnumpy(decomp_chunks)
    restored = np.concatenate([decomp_chunks_host[i, : int(s)] for i, s in enumerate(decomp_sizes_host)])
    np.testing.assert_array_equal(restored.view(data.dtype), data)
    return comp_sizes_host


@pytest.mark.parametrize("algorithm, data_type", NVCOMPDX_SUPPORTED_CONFIGS)
@pytest.mark.parametrize("execution_kwargs", NVCOMPDX_EXECUTIONS)
def test_round_trip(algorithm, data_type, execution_kwargs):
    comp, decomp = make_pair(algorithm, data_type, **execution_kwargs)
    # 5.5 chunks: several groups per launch and a partial last chunk.
    num_elements = (11 * CHUNK_SIZE // 2) // np.dtype(data_type).itemsize
    data = make_data(data_type, num_elements)

    comp_sizes = round_trip(comp, decomp, data)

    # The data is compressible.
    assert comp_sizes.sum() < data.nbytes


@pytest.mark.parametrize("chunk_size", [256, 1 << 12, 1 << 16])
def test_round_trip_chunk_sizes(chunk_size):
    comp, decomp = make_pair("lz4", np.uint8, chunk_size=chunk_size, execution="Warp")
    data = make_data(np.uint8, 3 * chunk_size + 17)
    round_trip(comp, decomp, data, chunk_size=chunk_size, chunks_per_block=2)


def test_incompressible_data():
    comp, decomp = make_pair("lz4", np.uint8, execution="Warp")
    data = np.random.randint(0, 256, size=2 * CHUNK_SIZE).astype(np.uint8)
    comp_sizes = round_trip(comp, decomp, data)
    # Incompressible chunks grow, but stay within the bound.
    assert np.all(comp_sizes >= CHUNK_SIZE)


def test_compress_and_decompress_in_one_kernel():
    """Two descriptors in one kernel link the universal fatbin only once."""
    comp, decomp = make_pair("lz4", np.uint8, execution="Warp")
    shm_size = max(comp.shmem_size_group, decomp.shmem_size_group, 1)
    data = make_data(np.uint8, CHUNK_SIZE)

    @cute.kernel
    def kernel(uncomp: cute.Tensor, comp_buf: cute.Tensor, comp_size: cute.Tensor, tmp: cute.Tensor, decomp_buf, decomp_size):
        shmem = SmemAllocator().allocate_tensor(cutlass.Uint8, cute.make_layout(shm_size), byte_alignment=16)
        comp.execute(uncomp, comp_buf, data.nbytes, comp_size, shmem, tmp)
        cute.arch.sync_warp()
        decomp.execute(comp_buf, decomp_buf, comp_size[0], decomp_size, shmem)

    @cute.jit
    def host(uncomp, comp_buf, comp_size, tmp, decomp_buf, decomp_size):
        kernel(uncomp, comp_buf, comp_size, tmp, decomp_buf, decomp_size).launch(
            grid=(1, 1, 1), block=(WARP_SIZE, 1, 1), smem=shm_size
        )

    comp_buf = sentinel((comp.max_comp_chunk_size,), np.uint8)
    comp_size = sentinel((1,), np.uint64)
    tmp = cp.empty((max(comp.tmp_size_group, 1),), dtype=np.uint8)
    decomp_buf = sentinel((CHUNK_SIZE,), np.uint8)
    decomp_size = sentinel((1,), np.uint64)
    host(*map(as_tensor, (cp.asarray(data), comp_buf, comp_size, tmp, decomp_buf, decomp_size)))
    synchronize()

    assert 0 < int(comp_size[0]) < data.nbytes
    assert int(decomp_size[0]) == data.nbytes
    np.testing.assert_array_equal(cp.asnumpy(decomp_buf), data)


def test_decompressed_size_query():
    """With output=None, decompression only reports the decompressed size."""
    comp, decomp = make_pair("lz4", np.uint16, execution="Warp")
    data = make_data(np.uint16, 3000)
    shm_size = max(decomp.shmem_size_group, 1)

    @cute.kernel
    def kernel(uncomp: cute.Tensor, comp_buf: cute.Tensor, comp_size: cute.Tensor, tmp: cute.Tensor, decomp_size):
        comp.execute(uncomp, comp_buf, data.nbytes, comp_size, None, tmp)
        cute.arch.sync_warp()
        shmem = SmemAllocator().allocate_tensor(cutlass.Uint8, cute.make_layout(shm_size), byte_alignment=16)
        decomp.execute(comp_buf, None, comp_size[0], decomp_size, shmem)

    @cute.jit
    def host(uncomp, comp_buf, comp_size, tmp, decomp_size):
        kernel(uncomp, comp_buf, comp_size, tmp, decomp_size).launch(grid=(1, 1, 1), block=(WARP_SIZE, 1, 1), smem=shm_size)

    comp_buf = sentinel((comp.max_comp_chunk_size,), np.uint8)
    comp_size = sentinel((1,), np.uint64)
    tmp = cp.empty((max(comp.tmp_size_group, 1),), dtype=np.uint8)
    decomp_size = sentinel((1,), np.uint64)
    host(*map(as_tensor, (cp.asarray(data), comp_buf, comp_size, tmp, decomp_size)))
    synchronize()

    assert int(decomp_size[0]) == data.nbytes


def test_typed_buffers():
    """Buffers of any element type are accepted; the sizes are always in bytes."""
    comp, decomp = make_pair("lz4", np.uint32, execution="Warp")
    data = make_data(np.uint32, CHUNK_SIZE // 4)
    comp_words = comp.max_comp_chunk_size // 4 + 1
    tmp_words = max(comp.tmp_size_group // 8, 1)
    shm_words = max(decomp.shmem_size_group // 8, 1)

    @cute.kernel
    def kernel(uncomp: cute.Tensor, comp_buf: cute.Tensor, comp_size: cute.Tensor, tmp: cute.Tensor, decomp_buf, decomp_size):
        shmem = SmemAllocator().allocate_tensor(cutlass.Uint64, cute.make_layout(shm_words), byte_alignment=16)
        comp.execute(uncomp, comp_buf, cutlass.Int32(data.nbytes), comp_size, None, tmp)
        cute.arch.sync_warp()
        decomp.execute(comp_buf, decomp_buf, comp_size[0], decomp_size, shmem)

    @cute.jit
    def host(uncomp, comp_buf, comp_size, tmp, decomp_buf, decomp_size):
        kernel(uncomp, comp_buf, comp_size, tmp, decomp_buf, decomp_size).launch(
            grid=(1, 1, 1), block=(WARP_SIZE, 1, 1), smem=8 * shm_words
        )

    comp_buf = sentinel((comp_words,), np.uint32)
    comp_size = sentinel((1,), np.uint64)
    tmp = cp.empty((tmp_words,), dtype=np.uint64)
    decomp_buf = sentinel(data.shape, np.uint32)
    decomp_size = sentinel((1,), np.uint64)
    host(*map(as_tensor, (cp.asarray(data), comp_buf, comp_size, tmp, decomp_buf, decomp_size)))
    synchronize()

    assert int(decomp_size[0]) == data.nbytes
    np.testing.assert_array_equal(cp.asnumpy(decomp_buf), data)


def test_fused_decompress_reduce():
    """
    Decompress into shared memory and reduce in the same kernel, following the
    ans_gpu_decompression_reduction sample. The decompressed chunk is placed in shared
    memory, after the decompressor scratch buffer and a guard buffer that must survive
    decompression.
    """
    chunk_size = 1 << 12
    guard_size = 64
    comp, decomp = make_pair("ans", np.uint8, chunk_size=chunk_size, execution="Block", block_warp=(4, True))
    block_size = group_size(comp)
    shm_size = max(decomp.shmem_size_group, 1)

    @cute.kernel
    def kernel(comp_chunks: cute.Tensor, comp_sizes: cute.Tensor, decomp_sizes: cute.Tensor, sums: cute.Tensor, guard_out):
        tidx, _, _ = cute.arch.thread_idx()
        chunk, _, _ = cute.arch.block_idx()
        allocator = SmemAllocator()
        shmem = allocator.allocate_tensor(cutlass.Uint8, cute.make_layout(shm_size), byte_alignment=16)
        guard = allocator.allocate_tensor(cutlass.Int64, cute.make_layout(guard_size), byte_alignment=16)
        output = allocator.allocate_tensor(
            cutlass.Uint8, cute.make_layout(chunk_size), byte_alignment=max(decomp.output_alignment, 16)
        )
        for i in cutlass.range(tidx, guard_size, block_size):
            guard[i] = cutlass.Int64(i)
        cute.arch.sync_threads()

        decomp.execute(comp_chunks[chunk, None], output, comp_sizes[chunk], decomp_sizes.iterator + chunk, shmem)
        cute.arch.sync_threads()

        thread_sum = cutlass.Int64(0)
        for i in cutlass.range(tidx, chunk_size, block_size):
            thread_sum += cutlass.Int64(output[i])
        sums[chunk, tidx] = thread_sum
        for i in cutlass.range(tidx, guard_size, block_size):
            guard_out[chunk, i] = guard[i]

    # Bytes >= 128 check that the decompressed bytes are read back unsigned.
    data = make_data(np.uint8, 6 * chunk_size) + np.uint8(128)
    comp_chunks, comp_sizes, _ = compress_chunks(comp, decomp, data, chunk_size)
    num_chunks = comp_chunks.shape[0]
    smem_bytes = round_up(shm_size, 16) + 8 * guard_size + round_up(chunk_size, 16) + max(decomp.output_alignment, 16)

    @cute.jit
    def host(comp_chunks_t, comp_sizes_t, decomp_sizes_t, sums_t, guard_out_t):
        kernel(comp_chunks_t, comp_sizes_t, decomp_sizes_t, sums_t, guard_out_t).launch(
            grid=(num_chunks, 1, 1), block=(block_size, 1, 1), smem=smem_bytes
        )

    decomp_sizes = sentinel((num_chunks,), np.uint64)
    sums = sentinel((num_chunks, block_size), np.int64)
    guard_out = sentinel((num_chunks, guard_size), np.int64)
    host(*map(as_tensor, (comp_chunks, comp_sizes, decomp_sizes, sums, guard_out)))
    synchronize()

    assert np.all(cp.asnumpy(decomp_sizes) == chunk_size)
    assert int(sums.sum()) == data.astype(np.int64).sum()
    np.testing.assert_array_equal(cp.asnumpy(guard_out), np.tile(np.arange(guard_size), (num_chunks, 1)))


def test_traits_in_kernel():
    """The traits are Python integers, usable directly in CuTe DSL kernels."""
    comp = Compressor("ans", np.uint8, "compress", "Block", block_warp=(2, False), max_uncomp_chunk_size=CHUNK_SIZE)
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

    @cute.kernel
    def kernel(out: cute.Tensor):
        out[0] = cutlass.Int64(comp.shmem_size_group)
        out[1] = cutlass.Int64(comp.tmp_size_group)
        out[2] = cutlass.Int64(comp.max_comp_chunk_size)
        out[3] = cutlass.Int64(comp.shmem_alignment)
        out[4] = cutlass.Int64(comp.tmp_alignment)
        out[5] = cutlass.Int64(comp.input_alignment)
        out[6] = cutlass.Int64(comp.output_alignment)
        out[7] = cutlass.Int64(comp.max_uncomp_chunk_size)

    @cute.jit
    def host(out_t: cute.Tensor):
        kernel(out_t).launch(grid=(1, 1, 1), block=(1, 1, 1))

    out = cp.zeros((len(expected),), dtype=np.int64)
    host(as_tensor(out))
    synchronize()
    np.testing.assert_array_equal(cp.asnumpy(out), expected)


#
# Errors
#


def test_execute_outside_kernel():
    comp = Compressor("lz4", np.uint8, "compress", "Warp", max_uncomp_chunk_size=CHUNK_SIZE)
    with pytest.raises(RuntimeError, match="should not be called directly"):
        comp.execute(None, None, 0, None, None, None)


def test_execute_in_host_code():
    comp = Compressor("lz4", np.uint8, "compress", "Warp", max_uncomp_chunk_size=CHUNK_SIZE)

    @cute.jit
    def host(buf: cute.Tensor, sizes: cute.Tensor):
        comp.execute(buf, buf, 1, sizes)

    with pytest.raises(RuntimeError, match="must be called from a @cute.kernel"):
        cute.compile(host, as_tensor(cp.empty((16,), dtype=np.uint8)), as_tensor(cp.empty((1,), dtype=np.uint64)))


@pytest.mark.parametrize(
    "case, error, match",
    [
        ("output_size_dtype", TypeError, "output_size must be a 64-bit integer"),
        ("output_none_compress", TypeError, "output may be None only for decompression"),
        ("input_scalar", TypeError, "input must be a cute.Tensor or a cute.Pointer"),
        ("input_size_tensor", TypeError, "input_size must be an integer"),
        ("input_size_bool", TypeError, "input_size must be an integer"),
        ("shmem_gmem", ValueError, "shmem must be in shared memory"),
        ("tmp_smem", ValueError, "tmp must be in global memory"),
        ("tmp_missing", ValueError, "tmp is required"),
        ("shmem_missing", ValueError, "shmem is required"),
        ("output_too_small", ValueError, "output must hold at least"),
        ("tmp_too_small", ValueError, "tmp must hold at least"),
        ("output_not_contiguous", ValueError, "output must have a contiguous layout"),
        ("input_too_small", ValueError, "input must hold at least"),
        ("decomp_output_too_small", ValueError, "output must hold at least"),
    ],
)
def test_invalid_arguments(case, error, match):
    # LZ4 compression needs a global scratch buffer, LZ4 decompression a shared one.
    comp = Compressor("lz4", np.uint8, "compress", "Warp", max_uncomp_chunk_size=CHUNK_SIZE)
    decomp = Compressor("lz4", np.uint8, "decompress", "Warp", max_uncomp_chunk_size=CHUNK_SIZE)
    assert comp.tmp_size_group > 0 and decomp.shmem_size_group > 0
    big_bytes = max(comp.max_comp_chunk_size, comp.tmp_size_group)

    @cute.kernel
    def kernel(buf: cute.Tensor, big: cute.Tensor, sizes: cute.Tensor, sizes32: cute.Tensor):
        smem = SmemAllocator().allocate_tensor(cutlass.Uint8, cute.make_layout(16), byte_alignment=16)
        if cutlass.const_expr(case == "output_size_dtype"):
            comp.execute(buf, big, 1, sizes32, None, big)
        elif cutlass.const_expr(case == "output_none_compress"):
            comp.execute(buf, None, 1, sizes, None, big)
        elif cutlass.const_expr(case == "input_scalar"):
            comp.execute(1, big, 1, sizes, None, big)
        elif cutlass.const_expr(case == "input_size_tensor"):
            comp.execute(buf, big, sizes, sizes, None, big)
        elif cutlass.const_expr(case == "input_size_bool"):
            comp.execute(buf, big, True, sizes, None, big)
        elif cutlass.const_expr(case == "shmem_gmem"):
            comp.execute(buf, big, 1, sizes, buf, big)
        elif cutlass.const_expr(case == "tmp_smem"):
            comp.execute(buf, big, 1, sizes, None, smem)
        elif cutlass.const_expr(case == "tmp_missing"):
            comp.execute(buf, big, 1, sizes, None, None)
        elif cutlass.const_expr(case == "shmem_missing"):
            decomp.execute(buf, big, 1, sizes, None, None)
        elif cutlass.const_expr(case == "output_too_small"):
            comp.execute(buf, buf, 1, sizes, None, big)
        elif cutlass.const_expr(case == "tmp_too_small"):
            comp.execute(buf, big, 1, sizes, None, buf)
        elif cutlass.const_expr(case == "input_too_small"):
            # A Python integer input_size is known while tracing.
            comp.execute(buf, big, 1024, sizes, None, big)
        elif cutlass.const_expr(case == "decomp_output_too_small"):
            # The decompressor was given max_uncomp_chunk_size = CHUNK_SIZE.
            decomp.execute(buf, buf, 1, sizes, smem, None)
        else:
            strided = cute.make_tensor(big.iterator, cute.make_layout(big_bytes // 2, stride=2))
            comp.execute(buf, strided, 1, sizes, None, big)

    @cute.jit
    def host(buf: cute.Tensor, big: cute.Tensor, sizes: cute.Tensor, sizes32: cute.Tensor):
        kernel(buf, big, sizes, sizes32).launch(grid=(1, 1, 1), block=(WARP_SIZE, 1, 1), smem=16)

    buffers = [(16, np.uint8), (big_bytes, np.uint8), (1, np.uint64), (1, np.uint32)]
    args = tuple(as_tensor(cp.empty(shape, dtype=dtype)) for shape, dtype in buffers)
    with pytest.raises(error, match=match):
        cute.compile(host, *args)
