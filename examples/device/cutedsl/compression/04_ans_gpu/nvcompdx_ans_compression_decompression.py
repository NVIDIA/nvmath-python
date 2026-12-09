# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# CuTe DSL example. Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/04_ans_gpu/ans_gpu_compression_decompression.cu
#
# This example demonstrates block-level ANS GPU compression and decompression into global
# memory. Every block of 4 warps processes one chunk.
#
# Usage: nvcompdx_ans_compression_decompression.py [-t {uint8|float16}] [-f <input file(s)>]
# Without input files, synthetic data is generated and all data types are run.
#

import argparse
import sys
from pathlib import Path

import cupy as cp
import cutlass
import cutlass.cute as cute
import numpy as np
from cutlass.memory import SmemAllocator

from nvmath.device import Compressor

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common_nvcompdx import (  # type: ignore[import-not-found]
    as_tensor,
    comp_tile_bytes,
    measure_ms,
    shmem_tile_bytes,
    tmp_tile_bytes,
)

WARP_SIZE = 32

# (De)compression parameters: 1 chunk per block of 4 warps.
WARPS_PER_CHUNK = 4
BLOCK_SIZE = WARPS_PER_CHUNK * WARP_SIZE
CHUNK_SIZE = 1 << 15


def synthetic_data(data_type, num_bytes: int) -> np.ndarray:
    """Normally distributed values: few distinct symbols are frequent, which suits ANS."""
    rng = np.random.default_rng(42)
    num_elements = num_bytes // np.dtype(data_type).itemsize
    if np.dtype(data_type).kind == "f":
        return rng.normal(0.0, 1.0, size=num_elements).astype(data_type)
    return np.clip(rng.normal(128.0, 8.0, size=num_elements), 0, 255).astype(data_type)


def make_compress(compressor: Compressor, comp_tile: int):
    """Build a launcher in which every block compresses one CHUNK_SIZE byte chunk."""
    tmp_tile = tmp_tile_bytes(compressor)

    @cute.kernel
    def comp_block_kernel(
        uncomp_chunks: cute.Tensor,
        uncomp_bytes: cutlass.Int64,
        comp_chunks: cute.Tensor,
        comp_chunk_sizes: cute.Tensor,
        tmp_chunks: cute.Tensor,
    ):
        chunk, _, _ = cute.arch.block_idx()
        shared_scratch_buffer = SmemAllocator().allocate_tensor(
            cutlass.Uint8, cute.make_layout(compressor.shmem_size_group), byte_alignment=compressor.shmem_alignment
        )
        # The entire block must call execute(...). The last chunk may be partial.
        compressor.execute(
            uncomp_chunks[None, chunk],
            comp_chunks[None, chunk],
            cutlass.min(CHUNK_SIZE, uncomp_bytes - chunk * CHUNK_SIZE),
            comp_chunk_sizes.iterator + chunk,
            shared_scratch_buffer,
            tmp_chunks[None, chunk],
        )

    @cute.jit
    def compress(uncompressed: cute.Tensor, compressed: cute.Tensor, comp_chunk_sizes: cute.Tensor, tmp: cute.Tensor):
        uncomp_chunks = cute.zipped_divide(uncompressed, (CHUNK_SIZE,))
        comp_block_kernel(
            uncomp_chunks,
            cute.size(uncompressed),
            cute.zipped_divide(compressed, (comp_tile,)),
            comp_chunk_sizes,
            cute.zipped_divide(tmp, (tmp_tile,)),
        ).launch(
            grid=(cute.size(uncomp_chunks, mode=[1]), 1, 1),
            block=(BLOCK_SIZE, 1, 1),
            smem=compressor.shmem_size_group,
        )

    return compress


def make_decompress(decompressor: Compressor, comp_tile: int):
    """
    Build a launcher in which every block decompresses one chunk. The chunks are
    decompressed back to back, so the output buffer holds the original data.
    """
    assert decompressor.tmp_size_group == 0, "ANS decompression needs no global scratch buffer"

    @cute.kernel
    def decomp_block_kernel(
        comp_chunks: cute.Tensor,
        comp_chunk_sizes: cute.Tensor,
        decomp_chunks: cute.Tensor,
        decomp_chunk_sizes: cute.Tensor,
    ):
        chunk, _, _ = cute.arch.block_idx()
        shared_scratch_buffer = SmemAllocator().allocate_tensor(
            cutlass.Uint8, cute.make_layout(shmem_tile_bytes(decompressor)), byte_alignment=decompressor.shmem_alignment
        )
        # ANS requires no global scratch buffer for decompression, so tmp is None.
        decompressor.execute(
            comp_chunks[None, chunk],
            decomp_chunks[None, chunk],
            comp_chunk_sizes[chunk],
            decomp_chunk_sizes.iterator + chunk,
            shared_scratch_buffer,
            None,
        )

    @cute.jit
    def decompress(
        compressed: cute.Tensor,
        comp_chunk_sizes: cute.Tensor,
        decompressed: cute.Tensor,
        decomp_chunk_sizes: cute.Tensor,
    ):
        decomp_block_kernel(
            cute.zipped_divide(compressed, (comp_tile,)),
            comp_chunk_sizes,
            cute.zipped_divide(decompressed, (CHUNK_SIZE,)),
            decomp_chunk_sizes,
        ).launch(
            grid=(cute.size(comp_chunk_sizes), 1, 1),
            block=(BLOCK_SIZE, 1, 1),
            smem=shmem_tile_bytes(decompressor),
        )

    return decompress


def run(data: np.ndarray, data_type):
    total_bytes = data.nbytes
    print("----------")
    print(f"data type: {np.dtype(data_type).name}")
    print(f"uncompressed (B): {total_bytes}")

    # Configure the GPU compressor and decompressor. The block layout may be given with
    # block_warp (as here) or with block_dim.
    compressor = Compressor(
        algorithm="ans",
        data_type=data_type,
        direction="compress",
        execution="Block",
        block_warp=(WARPS_PER_CHUNK, True),
        max_uncomp_chunk_size=CHUNK_SIZE,
    )
    decompressor = Compressor(
        algorithm="ans",
        data_type=data_type,
        direction="decompress",
        execution="Block",
        block_warp=(WARPS_PER_CHUNK, True),
        max_uncomp_chunk_size=CHUNK_SIZE,
    )
    comp_tile = comp_tile_bytes(compressor, decompressor)

    # Build up GPU data: the data is (de)compressed in CHUNK_SIZE byte chunks, a multiple
    # of the input and output alignments. The batch size is only needed to allocate the
    # buffers; the kernels take it from the tiled tensors.
    uncompressed = cp.asarray(data.view(np.uint8).ravel())
    batch_size = (total_bytes + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"chunks: {batch_size}")
    compressed = cp.empty(batch_size * comp_tile, dtype=cp.uint8)
    comp_sizes = cp.empty(batch_size, dtype=cp.uint64)
    tmp = cp.empty(batch_size * tmp_tile_bytes(compressor), dtype=cp.uint8)
    decompressed = cp.empty_like(uncompressed)
    decomp_sizes = cp.empty(batch_size, dtype=cp.uint64)

    # Compress on the GPU. The kernel is compiled once and launched several times.
    comp_args = [as_tensor(a) for a in (uncompressed, compressed, comp_sizes, tmp)]
    compress = cute.compile(make_compress(compressor, comp_tile), *comp_args)

    ms = measure_ms(lambda: compress(*comp_args))
    comp_bytes = int(comp_sizes.sum())
    print(f"comp_size: {comp_bytes}, compressed ratio: {total_bytes / comp_bytes:.2f}")
    print(f"compression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    # Decompress on the GPU.
    decomp_args = [as_tensor(a) for a in (compressed, comp_sizes, decompressed, decomp_sizes)]
    decompress = cute.compile(make_decompress(decompressor, comp_tile), *decomp_args)

    ms = measure_ms(lambda: decompress(*decomp_args))
    print(f"decompression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    # Validate the decompressed data bit for bit.
    if int(decomp_sizes.sum()) != total_bytes or not cp.array_equal(decompressed, uncompressed):
        raise RuntimeError("Failed to validate decompressed data")
    print("decompression validated :)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", dest="data_type", choices=["uint8", "float16"], help="data type")
    parser.add_argument("-f", dest="input_files", nargs="+", help="input file(s)")
    args = parser.parse_args()

    data_types = [args.data_type] if args.data_type else ["uint8", "float16"]
    for name in data_types:
        data_type = np.dtype(name).type
        if args.input_files:
            raw = b"".join(Path(f).read_bytes() for f in args.input_files)
            raw = raw[: len(raw) - len(raw) % np.dtype(data_type).itemsize]
            data = np.frombuffer(raw, dtype=data_type)
        else:
            data = synthetic_data(data_type, 32 * CHUNK_SIZE)
        run(data, data_type)


if __name__ == "__main__":
    main()
