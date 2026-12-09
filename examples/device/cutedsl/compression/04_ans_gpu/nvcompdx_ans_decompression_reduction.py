# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# CuTe DSL example. Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/04_ans_gpu/ans_gpu_decompression_reduction.cu
#
# This example demonstrates block-level ANS GPU compression, followed by a kernel that
# fuses ANS decompression with a sum reduction: every block decompresses one chunk into
# shared memory and reduces it, so the decompressed data never goes to global memory.
#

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
    round_up,
    tmp_tile_bytes,
)

WARP_SIZE = 32

# (De)compression parameters: 1 chunk per block of 4 warps.
WARPS_PER_CHUNK = 4
BLOCK_SIZE = WARPS_PER_CHUNK * WARP_SIZE
CHUNK_SIZE = 1 << 14

NUM_INTEGERS = 1 << 22


def main():
    # Generate the data: integers in [0, 255], stored as int32 (as in the C++ sample).
    rng = np.random.default_rng(20)
    data = rng.integers(0, 256, size=NUM_INTEGERS, dtype=np.int32)
    ground_truth = int(data.sum())
    total_bytes = data.nbytes

    print("----------")
    print(f"integers: {data.size}")
    print(f"uncompressed (B): {total_bytes}")

    # The int32 values are compressed as bytes.
    compressor = Compressor(
        algorithm="ans",
        data_type=np.uint8,
        direction="compress",
        execution="Block",
        block_warp=(WARPS_PER_CHUNK, True),
        max_uncomp_chunk_size=CHUNK_SIZE,
    )
    decompressor = Compressor(
        algorithm="ans",
        data_type=np.uint8,
        direction="decompress",
        execution="Block",
        block_warp=(WARPS_PER_CHUNK, True),
        max_uncomp_chunk_size=CHUNK_SIZE,
    )

    # The buffers are tiled into chunks with cute.zipped_divide: CHUNK_SIZE bytes for the
    # data (a multiple of the input and output alignments) and comp_tile bytes for the
    # compressed chunks.
    comp_tile = comp_tile_bytes(compressor, decompressor)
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
        compressor.execute(
            uncomp_chunks[None, chunk],
            comp_chunks[None, chunk],
            cutlass.min(CHUNK_SIZE, uncomp_bytes - chunk * CHUNK_SIZE),
            comp_chunk_sizes.iterator + chunk,
            shared_scratch_buffer,
            tmp_chunks[None, chunk],
        )

    # Shared memory layout of the fused kernel:
    #   [0, output_offset)                          decompressor scratch buffer
    #   [output_offset, output_offset + CHUNK_SIZE) decompressed chunk
    output_offset = round_up(decompressor.shmem_size_group, decompressor.output_alignment)
    decomp_shared_memory = output_offset + CHUNK_SIZE

    @cute.kernel
    def decomp_block_fused_kernel(
        comp_chunks: cute.Tensor,
        comp_chunk_sizes: cute.Tensor,
        decomp_chunk_sizes: cute.Tensor,
        reduction_result: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        chunk, _, _ = cute.arch.block_idx()
        # Both buffers come from the allocator, so that the output buffer keeps its Uint8
        # element type. (A tensor built from the shared memory iterator would read the
        # bytes as signed Int8.)
        allocator = SmemAllocator()
        shared_scratch_buffer = allocator.allocate_tensor(
            cutlass.Uint8, cute.make_layout(decompressor.shmem_size_group), byte_alignment=decompressor.shmem_alignment
        )
        shared_output_buffer = allocator.allocate_tensor(
            cutlass.Uint8, cute.make_layout(CHUNK_SIZE), byte_alignment=decompressor.output_alignment
        )

        # Perform ANS decompression within the block.
        decompressor.execute(
            comp_chunks[None, chunk],
            shared_output_buffer,
            comp_chunk_sizes[chunk],
            decomp_chunk_sizes.iterator + chunk,
            shared_scratch_buffer,
        )
        cute.arch.sync_threads()

        # Sum the decompressed int32 values: each thread reads whole little-endian integers.
        decomp_size = cutlass.Int32(decomp_chunk_sizes[chunk])
        thread_sum = cutlass.Int64(0)
        for i in cutlass.range(4 * tid, decomp_size, 4 * BLOCK_SIZE):
            thread_sum += (
                cutlass.Int64(shared_output_buffer[i])
                | (cutlass.Int64(shared_output_buffer[i + 1]) << 8)
                | (cutlass.Int64(shared_output_buffer[i + 2]) << 16)
                | (cutlass.Int64(shared_output_buffer[i + 3]) << 24)
            )
        cute.arch.atomic_add(reduction_result.iterator, thread_sum)

    # Every block (de)compresses one chunk; the number of chunks is the size of the second
    # mode of the tiled tensors.
    @cute.jit
    def launch_comp(uncompressed: cute.Tensor, compressed: cute.Tensor, comp_chunk_sizes: cute.Tensor, tmp: cute.Tensor):
        uncomp_chunks = cute.zipped_divide(uncompressed, (CHUNK_SIZE,))
        comp_block_kernel(
            uncomp_chunks,
            cute.size(uncompressed),
            cute.zipped_divide(compressed, (comp_tile,)),
            comp_chunk_sizes,
            cute.zipped_divide(tmp, (tmp_tile,)),
        ).launch(grid=(cute.size(uncomp_chunks, mode=[1]), 1, 1), block=(BLOCK_SIZE, 1, 1), smem=compressor.shmem_size_group)

    @cute.jit
    def launch_decomp(
        compressed: cute.Tensor, comp_chunk_sizes: cute.Tensor, decomp_chunk_sizes: cute.Tensor, reduction_result: cute.Tensor
    ):
        decomp_block_fused_kernel(
            cute.zipped_divide(compressed, (comp_tile,)), comp_chunk_sizes, decomp_chunk_sizes, reduction_result
        ).launch(grid=(cute.size(comp_chunk_sizes), 1, 1), block=(BLOCK_SIZE, 1, 1), smem=decomp_shared_memory)

    # Build up GPU data. The batch size is only needed to allocate the buffers.
    uncompressed = cp.asarray(data.view(np.uint8))
    batch_size = (total_bytes + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"chunks: {batch_size}")
    compressed = cp.empty(batch_size * comp_tile, dtype=cp.uint8)
    comp_sizes = cp.empty(batch_size, dtype=cp.uint64)
    tmp = cp.empty(batch_size * tmp_tile, dtype=cp.uint8)

    # Compress on the GPU.
    comp_args = [as_tensor(a) for a in (uncompressed, compressed, comp_sizes, tmp)]
    compress = cute.compile(launch_comp, *comp_args)

    ms = measure_ms(lambda: compress(*comp_args))
    comp_bytes = int(comp_sizes.sum())
    print(f"comp_size: {comp_bytes}, compressed ratio: {total_bytes / comp_bytes:.2f}")
    print(f"compression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    # Decompress and reduce on the GPU.
    reduction_result = cp.zeros(1, dtype=cp.int64)
    decomp_sizes = cp.empty(batch_size, dtype=cp.uint64)
    decomp_args = [as_tensor(a) for a in (compressed, comp_sizes, decomp_sizes, reduction_result)]
    decompress = cute.compile(launch_decomp, *decomp_args)

    def decompress_and_reduce():
        reduction_result.fill(0)
        decompress(*decomp_args)

    ms = measure_ms(decompress_and_reduce)

    # Validate the reduction result against the ground truth.
    result = int(reduction_result[0])
    if result != ground_truth:
        raise RuntimeError(f"Failed to validate decompressed data: {result} != {ground_truth}")
    print("decompression validated :)")
    print(f"decompression throughput with reduction (GB/s): {total_bytes / (1.0e6 * ms):.2f}")


if __name__ == "__main__":
    main()
