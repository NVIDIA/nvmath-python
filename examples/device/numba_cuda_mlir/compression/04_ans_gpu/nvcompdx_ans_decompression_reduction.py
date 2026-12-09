# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/04_ans_gpu/ans_gpu_decompression_reduction.cu
#
# This example demonstrates block-level ANS GPU compression, followed by a kernel that
# fuses ANS decompression with a sum reduction: every block decompresses one chunk into
# shared memory and reduces it, so the decompressed data never goes to global memory.
#

import sys
from pathlib import Path

import numpy as np
from numba_cuda_mlir import cuda

from nvmath.device import Compressor

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common_nvcompdx import BatchData, measure_ms, scratch_buffer  # type: ignore[import-not-found]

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

    @cuda.jit
    def comp_block_kernel(uncomp_chunks, uncomp_chunk_sizes, comp_chunks, comp_chunk_sizes, tmp_buffer):
        global_chunk_id = cuda.blockIdx.x
        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        compressor.execute(
            uncomp_chunks[global_chunk_id],
            comp_chunks[global_chunk_id],
            uncomp_chunk_sizes[global_chunk_id],
            comp_chunk_sizes[global_chunk_id:],
            shared_scratch_buffer,
            tmp_buffer[global_chunk_id],
        )

    output_alignment = decompressor.output_alignment

    @cuda.jit
    def decomp_block_fused_kernel(comp_chunks, comp_chunk_sizes, decomp_chunk_sizes, reduction_result):
        global_chunk_id = cuda.blockIdx.x
        # The decompressor scratch buffer lives in dynamic shared memory, and the
        # decompressed chunk in a static shared array.
        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        shared_output_buffer = cuda.shared.array(CHUNK_SIZE, dtype=np.uint8, alignment=output_alignment)

        # Perform ANS decompression within the block.
        decompressor.execute(
            comp_chunks[global_chunk_id],
            shared_output_buffer,
            comp_chunk_sizes[global_chunk_id],
            decomp_chunk_sizes[global_chunk_id:],
            shared_scratch_buffer,
            None,
        )
        cuda.syncthreads()

        # Sum the decompressed int32 values: each thread reads whole little-endian integers.
        thread_sum = 0
        for i in range(4 * cuda.threadIdx.x, decomp_chunk_sizes[global_chunk_id], 4 * BLOCK_SIZE):
            thread_sum += (
                np.int64(shared_output_buffer[i])
                | (np.int64(shared_output_buffer[i + 1]) << 8)
                | (np.int64(shared_output_buffer[i + 2]) << 16)
                | (np.int64(shared_output_buffer[i + 3]) << 24)
            )
        cuda.atomic.add(reduction_result, 0, thread_sum)

    # Compress on the GPU.
    input_data = BatchData.from_data(data, CHUNK_SIZE, compressor.input_alignment)
    batch_size = input_data.batch_size
    print(f"chunks: {batch_size}")

    tmp = scratch_buffer(compressor.tmp_size_group, compressor.tmp_alignment, batch_size)
    compressed_data = BatchData.empty(
        compressor.max_comp_chunk_size,
        batch_size,
        max(compressor.output_alignment, decompressor.input_alignment),
    )

    def compress():
        comp_block_kernel[batch_size, BLOCK_SIZE, 0, compressor.shmem_size_group](
            input_data.chunks, input_data.sizes, compressed_data.chunks, compressed_data.sizes, tmp
        )

    ms = measure_ms(compress)
    comp_bytes = compressed_data.total_bytes()
    print(f"comp_size: {comp_bytes}, compressed ratio: {total_bytes / comp_bytes:.2f}")
    print(f"compression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    # Decompress and reduce on the GPU.
    reduction_result = cuda.device_array(1, dtype=np.int64)
    decomp_sizes = cuda.device_array(batch_size, dtype=np.uint64)

    def decompress_and_reduce():
        reduction_result.copy_to_device(np.zeros(1, dtype=np.int64))
        decomp_block_fused_kernel[batch_size, BLOCK_SIZE, 0, decompressor.shmem_size_group](
            compressed_data.chunks, compressed_data.sizes, decomp_sizes, reduction_result
        )

    ms = measure_ms(decompress_and_reduce)

    # Validate the reduction result against the ground truth.
    result = int(reduction_result.copy_to_host()[0])
    if result != ground_truth:
        raise RuntimeError(f"Failed to validate decompressed data: {result} != {ground_truth}")
    print("decompression validated :)")
    print(f"decompression throughput with reduction (GB/s): {total_bytes / (1.0e6 * ms):.2f}")


if __name__ == "__main__":
    main()
