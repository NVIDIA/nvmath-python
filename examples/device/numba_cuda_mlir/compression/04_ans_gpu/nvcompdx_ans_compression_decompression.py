# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/04_ans_gpu/ans_gpu_compression_decompression.cu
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

import numpy as np
from numba_cuda_mlir import cuda

from nvmath.device import Compressor

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common_nvcompdx import BatchData, measure_ms, scratch_buffer  # type: ignore[import-not-found]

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

    @cuda.jit
    def comp_block_kernel(uncomp_chunks, uncomp_chunk_sizes, comp_chunks, comp_chunk_sizes, tmp_buffer):
        global_chunk_id = cuda.blockIdx.x
        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        # The entire block must call execute(...).
        compressor.execute(
            uncomp_chunks[global_chunk_id],
            comp_chunks[global_chunk_id],
            uncomp_chunk_sizes[global_chunk_id],
            comp_chunk_sizes[global_chunk_id:],
            shared_scratch_buffer,
            tmp_buffer[global_chunk_id],
        )

    @cuda.jit
    def decomp_block_kernel(comp_chunks, comp_chunk_sizes, decomp_chunks, decomp_chunk_sizes):
        global_chunk_id = cuda.blockIdx.x
        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        # ANS requires no global scratch buffer for decompression, so tmp is omitted.
        decompressor.execute(
            comp_chunks[global_chunk_id],
            decomp_chunks[global_chunk_id],
            comp_chunk_sizes[global_chunk_id],
            decomp_chunk_sizes[global_chunk_id:],
            shared_scratch_buffer,
            None,
        )

    assert decompressor.tmp_size_group == 0

    # Build up GPU data.
    input_data = BatchData.from_data(data, CHUNK_SIZE, compressor.input_alignment)
    batch_size = input_data.batch_size
    print(f"chunks: {batch_size}")

    # Compress on the GPU.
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

    # Decompress on the GPU.
    decompressed_data = BatchData.empty(CHUNK_SIZE, batch_size, decompressor.output_alignment)

    def decompress():
        decomp_block_kernel[batch_size, BLOCK_SIZE, 0, decompressor.shmem_size_group](
            compressed_data.chunks, compressed_data.sizes, decompressed_data.chunks, decompressed_data.sizes
        )

    ms = measure_ms(decompress)
    print(f"decompression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    # Validate the decompressed data bit for bit.
    restored = np.frombuffer(decompressed_data.to_bytes(), dtype=np.uint8)
    if not np.array_equal(restored, data.view(np.uint8).ravel()):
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
            if data.size == 0:
                raise ValueError(f"The input holds no complete {np.dtype(data_type).name} element.")
        else:
            data = synthetic_data(data_type, 32 * CHUNK_SIZE)
        run(data, data_type)


if __name__ == "__main__":
    main()
