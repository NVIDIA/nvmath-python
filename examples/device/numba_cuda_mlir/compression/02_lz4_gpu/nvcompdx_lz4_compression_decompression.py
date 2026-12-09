# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/02_lz4_gpu/lz4_gpu_compression_decompression.cu
#
# This example demonstrates warp-level LZ4 GPU compression and decompression into global
# memory. Every warp processes one chunk and every block holds several warps, so a single
# launch processes a whole batch of chunks.
#
# Usage:
#   nvcompdx_lz4_compression_decompression.py [-t {uint8|uint16|uint32}] [-f <file(s)>]
# Without input files, synthetic data is generated and all data types are run.
#

import argparse
import sys
from pathlib import Path

import numpy as np
from numba_cuda_mlir import cuda

from nvmath.device import Compressor

sys.path.append(str(Path(__file__).resolve().parents[1]))

from common_nvcompdx import BatchData, measure_ms, round_up, scratch_buffer  # type: ignore[import-not-found]

WARP_SIZE = 32

# (De)compression parameters: 1 warp per chunk, 4 chunks per block.
CHUNKS_PER_BLOCK = 4
BLOCK_SIZE = CHUNKS_PER_BLOCK * WARP_SIZE
CHUNK_SIZE = 1 << 16


def synthetic_data(data_type, num_bytes: int) -> np.ndarray:
    """Slowly varying values with repeated runs, as found in e.g. sensor data."""
    rng = np.random.default_rng(42)
    num_elements = num_bytes // np.dtype(data_type).itemsize
    steps = rng.integers(0, 3, size=num_elements)
    return (np.cumsum(steps) // 16).astype(data_type)


def run(data: np.ndarray, data_type):
    total_bytes = data.nbytes
    print("----------")
    print(f"data type: {np.dtype(data_type).name}")
    print(f"uncompressed (B): {total_bytes}")

    # Configure the GPU compressor and decompressor.
    compressor = Compressor(
        algorithm="lz4",
        data_type=data_type,
        direction="compress",
        execution="Warp",
        max_uncomp_chunk_size=CHUNK_SIZE,
    )
    decompressor = Compressor(
        algorithm="lz4",
        data_type=data_type,
        direction="decompress",
        execution="Warp",
        max_uncomp_chunk_size=CHUNK_SIZE,
    )

    # The shared memory scratch of every warp starts at an aligned offset.
    comp_shmem_stride = round_up(compressor.shmem_size_group, compressor.shmem_alignment)
    decomp_shmem_stride = round_up(decompressor.shmem_size_group, decompressor.shmem_alignment)

    @cuda.jit
    def comp_warp_kernel(uncomp_chunks, uncomp_chunk_sizes, comp_chunks, comp_chunk_sizes, tmp_buffer):
        global_chunk_id = (cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x) // WARP_SIZE
        local_chunk_id = cuda.threadIdx.x // WARP_SIZE
        if global_chunk_id >= uncomp_chunks.shape[0]:
            return

        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)

        # Each warp calls execute(...) on its own chunk.
        compressor.execute(
            uncomp_chunks[global_chunk_id],
            comp_chunks[global_chunk_id],
            uncomp_chunk_sizes[global_chunk_id],
            comp_chunk_sizes[global_chunk_id:],
            shared_scratch_buffer[local_chunk_id * comp_shmem_stride :],
            tmp_buffer[global_chunk_id],
        )

    @cuda.jit
    def decomp_warp_kernel(comp_chunks, comp_chunk_sizes, decomp_chunks, decomp_chunk_sizes, tmp_buffer):
        global_chunk_id = (cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x) // WARP_SIZE
        local_chunk_id = cuda.threadIdx.x // WARP_SIZE
        if global_chunk_id >= comp_chunks.shape[0]:
            return

        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)

        decompressor.execute(
            comp_chunks[global_chunk_id],
            decomp_chunks[global_chunk_id],
            comp_chunk_sizes[global_chunk_id],
            decomp_chunk_sizes[global_chunk_id:],
            shared_scratch_buffer[local_chunk_id * decomp_shmem_stride :],
            tmp_buffer[global_chunk_id],
        )

    # Build up GPU data.
    input_data = BatchData.from_data(data, CHUNK_SIZE, compressor.input_alignment)
    batch_size = input_data.batch_size
    block_count = (batch_size + CHUNKS_PER_BLOCK - 1) // CHUNKS_PER_BLOCK
    print(f"chunks: {batch_size}")

    # Compress on the GPU.
    comp_tmp = scratch_buffer(compressor.tmp_size_group, compressor.tmp_alignment, batch_size)
    compressed_data = BatchData.empty(
        compressor.max_comp_chunk_size,
        batch_size,
        max(compressor.output_alignment, decompressor.input_alignment),
    )

    def compress():
        comp_warp_kernel[block_count, BLOCK_SIZE, 0, comp_shmem_stride * CHUNKS_PER_BLOCK](
            input_data.chunks, input_data.sizes, compressed_data.chunks, compressed_data.sizes, comp_tmp
        )

    ms = measure_ms(compress)
    comp_bytes = compressed_data.total_bytes()
    print(f"comp_size: {comp_bytes}, compressed ratio: {total_bytes / comp_bytes:.2f}")
    print(f"compression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    # Decompress on the GPU.
    decomp_tmp = scratch_buffer(decompressor.tmp_size_group, decompressor.tmp_alignment, batch_size)
    decompressed_data = BatchData.empty(CHUNK_SIZE, batch_size, decompressor.output_alignment)

    def decompress():
        decomp_warp_kernel[block_count, BLOCK_SIZE, 0, decomp_shmem_stride * CHUNKS_PER_BLOCK](
            compressed_data.chunks, compressed_data.sizes, decompressed_data.chunks, decompressed_data.sizes, decomp_tmp
        )

    ms = measure_ms(decompress)
    print(f"decompression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    # Validate the decompressed data.
    restored = np.frombuffer(decompressed_data.to_bytes(), dtype=data.dtype)
    if not np.array_equal(restored, data.ravel()):
        raise RuntimeError("Failed to validate decompressed data")
    print("decompression validated :)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", dest="data_type", choices=["uint8", "uint16", "uint32"], help="data type")
    parser.add_argument("-f", dest="input_files", nargs="+", help="input file(s)")
    args = parser.parse_args()

    data_types = [args.data_type] if args.data_type else ["uint8", "uint16", "uint32"]
    for name in data_types:
        data_type = np.dtype(name).type
        if args.input_files:
            raw = b"".join(Path(f).read_bytes() for f in args.input_files)
            # Trim to a whole number of elements.
            raw = raw[: len(raw) - len(raw) % np.dtype(data_type).itemsize]
            data = np.frombuffer(raw, dtype=data_type)
            if data.size == 0:
                raise ValueError(f"The input holds no complete {np.dtype(data_type).name} element.")
        else:
            data = synthetic_data(data_type, 16 * CHUNK_SIZE + 1000)
        run(data, data_type)


if __name__ == "__main__":
    main()
