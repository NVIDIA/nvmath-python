# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/03_lz4_gpu_and_cpu/lz4_cpu_compression_gpu_decompression.cu
#
# This example demonstrates CPU LZ4 compression followed by warp-level GPU decompression
# into global memory with nvCOMPDx. The chunks are compressed with the ``lz4`` Python
# package if it is installed, otherwise with a pure Python LZ4 encoder (see lz4_cpu.py).
#
# Usage: nvcompdx_lz4_cpu_compression_gpu_decompression.py [-f <input file(s)>]
#

import argparse
import sys
from pathlib import Path

import numpy as np
from numba_cuda_mlir import cuda

from nvmath.device import Compressor

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parent))

import lz4_cpu  # type: ignore[import-not-found]
from common_nvcompdx import BatchData, measure_ms, round_up  # type: ignore[import-not-found]

WARP_SIZE = 32
CHUNKS_PER_BLOCK = 4
BLOCK_SIZE = CHUNKS_PER_BLOCK * WARP_SIZE
CHUNK_SIZE = 1 << 16


def sample_data() -> bytes:
    rng = np.random.default_rng(11)
    words = [b"decompression", b"shared", b"memory", b"warp", b"LZ4", b"nvCOMPDx", b"numba", b"python"]
    return b" ".join(words[i] for i in rng.integers(0, len(words), size=60_000))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", dest="input_files", nargs="+", help="input file(s)")
    args = parser.parse_args()

    data = b"".join(Path(f).read_bytes() for f in args.input_files) if args.input_files else sample_data()
    if not data:
        raise ValueError("The input is empty. Select a non-empty input.")
    total_bytes = len(data)
    print("----------")
    print(f"uncompressed (B): {total_bytes}")

    # Compress every chunk on the CPU.
    print(f"CPU compression with the {lz4_cpu.implementation()} LZ4 implementation")
    uncomp_chunks = [data[i : i + CHUNK_SIZE] for i in range(0, total_bytes, CHUNK_SIZE)]
    comp_chunks = [lz4_cpu.compress(chunk) for chunk in uncomp_chunks]
    batch_size = len(comp_chunks)
    comp_bytes = sum(len(chunk) for chunk in comp_chunks)
    print(f"chunks: {batch_size}")
    print(f"comp_size: {comp_bytes}, compressed ratio: {total_bytes / comp_bytes:.2f}")

    decompressor = Compressor(
        algorithm="lz4",
        data_type=np.uint8,
        direction="decompress",
        execution="Warp",
        max_uncomp_chunk_size=CHUNK_SIZE,
    )
    shmem_stride = round_up(decompressor.shmem_size_group, decompressor.shmem_alignment)

    # LZ4 decompression kernel: 1 warp per chunk, several chunks per block.
    @cuda.jit
    def decomp_warp_kernel(comp_chunks, comp_chunk_sizes, decomp_chunks, decomp_chunk_sizes):
        global_chunk_id = (cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x) // WARP_SIZE
        local_chunk_id = cuda.threadIdx.x // WARP_SIZE
        if global_chunk_id >= comp_chunks.shape[0]:
            return
        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        # LZ4 decompression needs no global scratch buffer, so tmp is omitted (nullptr).
        decompressor.execute(
            comp_chunks[global_chunk_id],
            decomp_chunks[global_chunk_id],
            comp_chunk_sizes[global_chunk_id],
            decomp_chunk_sizes[global_chunk_id:],
            shared_scratch_buffer[local_chunk_id * shmem_stride :],
            None,
        )

    assert decompressor.tmp_size_group == 0

    compressed_data = BatchData.from_chunks(comp_chunks, lz4_cpu.compress_bound(CHUNK_SIZE), decompressor.input_alignment)
    decompressed_data = BatchData.empty(CHUNK_SIZE, batch_size, decompressor.output_alignment)
    block_count = (batch_size + CHUNKS_PER_BLOCK - 1) // CHUNKS_PER_BLOCK

    def decompress():
        decomp_warp_kernel[block_count, BLOCK_SIZE, 0, shmem_stride * CHUNKS_PER_BLOCK](
            compressed_data.chunks, compressed_data.sizes, decompressed_data.chunks, decompressed_data.sizes
        )

    ms = measure_ms(decompress)
    print(f"decompression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    if decompressed_data.to_bytes() != data:
        raise RuntimeError("Failed to validate decompressed data")
    print("decompression validated :)")


if __name__ == "__main__":
    main()
