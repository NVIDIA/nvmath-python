# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/03_lz4_gpu_and_cpu/lz4_gpu_compression_cpu_decompression.cu
#
# This example demonstrates warp-level LZ4 GPU compression into global memory with
# nvCOMPDx, followed by CPU decompression. nvCOMPDx produces standard LZ4 blocks, so any
# LZ4 implementation can decompress them. The ``lz4`` Python package is used if it is
# installed, otherwise a pure Python LZ4 decoder (see lz4_cpu.py).
#
# Usage: nvcompdx_lz4_gpu_compression_cpu_decompression.py [-f <input file(s)>]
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
from common_nvcompdx import BatchData, measure_ms, round_up, scratch_buffer  # type: ignore[import-not-found]

WARP_SIZE = 32
CHUNKS_PER_BLOCK = 4
BLOCK_SIZE = CHUNKS_PER_BLOCK * WARP_SIZE
CHUNK_SIZE = 1 << 16


def sample_data() -> bytes:
    rng = np.random.default_rng(7)
    words = [b"compression", b"chunk", b"warp", b"block", b"GPU", b"LZ4", b"nvCOMPDx", b"kernel"]
    return b" ".join(words[i] for i in rng.integers(0, len(words), size=120_000))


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

    compressor = Compressor(
        algorithm="lz4",
        data_type=np.uint8,
        direction="compress",
        execution="Warp",
        max_uncomp_chunk_size=CHUNK_SIZE,
    )
    shmem_stride = round_up(compressor.shmem_size_group, compressor.shmem_alignment)

    # LZ4 compression kernel: 1 warp per chunk, several chunks per block.
    @cuda.jit
    def comp_warp_kernel(uncomp_chunks, uncomp_chunk_sizes, comp_chunks, comp_chunk_sizes, tmp_buffer):
        global_chunk_id = (cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x) // WARP_SIZE
        local_chunk_id = cuda.threadIdx.x // WARP_SIZE
        if global_chunk_id >= uncomp_chunks.shape[0]:
            return
        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        compressor.execute(
            uncomp_chunks[global_chunk_id],
            comp_chunks[global_chunk_id],
            uncomp_chunk_sizes[global_chunk_id],
            comp_chunk_sizes[global_chunk_id:],
            shared_scratch_buffer[local_chunk_id * shmem_stride :],
            tmp_buffer[global_chunk_id],
        )

    input_data = BatchData.from_data(np.frombuffer(data, dtype=np.uint8), CHUNK_SIZE, compressor.input_alignment)
    batch_size = input_data.batch_size
    print(f"chunks: {batch_size}")

    tmp = scratch_buffer(compressor.tmp_size_group, compressor.tmp_alignment, batch_size)
    compressed_data = BatchData.empty(compressor.max_comp_chunk_size, batch_size, compressor.output_alignment)
    block_count = (batch_size + CHUNKS_PER_BLOCK - 1) // CHUNKS_PER_BLOCK

    def compress():
        comp_warp_kernel[block_count, BLOCK_SIZE, 0, shmem_stride * CHUNKS_PER_BLOCK](
            input_data.chunks, input_data.sizes, compressed_data.chunks, compressed_data.sizes, tmp
        )

    ms = measure_ms(compress)
    comp_bytes = compressed_data.total_bytes()
    print(f"comp_size: {comp_bytes}, compressed ratio: {total_bytes / comp_bytes:.2f}")
    print(f"compression throughput (GB/s): {total_bytes / (1.0e6 * ms):.2f}")

    # Decompress every chunk on the CPU.
    print(f"CPU decompression with the {lz4_cpu.implementation()} LZ4 implementation")
    uncomp_sizes = input_data.sizes.copy_to_host()
    restored = b"".join(
        lz4_cpu.decompress(chunk, int(size)) for chunk, size in zip(compressed_data.to_chunks(), uncomp_sizes, strict=True)
    )

    if restored != data:
        raise RuntimeError("Failed to validate decompressed data")
    print("decompression validated :)")


if __name__ == "__main__":
    main()
