# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/01_introduction/lz4_gpu_compression_introduction.cu
#
# This introductory example demonstrates the warp-level device API for LZ4 GPU
# compression. A single chunk is compressed by a single warp, then decompressed by a single
# warp to check that the round trip restores the input. It is deliberately simple and not
# optimized for performance: for good performance, many chunks should be compressed
# simultaneously (see 02_lz4_gpu).
#
# Usage: nvcompdx_lz4_introduction.py [-f <input file>] [-o <output file>]
# Without an input file, a compressible sample text is used.
#

import argparse

import numpy as np
from numba_cuda_mlir import cuda

from nvmath.device import Compressor

CHUNK_SIZE = 1 << 16


def sample_data() -> bytes:
    words = b"nvCOMPDx brings GPU compression and decompression into your own CUDA kernels. "
    return (words * (CHUNK_SIZE // len(words)))[:CHUNK_SIZE]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", dest="input_file", help=f"input file, up to {CHUNK_SIZE} bytes")
    parser.add_argument("-o", dest="output_file", help="output file for the compressed chunk")
    args = parser.parse_args()

    if args.input_file is None:
        data = sample_data()
    else:
        with open(args.input_file, "rb") as f:
            data = f.read()
    if not data:
        raise ValueError("The input is empty. Select a non-empty input.")
    if len(data) > CHUNK_SIZE:
        raise ValueError(f"The input is too large for this example. Select an input of up to {CHUNK_SIZE} bytes.")

    # Configure the GPU compressor and decompressor: LZ4 on bytes, executed by a warp.
    compressor = Compressor(
        algorithm="lz4",
        data_type=np.uint8,
        direction="compress",
        execution="Warp",
        max_uncomp_chunk_size=CHUNK_SIZE,
    )
    decompressor = Compressor(
        algorithm="lz4",
        data_type=np.uint8,
        direction="decompress",
        execution="Warp",
        max_uncomp_chunk_size=CHUNK_SIZE,
    )

    # LZ4 compression kernel: one warp compresses one chunk.
    @cuda.jit
    def comp_warp_kernel(uncomp_chunk, uncomp_chunk_size, comp_chunk, comp_chunk_size, tmp_buffer):
        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        compressor.execute(
            uncomp_chunk,
            comp_chunk,
            uncomp_chunk_size,
            comp_chunk_size,
            shared_scratch_buffer,
            tmp_buffer,
        )

    # LZ4 decompression kernel: one warp decompresses one chunk. The compressed size is
    # read from the output of the compression kernel.
    @cuda.jit
    def decomp_warp_kernel(comp_chunk, comp_chunk_size, decomp_chunk, decomp_chunk_size):
        shared_scratch_buffer = cuda.shared.array(0, dtype=np.uint8, alignment=16)
        # LZ4 decompression needs no global scratch buffer, so tmp is left out (None).
        decompressor.execute(
            comp_chunk,
            decomp_chunk,
            comp_chunk_size[0],
            decomp_chunk_size,
            shared_scratch_buffer,
        )

    print("----------")
    print(f"uncompressed (B): {len(data)}")
    print("chunks: 1")

    # Device allocations are 256-byte aligned, which satisfies the input, output and
    # scratch buffer alignments of the compressor and decompressor.
    d_input = cuda.to_device(np.frombuffer(data, dtype=np.uint8))
    d_output = cuda.device_array(compressor.max_comp_chunk_size, dtype=np.uint8)
    d_output_size = cuda.device_array(1, dtype=np.uint64)
    d_tmp = cuda.device_array(max(compressor.tmp_size_group, 1), dtype=np.uint8)

    comp_warp_kernel[1, 32, 0, compressor.shmem_size_group](d_input, len(data), d_output, d_output_size, d_tmp)
    cuda.synchronize()

    comp_bytes = int(d_output_size.copy_to_host()[0])
    assert 0 < comp_bytes <= compressor.max_comp_chunk_size
    print(f"comp_size: {comp_bytes}, compressed ratio: {len(data) / comp_bytes:.2f}")

    compressed = d_output.copy_to_host()[:comp_bytes].tobytes()
    if args.output_file is not None:
        with open(args.output_file, "wb") as f:
            f.write(compressed)
        print(f"compressed chunk written to {args.output_file}")

    # A user-provided input may not be compressible, but the sample text is.
    if args.input_file is None:
        assert comp_bytes < len(data), "The sample data is expected to be compressible"

    # Decompress the chunk and check that the round trip restores the input.
    d_decompressed = cuda.device_array(CHUNK_SIZE, dtype=np.uint8)
    d_decompressed_size = cuda.device_array(1, dtype=np.uint64)
    decomp_warp_kernel[1, 32, 0, decompressor.shmem_size_group](d_output, d_output_size, d_decompressed, d_decompressed_size)
    cuda.synchronize()

    decomp_bytes = int(d_decompressed_size.copy_to_host()[0])
    if decomp_bytes != len(data) or d_decompressed.copy_to_host()[:decomp_bytes].tobytes() != data:
        raise RuntimeError("Failed to validate decompressed data")
    print("decompression validated :)")


if __name__ == "__main__":
    main()
