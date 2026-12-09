# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# CuTe DSL example. Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/01_introduction/lz4_gpu_compression_introduction.cu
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

import cupy as cp
import cutlass
import cutlass.cute as cute
import numpy as np
from cutlass.cute.runtime import from_dlpack
from cutlass.memory import SmemAllocator

from nvmath.device import Compressor

CHUNK_SIZE = 1 << 16


def as_tensor(array: cp.ndarray) -> cute.Tensor:
    """Wrap a CuPy array as a CuTe tensor. CuPy allocations are 256-byte aligned."""
    return from_dlpack(array, assumed_align=16)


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
    # LZ4 compression needs no shared memory scratch buffer (its size is 0). The buffer is
    # still allocated with at least one byte, because CuTe layouts cannot be empty.
    comp_shmem_size = max(compressor.shmem_size_group, 1)
    decomp_shmem_size = max(decompressor.shmem_size_group, 1)

    # LZ4 compression kernel: one warp compresses one chunk.
    @cute.kernel
    def comp_warp_kernel(
        uncomp_chunk: cute.Tensor,
        uncomp_chunk_size: cutlass.Int32,
        comp_chunk: cute.Tensor,
        comp_chunk_size: cute.Tensor,
        tmp_buffer: cute.Tensor,
    ):
        shared_scratch_buffer = SmemAllocator().allocate_tensor(
            cutlass.Uint8, cute.make_layout(comp_shmem_size), byte_alignment=compressor.shmem_alignment
        )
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
    @cute.kernel
    def decomp_warp_kernel(
        comp_chunk: cute.Tensor,
        comp_chunk_size: cute.Tensor,
        decomp_chunk: cute.Tensor,
        decomp_chunk_size: cute.Tensor,
    ):
        shared_scratch_buffer = SmemAllocator().allocate_tensor(
            cutlass.Uint8, cute.make_layout(decomp_shmem_size), byte_alignment=decompressor.shmem_alignment
        )
        # LZ4 decompression needs no global scratch buffer, so tmp is None.
        decompressor.execute(
            comp_chunk,
            decomp_chunk,
            comp_chunk_size[0],
            decomp_chunk_size,
            shared_scratch_buffer,
            None,
        )

    @cute.jit
    def launch_comp(uncomp_chunk, uncomp_chunk_size: cutlass.Int32, comp_chunk, comp_chunk_size, tmp_buffer):
        comp_warp_kernel(uncomp_chunk, uncomp_chunk_size, comp_chunk, comp_chunk_size, tmp_buffer).launch(
            grid=(1, 1, 1), block=(32, 1, 1), smem=comp_shmem_size
        )

    @cute.jit
    def launch_decomp(comp_chunk, comp_chunk_size, decomp_chunk, decomp_chunk_size):
        decomp_warp_kernel(comp_chunk, comp_chunk_size, decomp_chunk, decomp_chunk_size).launch(
            grid=(1, 1, 1), block=(32, 1, 1), smem=decomp_shmem_size
        )

    print("----------")
    print(f"uncompressed (B): {len(data)}")
    print("chunks: 1")

    # Device allocations are 256-byte aligned, which satisfies the input, output and
    # scratch buffer alignments of the compressor and decompressor.
    d_input = cp.asarray(np.frombuffer(data, dtype=np.uint8))
    d_compressed = cp.empty(compressor.max_comp_chunk_size, dtype=cp.uint8)
    d_compressed_size = cp.empty(1, dtype=cp.uint64)
    d_tmp = cp.empty(max(compressor.tmp_size_group, 1), dtype=cp.uint8)
    d_decompressed = cp.empty(CHUNK_SIZE, dtype=cp.uint8)
    d_decompressed_size = cp.empty(1, dtype=cp.uint64)

    # Compress the chunk.
    launch_comp(as_tensor(d_input), len(data), as_tensor(d_compressed), as_tensor(d_compressed_size), as_tensor(d_tmp))
    cp.cuda.Device().synchronize()

    comp_bytes = int(d_compressed_size[0])
    assert 0 < comp_bytes <= compressor.max_comp_chunk_size
    print(f"comp_size: {comp_bytes}, compressed ratio: {len(data) / comp_bytes:.2f}")

    if args.output_file is not None:
        with open(args.output_file, "wb") as f:
            f.write(cp.asnumpy(d_compressed[:comp_bytes]).tobytes())
        print(f"compressed chunk written to {args.output_file}")

    # Decompress the chunk and check that the round trip restores the input.
    launch_decomp(
        as_tensor(d_compressed), as_tensor(d_compressed_size), as_tensor(d_decompressed), as_tensor(d_decompressed_size)
    )
    cp.cuda.Device().synchronize()

    decomp_bytes = int(d_decompressed_size[0])
    if decomp_bytes != len(data) or cp.asnumpy(d_decompressed[:decomp_bytes]).tobytes() != data:
        raise RuntimeError("Failed to validate decompressed data")
    print("decompression validated :)")


if __name__ == "__main__":
    main()
