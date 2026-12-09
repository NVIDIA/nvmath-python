# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

#
# CuTe DSL example. Mirrors https://github.com/NVIDIA/CUDALibrarySamples/blob/main/MathDx/nvCOMPDx/02_lz4_gpu/lz4_gpu_compression_decompression.cu
#
# This example demonstrates warp-level LZ4 GPU compression and decompression into global
# memory. Every warp processes one chunk and every block holds several warps, so a single
# launch processes a whole batch of chunks. The chunks are tiles of the flat device
# buffers, built with cute.zipped_divide.
#
# Usage:
#   nvcompdx_lz4_compression_decompression.py [-t {uint8|uint16|uint32}] [-f <file(s)>]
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


def warp_chunk(shmem_tile: int):
    """
    Return the chunk of the calling warp and the warp's tile of the shared memory scratch
    buffer. Called from the kernels below.
    """
    bid, _, _ = cute.arch.block_idx()
    warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    shared_memory = SmemAllocator().allocate_tensor(
        cutlass.Uint8, cute.make_layout((shmem_tile, CHUNKS_PER_BLOCK)), byte_alignment=16
    )
    return bid * CHUNKS_PER_BLOCK + warp_id, shared_memory[None, warp_id]


def make_compress(compressor: Compressor, comp_tile: int):
    """
    Build a launcher in which every warp compresses one CHUNK_SIZE byte chunk of the data.
    """
    shmem_tile = shmem_tile_bytes(compressor)
    tmp_tile = tmp_tile_bytes(compressor)

    @cute.kernel
    def comp_warp_kernel(
        uncomp_chunks: cute.Tensor,
        uncomp_bytes: cutlass.Int64,
        comp_chunks: cute.Tensor,
        comp_chunk_sizes: cute.Tensor,
        tmp_chunks: cute.Tensor,
    ):
        chunk, shared_scratch_buffer = warp_chunk(shmem_tile)
        if chunk < cute.size(uncomp_chunks, mode=[1]):
            # Each warp calls execute(...) on its own chunk; the last one may be partial.
            # The output size is written through a pointer to the element of the chunk.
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
        num_chunks = cute.size(uncomp_chunks, mode=[1])
        comp_warp_kernel(
            uncomp_chunks,
            cute.size(uncompressed),
            cute.zipped_divide(compressed, (comp_tile,)),
            comp_chunk_sizes,
            cute.zipped_divide(tmp, (tmp_tile,)),
        ).launch(
            grid=(cute.ceil_div(num_chunks, CHUNKS_PER_BLOCK), 1, 1),
            block=(BLOCK_SIZE, 1, 1),
            smem=shmem_tile * CHUNKS_PER_BLOCK,
        )

    return compress


def make_decompress(decompressor: Compressor, comp_tile: int):
    """
    Build a launcher in which every warp decompresses one chunk. The chunks are
    decompressed back to back, so the output buffer holds the original data.
    """
    assert decompressor.tmp_size_group == 0, "LZ4 decompression needs no global scratch buffer"
    shmem_tile = shmem_tile_bytes(decompressor)

    @cute.kernel
    def decomp_warp_kernel(
        comp_chunks: cute.Tensor,
        comp_chunk_sizes: cute.Tensor,
        decomp_chunks: cute.Tensor,
        decomp_chunk_sizes: cute.Tensor,
    ):
        chunk, shared_scratch_buffer = warp_chunk(shmem_tile)
        if chunk < cute.size(comp_chunk_sizes):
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
        decomp_warp_kernel(
            cute.zipped_divide(compressed, (comp_tile,)),
            comp_chunk_sizes,
            cute.zipped_divide(decompressed, (CHUNK_SIZE,)),
            decomp_chunk_sizes,
        ).launch(
            grid=(cute.ceil_div(cute.size(comp_chunk_sizes), CHUNKS_PER_BLOCK), 1, 1),
            block=(BLOCK_SIZE, 1, 1),
            smem=shmem_tile * CHUNKS_PER_BLOCK,
        )

    return decompress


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

    # Validate the decompressed data.
    restored = cp.asnumpy(decompressed).view(data.dtype)
    if int(decomp_sizes.sum()) != total_bytes or not np.array_equal(restored, data.ravel()):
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
        else:
            data = synthetic_data(data_type, 16 * CHUNK_SIZE + 1000)
        run(data, data_type)


if __name__ == "__main__":
    main()
