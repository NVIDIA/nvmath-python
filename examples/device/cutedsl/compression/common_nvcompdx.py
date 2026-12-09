# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Helpers shared by the CuTe DSL nvCOMPDx examples.

The data and the compressed chunks live in flat device buffers. The ``@cute.jit``
launchers tile them with ``cute.zipped_divide(buffer, (tile_bytes,))`` into
``((tile_bytes), (num_chunks))`` tensors, so chunk ``i`` is ``tiles[None, i]`` and the
number of chunks is the size of the second mode. The tile sizes only depend on the
compressor traits.
"""

import cupy as cp
from cutlass.cute.runtime import from_dlpack

from nvmath.device import Compressor


def round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def as_tensor(array: cp.ndarray):
    """
    Wrap a CuPy array as a CuTe tensor with a dynamic layout, so that a compiled kernel
    works for any number of chunks. CuPy allocations are 256-byte aligned.
    """
    return from_dlpack(array, assumed_align=16).mark_layout_dynamic()


def comp_tile_bytes(compressor: Compressor, decompressor: Compressor) -> int:
    """Bytes reserved for every compressed chunk, aligned for both directions."""
    alignment = max(compressor.output_alignment, decompressor.input_alignment)
    return round_up(compressor.max_comp_chunk_size, alignment)


def shmem_tile_bytes(compressor: Compressor) -> int:
    """
    Bytes of shared memory scratch of every warp or block. At least one byte, because
    CuTe layouts cannot be empty.
    """
    return max(round_up(compressor.shmem_size_group, compressor.shmem_alignment), 1)


def tmp_tile_bytes(compressor: Compressor) -> int:
    """Bytes of global memory scratch of every chunk; at least one byte."""
    return max(round_up(compressor.tmp_size_group, compressor.tmp_alignment), 1)


def measure_ms(launch, warmup_iterations: int = 2, total_iterations: int = 5) -> float:
    """Average time in milliseconds of ``launch()`` after ``warmup_iterations`` runs."""
    for _ in range(warmup_iterations):
        launch()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(total_iterations - warmup_iterations):
        launch()
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) / (total_iterations - warmup_iterations)
