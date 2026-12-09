# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Helpers shared by the nvCOMPDx examples. ``BatchData`` mirrors ``common/batch_data.hpp``
from the CUDALibrarySamples nvCOMPDx examples: a batch of chunks stored on the device, one
row per chunk, together with the size in bytes of every chunk.
"""

import numpy as np
from numba_cuda_mlir import cuda


def round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


class BatchData:
    """
    A batch of chunks on the device. ``chunks[i, : sizes[i]]`` holds the bytes of chunk
    ``i``. The row stride is padded so that every chunk starts at ``alignment`` bytes.
    """

    def __init__(self, chunks, sizes):
        self.chunks = chunks
        self.sizes = sizes

    @classmethod
    def from_data(cls, data: np.ndarray, chunk_size: int, alignment: int = 1) -> "BatchData":
        """Split ``data`` into ``chunk_size`` byte chunks; the last one may be partial."""
        raw = np.ascontiguousarray(data).view(np.uint8).ravel()
        batch_size = (raw.size + chunk_size - 1) // chunk_size
        chunks = np.zeros((batch_size, round_up(chunk_size, alignment)), dtype=np.uint8)
        sizes = np.zeros(batch_size, dtype=np.uint64)
        for i in range(batch_size):
            part = raw[i * chunk_size : (i + 1) * chunk_size]
            chunks[i, : part.size] = part
            sizes[i] = part.size
        return cls(cuda.to_device(chunks), cuda.to_device(sizes))

    @classmethod
    def from_chunks(cls, parts: list[bytes], max_chunk_size: int, alignment: int = 1) -> "BatchData":
        """Upload a list of host chunks of at most ``max_chunk_size`` bytes each."""
        chunks = np.zeros((len(parts), round_up(max_chunk_size, alignment)), dtype=np.uint8)
        sizes = np.zeros(len(parts), dtype=np.uint64)
        for i, part in enumerate(parts):
            chunks[i, : len(part)] = np.frombuffer(part, dtype=np.uint8)
            sizes[i] = len(part)
        return cls(cuda.to_device(chunks), cuda.to_device(sizes))

    @classmethod
    def empty(cls, max_chunk_size: int, batch_size: int, alignment: int = 1) -> "BatchData":
        """Allocate room for ``batch_size`` chunks of at most ``max_chunk_size`` bytes."""
        chunks = cuda.device_array((batch_size, round_up(max_chunk_size, alignment)), dtype=np.uint8)
        sizes = cuda.device_array(batch_size, dtype=np.uint64)
        return cls(chunks, sizes)

    @property
    def batch_size(self) -> int:
        return self.chunks.shape[0]

    def total_bytes(self) -> int:
        return int(self.sizes.copy_to_host().sum())

    def to_chunks(self) -> list[bytes]:
        """Copy the chunks back to the host, trimmed to their sizes."""
        chunks = self.chunks.copy_to_host()
        return [chunks[i, : int(size)].tobytes() for i, size in enumerate(self.sizes.copy_to_host())]

    def to_bytes(self) -> bytes:
        return b"".join(self.to_chunks())


def scratch_buffer(size_group: int, alignment: int, num_groups: int):
    """
    Allocate the global scratch buffer: one aligned row per warp or block. Even when no
    scratch is needed, a one byte row is allocated so that the kernels keep the same
    signature.
    """
    return cuda.device_array((num_groups, max(round_up(size_group, alignment), 1)), dtype=np.uint8)


def measure_ms(launch, warmup_iterations: int = 2, total_iterations: int = 5) -> float:
    """Average time in milliseconds of ``launch()`` after ``warmup_iterations`` runs."""
    for _ in range(warmup_iterations):
        launch()
    start, stop = cuda.event(), cuda.event()
    start.record()
    for _ in range(total_iterations - warmup_iterations):
        launch()
    stop.record()
    stop.synchronize()
    return cuda.event_elapsed_time(start, stop) / (total_iterations - warmup_iterations)
