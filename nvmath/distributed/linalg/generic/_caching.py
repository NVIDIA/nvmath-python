# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Cache for cuSOLVERMp lifecycle resources.

``_HANDLES`` -- cuSOLVERMp library handles, keyed on ``device_id`` -- is
subject to the "one process per device" cuSOLVERMp model (single host thread
per device, so no locking or thread-local state is needed). The handle lazily
splits NCCL sub-communicators off the parent communicator on the first
``cusolverMpGetrf`` / ``cusolverMpGetrs`` and caches them for its lifetime.
That one-time split is expensive, so reusing the handle amortizes the cost.

Cleanup is driven by ``nvmath.distributed.finalize()``, not by ``atexit``.
``finalize()`` calls :func:`clear_handles` before tearing down the
``nvmath.distributed`` runtime's NCCL communicator: :func:`clear_handles`
destroys each cuSOLVERMp handle, which in turn destroys the NCCL
sub-communicators that cuSOLVERMp split off from the runtime's parent
communicator. Those sub-communicators must be destroyed while the parent is
still alive, so this has to happen before ``finalize()`` tears the parent down.
"""

from threading import Lock

from nvmath.bindings import cusolverMp  # type: ignore[attr-defined]
from nvmath.distributed.distribution import ProcessGrid
from nvmath.internal import utils

__all__ = ["clear_handles", "get_handle", "grid_mapping"]

_HANDLES: dict[int, int] = {}


def get_handle(device_id: int, stream_ptr: int) -> int:
    """
    Return the cached cuSOLVERMp handle for ``device_id``, creating and
    caching one if necessary.

    ``stream_ptr`` is used only on first creation per device; subsequent
    calls return the cached handle unchanged.

    **This is not a collective call.** ``cusolverMpCreate`` only allocates
    local resources (CUDA streams/events, child cuBLAS/cuSOLVERDn handles,
    scratch buffers, an empty communicator cache); it never touches the NCCL
    communicator, so ranks may create their handles independently.
    """
    handle = _HANDLES.get(device_id)
    if handle is None:
        with utils.device_ctx(device_id):
            handle = cusolverMp.create(device_id, stream_ptr)
        _HANDLES[device_id] = handle
    return handle


def clear_handles() -> None:
    """Destroy and forget all cached handles.

    **This is a collective call.** ``cusolverMpDestroy`` tears down the NCCL
    sub-communicators the handle split off and any cached cuBLASMp grids,
    both of which are collective over the runtime communicator.
    All ranks must therefore call this in lockstep, and it must happen
    while that parent communicator is still alive, i.e.
    before ``nvmath.distributed.finalize()`` tears it down.
    """
    for device_id, handle in _HANDLES.items():
        with utils.device_ctx(device_id):
            cusolverMp.destroy(handle)
    _HANDLES.clear()


def grid_mapping(process_grid):
    # the caller already restricts layouts to
    # ROW_MAJOR and COL_MAJOR before DirectSolver creates grids.
    if process_grid.layout == ProcessGrid.Layout.COL_MAJOR:
        return cusolverMp.GridMapping.COL_MAJOR
    return cusolverMp.GridMapping.ROW_MAJOR


class cuSOLVERMpProcessGridCache:
    def __init__(self):
        self.cache = {}
        self.device_id = None
        self.lock = Lock()

    def get_library_process_grid(self, process_grid, device_id, nccl_comm, *, handle):
        """**This is a collective call**. Caller must make sure to set device context."""
        # All ranks look up the same topology in operand order with the device scope active.
        with self.lock:
            if self.device_id is None:
                self.device_id = device_id
            else:
                assert self.device_id == device_id

            # The runtime uses one communicator until finalize() clears the cache.
            if process_grid not in self.cache:
                nprow, npcol = process_grid.shape
                # Both layouts give the same rank coordinates on a 1-D grid.
                # Use row-major so the native mapping is independent of lookup order.
                mapping = cusolverMp.GridMapping.ROW_MAJOR if 1 in process_grid.shape else grid_mapping(process_grid)
                self.cache[process_grid] = cusolverMp.create_device_grid(handle, nccl_comm.ptr, nprow, npcol, mapping)
            return self.cache[process_grid]

    def clear(self):
        with self.lock:
            if self.cache:
                assert self.device_id is not None
                with utils.device_ctx(self.device_id):
                    # All ranks destroy their grids in creation order. DestroyGrid
                    # consumes the grid even if it reports a cleanup error.
                    for key in tuple(self.cache):
                        cusolverMp.destroy_grid(self.cache.pop(key))
            self.device_id = None


# In 0.10+, keeping a grid alive keeps its NCCL communicators alive across solvers.
_grid_cache = cuSOLVERMpProcessGridCache()
