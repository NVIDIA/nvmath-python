# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Cache for cuTENSORMp handles.

``_HANDLES`` -- cuTENSORMp library handles, keyed on ``(device_id, nccl_comm_ptr)`` --
is subject to the "one process per device" cuTENSORMp model (single host thread
per device, so no locking or thread-local state is needed). The handle splits NCCL
sub-communicators off the parent communicator and caches them for its lifetime.
That one-time split is expensive (also in terms of memory), so reusing the handle
amortizes the cost.

Cleanup is driven by ``nvmath.distributed.finalize()``, not by ``atexit``.
``finalize()`` calls :func:`clear_handles` before tearing down the
``nvmath.distributed`` runtime's NCCL communicator: :func:`clear_handles`
destroys each cuTENSORMp handle, which in turn destroys the NCCL
sub-communicators that cuTENSORMp split off from the runtime's parent
communicator. Those sub-communicators must be destroyed while the parent is
still alive, so this has to happen before ``finalize()`` tears the parent down.
"""

__all__ = ["clear_handles", "get_handle"]

from nvmath.bindings import cutensorMp  # type: ignore[attr-defined]
from nvmath.internal import utils

_HANDLES: dict[tuple[int, int], int] = {}


def get_handle(nccl_comm_ptr: int, device_id: int, stream_ptr: int) -> int:
    """
    Return the cached cuTENSORMp handle for ``(device_id, nccl_comm_ptr)``,
    creating and caching one if necessary.

    ``stream_ptr`` is used only on first creation per device; subsequent
    calls return the cached handle unchanged.

    **This is a collective call.**
    """
    handle = _HANDLES.get((device_id, nccl_comm_ptr))
    if handle is None:
        with utils.device_ctx(device_id):
            handle = cutensorMp.create(nccl_comm_ptr, device_id, stream_ptr)
        _HANDLES[(device_id, nccl_comm_ptr)] = handle
    return handle


def clear_handles() -> None:
    """Destroy and forget all cached handles.

    **This is a collective call.** All ranks must therefore call this
    in lockstep, and it must happen while that parent communicator is
    still alive, i.e. before ``nvmath.distributed.finalize()`` tears it down.
    """
    for (device_id, _nccl_comm_ptr), handle in _HANDLES.items():
        with utils.device_ctx(device_id):
            cutensorMp.destroy(handle)
    _HANDLES.clear()
