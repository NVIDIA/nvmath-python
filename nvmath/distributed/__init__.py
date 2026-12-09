# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys

if sys.platform != "linux":
    raise ImportError("nvmath.distributed is only supported on Linux.")

import atexit
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Literal

import numpy as np
from cuda.core import Device

if TYPE_CHECKING:
    import mpi4py
    from nccl.core import Communicator

from nvmath.internal.utils import device_ctx

from . import distribution, fft, linalg, tensor
from ._internal import nvshmem
from ._utils import allocate_symmetric_memory, free_symmetric_memory
from .process_group import MPIProcessGroup, ProcessGroup, ReductionOp, TorchProcessGroup

__all__ = [
    "initialize",
    "finalize",
    "get_context",
    "ProcessGroup",
    "MPIProcessGroup",
    "TorchProcessGroup",
    "allocate_symmetric_memory",
    "free_symmetric_memory",
    "distribution",
    "fft",
    "linalg",
    "tensor",
]

_initialize_mutex = Lock()
_atexit_registered = False
_ctx = None


@dataclass(frozen=True)
class DistributedContext:
    """
    Context of initialized ``nvmath.distributed`` runtime.

    Attributes:
        device_id: CUDA device ID associated with the distributed runtime
            on this process.

        process_group: ``nvmath.distributed`` participating processes.

        nvshmem_available: True if NVSHMEM backend was selected at initialization.

        nccl_comm: nccl4py communicator if NCCL backend was selected at
            initialization, None otherwise.

        owns_nccl_comm: True if the NCCL communicator was created by
            :func:`initialize`, False if it was provided by the user. Only the
            runtime-owned communicator is finalized and destroyed by
            :func:`finalize`.

            .. versionadded:: 1.1
    """

    device_id: int
    process_group: ProcessGroup
    nvshmem_available: bool
    nccl_comm: Communicator | None
    owns_nccl_comm: bool = False


def _validate_user_nccl_comm(nccl_comm: Communicator, process_group: ProcessGroup, device_id: int) -> None:
    import nccl.core as nccl

    if not isinstance(nccl_comm, nccl.Communicator):
        raise TypeError(
            f"The nccl_comm parameter must be an nccl.core.Communicator. The provided communicator is {type(nccl_comm)}."
        )

    if not nccl_comm.is_valid:
        raise ValueError("The provided NCCL communicator is not valid. It must be initialized and not destroyed.")

    if nccl_comm.device.device_id != device_id:
        raise ValueError(
            "The provided NCCL communicator is associated with CUDA device "
            f"{nccl_comm.device.device_id}, but the nvmath.distributed runtime is "
            f"being initialized on device {device_id}."
        )

    ok = (nccl_comm.rank, nccl_comm.nranks) == (process_group.rank, process_group.nranks)
    ok_arr = np.array([int(ok)], np.int32)
    process_group.allreduce_buffer(ok_arr, op=ReductionOp.MIN)
    if not bool(ok_arr[0]):
        raise ValueError(
            "The provided NCCL communicator doesn't span the same processes as "
            "the process group (in number of ranks and rank ID of each process)."
        )


def initialize(
    device_id: int,
    process_group: ProcessGroup | mpi4py.MPI.Comm,
    backends: Sequence[Literal["nvshmem", "nccl"]],
    *,
    nccl_comm: Communicator | None = None,
) -> None:
    """Initialize ``nvmath.distributed`` runtime. This is required before any distributed
    operations can be performed. **Note that this is a collective operation and must be
    called by all processes.**

    If the runtime is already initialized this function will raise an error. If you need
    to reinitialize the runtime (for example with different backends) you have to finalize
    it first.

    Note: NCCL doesn't allow assigning more than one process to the same GPU.

    Args:
        device_id: CUDA device ID to associate with the ``nvmath.distributed`` runtime
            on this process.

        process_group: ProcessGroup (or mpi4py communicator) specifying the participating
            processes. This is used for setup and not for communication during compute.

        backends: Communication backends to use in distributed computations. Valid values
            are "nvshmem" and "nccl". Note that specific libraries (cuFFTMp, cuBLASMp, ...)
            have specific required backends.

        nccl_comm: Optional pre-existing NCCL communicator to use as the parent NCCL
            communicator for the "nccl" backend. The communicator must span exactly the
            same processes as ``process_group`` with the same rank on each process,
            and number of ranks. A user-provided communicator is not owned by the runtime,
            so :func:`finalize` will not finalize or destroy it; do not finalize or destroy
            it while the ``nvmath.distributed`` runtime is initialized.

            .. versionadded:: 1.1
    """
    if not isinstance(device_id, int):
        raise TypeError(
            "The device ID used to initialize the nvmath.distributed module "
            f"must be an integer. The provided device ID is {device_id}."
        )

    valid_backends = ("nvshmem", "nccl")
    for backend in backends:
        if backend not in valid_backends:
            raise ValueError(f"backend must be one of {valid_backends}, got {backend}")

    if len(backends) == 0:
        raise ValueError(f"Need to specify at least one of {valid_backends} communication backends")

    if process_group is None:
        raise ValueError("process_group cannot be None")

    if nccl_comm is not None and "nccl" not in backends:
        raise ValueError("The nccl_comm parameter is only valid if the 'nccl' backend is selected.")

    with _initialize_mutex:
        global _atexit_registered, _ctx

        if _ctx is not None:
            raise RuntimeError("nvmath.distributed has already been initialized")

        if not _atexit_registered:
            atexit.register(finalize)
            _atexit_registered = True

        if not isinstance(process_group, ProcessGroup):
            valid_process_group = False
            if "mpi4py" in sys.modules:
                import mpi4py.MPI

                if isinstance(process_group, mpi4py.MPI.Comm):
                    process_group = MPIProcessGroup(process_group)
                    valid_process_group = True
            if not valid_process_group:
                raise TypeError(
                    f"Unrecognized process group type ({process_group}). "
                    "Need nvmath.distributed.ProcessGroup or mpi4py communicator."
                )

        assert isinstance(process_group, ProcessGroup)  # for type-checker
        rank = process_group.rank
        nranks = process_group.nranks

        if nccl_comm is not None:
            _validate_user_nccl_comm(nccl_comm, process_group, device_id)

        # Set the device for NVSHMEM and NCCL initialization, but also need to make sure
        # that a CUDA context has been created. We can't rely on `device_ctx` to do it
        # since it's not guaranteed to make a runtime API call.
        old_device = Device()
        device = Device(device_id)
        device.set_current()

        try:
            nvshmem_available = False
            if "nvshmem" in backends:
                nvshmem.initialize(device_id, process_group)
                nvshmem_available = True

            owns_nccl_comm = False
            if "nccl" in backends and nccl_comm is None:
                import nccl.core as nccl

                # Create NCCL communicator.
                unique_id = nccl.get_unique_id()
                process_group.broadcast_buffer(unique_id.as_ndarray.view(np.int8), root=0)
                nccl_comm = nccl.Communicator.init(nranks=nranks, rank=rank, unique_id=unique_id)
                owns_nccl_comm = True

            _ctx = DistributedContext(
                device_id=device_id,
                process_group=process_group,
                nvshmem_available=nvshmem_available,
                nccl_comm=nccl_comm,
                owns_nccl_comm=owns_nccl_comm,
            )
        finally:
            old_device.set_current()


def finalize() -> None:
    """Finalize ``nvmath.distributed`` runtime (this is called automatically at exit
    if the runtime is initialized). **Note that this is a collective operation and
    must be called by all processes.**

    If a pre-existing NCCL communicator was provided to :func:`initialize`, that
    communicator is not owned by the runtime and will not be finalized or
    destroyed by this function.
    """
    global _ctx
    with _initialize_mutex:
        if _ctx is None:
            return

        linalg.advanced.matmulmod._grid_cache.clear()
        linalg.generic._caching._grid_cache.clear()
        linalg.generic._caching.clear_handles()
        tensor._internal.caching.clear_handles()

        if _ctx.nccl_comm is not None and _ctx.owns_nccl_comm:
            with device_ctx(_ctx.device_id):
                _ctx.nccl_comm.finalize()
                _ctx.nccl_comm.destroy()

        if _ctx.nvshmem_available:
            nvshmem.finalize(_ctx.device_id)

        _ctx = None


def get_context() -> DistributedContext | None:
    """Return the distributed runtime's context or None if not initialized."""
    return _ctx
