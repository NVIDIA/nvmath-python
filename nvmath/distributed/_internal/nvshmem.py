# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

__all__ = [
    "initialize",
    "finalize",
    "is_initialized",
    "nvshmem_empty_dlpack",
    "free",
    "NvshmemMemoryManager",
    "NvshmemNDBufferAllocator",
]

import atexit
import logging
from typing import TYPE_CHECKING

import numpy as np
from cuda.core import Buffer, Device, MemoryResource, Stream

from nvmath import memory
from nvmath.bindings import nvshmem  # type: ignore
from nvmath.distributed.process_group import ProcessGroup
from nvmath.internal.utils import device_ctx

from .symmetric_memory import calculate_symmetric_size

if TYPE_CHECKING:
    from nvmath.distributed import DistributedContext

# Indicates if this module has initialized NVSHMEM
_nvshmem_initialized_here = False

# Cached answer of the is_initialized() probe for the case in which libnvshmem could not
# be loaded in this process. See is_initialized().
_lib_missing = False

_atexit_registered = False
_exiting = False


def initialize(device_id: int, process_group: ProcessGroup) -> None:
    """Initialize NVSHMEM runtime if not initialized, otherwise do nothing.
    NOTE: device_id must be set as the current device, and a CUDA context must have
    been created for this device.
    """

    global _nvshmem_initialized_here

    rank = process_group.rank
    nranks = process_group.nranks

    status = nvshmem.init_status()
    if status > nvshmem.STATUS_IS_BOOTSTRAPPED:
        # NVSHMEM is already initialized
        # NOTE: We assume that the user has passed the same communicator and device_id
        # on which NVSHMEM was initialized (we have no way of checking here).
        assert nvshmem.n_pes() == nranks
        return
    elif status == nvshmem.STATUS_IS_BOOTSTRAPPED:
        # A value of 0 indicates an initialization that is similar to when nvshmem_init
        # is used.
        nvshmem.hostlib_init_attr(0, 0)
        assert nvshmem.n_pes() == nranks
        # Sanity check, can eventually remove
        assert nvshmem.init_status() > nvshmem.STATUS_IS_BOOTSTRAPPED
        _nvshmem_initialized_here = True
        return

    attr = nvshmem.InitAttr()
    unique_id = nvshmem.UniqueId()
    # PE 0 queries the unique ID
    if rank == 0:
        nvshmem.get_uniqueid(unique_id.ptr)
    # PE 0 broadcasts the unique ID
    process_group.broadcast_buffer(unique_id._data.view(np.int8), root=0)  # type: ignore[attr-defined]
    nvshmem.set_attr_uniqueid_args(rank, nranks, unique_id.ptr, attr.ptr)
    nvshmem.hostlib_init_attr(nvshmem.Flags.INIT_WITH_UNIQUEID, attr.ptr)

    # sanity check
    assert nvshmem.init_status() > nvshmem.STATUS_IS_BOOTSTRAPPED
    _nvshmem_initialized_here = True
    _register_atexit_maybe()


def _register_atexit_maybe() -> None:
    global _atexit_registered
    if not _atexit_registered:
        atexit.register(_detect_exit)
        _atexit_registered = True


def _detect_exit() -> None:
    global _exiting
    _exiting = True


def finalize(device_id: int) -> None:
    """Finalize NVSHMEM runtime if initialized"""
    global _nvshmem_initialized_here
    if not _nvshmem_initialized_here or (nvshmem.init_status() < nvshmem.STATUS_IS_INITIALIZED):
        return

    with device_ctx(device_id):
        nvshmem.hostlib_finalize()
    _nvshmem_initialized_here = False


# cuda-pathfinder errors meaning "the library could not be loaded".
_PATHFINDER_NO_LIBRARY_ERRORS = frozenset(
    {
        "DynamicLibNotFoundError",  # library not found
        "DynamicLibNotAvailableError",  # known library, not available on this platform
    }
)


def _is_missing_library_error(exc: BaseException) -> bool:
    """True if ``exc`` is a cuda-pathfinder "couldn't load the library" error."""
    return any(
        cls.__module__.startswith("cuda.pathfinder") and cls.__name__ in _PATHFINDER_NO_LIBRARY_ERRORS
        for cls in type(exc).__mro__
    )


def is_initialized() -> bool:
    """True if the NVSHMEM runtime is initialized in this process."""
    global _lib_missing
    if _lib_missing:
        return False
    try:
        return nvshmem.init_status() >= nvshmem.STATUS_IS_INITIALIZED
    except Exception as exc:
        if not _is_missing_library_error(exc):
            raise
        _lib_missing = True
        logging.debug("Treating NVSHMEM as not initialized, library could not be loaded: %r", exc)
        return False


def _check_initialized():
    if nvshmem.init_status() < nvshmem.STATUS_IS_INITIALIZED:
        raise RuntimeError("NVSHMEM is not initialized. Please initialize nvmath.distributed with NVSHMEM backend")
    _register_atexit_maybe()


# Keeps track of memory allocated with nvshmem_empty_dlpack. This is used to report memory
# leaks and double free errors. This functionality might be handled by nvshmem4py in the
# future. More precisely, how it works is that when a buffer allocated via
# nvshmem_empty_dlpack is garbage-collected and found to not have been freed explicitly
# with the `free` function in this module, we report it.
_resource_registry = {}


class _NvshmemResource(MemoryResource):
    """A device memory resource that uses nvshmem_malloc/nvshmem_free.

    Args:
        device_id: Device or Device ordinal for which a memory resource is constructed.

    """

    freed: bool
    """Whether this ``MemoryResource`` has a currently active ``Buffer``.

    Unlike other ``MemoryResource``, ``_NvshmemResource`` is currently limited to only one
    buffer at a time in order to check for double-free.
    """

    def __init__(self, device_id: Device | int):
        if isinstance(device_id, int):
            self._device_id = device_id
        else:
            self._device_id = device_id.device_id
        self.freed = True

    # TODO: We record device_id, but we do not enforce that nvshmem.malloc/free are called
    # with this device set as the current device. Maybe this is a bug? @dching

    def allocate(self, size: int, *, stream=None) -> Buffer:
        """Allocate a buffer of the requested size.

        nvshmem_malloc is synchronous, so this resource ignores any supplied stream. The
        argument is accepted for interface conformance with stream-ordered memory resources.

        .. important::
            Setting the current device is left to the caller.

        Args:
            size: The size of the buffer to allocate, in bytes.

            stream: Unused.

        Returns:
            The allocated buffer object, which is accessible on the device that this memory
            resource was created for.

        Raises:
            RuntimeError: If a buffer has already been allocated.

        """
        if not self.freed:
            raise RuntimeError("This memory resource has already allocated")
        ptr = nvshmem.malloc(size)
        if ptr == 0 and size != 0:
            raise MemoryError("nvshmem_malloc returned NULL")
        self.freed = False
        return Buffer.from_handle(ptr=ptr, size=size, mr=self)

    def deallocate(self, ptr: int, size: int, stream: Stream | None = None, *, manual: bool = False) -> None:
        """Deallocate a buffer previously allocated by this resource.

        Deallocation is stream-ordered: ``deallocate()`` syncs the stream before the
        collective ``nvshmem_free`` to ensure no in-flight GPU work is still reading the
        buffer when it is freed.

        .. important::
            Setting the current device is left to the caller.

        Args:
            ptr: The pointer or handle to the buffer to deallocate.

            size: The size of the buffer to deallocate, in bytes.

            stream: If provided, stream.sync() is called before the host allocation is
            freed. None skips the sync.

            manual: Whether we are intentionally deallocating this `Buffer`. Defaults to
                false so that garbage collected buffers are not freed.

        Raises:
            RuntimeError: If manual is true and the buffer is already freed.

        """
        # `stream` must NOT be keyword-only: cuda.core < 1 calls deallocate with all
        # arguments positionally (Buffer.close -> mr.deallocate(ptr, size, stream)).
        if not manual:
            if self.freed:
                return  # this is fine
            else:
                # We can't call nvshmem_free when deallocate is triggered by the GC, since
                # the GC has non-deterministic behavior and nvshmem_free is a collective
                # call.
                if not _exiting:
                    logging.error("Symmetric heap memory needs to be deallocated explicitly")
                else:
                    logging.error(
                        "Symmetric heap memory was not deallocated explicitly (you may have "
                        "forgotten to clean up before exit, or an unrelated exception "
                        "crashed the program)"
                    )
                return
        if self.freed:
            raise RuntimeError("This memory resource was already deallocated")
        if stream is not None:
            # nvshmem_free is host-blocking and not stream-ordered; drain the stream
            # so no pending compute still reads the buffer when nvshmem_free is called.
            stream.sync()
        nvshmem.free(ptr)
        self.freed = True

    @property
    def is_device_accessible(self) -> bool:
        return True

    @property
    def is_host_accessible(self) -> bool:
        return False

    @property
    def is_managed(self) -> bool:
        return False

    @property
    def device_id(self) -> int:
        return self._device_id


def nvshmem_empty_dlpack(
    size: int,
    device_id: int,
    process_group: ProcessGroup,
    make_symmetric: bool = False,
    skip_symmetric_check: bool = False,
    logger: logging.Logger | None = None,
) -> Buffer:
    """Return uninitialized DLPack buffer of given size in bytes, allocated using
    nvshmem_malloc (which makes this a *collective* call). Note that the DLPack
    buffer currently does not include any shape, dtype, or stride information.

    IMPORTANT: device_id must be the one with which NVSHMEM was initialized, and
    setting the device is left to the caller.

    Args:
        size: Number of bytes to allocate.

        device_id: Device on which to allocate.

        process_group: nvmath.distributed process group.

        make_symmetric: Use ``make_symmetric=True`` to allocate the same size on every
            process (padding the buffer to the maximum size given by all processes).

        skip_symmetric_check: True if buffer is already known to be of the same size
            on every process.
    """

    _check_initialized()

    global _resource_registry

    logger = logger if logger is not None else logging.getLogger()

    size = calculate_symmetric_size(size, process_group, make_symmetric, skip_symmetric_check, logger)

    mem = _NvshmemResource(Device(device_id))
    mem_buffer = mem.allocate(size)
    pointer = int(mem_buffer.handle)
    assert pointer not in _resource_registry
    _resource_registry[pointer] = (mem, size)
    return mem_buffer


def free(pointer):
    """This is a *collective* call (invokes nvshmem_free), used to free buffers
    allocated with nvshmem_empty_dlpack.
    Setting the device is left to the caller"""

    _check_initialized()

    global _resource_registry

    try:
        resource, size = _resource_registry.pop(pointer)
    except KeyError as e:
        raise RuntimeError(
            "Unknown pointer to free. Possible causes:\n"
            " - This memory was not allocated with nvmath.distributed helpers.\n"
            " - This memory was already freed. Possible causes:\n"
            "     - Free was called multiple times on the same tensor.\n"
            "     - You have multiple tensors sharing the same symmetric memory buffer,\n"
            "       e.g. as a result of inplace operations, or tensor operations that\n"
            "       result in views such as slicing."
        ) from e
    resource.deallocate(pointer, size, manual=True)


class NvshmemMemoryManager(memory._BaseCUDAMemoryManagerUnordered):
    """
    Nvshmem memory allocator.

    Args:
        device_id: The ID (int) of the device on which memory is to be allocated.
        logger (logging.Logger): Python Logger object.
    """

    def __init__(self, device_id, logger):
        """
        __init__(device_id)
        """
        _check_initialized()
        self.device_id = device_id
        self.logger = logger

    def memalloc_unordered(self, size):
        """This is a *collective* call (invokes nvshmem_malloc)"""
        mem = _NvshmemResource(Device(self.device_id))
        mem_buffer = mem.allocate(size)
        pointer = int(mem_buffer.handle)
        assert pointer not in _resource_registry
        _resource_registry[pointer] = (mem, size)

        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(
                f"NvshmemMemoryManager (allocate memory): size = {size}, pointer = {pointer}, device_id = {self.device_id}"
            )

        return SymmetricMemoryPointer(mem_buffer)


class NvshmemNDBufferAllocator:
    __slots__ = ("ctx", "make_symmetric", "skip_symmetric_check")

    def __init__(self, device_id: int, ctx: DistributedContext, make_symmetric: bool, skip_symmetric_check: bool):
        assert ctx.device_id == device_id, (
            "Internal error: attempting to allocate symmetric memory on a device not used "
            "by the NVSHMEM runtime on this process"
        )
        self.ctx = ctx
        self.make_symmetric = make_symmetric
        self.skip_symmetric_check = skip_symmetric_check

    def allocate(self, size: int, stream: Stream, logger: logging.Logger | None = None) -> Buffer:
        return nvshmem_empty_dlpack(
            size,
            self.ctx.device_id,
            self.ctx.process_group,
            make_symmetric=self.make_symmetric,
            skip_symmetric_check=self.skip_symmetric_check,
            logger=logger,
        )


class SymmetricMemoryPointer(memory.MemoryPointer):
    def __init__(self, mem_buffer):
        super().__init__(int(mem_buffer.handle), mem_buffer.size, finalizer=None)
        self.mem_buffer = mem_buffer

    def free(self):
        """This is a *collective* call (invokes nvshmem_free)"""
        free(self.device_ptr)
