# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Interface for pluggable memory handlers."""

__all__ = ["BaseCUDAMemoryManager", "BaseCUDAMemoryManagerAsync", "MemoryPointer"]

import logging
import weakref
from abc import abstractmethod
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from cuda.core import Buffer, MemoryResource, Stream

from nvmath._internal.utils import LoggerLike
from nvmath.internal import utils
from nvmath.internal.memory import allocate_from_mr, get_device_memory_resource
from nvmath.internal.package_ifc_cuda import CUDAPackage


class MemoryPointer:
    """
    An RAII class for a device memory buffer.

    Args:
        device_ptr: The address of the device memory buffer.
        size: The size of the memory buffer in bytes.
        finalizer: A nullary callable that will be called when the buffer is to be freed.

    .. seealso:: :class:`numba.cuda.MemoryPointer`
    """

    def __init__(self, device_ptr: int, size: int, finalizer: None | Callable[[], None]):
        self.device_ptr = device_ptr
        self.size = size
        self._finalizer: weakref.finalize | None
        if finalizer is not None:
            self._finalizer = weakref.finalize(self, finalizer)
        else:
            self._finalizer = None

    def free(self):
        """
        "Frees" the memory buffer by calling the finalizer.
        """
        if self._finalizer is None:
            return

        if not self._finalizer.alive:
            raise RuntimeError("The buffer has already been freed.")
        self._finalizer()


@runtime_checkable
class BaseCUDAMemoryManager(Protocol):
    """
    Protocol for memory manager plugins.

    .. seealso:: :class:`numba.cuda.BaseCUDAMemoryManager`,
        :class:`BaseCUDAMemoryManagerAsync`
    """

    @abstractmethod
    def __init__(self, device_id: int, logger: LoggerLike):
        raise NotImplementedError

    @abstractmethod
    def memalloc(self, size: int) -> MemoryPointer:
        """
        Allocate device memory synchronously or on the current stream.

        Args:
            size: The size of the memory buffer in bytes.

        Returns:
            An object that owns the allocated memory and is responsible for releasing it (to
            the OS or a pool). The object must have an attribute named ``device_ptr``,
            ``device_pointer``, or ``ptr`` specifying the pointer to the allocated memory
            buffer. See :class:`MemoryPointer` for an example interface.

        Stream Semantics:
          - The object returned by this allocator is responsible for preventing
            use-after-free by either enqueuing the free to the "current stream" (e.g. from
            CuPy or PyTorch) that was used to create it or by performing a device
            synchronization.
          - The caller is responsible for ensuring that all work which uses the allocated
            memory is stream ordered after the allocation and before the deallocation. This
            is naturally true if the future work is submitted on the same stream that
            allocated the memory, or when using a different stream, explicit stream/event
            wait ordering are used to prevent use-before-allocate and use-after-free.

        Global State:
          - If this method changes any global state, such as the current device or the
            current stream of the GPU array library (e.g. CuPy or PyTorch), it must restore
            the previous state before returning, or before raising an exception if the
            allocation fails.
          - The same applies to releasing the memory through the returned object (e.g. its
            ``free`` method or finalizer), which may run at arbitrary points in the program.

        Note:
            Objects of type :class:`numba.cuda.MemoryPointer` as well as
            :class:`cupy.cuda.MemoryPointer` meet the requirements listed above for the
            device memory pointer object.
        """
        raise NotImplementedError


@runtime_checkable
class BaseCUDAMemoryManagerAsync(Protocol):
    """
    Protocol for async memory manager plugins.

    .. seealso:: :class:`numba.cuda.BaseCUDAMemoryManager`, :class:`BaseCUDAMemoryManager`
    """

    @abstractmethod
    def __init__(self, device_id: int, logger: LoggerLike):
        raise NotImplementedError

    @abstractmethod
    def memalloc_async(self, size: int, stream: Stream) -> MemoryPointer:
        """
        Allocate device memory asynchronously on the provided stream.

        Args:
            size: The size of the memory buffer in bytes.

            stream: A :class:`cuda.core.Stream` object on which the allocation and
                deallocation will be performed.

        Returns:
            An object that owns the allocated memory and is responsible for releasing it (to
            the OS or a pool). The object must have an attribute named ``device_ptr``,
            ``device_pointer``, or ``ptr`` specifying the pointer to the allocated memory
            buffer. See :class:`MemoryPointer` for an example interface.

        Stream Semantics:
          - The object returned by this allocator is responsible for preventing
            use-after-free by enqueuing the free to the provided stream.
          - The caller is responsible for ensuring that all work which uses the allocated
            memory is stream ordered after the allocation and before the deallocation. This
            is naturally true if the future work is submitted on the same stream that
            allocated the memory, or when using a different stream, explicit stream/event
            wait ordering are used to prevent use-before-allocate and use-after-free.

        Global State:
          - If this method changes any global state, such as the current device or the
            current stream of the GPU array library (e.g. CuPy or PyTorch), it must restore
            the previous state before returning, or before raising an exception if the
            allocation fails.
          - The same applies to releasing the memory through the returned object (e.g. its
            ``free`` method or finalizer), which may run at arbitrary points in the program.

        Note:
            Objects of type :class:`numba.cuda.MemoryPointer` as well as
            :class:`cupy.cuda.MemoryPointer` meet the requirements listed above for the
            device memory pointer object.
        """
        raise NotImplementedError


@runtime_checkable
class _BaseCUDAMemoryManagerUnordered(Protocol):
    """
    Protocol for memory manager plugins whose release is *not* stream-ordered.

    Implementations of this protocol know nothing about CUDA streams: no stream is accepted
    anywhere in the interface, and no operation is scheduled on one. Implement this, rather
    than :class:`BaseCUDAMemoryManager` or :class:`BaseCUDAMemoryManagerAsync`, when the
    underlying allocator's free is host-blocking and ignores streams.

    Optionally expose an ``is_device_accessible`` attribute. This attribute is assumed to be
    true if not present.

    .. seealso:: :class:`BaseCUDAMemoryManager`, :class:`BaseCUDAMemoryManagerAsync`
    """

    @abstractmethod
    def memalloc_unordered(self, size: int) -> MemoryPointer:
        """
        Allocate device memory synchronously, without reference to any CUDA stream.

        Args:
            size: The size of the memory buffer in bytes.

        Returns:
            A :class:`MemoryPointer` that owns the allocated memory and is responsible for
            releasing it (to the OS or a pool). The object must have an attribute named
            ``device_ptr`` specifying the pointer to the allocated memory buffer and a
            ``free()`` method.

        Stream Semantics:
          - The object returned by this allocator is not responsible for preventing
            use-after-free.
          - The caller is responsible for ensuring any stream-enqueued work does not begin
            before the allocation returns and has completed before the returned object
            is freed.

        """
        raise NotImplementedError


class _RawCUDAMemoryManager(BaseCUDAMemoryManagerAsync):
    """
    Raw device memory allocator.

    Args:
        device_id: The ID (int) of the device on which memory is to be allocated.
        logger (logging.Logger): Python Logger object.
    """

    class _CUDACorePointer(MemoryPointer):
        """An alternative :class:`MemoryPointer` without :func:`weakref.finalize`"""

        def __init__(self, buffer: Buffer, size: int, stream: Stream):
            self._buffer: Buffer | None = buffer
            self._stream: Stream | None = stream
            super().__init__(int(buffer.handle), size, None)

        def free(self):
            # cuda.core.Buffer will free itself when garbage collected, so using weakref is
            # redundant. However, we still want to be able to call close explicitly.
            if self._buffer is None:
                raise RuntimeError("The buffer has already been freed.")
            self._buffer.close(self._stream)
            self._stream = None
            self._buffer = None

    def __init__(self, device_id: int, logger: LoggerLike):
        """
        __init__(device_id)
        """
        self.device_id = device_id
        self.logger = logger
        self._pool: MemoryResource = get_device_memory_resource(device_id)

    def memalloc_async(self, size: int, stream: Stream) -> MemoryPointer:
        buffer = allocate_from_mr(self._pool, size, stream, self.device_id, self.logger)
        return _RawCUDAMemoryManager._CUDACorePointer(buffer, size, stream)


_MEMORY_MANAGER: dict[str, type[BaseCUDAMemoryManager] | type[BaseCUDAMemoryManagerAsync]] = {
    "_raw": _RawCUDAMemoryManager,
    "cuda": _RawCUDAMemoryManager,
}


def lazy_load_cupy():
    global _MEMORY_MANAGER
    import cupy as cp

    from nvmath.internal.package_ifc_cupy import CupyPackage

    class _CupyCUDAMemoryManager(BaseCUDAMemoryManagerAsync):
        """
        CuPy device memory allocator.

        Args:
            device_id: The ID (int) of the device on which memory is to be allocated.
            logger (logging.Logger): Python Logger object.
        """

        def __init__(self, device_id: int, logger: LoggerLike):
            """
            __init__(device_id)
            """
            self.device_id = device_id
            self.logger = logger

        def memalloc_async(self, size: int, stream: Stream) -> MemoryPointer:
            stream_ptr = CUDAPackage.to_stream_pointer(stream)
            external = CupyPackage.create_external_stream(self.device_id, stream_ptr)
            stream_ctx = CupyPackage.to_stream_context(external)
            with utils.device_ctx(self.device_id), stream_ctx:
                cp_mem_ptr = cp.cuda.alloc(size)
                device_ptr = cp_mem_ptr.ptr

            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(
                    "_CupyCUDAMemoryManager (allocate memory): size = %d, ptr = %d, device_id = %d, stream = %s",
                    size,
                    device_ptr,
                    self.device_id,
                    stream,
                )

            def finalizer():
                # The cupy MemoryPointer object is RAII, so we keep a reference to it
                # until we don't need it anymore.
                nonlocal cp_mem_ptr, device_ptr
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug("_CupyCUDAMemoryManager (release memory): ptr = %d", device_ptr)
                del cp_mem_ptr

            return MemoryPointer(device_ptr, size, finalizer=finalizer)

        def _memalloc_native_assuming_contexts_set(self, size: int):
            """Return native CuPy ownership using the caller's device and stream."""
            return cp.cuda.alloc(size)

    _MEMORY_MANAGER["cupy"] = _CupyCUDAMemoryManager


def lazy_load_torch():
    global _MEMORY_MANAGER

    from torch.cuda import caching_allocator_alloc, caching_allocator_delete

    from nvmath.internal.package_ifc_torch import TorchPackage

    class _TorchCUDAMemoryManager(BaseCUDAMemoryManagerAsync):
        """
        Torch caching memory allocator.

        Args:
            device_id: The ID (int) of the device on which memory is to be allocated.
            logger (logging.Logger): Python Logger object.
        """

        def __init__(self, device_id: int, logger: LoggerLike):
            """
            __init__(device_id)
            """
            self.device_id = device_id
            self.logger = logger

        def memalloc_async(self, size: int, stream: Stream) -> MemoryPointer:
            torch_stream = TorchPackage.create_external_stream(self.device_id, CUDAPackage.to_stream_pointer(stream))
            device_ptr = caching_allocator_alloc(size, device=self.device_id, stream=torch_stream)

            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(
                    "_TorchCUDAMemoryManager (allocate memory): size = %d, ptr = %d, device_id = %d, stream = %s",
                    size,
                    device_ptr,
                    self.device_id,
                    stream,
                )

            def finalizer():
                nonlocal device_ptr, stream
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(
                        "_TorchCUDAMemoryManager (release memory): ptr = %d, device_id = %d, stream = %s",
                        device_ptr,
                        self.device_id,
                        stream,
                    )
                caching_allocator_delete(device_ptr)

            return MemoryPointer(device_ptr, size, finalizer=finalizer)

    _MEMORY_MANAGER["torch"] = _TorchCUDAMemoryManager
