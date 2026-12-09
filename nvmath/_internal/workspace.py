# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Reusable workspace buffer manager for stateful nvmath APIs.

A *workspace* is a non-operand scratch buffer the underlying library (cuBLASLt,
cuFFT, cuSparse, ...) requires for its ``execute`` step. ``Workspace`` manages the
lifecycle — allocation, reuse across calls, stream-ordered release, and exception
cleanup — so each stateful API doesn't have to.

The required size is recorded during ``plan()`` (via :meth:`Workspace.set_size`); the
buffer is allocated lazily on first use and reused on subsequent calls.

The allocator is pluggable. Choose one based on what kind of memory you need:

- :class:`BaseCUDAMemoryManager` — sync device pool (e.g. cupy, torch caching)
- :class:`BaseCUDAMemoryManagerAsync` — stream-aware device pool (e.g. CUDA async)
- :class:`_BaseCUDAMemoryManagerUnordered` — device pool that ignores streams entirely;
  ``Workspace`` syncs the compute event before releasing the buffer (e.g.
  ``NvshmemMemoryManager`` or ``HostMemoryManager``)
- :class:`cuda.core.MemoryResource` — covers both device and host memory
  (e.g. ``cuda.core.DeviceMemoryResource`` or ``cuda.core.PinnedMemoryResource``)

:meth:`Workspace.allocate_perhaps` is a context manager: the ``with`` block defines
the lifetime of the consumer's use of the buffer. On normal exit the buffer is kept
for reuse on the next call. On exception, any buffer this call allocated fresh is
released. The consumer never has to write an exception handler for the workspace.

Typical use::

    class Matmul:
        def __init__(self, ..., allocator, logger):
            self.workspace = Workspace(allocator, logger, label="matmul workspace")
            self.last_compute_event = None

        def plan(self, ...):
            ...
            self.workspace.set_size(required_bytes)

        def execute(self, *, release_workspace=False, stream_holder, ...):
            with self.workspace.allocate_perhaps(
                stream_holder, get_last_event=lambda: self.last_compute_event
            ) as ws:
                cublaslt.matmul(..., ws.raw_ptr, ws.size, ...)
                self.last_compute_event = stream_holder.obj.record()
                if release_workspace:
                    ws.release(self.last_compute_event)
                    # If the event is not managing the lifetime of other objects,
                    # null it to prevent a duplicate wait in self.free().
                    self.last_compute_event = None

        def free(self, ...):
            self.workspace.release(self.last_compute_event)
            self.last_compute_event = None
"""

__all__ = [
    "get_pinned_memory_resource",
    "HostMemoryManager",
    "MirroredWorkspace",
    "numpy_from_pointer",
    "Workspace",
    "WorkspaceAllocator",
]

import contextlib
import ctypes
import logging
import math
from collections.abc import Callable
from typing import TypeAlias, Union

import numpy as np
import numpy.typing as npt
from cuda.core import Buffer, Event, MemoryResource, Stream

from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal.utils import LoggerLike
from nvmath.internal import formatters, utils
from nvmath.internal._bindings import memcpy_async  # type: ignore[import-not-found]
from nvmath.internal.memory import get_legacy_pinned_memory_resource, get_pinned_async_memory_resource
from nvmath.internal.package_ifc import StreamHolder
from nvmath.memory import (
    BaseCUDAMemoryManager,
    BaseCUDAMemoryManagerAsync,
    MemoryPointer,
    _BaseCUDAMemoryManagerUnordered,
)

#: Alias for public ``allocator`` options.
WorkspaceAllocator: TypeAlias = Union[  # noqa: UP007 — keep wrapped; the `|` form exceeds the line limit
    BaseCUDAMemoryManager,
    BaseCUDAMemoryManagerAsync,
    MemoryResource,
]

_PROTOCOL_TYPE_ERROR_MESSAGE = (
    "The method 'memalloc' in the allocator object must conform to the interface in the 'BaseCUDAMemoryManager' protocol."
)


class Workspace:
    """Manages a CUDA scratch buffer with reuse, stream-ordered release, and
    exception cleanup.

    Args:
        allocator: A :class:`BaseCUDAMemoryManager`, :class:`BaseCUDAMemoryManagerAsync`,
            :class:`_BaseCUDAMemoryManagerUnordered`, or :class:`cuda.core.MemoryResource`.
            Use a ``MemoryResource`` (e.g. ``PinnedMemoryResource``) when you need a host
            buffer. Use :class:`_BaseCUDAMemoryManagerUnordered` when the allocator ignores
            streams entirely.
        logger: Logger for debug-level allocation/release messages.
        device_id: The CUDA device the workspace lives on. Optional — if omitted,
            it is read from ``allocator.device_id``. ``cuda.core.MemoryResource``
            declares this attribute in its protocol; the legacy
            ``BaseCUDAMemoryManager(Async)`` protocols don't, but every in-tree
            implementation exposes it as a convention. Pass this explicitly when
            the allocator can't supply it: a third-party legacy allocator that
            doesn't expose ``device_id``, or a pinned-only resource (e.g.
            ``LegacyPinnedMemoryResource``) whose ``device_id`` deliberately
            raises because pinned memory isn't bound to a specific GPU.
        label: Short noun for log messages (e.g. ``"matmul workspace"``).
        on_allocated: Optional callback invoked with the raw pointer right after a
            successful allocation, inside the device + stream context. Used by cuFFT
            to register the buffer with its handle via ``cufft.set_work_area``.
        try_no_context: If ``True``, allocation and release skip entering the device +
            stream context when the allocator supports it (built-in allocators providing
            ``_memalloc_native_assuming_contexts_set`` on the workspace device). Any other
            allocator silently keeps the default behavior of entering the context
            itself. Check :attr:`supports_no_context` for the outcome.

    Thread Safety:
        A :class:`Workspace` instance should only be used by its creating thread; it is not
        safe to use concurrently from multiple threads.
    """

    __slots__ = (
        # Public state (also annotated below for type checkers / docs).
        "ptr",
        "size",
        "allocated_size",
        "allocated_here",
        "stream",
        "supports_no_context",
        # Configuration cached from __init__.
        "_allocator",
        "_logger",
        "_label",
        "_on_allocated",
        "_get_ptr",
        "_ptr_is_buffer",
        "_has_unordered_free",
        "_is_device_accessible",
        "_device_id",
        # Transient per-call state set by allocate_perhaps, read by __enter__ /
        # __exit__, cleared back to None on __exit__.
        "_stream_holder",
        "_get_last_event",
    )

    ptr: MemoryPointer | Buffer | None
    """The owning buffer wrapper, or ``None`` when no buffer is held. Use
    :attr:`raw_ptr` to get the integer pointer for C bindings."""

    size: int
    """Bytes required by the current plan. Set via :meth:`set_size`."""

    allocated_size: int
    """Bytes currently held by :attr:`ptr`. May exceed :attr:`size` after a smaller plan
    (the held buffer is never shrunk)."""

    allocated_here: bool
    """``True`` iff the current :meth:`allocate_perhaps` ``with`` block allocated this
    buffer (rather than inheriting one from a previous call). Managed structurally by
    the context manager — consumers don't need to set or reset it themselves. Exposed
    for introspection."""

    stream: Stream | None
    """The stream the buffer was allocated on. Used by :meth:`release` to order
    freeing against the consumer's last compute event."""

    supports_no_context: bool
    """``True`` iff ``try_no_context`` took effect. The caller must then make the workspace
    device and the allocation stream current before entering :meth:`allocate_perhaps`."""

    def __init__(
        self,
        allocator: WorkspaceAllocator | _BaseCUDAMemoryManagerUnordered,
        logger: LoggerLike,
        *,
        device_id: int | None = None,
        label: str = "workspace",
        on_allocated: Callable[[int], None] | None = None,
        try_no_context: bool = False,
    ) -> None:
        self._allocator = allocator
        self._logger = logger
        self._label = label
        self._on_allocated = on_allocated

        # MemoryResource returns a Buffer; legacy allocators return a MemoryPointer.
        if isinstance(allocator, MemoryResource):
            self._get_ptr: Callable[..., int] = self._get_ptr_from_buffer
            self._ptr_is_buffer = True
        else:
            self._get_ptr = utils.get_ptr_from_memory_pointer
            self._ptr_is_buffer = False

        # An unordered allocator's free takes effect immediately, so the release has to be
        # ordered by blocking the host rather than by enqueuing a wait.
        # Equivalent to isinstance(allocator, _BaseCUDAMemoryManagerUnordered), as
        # memalloc_unordered is the protocol's only member, but much faster.
        self._has_unordered_free = hasattr(allocator, "memalloc_unordered")

        # Mirrors the allocator's is_device_accessible attribute. Absent the attribute, the
        # allocation is assumed to be device accessible. Drives whether allocate/release
        # enter the device + stream context.
        self._is_device_accessible = getattr(allocator, "is_device_accessible", True)

        # AttributeError covers third-party allocators that simply don't expose
        # device_id; RuntimeError covers cuda.core's LegacyPinnedMemoryResource,
        # whose property raises by design (pinned memory isn't bound to a GPU).
        if device_id is None:
            try:
                device_id = allocator.device_id  # type: ignore[union-attr]
            except (AttributeError, RuntimeError):
                device_id = None
        if self._is_device_accessible and device_id is None:
            raise TypeError(
                f"Workspace could not infer device_id from {type(allocator).__name__}: "
                "the allocator is device-accessible but has no usable 'device_id' attribute. "
                "Pass device_id=<int> to Workspace explicitly."
            )
        self._device_id: int | None = device_id
        # Only allocators implementing _memalloc_native_assuming_contexts_set can skip the
        # device + stream context.
        self.supports_no_context = (
            try_no_context
            and hasattr(allocator, "_memalloc_native_assuming_contexts_set")
            and getattr(allocator, "device_id", None) == device_id
        )

        self.ptr = None
        self.size = 0
        self.allocated_size = 0
        self.allocated_here = False
        self.stream = None
        # Transient per-call state set by allocate_perhaps and read by
        # __enter__ / __exit__. None outside an active `with` block.
        self._stream_holder: StreamHolder | None = None
        self._get_last_event: Callable[[], Event | None] | None = None

    @staticmethod
    def _get_ptr_from_buffer(buffer: Buffer) -> int:
        """Pointer extractor for ``MemoryResource``-backed buffers. The ``int()``
        cast unwraps cuda.core's ``CUdeviceptr`` (a typed alias of int)."""
        return int(buffer.handle)

    # ------------------------------------------------------------------ plan
    def set_size(self, size: int) -> None:
        """Record the size required by the current plan."""
        if size < 0:
            raise ValueError(f"Internal Error: Cannot allocate {self._label} of size {size} < 0.")
        self.size = size

    # ------------------------------------------------------------ allocation
    def allocate_perhaps(
        self,
        stream_holder: StreamHolder | None,
        *,
        get_last_event: Callable[[], Event | None] | None,
    ) -> "Workspace":
        """Acquire the workspace buffer for the duration of a ``with`` block.

        On entry, the buffer is either reused (if it's already at least :attr:`size` bytes)
        or freshly allocated. If the held buffer is too small, it is released first — with a
        stream wait against ``get_last_event()`` to order the free against any pending
        compute on the prior buffer — and then a fresh buffer is allocated.

        Inside the block, read :attr:`raw_ptr` and :attr:`size` to plumb into a C binding,
        and optionally call :meth:`release` to free the buffer mid-scope.

        On normal exit, the buffer is kept for reuse on the next call. On exception, if this
        call allocated a fresh buffer it is released — again with a stream wait against
        ``get_last_event()``. The consumer doesn't write an exception handler.

        Host-only mode (no CUDA driver required): when the allocator's
        ``is_device_accessible`` attribute is ``False``, Workspace skips the device + stream
        context entirely. ``stream_holder`` is ignored in this mode and may be ``None``; the
        allocator is invoked with no stream (``None`` to a ``MemoryResource``, or simply not
        passed to an unordered allocator's ``memalloc_unordered``). Pinned memory
        (``PinnedMemoryResource``) is *device-accessible* — it needs the stream for ordered
        close and goes through the device path even though its ``device_id`` is ``-1``.

        Args:
            stream_holder: The stream the workspace is allocated on. May be ``None``
                only when the allocator is a host-only ``MemoryResource``.

            get_last_event: A callable returning the consumer's current
                ``last_compute_event``. Called at ``__enter__`` time on the grow path (when
                a held buffer is too small) and at ``__exit__`` time on the exception path.
                Late-binding via callable lets the consumer assign a fresh event inside the
                block and have the next ``__enter__`` see it. Required whenever the held
                buffer may have pending compute (both device-only and host-accessible
                workspaces): the released buffer is stream-waited against this event before
                its (stream-ordered) close. May be ``None`` for workspaces guaranteed to be
                quiescent at the relevant call sites.

        Returns:
            self: A reference to this :class:`Workspace`. The Workspace is its own context
                manager — the ``with`` statement calls ``__enter__`` to perform allocation
                and ``__exit__`` to handle cleanup.
        """
        # NOTE: get_last_event is required so that human developers must think about
        # using this parameter.
        # Stash transient per-call params for __enter__ / __exit__ to read.
        # Workspace is its own context manager (rather than returning a separate
        # scope object) to avoid the per-call Python object alloc on the hot path.
        # Safe because allocate_perhaps is documented as not reentrant — the
        # __enter__ check on allocated_here would catch any nested misuse.
        self._stream_holder = stream_holder
        self._get_last_event = get_last_event
        return self

    def __enter__(self) -> "Workspace":
        if self.allocated_here:
            raise RuntimeError(
                "Workspace.allocate_perhaps is reusable but not reentrant: allocated_here was "
                "True on entry, meaning a prior `with` block didn't exit through __exit__ "
                "(consumer bypassed the `with` statement or caught and suppressed the exit-path)."
            )

        gle = self._get_last_event

        # Grow-path cleanup: a held buffer that's too small must be released before the
        # fresh allocation overwrites self.ptr — otherwise the old Buffer's __del__ runs
        # unordered against any pending compute that was still reading it. release()
        # handles the stream wait, the stream-ordered close(), and clears all
        # post-release state, leaving the fresh-alloc dispatch with a clean slate.
        if self.ptr is not None and self.allocated_size < self.size:
            self.release(gle() if gle is not None else None)

        # Allocation with rollback: drop any partial state if _allocate_perhaps raises.
        try:
            if self.supports_no_context:
                self._allocate_perhaps_assuming_contexts_set(self._stream_holder)
            else:
                self._allocate_perhaps(self._stream_holder)
        except BaseException:
            self.ptr = None
            self.allocated_size = 0
            self.allocated_here = False
            self.stream = None
            raise

        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if exc_type is not None and self.allocated_here:
            gle = self._get_last_event
            self.release(gle() if gle is not None else None)
        self.allocated_here = False
        # Drop transient per-call refs — they don't outlive the with-block.
        self._stream_holder = None
        self._get_last_event = None

    def _allocate_perhaps(self, stream_holder: StreamHolder | None) -> None:
        """Internal — perform the allocation (or reuse short-circuit). Called from
        the :meth:`allocate_perhaps` context manager's ``__enter__``.

        Implementation notes:

        - The legacy ``BaseCUDAMemoryManager(Async)`` 0-byte fast path produces a
          ``MemoryPointer(0, 0, ...)`` sentinel rather than calling ``memalloc(0)``,
          since concrete implementations don't uniformly support zero-byte
          allocations. ``MemoryResource.allocate(0)`` is well-defined and used
          directly.
        - The ``on_allocated`` hook fires from inside the device+stream context so
          it sees the right active context — and only on real allocations, never on
          reuse or the 0-byte fast path.
        """
        if self.ptr is not None and self.allocated_size >= self.size:
            return

        log_debug = self._logger.isEnabledFor(logging.DEBUG)

        # Host-only allocators (HostMemoryManager and similar) skip the device + stream
        # context to keep Workspace usable without a CUDA driver/device; stream_holder is
        # ignored in that mode.
        device_cm: contextlib.AbstractContextManager[object]
        stream_cm: contextlib.AbstractContextManager[object]
        stream_obj: Stream | None
        if self._is_device_accessible:
            if stream_holder is None:
                raise TypeError(
                    "Workspace.allocate_perhaps requires stream_holder for device-accessible allocators (got None)."
                )
            # __init__ validates this invariant; assertion narrows int | None for mypy.
            assert self._device_id is not None
            device_cm = utils.device_ctx(self._device_id)
            stream_cm = stream_holder.ctx
            stream_obj = stream_holder.obj
        else:
            device_cm = contextlib.nullcontext()
            stream_cm = contextlib.nullcontext()
            stream_obj = None

        if log_debug:
            self._logger.debug("Allocating %s...", self._label)
        if self.size == 0 and not isinstance(self._allocator, MemoryResource):
            self.ptr = MemoryPointer(0, 0, finalizer=None)
            self.allocated_here = True
        else:
            with device_cm, stream_cm:
                try:
                    if isinstance(self._allocator, MemoryResource):
                        self.ptr = self._allocator.allocate(self.size, stream=stream_obj)
                    elif isinstance(self._allocator, BaseCUDAMemoryManagerAsync):
                        self.ptr = self._allocator.memalloc_async(self.size, stream_obj)
                    elif isinstance(self._allocator, _BaseCUDAMemoryManagerUnordered):
                        self.ptr = self._allocator.memalloc_unordered(self.size)
                    else:
                        self.ptr = self._allocator.memalloc(self.size)
                    self.allocated_here = True
                except TypeError as e:
                    raise TypeError(_PROTOCOL_TYPE_ERROR_MESSAGE) from e
                if self._on_allocated is not None:
                    self._on_allocated(self._get_ptr(self.ptr))

        self.allocated_size = self.size
        self.stream = stream_obj
        # %-formatting defers MemoryStr(...) __str__ until the logger emits.
        if log_debug:
            self._logger.debug(
                "Finished allocating %s of size %s in the context of stream %s.",
                self._label,
                formatters.MemoryStr(self.size),
                self.stream,
            )

    def _allocate_perhaps_assuming_contexts_set(self, stream_holder: StreamHolder | None) -> None:
        """Internal — :meth:`_allocate_perhaps` for :attr:`supports_no_context`. Called from
        :meth:`__enter__` with the workspace device and ``stream_holder``'s stream already
        current, so the native allocation and the ``on_allocated`` hook run without
        entering them again.
        """
        if self.ptr is not None and self.allocated_size >= self.size:
            return
        assert stream_holder is not None

        log_debug = self._logger.isEnabledFor(logging.DEBUG)
        if log_debug:
            self._logger.debug("Allocating %s...", self._label)
        if self.size == 0:
            self.ptr = MemoryPointer(0, 0, finalizer=None)
            self.allocated_here = True
        else:
            self.ptr = self._allocator._memalloc_native_assuming_contexts_set(self.size)  # type: ignore[union-attr]
            self.allocated_here = True
            if self._on_allocated is not None:
                self._on_allocated(self._get_ptr(self.ptr))

        self.allocated_size = self.size
        self.stream = stream_holder.obj
        if log_debug:
            self._logger.debug(
                "Finished allocating %s of size %s in the context of stream %s.",
                self._label,
                formatters.MemoryStr(self.size),
                self.stream,
            )

    # ------------------------------------------------------------- free path
    def _call_buffer_close(self) -> None:
        self.ptr.close(self.stream)  # type: ignore[union-attr]

    def _call_ptr_free(self) -> None:
        # MemoryPointer.free() is technically not part of the BaseCUDAMemoryManager protocol
        if (free := getattr(self.ptr, "free", None)) is not None:
            free()

    def _wait_last_event(self, last_compute_event: Event | None) -> None:
        if self.stream is not None and last_compute_event is not None:
            self.stream.wait(last_compute_event)

    def _sync_last_event(self, last_compute_event: Event | None) -> None:
        # There is a special case for allocated_size == 0 iff the allocator is not
        # MemoryResource. See _allocate_perhaps().
        if last_compute_event is None or self.allocated_size == 0:
            return
        last_compute_event.sync()

    def _release_assuming_contexts_set(self, last_compute_event: Event | None) -> None:
        """Internal — :meth:`release` for :attr:`supports_no_context`. The native allocation
        frees itself when its last reference is dropped and the 0-byte sentinel has no
        finalizer, so no device context is needed.
        """
        self._wait_last_event(last_compute_event)
        self.ptr = None
        self.allocated_size = 0
        self.allocated_here = False
        self.stream = None
        if self._logger.isEnabledFor(logging.DEBUG):
            self._logger.debug("[release] %s released.", self._label)

    def release(self, last_compute_event: Event | None) -> None:
        """Wait for pending compute and free the buffer.

        Call this explicitly inside an :meth:`allocate_perhaps` ``with`` block
        (e.g. when ``release_workspace=True``) to free the buffer mid-scope. On the
        exception path the context manager calls this internally if the buffer is
        still held; consumers don't need to.

        Safe to call when no buffer is held — it's a no-op, so a redundant second
        release doesn't pay for a stream wait. After a successful release, null
        your ``last_compute_event`` slot so a subsequent release doesn't re-wait
        on a stale event.

        .. important:: This is a buffer-release operation, not a standalone event-sync
            primitive. If no buffer is held, the method returns immediately and
            ``last_compute_event`` is not waited on. For a standalone event sync, call
            ``stream.wait(event)`` directly.
        """
        # NOTE: last_compute_event is required so that human developers must think about
        # using this parameter.
        if self.ptr is None:
            return
        if self.supports_no_context:
            self._release_assuming_contexts_set(last_compute_event)
            return
        if self._has_unordered_free:
            self._sync_last_event(last_compute_event)
        else:
            self._wait_last_event(last_compute_event)
        device_cm: contextlib.AbstractContextManager[object]
        if self._is_device_accessible:
            assert self._device_id is not None
            device_cm = utils.device_ctx(self._device_id)
        else:
            device_cm = contextlib.nullcontext()
        with device_cm:
            try:
                if self._ptr_is_buffer:
                    self._call_buffer_close()
                else:
                    self._call_ptr_free()
            finally:
                # The free either happened or raised. Either way, the buffer is no longer
                # ours, so clear the state.
                self.ptr = None
                self.allocated_size = 0
                self.allocated_here = False
                self.stream = None
        if self._logger.isEnabledFor(logging.DEBUG):
            self._logger.debug("[release] %s released.", self._label)

    # ------------------------------------------------------- pointer plumbing
    @property
    def raw_ptr(self) -> int:
        """Raw integer pointer for plumbing into C bindings.

        Raises :class:`AttributeError` if no buffer is held (called outside a ``with``
        block, or after :meth:`release`). For the legacy 0-byte fast path returns
        ``0`` — if a null device pointer is unsuitable downstream, also branch on
        :attr:`size` being ``0``.
        """
        return self._get_ptr(self.ptr)


class HostMemoryManager(_BaseCUDAMemoryManagerUnordered):
    """
    Pageable (non-pinned) host memory allocator backed by :func:`numpy.empty`.

    Does not construct or touch any ``cuda.core`` type, so it is safe to use in
    environments with no CUDA driver/device available (CPU-only execution, or
    pure-host scratch space alongside a device workspace).

    Args:
        logger (logging.Logger): Python Logger object.
    """

    is_device_accessible = False
    device_id = -1

    def __init__(self, logger: LoggerLike | None = None):
        self.logger = logger

    def memalloc_unordered(self, size: int) -> MemoryPointer:
        arr = np.empty(size, dtype=np.uint8)
        device_ptr = get_numpy_ndarray_ptr(arr)

        if self.logger is not None and self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(
                "HostMemoryManager (allocate memory): size = %d, ptr = %d",
                size,
                device_ptr,
            )

        def finalizer():
            nonlocal arr
            if self.logger is not None and self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug("HostMemoryManager (release memory): ptr = %d", device_ptr)
            del arr

        return MemoryPointer(device_ptr, size, finalizer=finalizer)


def get_pinned_memory_resource(device_id: int) -> MemoryResource:
    """
    Use host pinned cuda asynchronous memory pool (via cuda.core.PinnedMemoryResource)
    if available, otherwise use legacy pinned memory resource
    (via cuda.core.LegacyPinnedMemoryResource).
    """
    mr = get_pinned_async_memory_resource(device_id)
    if mr is None:
        mr = get_legacy_pinned_memory_resource(device_id)
    return mr


def numpy_from_pointer(ptr: int, shape: int | tuple[int, ...], dtype: npt.DTypeLike) -> np.ndarray:
    """Wrap a raw host pointer as a zero-copy, writable NumPy view.

    Reinterprets ``prod(shape) * dtype.itemsize`` bytes at ``ptr`` as a numpy array that
    *aliases* that memory — no copy.

    .. warning::
        This helper function is for internal use only: a view of :class:`Workspace` memory
        must not be returned to the user.

    Args:
        ptr: Integer address of host memory valid for at least
            ``prod(shape) * dtype.itemsize`` bytes.

        shape: An int or tuple of ints.

        dtype: Anything :class:`numpy.dtype` accepts (name, type, ``np.dtype``, or
            structured dtype).

    Returns:
        A writable ndarray VIEW of ``ptr``. It does **not** keep the underlying allocation
        alive.

    .. important::
        The view aliases memory this function does not own. It is valid only while that
        buffer is alive.
    """
    dt: np.dtype = np.dtype(dtype)
    shape_t: tuple[int, ...] = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
    nbytes = math.prod(shape_t) * dt.itemsize
    # c_byte buffer over the raw address (owns nothing), exposed through a memoryview so
    # frombuffer produces a writable, zero-copy view (sized to nbytes, so frombuffer's
    # element count is implied). Avoids np.ctypeslib.as_ctypes_type, which raises on
    # complex128 / structured dtypes.
    buffer = memoryview((ctypes.c_byte * nbytes).from_address(ptr))
    return np.frombuffer(buffer, dtype=dt).reshape(shape_t)


class MirroredWorkspace:
    """Composes a host-pinned :class:`Workspace` with a device :class:`Workspace` so
    consumers can fill bytes on the host, copy them to device for kernel use, and
    (optionally) copy results back. Both halves share a single :attr:`size` and an atomic
    alloc/release lifecycle.

    Use this when a CUDA library API expects a small device buffer whose contents are
    produced on the host (e.g. a parameter struct), or when a kernel writes a status word
    the host must read back. Prefer plain :class:`Workspace` with a
    :class:`cuda.core.ManagedMemoryResource` when unified-memory auto-migration is
    acceptable; prefer hand-rolled pair management when the two halves need different sizes
    or non-mirrored allocators.

    Args:
        host_allocator: A :class:`cuda.core.MemoryResource` with
            ``is_host_accessible=True`` (e.g. ``PinnedMemoryResource``). The host-accessible
            flag is what makes :attr:`raw_ptr_host` safe to dereference from CPU code.

            .. warning::
                The host_allocator must return Pinned (page-locked host memory) in order for
                :meth:`copy_to_host` and :meth:`copy_to_device` to be asynchronous.

        device_allocator: Anything :class:`Workspace` accepts:
            :class:`BaseCUDAMemoryManager`, :class:`BaseCUDAMemoryManagerAsync`,
            :class:`_BaseCUDAMemoryManagerUnordered`, or a device-side
            :class:`cuda.core.MemoryResource`.

        logger: Logger forwarded to both halves.

        device_id: The CUDA device the device half lives on. Passed through to both inner
            :class:`Workspace` instances explicitly so host allocators whose ``device_id``
            property raises (e.g. ``LegacyPinnedMemoryResource``) still work.

        label: Short noun used in log messages; the two halves get
            ``"{label} (host)"`` / ``"{label} (device)"``.

        on_allocated_host: Optional callback invoked with the host raw pointer immediately
            after a successful host allocation. Mirrors :class:`Workspace.on_allocated`.

        on_allocated_device: Optional callback invoked with the device raw pointer.

    Raises:
        ValueError: If ``host_allocator`` is not a :class:`cuda.core.MemoryResource` or is
            not host-accessible.

    Thread Safety:
        Same as ``Workspace`` thread safety: a :class:`MirroredWorkspace` instance should
        only be used by its creating thread; it is not safe to use concurrently from
        multiple threads.

    Semantics:
        The consumer is responsible for correctly stream-ordering every call to this API. It
        follows the Stateful API semantics of one-stream-at-a-time. i.e. a consumer using
        more than one stream must connect them itself.

        Use :attr:`last_copy_event` to check whether calls to :meth:`copy_to_host` and
        :meth:`copy_to_device` have completed before reading/writing to
        :attr:`raw_ptr_host`.
    """

    __slots__ = ("_host", "_device", "last_copy_event")

    last_copy_event: Event | None
    """
    An :class:`cuda.core.Event` recorded after the most recent call to :meth:`copy_to_host`
    or :meth:`copy_to_device`. May be None.
    """

    def __init__(
        self,
        host_allocator: MemoryResource,
        device_allocator: WorkspaceAllocator | _BaseCUDAMemoryManagerUnordered,
        logger: LoggerLike,
        *,
        device_id: int,
        label: str = "mirrored workspace",
        on_allocated_host: Callable[[int], None] | None = None,
        on_allocated_device: Callable[[int], None] | None = None,
    ) -> None:
        # The host-accessible invariant is what lets copy_to_host / copy_to_device safely
        # use the host-side pointer. Validating at construction (rather than first sync)
        # gives the caller a fail-fast signal at the configuration site.
        if not isinstance(host_allocator, MemoryResource) or not host_allocator.is_host_accessible:
            raise ValueError(
                "host_allocator must be a cuda.core.MemoryResource with is_host_accessible=True (e.g. PinnedMemoryResource)."
            )
        self._host = Workspace(
            host_allocator,
            logger,
            device_id=device_id,
            label=f"{label} (host)",
            on_allocated=on_allocated_host,
        )
        self._device = Workspace(
            device_allocator,
            logger,
            device_id=device_id,
            label=f"{label} (device)",
            on_allocated=on_allocated_device,
        )
        # Event recorded after the most-recent copy that touched the host buffer (either
        # direction). None means no copy is pending.
        self.last_copy_event: Event | None = None

    # ------------------------------------------------------------------ plan
    def set_size(self, size: int) -> None:
        """Mirror ``size`` to both halves (the host/device buffers stay equally sized)."""
        self._host.set_size(size)
        self._device.set_size(size)

    # ------------------------------------------------------------ allocation
    def allocate_perhaps(
        self,
        stream_holder: StreamHolder,
        *,
        get_last_event: Callable[[], Event | None] | None,
    ) -> "MirroredWorkspace":
        """Acquire the workspace buffer for the duration of a ``with`` block.

        On entry, the buffer is either reused (if already at least :attr:`size` bytes) or
        freshly allocated. If the held buffer is too small, it is released first — with a
        stream wait against ``get_last_event()`` to order the free against any pending
        compute on the prior buffer — and then a fresh buffer is allocated.

        Inside the block, read :attr:`raw_ptr_host`, :attr:`raw_ptr_device`, and
        :attr:`size` to plumb into a C binding, and optionally call :meth:`release` to
        free the buffer mid-scope.

        On normal exit the buffer is kept for reuse on the next call. On exception, if this
        call allocated a fresh buffer it is released — again with a stream wait against
        ``get_last_event()``. The consumer doesn't write an exception handler.

        Args:
            stream_holder: The stream the workspace is allocated on.

            get_last_event: A callable returning the consumer's current
                ``last_compute_event``. Called at ``__enter__`` time on the grow path (when
                a held buffer is too small) and at ``__exit__`` time on the exception path.
                Late-binding via callable lets the consumer assign a fresh event inside the
                block and have the next ``__enter__`` see it. Required whenever the held
                buffer may have pending compute: the released buffer is stream-waited
                against this event before its (stream-ordered) close. May be ``None`` for
                workspaces guaranteed to be quiescent at the relevant call sites.

        Returns:
            self: A reference to this :class:`MirroredWorkspace`. The instance is its own
                context manager — the ``with`` statement calls ``__enter__`` to perform
                allocation and ``__exit__`` to handle cleanup.
        """
        self._device.allocate_perhaps(stream_holder, get_last_event=get_last_event)
        self._host.allocate_perhaps(stream_holder, get_last_event=get_last_event)
        return self

    def __enter__(self) -> "MirroredWorkspace":
        # Device first; host second. If host __enter__ raises (e.g. OOM), trip device's
        # exception-release path so the orphaned device buffer doesn't leak. Device is
        # issued first so that if cudaMallocAsync returns before pool management completes,
        # the host's pinned allocation (which blocks the CPU) can overlap with it.
        # Workspace.__exit__ only checks truthiness of exc_type to decide whether to
        # release, so passing the BaseException class itself is sufficient — no need to
        # synthesize a real traceback.
        self._device.__enter__()
        try:
            self._host.__enter__()
        except BaseException:
            self._device.__exit__(BaseException, BaseException(), None)
            raise
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        # Reverse-order exit (host before device); each inner Workspace handles its own
        # release-on-exception.
        try:
            self._host.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._device.__exit__(exc_type, exc_val, exc_tb)
            # On the exception path the inner halves release their buffers, so a pending
            # copy event would reference freed memory — drop it. On normal exit the buffers
            # are kept for reuse, so the event must survive: the next raw_ptr_host still has
            # to wait on it.
            if exc_type is not None:
                self.last_copy_event = None

    # ----------------------------------------------------------------- copy
    def copy_to_device(self, stream_holder: StreamHolder) -> Event | None:
        """Enqueue a host → device copy on the provided stream.

        Skipped at ``size == 0``. The copy is async on the stream if host buffer is pinned
        memory.

        Returns:
            A new event recorded to the stream after the copy operation.

        """
        if self._device.size == 0:
            return None
        memcpy_async(
            self._device.raw_ptr,
            self._host.raw_ptr,
            self._device.size,
            stream_holder.ptr,
        )
        # Record after the copy so waiting on this event guarantees the copy has retired.
        self.last_copy_event = stream_holder.obj.record()
        return self.last_copy_event

    def copy_to_host(self, stream_holder: StreamHolder) -> Event | None:
        """Enqueue a device → host copy on the provided stream.

        Skipped at ``size == 0``. The copy is async on the stream if host buffer is pinned
        memory.

        Returns:
            A new event recorded to the stream after the copy operation.

        """
        if self._device.size == 0:
            return None
        memcpy_async(
            self._host.raw_ptr,
            self._device.raw_ptr,
            self._device.size,
            stream_holder.ptr,
        )
        # Record after the copy so waiting on this event guarantees the copy has retired.
        self.last_copy_event = stream_holder.obj.record()
        return self.last_copy_event

    # ------------------------------------------------------------- free path
    def release(self, last_compute_event: Event | None) -> None:
        """Wait for pending compute and free the buffer.

        Call this explicitly inside an :meth:`allocate_perhaps` ``with`` block (e.g. when
        ``release_workspace=True``) to free the buffer mid-scope. On the exception path the
        context manager calls this internally if the buffer is still held; consumers don't
        need to.

        Safe to call when no buffer is held — it's a no-op, so a redundant second release
        doesn't pay for a stream wait. After a successful release, null your
        ``last_compute_event`` slot so a subsequent release doesn't re-wait on a stale
        event.

        .. important:: This is a buffer-release operation, not a standalone event-sync
            primitive. If no buffer is held, the method returns immediately and
            ``last_compute_event`` is not waited on. For a standalone event sync, call
            ``stream.wait(event)`` directly.

        .. important::
            ``last_compute_event`` must be also be stream-ordered after any calls to
            :meth:`copy_to_host` or :meth`copy_to_device`.

        """
        self._device.release(last_compute_event)
        self._host.release(last_compute_event)
        self.last_copy_event = None

    # ------------------------------------------------------- pointer plumbing
    @property
    def raw_ptr_host(self) -> int:
        """Raw integer pointer to the host buffer."""
        return self._host.raw_ptr

    @property
    def raw_ptr_device(self) -> int:
        """Raw integer pointer to the device buffer."""
        return self._device.raw_ptr

    @property
    def size(self) -> int:
        """Bytes required by the current plan. Set via :meth:`set_size`."""
        return self._device.size
