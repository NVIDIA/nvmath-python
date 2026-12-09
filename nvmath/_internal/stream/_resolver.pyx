# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# cython: language_level=3
# cython: freethreading_compatible=True

"""
Cython implementation of :class:`StatefulCudaStreamResolver`,
re-exported from :mod:`nvmath._internal.stream.resolution`, which is
where callers should import it from and where the resolution
semantics are documented.

Intended for Python callers only for now. With no ``.pxd`` and no ``cdef``
entry point, a Cython caller would gain nothing over a Python one.
Typing lives in the ``.pyi`` stub.
"""

cimport cython

import threading

from nvmath._internal.stream._impl import get_resolver


class _Missing:
    """Type of the sentinel used in the identity slots of
    StatefulCudaStreamResolver so that ``is``-comparison in
    cannot accidentally match a user-supplied ``None`` or ``int``.
    """

    __slots__ = ()


_MISSING = _Missing()


class _ThreadLocalIdentitySlots(threading.local):
    # Per-thread storage for the 2-slot identity fast path:
    # the recent/prev shuffle in ``__call__`` is non-atomic,
    # so per-thread slots let it run lock-free without racing
    # (see resolution.py, Thread safety). Module-level rather than
    # nested in the class below because Cython has no nested classes
    # inside a ``cdef class``.
    def __init__(self):
        self.recent_stream = _MISSING
        self.recent_holder = None
        self.prev_stream = _MISSING
        self.prev_holder = None


# No pickling support for now: an instance holds a bound method
# into a process-local resolver and a ``threading.local``.
@cython.final
@cython.auto_pickle(False)
cdef class StatefulCudaStreamResolver:
    """
    Per-instance 2-slot identity cache in front of the
    per-``(device_id, package)`` stream resolver.

    Designed for code that resolves streams repeatedly against the same
    ``(device_id, package)`` -- typically stateful APIs whose every operation
    resolves a stream. Repeated calls with the same wrapper short-circuit via
    ``is``-compare (no ptr extraction, package check, or cache lookup). The two
    most recently seen wrappers stay resident (insertion-ordered eviction),
    covering the common patterns: one hot wrapper, or two alternated (double
    buffering).

    For callers that resolve only occasionally, prefer
    :func:`~nvmath._internal.stream.resolution.get_or_create_stream`, which
    shares the same underlying resolver but skips the identity slots a
    stateful instance would carry.

    The ``stream`` argument is interpreted per the *Resolution semantics*
    section of the :mod:`~nvmath._internal.stream.resolution` docstring; this
    class only adds the 2-slot identity fast path on top.

    Examples
    --------
    Resolve a few stream inputs against a torch-bound resolver::

        import torch
        from nvmath._internal.stream.resolution import StatefulCudaStreamResolver

        resolver = StatefulCudaStreamResolver("torch", 0)

        holder = resolver(None)  # current torch stream
        stream = torch.cuda.Stream(device=0)
        holder = resolver(stream)  # explicit wrapper
        holder = resolver(stream.cuda_stream)  # raw cudaStream_t

    Hot-path pattern the class is optimized for: the same wrapper on
    every call hits the recent slot with no ptr extraction and no cache
    lookup::

        for _ in range(N):
            holder = resolver(stream)  # O(1) `is`-compare

    On cupy, ``resolver(None)`` inside a stream context returns a holder
    for the active stream::

        import cupy as cp

        resolver = StatefulCudaStreamResolver("cupy", 0)
        stream = cp.cuda.Stream()
        with stream:
            holder = resolver(None)  # holder.ptr == stream.ptr

    .. note::

       :meth:`__call__` is thread-safe: the inner resolver uses
       lock-protected holder caches, and the 2-slot fast path is
       thread-local.
    """

    # Bound __call__ method of the per-(device, package) inner resolver.
    # ``public`` because used in tests
    cdef public object _inner_resolve
    # Bound resolve_current of the inner resolver, for the ``None`` path when
    # there is no pinned holder. Taking no argument, it is cheaper to call than
    # ``_inner_resolve(None)``, and it skips the pinned check already done here.
    cdef object _inner_resolve_none
    # Pinned ``stream is None`` holder
    cdef object _pinned_none_holder
    # Thread-local 2-slot identity cache for explicit wrappers. Untyped
    # because a ``threading.local`` subclass cannot be an extension type.
    cdef object _identity_slots

    def __init__(self, package: str, device_id: int):
        """
        Parameters
        ----------
        package
            One of ``"torch"``, ``"cupy"``, ``"cuda"``.
        device_id
            Non-negative CUDA device ordinal the resolver is bound to.
        """
        inner = get_resolver(device_id, package)
        self._inner_resolve = inner.__call__
        self._inner_resolve_none = inner.resolve_current
        self._pinned_none_holder = inner.pinned_none_holder
        self._identity_slots = _ThreadLocalIdentitySlots()

    def __call__(self, stream=None):
        """
        Resolve ``stream`` to a :class:`StreamHolder` for the resolver's
        bound ``(device_id, package)``.

        The ``stream`` argument is interpreted per the *Resolution
        semantics* section of the
        :mod:`~nvmath._internal.stream.resolution` docstring, identical to
        :func:`~nvmath._internal.stream.resolution.get_or_create_stream`.
        This wrapper adds one extra fast path in front: an identity-keyed
        2-slot cache over explicit wrappers. Repeats with the same wrapper
        short-circuit via ``is``-compare, with no ptr extraction, no
        ``infer_object_package`` check, and no cache lookup. Other inputs
        (raw ``int``, ``None``, new wrapper) fall through to the inner
        resolver.
        """
        # (1) ``None``: pinned holder on constant-ptr backends, else delegate.
        # Kept here so the cuda fast path costs one attribute read.
        if stream is None:
            # Intentionally avoid walrus: here the struct
            # read is cheaper than owning a local reference.
            if self._pinned_none_holder is not None:
                return self._pinned_none_holder
            return self._inner_resolve_none()

        # (2) Identity fast path: if this exact wrapper was seen recently on
        # this thread, return without ptr extraction or a cache lookup. Slots
        # live in a ``threading.local`` (per-thread, so concurrent calls are
        # safe); reading ``__dict__`` once also runs its ``__init__`` on first
        # use. Neither slot is promoted on a hit, so eviction stays
        # insertion-ordered (see (4)); a miss just re-hits the inner cache.
        cdef dict tl_slots = self._identity_slots.__dict__
        recent_stream = tl_slots["recent_stream"]
        if stream is recent_stream:
            return tl_slots["recent_holder"]
        if stream is tl_slots["prev_stream"]:
            return tl_slots["prev_holder"]

        # (3) Raw ``int`` and slot-miss wrappers fall through to the inner
        # resolver (dispatches to the right ``@lru_cache`` factory).
        holder = self._inner_resolve(stream)

        # (4) Store a slot-miss wrapper in this thread's slots (shift ``recent``
        # -> ``prev``, drop old ``prev``: insertion-ordered, keyed by identity).
        # Ints are skipped: the value-keyed inner cache already serves any
        # repeated handle, so a slot would mostly evict a reusable wrapper.
        if not isinstance(stream, int):
            tl_slots["prev_stream"] = recent_stream
            tl_slots["prev_holder"] = tl_slots["recent_holder"]
            tl_slots["recent_stream"] = stream
            tl_slots["recent_holder"] = holder
        return holder
