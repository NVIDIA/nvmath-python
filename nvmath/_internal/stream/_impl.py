# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Private implementation of stream resolution: holder caches (bottom layer) and
per-``(device_id, package)`` resolvers (middle layer).

Bottom layer -- holder caches
    Per-``(device_id, package)`` triples of ``@lru_cache``-decorated
    :class:`StreamHolder` factories, mapping a stream key (a raw pointer or
    a package stream wrapper) to the canonical holder. Built by
    :func:`make_stream_holder_caches` and owned by the resolver that
    requests them; plain caches with no resolution rules.

Middle layer -- resolvers
    :class:`CudaStreamResolver` wraps a bottom-layer triple with nvmath's
    resolution rules. One resolver per ``(device_id, package)``, obtained via
    :func:`get_resolver`.

The *semantics* these layers implement -- how ``None`` / ``int`` / wrapper
inputs are resolved, stream lifetime, and thread-relative vs. thread-absolute
behavior -- are specified once in :mod:`nvmath._internal.stream.resolution`,
the single source of truth. This module documents only the layering and the
concurrency mechanism that realize them.

Thread safety
-------------
Safe to use from multiple threads; the mechanism lives with the symbols that
implement it. See :func:`get_resolver` for the double-checked-locking registry
(each ``(device_id, package)`` resolver, and the holder-cache triple it builds,
is constructed once) and :class:`CudaStreamResolver` for why a concurrent
first-miss may benignly double-construct a single holder.

Private module. The public entry points live in
:mod:`nvmath._internal.stream.resolution` -- import from there instead.
Symbols here carry no leading underscore: the module name already marks
the whole namespace as private.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import lru_cache

from nvmath.internal import package_wrapper
from nvmath.internal.package_ifc import AnyStream, StreamHolder
from nvmath.internal.utils import infer_object_package

# =============================================================================
# Bottom layer — Holder caches
# =============================================================================

HolderFactories = tuple[
    Callable[[int], StreamHolder],
    Callable[[object], StreamHolder],
    Callable[[int], StreamHolder],
]


def make_stream_holder_caches(device_id: int, package: str) -> HolderFactories:
    """
    Build the triple of ``@lru_cache``-decorated :class:`StreamHolder`
    factories used internally by :class:`CudaStreamResolver` for a
    single ``(device_id, package)``.

    Each factory in the triple covers a different input shape; see the
    individual factories' docstrings for the caching strategy.

    Args:
        device_id: CUDA device ordinal the factories operate on.
        package: Backend whose stream interface the factories bind to.
            One of ``"torch"``, ``"cupy"``, ``"cuda"``.

    Returns:
        A triple ``(external_factory, wrapper_factory, current_factory)``
        in this order.

    Keeping *current* separate from *external* / *wrapper* serves both
    correctness and perf:

    Correctness: on torch < 2.7,
    :meth:`Package.create_external_stream` with ``ptr=0`` silently
    returns a fresh pooled stream instead of wrapping the legacy
    default stream (handle ``0``); if the factories shared one cache,
    the buggy external result for ``ptr=0`` would pollute the
    current-stream lookup. Torch >= 2.7 fixes the constructor, so the
    bug is contained either way.

    Perf: *current* is keyed by the raw current-stream ``ptr``
    (obtained from :meth:`Package.get_current_stream_ptr`, a cheap
    C-level getter on torch / cupy), while wrapper is keyed by the
    stream wrapper object itself. Routing the ``None`` path through
    wrapper would force every call to allocate a fresh
    ``torch.cuda.current_stream(...)`` wrapper just to key the cache,
    even on a hit. Keeping current lets the ``None`` fast path stay
    entirely on the raw-ptr getter and only pay for the wrapper-
    allocating ``get_current_stream`` on a cache miss.
    """
    pkg_ifc = package_wrapper.PACKAGE[package]

    @lru_cache(maxsize=128)
    def get_holder_from_external(ptr: int) -> StreamHolder:
        """Build a holder around a raw ``cudaStream_t`` pointer.

        The pointer is wrapped into a package stream via
        :meth:`Package.create_external_stream` (e.g. cupy /
        torch ``ExternalStream``). Used when the caller has handed
        us a raw integer handle. Cache is keyed by the pointer.
        """
        external = pkg_ifc.create_external_stream(device_id, ptr)
        ctx = pkg_ifc.to_stream_context(external)
        obj = pkg_ifc.create_stream(external, device_id)
        return StreamHolder(
            ctx=ctx,
            device_id=device_id,
            external=external,
            obj=obj,
            ptr=ptr,
            package=package,
        )

    @lru_cache(maxsize=128)
    def get_holder_from_wrapper(stream) -> StreamHolder:
        """Build a holder around the caller's own package stream object.

        Package agreement is validated inside the cached body, so hits skip
        the ``infer_object_package`` call; failures aren't cached (lru_cache
        doesn't store exceptions), so a bad wrapper re-raises every call.
        The wrapper is retained via ``holder.external`` / ``holder.obj``
        so it stays live as long as the holder is cached.

        Keyed by the wrapper's ``__hash__`` / ``__eq__``, which differ by
        backend:

        - cupy: ``__eq__`` compares ptr; same-ptr wrappers collapse (first wins).
        - torch: ptr-based ``__hash__`` but ``__eq__`` checks
          ``(stream_id, device)``, so same-ptr wrappers share a bucket but
          stay distinct.
        - cuda.core (1.x): handle-based ``__eq__`` / ``__hash__``, so
          same-handle wrappers collapse (first wins), like cupy.
        """
        stream_package = infer_object_package(stream)
        if stream_package != package:
            raise TypeError(f"stream package mismatch: got {stream_package!r}, expected {package!r}.")
        ptr = pkg_ifc.to_stream_pointer(stream)
        ctx = pkg_ifc.to_stream_context(stream)
        obj = pkg_ifc.create_stream(stream, device_id)
        return StreamHolder(
            ctx=ctx,
            device_id=device_id,
            external=stream,
            obj=obj,
            ptr=ptr,
            package=package,
        )

    @lru_cache(maxsize=128)
    def get_holder_from_current(ptr: int) -> StreamHolder:
        """Build a holder around the package's current stream.

        The pointer argument is the cache key only -- the stream
        itself comes from :meth:`Package.get_current_stream`. Used
        when the caller wants "whatever stream the package considers
        current" rather than a specific one. The package-supplied
        wrapper is threaded through ``Package.create_stream`` the
        same way as in the wrapper factory, with the same lifetime
        guarantee.
        """
        pkg_stream = pkg_ifc.get_current_stream(device_id)
        ctx = pkg_ifc.to_stream_context(pkg_stream)
        obj = pkg_ifc.create_stream(pkg_stream, device_id)
        return StreamHolder(
            ctx=ctx,
            device_id=device_id,
            external=pkg_stream,
            obj=obj,
            ptr=ptr,
            package=package,
        )

    return get_holder_from_external, get_holder_from_wrapper, get_holder_from_current


# =============================================================================
# Middle layer — Per-(device, package) resolvers
# =============================================================================


class CudaStreamResolver:
    """
    Per-``(device_id, package)`` resolver from a CUDA stream input to a
    :class:`StreamHolder`. Instances are callable: see the ``Semantics``
    section of :meth:`__call__` for the full input-handling rules.

    Foundational building block intended to back higher-level abstractions,
    for example :class:`~nvmath._internal.stream.resolution.StatefulCudaStreamResolver`
    and :func:`~nvmath._internal.stream.resolution.get_or_create_stream`.

    The :attr:`pinned_none_holder` attribute (a :class:`StreamHolder` or
    ``None``) is part of this resolver's intra-package interface: it is the
    pre-built holder for a ``None`` input (i.e. ``resolver(None)``) on
    backends whose current-stream ptr is constant (today ``"cuda"`` only),
    read by
    :class:`~nvmath._internal.stream.resolution.StatefulCudaStreamResolver`
    to keep its own ``None`` fast path a single attribute read.

    .. note::

       Safe to share across threads. Instances are immutable after
       ``__init__``, and :meth:`__call__` only reads that state plus the
       instance's own lock-protected holder caches, so concurrent calls
       are safe. The resolver registry (:func:`get_resolver`) builds
       lazily under double-checked locking, so each resolver is built
       exactly once per ``(device_id, package)``; the per-holder
       ``@lru_cache`` factories release their lock while the factory body
       runs, so a concurrent first-miss may transiently double-construct a
       single holder, which is benign -- one instance / holder is published
       and shared, never torn or divergent state.
    """

    __slots__ = (
        # Configuration (immutable after __init__).
        "_device_id",
        "_package",
        "_pkg_ifc",
        # Bound dispatch: the package's current-stream ptr probe and
        # the resolver's own three holder factories from
        # make_stream_holder_caches, held on the instance so the
        # critical path in __call__() is a direct call.
        "_get_current_stream_ptr",
        "_get_holder_from_external",
        "_get_holder_from_wrapper",
        "_get_holder_from_current",
        # Pre-built holder for a ``None`` input on backends with a constant
        # current-stream ptr. Documented attribute (no underscore): the
        # top-layer stateful wrapper reads it to seed its own None fast path.
        "pinned_none_holder",
    )

    def __init__(self, package: str, device_id: int):
        """
        Parameters
        ----------
        package
            One of ``"torch"``, ``"cupy"``, ``"cuda"``.
        device_id
            Non-negative CUDA device ordinal the resolver is bound to.
        """
        # Local import (circular-dependency workaround): tensor_wrapper is the
        # single centralized place that registers a package's Package interface,
        # nvmath.memory backend, *and* tensor-holder type together. Importing it
        # at module load time here would reintroduce the _impl <-> tensor_wrapper
        # cycle (tensor_wrapper's own load transitively reaches back into this
        # module). Deferring the import to call time is safe because __init__
        # only runs once a caller actually resolves a stream, well after both
        # modules have finished importing.
        from nvmath.internal.tensor_wrapper import maybe_register_package

        maybe_register_package(package)
        if device_id < 0:
            raise ValueError(f"device_id must be >= 0, got {device_id}")

        self._device_id = device_id
        self._package = package
        self._pkg_ifc = package_wrapper.PACKAGE[package]
        (
            self._get_holder_from_external,
            self._get_holder_from_wrapper,
            self._get_holder_from_current,
        ) = make_stream_holder_caches(device_id, package)
        self._get_current_stream_ptr = self._pkg_ifc.get_current_stream_ptr

        # Pre-build the ``stream is None`` holder for backends whose
        # current-stream ptr is constant (today: ``"cuda"`` only).
        if package == "cuda":
            pinned_ptr = self._get_current_stream_ptr(device_id)
            self.pinned_none_holder: StreamHolder | None = self._get_holder_from_current(pinned_ptr)
        else:
            self.pinned_none_holder = None

    def resolve_current(self) -> StreamHolder:
        """
        Resolve the bound package's current stream to a :class:`StreamHolder`,
        skipping the :attr:`pinned_none_holder` check that ``__call__`` does.

        For callers that have already established the pinned holder is absent,
        so paying that check (and the argument-passing cost of ``__call__``)
        again is pure overhead. On ``"cuda"`` the pinned holder is never
        absent, so this is effectively the torch / cupy ``None`` path.
        """
        return self._get_holder_from_current(self._get_current_stream_ptr(self._device_id))

    def __call__(self, stream: AnyStream | int | None = None) -> StreamHolder:
        """
        Resolve ``stream`` to a :class:`StreamHolder` for the resolver's
        bound ``(device_id, package)``.

        Parameters
        ----------
        stream
            ``None``, a package stream wrapper, or a raw ``cudaStream_t``
            ``int``. See ``Semantics`` below for how each shape is handled.

        Returns
        -------
        StreamHolder
            A :class:`StreamHolder` for the resolved stream.

        Semantics
        ---------
        The ``stream`` argument (``None`` / ``int`` / package wrapper) is
        interpreted per the *Resolution semantics* section of
        :mod:`nvmath._internal.stream.resolution` -- input handling, lifetime
        behavior, device agreement, and thread-relative vs. thread-absolute
        behavior are all documented there, the single source of truth shared
        by every entry point.
        """
        # (1) ``stream is None``: the bound package's current stream. On
        # ``"cuda"`` a holder pinned once at construction (constant sentinel
        # ptr); elsewhere via the shared current-stream ``@lru_cache``.
        if stream is None:
            if (pinned := self.pinned_none_holder) is not None:
                return pinned
            # Inlined rather than delegating to resolve_current(): this path is
            # get_or_create_stream(None), where the extra call is measurable.
            return self._get_holder_from_current(self._get_current_stream_ptr(self._device_id))

        # (2) Raw ``cudaStream_t`` int: dispatched straight through the
        # shared ptr-keyed ``@lru_cache``. ``bool`` is rejected because
        # it subclasses ``int`` but is never a valid ``cudaStream_t``.
        if isinstance(stream, int):
            if type(stream) is bool:
                raise TypeError(f"stream must not be a bool (got {stream!r}).")
            return self._get_holder_from_external(stream)

        # (3) Wrapper: go through the wrapper-keyed shared cache. The
        # cross-package check lives inside the cached factory so hits
        # skip it; misses raise from inside and lru_cache doesn't store
        # the failure.
        return self._get_holder_from_wrapper(stream)


# Module-level registry of CudaStreamResolver instances.
# At most one resolver per ``(device_id, package)``,
# kept for the process lifetime.
RESOLVERS: dict[int, dict[str, CudaStreamResolver]] = {}

# Serializes the cold-key resolver build in get_resolver so each
# ``(device_id, package)`` resolver -- and the holder-cache triple it
# builds in __init__ -- is constructed at most once per key, even under
# free-threaded CPython.
RESOLVERS_LOCK = threading.Lock()


def get_resolver(device_id: int, package: str) -> CudaStreamResolver:
    """
    Return the :class:`CudaStreamResolver` for the given ``(device_id, package)``,
    building it lazily on first access and
    sharing it across all callers thereafter.

    Thread-safe: registry access uses double-checked locking -- a lock-free
    subscript fast path, then ``RESOLVERS_LOCK`` guarding the cold-key
    build -- so the resolver (and the holder-cache triple it builds in
    ``__init__``) is constructed exactly once per key.

    Args:
        device_id: CUDA device ordinal.
        package: One of ``"torch"``, ``"cupy"``, ``"cuda"``.

    Returns:
        The :class:`CudaStreamResolver` for the given ``(device_id, package)``.
    """
    try:
        return RESOLVERS[device_id][package]
    except KeyError:
        with RESOLVERS_LOCK:
            try:
                return RESOLVERS[device_id][package]
            except KeyError:
                resolver = CudaStreamResolver(package, device_id)
                if device_id not in RESOLVERS:
                    RESOLVERS[device_id] = {}
                RESOLVERS[device_id][package] = resolver
                return resolver


@lru_cache(maxsize=128)
def cached_get_or_create_stream(
    device_id: int,
    stream: AnyStream | int,
    op_package: str,
) -> StreamHolder:
    """
    Process-global ``@lru_cache`` over resolved holders, backing
    :func:`~nvmath._internal.stream.resolution.get_or_create_stream`.

    Neither ``None`` nor ``bool`` ever reaches here; the caller handles
    both before this cache. ``None`` because the current stream must be
    re-derived on every call rather than cached on the ``None`` key, and
    ``bool`` because it subclasses ``int`` (``False``/``True`` hash- and
    ``==``-collide with ``0``/``1``) and would alias integer stream handles
    in the cache.
    """
    return get_resolver(device_id, op_package)(stream)
