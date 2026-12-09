# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This module provides functionalities for resolving a CUDA stream input into
a uniform :class:`StreamHolder` for a given ``(device_id, package)``
according to a well-defined set of semantics (see below), exposing two
public entry points that share those semantics but suit different calling
patterns (see each one's docstring for details):

- :func:`get_or_create_stream`: the free function, backed by a
  process-global result cache.
- :class:`StatefulCudaStreamResolver`: a caller-held resolver object with
  its own per-instance fast path. This and the :data:`NOOP_STREAM_RESOLVER`
  no-op (for paths where no stream applies) both satisfy the
  :class:`StreamResolver` Protocol, so a caller can hold either one
  behind a single ``StreamResolver``-typed field and call it directly
  (``holder = resolver(stream)``) without branching.

Resolution semantics
--------------------
These are the single source of truth for how a ``stream`` argument is
interpreted; every entry point resolves it the same way as follows.
The input may be one of:

- ``None`` -- resolve to the package's *current* stream on the bound
  device, as reported by the package's own getter
  (``torch.cuda.current_stream``, ``cp.cuda.get_current_stream``, or the
  cuda.core current-stream handle).
- a raw ``cudaStream_t`` ``int`` -- treat it as an external stream handle
  and wrap it via the package's external-stream constructor
  (``torch.cuda.ExternalStream``, ``cp.cuda.ExternalStream``, and so on).
  A ``bool`` is rejected: it subclasses ``int`` but is never a valid
  handle.
- a package stream wrapper (``torch.cuda.Stream``, ``cupy.cuda.Stream``,
  or ``cuda.core.Stream``) -- extract its pointer and bundle it into a
  holder. A wrapper from a different package raises :class:`TypeError`.

In every case the result is a :class:`StreamHolder` bound to the given
``(device_id, package)``.

Device agreement
    Device agreement for an explicit stream is the caller's
    responsibility. Passing a wrapper or raw handle for a stream on a
    device other than ``device_id`` yields a holder that advertises
    ``device_id`` over the foreign ``cudaStream_t``; the typical
    downstream consequence is a CUDA driver error
    (``CUDA_ERROR_INVALID_RESOURCE_HANDLE``) at the next launch. The
    default stream (``ptr == 0``) is the silent special case: the legacy
    default stream is per-context, so a wrong-device default-stream
    wrapper resolves to the bound device's default stream without raising,
    and the work runs on the wrong device.

Lifetime behavior
    A holder keeps a strong reference to the Python stream objects it is built
    from in two of its fields: ``holder.external`` holds the package's own
    stream object (e.g. a ``torch.cuda.Stream``) and ``holder.obj`` holds
    the cuda.core stream built from it. Both stay referenced for as long as
    the holder itself is reachable. Keeping those *Python objects* alive is a
    separate question from keeping the *underlying CUDA stream* alive;
    whether it does the latter depends on the input:

    - ``None`` -- the holder retains the package's own current-stream wrapper.
      Its lifetime is the framework's concern, not the caller's: the current
      stream stays valid for as long as the framework keeps it, so there is
      nothing here for the caller to manage.
    - a raw ``int`` -- no lifetime promise. The holder wraps the handle but
      does not own it, so keeping the underlying stream alive is entirely the
      caller's responsibility, exactly as if they had built the
      ``ExternalStream`` themselves and passed it in.
    - a wrapper -- the holder retains that wrapper, and lifetime follows the
      wrapper's own ownership:

      - an *owning* wrapper (e.g. a ``cupy.cuda.Stream`` you created) keeps
        the stream alive, so the caller may drop its own reference safely and
        consumers that defer work onto ``holder.obj`` see a live stream;
      - a *non-owning* wrapper (e.g. a ``cupy.cuda.ExternalStream`` over a
        handle owned elsewhere) owns nothing, so keeping the stream alive
        remains the caller's responsibility, same expectation as a raw ``int``.

Thread-relative vs. thread-absolute
    An ``int`` or a wrapper *carries the answer with it*: the resolved
    holder is a pure function of the input, identical no matter which
    thread resolves it (so it is thread-absolute). ``None`` instead *derives the
    answer from thread-local state* (the package's current stream), so it
    is thread-relative because it is the only input whose result can
    differ between threads. It is therefore re-derived on every call rather
    than cached on the ``None`` key.

    Caveat: this holds for packages with a mutable per-thread current stream
    (torch, cupy). cuda.core has no such slot -- ``None`` maps to the constant
    ``Device.default_stream``, one handle shared by every thread -- so for the
    ``"cuda"`` backend ``None`` is thread-*absolute*, which is what lets its
    holder be resolved once and reused (the ``pinned_none_holder`` on
    :class:`~nvmath._internal.stream._impl.CudaStreamResolver`). Under PTDS the
    holder is still identical across threads; only the *physical* stream is
    per-thread, chosen by the driver at launch.

Thread safety
-------------
All entry points are safe to use from multiple threads, and a single
:class:`StatefulCudaStreamResolver` may be shared across threads. What
guarantees this, layer by layer (see individual notes for details):

- Registry: each ``(device_id, package)`` resolver is built once under a lock
  (double-checked locking) and then shared read-only.
- Resolvers: a resolver is immutable after construction, so concurrent
  resolutions only ever read shared state.
- Holder caches: the underlying ``@lru_cache`` factories are each internally
  locked; a concurrent first-miss may build one holder twice, which is benign
  -- one copy is published and shared, never torn or divergent state.
- Stateful fast path: the 2-slot identity cache in
  :class:`StatefulCudaStreamResolver` is per-thread (``threading.local``),
  so its non-atomic bookkeeping runs lock-free without racing.

Design considerations
---------------------
This module exposes the public entry points, which are built on
top of two private layers in :mod:`nvmath._internal.stream._impl`:

Middle layer
    Cached resolvers, with one
    :class:`~nvmath._internal.stream._impl.CudaStreamResolver` per
    ``(device_id, package)`` pair, applying the resolution rules
    described above.

Bottom layer
    Plain caches of holders, one set per ``(device_id, package)`` pair,
    mapping stream pointers and wrapper objects to the
    :class:`StreamHolder` records the rest of nvmath operates on --
    "given this key, hand back its holder."

:class:`StatefulCudaStreamResolver` is defined in the compiled
:mod:`nvmath._internal.stream._resolver` and re-exported here.
Import it from this module; ``_resolver`` is an implementation detail.
"""

from __future__ import annotations

import logging
from typing import Literal, Protocol

from nvmath._internal.stream._impl import cached_get_or_create_stream, get_resolver

# Imported here so callers have a single import site for the entry points;
# see _resolver.pyx for why it is compiled and where its typing lives.
from nvmath._internal.stream._resolver import StatefulCudaStreamResolver
from nvmath.internal.package_ifc import AnyStream, StreamHolder

# keep ``__all__`` limited to the entry points of this file.
# Everything else is internal implementation detail for now.
__all__ = [
    "StreamResolver",
    "StatefulCudaStreamResolver",
    "NOOP_STREAM_RESOLVER",
    "create_stream_resolver_for_stateful_api",
    "get_or_create_stream",
]


# -----------------------------------------------------------------------------
# free-functions
# -----------------------------------------------------------------------------


def get_or_create_stream(
    device_id: int,
    stream: AnyStream | int | None,
    op_package: str,
) -> StreamHolder:
    """
    Resolve ``stream`` to a :class:`StreamHolder` for ``(device_id,
    op_package)``.

    The ``stream`` argument is interpreted per the *Resolution semantics*
    section of this module's docstring, on top of which this adds a
    process-global cache over the resolved holder. Two inputs are
    special-cased before that cache:

    - ``None`` bypasses the cache and re-resolves the current stream on
      every call (it is thread-relative; caching it on the
      ``None`` key would pin a stale stream).
    - ``bool`` is rejected before the cache: it subclasses ``int`` and
      ``False``/``True`` hash- and ``==``-collide with ``0``/``1``, so it
      would otherwise alias integer stream handles in the cache.

    Prefer :class:`StatefulCudaStreamResolver` at callsites that resolve
    the same explicit wrapper repeatedly.

    Parameters
    ----------
    device_id
        Non-negative CUDA device ordinal.
    stream
        The stream to resolve; see the *Resolution semantics* section of
        this module's docstring for how each shape is handled.
    op_package
        One of ``"torch"``, ``"cupy"``, ``"cuda"``.

    Returns
    -------
    StreamHolder
        A :class:`StreamHolder` for the resolved stream.
    """
    if stream is None:
        return get_resolver(device_id, op_package)(None)
    if type(stream) is bool:
        raise TypeError(f"stream must not be a bool (got {stream!r}).")
    return cached_get_or_create_stream(device_id, stream, op_package)


# -----------------------------------------------------------------------------
# Stateful resolvers
# -----------------------------------------------------------------------------


class StreamResolver(Protocol):
    """
    Structural (callable) type shared by :class:`StatefulCudaStreamResolver`
    and the noop resolver behind :data:`NOOP_STREAM_RESOLVER`.
    Consumers that want to hold "either a real resolver or the noop" type-
    annotate on this Protocol and invoke it as ``resolver(stream)``.

    The concrete resolvers conform *structurally*: they intentionally do
    not inherit from this Protocol. A side benefit of avoiding subclassing
    is that a ``typing.Protocol`` injects a ``__dict__`` into the instance
    and silently defeats the fixed layout these classes rely on (the
    ``__slots__`` below, and the compiled resolver's C-level fields).
    """

    def __call__(
        self,
        stream: AnyStream | int | None = None,
    ) -> StreamHolder | None: ...


class NoopStreamResolver:
    """
    No-op resolver for paths where stream resolution doesn't apply -- e.g.
    a stateful API running with CPU operands or on the CPU-execution path,
    where there is no CUDA stream to resolve. Calling it always returns
    ``None`` so call sites can hold a uniform :class:`StreamResolver`-typed
    handle (real or noop) and dispatch without a per-call branch on whether
    stream resolution is meaningful. The :data:`NOOP_STREAM_RESOLVER`
    singleton is the canonical instance; the class is stateless, so
    instantiating new ones is unnecessary.
    """

    __slots__ = ()

    def __call__(self, stream: AnyStream | int | None = None) -> None:
        return None


NOOP_STREAM_RESOLVER: StreamResolver = NoopStreamResolver()


# The stateful resolver itself is compiled; see the import at the top of
# this module and ``_resolver.pyx`` for the implementation.


def create_stream_resolver_for_stateful_api(
    *,
    operand_package: str,
    operand_device_id: int | Literal["cpu"],
    execution_space: Literal["cuda", "cpu", "hybrid"],
    execution_device_id: int | Literal["cpu"],
    logger: logging.Logger | logging.LoggerAdapter,
) -> StreamResolver:
    """
    Create a stream resolver -- an object satisfying the
    :class:`StreamResolver` protocol -- from a stateful API's operand and
    execution configuration.

    Args:
        operand_package: The operands' stream-capable package: ``"numpy"``,
            ``"cupy"``, or ``"torch"``.

        operand_device_id: Device where the operands live.

        execution_space: Where the computation runs: "cuda" on GPU,
            "cpu" on CPU, or "hybrid" for sparse direct-solver-style
            CPU/GPU execution (treated identically to "cuda" for stream
            resolution).

        execution_device_id: CUDA device on which to resolve streams when
            execution is on GPU but operands are CPU-resident. ``"cpu"``
            when execution is on the CPU, in which case it is unused.

        logger: Logger for diagnostic messages.

    Returns:
        An object satisfying the :class:`StreamResolver` protocol.
        On GPU paths this is a :class:`StatefulCudaStreamResolver` bound to
        the chosen ``(package, device_id)``; on the CPU-exec / CPU-operands
        path it is the shared :data:`NOOP_STREAM_RESOLVER` singleton, whose
        call always returns ``None``.
    """
    # Callers are stateful API classes whose execution options and operand
    # wrappers are already validated, so we skip most precondition checks.
    # The exception is operand_package because it must be a stream-capable
    # package. Sparse container packages (e.g. "scipy"/"cupyx") have no stream
    # interface and must be mapped by the caller properly (e.g.
    # "scipy" -> "numpy", "cupyx" -> "cupy") before reaching here.
    # TODO: revisit for a less brittle, cross-API way to select this package.
    assert operand_package in ("numpy", "cupy", "torch"), (
        f"operand_package must be 'numpy', 'cupy', or 'torch', got '{operand_package}'."
    )

    if execution_space in ("cuda", "hybrid"):
        # GPU / hybrid execution always carries a real device ordinal (only
        # ExecutionCPU lacks one, and that yields execution_space == "cpu").
        assert isinstance(execution_device_id, int)
        if operand_package == "numpy":
            # numpy has no stream API of its own and its operands are always
            # CPU-resident, so resolve through the cuda.core ("cuda") interface
            # on the execution device.
            stream_package, device_id = "cuda", execution_device_id
        else:
            # torch / cupy: use the operand package's own stream interface, on
            # the operand device for GPU-resident operands or the execution
            # device for CPU-resident ones (e.g. a CPU torch tensor).
            stream_package = operand_package
            device_id = operand_device_id if isinstance(operand_device_id, int) else execution_device_id

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"Stream resolution will use the '{stream_package}' interface on device {device_id} "
                f"(operand package '{operand_package}', {execution_space} execution)."
            )
        return StatefulCudaStreamResolver(stream_package, device_id)

    if isinstance(operand_device_id, int):
        # CPU execution with GPU operands: resolve on the operand device using
        # the operand package. An int operand_device_id means a GPU-resident
        # operand, and numpy operands are always CPU-resident, so they never
        # reach this branch -- hence no numpy -> "cuda" substitution is needed.
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"Stream resolution will use the '{operand_package}' interface on operand device "
                f"{operand_device_id} (CPU execution with GPU operands)."
            )
        return StatefulCudaStreamResolver(operand_package, operand_device_id)

    # CPU execution with CPU operands: no CUDA stream applies, so hand back the
    # noop singleton and let callers invoke the resolver unconditionally.
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Stream resolution will use the no-op resolver because no CUDA stream applies for CPU execution with CPU operands."
        )
    return NOOP_STREAM_RESOLVER
