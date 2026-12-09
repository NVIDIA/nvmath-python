# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Equivalence tests for :class:`StatefulCudaStreamResolver` against the ref function.

Naming convention used throughout this file:

* **v0** — :func:`_get_or_create_stream_old_version` defined below. This
  is a *pinned* copy of the pre-refactor
  :func:`nvmath.internal.utils.get_or_create_stream` and serves as
  ground truth. Inlined intentionally: the live
  :func:`nvmath.internal.utils.get_or_create_stream` is now a thin
  shim over the same resolver layer under test, so comparing the
  resolver against it would just check the implementation against
  itself.
* **resolver** — :class:`StatefulCudaStreamResolver`, the new class under test.

Variables follow the same convention: ``v0_h`` is a holder returned by
the ref function, ``resolver_h`` by the resolver.
"""

from __future__ import annotations

import contextlib
import gc
import re
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

import nvmath._internal.stream._impl as _resolver_impl
import nvmath._internal.stream.resolution as _impl
from nvmath.internal import package_wrapper
from nvmath.internal.package_ifc import Stream, StreamHolder
from nvmath.internal.tensor_wrapper import maybe_register_package
from nvmath.internal.utils import infer_object_package
from nvmath.memory import _MEMORY_MANAGER


# ---------------------------------------------------------------------------
# Pinned ground-truth copy of the pre-refactor
# ``nvmath.internal.utils.get_or_create_stream``. The cache wrapper from
# the original (``@functools.lru_cache`` on ``cached_get_or_create_stream``)
# is dropped here: this is a behavioral-equivalence reference for the
# tests, not a perf benchmark, and the tests only compare value-equality
# of the returned holder (see :func:`_assert_holders_equivalent`).
# ---------------------------------------------------------------------------
def _get_or_create_stream_old_version(
    device_id: int,
    stream: Stream | int | None,
    op_package: str,
) -> StreamHolder[Stream]:
    op_package_ifc = package_wrapper.PACKAGE[op_package]
    if stream is None:
        stream = op_package_ifc.get_current_stream(device_id)
    if isinstance(stream, int):
        if isinstance(stream, bool):
            raise TypeError(f"stream must not be a bool (got {stream!r}).")
        ptr = stream
        external = op_package_ifc.create_external_stream(device_id, ptr)
        ctx = op_package_ifc.to_stream_context(external)
        obj = op_package_ifc.create_stream(external, device_id)
        return StreamHolder(ctx=ctx, device_id=device_id, external=external, obj=obj, ptr=ptr, package=op_package)

    stream_package = infer_object_package(stream)
    if stream_package != op_package:
        raise TypeError(f"stream package mismatch: got {stream_package!r}, expected {op_package!r}.")

    ctx = op_package_ifc.to_stream_context(stream)
    ptr = op_package_ifc.to_stream_pointer(stream)
    external = stream
    obj = op_package_ifc.create_stream(stream, device_id)
    return StreamHolder(ctx=ctx, device_id=device_id, external=external, obj=obj, ptr=ptr, package=op_package)


try:
    import cupy as cp

    _HAVE_CUPY = cp.cuda.is_available()
    _CUPY_MAJOR = int(cp.__version__.split(".")[0])
except ImportError:
    cp = None
    _HAVE_CUPY = False
    _CUPY_MAJOR = 0

try:
    import torch

    _HAVE_TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    _HAVE_TORCH_CUDA = False


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

# cuda.core is intentionally excluded from the stream=None test:
# ``CUDAPackage.get_current_stream`` always returns
# ``Device(device_id).default_stream`` — an object with an immutable handle
# that user code cannot change — so there is no "current stream mutation"
# to verify. The resolver exploits this constant-handle property to keep
# the ``stream is None`` hot path free of cuda.core API calls (via a
# ``functools.cache`` on ``CUDAPackage.get_current_stream_ptr``).
_PACKAGES_WITH_MUTABLE_CURRENT_STREAM: list[str] = []
if _HAVE_TORCH_CUDA:
    _PACKAGES_WITH_MUTABLE_CURRENT_STREAM.append("torch")
if _HAVE_CUPY:
    _PACKAGES_WITH_MUTABLE_CURRENT_STREAM.append("cupy")

# All packages available in this environment. ``cuda`` is always registered
# (see ``nvmath.internal.package_wrapper``); ``cupy`` and ``torch`` require a
# CUDA runtime plus ``maybe_register_package``.
_AVAILABLE_PACKAGES: list[str] = ["cuda"]
if _HAVE_CUPY:
    _AVAILABLE_PACKAGES.append("cupy")
if _HAVE_TORCH_CUDA:
    _AVAILABLE_PACKAGES.append("torch")


DEVICE_ID = 0


def _device_count() -> int:
    from cuda.core import system

    return system.get_num_devices()


def _activation_ctxs_on(
    op_package: str,
    device_id: int = DEVICE_ID,
    n: int = 1,
) -> list:
    """Create ``n`` fresh streams on ``device_id`` and return context managers
    that activate each as the current stream on that device. For cupy,
    activation also pins ``cp.cuda.Device(device_id)`` because
    ``Stream.use()`` targets the currently-selected device, not the device
    the stream was created on.
    """
    if op_package == "torch":
        streams = [torch.cuda.Stream(device=device_id) for _ in range(n)]
        return [torch.cuda.stream(s) for s in streams]
    if op_package == "cupy":

        @contextlib.contextmanager
        def _activation(stream):
            with cp.cuda.Device(device_id), stream:
                yield

        with cp.cuda.Device(device_id):
            streams = [cp.cuda.Stream(non_blocking=True) for _ in range(n)]
        return [_activation(s) for s in streams]
    raise ValueError(op_package)


def _make_explicit_stream(op_package: str):
    """Create a fresh, non-default stream on ``DEVICE_ID`` for ``op_package``.

    Returns a package-native stream wrapper (not a ``StreamHolder``). The
    caller is responsible for keeping a reference to it for the lifetime of
    the test so the underlying ``cudaStream_t`` stays valid.
    """
    if op_package == "cuda":
        from nvmath.internal._device_utils import get_device

        return get_device(DEVICE_ID).create_stream()
    if op_package == "cupy":
        with cp.cuda.Device(DEVICE_ID):
            return cp.cuda.Stream(non_blocking=True)
    if op_package == "torch":
        return torch.cuda.Stream(device=DEVICE_ID)
    raise ValueError(op_package)


def _make_default_stream(op_package: str):
    """Return the default-stream wrapper for ``op_package`` on ``DEVICE_ID``.

    Companion to :func:`_make_explicit_stream` for the default / null
    stream specifically: handle ``0`` on cupy and cuda, a backend-defined
    sentinel on torch. The default-stream wrapper drives the resolver
    through ``create_external_stream(ptr=0)``, which is the known
    compatibility seam called out in :func:`make_stream_holder_caches`.
    """
    if op_package == "cuda":
        from nvmath.internal._device_utils import get_device

        return get_device(DEVICE_ID).default_stream
    if op_package == "cupy":
        with cp.cuda.Device(DEVICE_ID):
            return cp.cuda.Stream(null=True)
    if op_package == "torch":
        return torch.cuda.default_stream(device=DEVICE_ID)
    raise ValueError(op_package)


def _build_resolver(op_package: str, device_id: int = DEVICE_ID):
    """Build the resolver for ``op_package`` on ``device_id``. v0 is
    the free function :func:`nvmath.internal.utils.get_or_create_stream`
    and needs no setup, so it isn't built here.
    """
    return _impl.StatefulCudaStreamResolver(op_package, device_id)


def _assert_holders_equivalent(
    op_package: str,
    v0_h,
    resolver_h,
    *,
    expected_ptr: int | None = None,
    device_id: int = DEVICE_ID,
    where: str,
) -> None:
    """Assert v0 and the resolver agree on what they expose, and that
    each holder is internally consistent.

    Two checks, in order:

    1. Cross-holder agreement on observable fields. ``.ptr``,
       ``.device_id`` and ``.package`` are the contract callers read,
       so v0 and the resolver must match on all three. The wrapper
       *objects* (``.external`` / ``.obj`` / ``.ctx``) are deliberately
       not compared: both implementations now retain the user-supplied
       wrapper on the explicit-wrapper path, but they diverge on the
       raw-int path (where v0 calls ``create_external_stream`` once and
       the resolver routes through its ptr-keyed ``@lru_cache``) and on
       the ``stream is None`` path (where each may pull a different
       fresh wrapper from ``Package.get_current_stream``). Comparing
       only the ``.ptr`` -> handle round-trip below catches the failure
       modes that matter without overspecifying which wrapper instance
       each side ends up with.

    2. Per-holder round-trip consistency. For each holder independently,
       ``.external`` and ``.obj`` must dereference back to the handle
       the holder advertises in ``.ptr``.

    Check (2) catches a failure mode check (1) would miss: ``.ptr`` is
    stored straight from the input handle, so a holder can advertise
    the right ``.ptr`` while its ``.external`` wrapper actually points
    at a different stream. The torch < 2.7 ``ExternalStream(0)`` bug
    does exactly that: ``.ptr`` reads ``0x0`` (correct) but
    ``.external.cuda_stream`` is some random pooled handle.
    """
    pkg_ifc = package_wrapper.PACKAGE[op_package]

    assert v0_h.ptr == resolver_h.ptr, f"[{where}] ptr mismatch: v0=0x{v0_h.ptr:x}, resolver=0x{resolver_h.ptr:x}"
    if expected_ptr is not None:
        assert v0_h.ptr == expected_ptr, f"[{where}] resolved ptr 0x{v0_h.ptr:x} != expected 0x{expected_ptr:x}"
    assert v0_h.device_id == resolver_h.device_id == device_id
    assert v0_h.package == resolver_h.package == op_package

    for impl, h in (("v0", v0_h), ("resolver", resolver_h)):
        ext_ptr = pkg_ifc.to_stream_pointer(h.external)
        assert ext_ptr == h.ptr, f"[{where}] {impl}: holder.external ptr 0x{ext_ptr:x} != holder.ptr 0x{h.ptr:x}"
        obj_ptr = int(h.obj.handle)
        assert obj_ptr == h.ptr, f"[{where}] {impl}: holder.obj.handle 0x{obj_ptr:x} != holder.ptr 0x{h.ptr:x}"


def _pkg_current_stream_ptr(op_package: str, device_id: int = DEVICE_ID) -> int:
    """Query the backend directly for the current
    ``cudaStream_t`` on ``device_id``.
    """
    if op_package == "torch":
        return torch.cuda.current_stream(device=device_id).cuda_stream
    if op_package == "cupy":
        if _CUPY_MAJOR >= 13:
            return cp.cuda.get_current_stream(device_id).ptr
        # cupy < 13's get_current_stream() takes no device argument
        with cp.cuda.Device(device_id):
            return cp.cuda.get_current_stream().ptr
    raise ValueError(op_package)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def test_init_rejects_invalid_args() -> None:
    """``__init__`` raises ``ValueError`` on an unsupported ``package`` or a
    negative ``device_id``.
    """
    with pytest.raises(ValueError, match="not supported"):
        _impl.StatefulCudaStreamResolver("notapackage", 0)
    with pytest.raises(ValueError, match="^device_id must be >= 0, got -1$"):
        _impl.StatefulCudaStreamResolver("cuda", -1)


def test_get_resolver_constructs_once_on_concurrent_first_access(monkeypatch) -> None:
    """Concurrent cold calls publish one resolver constructed exactly once."""
    worker_count = 8
    device_id = 1234
    package = "_test_package"
    outer_lookup_barrier = threading.Barrier(worker_count)
    per_thread_state = threading.local()
    construction_count = 0

    class CoordinatedRegistry(dict):
        # Hooks ``__getitem__`` because get_resolver's lock-free fast path is a
        # subscript; a hook on ``get`` would never fire and the barrier below
        # would silently stop forcing the race this test exists to catch.
        def __getitem__(self, key):
            if getattr(per_thread_state, "completed_outer_lookup", False):
                return super().__getitem__(key)
            per_thread_state.completed_outer_lookup = True
            try:
                return super().__getitem__(key)
            finally:
                # Capture every thread's initial miss (a KeyError here) before
                # allowing any of them to acquire RESOLVERS_LOCK and publish.
                outer_lookup_barrier.wait(timeout=10)

    def construct_resolver(actual_package, actual_device_id):
        nonlocal construction_count
        assert (actual_device_id, actual_package) == (device_id, package)
        construction_count += 1
        return object()

    monkeypatch.setattr(_resolver_impl, "RESOLVERS", CoordinatedRegistry())
    monkeypatch.setattr(_resolver_impl, "RESOLVERS_LOCK", threading.Lock())
    monkeypatch.setattr(_resolver_impl, "CudaStreamResolver", construct_resolver)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(_resolver_impl.get_resolver, device_id, package) for _ in range(worker_count)]
        resolvers = [future.result(timeout=10) for future in futures]

    assert construction_count == 1
    assert all(resolver is resolvers[0] for resolver in resolvers)


# (stream_package, op_package) pairs: pass a wrapper from package X to a
# resolver configured for package Y ≠ X. Generated from ``_AVAILABLE_PACKAGES``
# so cuda↔torch and cuda↔cupy are covered too -- since ``cuda`` is always
# present, this guarantees at least some cross-package coverage in any
# environment with at least one of {torch, cupy} available.
_CROSS_PACKAGE_PAIRS: list[tuple[str, str]] = [(s, o) for s in _AVAILABLE_PACKAGES for o in _AVAILABLE_PACKAGES if s != o]


@pytest.mark.parametrize(("stream_package", "op_package"), _CROSS_PACKAGE_PAIRS)
def test_cross_package_stream_rejected(stream_package: str, op_package: str) -> None:
    """Both v0 and the resolver must reject a wrapper from a different
    package with an identical :class:`TypeError` and identical message.

    v0 and the resolver share the same cross-package check (today, inside
    ``CudaStreamResolver``'s wrapper-keyed factory). This test is a
    regression guard for that parity.
    """
    _build_resolver(stream_package)  # register the *stream*'s package too
    resolver = _build_resolver(op_package)
    foreign = _make_explicit_stream(stream_package)

    expected_msg = f"stream package mismatch: got {stream_package!r}, expected {op_package!r}."

    with pytest.raises(TypeError, match=re.escape(expected_msg)):
        _get_or_create_stream_old_version(DEVICE_ID, foreign, op_package)
    with pytest.raises(TypeError, match=re.escape(expected_msg)):
        resolver(foreign)


@pytest.mark.parametrize("op_package", _PACKAGES_WITH_MUTABLE_CURRENT_STREAM)
def test_stream_none_follows_current_stream(op_package: str) -> None:
    """``resolver(None)`` must track the backend's current stream across
    repeated context-manager entries and exits, not cache the ``None`` key.
    """

    resolver = _build_resolver(op_package)

    def _check(where: str) -> None:
        pkg_ptr = _pkg_current_stream_ptr(op_package, DEVICE_ID)
        v0_h = _get_or_create_stream_old_version(DEVICE_ID, None, op_package)
        resolver_h = resolver(None)
        _assert_holders_equivalent(op_package, v0_h, resolver_h, expected_ptr=pkg_ptr, where=where)

    _check("before-loop")
    for i, activation in enumerate(_activation_ctxs_on(op_package, n=3)):
        with activation:
            _check(f"inside-stream-{i}")
    _check("after-loop")


@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_explicit_stream_equivalence(op_package: str) -> None:
    """
    Passing the same explicit wrapper on every call must produce
    equivalent holders in v0 and the resolver.
    """
    resolver = _build_resolver(op_package)
    stream = _make_explicit_stream(op_package)

    for call in (1, 2):
        v0_h = _get_or_create_stream_old_version(DEVICE_ID, stream, op_package)
        resolver_h = resolver(stream)
        _assert_holders_equivalent(op_package, v0_h, resolver_h, where=f"call-{call}")


@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_explicit_default_stream_equivalence(op_package: str) -> None:
    """Same equivalence check as :func:`test_explicit_stream_equivalence`,
    but with the package's default-stream wrapper (handle ``0`` on
    cupy/cuda, backend sentinel on torch). Drives the resolver through
    ``create_external_stream(ptr=0)`` -- the seam where torch < 2.7
    historically produced a wrapper for a different stream than the
    holder advertises -- so the per-holder round-trip checks in
    :func:`_assert_holders_equivalent` are what makes this case useful.
    """
    resolver = _build_resolver(op_package)
    stream = _make_default_stream(op_package)

    for call in (1, 2):
        v0_h = _get_or_create_stream_old_version(DEVICE_ID, stream, op_package)
        resolver_h = resolver(stream)
        _assert_holders_equivalent(op_package, v0_h, resolver_h, where=f"call-{call}")


@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_alternating_explicit_streams_equivalence(op_package: str) -> None:
    """
    Alternating between two wrappers must keep v0 and the resolver in
    sync across repeated rotations.
    """
    resolver = _build_resolver(op_package)
    s_a = _make_explicit_stream(op_package)
    s_b = _make_explicit_stream(op_package)

    # Six calls → first two prime both identity slots, remaining four are pure hits.
    sequence = [s_a, s_b, s_a, s_b, s_a, s_b]
    for i, s in enumerate(sequence):
        v0_h = _get_or_create_stream_old_version(DEVICE_ID, s, op_package)
        resolver_h = resolver(s)
        _assert_holders_equivalent(op_package, v0_h, resolver_h, where=f"iter-{i}")


@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_slot_eviction_is_insertion_ordered(op_package: str) -> None:
    """The 2-slot identity cache evicts by *insertion* order, not access
    order: a hit on the ``prev`` slot returns the holder but does not
    promote it to ``recent``. This pins the deliberate design choice (see
    ``StatefulCudaStreamResolver.__call__``) and guards against a silent
    switch to true-LRU promotion.

    Sequence ``A, B, A, C, A`` with a 2-slot cache:

    * insertion-order (our behavior): the ``A`` at index 2 hits ``prev``
      without promoting, so ``C`` evicts ``A``; the final ``A`` (index 4) is
      a miss.
    * true-LRU (not our behavior): the index-2 ``A`` would promote to
      ``recent``, ``C`` would evict ``B``, and the final ``A`` would hit.

    Calls into the inner resolver (a slot hit skips it) tell the two apart:
    insertion-order fires the inner resolver on ``A, B, C, A`` (final ``A``
    a miss); true-LRU would fire it only on ``A, B, C``.
    """
    resolver = _build_resolver(op_package)
    s_a = _make_explicit_stream(op_package)
    s_b = _make_explicit_stream(op_package)
    s_c = _make_explicit_stream(op_package)

    inner = resolver._inner_resolve
    inner_calls: list[object] = []

    def _counting_inner(stream=None):
        inner_calls.append(stream)
        return inner(stream)

    resolver._inner_resolve = _counting_inner

    for s in (s_a, s_b, s_a, s_c, s_a):
        resolver(s)

    assert len(inner_calls) == 4, (
        f"{op_package}: expected 4 inner-resolver calls (insertion-order eviction), "
        f"got {len(inner_calls)}; a count of 3 means the prev-slot hit was promoted (true LRU)"
    )
    assert inner_calls[0] is s_a and inner_calls[1] is s_b and inner_calls[2] is s_c and inner_calls[3] is s_a, (
        f"{op_package}: unexpected inner-resolver miss sequence {inner_calls!r}"
    )


@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_raw_int_stream_equivalence(op_package: str) -> None:
    """
    Passing a raw ``cudaStream_t`` int must produce equivalent holders
    in v0 and the resolver.
    """
    resolver = _build_resolver(op_package)
    # Use an existing wrapper to get a live ``cudaStream_t`` value instead of
    # fabricating one — guaranteed to be a valid handle on this device.
    wrapper = _make_explicit_stream(op_package)
    raw_ptr = _get_or_create_stream_old_version(DEVICE_ID, wrapper, op_package).ptr

    for call in (1, 2):
        v0_h = _get_or_create_stream_old_version(DEVICE_ID, raw_ptr, op_package)
        resolver_h = resolver(raw_ptr)
        _assert_holders_equivalent(
            op_package,
            v0_h,
            resolver_h,
            expected_ptr=raw_ptr,
            where=f"call-{call}",
        )


def test_bool_not_treated_as_raw_ptr() -> None:
    """``bool`` subclasses ``int`` in Python, so ``resolver(True)`` would
    silently be treated as ``cudaStream_t`` pointer 1 without an explicit
    guard. Both v0 and the resolver must reject booleans rather than
    interpreting them as raw pointers.
    """
    op_package = "cuda"
    resolver = _build_resolver(op_package)

    for bad_stream in (True, False):
        with pytest.raises(TypeError, match=r"must not be a bool"):
            _get_or_create_stream_old_version(DEVICE_ID, bad_stream, op_package)
        with pytest.raises(TypeError, match=r"must not be a bool"):
            resolver(bad_stream)


@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_mixed_none_and_explicit_preserve_ptrs(op_package: str) -> None:
    """When ``resolver(None)`` and ``resolver(s)`` are interleaved on the same
    resolver, every call must return the ptr that matches its own input
    (current-stream ptr for ``None``, the wrapper's ptr for ``s``),
    regardless of call order.
    """
    resolver = _build_resolver(op_package)
    s = _make_explicit_stream(op_package)

    # Sanity: the explicit wrapper must NOT alias the current stream --
    # otherwise the two branches resolve to the same ptr and the test is
    # trivially green regardless of cross-contamination.
    current_ptr = _get_or_create_stream_old_version(DEVICE_ID, None, op_package).ptr
    s_ptr = _get_or_create_stream_old_version(DEVICE_ID, s, op_package).ptr
    assert current_ptr != s_ptr, (
        f"{op_package}: test setup: explicit wrapper (0x{s_ptr:x}) aliased the current stream (0x{current_ptr:x})"
    )

    # Alternate long enough to exercise cold + hot paths of both branches
    # in both directions (None→s→None→s is just the two-cycle; the extra
    # repeats force the resolver to reuse its identity slots in
    # non-trivial orderings).
    sequence: list[object] = [None, s, None, s, s, None, None, s]
    for i, req in enumerate(sequence):
        expected = current_ptr if req is None else s_ptr
        v0_h = _get_or_create_stream_old_version(DEVICE_ID, req, op_package)
        resolver_h = resolver(req)
        tag = "None" if req is None else "s"
        _assert_holders_equivalent(
            op_package,
            v0_h,
            resolver_h,
            expected_ptr=expected,
            where=f"iter-{i}-{tag}",
        )


@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_holder_cache_is_shared_across_resolvers(op_package: str) -> None:
    """The resolver's holder factories are module-level ``@lru_cache``s
    partitioned by ``(device_id, package)``, so two resolvers for the same
    key return the *same* ``StreamHolder`` object -- ``is``, not just
    ``==`` -- when asked to resolve the same stream. Checked for both
    factories: the wrapper path hits ``_get_holder_from_external``; the
    ``None`` path hits ``_get_holder_from_current``.
    """
    resolver_a = _impl.StatefulCudaStreamResolver(op_package, DEVICE_ID)
    resolver_b = _impl.StatefulCudaStreamResolver(op_package, DEVICE_ID)
    s = _make_explicit_stream(op_package)

    assert resolver_a(s) is resolver_b(s)
    assert resolver_a(None) is resolver_b(None)


@pytest.mark.parametrize("op_package", _PACKAGES_WITH_MUTABLE_CURRENT_STREAM)
def test_stream_none_multidevice(op_package: str) -> None:
    """Two resolvers bound to different devices must each return *their*
    device's current stream on ``resolver(None)``, never the other's.
    Skipped when fewer than 2 CUDA devices are visible to the process.
    """
    num_devices = _device_count()
    if num_devices < 2:
        pytest.skip(f"{op_package}: need >= 2 CUDA devices for this test, have {num_devices}")

    resolver0 = _build_resolver(op_package, device_id=0)
    resolver1 = _build_resolver(op_package, device_id=1)

    # Install a fresh stream as device 1's current stream; device 0 stays
    # on its default. If per-device isolation is broken, resolver0 will
    # either return the device-1 ptr or the pkg_ptr0/pkg_ptr1 inequality assertion
    # below will fail first.
    [activation] = _activation_ctxs_on(op_package, device_id=1, n=1)
    with activation:
        pkg_ptr0 = _pkg_current_stream_ptr(op_package, 0)
        pkg_ptr1 = _pkg_current_stream_ptr(op_package, 1)
        assert pkg_ptr0 != pkg_ptr1, (
            f"{op_package}: device-0 and device-1 current streams collided "
            f"(0x{pkg_ptr0:x}); test setup didn't actually install a fresh "
            "stream on device 1"
        )

        for device_id, resolver, pkg_ptr in (
            (0, resolver0, pkg_ptr0),
            (1, resolver1, pkg_ptr1),
        ):
            v0_h = _get_or_create_stream_old_version(device_id, None, op_package)
            resolver_h = resolver(None)
            _assert_holders_equivalent(
                op_package,
                v0_h,
                resolver_h,
                expected_ptr=pkg_ptr,
                device_id=device_id,
                where=f"device-{device_id}",
            )


@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_int_branch_unaffected_by_prior_wrapper_call(op_package: str) -> None:
    """A ``resolver(stream.ptr)`` call must return the same holder it
    would return on a fresh resolver, regardless of whether
    ``resolver(stream)`` was called first on the same ptr.

    Branches (3) (raw int) and (4) (wrapper) build their holders from
    different recipes -- branch (3) wraps the ptr via
    ``Package.create_external_stream`` (so ``holder.external`` is an
    ``ExternalStream``); branch (4) reuses the user's wrapper directly
    (so ``holder.external`` is that wrapper). They must therefore not
    cross-pollute via any per-instance shortcut, otherwise the int
    branch's observable result would silently depend on call order.
    """
    if op_package != "cuda":
        maybe_register_package(op_package)
    user_stream = _make_explicit_stream(op_package)
    raw_ptr = package_wrapper.PACKAGE[op_package].to_stream_pointer(user_stream)

    # Reference: a resolver that has only ever been asked the int form.
    resolver_int_only = _impl.StatefulCudaStreamResolver(op_package, DEVICE_ID)
    holder_int_only = resolver_int_only(raw_ptr)

    # The order-sensitive case: wrapper first (hits branch (4) and
    # could write a shared last-ptr-style shortcut if the implementation
    # regresses), then the same ptr as int.
    resolver_wrapper_first = _impl.StatefulCudaStreamResolver(op_package, DEVICE_ID)
    resolver_wrapper_first(user_stream)
    holder_wrapper_first = resolver_wrapper_first(raw_ptr)

    assert holder_wrapper_first is holder_int_only, (
        f"{op_package}: int branch returned a different holder after a prior wrapper call "
        f"(wrapper_first={holder_wrapper_first!r}, int_only={holder_int_only!r}); the "
        "wrapper-built holder leaked into the int branch via a shared per-instance shortcut"
    )
    assert holder_wrapper_first.external is not user_stream, (
        f"{op_package}: int branch returned a holder whose ``external`` is the user's "
        "wrapper instead of the ``Package.create_external_stream`` result"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="user-stream wrapper collected before alloc.free()")
@pytest.mark.parametrize("op_package", _AVAILABLE_PACKAGES)
def test_resolver_holder_keeps_user_stream_alive(op_package: str) -> None:
    """Resolver path counterpart of ``test_default_allocator_user_stream_lifetime``
    in ``test_internal.py``: ``alloc -> holder.obj -> wrapper`` must
    survive the user dropping their reference and all resolver-side
    caches being cleared, otherwise cuda.core's deferred
    ``cudaFreeAsync`` runs against a dangling stream handle.
    """
    resolver = _build_resolver(op_package)
    memory_manager = _MEMORY_MANAGER["cuda"](device_id=DEVICE_ID, logger=None)
    user_stream = _make_explicit_stream(op_package)

    stream_holder = resolver(user_stream)
    alloc = memory_manager.memalloc_async(size=1024, stream=stream_holder.obj)

    # Gated because cuda.core's ``Package.create_stream`` returns
    # ``external`` unchanged, so there is no separate wrapper to weak-
    # ref -- same gate as in the free-function test.
    user_stream_ref = None if op_package == "cuda" else weakref.ref(user_stream)
    holder_ref = weakref.ref(stream_holder)

    # Drop user-side refs and tear down every resolver-side cache that
    # could pin the wrapper, leaving only ``alloc -> holder.obj`` as a
    # potential keeper.
    del stream_holder, user_stream, resolver
    inner_resolver = _resolver_impl.RESOLVERS[DEVICE_ID][op_package]
    for cache in (
        inner_resolver._get_holder_from_external,
        inner_resolver._get_holder_from_wrapper,
        inner_resolver._get_holder_from_current,
    ):
        cache.cache_clear()
    gc.collect()

    assert holder_ref() is None, "stream_holder unexpectedly retained outside the test"
    if op_package != "cuda":
        assert user_stream_ref() is not None, (
            f"{op_package}: user stream wrapper was collected before alloc.free(); "
            "resolver did not retain it through holder.obj"
        )

    # The actual use-after-free trigger if the chain is broken.
    alloc.free()
