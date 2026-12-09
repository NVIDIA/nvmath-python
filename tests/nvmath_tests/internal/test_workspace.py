# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for nvmath._internal.workspace.Workspace.

These tests run on host (no CUDA device required); `utils.device_ctx` is
stubbed and the allocator interfaces are exercised with `Fake*` doubles.
``allocate_perhaps`` is a context manager — every successful allocation lives
inside a ``with`` block, and failure-path coverage drives the exception branch
by raising inside the block.
"""

import contextlib
import logging

import numpy as np
import pytest
from cuda.core import MemoryResource

from nvmath._internal.workspace import HostMemoryManager, MirroredWorkspace, Workspace, numpy_from_pointer
from nvmath.memory import (
    BaseCUDAMemoryManager,
    BaseCUDAMemoryManagerAsync,
    MemoryPointer,
    _BaseCUDAMemoryManagerUnordered,
)


class _Sentinel(Exception):
    """Marker exception raised inside `with` blocks to drive the __exit__
    exception branch deterministically."""


class _FakeBuffer:
    """Duck-typed stand-in for cuda.core.Buffer. Workspace touches `.handle`
    (via ``int()``) and `.close(stream)` — that's the entire surface area.

    cuda.core.Buffer is a Cython class with strict Stream type-validation in
    `close(stream)`, so we can't pass a FakeStream to a real Buffer. This fake
    bypasses that and records both the call and its stream argument."""

    def __init__(self, handle: int, size: int, mr: "_FakeResource"):
        self.handle = handle
        self.size = size
        self._mr = mr

    def close(self, stream=None) -> None:
        self._mr.deallocate(self.handle, self.size, stream=stream)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeEvent:
    """Stand-in for cuda.core.Event. Records host-blocking `sync()` calls.

    Pass ``log`` to also append "event-sync" to a shared, ordered log — the unordered
    release path syncs the event rather than the stream, so tests need to tell the two
    host blocks apart."""

    def __init__(self, log: list[str] | None = None):
        self.syncs: int = 0
        self._log = log

    def sync(self) -> None:
        self.syncs += 1
        if self._log is not None:
            self._log.append("event-sync")


class FakeStream:
    """Minimal Stream stand-in that records `wait()`, `sync()` and `record()` calls."""

    def __init__(self, name: str = "stream"):
        self.name = name
        self.waits: list = []
        self.syncs: int = 0
        self.recorded: list[FakeEvent] = []

    def wait(self, event) -> None:
        self.waits.append(event)

    def sync(self) -> None:
        self.syncs += 1

    def record(self, event: FakeEvent | None = None) -> FakeEvent:
        # Mirrors cuda.core Stream.record(): no arg creates+returns a fresh Event.
        ev = event if event is not None else FakeEvent()
        self.recorded.append(ev)
        return ev

    def __repr__(self) -> str:
        return f"FakeStream({self.name})"


class FakeStreamHolder:
    """Mimics StreamHolder for the fields Workspace touches."""

    def __init__(self, stream: FakeStream | None = None, ptr: int | None = None):
        self.obj = stream if stream is not None else FakeStream()
        self.ctx = contextlib.nullcontext()
        # Raw cudaStream_t handle; MirroredWorkspace passes it to memcpy_async.
        self.ptr = ptr if ptr is not None else id(self.obj)


class _FakeAllocatorBase:
    """Shared bookkeeping for the allocator doubles: bump-pointer addresses, a record of
    every allocation call, and a finalizer that records the freed address.

    Subclasses add exactly one method — the protocol's allocation entry point — which is
    what makes them match a single ``runtime_checkable`` Protocol.

    ``log``, when given, additionally receives "alloc"/"free" entries so a test can assert
    the ordering of allocator calls against the stream's and the event's ops.
    """

    _base_addr: int = 0x1000

    def __init__(self, log: list[str] | None = None, device_id: int = 0, logger=None, base_addr: int | None = None):
        self.device_id = device_id
        self.logger = logger
        self.calls: list = []
        self.freed: list[int] = []
        self._next_addr = self._base_addr if base_addr is None else base_addr
        self._log = log

    def _allocate(self, record: tuple) -> MemoryPointer:
        addr = self._next_addr
        self._next_addr += max(record[1], 1)
        self.calls.append(record)
        if self._log is not None:
            self._log.append("alloc")

        def _finalize(a=addr):
            self.freed.append(a)
            if self._log is not None:
                self._log.append("free")

        return MemoryPointer(addr, record[1], finalizer=_finalize)


class FakeAllocator(_FakeAllocatorBase):
    """Synchronous allocator (`memalloc` only)."""

    _base_addr = 0x1000

    def memalloc(self, size: int) -> MemoryPointer:
        return self._allocate(("memalloc", size))


class FakeAsyncAllocator(_FakeAllocatorBase):
    """Async allocator (`memalloc_async` only)."""

    _base_addr = 0x2000

    def memalloc_async(self, size: int, stream) -> MemoryPointer:
        return self._allocate(("memalloc_async", size, stream))


class LoggingStream(FakeStream):
    """FakeStream that also appends each ordering op to a shared, ordered log.

    Stream ops go into the same log as the allocator's and the event's, so a
    ``log == ["event-sync", "free"]`` assertion is simultaneously a positive check on
    the ordering and a negative check that the stream was never waited on or drained."""

    def __init__(self, log: list[str], name: str = "stream"):
        super().__init__(name)
        self._log = log

    def wait(self, event) -> None:
        self._log.append("wait")
        super().wait(event)

    def sync(self) -> None:
        self._log.append("sync")
        super().sync()


class FakeUnorderedAllocator(_FakeAllocatorBase):
    """Unordered allocator (`memalloc_unordered` only) — accepts no stream anywhere."""

    _base_addr = 0x7000

    def memalloc_unordered(self, size: int) -> MemoryPointer:
        return self._allocate(("memalloc_unordered", size))


class BadAllocator:
    """Allocator that raises TypeError to exercise the protocol error path."""

    device_id = 0

    def memalloc(self, size: int):
        raise TypeError("wrong signature")


class RaisesOnSecondCallAllocator:
    """Sync allocator: succeeds on the first ``memalloc``, raises on subsequent
    calls. Used to simulate grow-OOM — the prior outer method's allocation
    worked, but the grow attempt fails."""

    def __init__(self, device_id: int = 0, logger=None, base_addr: int = 0x6000):
        self.device_id = device_id
        self.logger = logger
        self.calls: list = []
        self._next_addr = base_addr
        self.freed: list[int] = []

    def memalloc(self, size: int) -> MemoryPointer:
        if len(self.calls) >= 1:
            raise RuntimeError("alloc failed (simulated grow OOM)")
        addr = self._next_addr
        self._next_addr += max(size, 1)
        self.calls.append(("memalloc", size))
        return MemoryPointer(addr, size, finalizer=lambda a=addr: self.freed.append(a))


class _FakeResource(MemoryResource):
    """Shared base for the cuda.core.MemoryResource doubles. The ``host`` flag
    drives ``is_host_accessible``. ``deallocate_streams`` records the stream
    argument on each free — Workspace.release() passes ``self.stream`` to
    Buffer.close(), which threads through to the resource's deallocate()."""

    _host: bool

    def __init__(self, base_addr: int):
        self.calls: list = []
        self.freed: list[int] = []
        self.deallocate_streams: list = []
        self._next_addr = base_addr

    def allocate(self, size: int, *, stream=None) -> _FakeBuffer:
        addr = self._next_addr
        self._next_addr += max(size, 1)
        self.calls.append(("allocate", size, stream))
        return _FakeBuffer(handle=addr, size=size, mr=self)

    def deallocate(self, ptr, size, stream=None):
        self.freed.append(int(ptr))
        self.deallocate_streams.append(stream)

    @property
    def is_device_accessible(self) -> bool:
        return True

    @property
    def is_host_accessible(self) -> bool:
        return self._host

    @property
    def device_id(self) -> int:
        return -1 if self._host else 0


class FakePinnedResource(_FakeResource):
    """Host-accessible MemoryResource. Release goes through stream-ordered
    Buffer.close(stream) just like the device-only path — no host sync."""

    _host = True

    def __init__(self, base_addr: int = 0x4000):
        super().__init__(base_addr)


class FakeDeviceResource(_FakeResource):
    """Device-only MemoryResource. Release uses stream.wait(event) +
    stream-ordered Buffer.close(stream)."""

    _host = False

    def __init__(self, base_addr: int = 0x5000):
        super().__init__(base_addr)


class FailingResource(MemoryResource):
    """MemoryResource whose allocate() raises, used to exercise atomic rollback."""

    def allocate(self, size: int, *, stream=None):
        raise RuntimeError("allocate failed")

    def deallocate(self, ptr, size, stream=None):
        pass

    @property
    def is_device_accessible(self) -> bool:
        return True

    @property
    def is_host_accessible(self) -> bool:
        return False

    @property
    def device_id(self) -> int:
        return 0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_device_ctx(monkeypatch):
    """Replace `device_ctx` so tests don't need a real CUDA device."""

    @contextlib.contextmanager
    def _ctx(device_id):
        yield None

    monkeypatch.setattr("nvmath.internal.utils.device_ctx", _ctx)


@pytest.fixture
def logger():
    return logging.getLogger("nvmath.test.workspace")


@pytest.fixture
def make_workspace(logger, stub_device_ctx):
    def _make(*, async_: bool = False, on_allocated=None, label: str = "ws"):
        alloc = FakeAsyncAllocator() if async_ else FakeAllocator()
        ws = Workspace(alloc, logger=logger, label=label, on_allocated=on_allocated)
        return ws, alloc

    return _make


# ---------------------------------------------------------------------------
# Allocation (inside the `with` block)
# ---------------------------------------------------------------------------


def test_size_zero_bypasses_allocator(make_workspace):
    ws, alloc = make_workspace()
    ws.set_size(0)
    holder = FakeStreamHolder()
    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        assert alloc.calls == []
        assert ws_ctx.ptr is not None
        assert ws_ctx.ptr.size == 0
        assert ws_ctx.allocated_size == 0
        # 0-byte sentinel claims ownership the same way a real allocation does — the
        # state machine is uniform across zero and non-zero sizes.
        assert ws_ctx.allocated_here is True
        assert ws_ctx.stream is holder.obj


def test_sync_allocator_path(make_workspace):
    ws, alloc = make_workspace(async_=False)
    ws.set_size(128)
    holder = FakeStreamHolder()
    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        assert alloc.calls == [("memalloc", 128)]
        assert ws_ctx.ptr is not None
        assert ws_ctx.allocated_size == 128
        assert ws_ctx.allocated_here is True
        assert ws_ctx.stream is holder.obj


def test_async_allocator_path(make_workspace):
    ws, alloc = make_workspace(async_=True)
    ws.set_size(256)
    holder = FakeStreamHolder()
    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        assert len(alloc.calls) == 1
        name, size, stream = alloc.calls[0]
        assert name == "memalloc_async"
        assert size == 256
        assert stream is holder.obj
        assert ws_ctx.allocated_here is True


def test_on_allocated_hook(make_workspace):
    seen: list[int] = []
    ws, _ = make_workspace(on_allocated=lambda raw: seen.append(raw))
    ws.set_size(64)
    with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None) as ws_ctx:
        assert len(seen) == 1
        assert seen[0] == ws_ctx.raw_ptr


def test_on_allocated_not_called_for_size_zero(make_workspace):
    seen: list[int] = []
    ws, _ = make_workspace(on_allocated=lambda raw: seen.append(raw))
    ws.set_size(0)
    with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None):
        # The 0-byte fast path bypasses the hook because there is no real
        # allocation to register with the underlying library.
        assert seen == []


def test_allocate_perhaps_reuse(make_workspace):
    """Two sequential `with` blocks (representing two outer methods) reuse the same
    buffer; the allocator is invoked exactly once."""
    ws, alloc = make_workspace()
    ws.set_size(512)
    holder = FakeStreamHolder()

    with ws.allocate_perhaps(holder, get_last_event=None):
        pass  # First outer method

    with ws.allocate_perhaps(holder, get_last_event=None):
        pass  # Second outer method — should reuse

    assert len(alloc.calls) == 1, "Allocator should only be invoked once when size is unchanged"


def test_allocate_perhaps_grow(make_workspace):
    """Growing across two outer methods (set_size between `with` blocks) triggers a
    fresh allocation."""
    ws, alloc = make_workspace()
    holder = FakeStreamHolder()

    ws.set_size(128)
    with ws.allocate_perhaps(holder, get_last_event=None):
        pass

    ws.set_size(256)
    with ws.allocate_perhaps(holder, get_last_event=None):
        pass

    assert [c[1] for c in alloc.calls] == [128, 256]
    assert ws.allocated_size == 256


def test_allocate_perhaps_shrink_no_realloc(make_workspace):
    """Shrinking the requested size between outer methods leaves the larger held
    buffer intact (no shrink rule)."""
    ws, alloc = make_workspace()
    holder = FakeStreamHolder()

    ws.set_size(1024)
    with ws.allocate_perhaps(holder, get_last_event=None):
        pass

    ws.set_size(64)
    with ws.allocate_perhaps(holder, get_last_event=None):
        pass

    assert len(alloc.calls) == 1
    assert ws.allocated_size == 1024  # Old, larger buffer is kept


def test_allocator_typeerror_wrapped(logger, stub_device_ctx):
    """Allocator misimplementing the protocol → wrapped TypeError on __enter__,
    body never runs, the inline rollback clears partial state."""
    ws = Workspace(BadAllocator(), logger=logger)
    ws.set_size(128)

    with pytest.raises(TypeError, match="must conform to the interface in the 'BaseCUDAMemoryManager' protocol"):  # noqa: SIM117
        with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None):
            pytest.fail("body must not run when __enter__ raises")

    assert ws.ptr is None
    assert ws.allocated_size == 0
    assert ws.allocated_here is False


# ---------------------------------------------------------------------------
# Release inside the `with` block
# ---------------------------------------------------------------------------


def test_release_with_event(make_workspace):
    """Explicit release inside a `with` block waits on the event and frees."""
    ws, alloc = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()
    event = object()

    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        addr = ws_ctx.raw_ptr
        ws_ctx.release(event)
        assert holder.obj.waits == [event]
        assert ws_ctx.ptr is None

    assert addr in alloc.freed


def test_release_no_event(make_workspace):
    """release(None) inside a `with` block: no wait, just free."""
    ws, _ = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()

    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        ws_ctx.release(None)
        assert holder.obj.waits == []
        assert ws_ctx.ptr is None


# ---------------------------------------------------------------------------
# Failure paths driven by raising inside the `with` block
# ---------------------------------------------------------------------------


def test_exception_in_block_releases_when_allocated_here(make_workspace):
    """Raise inside a `with` block: the __exit__ exception branch sees
    allocated_here=True and frees the buffer (with a stream wait against the
    consumer's last_compute_event)."""
    ws, alloc = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()
    event = object()
    addr = None

    with pytest.raises(_Sentinel), ws.allocate_perhaps(holder, get_last_event=lambda: event) as ws_ctx:
        addr = ws_ctx.raw_ptr
        raise _Sentinel

    assert addr in alloc.freed
    assert ws.allocated_here is False
    assert holder.obj.waits == [event]


def test_exception_in_block_preserves_inherited_buffer(make_workspace):
    """A `with` block that *inherits* the buffer from a prior outer method (reuse
    short-circuit) must NOT free it on exception — the inherited buffer is still
    valid, freeing it would punish reuse."""
    ws, alloc = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()

    # Prior outer method allocates and exits cleanly.
    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        addr = ws_ctx.raw_ptr

    # Second outer method reuses the buffer, then raises.
    assert ws.allocated_here is False  # Reset by prior exit
    with pytest.raises(_Sentinel), ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        # Reuse short-circuit means allocated_here stays False here
        assert ws_ctx.allocated_here is False
        assert ws_ctx.raw_ptr == addr
        raise _Sentinel

    assert ws.ptr is not None
    assert ws.raw_ptr == addr  # Buffer was preserved
    assert alloc.freed == []
    assert ws.allocated_here is False


# ---------------------------------------------------------------------------
# Pointer plumbing & misc
# ---------------------------------------------------------------------------


def test_raw_ptr_extracts_device_ptr(make_workspace):
    ws, _ = make_workspace()
    ws.set_size(128)
    with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None) as ws_ctx:
        assert ws_ctx.raw_ptr == ws_ctx.ptr.device_ptr


def test_release_no_buffer_held(logger, stub_device_ctx):
    """release() when nothing has been allocated must not raise — the
    workspace's stream is None at that point, and there's nothing to free."""
    ws = Workspace(FakeAllocator(), logger=logger)
    assert ws.stream is None
    # Calling release() unconditionally on a cleanup path of a workspace
    # that was never allocated is a legitimate no-op.
    ws.release(object())
    assert ws.ptr is None


def test_release_idempotent(make_workspace):
    """A second release() after the buffer is gone is a no-op; the
    underlying allocator's finalizer runs exactly once."""
    ws, alloc = make_workspace()
    ws.set_size(128)
    with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None) as ws_ctx:
        addr = ws_ctx.raw_ptr
        ws_ctx.release(None)
    # __exit__ ran, but ptr was already None so nothing further happens.

    ws.release(None)  # External second release: also no-op
    assert ws.ptr is None
    assert len([a for a in alloc.freed if a == addr]) == 1


# ---------------------------------------------------------------------------
# cuda.core.MemoryResource path (e.g. PinnedMemoryResource for host pinned)
# ---------------------------------------------------------------------------


def test_memory_resource_allocator_path(logger, stub_device_ctx):
    """MemoryResource dispatch: __enter__ calls resource.allocate(size, stream)
    and stores the returned Buffer."""
    res = FakePinnedResource()
    ws = Workspace(res, logger=logger, label="pinned ws")
    ws.set_size(256)
    holder = FakeStreamHolder()

    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        assert len(res.calls) == 1
        name, size, stream = res.calls[0]
        assert name == "allocate"
        assert size == 256
        assert stream is holder.obj
        assert isinstance(ws_ctx.ptr, _FakeBuffer)
        assert ws_ctx.allocated_size == 256
        assert ws_ctx.allocated_here is True
        assert ws_ctx.stream is holder.obj


def test_raw_ptr_extracts_buffer_handle(logger, stub_device_ctx):
    """raw_ptr returns int(buffer.handle) via the construction-time-selected
    Workspace._get_ptr_from_buffer extractor."""
    res = FakePinnedResource(base_addr=0xABCD000)
    ws = Workspace(res, logger=logger)
    ws.set_size(128)
    with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None) as ws_ctx:
        assert ws_ctx.raw_ptr == 0xABCD000
        assert ws_ctx.raw_ptr == int(ws_ctx.ptr.handle)


def test_release_pinned_stream_orders_close(logger, stub_device_ctx):
    """Host-accessible MemoryResource: release() does stream.wait(event) +
    stream-ordered Buffer.close(stream) — no host sync. The event is honored
    for host-accessible workspaces just like device-only workspaces."""
    res = FakePinnedResource()
    ws = Workspace(res, logger=logger)
    ws.set_size(128)
    holder = FakeStreamHolder()
    event = object()

    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        addr = ws_ctx.raw_ptr
        ws_ctx.release(event)

    assert holder.obj.syncs == 0  # No host sync
    assert holder.obj.waits == [event]
    assert res.deallocate_streams == [holder.obj]  # close(stream) threaded through
    assert ws.ptr is None
    assert addr in res.freed


def test_release_pinned_idempotent_no_redundant_wait(logger, stub_device_ctx):
    """A second release() on an already-released host-accessible workspace must
    skip the stream.wait() — otherwise an unconditional cleanup-path release()
    would pay for a stream wait every time it runs after the first."""
    res = FakePinnedResource()
    ws = Workspace(res, logger=logger)
    ws.set_size(128)
    holder = FakeStreamHolder()
    event = object()

    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        ws_ctx.release(event)
        assert holder.obj.waits == [event]

    ws.release(event)
    assert holder.obj.waits == [event]  # No additional wait — early return on ptr is None


def test_release_clears_allocated_here(make_workspace):
    """release() inside a `with` block clears allocated_here, so __exit__ on
    success becomes a no-op (it would otherwise try to call _reset on an already-
    cleared flag, which is fine but the invariant is testable)."""
    ws, _ = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()

    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        assert ws_ctx.allocated_here is True
        ws_ctx.release(None)
        assert ws_ctx.allocated_here is False

    # __exit__ ran; flag still False.
    assert ws.allocated_here is False


def test_release_device_resource_uses_stream_wait(logger, stub_device_ctx):
    """For a device-only MemoryResource, release() uses stream.wait(event) +
    stream-ordered Buffer.close(stream) — same ordering rule as the legacy
    device path, plus the stream-threaded close."""
    res = FakeDeviceResource()
    ws = Workspace(res, logger=logger)
    ws.set_size(128)
    holder = FakeStreamHolder()
    event = object()

    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        addr = ws_ctx.raw_ptr
        ws_ctx.release(event)

    assert holder.obj.waits == [event]
    assert holder.obj.syncs == 0
    assert res.deallocate_streams == [holder.obj]
    assert ws.ptr is None
    assert addr in res.freed


def test_memory_resource_reuse(logger, stub_device_ctx):
    """The reuse short-circuit applies uniformly across protocols: a second
    `with` block with the same size does not re-invoke allocate()."""
    res = FakePinnedResource()
    ws = Workspace(res, logger=logger)
    ws.set_size(512)
    holder = FakeStreamHolder()

    with ws.allocate_perhaps(holder, get_last_event=None):
        pass

    with ws.allocate_perhaps(holder, get_last_event=None):
        pass

    assert len(res.calls) == 1


def test_memory_resource_atomic_rollback(logger, stub_device_ctx):
    """A MemoryResource.allocate() that raises in __enter__ triggers the
    inline rollback; the workspace's tracked state is cleared
    and the body never runs."""
    ws = Workspace(FailingResource(), logger=logger)
    ws.set_size(128)

    with pytest.raises(RuntimeError, match="allocate failed"), ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None):
        pytest.fail("body must not run when allocator raises in __enter__")

    assert ws.ptr is None
    assert ws.allocated_size == 0
    assert ws.allocated_here is False


# ---------------------------------------------------------------------------
# Context manager-specific behavior
# ---------------------------------------------------------------------------


def test_context_manager_resets_on_success(make_workspace):
    """The __exit__ success branch clears allocated_here — observable as
    allocated_here=False after the with block ends. ptr is preserved for reuse."""
    ws, _ = make_workspace()
    ws.set_size(128)
    with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None) as ws_ctx:
        assert ws_ctx.allocated_here is True
    assert ws.allocated_here is False
    # ptr is preserved for reuse on the next outer method.
    assert ws.ptr is not None


def test_context_manager_releases_on_exception(make_workspace):
    """The __exit__ exception branch frees a buffer this call allocated —
    observable as allocated_here=False, ptr=None, allocator's free was called."""
    ws, alloc = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()
    addr = None

    with pytest.raises(_Sentinel), ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        addr = ws_ctx.raw_ptr
        raise _Sentinel

    assert ws.allocated_here is False
    assert ws.ptr is None
    assert addr in alloc.freed


def test_context_manager_get_last_event_late_bound(make_workspace):
    """The get_last_event callable is read at __exit__ time, not __enter__ time —
    so a value the consumer assigns *inside* the block is what the exception
    path observes."""
    ws, _ = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()

    state = {"event": None}

    with pytest.raises(_Sentinel), ws.allocate_perhaps(holder, get_last_event=lambda: state["event"]):
        late_event = object()
        state["event"] = late_event  # Assigned mid-block
        raise _Sentinel

    # The mid-block-assigned event is what got waited on, not the None at __enter__.
    assert holder.obj.waits == [late_event]


def test_context_manager_case_a_reentrancy_check(logger, stub_device_ctx):
    """Manually setting allocated_here=True simulates a prior outer method leaking
    the flag. Entering a fresh `with` block must trip the case-A reentrancy
    check at __enter__, regardless of whether the body would have
    short-circuited or allocated fresh."""
    ws = Workspace(FakeAllocator(), logger=logger)
    ws.set_size(128)
    ws.allocated_here = True  # Simulate leak from prior outer method

    with pytest.raises(RuntimeError, match=r"allocated_here.*was True on entry"):  # noqa: SIM117
        with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None):
            pytest.fail("body must not run when __enter__ reentrancy check fires")


def test_nested_with_blocks_fire_case_a(make_workspace):
    """Nested `with` blocks on the same Workspace are a contract violation — the
    inner __enter__'s case-A reentrancy check catches them. The outer block
    remains valid; the RuntimeError propagates out via the inner __exit__'s
    exception branch (which frees the outer's buffer too — the outer block
    sees a workspace whose buffer was freed under it, but the error has
    already cancelled the program flow)."""
    ws, _ = make_workspace()
    ws.set_size(128)

    with pytest.raises(RuntimeError, match=r"allocated_here.*was True on entry"):  # noqa: SIM117
        with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None):
            with ws.allocate_perhaps(FakeStreamHolder(), get_last_event=None):
                pytest.fail("inner body must not run")


def test_release_within_with_block_clean_exit(make_workspace):
    """Calling release() mid-block clears allocated_here; the success-path
    __exit__'s allocated_here clear is then a redundant write."""
    ws, alloc = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()

    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        addr = ws_ctx.raw_ptr
        ws_ctx.release(None)
        # Inside the block, post-release: ptr cleared, allocated_here cleared.
        assert ws_ctx.ptr is None
        assert ws_ctx.allocated_here is False

    # __exit__ saw allocated_here=False and did its no-op reset.
    assert ws.allocated_here is False
    assert addr in alloc.freed


def test_release_within_with_block_then_exception(make_workspace):
    """Release mid-block, then raise: __exit__ exception branch sees
    allocated_here=False (cleared by release) and skips redundant release;
    the buffer's free was already called by the explicit release."""
    ws, alloc = make_workspace()
    ws.set_size(128)
    holder = FakeStreamHolder()
    event = object()
    addr = None

    with pytest.raises(_Sentinel), ws.allocate_perhaps(holder, get_last_event=lambda: event) as ws_ctx:
        addr = ws_ctx.raw_ptr
        ws_ctx.release(event)
        assert holder.obj.waits == [event]  # Waited once, by the explicit release
        raise _Sentinel

    # Only the explicit release waited on the event; __exit__ saw allocated_here=False
    # and didn't issue another wait or free.
    assert holder.obj.waits == [event]
    assert addr in alloc.freed
    assert len([a for a in alloc.freed if a == addr]) == 1, "Buffer freed exactly once"
    assert ws.allocated_here is False


# ---------------------------------------------------------------------------
# Grow-path cleanup: the held buffer is released (with stream ordering) before
# the fresh allocation overwrites self.ptr. Without this, the old Buffer's
# __del__ would run unordered against any pending compute that was still
# reading it.
# ---------------------------------------------------------------------------


def test_grow_releases_old_buffer_with_event(make_workspace):
    """Grow path with a sync allocator: the old buffer's free was called before
    the second block's body runs, AND the consumer's event was waited on."""
    ws, alloc = make_workspace()
    holder = FakeStreamHolder()
    event = object()

    ws.set_size(128)
    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        small_addr = ws_ctx.raw_ptr

    ws.set_size(256)
    with ws.allocate_perhaps(holder, get_last_event=lambda: event) as ws_ctx:
        # Grow-cleanup release ran inside __enter__ before the fresh alloc.
        assert small_addr in alloc.freed
        assert holder.obj.waits == [event]
        assert ws_ctx.allocated_size == 256
        assert ws_ctx.raw_ptr != small_addr  # Fresh allocation


def test_grow_with_pinned_resource_stream_orders_close(logger, stub_device_ctx):
    """Host-accessible MemoryResource grow: release uses stream.wait(event) +
    stream-ordered Buffer.close(stream) — same path as device-only. The host is
    no longer blocked on a stream.sync() during pinned-buffer release. The
    consumer's get_last_event is honored, just like device-only."""
    res = FakePinnedResource()
    ws = Workspace(res, logger=logger)
    holder = FakeStreamHolder()
    event = object()

    ws.set_size(128)
    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        small_addr = ws_ctx.raw_ptr

    ws.set_size(256)
    with ws.allocate_perhaps(holder, get_last_event=lambda: event):
        # Grow-cleanup release ran inside __enter__ before the fresh alloc.
        assert holder.obj.syncs == 0  # No host sync
        assert holder.obj.waits == [event]
        assert small_addr in res.freed
        assert res.deallocate_streams == [holder.obj]  # close(stream) threaded


def test_grow_with_device_resource_uses_stream_wait(logger, stub_device_ctx):
    """Device-only MemoryResource grow: release uses stream.wait(event) +
    stream-ordered Buffer.close(stream). Verifies the get_last_event callable
    is what gets passed through to release on the device path."""
    res = FakeDeviceResource()
    ws = Workspace(res, logger=logger)
    holder = FakeStreamHolder()
    event = object()

    ws.set_size(128)
    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        small_addr = ws_ctx.raw_ptr

    ws.set_size(256)
    with ws.allocate_perhaps(holder, get_last_event=lambda: event):
        assert holder.obj.waits == [event]
        assert holder.obj.syncs == 0
        assert small_addr in res.freed
        assert res.deallocate_streams == [holder.obj]  # close(stream) threaded


def test_grow_failure_releases_old_buffer_then_lands_in_empty(logger, stub_device_ctx):
    """Grow failure: release-then-allocate ordering means the old buffer is
    cleanly freed BEFORE the new alloc is attempted. If the new alloc raises,
    the inline rollback clears state, and the workspace lands in Empty — but
    the old buffer was already cleaned up (no leak). Documents the
    release-then-allocate tradeoff: the consumer has lost the still-valid
    old buffer."""
    alloc = RaisesOnSecondCallAllocator()
    ws = Workspace(alloc, logger=logger)
    holder = FakeStreamHolder()
    event = object()

    ws.set_size(128)
    with ws.allocate_perhaps(holder, get_last_event=None) as ws_ctx:
        small_addr = ws_ctx.raw_ptr

    ws.set_size(256)
    with pytest.raises(RuntimeError, match="alloc failed"), ws.allocate_perhaps(holder, get_last_event=lambda: event):
        pytest.fail("body must not run when grow's fresh alloc raises")

    assert small_addr in alloc.freed  # Old buffer was released cleanly
    assert holder.obj.waits == [event]  # Stream wait happened during grow-cleanup
    assert ws.ptr is None  # inline rollback returned state to Empty
    assert ws.allocated_size == 0
    assert ws.allocated_here is False
    assert ws.stream is None


def test_grow_late_binds_event(make_workspace):
    """get_last_event is read at the next __enter__'s grow time, so a value
    updated *between* `with` blocks is what gets waited on. Proves the callable
    isn't captured at the prior block's exit time."""
    ws, alloc = make_workspace()
    holder = FakeStreamHolder()

    state = {"event": None}

    ws.set_size(128)
    with ws.allocate_perhaps(holder, get_last_event=lambda: state["event"]):
        small_addr = ws.raw_ptr
        state["event"] = object()  # Consumer records a compute event mid-block.
    first_event = state["event"]

    # Update the consumer's tracked event before the next outer method.
    state["event"] = object()
    second_event = state["event"]

    ws.set_size(256)
    with ws.allocate_perhaps(holder, get_last_event=lambda: state["event"]):
        assert small_addr in alloc.freed
        # Late binding: the *current* value of state["event"] is what got waited on.
        assert holder.obj.waits == [second_event]
        assert second_event is not first_event


# ---------------------------------------------------------------------------
# HostMemoryManager (host-only _BaseCUDAMemoryManagerUnordered, no cuda.core)
# ---------------------------------------------------------------------------


class TestHostMemoryManager:
    """Unit tests for HostMemoryManager in isolation.

    These tests do not exercise Workspace; they verify the class satisfies the
    _BaseCUDAMemoryManagerUnordered contract on its own — real NumPy-backed
    allocations, so we can also assert ctypes round-trip and real GC behavior.
    """

    def test_accessibility_flags(self):
        # device_id is fixed at -1 (not a constructor argument): host memory isn't
        # bound to a device, and Workspace never dereferences it into a device
        # context because is_device_accessible=False.
        hm = HostMemoryManager()
        assert hm.is_device_accessible is False
        assert hm.device_id == -1

    def test_memalloc_unordered_returns_pointer_with_size_and_device_ptr(self):
        hm = HostMemoryManager()
        ptr = hm.memalloc_unordered(64)
        assert isinstance(ptr, MemoryPointer)
        assert ptr.size == 64
        assert ptr.device_ptr != 0  # numpy.empty(64) yields a real address

    def test_distinct_allocations_have_distinct_device_ptr(self):
        hm = HostMemoryManager()
        a = hm.memalloc_unordered(64)
        b = hm.memalloc_unordered(64)
        assert a.device_ptr != b.device_ptr

    def test_free_releases_backing_array(self, np_empty_spy):
        """free() must drop the last strong reference to the backing ndarray, so it
        becomes collectable — not just marked freed."""
        hm = HostMemoryManager()
        ptr = hm.memalloc_unordered(32)
        (arr_ref,) = np_empty_spy
        assert arr_ref() is not None  # still alive: finalizer hasn't run

        ptr.free()
        assert arr_ref() is None  # finalizer's `del arr` was the last reference

    def test_double_free_raises(self):
        hm = HostMemoryManager()
        ptr = hm.memalloc_unordered(16)
        ptr.free()
        with pytest.raises(RuntimeError, match="already been freed"):
            ptr.free()

    def test_ctypes_roundtrip_before_free(self):
        """Bytes written through device_ptr are readable back through a second
        ctypes view at the same address, while the buffer is still live."""
        import ctypes

        hm = HostMemoryManager()
        ptr = hm.memalloc_unordered(32)
        write_view = (ctypes.c_char * 32).from_address(ptr.device_ptr)
        write_view[:8] = b"abcdefgh"
        read_view = (ctypes.c_char * 8).from_address(ptr.device_ptr)
        assert bytes(read_view) == b"abcdefgh"
        ptr.free()

    def test_zero_byte_allocation_safe(self):
        """memalloc_unordered(0) must not crash; free() must not raise.

        numpy.empty(0) is well-defined and has a valid (if non-dereferenceable)
        ctypes.data; we just need the lifecycle to round-trip cleanly.
        """
        hm = HostMemoryManager()
        ptr = hm.memalloc_unordered(0)
        assert ptr.size == 0
        ptr.free()


# ---------------------------------------------------------------------------
# Workspace in CUDA-less mode (allocator is_device_accessible=False)
# ---------------------------------------------------------------------------


@pytest.fixture
def trip_device_ctx(monkeypatch):
    """Replace ``utils.device_ctx`` with a function that fails if entered.

    Distinct from ``stub_device_ctx`` (which silently no-ops), this fixture
    *asserts* that the host-only ``Workspace`` path never enters the device
    context. If the implementation accidentally calls ``device_ctx`` for a
    host-only allocator, the test surfaces it as a clean failure.
    """

    def _ctx(device_id):
        raise AssertionError(f"device_ctx({device_id}) was entered in a path expected to be CUDA-free.")

    monkeypatch.setattr("nvmath.internal.utils.device_ctx", _ctx)


class TestCUDAlessWorkspace:
    """Workspace running with no CUDA driver involvement.

    Triggered when the allocator's ``is_device_accessible`` attribute is ``False`` —
    a ``cuda.core.MemoryResource`` with that flag set, or a
    ``_BaseCUDAMemoryManagerUnordered`` implementation that opts out of it (e.g.
    ``HostMemoryManager``). These tests install a tripwire on ``utils.device_ctx`` to
    assert the host-only path really doesn't reach into the CUDA driver.
    """

    def test_host_memory_manager_no_device_ctx_no_stream(self, logger, trip_device_ctx):
        """Allocate via HostMemoryManager without entering device_ctx or a stream
        context. raw_ptr is a usable host address (ctypes round-trip)."""
        import ctypes

        hm = HostMemoryManager()
        ws = Workspace(hm, logger=logger)
        ws.set_size(64)
        with ws.allocate_perhaps(None, get_last_event=None):
            addr = ws.raw_ptr
            assert addr != 0
            write_view = (ctypes.c_char * 64).from_address(addr)
            write_view[:8] = b"abcdefgh"
            # A second ctypes view at the same address confirms the write landed in
            # real, independently-addressable memory (not e.g. a Python-side copy).
            read_view = (ctypes.c_char * 8).from_address(addr)
            assert bytes(read_view) == b"abcdefgh"
            # No CUDA stream was retained on Workspace.
            assert ws.stream is None
        # On normal exit the buffer is kept for reuse, like every other path.
        assert ws.ptr is not None
        assert ws.allocated_size == 64

    def test_pinned_resource_uses_device_path(self, logger, stub_device_ctx):
        """PinnedMemoryResource is host-accessible AND device-accessible (mapped),
        so it needs the stream for ordered close. The host-only dispatch must
        NOT trigger for it."""
        res = FakePinnedResource()  # is_device_accessible=True (pinned/mapped)
        ws = Workspace(res, logger=logger)
        assert ws._is_device_accessible is True
        ws.set_size(128)
        holder = FakeStreamHolder()
        with ws.allocate_perhaps(holder, get_last_event=None):
            # Real stream threaded through the allocator and retained.
            assert ws.stream is holder.obj
            assert res.calls == [("allocate", 128, holder.obj)]

    def test_pinned_with_none_stream_holder_raises_type_error(self, logger, stub_device_ctx):
        """Defensive: a device-accessible MR with stream_holder=None is a
        programming error (the resource needs the stream for ordered close)."""
        res = FakePinnedResource()
        ws = Workspace(res, logger=logger)
        ws.set_size(32)
        with pytest.raises(TypeError, match="requires stream_holder"), ws.allocate_perhaps(None, get_last_event=None):
            pass

    def test_release_frees_without_device_ctx_or_stream(self, logger, trip_device_ctx, np_empty_spy):
        """release() in host-only mode (HostMemoryManager) must free the buffer with
        no stream wait and no device_ctx — but the dealloc must still fire."""
        hm = HostMemoryManager()
        ws = Workspace(hm, logger=logger)
        ws.set_size(64)
        with ws.allocate_perhaps(None, get_last_event=None) as ws_ctx:
            (arr_ref,) = np_empty_spy
            assert arr_ref() is not None
            ws_ctx.release(None)
            assert arr_ref() is None  # the backing array was actually released
        assert ws.ptr is None

    def test_is_device_accessible_cache_per_allocator_kind(self, logger):
        """_is_device_accessible mirrors the allocator's is_device_accessible attribute
        and drives the device + stream context dispatch."""
        # HostMemoryManager (unordered protocol, opts out of device-accessibility).
        assert Workspace(HostMemoryManager(), logger=logger)._is_device_accessible is False
        # Pinned MR (host-accessible AND device-accessible — pinned memory is mapped).
        assert Workspace(FakePinnedResource(), logger=logger)._is_device_accessible is True
        # Device-only MR.
        assert Workspace(FakeDeviceResource(), logger=logger)._is_device_accessible is True
        # Legacy allocators with no is_device_accessible attribute — device-accessible
        # by default (FakeAllocator is BaseCUDAMemoryManager, not the unordered protocol).
        assert Workspace(FakeAllocator(), logger=logger)._is_device_accessible is True
        # An unordered allocator that does NOT opt out is also device-accessible by
        # default (e.g. NvshmemMemoryManager, CublasMpMemoryManager).
        assert Workspace(FakeUnorderedAllocator(), logger=logger, device_id=0)._is_device_accessible is True

    def test_grow_path_works_without_cuda(self, logger, trip_device_ctx, np_empty_spy):
        """set_size(small) -> allocate -> set_size(big) -> allocate releases
        the old buffer and allocates a new one, all without CUDA."""
        hm = HostMemoryManager()
        ws = Workspace(hm, logger=logger)
        ws.set_size(32)
        with ws.allocate_perhaps(None, get_last_event=None):
            small_addr = ws.raw_ptr
        (small_ref,) = np_empty_spy
        ws.set_size(256)
        with ws.allocate_perhaps(None, get_last_event=None):
            big_addr = ws.raw_ptr
            assert big_addr != small_addr
            assert ws.allocated_size == 256
        # Old buffer was released on the grow path.
        assert small_ref() is None

    def test_zero_byte_with_host_memory_manager_takes_legacy_shortcut(self, logger, trip_device_ctx, np_empty_spy):
        """The 0-byte fast path that returns a MemoryPointer(0,0) sentinel fires for
        every non-MemoryResource allocator, including HostMemoryManager — the
        allocator's memalloc_unordered is never called."""
        hm = HostMemoryManager()
        ws = Workspace(hm, logger=logger)
        ws.set_size(0)
        with ws.allocate_perhaps(None, get_last_event=None):
            assert ws.ptr is not None
            assert ws.size == 0
            assert ws.raw_ptr == 0
        assert np_empty_spy == []  # memalloc_unordered(0) never reached numpy.empty

    def test_zero_byte_with_memory_resource_does_not_take_legacy_shortcut(self, logger, trip_device_ctx):
        """The 0-byte sentinel shortcut is specific to non-MemoryResource allocators
        (Workspace._allocate_perhaps checks `not isinstance(allocator, MemoryResource)`).
        A host-only MemoryResource — no longer shipped in-tree, since HostMemoryManager
        replaced that role, but still a valid third-party shape — must keep dispatching
        through allocate(0) for a real Buffer rather than taking the sentinel shortcut."""

        class HostOnlyResource(MemoryResource):
            def __init__(self):
                self.calls: list = []

            def allocate(self, size: int, *, stream=None):
                self.calls.append(size)
                return _FakeBuffer(handle=0x9000, size=size, mr=self)

            def deallocate(self, ptr, size, stream=None):
                pass

            @property
            def is_device_accessible(self) -> bool:
                return False

            @property
            def is_host_accessible(self) -> bool:
                return True

            @property
            def device_id(self) -> int:
                return -1

        mr = HostOnlyResource()
        ws = Workspace(mr, logger=logger)
        ws.set_size(0)
        with ws.allocate_perhaps(None, get_last_event=None):
            # Real Buffer of size 0, not a sentinel MemoryPointer.
            assert ws.ptr is not None
            assert ws.size == 0
            _ = ws.raw_ptr  # must not raise
        assert mr.calls == [0]  # allocate(0) was actually called, unlike the sentinel path

    def test_device_path_unchanged_with_real_stream_holder(self, logger, stub_device_ctx):
        """Regression guard: a device-accessible MR with a real stream_holder
        still enters device_ctx and threads the stream through allocator + release."""
        # Use stub_device_ctx (yields None) — the host-only branch must NOT
        # be selected here, but we still want to skip a real CUDA device.
        res = FakePinnedResource()
        ws = Workspace(res, logger=logger)
        ws.set_size(32)
        holder = FakeStreamHolder()
        with ws.allocate_perhaps(holder, get_last_event=None):
            assert ws.stream is holder.obj
            assert res.calls == [("allocate", 32, holder.obj)]

    def test_numpy_view_typed_roundtrip_via_ctypes(self, logger, trip_device_ctx):
        """End-to-end shape that the planned NumPyWorkspaceView wraps: build a
        typed numpy view over the workspace buffer, fill via numpy, read back.

        Until NumPyWorkspaceView lands (see internal/design/NUMPYVIEW.md), this
        validates the underlying contract: HostMemoryManager + Workspace +
        ctypes.from_address + np.ndarray(buffer=...) round-trip cleanly.
        """
        import ctypes

        import numpy as np

        hm = HostMemoryManager()
        ws = Workspace(hm, logger=logger)
        ws.set_size(64)  # 16 float32 elements
        with ws.allocate_perhaps(None, get_last_event=None):
            addr = ws.raw_ptr
            c_buf = (ctypes.c_char * 64).from_address(addr)
            view = np.ndarray(shape=(16,), dtype=np.float32, buffer=c_buf)
            view[:] = np.arange(16, dtype=np.float32)
            # Re-derive the view to confirm the writes are persisted in the
            # underlying buffer (not just an unrelated copy).
            view2 = np.ndarray(shape=(16,), dtype=np.float32, buffer=c_buf)
            np.testing.assert_array_equal(view2, np.arange(16, dtype=np.float32))

    def test_third_party_device_allocator_without_device_id_attr_requires_explicit_kwarg(self, logger):
        """Workspace pulls device_id from the allocator by default. A third-party
        legacy allocator that doesn't expose device_id (e.g. doesn't follow the
        in-tree convention) must either grow the attribute or pass device_id
        explicitly to Workspace; otherwise construction fails fast."""

        class ThirdPartyAlloc:
            """Conforms to BaseCUDAMemoryManager Protocol but lacks device_id."""

            def memalloc(self, size: int) -> MemoryPointer:
                return MemoryPointer(0xDEADBEEF, size, finalizer=None)

        # Default path: no device_id on allocator, none passed → TypeError.
        with pytest.raises(TypeError, match="could not infer device_id"):
            Workspace(ThirdPartyAlloc(), logger=logger)

        # Escape hatch: passing device_id explicitly succeeds.
        ws = Workspace(ThirdPartyAlloc(), logger=logger, device_id=0)
        assert ws._device_id == 0


# ---------------------------------------------------------------------------
# MirroredWorkspace: host<->device copies and the raw_ptr_host barrier
# ---------------------------------------------------------------------------


def _make_mirror(logger, size, *, host_base=0x4000, dev_base=0x5000):
    """Build a MirroredWorkspace over host-pinned + device MemoryResource doubles."""
    host = FakePinnedResource(base_addr=host_base)
    dev = FakeDeviceResource(base_addr=dev_base)
    mw = MirroredWorkspace(host, dev, logger, device_id=0, label="mw")
    mw.set_size(size)
    return mw, host, dev


@pytest.fixture
def memcpy_spy(monkeypatch):
    """Capture (dst, src, size, stream_ptr) for each memcpy_async the module issues."""
    calls: list[tuple[int, int, int, int]] = []

    def _spy(dst, src, size, stream):
        calls.append((dst, src, size, stream))

    monkeypatch.setattr("nvmath._internal.workspace.memcpy_async", _spy)
    return calls


class TestMirroredWorkspaceSync:
    def test_copy_to_device_copies_and_records(self, logger, stub_device_ctx, memcpy_spy):
        mw, host, dev = _make_mirror(logger, 64)
        holder = FakeStreamHolder()
        with mw.allocate_perhaps(holder, get_last_event=None):
            dev_ptr = mw.raw_ptr_device
            host_ptr = mw._host.raw_ptr
            mw.copy_to_device(holder)
            # H->D: destination is device, source is host.
            assert memcpy_spy == [(dev_ptr, host_ptr, 64, holder.ptr)]
            assert isinstance(mw.last_copy_event, FakeEvent)
            assert mw.last_copy_event is holder.obj.recorded[-1]

    def test_copy_to_host_copies_and_records(self, logger, stub_device_ctx, memcpy_spy):
        mw, host, dev = _make_mirror(logger, 64)
        holder = FakeStreamHolder()
        with mw.allocate_perhaps(holder, get_last_event=None):
            dev_ptr = mw.raw_ptr_device
            host_ptr = mw._host.raw_ptr
            mw.copy_to_host(holder)
            # D->H: destination is host, source is device.
            assert memcpy_spy == [(host_ptr, dev_ptr, 64, holder.ptr)]
            assert mw.last_copy_event is holder.obj.recorded[-1]

    def test_raw_ptr_host_is_plain_no_barrier(self, logger, stub_device_ctx, memcpy_spy):
        # raw_ptr_host is a plain property — it does NOT auto-sync last_copy_event.
        # The consumer must drain the event manually before accessing the host buffer.
        mw, host, dev = _make_mirror(logger, 32)
        holder = FakeStreamHolder()
        with mw.allocate_perhaps(holder, get_last_event=None):
            mw.copy_to_host(holder)
            ev = mw.last_copy_event
            assert ev.syncs == 0
            _ = mw.raw_ptr_host  # plain property: does not touch ev
            assert ev.syncs == 0
            assert mw.last_copy_event is ev  # event still pending
            # Consumer is responsible for syncing before reading the host buffer.
            mw.last_copy_event.sync()
            mw.last_copy_event = None
            assert ev.syncs == 1
            assert mw.last_copy_event is None

    def test_raw_ptr_device_never_drains(self, logger, stub_device_ctx, memcpy_spy):
        mw, host, dev = _make_mirror(logger, 32)
        holder = FakeStreamHolder()
        with mw.allocate_perhaps(holder, get_last_event=None):
            mw.copy_to_device(holder)
            ev = mw.last_copy_event
            _ = mw.raw_ptr_device  # device access is stream-ordered: no host block
            assert ev.syncs == 0
            assert mw.last_copy_event is ev

    def test_size_zero_no_copy_no_event(self, logger, stub_device_ctx, memcpy_spy):
        mw, host, dev = _make_mirror(logger, 0)
        holder = FakeStreamHolder()
        with mw.allocate_perhaps(holder, get_last_event=None):
            mw.copy_to_device(holder)
            mw.copy_to_host(holder)
            assert memcpy_spy == []
            assert holder.obj.recorded == []
            assert mw.last_copy_event is None
            _ = mw.raw_ptr_host  # safe: no pending event, plain property

    def test_release_clears_pending_event(self, logger, stub_device_ctx, memcpy_spy):
        mw, host, dev = _make_mirror(logger, 16)
        holder = FakeStreamHolder()
        with mw.allocate_perhaps(holder, get_last_event=None):
            mw.copy_to_device(holder)
            assert mw.last_copy_event is not None
            mw.release(None)  # buffer freed: pending event must be dropped
            assert mw.last_copy_event is None

    def test_normal_exit_preserves_pending_event(self, logger, stub_device_ctx, memcpy_spy):
        # Buffers are kept for reuse on normal exit, so a copy enqueued but not yet
        # drained must still be honored by the consumer at the next execute call.
        mw, host, dev = _make_mirror(logger, 16)
        holder = FakeStreamHolder()
        with mw.allocate_perhaps(holder, get_last_event=None):
            mw.copy_to_host(holder)
            ev = mw.last_copy_event
        assert mw.last_copy_event is ev  # survived normal exit
        with mw.allocate_perhaps(holder, get_last_event=None):  # reuse (no realloc)
            # Consumer must drain manually before accessing the host buffer.
            mw.last_copy_event.sync()
            mw.last_copy_event = None
            assert ev.syncs == 1
            assert mw.last_copy_event is None

    def test_exception_exit_clears_pending_event(self, logger, stub_device_ctx, memcpy_spy):
        mw, host, dev = _make_mirror(logger, 16)
        holder = FakeStreamHolder()
        with pytest.raises(_Sentinel), mw.allocate_perhaps(holder, get_last_event=None):
            mw.copy_to_device(holder)
            assert mw.last_copy_event is not None
            raise _Sentinel  # inner halves release; event must be dropped
        assert mw.last_copy_event is None


class TestNumpyFromPointer:
    """`numpy_from_pointer` wraps a raw host address as a zero-copy numpy view.

    Each case keeps a live `np.empty`/`np.zeros` buffer as the address owner so the
    pointer stays valid for the test's duration; the view aliases `owner.ctypes.data`.
    Pure host — no CUDA device or `Fake*` doubles needed.
    """

    def test_aliases_zero_copy_writethrough(self):
        owner = np.zeros(16, dtype=np.uint8)
        view = numpy_from_pointer(owner.ctypes.data, (4,), np.int32)
        assert view.flags.writeable
        # Write through the view -> visible in the backing buffer.
        view[:] = [1, 2, 3, 4]
        assert list(owner.view(np.int32)) == [1, 2, 3, 4]
        # Write through the backing buffer -> visible in the view (vice-versa).
        owner.view(np.int32)[2] = 99
        assert view[2] == 99

    def test_scalar_shape_is_zero_d(self):
        owner = np.zeros(4, dtype=np.uint8)
        view = numpy_from_pointer(owner.ctypes.data, (), np.int32)
        assert view.shape == ()
        view[()] = 7
        assert view.item() == 7

    def test_int_shape_gives_1d(self):
        owner = np.zeros(5 * 4, dtype=np.uint8)
        view = numpy_from_pointer(owner.ctypes.data, 5, np.int32)
        assert view.shape == (5,)

    def test_2d_shape_c_contiguous(self):
        owner = np.zeros(2 * 3 * 4, dtype=np.uint8)
        view = numpy_from_pointer(owner.ctypes.data, (2, 3), np.int32)
        assert view.shape == (2, 3)
        assert view.flags.c_contiguous
        view[:] = [[1, 2, 3], [4, 5, 6]]
        assert list(owner.view(np.int32)) == [1, 2, 3, 4, 5, 6]

    def test_byte_span_matches_shape_times_itemsize(self):
        owner = np.zeros(64, dtype=np.uint8)
        view = numpy_from_pointer(owner.ctypes.data, (3, 5), np.float64)
        assert view.size == 15
        assert view.nbytes == 15 * np.dtype(np.float64).itemsize

    def test_dtype_by_name(self):
        owner = np.zeros(8, dtype=np.uint8)
        view = numpy_from_pointer(owner.ctypes.data, 2, "int32")
        view[:] = [10, 20]
        assert list(owner.view(np.int32)) == [10, 20]

    def test_complex128_dtype(self):
        # complex128 is exactly the dtype np.ctypeslib.as_ctypes_type rejects; the
        # c_byte + frombuffer path handles it.
        owner = np.zeros(2 * 16, dtype=np.uint8)
        view = numpy_from_pointer(owner.ctypes.data, 2, np.complex128)
        view[:] = [1 + 2j, 3 - 4j]
        assert list(owner.view(np.complex128)) == [1 + 2j, 3 - 4j]

    def test_structured_dtype(self):
        # Structured dtypes also defeat as_ctypes_type in general; verify field access.
        dt = np.dtype([("a", np.int32), ("b", np.float64)])
        owner = np.zeros(dt.itemsize, dtype=np.uint8)
        view = numpy_from_pointer(owner.ctypes.data, 1, dt)
        view[0]["a"] = 5
        view[0]["b"] = 2.5
        readback = owner.view(dt)
        assert readback[0]["a"] == 5
        assert readback[0]["b"] == 2.5

    def test_reinterpret_same_address_different_dtype(self):
        owner = np.zeros(8, dtype=np.uint8)
        as_i32 = numpy_from_pointer(owner.ctypes.data, 2, np.int32)
        as_i64 = numpy_from_pointer(owner.ctypes.data, 1, np.int64)
        as_i32[:] = [0, 1]  # low word 0, high word 1
        assert as_i64.item() == (1 << 32)


# ---------------------------------------------------------------------------
# _BaseCUDAMemoryManagerUnordered
# ---------------------------------------------------------------------------


def _make_unordered(logger, size, **kwargs):
    """Workspace over a FakeUnorderedAllocator, plus the shared log and stream holder."""
    log: list[str] = []
    alloc = FakeUnorderedAllocator(log)
    ws = Workspace(alloc, logger=logger, label="unordered ws", **kwargs)
    ws.set_size(size)
    return ws, alloc, log, FakeStreamHolder(LoggingStream(log))


class TestUnorderedProtocolDispatch:
    """The three legacy protocols must stay mutually exclusive: dispatch is
    structural, and each protocol declares a differently-named allocation method.
    If these ever overlap, Workspace silently picks the wrong ordering strategy."""

    def test_unordered_allocator_matches_only_its_own_protocol(self):
        alloc = FakeUnorderedAllocator()
        assert isinstance(alloc, _BaseCUDAMemoryManagerUnordered)
        assert not isinstance(alloc, BaseCUDAMemoryManager)
        assert not isinstance(alloc, BaseCUDAMemoryManagerAsync)

    def test_ordered_allocators_do_not_match_unordered(self):
        assert not isinstance(FakeAllocator(), _BaseCUDAMemoryManagerUnordered)
        assert not isinstance(FakeAsyncAllocator(), _BaseCUDAMemoryManagerUnordered)

    def test_uses_memalloc_unordered_with_no_stream(self, logger, stub_device_ctx):
        ws, alloc, _log, holder = _make_unordered(logger, 128)
        with ws.allocate_perhaps(holder, get_last_event=None):
            pass
        # No stream argument anywhere in the call — that's the whole point.
        assert alloc.calls == [("memalloc_unordered", 128)]


class TestUnorderedStreamOrdering:
    """Workspace owns the ordering for this protocol: a host drain of the
    allocation stream before freeing. Allocation needs no drain — a fresh buffer
    cannot be referenced by work already enqueued on the stream."""

    def test_allocation_does_not_drain(self, logger, stub_device_ctx):
        ws, _alloc, log, holder = _make_unordered(logger, 128)
        with ws.allocate_perhaps(holder, get_last_event=None):
            assert log == ["alloc"]
        assert holder.obj.syncs == 0

    def test_release_syncs_the_event_then_frees(self, logger, stub_device_ctx):
        ws, alloc, log, holder = _make_unordered(logger, 128)
        event = FakeEvent(log)
        with ws.allocate_perhaps(holder, get_last_event=lambda: event):
            del log[:]  # drop the allocation-side ops; assert on the release only
            ws.release(event)
        # The event is synced directly: no stream.wait is enqueued (the free blocks the
        # host anyway) and the stream is never drained (that would also wait for
        # unrelated work queued behind the compute).
        assert log == ["event-sync", "free"]
        assert holder.obj.waits == []
        assert holder.obj.syncs == 0
        assert alloc.freed == [0x7000]

    def test_release_without_event_does_not_block(self, logger, stub_device_ctx):
        # last_compute_event is a required argument precisely so the consumer must state
        # whether there is pending compute. None is that statement, so there is nothing
        # to order against and the release must not host-block.
        ws, _alloc, log, holder = _make_unordered(logger, 128)
        with ws.allocate_perhaps(holder, get_last_event=None):
            del log[:]
            ws.release(None)
        assert log == ["free"]
        assert holder.obj.syncs == 0

    def test_grow_path_syncs_event_before_releasing_old_buffer(self, logger, stub_device_ctx):
        ws, alloc, log, holder = _make_unordered(logger, 64)
        event = FakeEvent(log)
        with ws.allocate_perhaps(holder, get_last_event=lambda: event):
            pass
        ws.set_size(256)
        del log[:]
        with ws.allocate_perhaps(holder, get_last_event=lambda: event):
            pass
        # Old buffer: sync the event, then free. New buffer: allocated without any wait.
        assert log == ["event-sync", "free", "alloc"]
        assert alloc.calls == [("memalloc_unordered", 64), ("memalloc_unordered", 256)]

    def test_exception_path_syncs_event_before_free(self, logger, stub_device_ctx):
        ws, alloc, log, holder = _make_unordered(logger, 128)
        event = FakeEvent(log)
        with pytest.raises(_Sentinel):  # noqa: SIM117
            with ws.allocate_perhaps(holder, get_last_event=lambda: event):
                del log[:]
                raise _Sentinel
        assert log == ["event-sync", "free"]
        assert ws.ptr is None
        assert alloc.freed == [0x7000]

    def test_reuse_does_not_redrain(self, logger, stub_device_ctx):
        # A reused buffer never touches the allocator, so there is nothing to order.
        ws, alloc, log, holder = _make_unordered(logger, 128)
        with ws.allocate_perhaps(holder, get_last_event=None):
            pass
        del log[:]
        with ws.allocate_perhaps(holder, get_last_event=None):
            pass
        assert log == []
        assert len(alloc.calls) == 1

    def test_zero_size_bypasses_allocator_and_drain(self, logger, stub_device_ctx):
        # The 0-byte sentinel never reaches the allocator, and no kernel can be reading
        # zero bytes, so the release-side drain is skipped too.
        ws, alloc, log, holder = _make_unordered(logger, 0)
        with ws.allocate_perhaps(holder, get_last_event=None):
            assert ws.raw_ptr == 0
        assert alloc.calls == []
        assert log == []
        ws.release(FakeEvent(log))
        assert log == []


class TestOrderedAllocatorsUnaffected:
    """Guards against the unordered branch capturing the stream-ordered
    allocators — that would add a host block to every cupy/torch release."""

    @pytest.mark.parametrize("alloc_factory", [FakeAllocator, FakeAsyncAllocator], ids=["sync", "async"])
    def test_enqueues_wait_and_never_host_blocks(self, logger, stub_device_ctx, alloc_factory):
        """The ordered protocols keep the enqueue-a-wait behaviour. Only the unordered
        path host-blocks, so a regression that collapsed the two would show up here as a
        stray event sync."""
        alloc = alloc_factory()
        ws = Workspace(alloc, logger=logger, label="ws")
        ws.set_size(128)
        holder = FakeStreamHolder()
        event = FakeEvent()
        with ws.allocate_perhaps(holder, get_last_event=lambda: event):
            ws.release(event)
        assert holder.obj.waits == [event]
        assert event.syncs == 0
        assert holder.obj.syncs == 0


class TestMirroredWorkspaceUnorderedDevice:
    def test_both_halves_release(self, logger, stub_device_ctx):
        log: list[str] = []
        host = FakePinnedResource(base_addr=0x4000)
        dev = FakeUnorderedAllocator(log, base_addr=0x7000)
        mw = MirroredWorkspace(host, dev, logger, device_id=0, label="mw")
        mw.set_size(64)
        holder = FakeStreamHolder(LoggingStream(log))
        event = FakeEvent(log)
        with mw.allocate_perhaps(holder, get_last_event=lambda: event):
            assert mw.raw_ptr_device == 0x7000
        mw.release(event)
        assert dev.freed == [0x7000]
        assert host.freed == [0x4000]
        # Device half is unordered → the event is synced; host half is a stream-ordered
        # MemoryResource → closed on the stream without a host block.
        assert "event-sync" in log
        assert holder.obj.syncs == 0
        assert host.deallocate_streams == [holder.obj]
