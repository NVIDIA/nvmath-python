# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# cython: language_level=3
# cython: freethreading_compatible=True
# cython: auto_pickle=False

"""
Per-thread scoping of CUDA device currency and launch events, keeping the per-call
setup off the launch path.

Start at :class:`ThreadLocalCudaScopes`, whose docstring carries the usage snippet::

    from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes

It is the only public name here. Everything underscore-prefixed is internal, only ever
reached through it, never constructed directly.
"""

cimport cython

import threading

from cuda.bindings.runtime import cudaGetDevice as _cuda_get_device
from cuda.core import Device, EventOptions

from nvmath.internal.utils import Value, timing_enabled_name

def _event_options(bint timing):
    # Cython 3.x on py3.14 crashes folding f(**{<expr>: val}) into kwargs
    # when the key is a runtime expression, so use named dict.
    kwargs = {timing_enabled_name(): timing}
    return EventOptions(**kwargs)


_EVENT_OPTS_UNTIMED = _event_options(False)
_EVENT_OPTS_TIMED = _event_options(True)


@cython.final
cdef class _DeviceScope:
    """
    Pins one device for the whole extent of the scope; reached as
    :attr:`_Scopes.device_scope`.

    Reusable across sequential ``with`` blocks, since it is entered once per launch,
    but not reentrant: entering it while already active raises.

    The caller must *not* change the current device inside the body. The scope
    relies on this to keep exit cheap -- it records a device to restore only when
    it changed the current one on entry, so a body that switches the device can
    leak it out past the scope. Held for us because each execute path stays on a
    single device.

    For example::

        from cuda.core import Device

        Device(0).set_current()
        with _DeviceScope(0):        # entry sees 0 current, records no restore
            Device(1).set_current()  # breaks the rule
        assert Device().device_id == 1  # Device() is whichever is current: leaks 1

    Reuse is sequential, nesting is not allowed::

        scope = _DeviceScope(0)
        with scope:
            ...
        with scope:                  # fine
            ...
        with scope:
            with scope:              # RuntimeError: not reentrant
                ...
    """

    cdef readonly object device
    cdef int _device_id
    cdef object _restore_to
    cdef bint _active

    def __init__(self, int device_id):
        self.device = Device(device_id)
        self._device_id = device_id
        self._restore_to = None
        self._active = False

    def __enter__(self):
        cdef int current_id
        if self._active:
            raise RuntimeError(
                "_DeviceScope is reusable but not reentrant. It is already active, which "
                "most likely means a nested `with` block on the same instance, or an "
                "earlier one that never exited."
            )
        status, current_id = _cuda_get_device()
        if status != 0:
            raise RuntimeError(f"cudaGetDevice failed with status {status}.")
        if current_id != self._device_id:
            # Order below is intentional: if Device(current_id) raises it does
            # so before anything changes, and if set_current raises _restore_to stays unset.
            restore_to = Device(current_id)
            self.device.set_current()
            self._restore_to = restore_to
        # After the device work, for the same reason: a raising entry stays reusable.
        self._active = True
        return self.device

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._active = False
        if self._restore_to is not None:
            restore_to = self._restore_to
            self._restore_to = None
            restore_to.set_current()


@cython.final
cdef class _NoTimingValue:
    """The elapsed-time stand-in an untimed launch yields; its ``data`` is always None."""

    # No assignment needed: a `cdef object` attribute starts out None, which is the
    # whole content of this class.
    cdef readonly object data


_NO_TIMING_VALUE = _NoTimingValue()


def _always_true(_value):
    """Validator for the elapsed :class:`Value`; a timed launch overwrites its data."""
    return True


cdef inline void _record_on_exception(stream, event):
    try:
        stream.record(event)
    except Exception:
        pass


@cython.final
cdef class _EventScope:
    """
    One untimed launch, met only as a :meth:`_Scopes.launch_scope` return value:
    yields the reused ``(end_event, _NO_TIMING_VALUE)``, records the end event on exit
    and syncs it when blocking.
    """

    cdef object _stream
    cdef tuple _yielded
    cdef bint _blocking

    def __cinit__(self, stream, tuple yielded, bint blocking):
        self._stream = stream
        self._yielded = yielded
        self._blocking = blocking

    def __enter__(self):
        return self._yielded

    def __exit__(self, exc_type, exc_val, exc_tb):
        event = self._yielded[0]
        if exc_type is not None:
            _record_on_exception(self._stream, event)
            return
        self._stream.record(event)
        if self._blocking:
            event.sync()


@cython.final
cdef class _TimedEventScope:
    """
    One timed launch, meant only as a :meth:`_Scopes.launch_scope` return value:
    yields ``(end_event, elapsed)``, records start on entry, then on exit records
    and syncs the end event and sets ``elapsed.data`` to ``end - start``.
    """

    cdef object _stream
    cdef object _start
    cdef object _end
    cdef object _elapsed

    def __cinit__(self, stream, start, end):
        self._stream = stream
        self._start = start
        self._end = end
        self._elapsed = None

    def __enter__(self):
        self._stream.record(self._start)
        elapsed = Value(None, validator=_always_true)
        self._elapsed = elapsed
        return self._end, elapsed

    def __exit__(self, exc_type, exc_val, exc_tb):
        end = self._end
        if exc_type is not None:
            _record_on_exception(self._stream, end)
            return
        self._stream.record(end)
        end.sync()
        self._elapsed.data = end - self._start


@cython.final
cdef class _Scopes:
    """
    The per-thread state behind :class:`ThreadLocalCudaScopes`: one device scope and the
    events reused across launches. Reached only as :attr:`ThreadLocalCudaScopes.local`.
    ``blocking`` is bound at construction, ``timing`` only per call, so both stay ready:
    the untimed end event is eager, the timed pair lazy.
    """

    # Read by the caller, which enters it once around a batch of launches.
    cdef readonly _DeviceScope device_scope
    cdef object _device
    cdef object _end
    cdef tuple _result_untimed
    cdef tuple _events_timed
    cdef bint _blocking

    def __init__(self, int device_id, bint blocking):
        self.device_scope = _DeviceScope(device_id)
        self._device = self.device_scope.device
        with self.device_scope:
            # device_scope only makes the right device index current;
            # it does not guarantee that device's context is initialized.
            # Before creating the event below, we need an initialized
            # context, so set the device explicitly here.
            self._device.set_current()
            self._end = self._device.create_event(_EVENT_OPTS_UNTIMED)
        self._blocking = blocking

        # The exact tuple every untimed launch yields: (end_event, no-timing sentinel).
        # Built once here since neither half ever changes, then returned as-is by the
        # _EventScope that launch_scope hands back.
        self._result_untimed = (self._end, _NO_TIMING_VALUE)

        # The reused (start, end) event pair for timed launches. Created lazily on
        # the first timing+blocking launch in launch_scope, then wrapped per call
        # in a _TimedEventScope which returns (end, elapsed).
        self._events_timed = None


    def launch_scope(self, stream_holder, bint timing, int blocking=-1):
        """
        The scope for one launch. Yields ``(end_event, elapsed)``::

            with scopes.launch_scope(stream_holder, timing) as (event, elapsed):
                ...  # launch on the stream

        ``blocking`` is tri-state: -1 uses the value bound at construction, False and
        True override it here. The two flags then select what happens on exit::

            timing=True,  blocking=True   start recorded on entry; end recorded and
                                          synced, elapsed.data set to elapsed ms
            timing=True,  blocking=False  end recorded, nothing synced or timed
            timing=False, blocking=True   end recorded and synced
            timing=False, blocking=False  end recorded, nothing synced

        So timing needs blocking to have any effect, and ``elapsed.data`` stays None in the
        other three. Only the first case uses the lazily built timed event pair; the rest
        yield the shared end event. An attempt is always made to record the event even if
        the enclosed block raises.
        """
        cdef tuple timed
        cdef bint blk = self._blocking if blocking < 0 else blocking
        stream = stream_holder.obj
        if timing and blk:
            timed = self._events_timed
            if timed is None:
                # Callers are supposed to be inside device_scope, so the device is
                # current here too, and it is the object `__init__` initialized -- `Device(id)` is a
                # per-thread singleton and `set_current()` marks it once for its life --
                # so this needs no set of its own.
                device = self._device
                self._events_timed = timed = (
                    device.create_event(_EVENT_OPTS_TIMED),
                    device.create_event(_EVENT_OPTS_TIMED),
                )
            return _TimedEventScope(stream, timed[0], timed[1])
        return _EventScope(stream, self._result_untimed, blk)


class _Local(threading.local):
    """Per-thread slot for one :class:`ThreadLocalCudaScopes`'s :class:`_Scopes`."""

    scopes = None


@cython.final
cdef class ThreadLocalCudaScopes:
    """
    Per-thread holder of a device scope and reused CUDA events.
    One :class:`_Scopes` per thread, so reused events never cross threads.

    Meant for a long-lived object that launches CUDA work repeatedly on
    a fixed device: the per-launch event allocation and the redundant
    ``set_current()`` disappear, and the setup cost amortizes. Not worth it
    for one-shot calls, which pay event creation without amortizing it.

    Typical use::

        self._scopes = ThreadLocalCudaScopes(device_id, blocking)  # build once

        scopes = self._scopes.local  # then per call; enter device_scope once
        with scopes.device_scope:
            with scopes.launch_scope(stream_holder, timing=log_info) as (
                self.last_compute_event,  # end event, recorded on exit
                elapsed,                  # .data is ms after exit, else None
            ):
                ...  # launch on stream_holder

    When reusing events is safe:

    Recording one event object and re-recording it per launch is documented CUDA
    behavior: a stream wait via ``cudaStreamWaitEvent`` binds to the event's captured
    state at the moment the wait is enqueued, and that dependency is "not affected by
    later calls to cudaEventRecord()" (CUDA Runtime API ``cudaEventRecord``; the driver
    API ``cuEventRecord`` is identical). So re-recording the event for a later launch
    starts a new capture and leaves every wait already issued pointing where it was.
    See the documentation:
    https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
    https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html

    In other words, a cudaStreamWaitEvent sees the record that was live when it was enqueued::

        event = make_event()        # one event object, reused for every record below
        stream.record(event)        # record A: event now marks this point
        other_stream.wait(event)    # this wait binds to record A
        stream.record(event)        # record B: the same event, fresh capture
        # the wait above still targets record A, not the re-recorded B

    Things to watch:

    - Do not change the current device inside ``device_scope``; see :class:`_DeviceScope`.
    - Only one event is live at a time. Each launch re-records the same event, so the
      event object always points at the newest record and does not retain earlier ones,
      so issue any wait or sync before the next launch re-records it.
      That fits the ``last_compute_event`` pattern, where only the most recent compute
      matters; independent events would need :meth:`_Scopes.launch_scope` to record
      into a caller-owned event.
    - Thread safety covers these scopes and their events, nothing more. Concurrent
      launches on one object still need object-level synchronization; its workspace,
      ``last_compute_event`` and so on are unprotected here.
    - ``blocking`` is bound at construction, ``timing`` is per call.
    - :attr:`local` is lazy, so a new thread's first launch pays event creation.
    """

    cdef int _device_id
    cdef bint _blocking
    cdef object _tls

    def __init__(self, int device_id, bint blocking):
        self._device_id = device_id
        self._blocking = blocking
        self._tls = _Local()
        self._tls.scopes = _Scopes(device_id, blocking)

    @property
    def local(self):
        """This thread's :class:`_Scopes`, built here unless the constructor built it."""
        scopes = self._tls.scopes
        if scopes is None:
            self._tls.scopes = scopes = _Scopes(self._device_id, self._blocking)
        return scopes
