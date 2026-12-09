# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that the launch scopes record their end event even when the body raises."""

import pytest
from cuda.core import Device

from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes
from nvmath.internal import utils


class _RecordingStream:
    """Wraps a real stream and logs every event it records."""

    def __init__(self, stream):
        self.inner = stream
        self.recorded = []

    def record(self, event=None, options=None):
        event = self.inner.record(event, options=options)
        self.recorded.append(event)
        return event

    def __getattr__(self, name):
        return getattr(self.inner, name)


class _StreamHolder:
    def __init__(self, obj):
        self.obj = obj
        self.device_id = 0


@pytest.fixture
def stream():
    device = Device(0)
    device.set_current()
    return _RecordingStream(device.create_stream())


@pytest.mark.parametrize("timing", [False, True])
@pytest.mark.parametrize("override", [-1, False, True])
@pytest.mark.parametrize("blocking", [False, True])
def test_launch_scope_records_event_on_exception(stream, blocking, override, timing):
    scopes = ThreadLocalCudaScopes(0, blocking).local
    # override=-1 defers to the constructor's blocking value.
    effective_blocking = blocking if override == -1 else override
    with (
        scopes.device_scope,
        pytest.raises(ValueError),
        scopes.launch_scope(_StreamHolder(stream), timing=timing, blocking=override) as (event, elapsed),
    ):
        raise ValueError
    # A timed launch (timing and blocking) also records a start event before the end.
    assert stream.recorded[-1] is event
    assert len(stream.recorded) == (2 if timing and effective_blocking else 1)
    assert elapsed.data is None


@pytest.mark.parametrize("timing", [False, True])
@pytest.mark.parametrize("blocking", [False, True])
def test_cuda_call_ctx_records_event_on_exception(stream, blocking, timing):
    with (
        pytest.raises(ValueError),
        utils.cuda_call_ctx(_StreamHolder(stream), blocking=blocking, timing=timing) as (event, elapsed),
    ):
        raise ValueError
    # Timing records a start event before the end.
    assert stream.recorded[-1] is event
    assert len(stream.recorded) == (2 if timing else 1)
    assert elapsed.data is None
