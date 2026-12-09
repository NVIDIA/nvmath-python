# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from nvmath.internal import python_jit
from nvmath.sparse import compile_matmul_epilog
from nvmath.sparse.ust import _jit


def test_compile_matmul_epilog_reports_missing_jit(monkeypatch):
    python_jit.get_python_jit.cache_clear()
    monkeypatch.setattr(python_jit, "_is_importable", lambda name: False)
    try:
        with pytest.raises(RuntimeError, match="numba-cuda-mlir.*not available"):
            compile_matmul_epilog(lambda value: value, dtype="float32")
    finally:
        python_jit.get_python_jit.cache_clear()


@pytest.mark.parametrize(
    ("blocking", "expected_events"),
    [
        pytest.param(True, [("enter", 3), "launch", ("exit", 3), "sync"], id="blocking"),
        pytest.param(False, [("enter", 3), "launch", ("exit", 3)], id="nonblocking"),
    ],
)
def test_launch_kernel_syncs_only_when_blocking(monkeypatch, blocking, expected_events):
    events = []
    launches = []
    stream = SimpleNamespace(sync=lambda: events.append("sync"))
    kernel = object()
    grid = (2, 1, 1)
    block = (32, 1, 1)
    params = ("input", "output")

    @contextmanager
    def device_ctx(device_id):
        events.append(("enter", device_id))
        try:
            yield
        finally:
            events.append(("exit", device_id))

    monkeypatch.setattr(_jit.utils, "device_ctx", device_ctx)
    monkeypatch.setattr(
        _jit,
        "LaunchConfig",
        lambda *, grid, block: SimpleNamespace(grid=grid, block=block),
    )

    def launch_stub(stream_arg, config, kernel_arg, *params_arg):
        events.append("launch")
        launches.append((stream_arg, config, kernel_arg, params_arg))

    monkeypatch.setattr(_jit, "launch", launch_stub)

    _jit.launch_kernel(
        kernel,
        grid,
        block,
        params,
        device_id=3,
        stream_holder=SimpleNamespace(obj=stream),
        blocking=blocking,
    )

    assert events == expected_events
    assert launches == [(stream, SimpleNamespace(grid=grid, block=block), kernel, params)]
