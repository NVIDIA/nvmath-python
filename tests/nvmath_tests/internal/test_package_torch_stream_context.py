# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Test that a torch stream holder's ``ctx`` restores the current stream when it is nested
or shared across threads. ``torch.cuda.StreamContext`` saves the previous stream on the
instance, so it fails both cases.

Streams are compared by handle, because ``torch.cuda.current_stream()`` returns a new
wrapper per call.
"""

import threading

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("torch CUDA not available", allow_module_level=True)

from nvmath.internal.package_ifc_torch import TorchPackage  # noqa: E402
from nvmath.internal.tensor_wrapper import maybe_register_package  # noqa: E402
from nvmath.internal.utils import get_or_create_stream  # noqa: E402


@pytest.fixture
def user_stream():
    maybe_register_package("torch")
    return torch.cuda.Stream()


def get_ctx(stream):
    return get_or_create_stream(stream.device_index, stream, "torch").ctx


def test_nested(user_stream):
    before = torch.cuda.current_stream().cuda_stream
    ctx = get_ctx(user_stream)
    with ctx:
        with ctx:
            assert torch.cuda.current_stream().cuda_stream == user_stream.cuda_stream
        assert torch.cuda.current_stream().cuda_stream == user_stream.cuda_stream
    assert torch.cuda.current_stream().cuda_stream == before


def test_already_current_external_wrapper(user_stream):
    # A wrapper made from the raw handle is not == to the current stream's wrapper, but
    # it is the same CUDA stream.
    external = TorchPackage.create_external_stream(user_stream.device_index, user_stream.cuda_stream)
    ctx = get_ctx(external)
    with torch.cuda.stream(user_stream):
        with ctx:
            assert torch.cuda.current_stream().cuda_stream == user_stream.cuda_stream
        assert torch.cuda.current_stream().cuda_stream == user_stream.cuda_stream


def test_already_current_restores_after_body_switch(user_stream):
    # Code in the block (e.g. a user allocator) may change the current stream.
    other = torch.cuda.Stream()
    ctx = get_ctx(user_stream)
    with torch.cuda.stream(user_stream):
        with ctx:
            torch.cuda.set_stream(other)
        assert torch.cuda.current_stream().cuda_stream == user_stream.cuda_stream


def test_shared_across_threads(user_stream):
    # Each thread has its own current stream. Both threads are inside the same context
    # at once, and each must get its own stream back.
    ctx = get_ctx(user_stream)
    barrier = threading.Barrier(2)
    errors = []

    def worker():
        try:
            with torch.cuda.device(user_stream.device_index):
                own = torch.cuda.Stream()
                torch.cuda.set_stream(own)
                with ctx:
                    barrier.wait()
                    assert torch.cuda.current_stream().cuda_stream == user_stream.cuda_stream
                    barrier.wait()
                assert torch.cuda.current_stream().cuda_stream == own.cuda_stream
        except BaseException as e:
            barrier.abort()
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
