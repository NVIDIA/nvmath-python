# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for nvmath.distributed tensor wrappers (DistributedTensor subclasses).
"""

from typing import Any

import pytest
from cuda.core import system

import nvmath.distributed
from nvmath.distributed._internal.tensor_wrapper import maybe_register_package
from nvmath.internal.utils import get_or_create_stream

SHAPE = (4, 8)

# Tensor packages available to these tests.
package_name_to_package: dict[str, Any] = {}


@pytest.fixture(scope="module")
def nvmath_distributed(process_group):
    try:
        import torch

        maybe_register_package("torch")
        package_name_to_package["torch"] = torch
    except ImportError:
        pass

    device_id = process_group.rank % system.get_num_devices()
    nvmath.distributed.initialize(device_id, process_group, backends=["nvshmem"])

    yield

    nvmath.distributed.finalize()


def get_torch_or_skip():
    """Return torch, skipping the test if torch or its CUDA support is unavailable."""
    if "torch" not in package_name_to_package:
        pytest.skip("torch is not available")

    torch = package_name_to_package["torch"]
    if not torch.cuda.is_available():
        pytest.skip("torch CUDA is not available")

    return torch


def stream_identity(stream):
    """Identity of a torch stream as a (handle, device index) pair.

    Compare handles rather than using ``Stream.__eq__``, which compares torch's internal
    stream ids: wrappers made from the same raw handle get different ids, so ``==`` is
    False for the same CUDA stream.
    """
    return stream.cuda_stream, stream.device_index


# symmetric_memory is only supported for host-to-device copies.
@pytest.mark.parametrize(
    ("direction", "symmetric_memory"),
    [
        pytest.param("d2h", None, id="d2h"),
        pytest.param("h2d", None, id="h2d"),
        pytest.param("h2d", "nvshmem", id="h2d-symmetric"),
    ],
)
def test_to_restores_current_stream(direction, symmetric_memory, nvmath_distributed, check_symmetric_memory_leaks):
    """TorchDistributedTensor.to() must restore the caller's current stream and device."""
    torch = get_torch_or_skip()

    from nvmath.distributed._internal.tensor_ifc_torch import TorchDistributedTensor

    ctx = nvmath.distributed.get_context()
    device_id = ctx.device_id

    with torch.cuda.device(device_id):
        # Use a non-default stream: the leak only manifests when the holder's
        # stream differs from the thread's current stream.
        stream = torch.cuda.Stream(device=device_id)
        holder = get_or_create_stream(device_id, stream, "torch")

        if direction == "d2h":
            with torch.cuda.stream(stream):
                src = TorchDistributedTensor(torch.randn(*SHAPE, device=device_id))
            target = "cpu"
        else:
            src = TorchDistributedTensor(torch.randn(*SHAPE, device="cpu"))
            target = device_id

        original_stream = torch.cuda.current_stream(device_id)
        result = src.to(target, holder, symmetric_memory=symmetric_memory)
        torch.cuda.synchronize(device_id)

        # The copy must actually have happened, on the requested device.
        assert result.device_id == target, f"to({target!r}) produced a tensor on device {result.device_id}"
        assert result.is_symmetric_memory == (symmetric_memory == "nvshmem")
        torch.testing.assert_close(result.tensor.cpu(), src.tensor.cpu())

        # The caller's current stream must be restored.
        current_stream = torch.cuda.current_stream(device_id)
        assert stream_identity(current_stream) == stream_identity(original_stream), (
            f"TorchDistributedTensor.to() ({direction}) left torch's current stream on "
            f"the op stream {current_stream} instead of restoring {original_stream}"
        )

        # ... and so must the current device: selecting a stream also selects its device.
        assert torch.cuda.current_device() == device_id, (
            f"TorchDistributedTensor.to() ({direction}) left torch's current device on "
            f"{torch.cuda.current_device()} instead of restoring {device_id}"
        )

        if symmetric_memory:
            result.free_symmetric()


@pytest.mark.parametrize("symmetric_memory", [None, "nvshmem", "nccl"])
def test_to_finishes_strided_cpu_to_cuda_copy(symmetric_memory, nvmath_distributed, check_symmetric_memory_leaks):
    torch = get_torch_or_skip()
    if symmetric_memory == "nccl":
        pytest.importorskip("nccl.core")

    from nvmath.distributed._internal.tensor_ifc_torch import TorchDistributedTensor

    device_id = nvmath.distributed.get_context().device_id
    stream = torch.cuda.Stream(device=device_id)
    holder = get_or_create_stream(device_id, stream, "torch")
    n = 2048
    # A padded column-major CPU matrix is copied into a dense column-major GPU buffer.
    values = torch.empty_strided((n, n), (1, n + 7), dtype=torch.float32, device="cpu").uniform_()
    src = TorchDistributedTensor(values)

    # Warm up the copy before checking stream completion.
    src.to(device_id, holder)
    stream.synchronize()
    result = src.to(device_id, holder, symmetric_memory=symmetric_memory)
    # to() must return with the GPU operand ready. query() checks without waiting.
    ready = stream.query()
    with torch.cuda.stream(stream):
        actual = result.tensor.cpu()
        if symmetric_memory == "nvshmem":
            result.free_symmetric()

    assert ready, "TorchDistributedTensor.to() returned with a GPU copy still pending"
    assert torch.equal(actual, values)
