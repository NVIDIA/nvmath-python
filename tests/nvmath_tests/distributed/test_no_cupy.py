# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import sys

import pytest


@pytest.fixture(scope="module")
def nvmath_distributed(process_group):
    # Prerequisite: this module must run in a process where cupy/torch are absent.
    assert "cupy" not in sys.modules and "torch" not in sys.modules, "Can't test: cupy or torch are already loaded"
    from cuda.core import system

    import nvmath.distributed

    comm_backends = ["nvshmem"]
    if process_group.nranks <= system.get_num_devices():
        # NCCL requires exactly one process per GPU.
        comm_backends.append("nccl")
    device_id = process_group.rank % system.get_num_devices()
    nvmath.distributed.initialize(device_id, process_group, backends=comm_backends)
    yield device_id
    nvmath.distributed.finalize()


def test_no_cupy():
    if "cupy" in sys.modules or "torch" in sys.modules:
        raise RuntimeError("Can't test: cupy or torch are already loaded")

    import nvmath.distributed  # noqa: F401

    assert "cupy" not in sys.modules
    assert "torch" not in sys.modules


def test_no_cupy_distributed_to(nvmath_distributed):
    device_id = nvmath_distributed
    import numpy as np

    from nvmath.distributed._internal import tensor_wrapper
    from nvmath.internal.utils import get_or_create_stream

    a = tensor_wrapper.wrap_operand(np.arange(10))
    stream = get_or_create_stream(device_id, None, "cuda")
    b = a.to(device_id=device_id, stream_holder=stream)
    b.to(device_id="cpu", stream_holder=stream)

    # Initializing the nvmath.distributed runtime and copying
    # to/from the device must not import cupy or torch.
    assert "cupy" not in sys.modules
    assert "torch" not in sys.modules


def test_no_cupy_tensor_wrapper(nvmath_distributed):
    device_id = nvmath_distributed

    import nvmath.distributed
    import nvmath.distributed._internal.tensor_wrapper

    assert "cupy" not in sys.modules
    assert "torch" not in sys.modules

    import numpy as np

    assert "cupy" not in sys.modules
    assert "torch" not in sys.modules

    a = nvmath.distributed._internal.tensor_wrapper.wrap_operand(np.arange(10))

    assert "cupy" not in sys.modules
    assert "torch" not in sys.modules

    stream = nvmath.internal.utils.get_or_create_stream(device_id, None, "cuda")
    b = a.to(device_id=device_id, stream_holder=stream)

    assert "cupy" not in sys.modules
    assert "torch" not in sys.modules

    b.to(device_id="cpu", stream_holder=stream)

    assert "cupy" not in sys.modules
    assert "torch" not in sys.modules
