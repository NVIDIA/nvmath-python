# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Test NVSHMEM bindings and nvmath.distributed core functionality relating to NVSHMEM.
"""

import gc
import importlib
import re

import numpy as np
import pytest
from cuda.core import Stream, system

import nvmath.distributed
from nvmath.bindings import nvshmem
from nvmath.distributed._internal.tensor_ifc import DistributedTensor
from nvmath.distributed._internal.tensor_wrapper import maybe_register_package
from nvmath.distributed.process_group import ReductionOp
from nvmath.internal.utils import device_ctx, get_or_create_stream

from .helpers import assert_close

SHAPE = (2, 5)
VALUE = 17


def cupy_installed():
    return importlib.util.find_spec("cupy") is not None


def torch_installed():
    return importlib.util.find_spec("torch") is not None


@pytest.fixture(scope="module")
def nvmath_distributed(process_group):
    if cupy_installed():
        maybe_register_package("cupy")

    if torch_installed():
        maybe_register_package("torch")

    device_id = process_group.rank % system.get_num_devices()
    nvmath.distributed.initialize(device_id, process_group, backends=["nvshmem"])

    yield

    nvmath.distributed.finalize()


def test_nvshmem_bootstrapped(nvmath_distributed):
    ctx = nvmath.distributed.get_context()
    assert ctx is not None

    rank = ctx.process_group.rank
    nranks = ctx.process_group.nranks
    assert ctx.device_id == rank % system.get_num_devices()
    assert nvshmem.my_pe() == rank
    assert nvshmem.n_pes() == nranks


def test_nvshmem_malloc(nvmath_distributed):
    # Allocate some memory with NVSHMEM, using nvshmem bindings
    ctx = nvmath.distributed.get_context()
    with device_ctx(ctx.device_id):
        ptr = nvshmem.malloc(4)
        # nvshmem.ptr(ptr) != 0 means that the pointer points to NVSHMEM-allocated memory.
        assert nvshmem.ptr(ptr, pe=nvshmem.my_pe()) != 0
        nvshmem.free(ptr)


@pytest.mark.parametrize(
    "package",
    [
        pytest.param("cupy", marks=[pytest.mark.skipif(not cupy_installed(), reason="cupy not found")]),
        pytest.param("torch", marks=[pytest.mark.skipif(not torch_installed(), reason="torch not found")]),
    ],
)
@pytest.mark.parametrize(
    ("shape", "axis_order", "expected_strides"),
    [
        pytest.param(SHAPE, "C", (5, 1), id="C"),
        pytest.param(SHAPE, "F", (1, 2), id="F"),
        pytest.param((3, 4, 5), (2, 0, 1), (5, 15, 1), id="permuted-3d"),
    ],
)
def test_allocate_symmetric(package, shape, axis_order, expected_strides, nvmath_distributed, check_symmetric_memory_leaks):
    if package == "torch":
        import torch as package

        from nvmath.distributed._internal.tensor_ifc_torch import TorchDistributedTensor as Tensor
    elif package == "cupy":
        import cupy as package

        from nvmath.distributed._internal.tensor_ifc_cupy import CupyDistributedTensor as Tensor
    dtype = package.int32

    device_id = nvmath.distributed.get_context().device_id
    with device_ctx(device_id):
        if package.__name__ == "torch":
            expected = package.full(shape, VALUE, dtype=dtype, device=f"cuda:{device_id}")
        else:
            expected = package.full(shape, VALUE, dtype=dtype)

        tensor_sheap = nvmath.distributed.allocate_symmetric_memory(shape, package, dtype=dtype, axis_order=axis_order)
        assert Tensor(tensor_sheap).is_symmetric_memory
        assert Tensor(tensor_sheap).strides == expected_strides
        tensor_sheap[:] = VALUE
        assert_close(Tensor(tensor_sheap), Tensor(expected))

    mype = nvshmem.my_pe()
    assert nvshmem.ptr(Tensor(expected).data_ptr, pe=mype) == 0
    assert nvshmem.ptr(Tensor(tensor_sheap).data_ptr, pe=mype) != 0

    nvmath.distributed.free_symmetric_memory(tensor_sheap)


def skip_invalid_params(package, device):
    if package == "cupy" and device == "cpu":
        # cupy allocation not possible on host memory
        return True


@pytest.mark.uncollect_if(func=skip_invalid_params)
@pytest.mark.parametrize(
    "package",
    [
        pytest.param("cupy", marks=[pytest.mark.skipif(not cupy_installed(), reason="cupy not found")]),
        pytest.param("torch", marks=[pytest.mark.skipif(not torch_installed(), reason="torch not found")]),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_allocate_non_symmetric(package, device, nvmath_distributed, check_symmetric_memory_leaks):
    if package == "torch":
        from nvmath.distributed._internal.tensor_ifc_torch import TorchDistributedTensor as Tensor
    elif package == "cupy":
        from nvmath.distributed._internal.tensor_ifc_cupy import CupyDistributedTensor as Tensor

    stream = None
    if device != "cpu":
        device_id = nvmath.distributed.get_context().device_id
        stream = get_or_create_stream(device_id, stream=None, op_package=package)
    else:
        device_id = "cpu"
    tensor = Tensor.empty(
        SHAPE,
        dtype="int32",
        device_id=device_id,
        stream_holder=stream,
        symmetric_memory=None,
    )
    assert tensor.device_id == device_id
    assert not tensor.is_symmetric_memory
    with pytest.raises(TypeError, match=re.escape("tensor is not on symmetric memory")):
        tensor.free_symmetric()
    assert nvshmem.ptr(tensor.data_ptr, nvshmem.my_pe()) == 0


@pytest.mark.parametrize(
    "package",
    [
        pytest.param("numpy"),
        pytest.param("cupy", marks=[pytest.mark.skipif(not cupy_installed(), reason="cupy not found")]),
        pytest.param("torch", marks=[pytest.mark.skipif(not torch_installed(), reason="torch not found")]),
    ],
)
@pytest.mark.parametrize("symmetric_memory", [None, "nvshmem"])
def test_tensor_to(package, symmetric_memory, nvmath_distributed, check_symmetric_memory_leaks):
    if package == "torch":
        from nvmath.distributed._internal.tensor_ifc_torch import (
            TorchDistributedTensor as CudaTensor,
        )

        HostTensor = CudaTensor
    elif package == "cupy":
        from nvmath.distributed._internal.tensor_ifc_cupy import (
            CupyDistributedTensor as CudaTensor,
        )
        from nvmath.distributed._internal.tensor_ifc_cupy import (
            HostDistributedTensor as HostTensor,
        )
    elif package == "numpy":
        from nvmath.distributed._internal.tensor_ifc_numpy import (
            CudaDistributedTensor as CudaTensor,
        )
        from nvmath.distributed._internal.tensor_ifc_numpy import (
            NumpyDistributedTensor as HostTensor,
        )

    tensor_cpu = HostTensor.empty(SHAPE, dtype="int64", device_id="cpu")
    assert isinstance(tensor_cpu, DistributedTensor)

    ctx = nvmath.distributed.get_context()
    device_id = ctx.device_id
    stream = get_or_create_stream(device_id, stream=None, op_package="cuda" if package == "numpy" else package)
    tensor_device = tensor_cpu.to(device_id, stream_holder=stream, symmetric_memory=symmetric_memory)
    assert isinstance(tensor_device, DistributedTensor)

    assert tensor_device.is_symmetric_memory == (symmetric_memory == "nvshmem")
    if symmetric_memory:
        assert nvshmem.ptr(tensor_device.data_ptr, nvshmem.my_pe()) != 0
    else:
        assert nvshmem.ptr(tensor_device.data_ptr, nvshmem.my_pe()) == 0

    tensor_cpu_again = tensor_device.to("cpu", stream_holder=stream)
    assert isinstance(tensor_cpu_again, DistributedTensor)
    assert not tensor_cpu_again.is_symmetric_memory
    assert tensor_cpu.data_ptr != tensor_cpu_again.data_ptr
    assert_close(tensor_cpu, tensor_cpu_again, allow_ndbuffer=package == "cupy")

    if symmetric_memory:
        with device_ctx(device_id):
            tensor_device.free_symmetric()


@pytest.mark.skipif(not cupy_installed(), reason="cupy not found")
def test_nvshmem_communication(nvmath_distributed, check_symmetric_memory_leaks):
    import cupy

    ctx = nvmath.distributed.get_context()
    rank = ctx.process_group.rank
    nranks = ctx.process_group.nranks

    a = nvmath.distributed.allocate_symmetric_memory(1, cupy, dtype=cupy.int32)
    try:
        stream = cupy.cuda.get_current_stream(ctx.device_id)

        mype = nvshmem.my_pe()
        npes = nvshmem.n_pes()
        peer = (mype + 1) % npes
        assert mype == rank
        assert npes == nranks

        with cupy.cuda.Device(ctx.device_id):
            nvshmem.int_p(a.data.ptr, mype, peer)

            nvshmem.barrier_all_on_stream(stream.ptr)
            stream.synchronize()

            peer = (rank - 1) % nranks
            good = np.array([int(a[0] == peer)])
            ctx.process_group.allreduce_buffer(good, op=ReductionOp.SUM)
            assert good[0] == nranks
    finally:
        nvmath.distributed.free_symmetric_memory(a)


def test_allocate_wrong_package(nvmath_distributed):
    with pytest.raises(ValueError, match=re.escape("The package must be one of ('cupy', 'torch'). Got <module 'numpy'")):
        nvmath.distributed.allocate_symmetric_memory((3, 2), np)


def test_free_wrong_package(nvmath_distributed):
    a = np.array([1, 2, 3])
    with pytest.raises(
        TypeError,
        match=re.escape("free_symmetric_memory called on CPU array/tensor"),
    ):
        nvmath.distributed.free_symmetric_memory(a)


@pytest.mark.skipif(not cupy_installed(), reason="cupy not found")
def test_cupy_distributed_non_symmetric(nvmath_distributed):
    import cupy

    device_id = nvmath.distributed.get_context().device_id
    with cupy.cuda.Device(device_id):
        a = cupy.ones(SHAPE, dtype=cupy.int32)

    from nvmath.distributed._internal.tensor_ifc_cupy import CupyDistributedTensor

    assert not CupyDistributedTensor(a).is_symmetric_memory


@pytest.mark.skipif(not torch_installed(), reason="torch not found")
def test_torch_distributed_non_symmetric(nvmath_distributed):
    import torch

    device_id = nvmath.distributed.get_context().device_id
    a = torch.ones(SHAPE, dtype=torch.int32, device=f"cuda:{device_id}")

    from nvmath.distributed._internal.tensor_ifc_torch import TorchDistributedTensor

    assert not TorchDistributedTensor(a).is_symmetric_memory


@pytest.mark.skipif(not cupy_installed(), reason="cupy not found")
def test_mem_leak_reporting(nvmath_distributed, symmetric_memory_leak_log_message, caplog):
    import cupy

    a = nvmath.distributed.allocate_symmetric_memory(1, cupy, dtype=cupy.int32)
    # We don't free memory with nvmath.distributed.free_symmetric_memory(), which
    # means it leaks.
    del a
    gc.collect()
    try:
        # Error message must appear in logs.
        assert symmetric_memory_leak_log_message in caplog.text
    finally:
        # Internal resource registry was left in an inconsistent state.
        # Need to clear it to prevent subsequent tests from failing.
        nvmath.distributed._internal.nvshmem._resource_registry.clear()


@pytest.mark.parametrize(
    "tensor_type",
    [
        pytest.param("cuda"),
        pytest.param("cupy", marks=[pytest.mark.skipif(not cupy_installed(), reason="cupy not found")]),
        pytest.param("torch", marks=[pytest.mark.skipif(not torch_installed(), reason="torch not found")]),
    ],
)
def test_mem_leak_reporting_internal(tensor_type, nvmath_distributed, symmetric_memory_leak_log_message, caplog):
    Tensor = nvmath.distributed._internal.tensor_wrapper._TENSOR_TYPES[tensor_type]

    device_id = nvmath.distributed.get_context().device_id
    stream = Stream.from_handle(0)
    a = Tensor.empty((4,), stream_holder=stream, device_id=device_id, symmetric_memory="nvshmem")
    assert a.is_symmetric_memory
    # We don't free memory with a.free_symmetric(), which means it leaks.
    del a
    gc.collect()

    try:
        # Error message must appear in logs.
        assert symmetric_memory_leak_log_message in caplog.text
    finally:
        # Internal resource registry was left in an inconsistent state.
        # Need to clear it to prevent subsequent tests from failing.
        nvmath.distributed._internal.nvshmem._resource_registry.clear()
