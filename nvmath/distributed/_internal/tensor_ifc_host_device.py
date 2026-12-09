# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Mixins for handling host <-> device symmetry for distributed tensors
for packages that support only host or device tensors.

Most of the symmetric-memory logic is not package-specific, but handling
regular allocations or local tensor operations is, and can be delegated
to the non-distributed tensor implementation.
For this reason, the functionality is implemented as mixins, so that
we can delegate the `super()` calls without specifying the parent class.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal

__all__ = ["HostDistributedTensorMixIn", "CudaDistributedTensorMixIn"]

import nvmath.distributed
from nvmath.distributed._internal.nccl import NcclNDBufferAllocator
from nvmath.distributed._internal.nvshmem import NvshmemNDBufferAllocator
from nvmath.internal.ndbuffer import NDBuffer, StridedLayout
from nvmath.internal.package_ifc import StreamHolder
from nvmath.internal.tensor_ifc import TensorHolder
from nvmath.internal.typemaps import NAME_TO_ITEM_SIZE
from nvmath.internal.utils import device_ctx


class HostDistributedTensorMixIn(ABC):  # noqa: B024
    """
    Host counterpart for distributed tensor wrapping package that
    does not support host memory space (e.g. cupy). The class is marked
    as abstract, because the mixin is not meant to be instantiated directly.
    """

    def to(self, device_id, stream_holder, symmetric_memory: None | Literal["nvshmem", "nccl"] = None):
        self._validate_to_device_id(device_id)  # type: ignore

        if symmetric_memory is not None and device_id == "cpu":
            raise ValueError("symmetric_memory is only supported for host-to-device copies")

        if not symmetric_memory or device_id == "cpu":
            tensor = super().to(device_id, stream_holder)  # type: ignore
        else:
            device_cls = self.device_tensor_class  # type: ignore
            tensor = device_cls.create_from_host(self, device_id, stream_holder, symmetric_memory)

        if symmetric_memory == "nvshmem":
            assert tensor.is_symmetric_memory, "Internal error."
        return tensor


def _get_symmetric_memory_allocator(backend: Literal["nvshmem", "nccl"]):
    if backend == "nvshmem":
        return NvshmemNDBufferAllocator
    elif backend == "nccl":
        return NcclNDBufferAllocator
    raise AssertionError(f"Internal error: unsupported backend {backend}.")


class CudaDistributedTensorMixIn(ABC):
    @classmethod
    def empty(
        cls,
        shape,
        device_id="cpu",
        *,
        dtype="float32",
        strides=None,
        stream_holder: StreamHolder | None = None,
        **context,
    ):
        """
        Create an empty tensor of the specified shape and data type.

        The strides, if specified, must correspond to a dense (possibly permuted) tensor
        and must not overlap.

        If symmetric_memory != None:
            - This call is collective.
            - Memory is allocated on NVSHMEM symmetric heap (symmetric_memory="nvshmem")
              or allocated with NCCL (symmetric_memory="nccl"). For NCCL, it doesn't
              register the buffer, as registrations are per-communicator, not global.
            - If make_symmetric=True, the same buffer size is allocated on every process
              (padded to the global max).
            - For make_symmetric=False and skip_symmetric_check=True, the symmetric
              allocator won't check that the buffers are the same size on every process.
        """
        symmetric_memory = context.pop("symmetric_memory", None)
        make_symmetric = context.pop("make_symmetric", False)
        skip_symmetric_check = context.pop("skip_symmetric_check", False)

        ctx = nvmath.distributed.get_context()
        if ctx is None:
            raise RuntimeError("The distributed runtime hasn't been initialized")

        if device_id != "cpu" and device_id != ctx.device_id:
            raise RuntimeError(
                f"CudaDistributedTensor must be allocated on the same device as the "
                f"nvmath.distributed runtime on this process ({ctx.device_id}), got "
                f"device_id={device_id}"
            )

        if device_id == "cpu" and (symmetric_memory or make_symmetric or skip_symmetric_check):
            raise ValueError("symmetric memory options cannot be used when allocating tensor on CPU")

        layout = StridedLayout(shape, strides, NAME_TO_ITEM_SIZE[dtype])
        if not layout.is_contiguous_any:
            raise ValueError("CudaDistributedTensor.empty() only supports contiguous layouts")

        if not symmetric_memory:
            if make_symmetric or skip_symmetric_check:
                raise ValueError("Use of symmetric memory option with symmetric_memory=None")
            return super().empty(  # type: ignore
                shape,
                device_id=device_id,
                dtype=dtype,
                strides=strides,
                stream_holder=stream_holder,
                **context,
            )

        allocator_cls = _get_symmetric_memory_allocator(symmetric_memory)

        logger = context.get("logger")
        with device_ctx(device_id):
            allocator = allocator_cls(device_id, ctx, make_symmetric=make_symmetric, skip_symmetric_check=skip_symmetric_check)
            nd_dst = NDBuffer.empty(layout, dtype, device_id, stream=stream_holder, memory_resource=allocator, logger=logger)
            return cls.wrap_ndbuffer(nd_dst)

    @classmethod
    def create_from_host(
        cls,
        tensor: TensorHolder,
        device_id: int,
        stream_holder: StreamHolder,
        symmetric_memory: None | Literal["nvshmem", "nccl"] = None,
    ):
        if not symmetric_memory:
            return super().create_from_host(tensor, device_id, stream_holder)  # type: ignore

        allocator_cls = _get_symmetric_memory_allocator(symmetric_memory)

        with device_ctx(device_id):
            ctx = nvmath.distributed.get_context()
            if ctx is None:
                raise RuntimeError("The distributed runtime hasn't been initialized")
            allocator = allocator_cls(device_id, ctx, make_symmetric=True, skip_symmetric_check=False)
            src_ndbuffer = tensor.asndbuffer()
            dst_ndbuffer = NDBuffer.empty_like(
                src_ndbuffer,
                device_id=device_id,
                stream=stream_holder,
                memory_resource=allocator,
            )
            dst_ndbuffer.copy_(src_ndbuffer, stream=stream_holder)
            return cls.wrap_ndbuffer(dst_ndbuffer)

    @classmethod
    @abstractmethod
    def wrap_ndbuffer(cls, ndbuffer: NDBuffer):
        """
        Defines how to wrap NDBuffer into a distributed tensor instance.
        The exact implementation depends on `self.tensor` type
        expected by the TensorHolder implementation to be mixed in.
        E.g. for NDBufferTensor, it suffices to call `cls(ndbuffer)`,
        while for CupyTensor, we need to wrap the NDBuffer into a cupy.ndarray first.
        """
        raise NotImplementedError

    def to(self, device_id, stream_holder, symmetric_memory: None | Literal["nvshmem", "nccl"] = None):
        self._validate_to_device_id(device_id)  # type: ignore
        if symmetric_memory is not None:
            raise ValueError("symmetric_memory is only supported for host-to-device copies")
        tensor = super().to(device_id, stream_holder)  # type: ignore
        return tensor

    def reshape(self, shape: Sequence[int], *, copy: bool | None = None):
        if copy:
            raise NotImplementedError("reshape with copy=True is not supported for CUDA distributed tensor")
        return super().reshape(shape, copy=copy)  # type: ignore
