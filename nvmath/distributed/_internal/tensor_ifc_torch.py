# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Interface to seamlessly use distributed Torch tensor objects.
"""

from __future__ import annotations  # allows typehint of class methods to return the self class

__all__ = ["TorchDistributedTensor"]

import contextlib
import math

try:
    import torch
except ImportError:
    torch = None  # type: ignore

from collections.abc import Sequence
from typing import Literal

import nvmath.distributed
from nvmath.distributed._internal.nccl import nccl_empty_dlpack
from nvmath.distributed._internal.nvshmem import nvshmem_empty_dlpack
from nvmath.internal.ndbuffer import StridedLayout
from nvmath.internal.package_ifc import StreamHolder
from nvmath.internal.tensor_ifc_torch import TorchTensor
from nvmath.internal.utils import device_ctx

from .tensor_ifc import DistributedTensor


def _get_symmetric_memory_allocator(backend: Literal["nvshmem", "nccl"]):
    if backend == "nvshmem":
        return nvshmem_empty_dlpack
    elif backend == "nccl":
        return nccl_empty_dlpack
    raise AssertionError(f"Internal error: unsupported backend {backend}.")


# Most methods aren't redefined, because they simply act on the local array
class TorchDistributedTensor(TorchTensor, DistributedTensor):
    """
    TensorHolder for distributed torch tensors.
    """

    host_tensor_class: type[TorchDistributedTensor]  # set at the end of the file
    device_tensor_class: type[TorchDistributedTensor]  # set at the end of the file

    @classmethod
    def empty(
        cls, shape, device_id="cpu", *, dtype="float32", strides=None, stream_holder: StreamHolder | None = None, **context
    ) -> TorchDistributedTensor:
        """
        Create an empty tensor of the specified shape and data type on the specified device
        ('cpu' or device id).

        The strides, if specified, must correspond to a dense (possibly permuted) tensor
        and must not overlap.

        For device allocations if symmetric_memory != None:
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

        layout = StridedLayout(shape, strides, 1)
        if not layout.is_contiguous_any:
            raise ValueError("TorchDistributedTensor.empty() only supports contiguous layouts")

        if device_id == "cpu":
            if symmetric_memory or make_symmetric or skip_symmetric_check:
                raise ValueError("symmetric memory options cannot be used when allocating tensor on CPU")
            return super().empty(shape, device_id, dtype=dtype, strides=strides, stream_holder=stream_holder, **context)

        ctx = nvmath.distributed.get_context()
        if ctx is None:
            raise RuntimeError("The distributed runtime hasn't been initialized")

        if device_id != ctx.device_id:
            raise RuntimeError(
                f"TorchDistributedTensor must be allocated on the same device as the "
                f"nvmath.distributed runtime on this process ({ctx.device_id}), got "
                f"device_id={device_id}"
            )

        logger = context.get("logger")

        if not symmetric_memory:
            if make_symmetric or skip_symmetric_check:
                raise ValueError("Use of symmetric memory option with symmetric_memory=None")
            return super().empty(
                shape, device_id=device_id, dtype=dtype, strides=strides, stream_holder=stream_holder, **context
            )

        dtype = TorchTensor.name_to_dtype[dtype]

        symmetric_memory_allocator = _get_symmetric_memory_allocator(symmetric_memory)

        with device_ctx(device_id):
            size = math.prod(shape, start=dtype.itemsize)
            # TODO: ideally strides should be set in DLPack, but cuda.core doesn't support
            # ndarray yet and instead returns a flat buffer.
            dlpack_buf = symmetric_memory_allocator(
                size,
                device_id,
                ctx.process_group,
                make_symmetric=make_symmetric,
                skip_symmetric_check=skip_symmetric_check,
                logger=logger,
            )
            tensor = torch.from_dlpack(dlpack_buf)
            # Buffer may be padded if make_symmetric=True.
            tensor = tensor[:size]
            if strides is None:
                tensor = tensor.view(dtype).view(shape)
            else:
                tensor = torch.as_strided(tensor.view(dtype), shape, strides)

        return cls(tensor)

    def to(
        self, device_id, stream_holder, symmetric_memory: None | Literal["nvshmem", "nccl"] = None
    ) -> TorchDistributedTensor:
        """Implements the :meth:`DistributedTensor.to` contract."""
        self._validate_to_device_id(device_id)

        if symmetric_memory and (self.device_id != "cpu" or device_id == "cpu"):
            raise ValueError("symmetric_memory is only supported for host-to-device copies")

        # Same device: no copy.
        if self.device_id == device_id:
            return self

        # For d2h and d2d, we require a stream to ensure that the source data is ready
        # before the copy operation is launched.
        if self.device_id != "cpu" and stream_holder is None:
            raise AssertionError("Internal error: a stream holder should be provided for d2h or d2d copies.")

        # CPU-to-GPU or GPU-to-CPU:
        # Match the NDBuffer-based (numpy/cupy) behavior in both directions:
        # the destination layout is the source layout converted to dense,
        # keeping the source's stride order (to_dense("K")). torch.copy_
        # is elementwise, so it accepts arbitrary source layouts too.
        # (torch's own .to() preserves a non-dense source layout as-is for
        # D2H copies, which is inconsistent with the other backends.)
        dst_strides = self.to_strides(device_id) or None
        # empty() is called with stream_holder=None because the stream context is already
        # entered here, so it allocates on the current stream, which is stream_holder's.
        # Passing stream_holder would enter the same context again.
        if device_id == "cpu":
            # D2H: blocking copy.
            with stream_holder.ctx:
                result = TorchDistributedTensor.empty(
                    self.shape,
                    device_id="cpu",
                    dtype=self.dtype,
                    strides=dst_strides,
                    stream_holder=None,
                )
                # PyTorch's blocking D2H copy leaves the CPU result ready to use.
                result.tensor.copy_(self.tensor, non_blocking=False)
        else:
            # H2D
            stream_ctx = contextlib.nullcontext() if stream_holder is None else stream_holder.ctx
            with stream_ctx:
                result = TorchDistributedTensor.empty(
                    self.shape,
                    device_id=device_id,
                    dtype=self.dtype,
                    strides=dst_strides,
                    stream_holder=None,
                    make_symmetric=symmetric_memory is not None,
                    symmetric_memory=symmetric_memory,
                )
                try:
                    result.tensor.copy_(self.tensor, non_blocking=True)
                finally:
                    # Wait for the upload and any GPU layout copy, even if
                    # PyTorch raises after queuing work.
                    torch.cuda.current_stream(device_id).synchronize()
            if symmetric_memory == "nvshmem":
                assert result.is_symmetric_memory, "Internal error."
        return result

    def reshape(self, shape: Sequence[int], *, copy: bool | None = None) -> TorchDistributedTensor:
        if copy and self.device_id != "cpu":
            raise NotImplementedError("reshape with copy=True is not supported for TorchDistributedTensor on GPU")
        return super().reshape(shape, copy=copy)


TorchDistributedTensor.host_tensor_class = TorchDistributedTensor
TorchDistributedTensor.device_tensor_class = TorchDistributedTensor
