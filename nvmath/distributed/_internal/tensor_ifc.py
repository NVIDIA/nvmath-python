# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Common distributed tensor interface.
"""

from __future__ import annotations  # allows typehint of class methods to return the self class

__all__ = ["DistributedTensor"]

from abc import abstractmethod
from collections.abc import Sequence
from typing import Literal

import nvmath.distributed
from nvmath.bindings import nvshmem  # type: ignore
from nvmath.distributed._internal.nvshmem import free
from nvmath.distributed._internal.nvshmem import is_initialized as is_nvshmem_initialized
from nvmath.internal.ndbuffer import StridedLayout
from nvmath.internal.package_ifc import StreamHolder
from nvmath.internal.tensor_ifc import Tensor, TensorHolder


class DistributedTensor(TensorHolder[Tensor]):
    """Base class for distributed tensors.

    Sets flag during construction to indicate if the tensor is on NVSHMEM symmetric memory
    or not.
    """

    def __init__(self, tensor):
        super().__init__(tensor)
        self._is_symmetric_memory = False
        if self.device == "cuda" and is_nvshmem_initialized():
            self._is_symmetric_memory = nvshmem.ptr(self.data_ptr, nvshmem.my_pe()) != 0

    @property
    def is_symmetric_memory(self):
        """True if the tensor is on NVSHMEM symmetric heap.

        This doesn't apply to NCCL, because window registrations in NCCL are
        on a per-communicator basis, not global.
        """
        return self._is_symmetric_memory

    def _validate_to_device_id(self, device_id) -> None:
        ctx = nvmath.distributed.get_context()
        if ctx is None:
            raise RuntimeError("The distributed runtime hasn't been initialized")

        # Check source device_id
        if self.device_id not in ("cpu", ctx.device_id):
            raise ValueError(
                f"Tensor is on device {self.device_id}, but the nvmath.distributed "
                f"runtime was initialized on device {ctx.device_id}."
            )

        # Check target device_id
        if device_id != "cpu":
            if not isinstance(device_id, int):
                raise ValueError(f"The device must be specified as an integer or 'cpu', got '{device_id}'.")

            if device_id != ctx.device_id:
                raise ValueError(
                    f"DistributedTensor.to() requires device_id to be the device the "
                    f"nvmath.distributed runtime was initialized with (device {ctx.device_id}), "
                    f"got {device_id}."
                )

    def to_strides(self, device_id: int | Literal["cpu"]) -> tuple[int, ...]:
        """Strides of the tensor that ``to(device_id, ...)`` would produce, without copying.
        This mirrors the :meth:`to` contract.

        Args:
            device_id: Destination device of the copy, with the same meaning as in
                :meth:`to`.

        Returns:
            The strides, in elements, of the tensor :meth:`to` would return.
        """
        if device_id == self.device_id:
            return tuple(self.strides)
        return StridedLayout(self.shape, self.strides, 1).to_dense("K").strides

    @abstractmethod
    def to(
        self,
        device_id: int | Literal["cpu"],
        stream_holder: StreamHolder | None,
        symmetric_memory: None | Literal["nvshmem", "nccl"] = None,
    ) -> DistributedTensor:
        """Copy the TensorHolder to a different device.

        The source may have any layout (including non-contiguous views); the copy is
        elementwise. When a copy is performed, the destination is allocated as a dense
        layout in the source's stride order (K order). If the TensorHolder is already
        on the requested device, no copy is performed and the layout is unchanged.

        Args:
            device_id: Device to which to copy the TensorHolder. If not "cpu", must be
                the device assigned to the nvmath.distributed runtime on this process.
                No copy is performed if the TensorHolder is already on the requested device.

            stream_holder: stream to use for this copy operation.

            symmetric_memory: Only supported for H2D copies, where:
                - If 'nvshmem': copies to NVSHMEM symmetric memory heap.
                - If 'nccl': Allocates the buffer with NCCL (but doesn't register with NCCL
                  symmetric memory, as registrations are per-communicator, not global).

                In both cases, each buffer is padded to the global max for identically-sized
                buffers on every rank.

                Target device must be the one used to initialize NVSHMEM or NCCL on this
                process.

        Returns:
            A DistributedTensor on the requested device.
        """
        raise NotImplementedError

    @abstractmethod
    def reshape(self, shape: Sequence[int], *, copy: bool | None = None) -> DistributedTensor:
        raise NotImplementedError

    def free_symmetric(self) -> None:
        """
        Release this tensor's allocation on NVSHMEM symmetric memory heap
        (doesn't apply to NCCL).

        - This is a collective call.
        - The caller must ensure that there is no in-flight device work using this buffer.
        - The tensor must own the allocation.
        """
        if not self._is_symmetric_memory:
            raise TypeError("tensor is not on symmetric memory")

        free(self.data_ptr)
