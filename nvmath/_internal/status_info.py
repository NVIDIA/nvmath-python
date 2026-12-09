# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TypeVar

import numpy as np

from nvmath._internal.stream.resolution import StatefulCudaStreamResolver
from nvmath.internal.package_ifc import AnyStream, StreamHolder
from nvmath.internal.tensor_ifc_numpy import CudaTensor, NumpyTensor

StatusInfoT = TypeVar("StatusInfoT", bound="StatusInfo")


class StatusInfo:
    """Base class for status objects backed by device memory.

    Subclasses should provide public, operation-specific docstrings and set
    ``_operation_name`` for use in failure messages.
    """

    __slots__ = ("_info_device", "_stream_resolver", "_info_host", "_info_ready", "_is_batched")

    _operation_name = "Operation"
    _info_device: CudaTensor
    _stream_resolver: StatefulCudaStreamResolver
    _info_host: NumpyTensor
    _info_ready: bool
    _is_batched: bool

    def __new__(cls) -> StatusInfo:
        """Prevent users from constructing status objects directly."""
        raise TypeError(f"{cls.__name__} cannot be instantiated directly")

    @classmethod
    def _create(
        cls: type[StatusInfoT],
        shape: tuple[int, ...],
        dtype: str,
        is_batched: bool,
        stream_holder: StreamHolder,
        stream_resolver: StatefulCudaStreamResolver,
    ) -> StatusInfoT:
        """Create a status object for use by an nvmath operation."""
        info = object.__new__(cls)
        info._info_device = CudaTensor.empty(
            shape,
            stream_holder.device_id,
            dtype=dtype,
            stream_holder=stream_holder,
        )
        info._stream_resolver = stream_resolver
        info._info_host = NumpyTensor.empty(shape, dtype=dtype)
        info._info_ready = False
        info._is_batched = is_batched
        return info

    def get_value(self, *, stream: AnyStream | int | None = None) -> np.ndarray:
        """Copy the status to host memory once and return the cached value."""
        if not self._info_ready:
            stream_holder = self._stream_resolver(stream)
            self._info_host.copy_(self._info_device, stream_holder)
            self._info_host.tensor.setflags(write=False)
            self._info_ready = True
        return self._info_host.tensor

    def raise_if_failed(self, *, stream: AnyStream | int | None = None) -> None:
        """Retrieve the status and raise when it reports a failure."""
        info = self.get_value(stream=stream)

        if bool(np.all(info == 0)):
            return

        operation = self._operation_name
        if not self._is_batched:
            status = int(info.item())
            if status > 0:
                raise RuntimeError(f"{operation} failed with info={status}.")
            raise AssertionError(f"Internal error: {operation.lower()} reported invalid argument info={status}.")

        failed_batch_indices = np.where(info > 0)[0]
        if len(failed_batch_indices) > 0:
            failed_info_values = info[failed_batch_indices]
            raise RuntimeError(
                f"{operation} failed for batch indices {failed_batch_indices} with info values {failed_info_values}."
            )
        raise AssertionError(f"Internal error: {operation.lower()} reported invalid argument info values: {info}.")
