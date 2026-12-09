# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import weakref
from collections.abc import Sequence

import numpy as np

from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal.workspace import Workspace
from nvmath.bindings import cutensorMp
from nvmath.distributed._internal.tensor_ifc import DistributedTensor
from nvmath.distributed.tensor._internal.wrappers import Handle, TensorDescriptor
from nvmath.internal.package_ifc import StreamHolder

__all__ = [
    "Handle",
    "TensorDescriptor",
    "RedistributionDescriptor",
    "RedistributionPlan",
]


class RedistributionDescriptor:
    """
    Operation descriptor for a redistribution (``cutensorMpCreateRedistribution``).

    Wraps the operation descriptor together with its operand :class:`TensorDescriptor`
    objects and destroys the underlying C descriptor via a ``weakref.finalize`` callback
    when garbage collected.

    Resource cleanup: this wrapper keeps strong references to the operand
    :class:`TensorDescriptor` objects, so callers do not need to retain them separately.
    They stay alive for as long as this descriptor is alive and are cleaned up (via their
    own finalizers) once it is released.
    """

    __slots__ = ("_operation_desc", "_finalizer", "_handle", "_tensor_descs", "__weakref__")

    _operation_desc: int
    _finalizer: weakref.finalize
    _handle: Handle
    _tensor_descs: tuple[TensorDescriptor, TensorDescriptor]  # input and output descriptors

    def __init__(
        self,
        handle: Handle,
        input_descriptor: TensorDescriptor,
        input_modes: Sequence[int],
        output_descriptor: TensorDescriptor,
        output_modes: Sequence[int],
    ):
        self._operation_desc = cutensorMp.create_redistribution(
            handle.ptr,
            output_descriptor.ptr,
            output_modes,
            input_descriptor.ptr,
            input_modes,
        )
        self._handle = handle
        self._tensor_descs = (input_descriptor, output_descriptor)
        self._finalizer = weakref.finalize(self, cutensorMp.destroy_operation_descriptor, self._operation_desc)

    @property
    def ptr(self) -> int:
        return self._operation_desc

    @property
    def handle(self) -> Handle:
        return self._handle

    @property
    def tensor_descriptors(self) -> tuple[TensorDescriptor, TensorDescriptor]:
        """Return the input and output tensor descriptors."""
        return self._tensor_descs


class RedistributionPlan:
    """
    Execution plan for a cuTENSORMp redistribution (executed via
    ``cutensorMpRedistribute``).

    Creates an execution plan from a :class:`RedistributionDescriptor` and destroys it via a
    ``weakref.finalize`` callback when garbage collected.
    """

    __slots__ = (
        "_handle",
        "_operation_desc",
        "_plan",
        "_finalizer",
        "_required_workspace_host_size",
        "_required_workspace_device_size",
        "__weakref__",
    )

    _handle: Handle
    _operation_desc: RedistributionDescriptor
    _plan: int
    _finalizer: weakref.finalize
    _required_workspace_host_size: np.ndarray
    _required_workspace_device_size: np.ndarray

    def __init__(
        self,
        handle: Handle,
        operation_desc: RedistributionDescriptor,
        stream: StreamHolder,
    ):
        self._handle = handle
        self._operation_desc = operation_desc

        self._plan = cutensorMp.create_plan(
            handle.ptr,
            operation_desc.ptr,
            0,  # use default plan preference
        )
        # `set_stream` rebinds the plan's stream and inserts a one-way event dependency
        # from the plan's current stream to the new one.
        cutensorMp.set_stream(handle.ptr, self._plan, stream.ptr)

        self._finalizer = weakref.finalize(self, cutensorMp.destroy_plan, self._plan)
        self._required_workspace_host_size = np.empty(
            1, dtype=cutensorMp.get_plan_attribute_dtype(cutensorMp.PlanAttribute.REQUIRED_WORKSPACE_HOST)
        )
        self._required_workspace_device_size = np.empty(
            1, dtype=cutensorMp.get_plan_attribute_dtype(cutensorMp.PlanAttribute.REQUIRED_WORKSPACE_DEVICE)
        )

    @property
    def ptr(self) -> int:
        return self._plan

    @property
    def handle(self) -> Handle:
        return self._handle

    @property
    def required_workspace_device_size(self) -> int:
        cutensorMp.plan_get_attribute(
            self._handle.ptr,
            self._plan,
            cutensorMp.PlanAttribute.REQUIRED_WORKSPACE_DEVICE,
            get_numpy_ndarray_ptr(self._required_workspace_device_size),
            self._required_workspace_device_size.itemsize,
        )
        return int(self._required_workspace_device_size[0])

    @property
    def required_workspace_host_size(self) -> int:
        cutensorMp.plan_get_attribute(
            self._handle.ptr,
            self._plan,
            cutensorMp.PlanAttribute.REQUIRED_WORKSPACE_HOST,
            get_numpy_ndarray_ptr(self._required_workspace_host_size),
            self._required_workspace_host_size.itemsize,
        )
        return int(self._required_workspace_host_size[0])

    def execute(
        self,
        source: DistributedTensor,
        destination: DistributedTensor,
        workspace_host: Workspace,
        workspace_device: Workspace,
        stream: StreamHolder,
    ):
        cutensorMp.set_stream(self._handle.ptr, self._plan, stream.ptr)
        cutensorMp.redistribute(
            self._handle.ptr,
            self._plan,
            destination.data_ptr,
            source.data_ptr,
            workspace_device.raw_ptr,
            workspace_host.raw_ptr,
        )
