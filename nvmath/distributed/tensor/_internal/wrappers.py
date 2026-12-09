# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import logging
import math
import sys
import weakref
from collections.abc import Sequence
from logging import Logger
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal.workspace import Workspace
from nvmath._utils import CudaDataType
from nvmath.bindings import cutensorMp
from nvmath.distributed._internal.tensor_ifc import DistributedTensor
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid
from nvmath.internal._layout import StridedLayout
from nvmath.internal.package_ifc import StreamHolder
from nvmath.internal.typemaps import DATA_TYPE_TO_NAME, NAME_TO_DATA_TYPE
from nvmath.tensor._internal.typemaps import (
    get_compute_type_name,
    get_default_compute_type_from_dtype_names,
    get_supported_compute_types,
)
from nvmath.tensor._internal.wrappers import (
    check_qualifiers,
    log_qualifiers,
    tensor_qualifiers_dtype,
)

from .caching import get_handle
from .cutensor_config_ifc import ContractionPlanPreference

# To prevent type checking this file on Windows (this assert needs to be at the top level)
assert sys.platform == "linux"

if TYPE_CHECKING:
    import nccl.core

__all__ = [
    "Handle",
    "TensorDescriptor",
    "ContractionDescriptor",
    "BinaryContractionDescriptor",
    "ContractionPlan",
    "BinaryContractionPlan",
    "tensor_qualifiers_dtype",
]

# `tensor_qualifiers_dtype`, `check_qualifiers` and `log_qualifiers` are cuTENSOR-side
# helpers shared with (and imported from) `nvmath.tensor`: cuTENSORMp takes cuTENSOR's
# `cutensorOperator_t` for the operand qualifiers, so there is a single set of rules
# for both. `tensor_qualifiers_dtype` is re-exported here as part of this module's
# public API.
#
# The scale factor (alpha/beta) rules below are the opposite case: they live only here,
# because cuTENSORMp gives no way to query the scale factor type and `nvmath.tensor` has no
# need for one (it queries cuTENSOR instead).


class Handle:
    """
    A wrapper for a cuTENSORMp library handle (``cuTensorMpHandle``).

    When ``handle_ptr`` is not provided, a persistent handle is retrieved from cache
    (automatically created and cached the first time) for the given device and NCCL
    communicator. This handle is destroyed on ``nvmath.distributed.finalize()``.
    When ``handle_ptr`` is provided, the handle is treated as user-owned and users are
    responsible for its lifetime (destroying it).

    Args:
        nccl_comm: nccl4py communicator to use as parent communicator for this handle.
        stream: stream to associate with this handle.
        handle_ptr: An existing cuTENSORMp handle to wrap. If ``None``, a persistent
            handle is retrieved from cache.
        logger: Optional logger used to report handle creation/reuse.
    """

    __slots__ = ("_handle", "_nccl_comm")

    _handle: int
    _nccl_comm: "nccl.core.Communicator"

    def __init__(
        self,
        nccl_comm: "nccl.core.Communicator",
        stream: StreamHolder,
        handle_ptr: int | None = None,
        logger: Logger | None = None,
    ):
        if handle_ptr is None:
            self._handle = get_handle(nccl_comm.ptr, nccl_comm.device.device_id, stream.ptr)
            if logger is not None and logger.isEnabledFor(logging.INFO):
                logger.info("Using persistent library handle: %s.", self._handle)
        else:
            self._handle = handle_ptr
            if logger is not None and logger.isEnabledFor(logging.INFO):
                logger.info("The library handle has been set to the specified value: %s.", self._handle)
        self._nccl_comm = nccl_comm

    @property
    def ptr(self) -> int:
        return self._handle

    @property
    def nccl_comm(self) -> "nccl.core.Communicator":
        return self._nccl_comm

    @property
    def device_id(self) -> int:
        return self._nccl_comm.device.device_id


def _process_grid_to_cutensormp_ranks(process_grid):
    """
    Generate rank vector for cutensorMpCreateTensorDescriptor from a ProcessGrid.
    Returning 0 means returning nullptr which cuTENSORMp interprets as the sequence
    ``range(nranks)``.
    """
    if process_grid._is_fully_replicated():
        return 0

    if process_grid.layout == ProcessGrid.Layout.COL_MAJOR:
        # cuTENSORMp's default rank layout is column-major.
        return 0

    if process_grid.layout == ProcessGrid.Layout.ROW_MAJOR:
        nranks = math.prod(process_grid._extended_shape)
        grid = np.arange(nranks).reshape(process_grid._extended_shape)
        # cuTENSORMp uses column-major layout for the process grid, with the last dimension
        # being the replication factor, so move replication_factor to last axis and flatten
        # the array using F order.
        return np.moveaxis(grid, 0, -1).ravel("F")

    # Using a custom process layout.
    assert process_grid._process_array is not None, "Internal error."
    if process_grid.replication_factor > 1:
        return np.moveaxis(process_grid._process_array, 0, -1).ravel("F")
    return process_grid._process_array.ravel("F")


class TensorDescriptor:
    """
    A managed wrapper for cuTENSORMp tensor descriptors with automatic resource cleanup.

    This class wraps a cuTENSORMp tensor descriptor (``cutensorMpTensorDescriptor_t``) and
    automatically manages its lifetime. The underlying C descriptor is created on
    initialization, and a ``weakref.finalize`` callback destroys it when this object is
    garbage collected (same design as ``nvmath.tensor``).

    cuTENSORMp has the following requirements for local strides:
    - If local layout is compact Fortran on all ranks, we can pass elementStride=null
      to the library.
    - If local layout is *not* compact Fortran on all ranks, we have to pass explicit
      strides (which refer to the local layout) and the strides have to be the same on
      all ranks, and strictly positive. Empty ranks (with no data) have to pass the same
      explicit strides as other ranks.

    Args:
        handle: The cuTENSORMp library handle.
        extents: The local extents (shape) of each mode of the distributed tensor.
        distribution: The block-cyclic distribution of the tensor.
        dtype: The data type of the tensor as a string.
        strides: The stride for each mode of the tensor's local data, in elements of the
            base type. Must have the same length as ``extents``.
        explicit_strides: The actual strides to pass to cuTENSORMp. Can be None for
            compact F layout. If not None, can differ from real local strides for
            empty ranks.
        is_lazily_conjugated: Whether the tensor has PyTorch's lazy conjugation flag set.
    """

    __slots__ = (
        "_device_id",
        "_extents",
        "_distribution",
        "_dtype",
        "_strides",
        "_is_lazily_conjugated",
        "_tensor_desc",
        "_finalizer",
        "__weakref__",
    )

    def __init__(
        self,
        handle: Handle,
        extents: Sequence[int],
        distribution: BlockCyclic,
        dtype: str,
        strides: Sequence[int],
        explicit_strides: tuple[int, ...] | None,
        is_lazily_conjugated: bool = False,
    ):
        if not isinstance(distribution, BlockCyclic):
            raise TypeError("TensorDescriptor requires a BlockCyclic distribution")

        if not distribution._bound:
            raise RuntimeError("TensorDescriptor requires a bound BlockCyclic distribution")

        if distribution.first_process != (0,) * distribution.ndim:
            raise ValueError(
                f"cuTENSORMp doesn't support BlockCyclic distributions with non-zero "
                f"first_process coordinate (got first_process={distribution.first_process}). "
                f"Use a ProcessGrid with a custom process_array to achieve the same effect."
            )

        self._device_id = handle.device_id
        self._extents = tuple(extents)
        self._distribution = distribution
        self._dtype = dtype
        self._strides = tuple(strides)
        self._is_lazily_conjugated = is_lazily_conjugated
        num_modes = len(extents)
        if num_modes != len(strides):
            raise ValueError(
                f"The number of extents and strides must be the same, but got "
                f"len(extents)={num_modes} and len(strides)={len(strides)}"
            )

        if math.prod(extents) > 0:
            if explicit_strides is not None:
                assert explicit_strides == self._strides, "Internal error."
            else:
                # if explicit_strides is None, strides must be compact F.
                assert StridedLayout(extents, strides, 1).is_contiguous_f, "Internal error."

        process_grid = distribution.process_grid
        # cuTENSORMp's blockStride is not yet supported here. null blockStride
        # selects ordinary linear local addressing without inter-block padding.
        block_stride = 0
        nranks = math.prod(process_grid.shape) * process_grid.replication_factor
        ranks = _process_grid_to_cutensormp_ranks(process_grid)

        self._tensor_desc = cutensorMp.create_tensor_descriptor(
            handle.ptr,
            num_modes,
            distribution._data_global_shape,
            explicit_strides if explicit_strides is not None else 0,
            distribution.block_sizes,
            block_stride,
            process_grid.shape,
            nranks,
            ranks,
            NAME_TO_DATA_TYPE[dtype],
        )
        # weakref.finalize is valid because this destroy function is *NOT* a collective.
        self._finalizer = weakref.finalize(self, cutensorMp.destroy_tensor_descriptor, self._tensor_desc)

    @property
    def ptr(self) -> int:
        return self._tensor_desc

    @property
    def shape(self) -> tuple[int, ...]:
        """The local tensor shape"""
        return self._extents

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def strides(self) -> tuple[int, ...]:
        return self._strides

    @property
    def distribution(self) -> BlockCyclic:
        return self._distribution

    @property
    def is_lazily_conjugated(self) -> bool:
        return self._is_lazily_conjugated

    def check_compatible(
        self, tensor: DistributedTensor, distribution: BlockCyclic, *, operand_name: str, check_conjugate: bool = True
    ) -> None:
        error_pattern = (
            f"The operand {operand_name} must have the same {{attr}} "
            f"as the one specified during the initialization of the operation."
        )

        if self.distribution != distribution:
            raise ValueError(error_pattern.format(attr="distribution"))

        if tensor.shape != self._extents:
            raise ValueError(error_pattern.format(attr="shape"))

        if self.dtype != tensor.dtype:
            raise ValueError(error_pattern.format(attr="dtype"))

        if check_conjugate and self._is_lazily_conjugated != tensor.is_conjugate:
            raise ValueError(error_pattern.format(attr="conjugate flag"))

        # This descriptor records the strides of the operand *on its own device*:
        # for host operands those are the strides of the device mirror, not the
        # host strides themselves.
        actual = tensor.to_strides(self._device_id)
        if self.strides != actual:
            layout = f"memory layout (expected local strides {self.strides}, got {actual}"
            host_strides = tuple(tensor.strides)
            if tensor.device_id == "cpu" and host_strides != actual:
                layout += f", converted from the host strides {host_strides}"
            raise ValueError(error_pattern.format(attr=layout + ")"))

    @classmethod
    def from_tensor_holder(
        cls, handle: Handle, tensor: DistributedTensor, distribution: BlockCyclic, explicit_strides: tuple[int, ...] | None
    ) -> "TensorDescriptor":
        """
        Create a TensorDescriptor from a DistributedTensor holder and its distribution spec.

        Args:
            handle: The cuTENSORMp library handle.
            tensor: The DistributedTensor holder to create the descriptor from.
            distribution: the tensor's block-cyclic distribution.

        Returns:
            A TensorDescriptor with properties derived from the tensor holder and
            distribution.
        """
        if not distribution._bound:
            raise RuntimeError("The global extents of this distributed tensor are unknown.")
        return cls(
            handle=handle,
            extents=tensor.shape,
            distribution=distribution,
            dtype=tensor.dtype,
            strides=tensor.strides,
            explicit_strides=explicit_strides,
            is_lazily_conjugated=tensor.is_conjugate,
        )


# Data type of the alpha/beta scale factors that cuTENSORMp expects, keyed by the data type
# of the contraction output (D). ``cutensorMpContract`` takes both scale factors as host
# pointers with no type information and reads them with the scalar type of D: the 2-byte
# output types use a 4-byte float (not the element type), and every other supported output
# type uses scale factors of the output type itself.
# https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcreatecontraction
CONTRACTION_SCALAR_DATA_TYPES: dict[str, str] = {
    "float16": "float32",
    "bfloat16": "float32",
    "float32": "float32",
    "complex64": "complex64",
    "float64": "float64",
    "complex128": "complex128",
}


def get_contraction_scalar_data_type_name(data_type_name: str) -> str:
    try:
        return CONTRACTION_SCALAR_DATA_TYPES[data_type_name]
    except KeyError:
        raise ValueError(
            f"No scale factor (alpha/beta) data type is defined for data type {data_type_name}. "
            f"Supported data types: {', '.join(CONTRACTION_SCALAR_DATA_TYPES)}."
        ) from None


class ContractionDescriptor:
    """
    Base wrapper for a cuTENSORMp contraction operation descriptor
    (``cutensorMpOperationDescriptor_t``).

    Wraps the operation descriptor together with its operand :class:`TensorDescriptor`
    objects and destroys the underlying C descriptor via a ``weakref.finalize`` callback
    when garbage collected. Subclasses build the concrete operation descriptor
    (same design as ``nvmath.tensor``). Only the binary subclass is implemented today:
    cuTENSORMp exposes no ternary contraction API, so the ternary descriptor is deferred
    together with the rest of the ternary scaffolding.

    Resource cleanup: this wrapper keeps strong references to the operand
    :class:`TensorDescriptor` objects, so callers do not need to retain them separately.
    They stay alive for as long as this descriptor is alive and are cleaned up (via their
    own finalizers) once it is released.
    """

    __slots__ = ("_contraction_desc", "_finalizer", "_handle", "_scalar_type", "_tensor_descs", "__weakref__")

    _qualifier_count: ClassVar[int]
    """Length of the qualifiers array, with one unary operator per non-output operand."""

    _multiplicand_names: ClassVar[tuple[str, ...]]
    """Keys of the multiplicand operand descriptors in ``_tensor_descs`` for this arity."""

    _contraction_desc: int
    _finalizer: weakref.finalize
    _handle: Handle
    _scalar_type: CudaDataType
    _tensor_descs: dict[str, TensorDescriptor]

    def __init__(
        self, handle: Handle, contraction_desc: int, tensor_descs: dict[str, TensorDescriptor], scalar_type: CudaDataType
    ):
        self._handle = handle
        self._contraction_desc = contraction_desc
        self._tensor_descs = tensor_descs
        self._scalar_type = scalar_type
        # weakref.finalize is valid because this destroy function is *NOT* a collective.
        self._finalizer = weakref.finalize(self, cutensorMp.destroy_operation_descriptor, self._contraction_desc)

    def _check_qualifiers(self, qualifiers: np.ndarray | None) -> np.ndarray:
        return check_qualifiers(qualifiers, self._qualifier_count)

    @staticmethod
    def _log_qualifiers(logger: Logger, qualifiers: np.ndarray, qualifier_names: Sequence[str]) -> None:
        log_qualifiers(logger, qualifiers, qualifier_names)

    def _get_compute_type(self, compute_type: int | None, logger: Logger) -> int:
        dtype_names = [self._tensor_descs[name].dtype for name in self._multiplicand_names]
        if compute_type is None:
            compute_type = get_default_compute_type_from_dtype_names(dtype_names)
        elif compute_type not in get_supported_compute_types(dtype_names):
            raise ValueError(f"Invalid compute type: {compute_type} for this operand data type combination.")
        if logger.isEnabledFor(logging.INFO):
            logger.info(f"The compute type is: {get_compute_type_name(compute_type)}.")
        return compute_type

    @property
    def ptr(self) -> int:
        return self._contraction_desc

    @property
    def handle(self) -> Handle:
        return self._handle

    def get_tensor_descriptor(self, op_name: str) -> TensorDescriptor:
        """Return the descriptor for the named operand."""
        return self._tensor_descs[op_name]

    @property
    def has_replicated_operand_or_result(self) -> bool:
        """Whether any operand or the result is distributed with replication."""
        return any(desc.distribution.replication_factor > 1 for desc in self._tensor_descs.values())

    def check_compatible(
        self, op_name: str, tensor: DistributedTensor, distribution: BlockCyclic, *, check_conjugate: bool = True
    ) -> None:
        """Validate ``tensor`` against the named operand's descriptor."""
        self._tensor_descs[op_name].check_compatible(
            tensor, distribution, operand_name=op_name, check_conjugate=check_conjugate
        )

    @property
    def scalar_type(self) -> CudaDataType:
        return self._scalar_type

    @property
    def scalar_dtype_name(self) -> str:
        """Data type name of the ``alpha``/``beta`` scale factors this operation expects."""
        return DATA_TYPE_TO_NAME[self._scalar_type]

    @property
    def scalar_dtype(self) -> np.dtype:
        """Numpy dtype of the ``alpha``/``beta`` scale factors this operation expects."""
        return np.dtype(self.scalar_dtype_name)


# NOTE: only the binary arity is implemented here, because cuTENSORMp does not provide a
# ternary contraction API yet.
class BinaryContractionDescriptor(ContractionDescriptor):
    """
    Operation descriptor for a binary contraction ``d = a * b + c``
    (``cutensorMpCreateContraction``).
    """

    __slots__ = ()
    _qualifier_count = 3
    _multiplicand_names = ("a", "b")

    def __init__(
        self,
        *,
        handle: Handle,
        desc_a: TensorDescriptor,
        mode_a: Sequence[int],
        desc_b: TensorDescriptor,
        mode_b: Sequence[int],
        desc_c: TensorDescriptor,
        mode_c: Sequence[int],
        desc_d: TensorDescriptor,
        mode_d: Sequence[int],
        compute_type: int | None,
        logger: Logger,
        qualifiers: np.ndarray | None = None,
    ):
        qualifiers = self._check_qualifiers(qualifiers)
        self._tensor_descs = {"a": desc_a, "b": desc_b, "c": desc_c, "out": desc_d}
        compute_type = self._get_compute_type(compute_type, logger)

        # The data type of the alpha/beta scale factors is determined by the
        # output (D) data type: cutensorMpContract reads both scale factors from host
        # pointers with no type information, using the scalar type of D, so passing
        # another type makes the library read the wrong number of bytes and silently
        # corrupt the result.
        scalar_type = NAME_TO_DATA_TYPE[get_contraction_scalar_data_type_name(self._tensor_descs["out"].dtype)]

        contraction_desc = cutensorMp.create_contraction(
            handle.ptr,
            desc_a.ptr,
            mode_a,
            qualifiers[0],
            desc_b.ptr,
            mode_b,
            qualifiers[1],
            desc_c.ptr,
            mode_c,
            qualifiers[2],
            desc_d.ptr,
            mode_d,
            compute_type,
        )
        super().__init__(handle, contraction_desc, self._tensor_descs, scalar_type)
        if logger.isEnabledFor(logging.INFO):
            self._log_qualifiers(logger, qualifiers, ("a", "b", "c"))


def _add_distribution_hint(error: cutensorMp.cuTENSORMpError, contraction_desc: ContractionDescriptor) -> None:
    message = str(error)
    if "NOT_SUPPORTED" in message:
        support = "is not"
    elif "INTERNAL_ERROR" in message:
        support = "may not be"
    else:
        return
    hint = f"This case {support} supported by cuTENSORMp. Consider using another distribution for the operands or the result"
    if contraction_desc.has_replicated_operand_or_result:
        hint += " (or no replication factor)"
    # cuTENSORMpError keeps its message in a single str argument.
    error.args = (f"{message} {hint}.",)


class ContractionPlan:
    """
    Base wrapper for a cuTENSORMp contraction plan (``cutensorMpPlan_t``).

    Creates an execution plan from a :class:`ContractionDescriptor` and destroys it via a
    ``weakref.finalize`` callback when garbage collected. Subclasses expose the concrete
    :meth:`execute` entry point (same design as ``nvmath.tensor``). Only the binary subclass
    exists today: cuTENSORMp has no ternary contraction API, so the ternary wrapper is left
    for the future along with the rest of the ternary scaffolding.
    """

    __slots__ = (
        "_handle",
        "_contraction_desc",
        "_plan_preference",
        "_plan",
        "_finalizer",
        "_required_workspace_device_size",
        "_required_workspace_host_size",
        "_alpha",
        "_beta",
        "_alpha_ptr",
        "_beta_ptr",
        "__weakref__",
    )

    _handle: Handle
    _contraction_desc: ContractionDescriptor
    _plan_preference: ContractionPlanPreference
    _plan: int
    _finalizer: weakref.finalize
    _required_workspace_device_size: np.ndarray
    _required_workspace_host_size: np.ndarray
    _alpha: np.ndarray
    _beta: np.ndarray
    _alpha_ptr: int
    _beta_ptr: int

    def __init__(
        self,
        handle: Handle,
        contraction_desc: ContractionDescriptor,
        plan_preference: ContractionPlanPreference,
        stream: StreamHolder,
    ):
        self._handle = handle
        self._contraction_desc = contraction_desc
        self._plan_preference = plan_preference
        try:
            self._plan = cutensorMp.create_plan(
                handle.ptr,
                contraction_desc.ptr,
                plan_preference._plan_preference_ptr,
            )
        except cutensorMp.cuTENSORMpError as error:
            _add_distribution_hint(error, contraction_desc)
            raise
        # `set_stream` rebinds the plan's stream and inserts a one-way event dependency
        # from the plan's current stream to the new one.
        cutensorMp.set_stream(self._handle.ptr, self._plan, stream.ptr)
        # weakref.finalize is valid because this destroy function is *NOT* a collective.
        self._finalizer = weakref.finalize(self, cutensorMp.destroy_plan, self._plan)
        self._required_workspace_device_size = np.empty(
            1, dtype=cutensorMp.get_plan_attribute_dtype(cutensorMp.PlanAttribute.REQUIRED_WORKSPACE_DEVICE)
        )
        self._required_workspace_host_size = np.empty(
            1, dtype=cutensorMp.get_plan_attribute_dtype(cutensorMp.PlanAttribute.REQUIRED_WORKSPACE_HOST)
        )

        # Scratch for the scale factors, overwritten by every execute(). The cached
        # addresses keep the pointer lookup out of the launch path. The arrays are never
        # rebound, so the addresses stay valid.
        self._alpha = np.empty(1, dtype=contraction_desc.scalar_dtype)
        self._beta = np.empty(1, dtype=contraction_desc.scalar_dtype)
        self._alpha_ptr = get_numpy_ndarray_ptr(self._alpha)
        self._beta_ptr = get_numpy_ndarray_ptr(self._beta)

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
        return int(self._required_workspace_device_size.item())

    @property
    def required_workspace_host_size(self) -> int:
        cutensorMp.plan_get_attribute(
            self._handle.ptr,
            self._plan,
            cutensorMp.PlanAttribute.REQUIRED_WORKSPACE_HOST,
            get_numpy_ndarray_ptr(self._required_workspace_host_size),
            self._required_workspace_host_size.itemsize,
        )
        return int(self._required_workspace_host_size.item())


class BinaryContractionPlan(ContractionPlan):
    """
    Execution plan for a binary contraction ``d = a * b + c``
    (executed via ``cutensorMpContract``).
    """

    __slots__ = ()

    def execute(
        self,
        alpha: float | complex,
        beta: float | complex,
        a: DistributedTensor,
        b: DistributedTensor,
        c: DistributedTensor,
        d: DistributedTensor,
        workspace_host: Workspace,
        workspace_device: Workspace,
        stream: StreamHolder,
    ):
        self._alpha[0] = alpha
        self._beta[0] = beta
        cutensorMp.set_stream(self.handle.ptr, self._plan, stream.ptr)
        try:
            cutensorMp.contract(
                self.handle.ptr,
                self.ptr,
                self._alpha_ptr,
                a.data_ptr,
                b.data_ptr,
                self._beta_ptr,
                c.data_ptr,
                d.data_ptr,
                workspace_device.raw_ptr,
                workspace_host.raw_ptr,
            )
        except cutensorMp.cuTENSORMpError as error:
            _add_distribution_hint(error, self._contraction_desc)
            raise
