# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import logging
import weakref
from collections.abc import Sequence
from logging import Logger
from typing import ClassVar

import numpy as np

from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal._strides_helpers import compute_strides
from nvmath._internal.workspace import Workspace
from nvmath._utils import CudaDataType
from nvmath.bindings import cutensor
from nvmath.internal import utils
from nvmath.internal.package_ifc import StreamHolder
from nvmath.internal.tensor_ifc import TensorHolder
from nvmath.internal.typemaps import DATA_TYPE_TO_NAME, NAME_TO_DATA_TYPE

from .cutensor_config_ifc import ContractionPlanPreference
from .cutensor_utils import compute_pointer_alignment
from .typemaps import (
    get_compute_type_name,
    get_default_compute_type_from_dtype_names,
    get_supported_compute_types,
)

__all__ = [
    "Handle",
    "TensorDescriptor",
    "ContractionDescriptor",
    "BinaryContractionDescriptor",
    "TernaryContractionDescriptor",
    "ContractionPlan",
    "BinaryContractionPlan",
    "TernaryContractionPlan",
    "tensor_qualifiers_dtype",
]

tensor_qualifiers_dtype = np.int32
DEFAULT_ALIGNMENT_REQUIREMENT = 256


def _format_qualifier(qualifier: int) -> str:
    try:
        return cutensor.Operator(qualifier).name
    except ValueError:
        return str(qualifier)


def check_qualifiers(qualifiers: np.ndarray | None, expected_size: int) -> np.ndarray:
    if qualifiers is None:
        return np.full(expected_size, cutensor.Operator.OP_IDENTITY, dtype=tensor_qualifiers_dtype)

    try:
        qualifiers = np.asarray(qualifiers, dtype=tensor_qualifiers_dtype)
    except Exception as e:
        raise TypeError(f"Qualifiers must be array-like and convertible to {tensor_qualifiers_dtype}: {e}") from e

    if qualifiers.size != expected_size:
        raise ValueError(f"The qualifiers must be a numpy array of length {expected_size}, got {qualifiers.size}.")

    return qualifiers


def log_qualifiers(logger: Logger, qualifiers: np.ndarray, qualifier_names: Sequence[str]) -> None:
    """Log one ``name = OPERATOR`` entry per qualifier."""
    qualifiers_message = ", ".join(
        f"{name} = {_format_qualifier(qualifier)}" for name, qualifier in zip(qualifier_names, qualifiers, strict=True)
    )
    logger.info("The contraction qualifiers are: %s", qualifiers_message)


class Handle:
    """
    A managed wrapper for a cuTensor library handle (``cutensorHandle_t``).

    When ``handle_ptr`` is not provided, a new handle is created on the given device and a
    ``weakref.finalize`` callback destroys it when this object is garbage collected. When
    ``handle_ptr`` is provided, the handle is treated as user-owned and users are
    responsible for its lifetime (destroying it).

    Args:
        device_id: The device ordinal that owns the handle.
        handle_ptr: An existing cuTensor handle to wrap. If ``None``, a new handle is
            created and owned by this wrapper.
        logger: Optional logger used to report handle creation/reuse.
    """

    __slots__ = ("_handle", "_finalizer", "__weakref__", "_device_id")

    _handle: int
    _finalizer: weakref.finalize | None
    _device_id: int

    def __init__(self, device_id: int, handle_ptr: int | None = None, logger: Logger | None = None):
        self._device_id = device_id

        if handle_ptr is None:
            with utils.device_ctx(device_id):
                self._handle = cutensor.create()
            self._finalizer = weakref.finalize(self, cutensor.destroy, self._handle)
            if logger is not None and logger.isEnabledFor(logging.INFO):
                logger.info("The library handle has been created: %s.", self._handle)
        else:
            self._handle = handle_ptr
            self._finalizer = None
            if logger is not None and logger.isEnabledFor(logging.INFO):
                logger.info("The library handle has been set to the specified value: %s.", self._handle)

    @property
    def ptr(self) -> int:
        return self._handle

    @property
    def device_id(self) -> int:
        return self._device_id


class TensorDescriptor:
    """
    A managed wrapper for cuTensor tensor descriptors with automatic resource cleanup.

    This class wraps a cuTensor tensor descriptor (``cutensorTensorDescriptor_t``) and
    automatically manages its lifetime. The underlying C descriptor is created on
    initialization, and a ``weakref.finalize`` callback destroys it when this object is
    garbage collected.

    Args:
        handle: The cuTensor library handle.
        extents: The extents (shape) of each mode of the tensor.
        dtype: The data type of the tensor as a string.
        strides: The stride for each mode of the tensor, in elements of the base type.
            Must have the same length as ``extents``. Defaults to C-order strides.
        alignment: The alignment requirement in bytes for the base pointer that will
            be used with this descriptor. Defaults to 256.
        is_lazily_conjugated: Whether the tensor is lazily conjugated (PyTorch).
            cuTENSOR does not see this flag; it is recorded only to check compatible
            operands.

    """

    __slots__ = (
        "_extents",
        "_strides",
        "_dtype",
        "_alignment",
        "_is_lazily_conjugated",
        "_tensor_desc",
        "_finalizer",
        "__weakref__",
    )

    def __init__(
        self,
        handle: Handle,
        extents: Sequence[int],
        dtype: str,
        strides: Sequence[int] | None = None,
        alignment: int = DEFAULT_ALIGNMENT_REQUIREMENT,
        is_lazily_conjugated: bool = False,
    ):
        if strides is None:
            strides = compute_strides(extents, "C")
        self._extents = tuple(extents)
        self._strides = tuple(strides)
        self._dtype = dtype
        self._alignment = alignment
        self._is_lazily_conjugated = is_lazily_conjugated
        num_modes = len(extents)
        if num_modes != len(strides):
            raise ValueError(
                f"The number of extents and strides must be the same, but got "
                f"len(extents)={num_modes} and len(strides)={len(strides)}"
            )
        self._tensor_desc = cutensor.create_tensor_descriptor(
            handle.ptr, num_modes, extents, strides, NAME_TO_DATA_TYPE[dtype], alignment
        )
        self._finalizer = weakref.finalize(self, cutensor.destroy_tensor_descriptor, self._tensor_desc)

    @property
    def ptr(self) -> int:
        return self._tensor_desc

    @property
    def shape(self) -> Sequence[int]:
        return self._extents

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def alignment(self) -> int:
        return self._alignment

    @property
    def strides(self) -> Sequence[int]:
        return self._strides

    @property
    def is_lazily_conjugated(self) -> bool:
        return self._is_lazily_conjugated

    def check_compatible(
        self,
        tensor: TensorHolder,
        *,
        operand_name: str,
        check_strides: bool = True,
        check_data_ptr: bool = True,
        check_conjugate: bool = True,
    ) -> None:
        error_pattern = (
            f"The operand {operand_name} must have the same {{attr}} "
            f"as the one specified during the initialization of the contraction object."
        )

        if self.shape != tensor.shape:
            raise ValueError(error_pattern.format(attr="shape"))

        if self.dtype != tensor.dtype:
            raise ValueError(error_pattern.format(attr="dtype"))

        if check_strides and tuple(self.strides) != tuple(tensor.strides):
            raise ValueError(error_pattern.format(attr="strides"))

        if check_conjugate and self.is_lazily_conjugated != tensor.is_conjugate:
            raise ValueError(error_pattern.format(attr="conjugate flag"))

        if check_data_ptr and compute_pointer_alignment(tensor.data_ptr) % self.alignment:
            raise ValueError(
                f"The pointer alignment of the operand {operand_name} must be the same or a multiple of the corresponding "
                f"pointer alignment specified during the initialization of the contraction object."
            )

    @classmethod
    def from_tensor_holder(cls, handle: Handle, tensor: TensorHolder) -> "TensorDescriptor":
        """
        Create a TensorDescriptor from a TensorHolder.

        Args:
            handle: The cuTensor library handle.
            tensor: The TensorHolder to create the descriptor from.

        Returns:
            A TensorDescriptor with properties derived from the TensorHolder.
        """
        return cls(
            handle=handle,
            extents=tensor.shape,
            strides=tensor.strides,
            dtype=tensor.dtype,
            alignment=compute_pointer_alignment(tensor.data_ptr),
            is_lazily_conjugated=tensor.is_conjugate,
        )


class ContractionDescriptor:
    """
    Base wrapper for a cuTensor contraction operation descriptor
    (``cutensorOperationDescriptor_t``).

    Wraps the operation descriptor together with its operand :class:`TensorDescriptor`
    objects and destroys the underlying C descriptor via a ``weakref.finalize`` callback
    when garbage collected. Subclasses build the concrete binary/ternary operation.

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
    _scalar_type: CudaDataType | None
    _tensor_descs: dict[str, TensorDescriptor]

    def __init__(self, handle: Handle, contraction_desc: int, tensor_descs: dict[str, TensorDescriptor]):
        self._handle = handle
        self._contraction_desc = contraction_desc
        self._tensor_descs = tensor_descs
        self._scalar_type = None
        self._finalizer = weakref.finalize(self, cutensor.destroy_operation_descriptor, self._contraction_desc)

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

    def check_compatible(
        self,
        op_name: str,
        tensor: TensorHolder,
        *,
        check_strides: bool = True,
        check_data_ptr: bool = True,
        check_conjugate: bool = True,
    ) -> None:
        """Validate ``tensor`` against the named operand's descriptor."""
        self._tensor_descs[op_name].check_compatible(
            tensor,
            operand_name=op_name,
            check_strides=check_strides,
            check_data_ptr=check_data_ptr,
            check_conjugate=check_conjugate,
        )

    @property
    def scalar_type(self) -> CudaDataType:
        if self._scalar_type is not None:
            return self._scalar_type

        scalar_dtype = cutensor.get_operation_descriptor_attribute_dtype(cutensor.OperationDescriptorAttribute.SCALAR_TYPE)
        scalar_dtype_buffer = np.empty(1, dtype=scalar_dtype)
        cutensor.operation_descriptor_get_attribute(
            self.handle.ptr,
            self.ptr,
            cutensor.OperationDescriptorAttribute.SCALAR_TYPE,
            get_numpy_ndarray_ptr(scalar_dtype_buffer),
            scalar_dtype_buffer.itemsize,
        )
        self._scalar_type = CudaDataType(scalar_dtype_buffer.item())
        return self._scalar_type

    def estimate_workspace_size(
        self,
        *,
        plan_pref: int = 0,
        workspace_pref: int = cutensor.WorksizePreference.WORKSPACE_DEFAULT,
    ) -> int:
        return cutensor.estimate_workspace_size(self._handle.ptr, self.ptr, plan_pref, workspace_pref)


class BinaryContractionDescriptor(ContractionDescriptor):
    """
    Operation descriptor for a binary contraction ``d = a * b + c``
    (``cutensorCreateContraction``).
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

        contraction_desc = cutensor.create_contraction(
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
        super().__init__(handle, contraction_desc, self._tensor_descs)
        if logger.isEnabledFor(logging.INFO):
            self._log_qualifiers(logger, qualifiers, ("a", "b", "c"))


class TernaryContractionDescriptor(ContractionDescriptor):
    """
    Operation descriptor for a ternary contraction ``e = a * b * c + d``
    (``cutensorCreateContractionTrinary``).
    """

    __slots__ = ()
    _qualifier_count = 4
    _multiplicand_names = ("a", "b", "c")
    # Ternary contraction requires identical operand dtypes (no mixed combos).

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
        desc_e: TensorDescriptor,
        mode_e: Sequence[int],
        compute_type: int | None,
        logger: Logger,
        qualifiers: np.ndarray | None = None,
    ):
        qualifiers = self._check_qualifiers(qualifiers)
        self._tensor_descs = {"a": desc_a, "b": desc_b, "c": desc_c, "d": desc_d, "out": desc_e}
        compute_type = self._get_compute_type(compute_type, logger)

        contraction_desc = cutensor.create_contraction_trinary(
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
            qualifiers[3],
            desc_e.ptr,
            mode_e,
            compute_type,
        )
        super().__init__(handle, contraction_desc, self._tensor_descs)
        if logger.isEnabledFor(logging.INFO):
            self._log_qualifiers(logger, qualifiers, ("a", "b", "c", "d"))


class ContractionPlan:
    """
    Base wrapper for a cuTensor contraction plan (``cutensorPlan_t``).

    Creates an execution plan from a :class:`ContractionDescriptor` and destroys it via a
    ``weakref.finalize`` callback when garbage collected. Subclasses expose the concrete
    binary/ternary :meth:`execute` entry point.
    """

    __slots__ = (
        "_handle",
        "_contraction_desc",
        "_plan_preference",
        "_plan",
        "_finalizer",
        "_required_workspace_size",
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
    _required_workspace_size: np.ndarray
    _alpha: np.ndarray
    _beta: np.ndarray
    _alpha_ptr: int
    _beta_ptr: int

    def __init__(
        self,
        handle: Handle,
        contraction_desc: ContractionDescriptor,
        plan_preference: ContractionPlanPreference,
        workspace_size_limit: int,
    ):
        self._handle = handle
        self._contraction_desc = contraction_desc
        self._plan_preference = plan_preference
        self._plan = cutensor.create_plan(
            handle.ptr,
            contraction_desc.ptr,
            plan_preference._plan_preference_ptr,
            workspace_size_limit,
        )
        self._finalizer = weakref.finalize(self, cutensor.destroy_plan, self._plan)
        self._required_workspace_size = np.empty(
            1, dtype=cutensor.get_plan_attribute_dtype(cutensor.PlanAttribute.REQUIRED_WORKSPACE)
        )

        # Scratch for the scale factors, overwritten by every execute(). The cached
        # addresses keep the pointer lookup out of the launch path. The arrays are never
        # rebound, so the addresses stay valid.
        scalar_dtype = DATA_TYPE_TO_NAME[contraction_desc.scalar_type]
        self._alpha = np.empty(1, dtype=scalar_dtype)
        self._beta = np.empty(1, dtype=scalar_dtype)
        self._alpha_ptr = get_numpy_ndarray_ptr(self._alpha)
        self._beta_ptr = get_numpy_ndarray_ptr(self._beta)

    @property
    def ptr(self) -> int:
        return self._plan

    @property
    def handle(self) -> Handle:
        return self._handle

    @property
    def required_workspace_size(self) -> int:
        cutensor.plan_get_attribute(
            self._handle.ptr,
            self._plan,
            cutensor.PlanAttribute.REQUIRED_WORKSPACE,
            get_numpy_ndarray_ptr(self._required_workspace_size),
            self._required_workspace_size.itemsize,
        )
        return self._required_workspace_size.item()


class BinaryContractionPlan(ContractionPlan):
    """
    Execution plan for a binary contraction ``d = a * b + c``
    (executed via ``cutensorContract``).
    """

    __slots__ = ()

    def execute(
        self,
        alpha: float | complex,
        beta: float | complex,
        a: TensorHolder,
        b: TensorHolder,
        c: TensorHolder,
        d: TensorHolder,
        workspace: Workspace,
        stream: StreamHolder,
    ):
        self._alpha[0] = alpha
        self._beta[0] = beta
        cutensor.contract(
            self.handle.ptr,
            self.ptr,
            self._alpha_ptr,
            a.data_ptr,
            b.data_ptr,
            self._beta_ptr,
            c.data_ptr,
            d.data_ptr,
            workspace.raw_ptr,
            workspace.size,
            stream.ptr,
        )


class TernaryContractionPlan(ContractionPlan):
    """
    Execution plan for a ternary contraction ``e = a * b * c + d``
    (executed via ``cutensorContractTrinary``).
    """

    __slots__ = ()

    def execute(
        self,
        alpha: float | complex,
        beta: float | complex,
        a: TensorHolder,
        b: TensorHolder,
        c: TensorHolder,
        d: TensorHolder,
        e: TensorHolder,
        workspace: Workspace,
        stream: StreamHolder,
    ):
        self._alpha[0] = alpha
        self._beta[0] = beta
        cutensor.contract_trinary(
            self.handle.ptr,
            self.ptr,
            self._alpha_ptr,
            a.data_ptr,
            b.data_ptr,
            c.data_ptr,
            self._beta_ptr,
            d.data_ptr,
            e.data_ptr,
            workspace.raw_ptr,
            workspace.size,
            stream.ptr,
        )
