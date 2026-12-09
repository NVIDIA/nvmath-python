# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, cast

if TYPE_CHECKING:
    from ..internal.package_ifc import StreamHolder
    from ..internal.tensor_ifc import TensorHolder

from .. import memory
from .._internal._strides_helpers import compute_strides
from .._internal.cuda_scopes import ThreadLocalCudaScopes
from .._internal.layout import is_contiguous_and_dense
from .._internal.stream.resolution import StatefulCudaStreamResolver, create_stream_resolver_for_stateful_api
from .._internal.utils import check_no_lazy_conjugation
from .._internal.workspace import Workspace
from ..bindings import cutensor
from ..internal import tensor_wrapper, utils
from ._configuration import ContractionOptions, ExecutionCUDA
from ._internal import cutensor_utils, einsum_parser
from ._internal.cutensor_config_ifc import ContractionPlanPreference
from ._internal.typemaps import (
    BINARY_MIXED_DTYPE_COMBOS,
    resolve_result_data_type,
)
from ._internal.wrappers import (
    BinaryContractionDescriptor,
    BinaryContractionPlan,
    ContractionDescriptor,
    ContractionPlan,
    Handle,
    TensorDescriptor,
    TernaryContractionDescriptor,
    TernaryContractionPlan,
    check_qualifiers,
    tensor_qualifiers_dtype,
)

__all__ = [
    "BinaryContraction",
    "TernaryContraction",
    "ContractionPlanPreference",
    "ComputeDesc",
    "binary_contraction",
    "ternary_contraction",
    "Operator",
    "tensor_qualifiers_dtype",
]


Operator = cutensor.Operator

ComputeDesc = cutensor.ComputeDesc

SHARED_CONTRACTION_DOCUMENTATION = utils.COMMON_SHARED_DOC_MAP.copy()
SHARED_CONTRACTION_DOCUMENTATION.update(
    {
        "expr": """\
The einsum expression to perform the contraction.
""".replace("\n", " "),
        #
        "a": """\
A tensor representing the first operand to the tensor contraction. The currently supported types
are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "b": """\
A tensor representing the second operand to the tensor contraction. The currently supported types
are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "c": """\
A tensor representing the third operand to the tensor contraction. The currently supported types
are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "addend": """\
(Optional) A tensor representing the operand to add to the tensor contraction result (fused operation in cuTensor).
The currently supported types are :class:`numpy.ndarray`, :class:`cupy.ndarray`,
and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "alpha": """\
The scale factor for the tensor contraction term as a real or complex number. The default is
:math:`1.0`.""".replace("\n", " "),
        #
        "beta": """\
The scale factor for the tensor addition term as a real or complex number. A value for `beta` must be provided if
the operand to be added is specified.""".replace("\n", " "),
        #
        "qualifiers": """\
If desired, specify the operators as a :class:`numpy.ndarray` of dtype :class:`~nvmath.tensor.tensor_qualifiers_dtype`
with the same length as the number of operands in the contraction expression plus one (for the operand to be added).
All elements must be valid :class:`~nvmath.tensor.Operator` objects. See
:ref:`matrix-tensor-qualifiers` for the motivation behind qualifiers.""".replace("\n", " "),
        #
        "options": """\
Specify options for the tensor contraction as a :class:`~nvmath.tensor.ContractionOptions` object. Alternatively,
a `dict` containing the parameters for the ``ContractionOptions`` constructor can also be provided. If not specified, the
value will be set to the default-constructed ``ContractionOptions`` object.""".replace("\n", " "),
        #
        "execution": """\
Specify execution space options for the tensor contraction as a :class:`ExecutionCUDA` object or a string 'cuda'.
Alternatively, a `dict` containing 'name' key set to 'cuda' and the additional parameters for the ``ExecutionCUDA``
constructor can also be provided. If not provided, the execution space will be selected to match operand's storage if
the operands are on the GPU. If the operands are on the CPU and execution space is not provided, the execution space
will be a default-constructed :class:`ExecutionCUDA` object with device_id = 0.""".replace("\n", " "),
        #
        "out": """\
(Optional) The output tensor to store the result of the contraction. Must be a :class:`numpy.ndarray`, \
:class:`cupy.ndarray`, or :class:`torch.Tensor` object and must be on the same device as the input operands. \
If not specified, the result will be returned on the same device as the input operands.

            .. experimental:: parameter

""".strip(),
        #
        "result": """\
The result of the specified contraction, which remains on the same device and belong to the
same package as the input operands. """.replace("\n", " "),
        #
        "dtype_compute_support": """\
.. note::

        The supported combinations of operand data types and compute type (set via
        :class:`~nvmath.tensor.ContractionOptions`) are determined by cuTENSOR. Refer to
        the cuTENSOR documentation for the support matrix:

        * `Binary contraction <https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcreatecontraction>`_
        * `Ternary contraction <https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcreatecontractiontrinary>`_
""".rstrip(),
        #
        "reset_operands_semantics": """\
Semantics:
            - Only the operands explicitly passed are updated. At least one operand
              is required (all of them after :meth:`release_operands`), otherwise
              a :class:`ValueError` is raised.

            - This method validates each new operand against its corresponding one
              set during the object's initialization.
              An operand is compatible if all of the following requirements are met:

              - The shapes and datatypes match those of the old one.
              - The package (e.g., cupy, torch, numpy) matches that of the old one.
              - The memory space (CPU or GPU) matches that of the old one.
              - The device matches that of the old one, if the operand is on GPU.
              - The strides match those of the old one, and the pointer alignment is
                the same or a multiple of the old one, if the memory space of the
                operand matches the execution space. Otherwise, there is no
                restriction on the strides or alignment.

            - If the execution space matches the memory space of the operand:
              operand's reference is updated with no data copying.

            - If the execution space does not match the memory space of the operand:
              data is copied between different memory spaces.

            - Only operands that were explicitly passed in the constructor can be
              reset.
""",
        #
        "reset_operands_unchecked": utils._reset_operand_unchecked_docstring(
            True, version_added="0.9.0", validation_examples="package match, data type match, pointer alignment match"
        ),
    }
)


class InvalidContractionState(Exception):
    pass


@utils.docstring_decorator(SHARED_CONTRACTION_DOCUMENTATION, skip_missing=False)
class _ElementaryContraction:
    """
    Pairwise contraction:
        out = a @ b + c
    Ternary contraction:
        out = a @ b @ c + d
    """

    _num_inputs: ClassVar[int]
    _operation_name: ClassVar[str]
    _input_operands_names: ClassVar[tuple[str, ...]]
    _addend_name: ClassVar[str]
    _plan_class: ClassVar[type[ContractionPlan]]
    # Whether this arity supports the "optimized" result layout (binary-only in cuTENSOR).
    _supports_optimized_layout: ClassVar[bool]
    # Mixed multiplicand dtype combinations supported by this arity, keyed by the ordered
    # tuple of multiplicand dtypes and mapping to the promoted result dtype. Empty by
    # default (identical dtypes only); binary contraction overrides this.
    _supported_mixed_dtype_combos: ClassVar[dict[tuple[str, ...], str]] = {}

    def _resolve_result_data_type(self, operands: Sequence[TensorHolder]) -> str:
        """Resolve the promoted result data type from the multiplicand operands."""
        dtype_names = [operands[i].dtype for i in range(self._num_inputs)]
        return resolve_result_data_type(dtype_names, self._supported_mixed_dtype_combos)

    @staticmethod
    def _build_contraction_descriptor(
        *,
        handle: Handle,
        tensor_descs: dict[str, TensorDescriptor],
        input_modes: Sequence[Sequence[int]],
        output_modes: Sequence[int],
        compute_type: int | None,
        qualifiers,
        logger: logging.Logger,
    ) -> ContractionDescriptor:
        """Build the cuTENSOR contraction descriptor for this arity."""
        raise NotImplementedError

    @staticmethod
    def _execute_contraction(
        plan: ContractionPlan,
        alpha: float | complex,
        beta: float | complex,
        a: TensorHolder,
        b: TensorHolder,
        c: TensorHolder | None,
        d: TensorHolder | None,
        out: TensorHolder,
        workspace: Workspace,
        stream_holder: StreamHolder,
    ) -> None:
        """Run the planned contraction for this arity (a missing addend reuses ``out``)."""
        raise NotImplementedError

    def _check_lazy_conjugation(self, op: TensorHolder, op_name: str) -> None:
        """
        cuTENSOR can fuse the PyTorch lazy conjugation of the inputs (with the qualifiers),
        but not that of the addend or out.
        """
        if op_name not in self._input_operands_names:
            check_no_lazy_conjugation(op, name=f"operand {op_name}")

    def __init__(
        self,
        expr,
        a,
        b,
        *,
        c=None,
        d=None,
        out=None,
        qualifiers=None,
        options: ContractionOptions | dict[str, Any] | None = None,
        execution: ExecutionCUDA | str | dict[str, Any] | None = None,
        stream: utils.AnyStream | int | None = None,
    ):
        """Binary & Ternary Contraction"""

        # Initialize valid_state to True here because this flag is currently only
        # used to check if the object has been free'd or not.
        # As far as freeing the object is concerned, upon initialization,
        # the object is already valid.
        self.valid_state = True

        # Track whether the user has called release_operands().
        self._operands_released = False

        # ========================================================================
        # Validate preconditions right away, if it fails, no state changes will be made
        # ========================================================================
        inputs, output = self._validate_contraction_preconditions(expr, a, b, c, d)

        # ========================================================================
        # Process options (needed for logging and configuration)
        # ========================================================================
        checked_options: ContractionOptions = utils.check_or_create_options(  # type: ignore[assignment]
            ContractionOptions, options, "elementary contraction options"
        )
        self.logger = checked_options.logger if checked_options.logger is not None else logging.getLogger()
        log_info = self.logger.isEnabledFor(logging.INFO)
        log_debug = self.logger.isEnabledFor(logging.DEBUG)

        # ========================================================================
        # Wrap and validate operands (a, b, and c, d if needed)
        # ========================================================================
        self.a: TensorHolder
        self.b: TensorHolder
        self.c: TensorHolder | None = None
        self.d: TensorHolder | None = None
        operand_values = {"a": a, "b": b, "c": c, "d": d}
        self.addend_provided = operand_values[self._addend_name] is not None
        operand_names = list(self._input_operands_names)
        if self.addend_provided:
            operand_names.append(self._addend_name)
        operands = [operand_values[op_name] for op_name in operand_names]
        wrapped_operands = tensor_wrapper.wrap_operands(operands)
        for op_name, op in zip(operand_names, wrapped_operands, strict=True):
            self._check_lazy_conjugation(op, op_name)
            setattr(self, op_name, op)
        if out is not None:
            out = tensor_wrapper.wrap_operand(out)
            self._check_lazy_conjugation(out, "out")

        # Record metadata for input operands
        self.input_package = utils.get_operands_package(wrapped_operands)
        self.input_memory_space = wrapped_operands[0].device
        self.input_device_id = utils.get_operands_device_id(wrapped_operands)

        self.result_data_type = self._resolve_result_data_type(wrapped_operands)

        # The addend (if provided) must match the promoted result data type.
        if self.addend_provided:
            addend_dtype = getattr(self, self._addend_name).dtype
            if addend_dtype != self.result_data_type:
                raise ValueError(
                    f"The operand {self._addend_name} must have data type {self.result_data_type} to match the "
                    f"result of the contraction, but got {addend_dtype}."
                )

        # Memory manager key for device allocations. numpy has no device allocator of its
        # own, so numpy operands allocate through the raw CUDA manager.
        if self.input_package == "numpy":
            self.memory_package = "cuda"
        else:
            self.memory_package = self.input_package

        # ========================================================================
        # Setup execution environment and device management
        # ========================================================================
        self.blocking = checked_options.blocking is True or self.input_device_id == "cpu"
        if self.blocking:
            self.call_prologue = "This call is blocking and will return only after the operation is complete."
        else:
            self.call_prologue = (
                "This call is non-blocking and will return immediately after the operation is launched on the device."
            )

        checked_execution: ExecutionCUDA = utils.check_or_create_one_of_options(
            (ExecutionCUDA,),
            execution,
            "execution options",
            default_name="cuda",
        )

        if self.input_device_id == "cpu":
            self.execution_device_id = checked_execution.device_id
        else:
            self.execution_device_id = self.input_device_id

        # As long as we restrict a stateful contraction object to be used only by its
        # creating thread (see Thread Safety section in the docstring),
        # we can cache `ThreadLocalCudaScopes(...).local` here once on the
        # constructing thread, so that it always resolves to the same
        # per-thread `_Scopes`.
        self._cuda_scopes = ThreadLocalCudaScopes(self.execution_device_id, self.blocking).local
        self._device_scope = self._cuda_scopes.device_scope

        with self._device_scope:
            # Contraction only supports ExecutionCUDA for now, so the factory always returns
            # a StatefulCudaStreamResolver, whose __call__ returns a StreamHolder rather
            # than the protocol's StreamHolder | None. Casting once here lets mypy treat
            # every resolver call as non-optional, so no call site needs a type: ignore
            # or a None check. Relax it if/when CPU execution is added.
            self._stream_resolver = cast(
                StatefulCudaStreamResolver,
                create_stream_resolver_for_stateful_api(
                    operand_package=self.input_package,
                    operand_device_id=self.input_device_id,
                    execution_space=checked_execution.name,
                    execution_device_id=self.execution_device_id,
                    logger=self.logger,
                ),
            )
            stream_holder = self._stream_resolver(stream)

            if self.input_device_id == "cpu":
                self.a = self.a.to(self.execution_device_id, stream_holder)
                self.b = self.b.to(self.execution_device_id, stream_holder)
                if self.c is not None:
                    self.c = self.c.to(self.execution_device_id, stream_holder)
                if self.d is not None:
                    self.d = self.d.to(self.execution_device_id, stream_holder)
                if log_debug:
                    self.logger.debug(
                        "The input tensors have been copied to the execution device: %s.", self.execution_device_id
                    )

            if log_info:
                self.logger.info(
                    "The input tensor's memory space is %s, and the execution space is device %s.",
                    self.input_memory_space,
                    self.execution_device_id,
                )

            # ========================================================================
            # Parse einsum modes and setup output tensor
            # ========================================================================
            self.input_modes, self.output_modes, _, size_dict = einsum_parser.parse_elementary_einsum(
                inputs, output, self.a, self.b, self.c
            )[:4]

            self.output_shape = tuple(size_dict[mode] for mode in self.output_modes)

            # self.out is the output tensor that will be used for the execution
            # self.out_return is the output tensor that will be returned by the execute
            # method
            self.output_provided = out is not None
            self.result_strides: Sequence[int] | None = None

            has_repeated_output_modes = len(self.output_modes) != len(set(self.output_modes))

            if self.output_provided:
                if out.name != self.input_package:
                    raise ValueError(f"The output operand out must be a {self.input_package} tensor")
                if out.device_id != self.input_device_id:
                    raise ValueError("The output operand out must be on the same device as the input operands.")
                if out.dtype != self.result_data_type:
                    raise ValueError(
                        f"The output operand out must have data type {self.result_data_type} to match the "
                        f"result of the contraction, but got {out.dtype}."
                    )
                self.out_return = out
                if out.device_id == self.execution_device_id:
                    self.out = out
                else:
                    self.out = out.to(self.execution_device_id, stream_holder)
                    if log_debug:
                        self.logger.debug("The output tensor is copied to the execution device: %s.", self.execution_device_id)

                if has_repeated_output_modes:
                    self.logger.warning(
                        "The output modes contain repeated modes, note that cuTENSOR will only "
                        "fill the relevant diagonal elements."
                    )
            else:
                self.out = self.out_return = None

                if has_repeated_output_modes:
                    raise ValueError("When repeated modes are specified in the output, the output must be specified.")

                # Determine the result layout to use
                addend = getattr(self, self._addend_name)
                addend_provided = addend is not None
                if checked_options.result_layout == "auto":
                    if addend_provided:
                        # Follow the addend layout to satisfy cuTENSOR stride requirements.
                        result_layout = "natural"
                    elif self._supports_optimized_layout:
                        result_layout = "optimized"
                    else:
                        # Optimized layout is binary-only; other arities use row-major.
                        result_layout = "C"
                else:
                    result_layout = checked_options.result_layout
                    if result_layout == "optimized":
                        if not self._supports_optimized_layout:
                            raise ValueError("Optimized result layout is not supported for ternary contraction.")
                        elif addend_provided:
                            raise ValueError("Optimized result layout is not supported when an addend is specified.")

                # Compute the result strides based on the result layout
                if result_layout == "optimized":
                    self.result_strides = cutensor_utils.get_optimized_strides(
                        self.input_modes, self.output_modes, self.output_shape
                    )
                    if log_debug:
                        self.logger.debug("The optimized result strides are: %s", self.result_strides)
                elif result_layout in {"C", "F"}:
                    self.result_strides = compute_strides(self.output_shape, result_layout)
                elif result_layout == "natural":
                    self.result_strides = addend.strides
                    if not is_contiguous_and_dense(self.output_shape, self.result_strides):
                        raise ValueError(
                            "When output is not specified and an addend is provided, the addend must be contiguous in memory."
                        )
                else:
                    raise AssertionError("Internal Error: Invalid result layout.")

            # ========================================================================
            # Handle PyTorch lazy conjugation of the inputs
            # ========================================================================
            # It is fused with the qualifiers. (The copies of CPU inputs resolve it, so the
            # mirrors have no lazy flag.)
            if any(getattr(self, name).is_conjugate for name in self._input_operands_names):
                # Copy, so that the user's qualifiers are not modified.
                qualifiers = check_qualifiers(qualifiers, self._num_inputs + 1).copy()
                for index, op_name in enumerate(self._input_operands_names):
                    if not getattr(self, op_name).is_conjugate:
                        continue
                    if qualifiers[index] == Operator.OP_IDENTITY:
                        qualifiers[index] = Operator.OP_CONJ
                    elif qualifiers[index] == Operator.OP_CONJ:
                        qualifiers[index] = Operator.OP_IDENTITY
                    else:
                        raise ValueError(
                            f"PyTorch lazy conjugation of operand {op_name} is only supported with the "
                            "OP_IDENTITY or OP_CONJ qualifier."
                        )

            # ========================================================================
            # Setup memory management
            # ========================================================================
            allocator = (
                checked_options.allocator
                if checked_options.allocator is not None
                else memory._MEMORY_MANAGER[self.memory_package](self.execution_device_id, self.logger)
            )
            self.memory_limit = utils.get_memory_limit_from_device_id(checked_options.memory_limit, self.execution_device_id)

            # ========================================================================
            # Create cuTensor handle and problem descriptors
            # ========================================================================
            # Handle wraps the cuTensor library handle and manages its lifetime: a
            # user-provided handle is never destroyed, otherwise a new handle is
            # created and destroyed via the wrapper's finalizer.
            self.handle = Handle(self.execution_device_id, checked_options.handle, logger=self.logger)

            # Build tensor descriptors for the operands
            tensor_descs = {
                name: TensorDescriptor.from_tensor_holder(self.handle, getattr(self, name))
                for name in self._input_operands_names
            }

            # The output descriptor comes from the user's tensor or the result metadata.
            if self.out is not None:
                tensor_descs["out"] = TensorDescriptor.from_tensor_holder(self.handle, self.out)
            else:
                # NOTE: Even when result_strides are not C order, the output pointer
                # alignment (the first element's address) from cupy/torch/ndbuffer default
                # allocators is still always at least 256-byte aligned.
                tensor_descs["out"] = TensorDescriptor(
                    self.handle, self.output_shape, self.result_data_type, strides=self.result_strides
                )

            # The addend gets its own descriptor only when provided.
            addend = getattr(self, self._addend_name)
            if addend is not None:
                tensor_descs[self._addend_name] = TensorDescriptor.from_tensor_holder(self.handle, addend)

            for op_name, tensor_desc in tensor_descs.items():
                if log_debug:
                    self.logger.debug(
                        "The tensor descriptor for operand %s with shape %s, strides %s, dtype %s, "
                        "and pointer alignment %s has been created.",
                        op_name,
                        tensor_desc.shape,
                        tensor_desc.strides,
                        tensor_desc.dtype,
                        tensor_desc.alignment,
                    )

            # If no addend was provided, reuse the output descriptor for it.
            if addend is None:
                tensor_descs[self._addend_name] = tensor_descs["out"]

            self.contraction_desc = self._build_contraction_descriptor(
                handle=self.handle,
                tensor_descs=tensor_descs,
                input_modes=self.input_modes,
                output_modes=self.output_modes,
                compute_type=checked_options.compute_type,
                qualifiers=qualifiers,
                logger=self.logger,
            )

            # ========================================================================
            # Initialize planning/workspace state
            # ========================================================================
            self.contraction_planned = False
            self._plan_preference = ContractionPlanPreference(self)

            # Workspace lifecycle is managed by `Workspace` (allocate-on-demand,
            # reuse, exception cleanup, stream-ordered free).
            self.workspace = Workspace(
                allocator,
                self.logger,
                label="contraction workspace",
                device_id=self.execution_device_id,
            )
            self.last_compute_event = None
            self.contraction_plan: ContractionPlan | None = None

            if log_info:
                self.logger.info("The %s object has been created.", self.__class__.__name__)

    @classmethod
    def _validate_contraction_preconditions(cls, expr, a, b, c, d):
        """
        Validate preconditions for _ElementaryContraction initialization.

        This method checks all preconditions that can be validated before
        wrapping operands or allocating resources. It raises exceptions for
        invalid inputs.

        Args:
            expr: Einstein expression string
            a: First input operand
            b: Second input operand
            c: Optional third operand (for binary) or offset (for ternary)
            d: Optional offset operand (for ternary only)
        Returns:
            tuple: (inputs, output) from parsed expression
        """
        # Check here for a valid expr because it is a precondition for the constructor
        # of the base class where it is used to extract the number of operands.
        if not isinstance(expr, str):
            raise ValueError(
                f"{cls._operation_name.capitalize()} requires the expression to be a string, but got a {type(expr)} object."
            )

        # Parse expression to determine number of inputs (validates expression format)
        inputs, output = einsum_parser.parse_einsum_str(expr)
        parsed_num_inputs = len(inputs)
        if parsed_num_inputs != cls._num_inputs:
            raise ValueError(
                f"{cls.__name__} expected {cls._num_inputs} input operands, but expression '{expr}' has {parsed_num_inputs}."
            )

        # Validate c/d operand consistency with expression type
        if cls._num_inputs == 2:
            if d is not None:
                raise ValueError(f"Binary contraction '{expr}' (2 inputs) cannot have a 'd' operand. ")
        elif c is None:
            raise ValueError(f"Ternary contraction '{expr}' (3 inputs) requires 'c' operand (third multiplicand). ")

        return inputs, output

    def _check_valid_contraction(self, *args, **kwargs):
        """
        Check if the ElementaryContraction object is alive and well.
        """
        if not self.valid_state:
            raise InvalidContractionState("The contraction object cannot be used after resources are free'd")

    def _check_valid_operands(self, *args, **kwargs):
        """
        Check if the operands are available for the operation.
        """
        what = kwargs["what"]
        if self._operands_released:
            raise RuntimeError(
                f"{what} cannot be performed after the operands have been released. "
                f"Use reset_operands() to provide new operands before performing the {what.lower()}."
            )

    def _free_plan_resources(self, exception: Exception | None = None) -> bool:
        """
        Free resources allocated in planning.
        """
        self.contraction_plan = None
        self.contraction_planned = False
        return True

    def _check_planned(self, *args, **kwargs):
        what = kwargs["what"]
        if not self.contraction_planned:
            raise RuntimeError(f"{what} cannot be performed before plan() has been called.")

    @property
    @utils.precondition(_check_valid_contraction)
    def plan_preference(self):
        """
        An accessor to configure or query the contraction planning phase
        attributes.

        Returns:
            A :class:`ContractionPlanPreference` object, whose attributes can be set (or
            queried) to configure the planning phase.

        .. seealso::
            :class:`ContractionPlanPreference`, :meth:`plan`.
        """
        return self._plan_preference

    def _unchecked_reset_impl_assuming_device_scope(
        self,
        *,
        a=None,
        b=None,
        c=None,
        d=None,
        out=None,
        stream: utils.AnyStream | int | None = None,
        cpu_operands_wrapped: bool = False,
    ):
        if self.input_device_id != "cpu":
            # Release keeps the GPU wrappers alive, so swap the raw tensors directly.
            if a is not None:
                self.a.tensor = a
            if b is not None:
                self.b.tensor = b
            if c is not None:
                assert self.c is not None
                self.c.tensor = c
            if d is not None:
                assert self.d is not None
                self.d.tensor = d
            if out is not None:
                assert self.out is not None
                self.out.tensor = out
                self.out_return.tensor = out
            self._operands_released = False
            return

        stream_holder = self._stream_resolver(stream)
        for op_name, op in zip(("a", "b", "c", "d", "out"), (a, b, c, d, out), strict=True):
            if op is None:
                continue
            if not cpu_operands_wrapped:
                op = tensor_wrapper.wrap_operand(op)

            mirror = getattr(self, op_name)
            if mirror.tensor is None:
                # Recreate released mirrors with the layout recorded by the descriptor.
                desc = self.contraction_desc.get_tensor_descriptor(op_name)
                mirror = type(mirror).empty(
                    desc.shape,
                    self.execution_device_id,
                    dtype=desc.dtype,
                    strides=desc.strides,
                    stream_holder=stream_holder,
                )
            # `out` is copied like the inputs. With repeated output modes,
            # cuTENSOR writes only the diagonal. execute() copies the whole mirror back,
            # so the untouched elements must come from the replacement out.
            mirror.copy_(op, stream_holder=stream_holder)
            setattr(self, op_name, mirror)
            if op_name == "out":
                self.out_return = op

        self._operands_released = False

    @utils.precondition(_check_valid_contraction)
    def reset_operands(self, *, a=None, b=None, c=None, d=None, out=None, stream: utils.AnyStream | int | None = None):
        if self._num_inputs == 2 and d is not None:
            raise RuntimeError("Internal Error: For pairwise contractions, d can not be set.")

        # if the operands have been released, all operands must be provided
        if self._operands_released:
            addend = c if self._addend_name == "c" else d
            all_provided = (
                a is not None
                and b is not None
                and (c is not None or self._num_inputs == 2)
                and (addend is not None or not self.addend_provided)
                and (out is not None or not self.output_provided)
            )
            if not all_provided:
                raise ValueError("After release_operands(), all operands must be provided.")
        elif all(arg is None for arg in (a, b, c, d, out)):
            # All arguments are None: there is nothing to update, so reject the call.
            raise ValueError("reset_operands() requires at least one operand to be provided.")

        with self._device_scope:
            replacements = {}
            cpu_operands = self.input_device_id == "cpu"
            for op_name, op in zip(("a", "b", "c", "d", "out"), (a, b, c, d, out), strict=True):
                # if op is None, we keep the original value of the operand,
                # so skip the rest of the logic for this operand
                if op is None:
                    continue

                if op_name == self._addend_name and not self.addend_provided:
                    raise ValueError(
                        f"operand {op_name} was not specified during the initialization "
                        f"of the contraction object and therefore can not be reset "
                        f"to a concrete tensor."
                    )
                if op_name == "out" and not self.output_provided:
                    raise ValueError(
                        f"operand {op_name} was not specified during the initialization "
                        f"of the contraction object and therefore can not be reset "
                        f"to a concrete tensor."
                    )
                op = tensor_wrapper.wrap_operand(op)
                self._check_lazy_conjugation(op, op_name)
                if op.name != self.input_package:
                    raise ValueError(f"The operand {op_name} must be a {self.input_package} tensor")
                if op.device_id != self.input_device_id:
                    raise ValueError(
                        f"The operand {op_name} must be on the same device "
                        f"as the operands provided during the initialization of the "
                        f"contraction object."
                    )

                # If the operand is in the same memory space as the execution space
                # (copy not needed), we need to check if the strides, pointer alignment and
                # conjugate flag are compatible with the original ones. If the operand is in
                # host memory, these checks can be skipped as we internally copy the operand
                # into a device mirror with the original device strides and alignment, and
                # the copy resolves the conjugation.
                execute_in_memspace = op.device_id == self.execution_device_id
                self.contraction_desc.check_compatible(
                    op_name,
                    op,
                    check_strides=execute_in_memspace,
                    check_data_ptr=execute_in_memspace,
                    check_conjugate=execute_in_memspace,
                )
                replacements[op_name] = op if cpu_operands else op.tensor

            self._unchecked_reset_impl_assuming_device_scope(stream=stream, cpu_operands_wrapped=cpu_operands, **replacements)
            if self.logger.isEnabledFor(logging.INFO):
                for op_name in replacements:
                    self.logger.info("operand %s has been reset to the new operand provided.", op_name)

    @utils.precondition(_check_valid_contraction)
    def _release_operands(self):
        if self._operands_released:
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("Operands have already been released; nothing to do.")
            return

        with self._device_scope:
            # We release the internal tensor references held by the wrappers
            # for the user-provided operands and/or their GPU mirrors.
            # The TensorHolder wrappers themselves are kept alive so that
            # reset_operands_unchecked can reuse them without re-wrapping.
            self.a.tensor = None
            self.b.tensor = None
            # c and d may be None depending on the number of input operands and
            # whether the addend was provided.
            if self.c is not None:
                self.c.tensor = None
            if self.d is not None:
                self.d.tensor = None
            if self.output_provided:
                # self.out_return always holds the user's tensor.
                # self.out holds the user's tensor when operand memory space
                # matches execution (same device; same object as self.out_return),
                # or an internal device mirror when they differ (inputs on CPU).
                # In both cases, release the inner tensor references.
                self.out_return.tensor = None
                self.out.tensor = None
            self._operands_released = True
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("User-provided operands have been released.")

    def _reset_operands_unchecked(
        self, *, a=None, b=None, c=None, d=None, out=None, stream: utils.AnyStream | int | None = None
    ):
        with self._device_scope:
            self._unchecked_reset_impl_assuming_device_scope(a=a, b=b, c=c, d=d, out=out, stream=stream)

    @utils.precondition(_check_valid_contraction)
    @utils.atomic(_free_plan_resources, method=True)
    def plan(self, *, stream: utils.AnyStream | int | None = None):
        """
        Plan the tensor contraction. The planning phase can be optionally configured through
        the property :attr:`plan_preference` (an object of type
        :class:`ContractionPlanPreference`).

        Args:
            stream: {stream}

        .. seealso::
            :attr:`plan_preference`, :class:`ContractionPlanPreference`.

        Note:
            If the :attr:`plan_preference` has been updated, a :meth:`plan` call is
            required to apply the changes.
        """
        with self._device_scope:
            log_info = self.logger.isEnabledFor(logging.INFO)

            # A new plan needs to be created at each plan() call
            if self.contraction_plan is not None:
                self.contraction_plan = None
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug("The previous plan has been destroyed.")

            if log_info:
                self.logger.info("= PLANNING PHASE =")

            stream_holder = self._stream_resolver(stream)

            # Planning is host-only, so no compute event is recorded. The launch scope
            # measures time only when blocking=True. Follow the INFO level to avoid a sync
            # when elapsed time would not be logged.
            scopes = self._cuda_scopes
            with (
                scopes.launch_scope(stream_holder, timing=log_info, blocking=log_info) as (_, elapsed),
            ):
                self.contraction_plan = self._plan_class(
                    self.handle,
                    self.contraction_desc,
                    self._plan_preference,
                    self.memory_limit,
                )

            if log_info and elapsed.data is not None:
                self.logger.info("The planning phase took %.3f ms to complete.", elapsed.data)

            required_workspace_size = self.contraction_plan.required_workspace_size
            self.workspace.set_size(required_workspace_size)
            if log_info:
                self.logger.info("The required workspace size for the contraction operation is %s.", required_workspace_size)
            self.contraction_planned = True

    @utils.precondition(_check_valid_contraction)
    @utils.precondition(_check_planned, "Execution")
    @utils.precondition(_check_valid_operands, "Execution")
    def execute(self, *, alpha=1.0, beta=None, release_workspace=False, stream: utils.AnyStream | int | None = None):
        """
        Execute a prepared tensor contraction.

        Args:
            alpha: {alpha}

            beta: {beta}

            release_workspace: {release_workspace}

            stream: {stream}

        Returns:
           {result}
        """
        addend = getattr(self, self._addend_name)
        if beta is None:
            if addend is not None:
                raise ValueError(f"beta must be set when {self._addend_name} is specified in a {self._operation_name}")
            beta = 0.0
        elif addend is None:
            raise ValueError(f"For {self._operation_name}, beta can only be set if {self._addend_name} is specified")

        with self._device_scope:
            log_info = self.logger.isEnabledFor(logging.INFO)
            scopes = self._cuda_scopes
            stream_holder = self._stream_resolver(stream)

            # The buffer to be used for cutensor execution
            # If out was provided during initialization, this would have been created
            # regardless of where it resided (CPU or GPU).
            # If out was not provided during initialization, we need to create a new buffer
            if self.out is None:
                assert not self.output_provided, (
                    "Internal Error: out cannot be None if the output was provided during initialization."
                )
                self.out = self.a.__class__.empty(
                    self.output_shape,
                    device_id=self.execution_device_id,
                    dtype=self.result_data_type,
                    stream_holder=stream_holder,
                    strides=self.result_strides,
                )
                alignment = cutensor_utils.compute_pointer_alignment(self.out.data_ptr)
                out_desc = self.contraction_desc.get_tensor_descriptor("out")
                if alignment % out_desc.alignment:
                    raise RuntimeError(
                        f"Output tensor pointer alignment is incompatible with the contraction plan: expected a multiple "
                        f"of {out_desc.alignment} bytes, but detected {alignment} bytes at execution time. "
                        f"This can happen if the default allocator for {self.memory_package} was changed to one that "
                        f"does not provide the alignment assumed by the contraction plan."
                    )

                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(
                        "The output tensor of type %s with shape %s has been created.",
                        type(self.out.tensor),
                        self.out.shape,
                    )

            if log_info:
                self.logger.info("= EXECUTION PHASE =")
                self.logger.info("Starting tensor contraction calculation...")
                self.logger.info("%s", self.call_prologue)
                self.logger.info("The specified stream for execute() is %s.", stream_holder)
            assert self.contraction_plan is not None

            with self.workspace.allocate_perhaps(
                stream_holder,
                get_last_event=lambda: self.last_compute_event,
            ) as workspace:
                with scopes.launch_scope(stream_holder, timing=log_info) as (
                    self.last_compute_event,
                    elapsed,
                ):
                    self._execute_contraction(
                        self.contraction_plan,
                        alpha,
                        beta,
                        self.a,
                        self.b,
                        self.c,
                        self.d,
                        self.out,
                        workspace,
                        stream_holder,
                    )

                if release_workspace:
                    workspace.release(self.last_compute_event)
                    self.last_compute_event = None

            if log_info and elapsed.data is not None:
                self.logger.info("The tensor contraction calculation took %.3f ms to complete.", elapsed.data)

            if self.output_provided:
                if self.execution_device_id != self.input_device_id:
                    self.out_return.copy_(self.out, stream_holder)
                return self.out_return.tensor
            else:
                if self.execution_device_id != self.input_device_id:
                    return self.out.to(self.input_device_id, stream_holder).tensor
                else:
                    out = self.out
                    # release the output tensor as the ownership is
                    # transferred to the caller
                    self.out = None
                    return out.tensor

    def free(self):
        """Free tensor contraction resources.

        It is recommended that the contraction object be used
        within a context, but if it is not possible then this method must be
        called explicitly to ensure that the tensor contraction resources
        (especially internal library objects) are properly cleaned up.
        """
        if not self.valid_state:
            return

        with self._device_scope:
            class_name = self.__class__.__name__
            try:
                self.workspace.release(self.last_compute_event)
                self.last_compute_event = None

                self._free_plan_resources()

                # The Handle wrapper destroys an owned cuTensor handle via its
                # finalizer once the last reference is dropped in the attribute sweep below.
                self.handle = None

                self.contraction_desc = None
                self._plan_preference = None

                # Set all attributes to None except for logger and valid_state
                _keep = {"logger", "valid_state"}
                for attr in list(vars(self)):
                    if attr not in _keep:
                        setattr(self, attr, None)

            except Exception as e:
                self.logger.critical("Internal error: only part of the %s object's resources have been released.", class_name)
                self.logger.critical("%s", e)
                raise e
            finally:
                self.valid_state = False

            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("The %s object's resources have been released.", class_name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.free()


@utils.docstring_decorator(SHARED_CONTRACTION_DOCUMENTATION, skip_missing=False)
class BinaryContraction(_ElementaryContraction):
    """
    Create a stateful object encapsulating the specified binary tensor contraction
    :math:`\\alpha a @ b + \\beta c` and the required resources to perform the operation.
    A stateful object can be used to amortize the cost of preparation (planning in the
    case of binary tensor contraction) across multiple executions (also see the
    :ref:`Stateful APIs<host api types>` section).

    The function-form API :func:`binary_contraction` is a convenient alternative to using
    stateful objects for *single* use (the user needs to perform just one tensor
    contraction, for example), in which case there is no possibility of amortizing
    preparatory costs. The function-form APIs are just convenience wrappers around
    the stateful object APIs.

    Using the stateful object typically involves the following steps:

    1. **Problem Specification**: Initialize the object with a defined operation and
       options.
    2. **Preparation**: Use :meth:`plan` to determine the best algorithmic implementation
       for this specific binary tensor contraction operation.
    3. **Execution**: Perform the tensor contraction computation with :meth:`execute`.
    4. **Resource Management**: Ensure all resources are released either by explicitly
       calling :meth:`free` or by managing the stateful object within a context manager.

    Detailed information on what's happening in the various phases described above can be
    obtained by passing in a :class:`logging.Logger` object to :class:`ContractionOptions`
    or by setting the appropriate options in the root logger object,
    which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    A user can select the desired logging level and, in general, take advantage of all of
    the functionality offered by the Python `logging` module.

    Args:
        a: {a}

        b: {b}

        c: {addend}

        out: {out}

        qualifiers: {qualifiers}

        stream: {stream}

        options: {options}

        execution: {execution}

    Thread Safety:
        A :class:`BinaryContraction` instance should only be used by its creating thread; it
        is not safe to use concurrently from multiple threads. The free function
        :func:`binary_contraction` creates a fresh instance per call and is safe to call
        concurrently from multiple threads.

    .. note::
        PyTorch lazy conjugation (e.g., ``a.conj()``) is supported for operands `a` and
        `b`, but not for the addend `c` or `out`. Other lazy flags must be resolved by
        the caller (see :ref:`pytorch-lazy-flags`).

    .. seealso::
        :attr:`plan_preference`, :meth:`plan`, :meth:`reset_operands`,
        :meth:`release_operands`, :meth:`execute`

    {dtype_compute_support}

    Examples:

        >>> import numpy as np
        >>> import nvmath

        Create two 3-D float64 ndarrays on the CPU:

        >>> M, N, K = 32, 32, 32
        >>> a = np.random.rand(M, N, K)
        >>> b = np.random.rand(N, K, M)

        We will define a binary tensor contraction operation.

        Create a BinaryContraction object encapsulating the problem specification above:

        >>> contraction = nvmath.tensor.BinaryContraction("ijk,jkl->il", a, b)

        Options can be provided above to control the behavior of the operation using the
        `options` argument (see :class:`ContractionOptions`).

        Next, plan the operation. Optionally, preferences can
        be specified for planning:

        >>> contraction.plan()

        Now execute the binary tensor contraction, and obtain the result `r1` as a NumPy
        ndarray.

        >>> r1 = contraction.execute()

        Finally, free the object's resources. To avoid having to explicitly making this
        call, it's recommended to use the BinaryContraction object as a context manager
        as shown below, if possible.

        >>> contraction.free()

        Note that all :class:`BinaryContraction` methods execute on the current
        stream by default. Alternatively, the `stream` argument can be used to run a
        method on a specified stream.

        Let's now look at the same problem with CuPy ndarrays on the GPU.

        Create a 3-D float64 CuPy ndarray on the GPU:

        >>> import cupy as cp
        >>> a = cp.random.rand(M, N, K)
        >>> b = cp.random.rand(N, K, M)

        Create an BinaryContraction object encapsulating the problem specification
        described earlier and use it as a context manager.

        >>> with nvmath.tensor.BinaryContraction("ijk,jkl->il", a, b) as contraction:
        ...     contraction.plan()
        ...
        ...     # Execute the operation to get the first result.
        ...     r1 = contraction.execute()
        ...
        ...     # Update operands A and B in-place (see reset_operands() for an
        ...     # alternative).
        ...     a[:] = cp.random.rand(M, K)
        ...     b[:] = cp.random.rand(K, N)
        ...
        ...     # Execute the operation to get the new result.
        ...     r2 = contraction.execute()


        All the resources used by the object are released at the end of the block.

        Further examples can be found in the `nvmath/examples/tensor/contraction
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/tensor/contraction>`_
        directory.
    """

    _num_inputs = 2
    _operation_name = "binary contraction"
    _input_operands_names = ("a", "b")
    _addend_name = "c"
    _plan_class = BinaryContractionPlan
    _supports_optimized_layout = True
    _supported_mixed_dtype_combos = BINARY_MIXED_DTYPE_COMBOS

    def __init__(
        self,
        expr,
        a,
        b,
        *,
        c=None,
        out=None,
        qualifiers=None,
        stream: utils.AnyStream | int | None = None,
        options: ContractionOptions | dict[str, Any] | None = None,
        execution: ExecutionCUDA | str | dict[str, Any] | None = None,
    ):
        super().__init__(expr, a, b, c=c, out=out, qualifiers=qualifiers, stream=stream, options=options, execution=execution)

    @staticmethod
    def _build_contraction_descriptor(
        *, handle, tensor_descs, input_modes, output_modes, compute_type, qualifiers, logger
    ) -> ContractionDescriptor:
        return BinaryContractionDescriptor(
            handle=handle,
            desc_a=tensor_descs["a"],
            mode_a=input_modes[0],
            desc_b=tensor_descs["b"],
            mode_b=input_modes[1],
            desc_c=tensor_descs["c"],
            mode_c=output_modes,
            desc_d=tensor_descs["out"],
            mode_d=output_modes,
            compute_type=compute_type,
            qualifiers=qualifiers,
            logger=logger,
        )

    @staticmethod
    def _execute_contraction(plan, alpha, beta, a, b, c, d, out, workspace, stream_holder) -> None:
        # d is unused for a binary contraction (accepted to keep a uniform hook signature).
        plan.execute(alpha, beta, a, b, c if c is not None else out, out, workspace, stream_holder)

    def reset_operands(self, *, a=None, b=None, c=None, out=None, stream: utils.AnyStream | int | None = None):
        """
        Reset one or more operands held by this :class:`BinaryContraction` instance.

        .. versionchanged:: 0.9
            All parameters are now keyword-only.

        Args:
            a: {a}

            b: {b}

            c: {addend}

            out: {out}

            stream: {stream}

        {reset_operands_semantics}

        Examples:

            >>> import cupy as cp
            >>> import nvmath

            Create two 3-D float64 ndarrays on the GPU:

            >>> M, N, K = 128, 128, 256
            >>> a = cp.random.rand(M, K)
            >>> b = cp.random.rand(K, N)

            Create an binary contraction object as a context manager

            >>> with nvmath.tensor.BinaryContraction("ij,jk->ik", a, b) as contraction:
            ...     # Plan the operation.
            ...     contraction.plan()
            ...
            ...     # Execute the contraction to get the first result.
            ...     r1 = contraction.execute()
            ...
            ...     # Reset the operands to new CuPy ndarrays.
            ...     a1 = cp.random.rand(M, K)
            ...     b1 = cp.random.rand(K, N)
            ...     contraction.reset_operands(a=a1, b=b1)
            ...
            ...     # Execute to get the new result corresponding to the updated operands.
            ...     r2 = contraction.execute()

            With :meth:`reset_operands`, minimal overhead is achieved as problem
            specification and planning are only performed once.

            For the particular example above, explicitly calling :meth:`reset_operands` is
            equivalent to updating the operands in-place, i.e, replacing
            ``contraction.reset_operands(a=a1, b=b1)`` with ``a[:]=a1`` and ``b[:]=b1``.
            Note that updating the operand in-place should be adopted with caution as it can
            only yield the expected result under the additional constraint below:

                - The operand is on the GPU (more precisely, the operand memory space should
                  be accessible from the execution space).

            For more details, please refer to `inplace update example
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/tensor/contraction/example06_stateful_inplace.py>`_.

        .. seealso::
            :meth:`reset_operands_unchecked`, :meth:`release_operands`
        """
        super().reset_operands(a=a, b=b, c=c, out=out, stream=stream)

    def reset_operands_unchecked(self, *, a=None, b=None, c=None, out=None, stream: utils.AnyStream | int | None = None):
        """
        {reset_operands_unchecked}
        """
        super()._reset_operands_unchecked(a=a, b=b, c=c, out=out, stream=stream)

    def release_operands(self):
        """
        {release_operands}
        """
        self._release_operands()


@utils.docstring_decorator(SHARED_CONTRACTION_DOCUMENTATION, skip_missing=False)
class TernaryContraction(_ElementaryContraction):
    """
    Create a stateful object encapsulating the specified ternary tensor contraction
    :math:`\\alpha a @ b @ c + \\beta d` and the required resources to perform the
    operation.
    A stateful object can be used to amortize the cost of preparation (planning in the
    case of ternary tensor contraction) across multiple executions (also see the
    :ref:`Stateful APIs<host api types>` section).

    The function-form API :func:`ternary_contraction` is a convenient alternative to using
    stateful objects for *single* use (the user needs to perform just one tensor
    contraction, for example), in which case there is no possibility of amortizing
    preparatory costs. The function-form APIs are just convenience wrappers around
    the stateful object APIs.

    Using the stateful object typically involves the following steps:

    1. **Problem Specification**: Initialize the object with a defined operation and
       options.
    2. **Preparation**: Use :meth:`plan` to determine the best algorithmic implementation
       for this specific ternary tensor contraction operation.
    3. **Execution**: Perform the tensor contraction computation with :meth:`execute`.
    4. **Resource Management**: Ensure all resources are released either by explicitly
       calling :meth:`free` or by managing the stateful object within a context manager.

    Detailed information on what's happening in the various phases described above can be
    obtained by passing in a :class:`logging.Logger` object to :class:`ContractionOptions`
    or by setting the appropriate options in the root logger object,
    which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    A user can select the desired logging level and, in general, take advantage of all of
    the functionality offered by the Python `logging` module.

    Args:
        a: {a}

        b: {b}

        c: {c}

        d: {addend}

        out: {out}

        qualifiers: {qualifiers}

        stream: {stream}

        options: {options}

        execution: {execution}

    Thread Safety:
        A :class:`TernaryContraction` instance should only be used by its creating thread;
        it is not safe to use concurrently from multiple threads. The free function
        :func:`ternary_contraction` creates a fresh instance per call and is safe to call
        concurrently from multiple threads.

    .. note::
        PyTorch lazy conjugation (e.g., ``a.conj()``) is supported for operands `a`, `b`
        and `c`, but not for the addend `d` or `out`. Other lazy flags must be resolved
        by the caller (see :ref:`pytorch-lazy-flags`).

    .. seealso::
        :attr:`plan_preference`, :meth:`plan`, :meth:`reset_operands`,
        :meth:`release_operands`, :meth:`execute`

    {dtype_compute_support}

    Examples:

        >>> import numpy as np
        >>> import nvmath

        Create three 3-D float64 ndarrays on the CPU:

        >>> M, N, K = 32, 32, 32
        >>> a = np.random.rand(M, N, K)
        >>> b = np.random.rand(N, K, M)
        >>> c = np.random.rand(M, N)

        We will define a ternary tensor contraction operation.

        Create a TernaryContraction object encapsulating the problem specification above:

        >>> expr = "ijk,jkl,ln->in"
        >>> contraction = nvmath.tensor.TernaryContraction(expr, a, b, c)

        Options can be provided above to control the behavior of the operation using the
        `options` argument (see :class:`ContractionOptions`).

        Next, plan the operation. Optionally, preferences can
        be specified for planning:

        >>> contraction.plan()

        Now execute the ternary tensor contraction, and obtain the result `r1` as
        a NumPy ndarray.

        >>> r1 = contraction.execute()

        Finally, free the object's resources. To avoid having to explicitly making this
        call, it's recommended to use the TernaryContraction object as a context manager
        as shown below, if possible.

        >>> contraction.free()

        Note that all :class:`TernaryContraction` methods execute on the current
        stream by default. Alternatively, the `stream` argument can be used to run a
        method on a specified stream.

        Let's now look at the same problem with CuPy ndarrays on the GPU.

        Create a 3-D float64 CuPy ndarray on the GPU:

        >>> import cupy as cp
        >>> a = cp.random.rand(M, N, K)
        >>> b = cp.random.rand(N, K, M)
        >>> c = cp.random.rand(M, N)

        Create an TernaryContraction object encapsulating the problem specification
        described earlier and use it as a context manager.

        >>> expr = "ijk,jkl,ln->in"
        >>> with nvmath.tensor.TernaryContraction(expr, a, b, c) as contraction:
        ...     contraction.plan()
        ...
        ...     # Execute the operation to get the first result.
        ...     r1 = contraction.execute()
        ...
        ...     # Update operands A, B and C in-place (see reset_operands() for an
        ...     # alternative).
        ...     a[:] = cp.random.rand(M, N, K)
        ...     b[:] = cp.random.rand(N, K, M)
        ...     c[:] = cp.random.rand(M, N)
        ...
        ...     # Execute the operation to get the new result.
        ...     r2 = contraction.execute()


        All the resources used by the object are released at the end of the block.

        Further examples can be found in the `nvmath/examples/tensor/contraction
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/tensor/contraction>`_
        directory.
    """

    _num_inputs = 3
    _operation_name = "ternary contraction"
    _input_operands_names = ("a", "b", "c")
    _addend_name = "d"
    _plan_class = TernaryContractionPlan
    _supports_optimized_layout = False

    def __init__(
        self,
        expr,
        a,
        b,
        c,
        *,
        d=None,
        out=None,
        qualifiers=None,
        stream: utils.AnyStream | int | None = None,
        options: ContractionOptions | dict[str, Any] | None = None,
        execution: ExecutionCUDA | str | dict[str, Any] | None = None,
    ):
        super().__init__(
            expr, a, b, c=c, d=d, out=out, qualifiers=qualifiers, stream=stream, options=options, execution=execution
        )

    @staticmethod
    def _build_contraction_descriptor(
        *, handle, tensor_descs, input_modes, output_modes, compute_type, qualifiers, logger
    ) -> ContractionDescriptor:
        return TernaryContractionDescriptor(
            handle=handle,
            desc_a=tensor_descs["a"],
            mode_a=input_modes[0],
            desc_b=tensor_descs["b"],
            mode_b=input_modes[1],
            desc_c=tensor_descs["c"],
            mode_c=input_modes[2],
            desc_d=tensor_descs["d"],
            mode_d=output_modes,
            desc_e=tensor_descs["out"],
            mode_e=output_modes,
            compute_type=compute_type,
            qualifiers=qualifiers,
            logger=logger,
        )

    @staticmethod
    def _execute_contraction(plan, alpha, beta, a, b, c, d, out, workspace, stream_holder) -> None:
        plan.execute(alpha, beta, a, b, c, d if d is not None else out, out, workspace, stream_holder)

    def reset_operands(self, *, a=None, b=None, c=None, d=None, out=None, stream: utils.AnyStream | int | None = None):
        """
        Reset one or more operands held by this :class:`TernaryContraction` instance.

        .. versionchanged:: 0.9
            All parameters are now keyword-only.

        Args:
            a: {a}

            b: {b}

            c: {c}

            d: {addend}

            out: {out}

            stream: {stream}

        {reset_operands_semantics}

        Examples:

            >>> import cupy as cp
            >>> import nvmath

            Create two 3-D float64 ndarrays on the GPU:

            >>> M, N, K = 12, 16, 32
            >>> a = cp.random.rand(M, M, N)
            >>> b = cp.random.rand(N, K)
            >>> c = cp.random.rand(K, K)

            Create an ternary contraction object as a context manager

            >>> expr = "ijk,kl,lm->ijm"
            >>> with nvmath.tensor.TernaryContraction(expr, a, b, c) as contraction:
            ...     # Plan the operation.
            ...     contraction.plan()
            ...
            ...     # Execute the contraction to get the first result.
            ...     r1 = contraction.execute()
            ...
            ...     # Reset the operands to new CuPy ndarrays.
            ...     a1 = cp.random.rand(M, M, N)
            ...     b1 = cp.random.rand(N, K)
            ...     c1 = cp.random.rand(K, K)
            ...     contraction.reset_operands(a=a1, b=b1, c=c1)
            ...
            ...     # Execute to get the new result corresponding to the updated operands.
            ...     r2 = contraction.execute()

            With :meth:`reset_operands`, minimal overhead is achieved as problem
            specification and planning are only performed once.

            For the particular example above, explicitly calling :meth:`reset_operands`
            is equivalent to updating the operands in-place, i.e, replacing
            ``contraction.reset_operands(a=a1, b=b1, c=c1)`` with ``a[:]=a1``
            and ``b[:]=b1`` and ``c[:]=c1``. Note that updating the operand in-place
            should be adopted with caution as it can only yield the expected result
            under the additional constraint below:

                - The operand is on the GPU (more precisely, the operand memory space should
                  be accessible from the execution space).

            For more details, please refer to `inplace update example
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/tensor/contraction/example06_stateful_inplace.py>`_.

        .. seealso::
            :meth:`reset_operands_unchecked`, :meth:`release_operands`
        """
        super().reset_operands(a=a, b=b, c=c, d=d, out=out, stream=stream)

    def reset_operands_unchecked(
        self, *, a=None, b=None, c=None, d=None, out=None, stream: utils.AnyStream | int | None = None
    ):
        """
        {reset_operands_unchecked}
        """
        super()._reset_operands_unchecked(a=a, b=b, c=c, d=d, out=out, stream=stream)

    def release_operands(self):
        """
        {release_operands}
        """
        self._release_operands()


@utils.docstring_decorator(SHARED_CONTRACTION_DOCUMENTATION, skip_missing=False)
def binary_contraction(
    expr,
    a,
    b,
    *,
    c=None,
    alpha=1.0,
    beta=None,
    out=None,
    qualifiers=None,
    stream: utils.AnyStream | int | None = None,
    options: ContractionOptions | dict[str, Any] | None = None,
    execution: ExecutionCUDA | str | dict[str, Any] | None = None,
):
    """
    Evaluate the Einstein summation convention for binary contraction on the operands.

    Explicit as well as implicit form is supported for the Einstein summation expression.

    Additionally, the binary contraction can be performed with
    an additional operand, which is added to the result with a scale factor.

    This function-form is a wrapper around the stateful
    :class:`BinaryContraction` object APIs and is meant for *single* use (the user needs
    to perform just one binary contraction, for example), in which case there is
    no possibility of amortizing preparatory costs.

    Detailed information on what's happening within this function can be obtained by passing
    in a :class:`logging.Logger` object to :class:`ContractionOptions` or by setting the
    appropriate options in the root logger object, which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    A user can select the desired logging level and, in general, take advantage of all of
    the functionality offered by the Python `logging` module.

    Args:
        expr: {expr}

        a: {a}

        b: {b}

        c: {addend}

        alpha: {alpha}

        beta: {beta}

        out: {out}

        qualifiers: {qualifiers}

        stream: {stream}

        options: {options}

        execution: {execution}

    Returns:
        {result}

    .. seealso::
        :class:`BinaryContraction`, :func:`ternary_contraction`,
        :class:`TernaryContraction`, :class:`ContractionOptions`,
        :class:`ContractionPlanPreference`

        For tensor network contraction with arbitrary number of operands including
        contraction path finding, see cuQuantum:

        - :external+cuquantum:py:func:`cuquantum.tensornet.contract`
        - :external+cuquantum:py:class:`cuquantum.tensornet.Network`

    {dtype_compute_support}

    Examples:

        >>> import cupy as cp
        >>> import nvmath

        Create three float32 ndarrays on the GPU:

        >>> M, N = 32, 64
        >>> a = cp.random.rand(M, M, N, N, dtype=cp.float32)
        >>> b = cp.random.rand(N, N, N, N, dtype=cp.float32)
        >>> c = cp.random.rand(M, M, N, N, dtype=cp.float32)

        Perform the operation :math:`\\alpha \\sum a[i,j,k,l] * b[k,l,m,n] +
        \\beta c[i,j,m,n]` using :func:`binary_contraction`.
        The result `r` is also a CuPy float32 ndarray:

        >>> r = nvmath.tensor.binary_contraction(
        ...     "ijkl,klmn->ijmn", a, b, c=c, alpha=1.23, beta=0.74
        ... )

        The result is equivalent to:

        >>> r = 1.23 * cp.einsum("ijkl,klmn->ijmn", a, b) + 0.74 * c

        Options can be provided to customize the operation:

        >>> compute_type = nvmath.bindings.cutensor.ComputeDesc.COMPUTE_3XTF32()
        >>> o = nvmath.tensor.ContractionOptions(compute_type=compute_type)
        >>> r = nvmath.tensor.binary_contraction("ijkl,klmn->ijmn", a, b, options=o)

        See `ContractionOptions` for the complete list of available options.

        The package current stream is used by default, but a stream can be explicitly
        provided to the binary contraction operation. This can be done if the operands
        are computed on a different stream, for example:

        >>> s = cp.cuda.Stream()
        >>> with s:
        ...     a = cp.random.rand(M, M, N, N)
        ...     b = cp.random.rand(N, N, N, N)
        >>> r = nvmath.tensor.binary_contraction("ijkl,klmn->ijmn", a, b, stream=s)

        The operation above runs on stream `s` and is ordered with respect to the input
        computation.

        Create NumPy ndarrays on the CPU.

        >>> import numpy as np
        >>> a = np.random.rand(M, M, N, N)
        >>> b = np.random.rand(N, N, N, N)

        Provide the NumPy ndarrays to :func:`binary_contraction`, with the result
        also being a NumPy ndarray:

        >>> r = nvmath.tensor.binary_contraction("ijkl,klmn->ijmn", a, b)

    Notes:
        - This function is a convenience wrapper around :class:`BinaryContraction` and is
          specifically meant for *single* use.

    Further examples can be found in the `nvmath/examples/tensor/contraction
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/tensor/contraction>`_
    directory.
    """
    if c is None and beta is not None:
        raise ValueError("beta can only be set if c is specified in a binary contraction")
    elif c is not None and beta is None:
        raise ValueError("beta must be set when c is specified in a binary contraction")
    with BinaryContraction(
        expr, a, b, c=c, out=out, qualifiers=qualifiers, stream=stream, options=options, execution=execution
    ) as contraction:
        contraction.plan(stream=stream)
        out = contraction.execute(alpha=alpha, beta=beta, stream=stream)
    return out


@utils.docstring_decorator(SHARED_CONTRACTION_DOCUMENTATION, skip_missing=False)
def ternary_contraction(
    expr,
    a,
    b,
    c,
    *,
    d=None,
    alpha=1.0,
    beta=None,
    out=None,
    qualifiers=None,
    stream: utils.AnyStream | int | None = None,
    options: ContractionOptions | dict[str, Any] | None = None,
    execution: ExecutionCUDA | str | dict[str, Any] | None = None,
):
    """
    Evaluate the Einstein summation convention for ternary contraction on the operands.

    Explicit as well as implicit form is supported for the Einstein summation expression.

    Additionally, the ternary contraction can be performed with
    an additional operand, which is added to the result with a scale factor.

    This function-form is a wrapper around the stateful
    :class:`TernaryContraction` object APIs and is meant for *single* use (the user needs
    to perform just one ternary contraction, for example), in which case there is
    no possibility of amortizing preparatory costs.

    Detailed information on what's happening within this function can be obtained by passing
    in a :class:`logging.Logger` object to :class:`ContractionOptions` or by setting the
    appropriate options in the root logger object, which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    A user can select the desired logging level and, in general, take advantage of all of
    the functionality offered by the Python `logging` module.

    Args:
        expr: {expr}

        a: {a}

        b: {b}

        c: {c}

        d: {addend}

        alpha: {alpha}

        beta: {beta}

        out: {out}

        qualifiers: {qualifiers}

        stream: {stream}

        options: {options}

        execution: {execution}

    Returns:
        {result}

    .. seealso::
        :class:`TernaryContraction`, :func:`binary_contraction`,
        :class:`BinaryContraction`, :class:`ContractionOptions`,
        :class:`ContractionPlanPreference`

        For tensor network contraction with arbitrary number of operands including
        contraction path finding, see cuQuantum:

        - :external+cuquantum:py:func:`cuquantum.tensornet.contract`
        - :external+cuquantum:py:class:`cuquantum.tensornet.Network`

    {dtype_compute_support}

    Examples:

        >>> import cupy as cp
        >>> import nvmath

        Create three float32 ndarrays on the GPU:

        >>> M, N, K = 16, 24, 32
        >>> a = cp.random.rand(M, M, dtype=cp.float32)
        >>> b = cp.random.rand(M, N, K, dtype=cp.float32)
        >>> c = cp.random.rand(N, K, M, dtype=cp.float32)
        >>> d = cp.random.rand(M, M, dtype=cp.float32)

        Perform the operation :math:`\\alpha \\sum a[i,j] * b[j,k,l] * c[k,l,m] +
        \\beta d[i,m]` using :func:`ternary_contraction`.
        The result `r` is also a CuPy float32 ndarray:

        >>> r = nvmath.tensor.ternary_contraction(
        ...     "ij,jkl,klm->im", a, b, c, d=d, alpha=0.63, beta=0.22
        ... )

        The result is equivalent to:

        >>> r = 0.63 * cp.einsum("ij,jkl,klm->im", a, b, c) + 0.22 * d

        Options can be provided to customize the operation:

        >>> compute_type = nvmath.bindings.cutensor.ComputeDesc.COMPUTE_3XTF32()
        >>> o = nvmath.tensor.ContractionOptions(compute_type=compute_type)
        >>> r = nvmath.tensor.ternary_contraction("ij,jkl,klm->im", a, b, c, options=o)

        See `ContractionOptions` for the complete list of available options.

        The package current stream is used by default, but a stream can be explicitly
        provided to the ternary contraction operation. This can be done if the operands
        are computed on a different stream, for example:

        >>> s = cp.cuda.Stream()
        >>> with s:
        ...     a = cp.random.rand(M, M, dtype=cp.float32)
        ...     b = cp.random.rand(M, N, K, dtype=cp.float32)
        ...     c = cp.random.rand(N, K, M, dtype=cp.float32)
        >>> r = nvmath.tensor.ternary_contraction("ij,jkl,klm->im", a, b, c, stream=s)

        The operation above runs on stream `s` and is ordered with respect to the input
        computation.

        Create NumPy ndarrays on the CPU.

        >>> import numpy as np
        >>> a = np.random.rand(M, M)
        >>> b = np.random.rand(M, N, K)
        >>> c = np.random.rand(N, K, M)

        Provide the NumPy ndarrays to :func:`ternary_contraction`, with the result
        also being a NumPy ndarray:

        >>> r = nvmath.tensor.ternary_contraction("ij,jkl,klm->im", a, b, c)

    Notes:
        - This function is a convenience wrapper around :class:`TernaryContraction` and is
          specifically meant for *single* use.

    Further examples can be found in the `nvmath/examples/tensor/contraction
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/tensor/contraction>`_
    directory.
    """
    if d is None and beta is not None:
        raise ValueError("beta can only be set if d is specified in a ternary contraction")
    elif d is not None and beta is None:
        raise ValueError("beta must be set when d is specified in a ternary contraction")
    with TernaryContraction(
        expr, a, b, c, d=d, out=out, qualifiers=qualifiers, stream=stream, options=options, execution=execution
    ) as contraction:
        contraction.plan(stream=stream)
        out = contraction.execute(alpha=alpha, beta=beta, stream=stream)
    return out
