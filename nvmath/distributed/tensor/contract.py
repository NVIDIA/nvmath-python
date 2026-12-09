# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, cast

import numpy as np

import nvmath.distributed
from nvmath import memory
from nvmath._internal._strides_helpers import compute_strides
from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes
from nvmath._internal.layout import is_contiguous_and_dense
from nvmath._internal.stream.resolution import StatefulCudaStreamResolver, create_stream_resolver_for_stateful_api
from nvmath._internal.utils import check_no_lazy_conjugation, lazy_conjugation_error
from nvmath._internal.workspace import Workspace, get_pinned_memory_resource
from nvmath.bindings import cutensor
from nvmath.distributed._internal import tensor_wrapper
from nvmath.distributed._internal.tensor_ifc import DistributedTensor
from nvmath.distributed.distribution import BlockCyclic
from nvmath.distributed.process_group import ReductionOp
from nvmath.internal import utils
from nvmath.tensor._internal import cutensor_utils, einsum_parser
from nvmath.tensor._internal.typemaps import (
    BINARY_MIXED_DTYPE_COMBOS,
    get_compute_type_name,
    resolve_result_data_type,
)

from ._configuration import ContractionOptions
from ._internal.collective_tensor_layout import CollectiveTensorLayout
from ._internal.cutensor_config_ifc import ContractionPlanPreference
from ._internal.wrappers import (
    BinaryContractionDescriptor,
    BinaryContractionPlan,
    ContractionDescriptor,
    ContractionPlan,
    Handle,
    TensorDescriptor,
    check_qualifiers,
    tensor_qualifiers_dtype,
)

if TYPE_CHECKING:
    from nvmath.distributed.distribution import Distribution
    from nvmath.internal.package_ifc import StreamHolder
    from nvmath.internal.tensor_ifc import TensorHolder

# NOTE: cuTENSORMp doesn't provide a ternary contraction API yet, so
# ``TernaryContraction`` and ``ternary_contraction`` are not implemented here.
# The ternary scaffolding in ``_ElementaryContraction`` is kept intentionally
# for the future, and to mirror the nvmath.tensor code structure.
__all__ = [
    "BinaryContraction",
    "ComputeDesc",
    "binary_contraction",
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
A distributed tensor representing the first operand to the tensor contraction. The currently supported types
are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "b": """\
A distributed tensor representing the second operand to the tensor contraction. The currently supported types
are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "c": """\
A distributed tensor representing the third operand to the tensor contraction. The currently supported types
are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "addend": """\
(Optional) A distributed tensor representing the operand to add to the tensor contraction result
(fused operation in cuTENSORMp). The currently supported types are :class:`numpy.ndarray`,
:class:`cupy.ndarray`, and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "distributions": """\
Sequence specifying the distribution across processes of the operands and of the result: one
distribution per operand in the order of the einsum expression, followed by the distribution of
the result (required even if `out` is not specified, since it determines how the result is
distributed). Each distribution must be
:class:`~nvmath.distributed.distribution.BlockCyclic` or compatible with it, and the local extent
it implies on a process must match the shape of the operand passed on that process.

Note that cuTENSORMp requires the operand to be added and the result to be identically distributed,
so when an addend is specified a single distribution covers both of them. For example, a binary
contraction without an addend takes ``[dist_a, dist_b, dist_out]``, while one with an addend `c`
takes ``[dist_a, dist_b, dist_c]``, where ``dist_c`` also distributes the result.""".replace("\n", " "),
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
If desired, specify the operators as a :class:`numpy.ndarray` of dtype
:class:`~nvmath.distributed.tensor.tensor_qualifiers_dtype`
with the same length as the number of operands in the contraction expression plus one (for the operand to be added).
All elements must be valid :class:`~nvmath.distributed.tensor.Operator` objects. See
:ref:`matrix-tensor-qualifiers` for the motivation behind qualifiers.""".replace("\n", " "),
        #
        "options": """\
Specify options for the tensor contraction as a :class:`~nvmath.distributed.tensor.ContractionOptions` object.
Alternatively, a `dict` containing the parameters for the ``ContractionOptions`` constructor can also be provided.
If not specified, the value will be set to the default-constructed ``ContractionOptions`` object.""".replace("\n", " "),
        #
        "out": """\
(Optional) The output tensor to store the result of the contraction. Must be a :class:`numpy.ndarray`, \
:class:`cupy.ndarray`, or :class:`torch.Tensor` object and must be on the same device as the input operands. \
Its shape must be the local shape of the result on this process, as implied by the distribution of the \
result. If not specified, the result will be returned on the same device as the input operands.

            .. experimental:: parameter

""".strip(),
        #
        "result": """\
The result of the specified contraction: a distributed tensor on the same device and of the same package \
as the input operands. """.replace("\n", " "),
        #
        "dtype_compute_support": """\
.. note::

        The supported combinations of operand data types and compute type (set via
        :class:`~nvmath.distributed.tensor.ContractionOptions`) are determined by
        cuTENSORMp, which is built on top of cuTENSOR. Refer to the cuTENSOR
        documentation for the support matrix:

        * `Binary contraction <https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcreatecontraction>`_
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

              - The local shapes, memory layouts, and datatypes match those of the
                old one. CPU operands are compared by the layout they take on the
                execution device (the dense layout in their own stride order): stride
                differences that the copy compacts away are accepted, a different
                stride order is not.
              - The distribution of the operand (process grid, block sizes and global
                shape) matches that of the old one, since distributions can only be
                specified when the contraction object is created.
              - The package (e.g., cupy, torch, numpy) matches that of the old one.
              - The memory space (CPU or GPU) matches that of the old one.
              - The device matches that of the old one, if the operand is on GPU.

            - If the execution space matches the memory space of the operand:
              operand's reference is updated with no data copying.

            - If the execution space does not match the memory space of the operand:
              data is copied between different memory spaces.

            - Only operands that were explicitly passed in the constructor can be
              reset.
""",
        #
        # Re-generate these with ``version_added=None``: the ``COMMON_SHARED_DOC_MAP``
        # defaults stamp ".. versionadded:: 0.9.0", which does not apply to
        # ``nvmath.distributed.tensor``, whose methods all ship together in the same
        # (later) release.
        "release_operands": utils._release_operand_docstring(True),
        "reset_operands_unchecked": utils._reset_operand_unchecked_docstring(
            True,
            validation_examples="package match, data type match, local shape/memory layout match, distribution match",
        ),
    }
)


class InvalidContractionState(Exception):
    """Raised when a contraction object is used after its resources have been freed."""

    pass


@dataclass
class _ProblemSpec:
    """This is used in a custom reduction to check that the distributed contraction
    problem specification is consistent across processes, and to infer global
    information (e.g. global shape of distributed tensors)."""

    @dataclass(init=False)
    class Options:
        """
        This is used for _ProblemSpec instead of ContractionOptions because it's going
        to be serialized as part of the custom reduction of the _ProblemSpec, and
        we want to control which fields are included (for example we don't need
        the logger).
        """

        def __init__(self, options: ContractionOptions):
            # A compute type is currently the address of a global in libcutensor.so
            # (*not an enum*) so it can vary across processes. Reduce by name instead.
            # Execution ignores this field and builds the contraction descriptor from
            # the local options.
            # TODO: change cuTENSOR bindings to expose a proper enum, and update
            # nvmath.tensor and nvmath.distributed.tensor accordingly.
            self.compute_type = None if options.compute_type is None else get_compute_type_name(options.compute_type)
            self.blocking = options.blocking
            self.result_layout = options.result_layout

        # Compute type name (e.g. "COMPUTE_32F") rather than the cuTENSOR descriptor
        # address, which is process-local; see __init__ above.
        compute_type: str | None
        blocking: Literal[True, "auto"]
        result_layout: Literal["auto", "C", "F", "optimized"]

    operands_provided: tuple[str, ...]  # name of the actual operands passed to the API
    cls: type[_ElementaryContraction]  # _ElementaryContraction subclass used.
    expr: str  # einsum expression
    shapes: list[list[int]]  # shape of each operand
    collective_layouts: dict[str, CollectiveTensorLayout]
    operand_dtypes: list[str]  # dtype of each operand
    packages: list[str]  # package of each operand ("numpy", "cupy" or "torch")
    memory_spaces: list[Literal["cuda", "cpu"]]  # memory space of each operand
    distributions: list[Distribution]  # Distribution of operands and output
    options: Options  # contraction options
    device_ids: list[int | Literal["cpu"]]  # device_id of each operand
    # Normalized qualifiers, combined with the PyTorch lazy conjugation of CUDA operands
    # (see _ElementaryContraction._effective_qualifiers). _problem_spec_reducer checks
    # that they agree across processes.
    qualifiers: np.ndarray
    nranks: int
    rank: int  # only valid if is_leaf=True

    # device assigned to distributed runtime (includes NCCL) on this rank.
    # Only applies when is_leaf=True.
    runtime_device_id: int

    # Metadata of the user-provided output operand, as
    # (package, dtype, device matches the operands), or None when `out` is not provided.
    # Only for cross-rank consistency checking.
    # The local shape is not reduced (its expected value depends on the reduced
    # global shape, which is only available after this reduction).
    out_meta: tuple | None = None

    # is_leaf=True means that this is the _ProblemSpec of a process before reducing
    # with that of another process.
    is_leaf: bool = True

    # Inputs and output from parsed einsum expression (the expression is parsed
    # during the reduction).
    inputs: list[tuple[str, ...]] | None = None
    output: tuple[str, ...] | None = None


def _problem_spec_reducer(p1: _ProblemSpec | Exception, p2: _ProblemSpec | Exception):
    # NOTE: This is a reduction function used as part of ProcessGroup.allreduce_object()
    # and *must NOT* raise exceptions. The mpi4py `allreduce` implementation doesn't
    # propagate exceptions to all processes and can deadlock. Instead, exceptions are
    # propagated explicitly inside this function by *returning* them, and the
    # `allreduce_object` caller on each process must check if the result is an
    # Exception and then raise it.
    try:
        if isinstance(p1, Exception):
            return p1  # propagate exception

        if isinstance(p2, Exception):
            return p2  # propagate exception

        if p1.cls is not p2.cls:
            return TypeError(f"Inconsistent contraction operation across processes: {p1.cls} != {p2.cls}")

        if p1.expr != p2.expr:
            return ValueError(f"Inconsistent contraction einsum expression across processes: {p1.expr} != {p2.expr}")

        if p1.operands_provided != p2.operands_provided:
            return ValueError(
                f"Inconsistent contraction operands across processes: {p1.operands_provided} != {p2.operands_provided}"
            )

        p1_output_provided = "out" in p1.collective_layouts
        p2_output_provided = "out" in p2.collective_layouts
        if p1_output_provided != p2_output_provided:
            return ValueError("Inconsistent output across processes: `out` must be provided on all processes or on none.")

        if p1.out_meta != p2.out_meta:
            return ValueError(
                "Inconsistent output operand across processes: (package, dtype, same device as the operands) "
                f"{p1.out_meta} != {p2.out_meta}"
            )

        for p in (p1, p2):
            if p.is_leaf:
                p.inputs, p.output = p.cls._validate_contraction_preconditions(p.expr, p.operands_provided)

        # After the validation above, we know that operands_provided are the operand names
        # for this contraction, e.g. for binary contraction: ("a", "b", "c") if addend
        # provided, else ("a", "b").
        num_operands = len(p1.operands_provided)

        for i in range(num_operands):
            if p1.operand_dtypes[i] != p2.operand_dtypes[i]:
                return ValueError(
                    f"Operand {p1.operands_provided[i]} dtype does not match across processes: "
                    f"{p1.operand_dtypes[i]} != {p2.operand_dtypes[i]}"
                )

        for p in (p1, p2):
            if p.is_leaf:
                # cuTENSORMp requires addend and result distribution to be the same.
                # For example, for binary contraction: distributions is
                # [dist_a, dist_b, dist_c/out]
                if len(p.distributions) != p.cls._num_inputs + 1:
                    required_distributions = list(p.operands_provided[: p.cls._num_inputs]) + ["out"]
                    return ValueError(f"Must provide distributions for {required_distributions}")

                if len(set(p.packages)) != 1:
                    return ValueError(
                        f"The operands on process {p.rank} don't belong to the same package: got operand packages {p.packages}"
                    )

                if len(set(p.memory_spaces)) != 1:
                    return ValueError(
                        f"The operands on process {p.rank} are not in the same memory space: got "
                        f"operand memory spaces {p.memory_spaces}"
                    )

                if len(set(p.device_ids)) != 1:
                    return ValueError(
                        f"The operands on process {p.rank} are not on the same device: got operand device IDs {p.device_ids}"
                    )

                if p.device_ids[0] != "cpu" and p.device_ids[0] != p.runtime_device_id:
                    return RuntimeError(
                        f"The operands on process {p.rank} are on device {p.device_ids[0]} but the "
                        f"distributed runtime and NCCL are using device {p.runtime_device_id}."
                    )

        if p1.options != p2.options:
            return ValueError(f"options are inconsistent across processes: {p1.options} != {p2.options}")

        if p1.packages[0] != p2.packages[0]:
            return ValueError("operands don't belong to the same package on all processes")

        if p1.memory_spaces[0] != p2.memory_spaces[0]:
            return ValueError('operands are not in the same memory space ("cpu", "cuda") on all processes')

        # Compare the effective qualifiers.
        if not np.array_equal(p1.qualifiers, p2.qualifiers):
            if p1.packages[0] == "torch":
                return ValueError(
                    "The effective qualifiers (the qualifiers combined with the PyTorch lazy conjugation of "
                    "CUDA operands) don't match across processes"
                )
            return ValueError("The qualifiers don't match across processes")

        for name in p1.collective_layouts:
            p1.collective_layouts[name] = p1.collective_layouts[name].reduce(p2.collective_layouts[name])

        # If there is no addend, check that the output distribution is the same
        # across processes (equality of other distributions is checked in the
        # _global_shape_reduction below).
        if num_operands == p1.cls._num_inputs and p1.distributions[-1] != p2.distributions[-1]:
            return ValueError(
                f"The output distribution is inconsistent across processes: {p1.distributions[-1]} != {p2.distributions[-1]}"
            )

        # Global shape calculation via reduction
        for p in (p1, p2):
            if p.is_leaf:
                for i in range(num_operands):
                    p.distributions[i]._global_shape_reduction_prologue(p.rank, p.shapes[i])

        for i in range(num_operands):
            p1.distributions[i]._global_shape_reduction(p2.distributions[i])

    except Exception as e:
        return e
    p1.is_leaf = False
    return p1


@utils.docstring_decorator(SHARED_CONTRACTION_DOCUMENTATION, skip_missing=False)
class _ElementaryContraction:
    """
    Distributed pairwise contraction of the global operands:
        out = a @ b + c
    """

    # NOTE ON TERNARY SUPPORT: this base class is arity-generic and intentionally keeps the
    # ternary scaffolding so that it mirrors the structure of its single-process
    # counterpart ``nvmath.tensor._ElementaryContraction``. cuTENSORMp has
    # no ternary contraction API yet. Keeping them makes this file diffable
    # against ``nvmath/tensor/contract.py`` and turns ternary support into an
    # additive change when cuTENSORMp adds it.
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
        """Build the cuTENSORMp contraction descriptor for this arity."""
        raise NotImplementedError

    @staticmethod
    def _execute_contraction(
        plan: ContractionPlan,
        alpha: float | complex,
        beta: float | complex,
        a: DistributedTensor,
        b: DistributedTensor,
        c: DistributedTensor | None,
        d: DistributedTensor | None,
        out: DistributedTensor,
        workspace_host: Workspace,
        workspace_device: Workspace,
        stream_holder: StreamHolder,
    ) -> None:
        """Run the planned contraction for this arity (a missing addend reuses ``out``)."""
        raise NotImplementedError

    def __init__(
        self,
        expr,
        a,
        b,
        *,
        c=None,
        # Ternary-only addend. Unreachable today (cuTENSORMp has no ternary API), kept to
        # mirror ``nvmath.tensor._ElementaryContraction.__init__``.
        d=None,
        distributions: Sequence[Distribution],
        out=None,
        qualifiers=None,
        options: ContractionOptions | dict[str, Any] | None = None,
        stream: utils.AnyStream | int | None = None,
    ):
        """Distributed tensor contraction"""

        distributed_ctx = nvmath.distributed.get_context()
        if distributed_ctx is None:
            raise RuntimeError(
                "nvmath.distributed has not been initialized. Refer to "
                "https://docs.nvidia.com/cuda/nvmath-python/latest/distributed-apis/runtime.html"
                " for more information."
            )
        if distributed_ctx.nccl_comm is None:
            raise RuntimeError("nvmath.distributed wasn't initialized with NCCL backend")
        process_group = distributed_ctx.process_group
        rank = process_group.rank
        nranks = process_group.nranks

        # Initialize valid_state to True here because this flag is currently only
        # used to check if the object has been free'd or not.
        # As far as freeing the object is concerned, upon initialization,
        # the object is already valid.
        self.valid_state = True

        # Track whether the user has called release_operands().
        self._operands_released = False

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
        operand_values = {"a": a, "b": b, "c": c, "d": d}
        self.addend_provided = operand_values[self._addend_name] is not None
        operand_names = list(self._input_operands_names)
        if self.addend_provided:
            operand_names.append(self._addend_name)
        operands = [operand_values[op_name] for op_name in operand_names]
        wrapped_operands = [tensor_wrapper.wrap_operand(o) for o in operands]
        if out is not None:
            wrapped_out = tensor_wrapper.wrap_operand(out)

        # The lazy conjugation and qualifier checks are local, so the error (if any) is
        # contributed to the problem spec reduction below instead of being raised here,
        # which makes all processes fail together.
        checked_operands = dict(zip(operand_names, wrapped_operands, strict=True))
        if out is not None:
            checked_operands["out"] = wrapped_out
        local_error: Exception | None = None
        # cuTENSORMp can fuse the PyTorch lazy conjugation of the inputs (with the
        # qualifiers, below), but not that of the addend or out.
        for name, op in checked_operands.items():
            if name not in self._input_operands_names:
                local_error = lazy_conjugation_error(op, name=f"operand {name}")
                if local_error is not None:
                    break

        # Normalize the qualifiers and combine them with the PyTorch lazy conjugation of
        # the CUDA input operands, which cuTENSORMp reads by raw pointer (the copies of
        # CPU operands resolve it). The result is compared across processes.
        try:
            # Copy, so that the user's qualifiers are not modified.
            qualifiers = check_qualifiers(qualifiers, self._num_inputs + 1).copy()
        except (TypeError, ValueError) as e:
            local_error = local_error or e
        else:
            for index, op_name in enumerate(self._input_operands_names):
                if checked_operands[op_name].device != "cuda" or not checked_operands[op_name].is_conjugate:
                    continue
                if qualifiers[index] == Operator.OP_IDENTITY:
                    qualifiers[index] = Operator.OP_CONJ
                elif qualifiers[index] == Operator.OP_CONJ:
                    qualifiers[index] = Operator.OP_IDENTITY
                else:
                    local_error = local_error or ValueError(
                        f"PyTorch lazy conjugation of operand {op_name} is only supported with the "
                        "OP_IDENTITY or OP_CONJ qualifier."
                    )
                    break

        # Name of operands actually passed to the API that aren't None
        # (doesn't include out). This can be a wrong set of arguments
        # (e.g. ("a", "b", "d") for binary contraction), and is used for validation
        # only in _problem_spec_reducer.
        operands_provided: Final[tuple[str, ...]] = tuple(name for name, value in operand_values.items() if value is not None)

        # Prepare CollectiveTensorLayout of every operand (including out if provided)
        # for reduction.
        collective_layouts: dict[str, CollectiveTensorLayout] = {}
        # Device strides of each operand (including out if provided).
        device_strides: dict[str, tuple[int, ...]] = {}

        def create_collective_layout(name, operand):
            # Get the execution device strides. This will be asserted below on the
            # device mirror.
            device_strides[name] = operand.to_strides(distributed_ctx.device_id)
            return CollectiveTensorLayout(operand.shape, device_strides[name])

        collective_layouts = {
            name: create_collective_layout(name, operand) for name, operand in zip(operand_names, wrapped_operands, strict=True)
        }
        if out is not None:
            collective_layouts["out"] = create_collective_layout("out", wrapped_out)

        # See _ProblemSpec.out_meta for why these are the rank-invariant properties of
        # `out`.
        out_meta = None
        if out is not None:
            out_meta = (
                wrapped_out.name,
                wrapped_out.dtype,
                wrapped_out.device_id == wrapped_operands[0].device_id,
            )

        # Copying the distributions is needed to ensure they're all separate objects
        # (i.e. there aren't multiple references to the same object), because each
        # needs to be reduced separately as it applies to its own operand.
        problem_spec = local_error or _ProblemSpec(
            operands_provided=operands_provided,
            cls=self.__class__,
            expr=expr,
            distributions=[d.copy() for d in distributions],
            collective_layouts=collective_layouts,
            shapes=[list(o.shape) for o in wrapped_operands],  # local shapes
            operand_dtypes=[o.dtype for o in wrapped_operands],
            options=_ProblemSpec.Options(checked_options),
            packages=[o.name for o in wrapped_operands],
            memory_spaces=[o.device for o in wrapped_operands],
            device_ids=[o.device_id for o in wrapped_operands],
            out_meta=out_meta,
            qualifiers=qualifiers,
            nranks=nranks,
            rank=rank,
            runtime_device_id=distributed_ctx.device_id,
        )

        if nranks > 1:
            problem_spec = process_group.allreduce_object(problem_spec, op=_problem_spec_reducer)
        else:
            # Ensure we error-check with one rank.
            problem_spec = _problem_spec_reducer(problem_spec, problem_spec)
        if isinstance(problem_spec, Exception):
            # There is an error or inconsistency in the problem spec across processes.
            # Note that since this comes from an allreduce, all processes will have
            # received the same exception.
            raise problem_spec

        inputs, output = problem_spec.inputs, problem_spec.output

        # NOTE: cuTENSORMp has *special* requirements for local strides, see
        # TensorDescriptor docstring for details.
        for name, coll_layout in problem_spec.collective_layouts.items():
            coll_layout.post_reduction()
            if not coll_layout.is_f_contiguous and coll_layout.strides is None:
                raise ValueError(
                    f"Memory layout for {name} must be either: (a) compact Fortran "
                    f"(mode 0 fastest) on all ranks, or (b) same strides on every rank."
                )

        # Bind operand distributions to their global shapes and convert to BlockCyclic.
        # "out" distribution is finalized further below.
        self._distributions: dict[str, BlockCyclic] = {}
        for i, name in enumerate(operand_names):
            dist = problem_spec.distributions[i]
            global_shape = dist._global_shape_reduction_epilogue()
            bound_dist = dist._bind(global_shape, shape=wrapped_operands[i].shape)
            try:
                bc = bound_dist.to(BlockCyclic)
            except NotImplementedError:
                raise ValueError(
                    f"The distribution of operand {name} ({bound_dist}) is not supported by distributed "
                    f"tensor contraction, which requires a distribution compatible with block-cyclic."
                ) from None
            self._distributions[name] = cast(BlockCyclic, bc)

        self.a: DistributedTensor
        self.b: DistributedTensor
        self.c: DistributedTensor | None = None
        self.d: DistributedTensor | None = None
        for op_name, op in zip(operand_names, wrapped_operands, strict=True):
            setattr(self, op_name, op)

        # Record metadata for input operands
        # The problem spec reducer has already checked that all operands on the
        # same process have the same package and device_id.
        self.input_package = wrapped_operands[0].name
        self.input_memory_space = wrapped_operands[0].device
        self.input_device_id = wrapped_operands[0].device_id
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

        self.execution_device_id = distributed_ctx.device_id

        # As long as we restrict a stateful contraction object to be used only by its
        # creating thread (see the Thread Safety section in the class docstring), we
        # can cache `ThreadLocalCudaScopes(...).local` here once on the constructing
        # thread, so that it always resolves to the same per-thread `_Scopes`.
        self._cuda_scopes = ThreadLocalCudaScopes(self.execution_device_id, self.blocking).local
        self._device_scope = self._cuda_scopes.device_scope

        with self._device_scope:
            # Contraction only supports ExecutionCUDA for now, so the factory always
            # returns a StatefulCudaStreamResolver, whose __call__ returns a StreamHolder
            # rather than the protocol's StreamHolder | None. Casting once here lets mypy
            # treat every resolver call as non-optional, so no call site needs a type:
            # ignore or a None check. Relax it if/when CPU execution is added.
            self._stream_resolver = cast(
                StatefulCudaStreamResolver,
                create_stream_resolver_for_stateful_api(
                    operand_package=self.input_package,
                    operand_device_id=self.input_device_id,
                    execution_space="cuda",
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

            def global_operand_wrapper(operand_name):
                if operand_name not in operand_names:
                    return None
                return SimpleNamespace(shape=self._distributions[operand_name]._data_global_shape)

            self.input_modes, self.output_modes, _, size_dict = einsum_parser.parse_elementary_einsum(
                inputs, output, global_operand_wrapper("a"), global_operand_wrapper("b"), global_operand_wrapper("c")
            )[:4]

            if len(self.output_modes) != len(set(self.output_modes)):
                raise ValueError(
                    f"The contraction expression '{expr}' has repeated modes in its output, which is "
                    f"not supported by cuTENSORMp."
                )

            self.global_output_shape = tuple(size_dict[mode] for mode in self.output_modes)
            if self.addend_provided:
                addend_global_shape = self._distributions[self._addend_name]._data_global_shape
                if addend_global_shape != self.global_output_shape:
                    raise ValueError(
                        f"The addend {self._addend_name} and the result don't have the same "
                        f"global shape: {self._addend_name} global shape is {addend_global_shape}, "
                        f"result global shape is {self.global_output_shape}."
                    )
                self._distributions["out"] = self._distributions[self._addend_name]
            else:
                out_dist = problem_spec.distributions[-1]._bind(self.global_output_shape).to(BlockCyclic)
                self._distributions["out"] = cast(BlockCyclic, out_dist)
                if self._distributions["out"].ndim != len(self.global_output_shape):
                    raise ValueError(
                        f"The dimensionality of the output distribution "
                        f"({self._distributions['out'].ndim}) doesn't match the "
                        f"dimensionality of the output ({len(self.global_output_shape)})"
                    )
            self.output_shape = self._distributions["out"].shape(rank)

            # self.out is the output tensor that will be used for the execution
            # self.out_return is the output tensor that will be returned by the
            # execute method
            self.output_provided = out is not None
            self.result_strides: Sequence[int] | None = None

            addend = getattr(self, self._addend_name)
            if self.output_provided:
                result_layout = None
                out = wrapped_out
                if out.name != self.input_package:
                    raise ValueError(f"The output operand out must be a {self.input_package} tensor")
                if out.device_id != self.input_device_id:
                    raise ValueError(
                        f"The output operand out must be on the same device as the input operands: "
                        f"got {out.device_id}, expected {self.input_device_id}."
                    )
                if out.dtype != self.result_data_type:
                    raise ValueError(
                        f"The output operand out must have data type {self.result_data_type} to match the "
                        f"result of the contraction, but got {out.dtype}."
                    )
                if tuple(out.shape) != tuple(self.output_shape):
                    raise ValueError(
                        f"The output operand out has shape {tuple(out.shape)}, which doesn't fit the "
                        f"output distribution on this rank (expected local shape {tuple(self.output_shape)})."
                    )
                self.out_return = out
                if out.device_id == self.execution_device_id:
                    self.out = out
                else:
                    self.out = out.to(self.execution_device_id, stream_holder)
                    if log_debug:
                        self.logger.debug("The output tensor is copied to the execution device: %s.", self.execution_device_id)

                # NOTE: nvmath.tensor logs a warning here if the output modes are
                # repeated, since cuTENSOR then only fills the relevant diagonal
                # elements of `out`. There is nothing to warn about here: cuTENSORMp
                # doesn't support repeated output modes, and such expressions are
                # rejected by the check above.
            else:
                self.out = self.out_return = None

                # Determine the result layout to use
                if checked_options.result_layout == "auto":
                    if self.addend_provided:
                        # Follow the addend layout to satisfy cuTENSOR stride requirements.
                        result_layout = "natural"
                    elif self._supports_optimized_layout:
                        result_layout = "optimized"
                    else:
                        # Optimized layout is binary-only. Unreachable today:
                        # cuTENSORMp only supports binary contraction.
                        raise NotImplementedError
                else:
                    result_layout = checked_options.result_layout
                    if result_layout == "optimized":
                        # Ternary-only guard, kept to mirror nvmath.tensor (see the note on
                        # ``_ElementaryContraction._num_inputs``); no ternary arity
                        # is exposed yet.
                        if not self._supports_optimized_layout:
                            raise ValueError("Optimized result layout is not supported for ternary contraction.")
                        elif self.addend_provided:
                            raise ValueError("Optimized result layout is not supported when an addend is specified.")

                # Compute the result strides based on the result layout
                if result_layout == "optimized":
                    self.result_strides = cutensor_utils.get_optimized_strides(
                        self.input_modes, self.output_modes, self.output_shape
                    )
                    if log_debug:
                        self.logger.debug("The optimized result strides are: %s", self.result_strides)
                elif result_layout in {"C", "F"}:
                    self.result_strides = compute_strides(self.output_shape, order=result_layout)
                elif result_layout == "natural":
                    self.result_strides = addend.strides
                    if not is_contiguous_and_dense(self.output_shape, self.result_strides):
                        raise ValueError(
                            "When output is not specified and an addend is provided, the addend must be contiguous in memory."
                        )
                else:
                    raise AssertionError("Internal Error: Invalid result layout.")

            if self.input_device_id == "cpu":
                # H2D copies must be dense layout with same stride order (see device_strides
                # above); "out" is included when a CPU output was H2D-copied.
                names = list(operand_names) + (["out"] if self.output_provided else [])
                ok = [int(getattr(self, name).strides == device_strides[name]) for name in names]
                ok_arr = np.array(ok, np.int32)
                process_group.allreduce_buffer(ok_arr, op=ReductionOp.MIN)
                # This is an internal error because DistributedTensor H2D is
                # expected to produce these strides (there is no action to report
                # to the user).
                assert all(x == 1 for x in ok_arr), "The CPU operand was not copied to device with the expected memory layout."

            if self.output_provided:
                self._collective_result_layout = problem_spec.collective_layouts["out"]
            elif result_layout == "F":
                # Don't need to do a reduction since we won't pass explicit
                # strides to cuTENSORMp in this case.
                self._collective_result_layout = CollectiveTensorLayout(self.output_shape, self.result_strides)
            elif result_layout == "natural":
                self._collective_result_layout = problem_spec.collective_layouts[self._addend_name]
            else:  # "C" / "optimized"
                # Here we likely need to pass explicit strides to cuTENSORMp and they
                # need to match across ranks. Empty ranks (if any) need to use the
                # strides of non-empty ranks.

                def reducer(l1, l2):
                    # The below exception handling is just future-proofing:
                    # With the current implementation, CollectiveTensorLayout.reduce() won't
                    # raise exceptions (ndim at this point is guaranteed to be the same
                    # across ranks).
                    try:
                        if isinstance(l1, Exception):
                            return l1
                        if isinstance(l2, Exception):
                            return l2
                        return l1.reduce(l2)
                    except Exception as e:
                        return e

                collective_result_layout = CollectiveTensorLayout(self.output_shape, self.result_strides)
                collective_result_layout = process_group.allreduce_object(collective_result_layout, op=reducer)
                if isinstance(collective_result_layout, Exception):
                    raise collective_result_layout

                # NOTE: if the optimized layout is not compatible with cuTENSORMp cross-rank
                # strides requirements, we fall back to compact F and log a warning.
                # Because the optimized layout depends on the local output shape,
                # post_reduction() can raise if the axis order doesn't match across
                # processes, so we only call post_reduction() on a valid cross-rank layout.
                if collective_result_layout.strides is None and not collective_result_layout.is_f_contiguous:
                    if checked_options.result_layout == "auto":
                        # Fall back to compact F, the only layout cuTENSORMp accepts for any
                        # local shape. The decision is made on the allreduced layout, so
                        # every rank takes this branch.
                        self.logger.warning(
                            "The optimized layout for the result produces strides that are neither compact Fortran nor "
                            "matching across processes for this distribution. Falling back to a column-major result. "
                            'Pass result_layout="F" (or an explicit out tensor) to make this layout explicit and '
                            "silence this warning."
                        )
                        result_layout = "F"
                        self.result_strides = compute_strides(self.output_shape, order="F")
                        # No reduction needed for compact F (see the "F" branch above).
                        self._collective_result_layout = CollectiveTensorLayout(self.output_shape, self.result_strides)
                    else:
                        raise ValueError(
                            "For non-compact F layout, cuTENSORMp requires explicit strides that match "
                            "across processes. The result doesn't meet these requirements."
                        )
                else:
                    collective_result_layout.post_reduction()
                    self._collective_result_layout = collective_result_layout

            if self.addend_provided:
                # Check that the addend and the result share the same local memory layout,
                # as required by cuTENSORMp: compact Fortran (mode 0 fastest) on all ranks,
                # or identical explicit strides on all ranks (empty ranks included).
                addend_coll_layout = problem_spec.collective_layouts[self._addend_name]
                if not self.output_provided and result_layout == "F":
                    same_layout = addend_coll_layout.is_f_contiguous
                else:
                    out_coll_layout = self._collective_result_layout
                    same_layout = (addend_coll_layout.is_f_contiguous and out_coll_layout.is_f_contiguous) or (
                        addend_coll_layout.strides == out_coll_layout.strides
                    )
                if not same_layout:
                    if self.output_provided:
                        # Note: result_layout is not used when out is provided; the
                        # result layout is simply `out`'s layout in that case.
                        message = (
                            f"The output operand `out` and the addend {self._addend_name} must "
                            f"have the same local memory layout. Pass `out` with the same memory "
                            f"layout as the addend, e.g. allocate it with the addend's order and "
                            f"strides."
                        )
                    else:
                        # result_layout is "C" or "F" here: "auto" follows the addend layout
                        # ("natural", which cannot fail this check), and explicit
                        # "optimized" is rejected above when an addend is specified.
                        message = (
                            f'The requested result_layout="{result_layout}" is not compatible '
                            f"with the layout of addend {self._addend_name}. "
                            f'Use result_layout="auto" (the default for this operation) to '
                            f"follow the addend's layout, or make the addend "
                            f"{result_layout}-contiguous on all ranks."
                        )
                    raise ValueError(message)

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
            # Create cuTENSORMp handle and problem descriptors
            # ========================================================================
            # Handle wraps the cuTENSORMp library handle. A user-provided handle is
            # never destroyed, otherwise a global handle is created and cached to be
            # reused across operations (to reuse the underlying NCCL (sub)communicators),
            # and destroyed at nvmath.distributed.finalize() time.
            # cuTENSORMp's one-sided alltoallv path (NCCL symmetric windows) is not
            # supported with nvmath-python until the cuTENSORMp API supports
            # per-buffer deregistration, so fail fast if it is enabled via the
            # CUTENSORMP_NCCL_PUTSIGNAL environment variable.
            putsignal = os.environ.get("CUTENSORMP_NCCL_PUTSIGNAL")
            if putsignal is not None and putsignal.lower() in ("1", "true", "on"):
                raise RuntimeError(
                    "cuTENSORMp one-sided alltoallv path (symmetric windows) is not supported with nvmath-python."
                )
            self.handle = Handle(distributed_ctx.nccl_comm, stream_holder, checked_options.handle, logger=self.logger)

            # Build tensor descriptors for the operands (including addend)
            tensor_descs = {}
            for name in operand_names:
                collective_layout = problem_spec.collective_layouts[name]
                tensor_descs[name] = TensorDescriptor.from_tensor_holder(
                    self.handle,
                    getattr(self, name),
                    self._distributions[name],
                    None if collective_layout.is_f_contiguous else collective_layout.strides,
                )

            # The output descriptor comes from the user's tensor or the result metadata.
            if self.out is not None:
                tensor_descs["out"] = TensorDescriptor.from_tensor_holder(
                    self.handle,
                    self.out,
                    self._distributions["out"],
                    None if self._collective_result_layout.is_f_contiguous else self._collective_result_layout.strides,
                )
            else:
                # result_strides is always computed above when no output tensor is provided.
                assert self.result_strides is not None, (  # for mypy
                    "Internal error: the result strides must be set when the output tensor is not provided."
                )
                tensor_descs["out"] = TensorDescriptor(
                    self.handle,
                    self.output_shape,
                    self._distributions["out"],
                    self.result_data_type,
                    self.result_strides,
                    None if self._collective_result_layout.is_f_contiguous else self._collective_result_layout.strides,
                )

            for op_name, tensor_desc in tensor_descs.items():
                if log_debug:
                    self.logger.debug(
                        "The tensor descriptor for operand %s with shape %s, strides %s, dtype %s, "
                        "and distribution %s has been created.",
                        op_name,
                        tensor_desc.shape,
                        tensor_desc.strides,
                        tensor_desc.dtype,
                        self._distributions[op_name],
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
                # Use the qualifiers validated (and compared across processes) by the
                # problem-spec reduction, not this process' raw input.
                qualifiers=problem_spec.qualifiers,
                logger=self.logger,
            )

            # ========================================================================
            # Initialize planning/workspace state
            # ========================================================================
            self.contraction_planned = False
            self._plan_preference = ContractionPlanPreference(self)

            # Workspace lifecycle is managed by `Workspace` (allocate-on-demand,
            # reuse, exception cleanup, stream-ordered free).
            self._device_workspace = Workspace(
                allocator,
                self.logger,
                label="distributed contraction device workspace",
                device_id=self.execution_device_id,
            )

            host_mr = get_pinned_memory_resource(self.execution_device_id)
            self._host_workspace = Workspace(
                host_mr, device_id=self.execution_device_id, logger=self.logger, label="distributed contraction host workspace"
            )

            self.last_compute_event = None
            self.contraction_plan: ContractionPlan | None = None

            if log_info:
                self.logger.info("The %s object has been created.", self.__class__.__name__)

    @classmethod
    def _validate_contraction_preconditions(cls, expr, operands_provided):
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

        # Validate c/d operand consistency with expression type. The ``elif`` branch is
        # the ternary path: dormant today, since cuTENSORMp exposes no ternary
        # contraction.
        if cls._num_inputs == 2:
            if "d" in operands_provided:
                raise ValueError(f"Binary contraction '{expr}' (2 inputs) cannot have a 'd' operand. ")
        elif "c" not in operands_provided:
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

    @utils.precondition(_check_valid_contraction)
    def reset_operands(self, *, a=None, b=None, c=None, d=None, out=None, stream: utils.AnyStream | int | None = None):
        with self._device_scope:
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

            stream_holder = None  # lazy initialization
            log_info = self.logger.isEnabledFor(logging.INFO)
            for op_name, op in zip(["a", "b", "c", "d", "out"], [a, b, c, d, out], strict=False):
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
                if op_name not in self._input_operands_names:
                    check_no_lazy_conjugation(op, name=f"operand {op_name}")
                if op.name != self.input_package:
                    raise ValueError(f"The operand {op_name} must be a {self.input_package} tensor")
                if op.device_id != self.input_device_id:
                    raise ValueError(
                        f"The operand {op_name} must be on the same device "
                        f"as the operands provided during the initialization of the "
                        f"contraction object."
                    )

                # A distributed operand is fully described by its local shard (shape,
                # memory layout and data type) *and* by the block-cyclic distribution
                # mapping it onto the global tensor. The distribution is fixed when the
                # contraction object is created (reset_operands() doesn't accept new
                # distributions), so the new operand must keep the one used during
                # initialization.
                # check_compatible() validates both the distribution and the local shard
                # metadata against the operand tensor descriptor built at initialization.
                # The local-shard metadata is compared in the execution space: for CPU
                # operands that means the strides of the device mirror (see
                # DistributedTensor.to_strides), which are what cuTENSORMp actually
                # reads. The conjugate flag is only checked for operands used in place,
                # since the copy of CPU operands resolves the conjugation.
                #
                # NOTE: unlike nvmath.tensor, no pointer-alignment check is performed here:
                # cutensorMpCreateTensorDescriptor() has no alignment parameter, cuTENSORMp
                # only assumes element-size alignment for user pointers.
                self.contraction_desc.check_compatible(
                    op_name,
                    op,
                    self._distributions[op_name],
                    check_conjugate=op.device_id == self.execution_device_id,
                )

                if op_name == "out":
                    self.out_return = op

                if op.device_id != self.execution_device_id:
                    stream_holder = stream_holder or self._stream_resolver(stream)
                    if op_name == "out" and not self._operands_released:
                        # For out, when memory space mismatches execution space, we always
                        # need to maintain/own a device mirror in self.out:
                        #  1. If release_operands() has been called, self.out is an empty
                        #     wrapper so we need to re-create the device mirror.
                        #  2. If release_operands() has not been called, self.out is always
                        #     a valid wrapper so we can directly reuse it here. (Note: in
                        #     contract(), we retain the device mirror in self.out for
                        #     reuse). No copy is needed as it will only be overwritten
                        #     during contract().
                        if self.out is None or self.out.tensor is None:
                            raise AssertionError("Internal Error: self.out is not a valid wrapper")
                        op = self.out
                    else:
                        # For all other operands, a memcpy is always needed to copy
                        # the input data to the execution space.
                        op = op.to(self.execution_device_id, stream_holder)

                setattr(self, op_name, op)
                if log_info:
                    self.logger.info("operand %s has been reset to the new operand provided.", op_name)
            self._operands_released = False
            return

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
            # Since we have the caller's compatibility guarantee for the inputs, we
            # can leverage the metadata stored during initialization to know if the
            # inputs were on the GPU. If the memory space of the inputs matches the
            # execution space, namely the inputs during initialization resided on
            # the GPU, then we know/expect the newly provided inputs must also
            # reside on the GPU. The TensorHolder wrappers are always alive
            # (release_operands only clears .tensor), so we can unconditionally
            # swap the inner tensor — no wrap_operand() needed.
            if self.input_device_id != "cpu":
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

            # if we are here, it means the inputs were on the CPU
            # so we need to distinguish between the case where the operands
            # were released and the case where they were not released.
            stream_holder = self._stream_resolver(stream)
            if self._operands_released:
                # CPU inputs after release: device mirrors were freed, need re-allocation.
                if a is not None:
                    self.a = tensor_wrapper.wrap_operand(a).to(self.execution_device_id, stream_holder)
                if b is not None:
                    self.b = tensor_wrapper.wrap_operand(b).to(self.execution_device_id, stream_holder)
                if c is not None:
                    self.c = tensor_wrapper.wrap_operand(c).to(self.execution_device_id, stream_holder)
                if d is not None:
                    self.d = tensor_wrapper.wrap_operand(d).to(self.execution_device_id, stream_holder)
                if out is not None:
                    out_wrapped = tensor_wrapper.wrap_operand(out)
                    self.out = out_wrapped.to(self.execution_device_id, stream_holder)
                    self.out_return = out_wrapped
            else:
                # CPU inputs, not released: device mirrors are valid, copy into them.
                if a is not None:
                    self.a.copy_(tensor_wrapper.wrap_operand(a), stream_holder=stream_holder)
                if b is not None:
                    self.b.copy_(tensor_wrapper.wrap_operand(b), stream_holder=stream_holder)
                if c is not None:
                    assert self.c is not None
                    self.c.copy_(tensor_wrapper.wrap_operand(c), stream_holder=stream_holder)
                if d is not None:
                    assert self.d is not None
                    self.d.copy_(tensor_wrapper.wrap_operand(d), stream_holder=stream_holder)
                if out is not None:
                    assert self.out is not None
                    out_wrapped = tensor_wrapper.wrap_operand(out)
                    self.out.copy_(out_wrapped, stream_holder=stream_holder)
                    self.out_return = out_wrapped

            self._operands_released = False

    @utils.precondition(_check_valid_contraction)
    @utils.atomic(_free_plan_resources, method=True)
    def plan(self, *, stream: utils.AnyStream | int | None = None):
        """
        Plan the tensor contraction.

        Args:
            stream: {stream}

        Note:
            The planning phase is not configurable through the distributed API yet:
            cuTENSORMp doesn't offer APIs to set or query plan preference attributes, so
            planning uses the default algorithm and the workspace limits from
            :class:`ContractionOptions`.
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

            scopes = self._cuda_scopes

            # Unlike cuTENSOR, cuTENSORMp planning is *not* host-only, but no compute
            # event is recorded here: planning never touches this object's workspaces
            # (their pointers are passed only to cutensorMpContract), so there is no
            # workspace free to order against it.
            with scopes.launch_scope(stream_holder, timing=log_info, blocking=log_info) as (_, elapsed):
                self.contraction_plan = self._plan_class(
                    self.handle,
                    self.contraction_desc,
                    self._plan_preference,
                    stream_holder,
                )

            if log_info and elapsed.data is not None:
                self.logger.info("The planning phase took %.3f ms to complete.", elapsed.data)

            required_workspace_host_size = self.contraction_plan.required_workspace_host_size
            required_workspace_device_size = self.contraction_plan.required_workspace_device_size
            self._host_workspace.set_size(required_workspace_host_size)
            self._device_workspace.set_size(required_workspace_device_size)
            if log_info:
                self.logger.info(
                    "The required device workspace size for the contraction operation is %s.", required_workspace_device_size
                )
                if required_workspace_host_size > 0:
                    self.logger.info(
                        "The required host workspace size for the contraction operation is %s.", required_workspace_host_size
                    )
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

            # The buffer to be used for cutensorMp execution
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

                # NOTE: nvmath.tensor checks here that the pointer alignment of the
                # newly allocated output buffer meets the alignment declared in its
                # cuTENSOR tensor descriptor. There is no such check here because
                # cutensorMpCreateTensorDescriptor has no alignment parameter:
                # cuTENSORMp only assumes element-size alignment for user pointers.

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

            with (
                self._device_workspace.allocate_perhaps(
                    stream_holder, get_last_event=lambda: self.last_compute_event
                ) as device_ws,
                self._host_workspace.allocate_perhaps(stream_holder, get_last_event=lambda: self.last_compute_event) as host_ws,
            ):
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
                        host_ws,
                        device_ws,
                        stream_holder,
                    )

                if release_workspace:
                    device_ws.release(self.last_compute_event)
                    host_ws.release(self.last_compute_event)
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
                    # release the output tensor as the ownership is transferred
                    # to the caller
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
                self._device_workspace.release(self.last_compute_event)
                self._host_workspace.release(self.last_compute_event)
                self.last_compute_event = None

                self._free_plan_resources()

                # Unlike nvmath.tensor, dropping this reference destroys nothing:
                # the Handle wrapper owns no finalizer. A cached handle belongs to
                # the nvmath.distributed runtime and is destroyed by finalize()
                # (see _internal/caching.py), and a user-provided handle is never
                # destroyed by nvmath-python.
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
    Create a stateful object encapsulating the specified distributed binary tensor
    contraction :math:`\\alpha a @ b + \\beta c` and the required resources to perform the
    operation.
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
        expr: {expr}

        a: {a}

        b: {b}

        c: {addend}

        distributions: {distributions}

        out: {out}

        qualifiers: {qualifiers}

        stream: {stream}

        options: {options}

    Semantics:
        The einsum expression describes the contraction of the global tensors, while each
        process passes only the local part of every operand; how each operand and the
        result are spread across processes is specified by `distributions`. Likewise,
        :meth:`execute` returns the local part of the global result on the calling
        process.

    Thread Safety:
        A :class:`BinaryContraction` instance should only be used by its creating thread; it
        is not safe to use concurrently from multiple threads.

    Collective semantics:
        Every process of the distributed context must create the object and call
        :meth:`plan` and :meth:`execute` with a consistent problem specification (same
        einsum expression, operand positions, options and number of processes), as the
        contraction redistributes data across processes. Calling these methods on a
        subset of the processes, or with an inconsistent specification, results in an
        error on every process or, for calls issued in a different order, a hang.

    .. note::
        PyTorch lazy conjugation (e.g., ``a.conj()``) is supported for operands `a` and
        `b`, but not for the addend `c` or `out`. Other lazy flags must be resolved by
        the caller (see :ref:`pytorch-lazy-flags`).

    .. seealso::
        :meth:`plan`, :meth:`reset_operands`, :meth:`release_operands`, :meth:`execute`

        :ref:`NCCL communicator splits <distributed-nccl-communicator-splits>`

    {dtype_compute_support}

    Examples:

        >>> import numpy as np
        >>> import nvmath.distributed
        >>> from nvmath.distributed.distribution import BlockCyclic, ProcessGrid

        Get process group used to initialize nvmath.distributed (for information on
        initializing ``nvmath.distributed``, you can refer to the documentation or to the
        binary contraction examples in `nvmath/examples/distributed/tensor/contraction
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/tensor/contraction>`_):

        >>> process_group = nvmath.distributed.get_context().process_group

        Get my process rank and the number of processes:

        >>> rank = process_group.rank
        >>> nranks = process_group.nranks

        We will define a binary tensor contraction. Every operand is distributed on
        its first mode across the processes, in blocks of 4 elements, while the other
        modes are held by every process:

        >>> distribution = BlockCyclic(ProcessGrid(shape=(nranks, 1)), block_sizes=(4, 4))

        Create the local parts of two 2-D float64 ndarrays on the CPU. Since the einsum
        expression refers to the global tensors, the arrays passed on each process have
        the local shape implied by the distribution:

        >>> M, N, K = 128, 128, 128
        >>> a_shape = distribution.shape(rank, (M, K))
        >>> b_shape = distribution.shape(rank, (K, N))
        >>> a = np.random.rand(*a_shape)
        >>> b = np.random.rand(*b_shape)

        Create a BinaryContraction object encapsulating the problem specification above.
        The last distribution in the list distributes the result:

        >>> distributions = [distribution, distribution, distribution]
        >>> contraction = nvmath.distributed.tensor.BinaryContraction(
        ...     "ij,jk->ik", a, b, distributions=distributions
        ... )

        Options can be provided above to control the behavior of the operation using the
        `options` argument (see :class:`ContractionOptions`).

        Next, plan the operation. Optionally, preferences can
        be specified for planning:

        >>> contraction.plan()

        Now execute the binary tensor contraction, and obtain the local part of the
        result on this process as a NumPy ndarray.

        >>> r1 = contraction.execute()
        >>> assert r1.shape == distribution.shape(rank, (M, N))

        Finally, free the object's resources. To avoid having to explicitly make this
        call, it's recommended to use the BinaryContraction object as a context manager
        as shown below, if possible.

        >>> contraction.free()

        Note that all :class:`BinaryContraction` methods execute on the current
        stream by default. Alternatively, the `stream` argument can be used to run a
        method on a specified stream.

        Let's now look at the same problem with CuPy ndarrays on the GPU.

        Create the local parts of two 2-D float64 CuPy ndarrays on the GPU:

        >>> device_id = nvmath.distributed.get_context().device_id
        >>> import cupy as cp
        >>> with cp.cuda.Device(device_id):
        ...     a = cp.random.rand(*a_shape)
        ...     b = cp.random.rand(*b_shape)

        Create a BinaryContraction object encapsulating the problem specification
        described earlier and use it as a context manager.

        >>> with nvmath.distributed.tensor.BinaryContraction(
        ...     "ij,jk->ik", a, b, distributions=distributions
        ... ) as contraction:
        ...     contraction.plan()
        ...
        ...     # Execute the operation to get the first result.
        ...     r1 = contraction.execute()
        ...
        ...     # Update operands 'a' and 'b' in-place (see reset_operands() for an
        ...     # alternative).
        ...     with cp.cuda.Device(device_id):
        ...         a[...] = cp.random.rand(*a_shape)
        ...         b[...] = cp.random.rand(*b_shape)
        ...
        ...     # Execute the operation to get the new result.
        ...     r2 = contraction.execute()

        All the resources used by the object are released at the end of the block.

        Further examples can be found in the
        `nvmath/examples/distributed/tensor/contraction
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/tensor/contraction>`_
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
        distributions: Sequence[Distribution],
        out=None,
        qualifiers=None,
        stream: utils.AnyStream | int | None = None,
        options: ContractionOptions | dict[str, Any] | None = None,
    ):
        super().__init__(
            expr, a, b, c=c, distributions=distributions, out=out, qualifiers=qualifiers, stream=stream, options=options
        )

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
    def _execute_contraction(plan, alpha, beta, a, b, c, d, out, host_workspace, device_workspace, stream_holder) -> None:
        # d is unused for a binary contraction (accepted to keep a uniform hook signature).
        plan.execute(alpha, beta, a, b, c if c is not None else out, out, host_workspace, device_workspace, stream_holder)

    def reset_operands(self, *, a=None, b=None, c=None, out=None, stream: utils.AnyStream | int | None = None):
        """
        Reset one or more operands held by this :class:`BinaryContraction` instance.

        Args:
            a: {a}

            b: {b}

            c: {addend}

            out: {out}

            stream: {stream}

        {reset_operands_semantics}

        Examples:

            >>> import cupy as cp
            >>> import nvmath.distributed
            >>> from nvmath.distributed.distribution import BlockCyclic, ProcessGrid

            Get process group used to initialize nvmath.distributed (for information on
            initializing ``nvmath.distributed``, you can refer to the documentation or to
            the binary contraction examples in
            `nvmath/examples/distributed/tensor/contraction
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/tensor/contraction>`_):

            >>> process_group = nvmath.distributed.get_context().process_group

            Get my process rank and the number of processes:

            >>> rank = process_group.rank
            >>> nranks = process_group.nranks

            Distribute the first mode of every operand across the processes in blocks of
            4 elements:

            >>> process_grid = ProcessGrid(shape=(nranks, 1))
            >>> distribution = BlockCyclic(process_grid, block_sizes=(4, 4))

            Create the local parts of two 2-D float64 ndarrays on the GPU:

            >>> M, N, K = 128, 128, 256
            >>> a_shape = distribution.shape(rank, (M, K))
            >>> b_shape = distribution.shape(rank, (K, N))
            >>> device_id = nvmath.distributed.get_context().device_id
            >>> with cp.cuda.Device(device_id):
            ...     a = cp.random.rand(*a_shape)
            ...     b = cp.random.rand(*b_shape)

            Create a binary contraction object as a context manager.

            >>> distributions = [distribution, distribution, distribution]
            >>> with nvmath.distributed.tensor.BinaryContraction(
            ...     "ij,jk->ik", a, b, distributions=distributions
            ... ) as contraction:
            ...     # Plan the operation.
            ...     contraction.plan()
            ...
            ...     # Execute the contraction to get the first result.
            ...     r1 = contraction.execute()
            ...
            ...     # Reset the operands to new CuPy ndarrays.
            ...     with cp.cuda.Device(device_id):
            ...         a1 = cp.random.rand(*a_shape)
            ...         b1 = cp.random.rand(*b_shape)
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
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/tensor/contraction/example06_stateful_inplace.py>`_.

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
def binary_contraction(
    expr,
    a,
    b,
    *,
    c=None,
    distributions: Sequence[Distribution],
    alpha=1.0,
    beta=None,
    out=None,
    qualifiers=None,
    stream: utils.AnyStream | int | None = None,
    options: ContractionOptions | dict[str, Any] | None = None,
):
    """
    Evaluate the Einstein summation convention for a distributed binary contraction on the
    operands. The einsum expression refers to the global operands: each process passes the
    local part of every operand, and the result is the local part of the global result on
    the calling process.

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

        distributions: {distributions}

        alpha: {alpha}

        beta: {beta}

        out: {out}

        qualifiers: {qualifiers}

        stream: {stream}

        options: {options}

    Returns:
        {result}

    .. seealso::
        :class:`BinaryContraction`, :class:`ContractionOptions`

        :ref:`NCCL communicator splits <distributed-nccl-communicator-splits>`

        For tensor network contraction with arbitrary number of operands including
        contraction path finding, see cuQuantum:

        - :external+cuquantum:py:func:`cuquantum.tensornet.contract`
        - :external+cuquantum:py:class:`cuquantum.tensornet.Network`

    {dtype_compute_support}

    Examples:

        >>> import cupy as cp
        >>> import nvmath.distributed
        >>> from nvmath.distributed.distribution import BlockCyclic, ProcessGrid

        Get process group used to initialize nvmath.distributed (for information on
        initializing ``nvmath.distributed``, you can refer to the documentation or to the
        binary contraction examples in `nvmath/examples/distributed/tensor/contraction
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/tensor/contraction>`_):

        >>> process_group = nvmath.distributed.get_context().process_group

        Get my process rank and the number of processes:

        >>> rank = process_group.rank
        >>> nranks = process_group.nranks

        Distribute the first mode of every operand across the processes in blocks of 4
        elements (the process grid is 4-D to match the operands below):

        >>> distribution = BlockCyclic(
        ...     ProcessGrid(shape=(nranks, 1, 1, 1)), block_sizes=(4, 4, 4, 4)
        ... )

        Create the local parts of three float32 ndarrays on the GPU:

        >>> M, N = 32, 64
        >>> a_shape = distribution.shape(rank, (M, M, N, N))
        >>> b_shape = distribution.shape(rank, (N, N, N, N))
        >>> c_shape = distribution.shape(rank, (M, M, N, N))
        >>> device_id = nvmath.distributed.get_context().device_id
        >>> with cp.cuda.Device(device_id):
        ...     a = cp.random.rand(*a_shape, dtype=cp.float32)
        ...     b = cp.random.rand(*b_shape, dtype=cp.float32)
        ...     c = cp.random.rand(*c_shape, dtype=cp.float32)

        Perform the global operation :math:`\\alpha \\sum a[i,j,k,l] * b[k,l,m,n] +
        \\beta c[i,j,m,n]` using :func:`binary_contraction`. The result `r` is the local
        part of the result on this process and is also a CuPy float32 ndarray:

        >>> distributions = [distribution, distribution, distribution]
        >>> r = nvmath.distributed.tensor.binary_contraction(
        ...     "ijkl,klmn->ijmn",
        ...     a,
        ...     b,
        ...     c=c,
        ...     distributions=distributions,
        ...     alpha=1.23,
        ...     beta=0.74,
        ... )
        >>> assert r.shape == c_shape

        The result above is the same as applying the einsum expression to the global
        operands (that is, to the operands gathered on a single process) and then
        distributing the result as specified in `distributions`.

        Options can be provided to customize the operation:

        >>> compute_type = nvmath.distributed.tensor.ComputeDesc.COMPUTE_3XTF32()
        >>> o = nvmath.distributed.tensor.ContractionOptions(compute_type=compute_type)
        >>> r = nvmath.distributed.tensor.binary_contraction(
        ...     "ijkl,klmn->ijmn", a, b, distributions=distributions, options=o
        ... )

        See `ContractionOptions` for the complete list of available options.

        The package current stream is used by default, but a stream can be explicitly
        provided to the binary contraction operation. This can be done if the operands
        are computed on a different stream, for example:

        >>> with cp.cuda.Device(device_id):
        ...     s = cp.cuda.Stream()
        ...     with s:
        ...         a = cp.random.rand(*a_shape, dtype=cp.float32)
        ...         b = cp.random.rand(*b_shape, dtype=cp.float32)
        >>> r = nvmath.distributed.tensor.binary_contraction(
        ...     "ijkl,klmn->ijmn", a, b, distributions=distributions, stream=s
        ... )

        The operation above runs on stream `s` and is ordered with respect to the input
        computation.

        Create the local parts of the operands as NumPy ndarrays on the CPU.

        >>> import numpy as np
        >>> a = np.random.rand(*a_shape).astype(np.float32)
        >>> b = np.random.rand(*b_shape).astype(np.float32)

        Provide the NumPy ndarrays to :func:`binary_contraction`, with the result
        also being a NumPy ndarray:

        >>> r = nvmath.distributed.tensor.binary_contraction(
        ...     "ijkl,klmn->ijmn", a, b, distributions=distributions
        ... )

    Notes:
        - This function is a convenience wrapper around :class:`BinaryContraction` and is
          specifically meant for *single* use.

        - Like the stateful API, this function is collective: all processes of the
          distributed context must call it with a consistent problem specification.

    Further examples can be found in the
    `nvmath/examples/distributed/tensor/contraction
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/tensor/contraction>`_
    directory.
    """
    if c is None and beta is not None:
        raise ValueError("beta can only be set if c is specified in a binary contraction")
    elif c is not None and beta is None:
        raise ValueError("beta must be set when c is specified in a binary contraction")
    with BinaryContraction(
        expr, a, b, c=c, distributions=distributions, out=out, qualifiers=qualifiers, stream=stream, options=options
    ) as contraction:
        contraction.plan(stream=stream)
        out = contraction.execute(alpha=alpha, beta=beta, stream=stream)
    return out
