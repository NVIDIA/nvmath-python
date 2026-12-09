# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = [
    "ContractionOptions",
]


from dataclasses import dataclass
from logging import Logger
from typing import Literal

from nvmath._internal.workspace import WorkspaceAllocator
from nvmath.bindings import cutensorMp
from nvmath.internal import utils

# Not exported in __all__: cuTENSORMp plan preferences don't expose an algorithm
# selection knob yet (see ContractionPlanPreference), so users have nothing to select
# here. The alias is kept for the future.
ContractionAlgo = cutensorMp.Algo


@utils.docstring_decorator(utils.COMMON_SHARED_DOC_MAP, skip_missing=True)
@dataclass
class ContractionOptions:
    """
    A data class for providing options to the :class:`BinaryContraction` object
    or the wrapper function :func:`binary_contraction`.

    Attributes:
        compute_type: The compute type to use for the contraction.
            See :class:`~nvmath.distributed.tensor.ComputeDesc` for available compute types.

        logger (logging.Logger): Python Logger object. The root logger will be used if a
            logger object is not provided.

        blocking: A flag specifying the behavior of the execution functions and methods,
            such as :func:`binary_contraction` and :meth:`BinaryContraction.execute`.
            When ``blocking`` is `True`, the execution methods do not return until the
            operation is complete. When
            ``blocking`` is ``"auto"``, the methods return immediately when the input tensor
            is on the GPU. The execution methods always block when the input tensor is
            on the CPU to ensure that the user doesn't inadvertently use the result
            before it becomes available. The default is ``"auto"``.

        handle: cuTENSORMp library handle. A global handle will be created and cached
            if one is not provided, and reused across nvmath.distributed.tensor operations
            (reusing it also reuses the NCCL sub-communicators that cuTENSORMp derives
            from the parent communicator).
            The communicator used by nvmath-python is always the NCCL communicator of the
            ``nvmath.distributed`` runtime on this process.
            NOTE: if provided, this handle must be associated with the same device, and
            with a communicator spanning the same processes in the same rank order, as the
            ``nvmath.distributed`` runtime on this process. User-provided handles are never
            destroyed by nvmath-python; their lifetime is the user's responsibility.

        allocator: {allocator}

        memory_limit: Maximum device memory available to the contraction operation.
            It can be specified as a value (with optional suffix like K[iB], M[iB],
            G[iB]) or as a percentage. The default is 80% of the device memory.

        result_layout: The layout policy to use for the result: ``"auto"`` (default),
            ``"C"`` (row-major), ``"F"`` (column-major), or ``"optimized"``.
            With ``"auto"``, cuTENSORMp execution requirements take precedence. When
            those requirements permit, an optimized layout is chosen for this
            contraction; otherwise, a compatible fallback layout is used (see the
            note below for the fallback applied to the result).
            With an addend operand, ``"auto"`` follows the layout of the addend.
            With ``"optimized"``, strides are chosen directly from the contraction
            expression and operand shapes to improve performance for this operation.
            The chosen layout is local to this contraction and may not be optimal for
            later operations that consume the result. This option is ignored if the
            output operand is explicitly provided.

    .. note::

        - optimized ``result_layout`` currently only supports binary contraction via
          :func:`binary_contraction` and :class:`BinaryContraction` when the addend
          ``c`` is not specified.
        - cuTENSORMp requires the local strides of each operand, the result included,
          to be either compact Fortran on every process, or explicit strides that are
          identical on all processes. Since the optimized layout is derived from the
          local shape of the output, an uneven distribution can yield per-process
          result strides that don't meet this requirement. Only the result can fall
          back to a compatible layout: with ``result_layout="auto"`` it falls back to
          a column-major result and logs a warning, while an explicit
          ``result_layout`` raises an error in this case.
        - cuTENSOR may require the addend and output operands to have the same strides.
          When an addend operand is provided, explicitly specifying ``result_layout``
          to ``"C"`` or ``"F"`` may therefore fail at runtime if that layout is
          incompatible with the addend. This constraint depends on the cuTENSOR
          library version.

    .. seealso::
        For supported compute types by data type, refer to the cuTENSOR documentation
        (cuTENSORMp is built on top of cuTENSOR):

        * `Binary contraction <https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcreatecontraction>`_

    """

    compute_type: int | None = None
    logger: Logger | None = None
    blocking: Literal[True, "auto"] = "auto"
    handle: int | None = None
    allocator: WorkspaceAllocator | None = None
    memory_limit: int | str | None = r"80%"
    result_layout: Literal["auto", "C", "F", "optimized"] = "auto"

    def __post_init__(self):
        if self.blocking not in (True, "auto"):
            raise ValueError("The value specified for 'blocking' must be either True or 'auto'.")
        if self.result_layout not in ("auto", "C", "F", "optimized"):
            raise ValueError("The value specified for 'result_layout' must be either 'auto', 'C', 'F', or 'optimized'.")
