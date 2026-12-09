# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["RedistributeOptions"]

from collections.abc import Sequence
from dataclasses import dataclass
from logging import Logger
from typing import Literal


@dataclass
class RedistributeOptions:
    """
    A data class for providing options to the :class:`Redistribute` object and the wrapper
    function :func:`redistribute`.

    Attributes:
        logger (logging.Logger): Python Logger object. The root logger will be used if a
            logger object is not provided.

        blocking: A flag specifying the behavior of the execution functions and methods,
            such as :func:`redistribute` and :meth:`Redistribute.execute`. When ``blocking``
            is `True`, the execution methods do not return until the operation is complete.
            When ``blocking`` is ``"auto"``, the methods return immediately when the input
            tensor is on the GPU. The execution methods always block when the input tensor
            is on the CPU to ensure that the user doesn't inadvertently use the result
            before it becomes available. The default is ``"auto"``.

        result_layout: The memory layout of the result: ``"auto"`` (default),
            ``"C"`` (row-major), ``"F"`` (column-major), or explicit axis order
            (fastest axis first). When ``"auto"`` is specified, the result has the
            same layout as the input operand. When the input and output distributions
            are compatible with ``BlockCyclic`` and NCCL is initialized, the result
            may use a different axis order from the input, and if the result is
            non-Fortran, it must have identical local strides across non-empty ranks.

            .. versionadded:: 1.1

    .. seealso::
        :class:`Redistribute` and :func:`redistribute`.
    """

    logger: Logger | None = None
    blocking: Literal[True, "auto"] = "auto"
    result_layout: Literal["auto", "C", "F"] | Sequence[int] = "auto"

    def __post_init__(self):
        if self.blocking not in (True, "auto"):
            raise ValueError("The value specified for 'blocking' must be either True or 'auto'.")
        if self.result_layout not in ("auto", "C", "F"):
            if not isinstance(self.result_layout, Sequence) or isinstance(self.result_layout, str):
                raise ValueError(
                    f"The value specified for 'result_layout' must be 'auto', 'C', 'F', or a "
                    f"sequence of non-negative ints, got {self.result_layout}"
                )
            for x in self.result_layout:
                if not isinstance(x, int) or x < 0:
                    raise ValueError(
                        f"result_layout as axis order must be a list of non-negative ints, got {self.result_layout}"
                    )
            self.result_layout = tuple(self.result_layout)
