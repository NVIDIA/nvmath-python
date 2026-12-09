# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Options for the generic matrix multiplication APIs."""

import dataclasses

from nvmath._internal.templates import StatefulAPIOptions
from nvmath.internal import utils


@utils.docstring_decorator(utils.COMMON_SHARED_DOC_MAP, skip_missing=True)
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class MatmulOptions(StatefulAPIOptions):
    """A dataclass for providing options to a :class:`Matmul` object.

    Attributes:
        allocator: {allocator}

        blocking: A flag specifying the behavior of the stream-ordered functions and
            methods. When ``blocking`` is `True`, the stream-ordered methods do not return
            until the operation is complete. When ``blocking`` is ``"auto"``, the methods
            return immediately when the inputs are on the GPU. The stream-ordered methods
            always block when the operands are on the CPU to ensure that the user doesn't
            inadvertently use the result before it becomes available. The default is
            ``"auto"``.

        inplace: Whether the matrix multiplication is performed in-place (operand C is
            overwritten).

            .. experimental:: attribute

        logger: Python Logger object. The root logger will be used if a
            logger object is not provided.
    """

    inplace: bool = False
