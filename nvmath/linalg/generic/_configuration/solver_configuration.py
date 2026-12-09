# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

__all__ = ["DirectSolverOptions", "FactorizeInfo"]

import dataclasses

import numpy as np

from nvmath._internal.status_info import StatusInfo
from nvmath._internal.templates import StatefulAPIOptions
from nvmath.internal import utils
from nvmath.internal.package_ifc import AnyStream


@utils.docstring_decorator(utils.COMMON_SHARED_DOC_MAP, skip_missing=True)
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class DirectSolverOptions(StatefulAPIOptions):
    """A data class for providing options to :func:`~nvmath.linalg.direct_solver` and
    :class:`DirectSolver`.

    Attributes:
        handle: If ``None`` (the default), the required library handle will be created
            automatically for the computation. If users wish to manage the library
            handle themselves, they may provide a **cuSOLVER** handle, which will be
            used unless the execution is dispatched to cuBLAS, which happens only for
            an LU-based linear equation solver on batched operands.
            In this case, a cuBLAS handle will be created.

        blocking: A flag specifying the behavior of the stream-ordered functions and
            methods. When ``blocking`` is `True`, the stream-ordered methods do not return
            until the operation is complete. When ``blocking`` is ``"auto"``, the methods
            may execute asynchronously when the inputs are on the GPU, depending on the
            problem specification and runtime conditions. The stream-ordered methods always
            block when the operands are on the CPU to ensure that the user doesn't
            inadvertently use the result before it becomes available. The default is
            ``"auto"``.

        allocator: {allocator}

        logger: Python Logger object. The root logger will be used if a
            logger object is not provided.

        inplace_a: Whether the factorization overwrites the input left-hand side
            matrix ``a`` with its factors. LU writes the combined L and U factors over
            the whole matrix, while Cholesky and Bunch-Kaufman write only the triangle
            named by the ``uplo`` of the qualifier and leave the other one untouched.
            The default is ``False``.

            .. experimental:: attribute

        inplace_b: Whether the solve overwrites the input right-hand side ``b``
            with the solution ``x``. The default is ``False``.

            .. experimental:: attribute

    .. seealso::
        :func:`~nvmath.linalg.direct_solver`, :class:`~nvmath.linalg.DirectSolver`.

    """

    handle: int | None = None
    inplace_a: bool = False
    inplace_b: bool = False


FACTORIZE_INFO_DOCUMENTATION = {
    "nonzero_status": """\
Refer to the documentation for the corresponding library factorization routine to
interpret nonzero status values.""".replace("\n", " "),
    "stream": """\
Provide the CUDA stream to use for retrieving the factorization status. The stream must
match the device and package of the operands on which factorization was performed.
Acceptable inputs include ``cudaStream_t`` (as Python :class:`int`),
:class:`cuda.core.Stream` for NumPy operands, :class:`cupy.cuda.Stream` for CuPy
operands, and :class:`torch.cuda.Stream` for PyTorch operands. If a stream is not
provided, the current stream from the operand package used for factorization will be
used. See :ref:`stream-semantics-guide` for more details on stream handling.""".replace("\n", " "),
}


@utils.docstring_decorator(FACTORIZE_INFO_DOCUMENTATION)
class FactorizeInfo(StatusInfo):
    """Factorization status returned by :meth:`~nvmath.linalg.DirectSolver.factorize`.

    Use :meth:`get_value` to inspect the status or :meth:`raise_if_failed` to
    check whether factorization succeeded. Instances of this class cannot be
    created directly.
    """

    __slots__ = ()

    _operation_name = "Factorization"

    def get_value(self, *, stream: AnyStream | int | None = None) -> np.ndarray:
        """Retrieve the factorization status.

        Args:
            stream: {stream}

        Returns:
            A read-only NumPy array containing the status for each factorization.
            A value of zero indicates success, while a nonzero value indicates
            failure.

        .. note::

            When retrieving status on a different stream from the factorization,
            users must establish the appropriate stream ordering. The first call
            waits for status retrieval to complete. Later calls return the previously
            retrieved result immediately and do not use ``stream``.

        .. note::

            {nonzero_status}
        """
        return super().get_value(stream=stream)

    def raise_if_failed(self, *, stream: AnyStream | int | None = None) -> None:
        """Check the factorization status and raise if factorization failed.

        Args:
            stream: {stream}

        .. note::

            When checking status on a different stream from the factorization,
            users must establish the appropriate stream ordering. The first status
            check waits for retrieval to complete. Later checks use the previously
            retrieved result and do not use ``stream``.

        .. note::

            {nonzero_status}
        """
        super().raise_if_failed(stream=stream)
