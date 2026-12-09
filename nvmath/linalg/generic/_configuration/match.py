# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Matrix multiplication function selection and matching for BLAS operations.

This module provides functionality to select and configure the appropriate BLAS matrix
multiplication functions based on matrix qualifiers, batch traits, and execution context.
It supports both CPU (NVPL) and GPU (cuBLAS) backends and handles various matrix types
including general, symmetric, hermitian, triangular, and diagonal matrices.
"""

import logging
import typing

import numpy as np

import nvmath.bindings.cublas as cublas
from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal.templates import ExecutionCPU, ExecutionCUDA
from nvmath._internal.utils import LoggerLike
from nvmath._utils import LibraryPropertyType
from nvmath.internal import tensor_wrapper, typemaps, utils
from nvmath.linalg._internal.batch import BatchTraits
from nvmath.linalg._internal.layout import BLASMMTraitsView
from nvmath.linalg.qualifiers import (
    DiagonalMatrixQualifier,
    GeneralMatrixQualifier,
    HermitianMatrixQualifier,
    MatrixQualifier,
    SymmetricMatrixQualifier,
    TriangularMatrixQualifier,
)

from .wrap import (
    cublas_enum_mapper,
    cublas_mm_function,
    nvpl_enum_mapper,
    nvpl_mm_function,
)

"""A matmul function returned by this module."""
WrappedMMFunction: typing.TypeAlias = typing.Callable[
    [
        tensor_wrapper.TensorHolder,
        tensor_wrapper.TensorHolder,
        tensor_wrapper.TensorHolder,
        utils.StreamHolder | None,
    ],
    None,
]

"""A grouped matmul function returned by this module."""
WrappedGroupMMFunction: typing.TypeAlias = typing.Callable[
    [
        int,
        int,
        int,
        np.ndarray,
        np.ndarray,
        utils.StreamHolder | None,
    ],
    None,
]

"""A function which returns a BLAS implementation's matching matmul function."""
MMFunctionGetter: typing.TypeAlias = typing.Callable[
    [
        ExecutionCUDA | ExecutionCPU,
        typemaps.cudaDataType,
        str,
        LoggerLike,
        typing.Literal["", "stride", "group"],
        bool,
    ],
    typing.Callable,
]

"""The largest value representable by a 32-bit signed integer (the LP64 interface limit)."""
_INT32_MAX = np.iinfo(np.int32).max


def _resolve_ilp64(candidate_values: typing.Iterable[int]) -> bool:
    """Return true if ILP64 should be selected.

    The ILP64 interface is selected only when some quantity that will be passed to the BLAS
    integer parameters exceeds the 32-bit (LP64) limit.
    """
    return any(v > _INT32_MAX for v in candidate_values)


def _integer_candidates(
    mm_traits: BLASMMTraitsView,
    batch_traits: typing.Iterable[BatchTraits],
) -> typing.Iterator[int]:
    """Yield the integer quantities that will be passed to the BLAS integer parameters.

    This is deliberately conservative: it yields every dimension, stride, and batch count
    that a matmul in this configuration might pass, even if a specific BLAS call omits some
    of them (e.g. strides are unused when the batch count is one). Over-yielding can only
    cause ``"auto"`` to pick the ILP64 interface when LP64 would have sufficed, which is
    harmless. Values that are not applicable to this configuration (e.g. ``K`` for a
    diagonal matmul) are None and skipped.
    """
    # This is a lazy generator, so it does no work unless drained; _resolve_ilp64 only
    # drains it for "auto", so the candidates are never gathered for an explicit 32 or 64.
    for extent in (mm_traits.M, mm_traits.N, mm_traits.K):
        # K is None for a diagonal matmul; skip dimensions that do not apply.
        if extent is not None:
            yield extent
    for layout_traits in (mm_traits.a_layout_traits, mm_traits.b_layout_traits, mm_traits.c_layout_traits):
        # A leading dimension passed to BLAS is always 1 or one of the operand's strides, so
        # gathering the raw shape and strides is a safe superset of the leading dimensions
        # that avoids BLASMatrixTraits.ld, which is undefined for e.g. vector operands.
        yield from layout_traits.shape
        yield from layout_traits.strides
    for b in batch_traits:
        yield b.stride
        yield b.count


def select_blas_mm_function(
    batch_traits: tuple[BatchTraits, BatchTraits, BatchTraits],
    mm_traits: BLASMMTraitsView,
    qualifiers: MatrixQualifier,
    logger: LoggerLike,
    execution: ExecutionCUDA | ExecutionCPU,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> tuple[WrappedMMFunction, str]:
    """Return a matrix multiplication function which matches the provided arguments."""

    ilp64 = _resolve_ilp64(_integer_candidates(mm_traits, batch_traits))

    # At this level, we only select the appropriate library
    match execution:
        case ExecutionCPU():
            mm_function_getter = nvpl_mm_function
            mm_enum_mapper = nvpl_enum_mapper
            # NOTE: the BLAS APIs take values for real alpha/beta, pointers for complex
            scalars_by_address = mm_traits.a_layout_traits.dtype.name.startswith("CUDA_C")
        case ExecutionCUDA():
            mm_function_getter = cublas_mm_function
            mm_enum_mapper = cublas_enum_mapper
            scalars_by_address = True
        case _:
            raise ValueError("Only ExectionCUDA and ExecutionCPU are supported.")

    return _select_blas_mm_function_from_qualifiers(
        batch_traits,
        mm_traits,
        qualifiers,
        logger,
        execution,
        mm_function_getter,
        mm_enum_mapper,
        ilp64,
        scalars_by_address,
        alpha,
        beta,
    )


def _select_blas_mm_function_from_qualifiers(
    batch_traits: tuple[BatchTraits, BatchTraits, BatchTraits],
    mm_traits: BLASMMTraitsView,
    qualifiers: MatrixQualifier,
    logger: LoggerLike,
    execution: ExecutionCUDA | ExecutionCPU,
    mm_function_getter: MMFunctionGetter,
    mm_enum_mapper: typing.Callable,
    ilp64: bool,
    scalars_by_address: bool,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> tuple[WrappedMMFunction, str]:
    """Match and wrap a matrix multiplication function based on the provided arguments."""
    # NOTE: The parameters of this function are only the operands that will be resettable by
    # reset_operands(); the rest of the parameters should be unchanged by reset_operands.
    # Therefore we can amortize the cost of those bits.

    # Scalar storage is stable for the matmul's lifetime, so caching
    # it avoids looking up the address on every call.
    # Real CPU BLAS scalars are passed by value and must be re-read
    # at execution because both reset paths update them in place.
    if scalars_by_address:
        alpha_address = get_numpy_ndarray_ptr(alpha)
        beta_address = get_numpy_ndarray_ptr(beta)

        def get_alpha():
            return alpha_address

        def get_beta():
            return beta_address
    else:

        def get_alpha():
            return alpha[0]

        def get_beta():
            return beta[0]

    batchCount = max(b.count for b in batch_traits)
    if batchCount >= 0 and GeneralMatrixQualifier.is_valid(qualifiers):
        operationA = mm_traits.a_layout_traits.operation
        operationB = mm_traits.b_layout_traits.operation
        m, n, k = mm_traits.M, mm_traits.N, mm_traits.K
        lda, ldb, ldc = mm_traits.a_layout_traits.ld, mm_traits.b_layout_traits.ld, mm_traits.c_layout_traits.ld
        assert mm_traits.c_layout_traits.operation == cublas.Operation.N
        strideA, strideB, strideC = (t.stride for t in batch_traits)

        if mm_traits.is_swapped_AB:
            strideA, strideB = strideB, strideA

        operationA = mm_enum_mapper(operationA)
        operationB = mm_enum_mapper(operationB)

        func = mm_function_getter(
            execution,
            mm_traits.a_layout_traits.dtype,
            GeneralMatrixQualifier.abbreviation,
            logger,
            "stride" if batchCount > 1 else "",
            ilp64,
        )

        def wrapped(
            A: tensor_wrapper.TensorHolder,
            B: tensor_wrapper.TensorHolder,
            C: tensor_wrapper.TensorHolder,
            stream_holder: utils.StreamHolder | None,
        ) -> None:
            if mm_traits.is_swapped_AB:
                A, B = B, A
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Calling %s(operationA=%s, operationB=%s, m=%d, n=%d, k=%d, alpha=%s, lda=%d, strideA=%d, "
                    "ldb=%d, strideB=%d, beta=%s, ldc=%d, strideC=%d, batchCount=%d)",
                    func.__name__,
                    operationA,
                    operationB,
                    m,
                    n,
                    k,
                    alpha[0],
                    lda,
                    strideA,
                    ldb,
                    strideB,
                    beta[0],
                    ldc,
                    strideC,
                    batchCount,
                )
            if batchCount > 1:
                func(
                    operationA,
                    operationB,
                    m,
                    n,
                    k,
                    get_alpha(),
                    A.data_ptr,
                    lda,
                    strideA,
                    B.data_ptr,
                    ldb,
                    strideB,
                    get_beta(),
                    C.data_ptr,
                    ldc,
                    strideC,
                    batchCount,
                    stream_holder=stream_holder,
                )
            else:
                func(
                    operationA,
                    operationB,
                    m,
                    n,
                    k,
                    get_alpha(),
                    A.data_ptr,
                    lda,
                    B.data_ptr,
                    ldb,
                    get_beta(),
                    C.data_ptr,
                    ldc,
                    stream_holder=stream_holder,
                )
    elif (
        batchCount >= 0
        and GeneralMatrixQualifier.is_valid(qualifiers[2])
        and (
            (
                (HermitianMatrixQualifier.is_valid(qualifiers[0]) or SymmetricMatrixQualifier.is_valid(qualifiers[0]))
                and GeneralMatrixQualifier.is_valid(qualifiers[1])
            )
            or (
                (HermitianMatrixQualifier.is_valid(qualifiers[1]) or SymmetricMatrixQualifier.is_valid(qualifiers[1]))
                and GeneralMatrixQualifier.is_valid(qualifiers[0])
            )
        )
    ):
        if HermitianMatrixQualifier.is_valid(qualifiers[0]) or SymmetricMatrixQualifier.is_valid(qualifiers[0]):
            qualifierS = qualifiers[0]
            # qualifierG = qualifiers[1]
            # qualifierC = qualifiers[2]
            traitsS = mm_traits.a_layout_traits
            traitsG = mm_traits.b_layout_traits
            traitsC = mm_traits.c_layout_traits
            strideS = batch_traits[0].stride
            strideG = batch_traits[1].stride
            strideC = batch_traits[2].stride
            is_left_side_symmetric = True
            # Parameter A must always be the symmetric matrix, so if the user provided a
            # SymmetricMatrixQualifier as qualifiers[1], we must move the corresponding
            # matrix to the A input in the BLAS API.
            swapABinputs = False
        elif HermitianMatrixQualifier.is_valid(qualifiers[1]) or SymmetricMatrixQualifier.is_valid(qualifiers[1]):
            # qualifierG = qualifiers[0]
            qualifierS = qualifiers[1]
            # qualifierC = qualifiers[2]
            traitsS = mm_traits.b_layout_traits
            traitsG = mm_traits.a_layout_traits
            traitsC = mm_traits.c_layout_traits
            strideS = batch_traits[1].stride
            strideG = batch_traits[0].stride
            strideC = batch_traits[2].stride
            is_left_side_symmetric = False
            swapABinputs = True
        else:
            raise ValueError("Internal Error: At least one must be a HermitianMatrixQualifier | SymmetricMatrixQualifier!")

        if mm_traits.is_swapped_AB:
            traitsS, traitsG = traitsG, traitsS
            is_left_side_symmetric = not is_left_side_symmetric

        func = mm_function_getter(
            execution,
            traitsS.dtype,
            qualifierS["abbreviation"],
            logger,
            "stride" if batchCount > 1 else "",
            ilp64,
        )

        if traitsG.operation != cublas.Operation.N or traitsC.operation != cublas.Operation.N:
            raise ValueError(
                f"Operations on the non-hermitian/non-symmetric operands B,C are not supported for {func.__name__}"
            )

        if traitsS.operation == cublas.Operation.C and SymmetricMatrixQualifier.is_valid(qualifierS):
            raise ValueError(f"Conjugate-Transpose on operand A is not supported for {func.__name__}")

        if traitsS.operation == cublas.Operation.T and HermitianMatrixQualifier.is_valid(qualifierS):
            raise ValueError(f"Transpose on operand A is not supported for {func.__name__}")

        side = cublas.SideMode.LEFT if is_left_side_symmetric else cublas.SideMode.RIGHT
        uplo = cublas.FillMode.LOWER if traitsS.is_lower else cublas.FillMode.UPPER
        m, n = mm_traits.M, mm_traits.N
        lda, ldb, ldc = traitsS.ld, traitsG.ld, traitsC.ld

        side = mm_enum_mapper(side)
        uplo = mm_enum_mapper(uplo)

        def wrapped(
            A: tensor_wrapper.TensorHolder,
            B: tensor_wrapper.TensorHolder,
            C: tensor_wrapper.TensorHolder,
            stream_holder: utils.StreamHolder | None,
        ) -> None:
            if swapABinputs:
                A, B = B, A
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Calling %s(side=%s, uplo=%s, m=%d, n=%d, alpha=%s, lda=%d, strideA=%d, "
                    "ldb=%d, strideB=%d, beta=%s, ldc=%d, strideC=%d, batchCount=%d)",
                    func.__name__,
                    side,
                    uplo,
                    m,
                    n,
                    alpha[0],
                    lda,
                    strideS,
                    ldb,
                    strideG,
                    beta[0],
                    ldc,
                    strideC,
                    batchCount,
                )
            if batchCount > 1:
                func(
                    side,
                    uplo,
                    m,
                    n,
                    get_alpha(),
                    A.data_ptr,
                    lda,
                    strideS,
                    B.data_ptr,
                    ldb,
                    strideG,
                    get_beta(),
                    C.data_ptr,
                    ldc,
                    strideC,
                    batchCount,
                    stream_holder=stream_holder,
                )
            else:
                func(
                    side,
                    uplo,
                    m,
                    n,
                    get_alpha(),
                    A.data_ptr,
                    lda,
                    B.data_ptr,
                    ldb,
                    get_beta(),
                    C.data_ptr,
                    ldc,
                    stream_holder=stream_holder,
                )
    elif (
        batchCount >= 0
        and GeneralMatrixQualifier.is_valid(qualifiers[2])
        and (
            (TriangularMatrixQualifier.is_valid(qualifiers[0]) and GeneralMatrixQualifier.is_valid(qualifiers[1]))
            or (TriangularMatrixQualifier.is_valid(qualifiers[1]) and GeneralMatrixQualifier.is_valid(qualifiers[0]))
        )
    ):
        func = mm_function_getter(
            execution,
            mm_traits.a_layout_traits.dtype,
            TriangularMatrixQualifier.abbreviation,
            logger,
            "stride" if batchCount > 1 else "",
            ilp64,
        )
        if TriangularMatrixQualifier.is_valid(qualifiers[0]):
            qualifierT = qualifiers[0]
            # qualifierG = qualifiers[1]
            # qualifierC = qualifiers[2]
            traitsT = mm_traits.a_layout_traits
            traitsG = mm_traits.b_layout_traits
            traitsC = mm_traits.c_layout_traits
            strideT = batch_traits[0].stride
            strideG = batch_traits[1].stride
            strideC = batch_traits[2].stride
            is_left_side_triangle = True
            # Parameter A must always be the triangular matrix, so if the user provided a
            # TriangularMatrixQualifier as qualifiers[1], we must move the corresponding
            # matrix to the A input in the BLAS API.
            swapABinputs = False
        elif TriangularMatrixQualifier.is_valid(qualifiers[1]):
            # qualifierG = qualifiers[0]
            qualifierT = qualifiers[1]
            # qualifierC = qualifiers[2]
            traitsT = mm_traits.b_layout_traits
            traitsG = mm_traits.a_layout_traits
            traitsC = mm_traits.c_layout_traits
            strideT = batch_traits[1].stride
            strideG = batch_traits[0].stride
            strideC = batch_traits[2].stride
            is_left_side_triangle = False
            swapABinputs = True
        else:
            raise ValueError("Internal Error: At least one must be a TriangularMatrixQualifier!")

        if mm_traits.is_swapped_AB:
            traitsT, traitsG = traitsG, traitsT
            is_left_side_triangle = not is_left_side_triangle

        if traitsG.operation != cublas.Operation.N or traitsC.operation != cublas.Operation.N:
            raise ValueError(f"Operations on the non-triangular operands B,C are not supported for {func.__name__}")

        side = cublas.SideMode.LEFT if is_left_side_triangle else cublas.SideMode.RIGHT
        uplo = cublas.FillMode.LOWER if traitsT.is_lower else cublas.FillMode.UPPER
        operation = traitsT.operation
        diag = qualifierT["diag"]
        m, n = mm_traits.M, mm_traits.N
        lda, ldb, ldc = traitsT.ld, traitsG.ld, traitsC.ld

        if (
            isinstance(execution, ExecutionCUDA)
            and mm_traits.a_layout_traits.dtype == typemaps.cudaDataType.CUDA_C_64F
            and n >= 256
            and m == 1
            and side == cublas.SideMode.RIGHT
            and cublas.get_property(LibraryPropertyType.MAJOR_VERSION) < 13
        ):
            raise ValueError("This configuration is unsupported for cuBLAS from CTK <13.")

        side = mm_enum_mapper(side)
        uplo = mm_enum_mapper(uplo)
        operation = mm_enum_mapper(operation)
        diag = mm_enum_mapper(diag)

        def wrapped(
            A: tensor_wrapper.TensorHolder,
            B: tensor_wrapper.TensorHolder,
            C: tensor_wrapper.TensorHolder,
            stream_holder: utils.StreamHolder | None,
        ) -> None:
            if swapABinputs:
                A, B = B, A
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Calling %s(side=%s, uplo=%s, operation=%s, diag=%s, m=%d, n=%d, alpha=%s, lda=%d, strideA=%d, "
                    "ldb=%d, strideB=%d, ldc=%d, strideC=%d, batchCount=%d)",
                    func.__name__,
                    side,
                    uplo,
                    operation,
                    diag,
                    m,
                    n,
                    alpha[0],
                    lda,
                    strideT,
                    ldb,
                    strideG,
                    ldc,
                    strideC,
                    batchCount,
                )
            if batchCount > 1:
                func(
                    side,
                    uplo,
                    operation,
                    diag,
                    m,
                    n,
                    get_alpha(),
                    A.data_ptr,
                    lda,
                    strideT,
                    B.data_ptr,
                    ldb,
                    strideG,
                    C.data_ptr,
                    ldc,
                    strideC,
                    batchCount,
                    stream_holder=stream_holder,
                )
            else:
                func(
                    side,
                    uplo,
                    operation,
                    diag,
                    m,
                    n,
                    get_alpha(),
                    A.data_ptr,
                    lda,
                    B.data_ptr,
                    ldb,
                    C.data_ptr,
                    ldc,
                    stream_holder=stream_holder,
                )
    elif (
        batchCount >= 0
        and GeneralMatrixQualifier.is_valid(qualifiers[2])
        and (
            (DiagonalMatrixQualifier.is_valid(qualifiers[0]) and GeneralMatrixQualifier.is_valid(qualifiers[1]))
            or (DiagonalMatrixQualifier.is_valid(qualifiers[1]) and GeneralMatrixQualifier.is_valid(qualifiers[0]))
        )
    ):
        func = mm_function_getter(
            execution,
            mm_traits.a_layout_traits.dtype,
            DiagonalMatrixQualifier.abbreviation,
            logger,
            "stride" if batchCount > 1 else "",
            ilp64,
        )
        if DiagonalMatrixQualifier.is_valid(qualifiers[0]):
            qualifierX = qualifiers[0]
            # qualifierG = qualifiers[1]
            # qualifierC = qualifiers[2]
            traitsX = mm_traits.a_layout_traits
            traitsG = mm_traits.b_layout_traits
            traitsC = mm_traits.c_layout_traits
            strideX = batch_traits[0].stride
            strideG = batch_traits[1].stride
            strideC = batch_traits[2].stride
            is_left_side_diagonal = True
            # Parameter X must always be the diagonal matrix, so if the user provided a
            # DiagonalMatrixQualifier as qualifiers[0], we must move the corresponding
            # matrix to the X input in the BLAS API.
            swapABinputs = True
        elif DiagonalMatrixQualifier.is_valid(qualifiers[1]):
            # qualifierG = qualifiers[0]
            qualifierX = qualifiers[1]
            # qualifierC = qualifiers[2]
            traitsX = mm_traits.b_layout_traits
            traitsG = mm_traits.a_layout_traits
            traitsC = mm_traits.c_layout_traits
            strideX = batch_traits[1].stride
            strideG = batch_traits[0].stride
            strideC = batch_traits[2].stride
            is_left_side_diagonal = False
            swapABinputs = False
        else:
            raise ValueError("Internal Error: At least one must be a DiagonalMatrixQualifier!")

        if mm_traits.is_swapped_AB:
            traitsX, traitsG = traitsG, traitsX
            is_left_side_diagonal = not is_left_side_diagonal

        if traitsG.operation != cublas.Operation.N or traitsC.operation != cublas.Operation.N:
            raise ValueError(f"Operations on the non-diagonal operands A,C are not supported for {func.__name__}")

        # Operation.T is allowed for diagonal matrix because the transpose is a no-op
        if traitsX.operation == cublas.Operation.C:
            raise ValueError(f"Conjugate-Transpose on operand X is not supported for {func.__name__}")

        side = cublas.SideMode.LEFT if is_left_side_diagonal else cublas.SideMode.RIGHT
        m, n = mm_traits.M, mm_traits.N
        lda, ldc = traitsG.ld, traitsC.ld
        incx = int(qualifierX["incx"]) * max(traitsX.strides)

        side = mm_enum_mapper(side)

        def wrapped(
            A: tensor_wrapper.TensorHolder,
            B: tensor_wrapper.TensorHolder,
            C: tensor_wrapper.TensorHolder,
            stream_holder: utils.StreamHolder | None,
        ) -> None:
            if swapABinputs:
                A, B = B, A
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Calling %s(side=%s, m=%d, n=%d, lda=%d, strideA=%d, incx=%d, strideX=%d, ldc=%d, strideC=%d, "
                    "batchCount=%d)",
                    func.__name__,
                    side,
                    m,
                    n,
                    lda,
                    strideG,
                    incx,
                    strideX,
                    ldc,
                    strideC,
                    batchCount,
                )
            if batchCount > 1:
                func(
                    side,
                    m,
                    n,
                    A.data_ptr,
                    lda,
                    strideG,
                    B.data_ptr,
                    incx,
                    strideX,
                    C.data_ptr,
                    ldc,
                    strideC,
                    batchCount,
                    stream_holder=stream_holder,
                )
            else:
                func(
                    side,
                    m,
                    n,
                    A.data_ptr,
                    lda,
                    B.data_ptr,
                    incx,
                    C.data_ptr,
                    ldc,
                    stream_holder=stream_holder,
                )
    else:
        msg = f"No available generic matrix multiplication matches the provided matrices: {qualifiers}."
        raise ValueError(msg)

    return wrapped, func.__name__


def select_blas_group_mm_function(
    batch_traits: list[BatchTraits],
    mm_traits: list[BLASMMTraitsView],
    qualifiers: list[MatrixQualifier],
    logger: LoggerLike,
    execution: ExecutionCUDA | ExecutionCPU,
) -> tuple[WrappedGroupMMFunction, str]:
    """Return a matrix multiplication function which matches the provided arguments."""

    # For "auto", check every group's dimensions/strides/counts plus the group count itself.
    def group_candidates() -> typing.Iterator[int]:
        yield len(mm_traits)  # groupCount
        for group_mm_traits, group_batch_traits in zip(mm_traits, batch_traits, strict=True):
            yield from _integer_candidates(group_mm_traits, (group_batch_traits,))

    ilp64 = _resolve_ilp64(group_candidates())

    # At this level, we only select the appropriate library
    match execution:
        case ExecutionCPU():
            mm_function_getter = nvpl_mm_function
            mm_enum_mapper = nvpl_enum_mapper
        case ExecutionCUDA():
            mm_function_getter = cublas_mm_function
            mm_enum_mapper = cublas_enum_mapper
        case _:
            raise ValueError("Only ExecutionCUDA and ExecutionCPU are supported.")

    return _select_blas_group_mm_function_from_qualifiers(
        batch_traits,
        mm_traits,
        qualifiers,
        logger,
        execution,
        mm_function_getter,
        mm_enum_mapper,
        ilp64,
    )


def _select_blas_group_mm_function_from_qualifiers(
    batch_traits: list[BatchTraits],
    mm_traits: list[BLASMMTraitsView],
    qualifiers: list[MatrixQualifier],
    logger: LoggerLike,
    execution: ExecutionCUDA | ExecutionCPU,
    mm_function_getter: MMFunctionGetter,
    mm_enum_mapper: typing.Callable,
    ilp64: bool,
) -> tuple[WrappedGroupMMFunction, str]:
    """Match and wrap a matrix multiplication function based on the provided arguments."""
    # NOTE: The parameters of this function are only the operands that will be resettable by
    # reset_operands(); the rest of the parameters should be unchanged by reset_operands.
    # Therefore we can amortize the cost of those bits.
    group_count = len(mm_traits)
    if all(GeneralMatrixQualifier.is_valid(q) for q in qualifiers):
        # Allocate separate numpy arrays for each parameter
        transa_array = np.array([mm_enum_mapper(m.a_layout_traits.operation) for m in mm_traits], dtype=np.intc)
        transb_array = np.array([mm_enum_mapper(m.b_layout_traits.operation) for m in mm_traits], dtype=np.intc)
        transc_array = np.array([mm_enum_mapper(m.c_layout_traits.operation) for m in mm_traits], dtype=np.intc)
        assert np.all(transc_array == mm_enum_mapper(cublas.Operation.N))
        integer_dtype = np.int64 if ilp64 else np.int32
        m_array = np.array([m.M for m in mm_traits], dtype=integer_dtype)
        n_array = np.array([m.N for m in mm_traits], dtype=integer_dtype)
        k_array = np.array([m.K for m in mm_traits], dtype=integer_dtype)
        lda_array = np.array([m.a_layout_traits.ld for m in mm_traits], dtype=integer_dtype)
        ldb_array = np.array([m.b_layout_traits.ld for m in mm_traits], dtype=integer_dtype)
        ldc_array = np.array([m.c_layout_traits.ld for m in mm_traits], dtype=integer_dtype)
        group_size_array = np.array([max(1, b.count) for b in batch_traits], dtype=integer_dtype)

        func = mm_function_getter(
            execution,
            mm_traits[0].a_layout_traits.dtype,
            GeneralMatrixQualifier.abbreviation,
            logger,
            "group",
            ilp64,
        )

        def wrapped(
            Aarray: int,
            Barray: int,
            Carray: int,
            alpha_array: np.ndarray,
            beta_array: np.ndarray,
            stream_holder: utils.StreamHolder | None,
        ) -> None:
            # A,B pointers are swapped in _execute()
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Calling %s(operationA=%s, operationB=%s, m=%s, n=%s, k=%s, alpha=%s, lda=%s, "
                    "ldb=%s, beta=%s, ldc=%s, groupCount=%d, groupSize=%s)",
                    func.__name__,
                    transa_array,
                    transb_array,
                    m_array,
                    n_array,
                    k_array,
                    alpha_array,
                    lda_array,
                    ldb_array,
                    beta_array,
                    ldc_array,
                    group_count,
                    group_size_array,
                )
            func(
                get_numpy_ndarray_ptr(transa_array),
                get_numpy_ndarray_ptr(transb_array),
                get_numpy_ndarray_ptr(m_array),
                get_numpy_ndarray_ptr(n_array),
                get_numpy_ndarray_ptr(k_array),
                get_numpy_ndarray_ptr(alpha_array),
                Aarray,
                get_numpy_ndarray_ptr(lda_array),
                Barray,
                get_numpy_ndarray_ptr(ldb_array),
                get_numpy_ndarray_ptr(beta_array),
                Carray,
                get_numpy_ndarray_ptr(ldc_array),
                group_count,
                get_numpy_ndarray_ptr(group_size_array),
                stream_holder=stream_holder,
            )
    else:
        msg = f"No available explicitly batched generic matrix multiplication matches the provided matrices: {qualifiers}."
        raise ValueError(msg)

    return wrapped, func.__name__
