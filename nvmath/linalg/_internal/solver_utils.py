# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = (
    "BatchInfo",
    "LHSLayout",
    "RHSLayout",
    "get_lhs_layout",
    "get_rhs_layout",
    "wrap_solver_operands",
    "wrap_check_solver_lhs",
    "wrap_check_solver_rhs",
    "parse_solver_operands",
    "parse_solver_backend",
    "copy_operands",
    "PointerTiling",
    "SolverBackend",
)

import enum
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypeGuard, cast

import numpy as np

from nvmath._internal.qualifiers import MatrixProperty
from nvmath.bindings import cublas
from nvmath.internal import tensor_wrapper, utils
from nvmath.internal.package_ifc import StreamHolder
from nvmath.internal.tensor_ifc import Tensor, TensorHolder
from nvmath.linalg.qualifiers import (
    GeneralMatrixQualifier,
    HermitianMatrixQualifier,
    MatrixQualifier,
    SymmetricMatrixQualifier,
    matrix_qualifiers_dtype,
)

SUPPORTED_DTYPE_NAMES = {"float32", "float64", "complex64", "complex128"}
WrappedOperand: TypeAlias = TensorHolder | Sequence[TensorHolder]

# cuSOLVER 11.4.2, which CUDA 12.0 ships, was observed to leave a POTRF failure on a
# negative pivot unreported: the status stayed zero while the factor held the NaNs of a
# square root of a negative number. A pivot of exactly zero was reported, as was every
# case on CUDA 12.0 Update 1, which carries 11.4.3.
CUSOLVER_VERSION_MISSING_POTRF_STATUS = 11402


class SolverBackend(enum.IntEnum):
    CUSOLVER_GETRF_GETRS = 0  # LU-based solver without batching
    CUBLAS_GETRF_GETRS_BATCHED = 1  # LU-based solver with batching
    CUSOLVER_POTRF_POTRS = 2  # Cholesky-based solver without batching
    CUSOLVER_POTRF_POTRS_BATCHED = 3  # Cholesky-based solver with batching
    CUSOLVER_SYTRF_SYTRS = 4  # Bunch-Kaufman solver, symmetric indefinite, without batching

    @property
    def requires_f_order(self) -> bool:
        """Whether the backend can only factorize a column-major LHS execution buffer.

        cuSOLVER reads a row-major buffer as the transposed matrix. GETRF absorbs that by
        solving against the transpose, but POTRF cannot: flipping uplo would cover a real
        symmetric LHS, but not a complex Hermitian one, whose transposed view is the
        conjugate. SYTRF could absorb it, since a symmetric LHS equals its transpose for
        every dtype, but it is held to the same rule as POTRF so that the two backends
        reading a triangle accept the same layouts regardless of dtype.
        """
        return self in (
            SolverBackend.CUSOLVER_POTRF_POTRS,
            SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED,
            SolverBackend.CUSOLVER_SYTRF_SYTRS,
        )

    @property
    def requires_params(self) -> bool:
        """Whether the backend's routines take a cusolverDnParams_t object.

        The 64-bit X* entry points do, but the legacy ones do not, and Xsytrs is the
        exception on both counts: it is a 64-bit entry point that takes no params.
        """
        return self in (SolverBackend.CUSOLVER_GETRF_GETRS, SolverBackend.CUSOLVER_POTRF_POTRS)

    @property
    def requires_pointer_arrays(self) -> bool:
        """Whether the backend requires one device pointer per batch entry."""
        return self in (SolverBackend.CUBLAS_GETRF_GETRS_BATCHED, SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED)

    @property
    def pivot_dtypes(self) -> tuple[str, str] | None:
        """The pivot dtypes the factorization writes and the solve reads, or None if the
        backend does not pivot.
        """
        match self:
            case SolverBackend.CUSOLVER_GETRF_GETRS:
                return "int64", "int64"
            case SolverBackend.CUBLAS_GETRF_GETRS_BATCHED:
                return "int32", "int32"
            case SolverBackend.CUSOLVER_SYTRF_SYTRS:
                return "int32", "int64"
            case _:
                return None

    @property
    def solve_routine_name(self) -> str:
        """The C API name of the backend's triangular solve."""
        match self:
            case SolverBackend.CUSOLVER_GETRF_GETRS:
                return "cusolverDnXgetrs"
            case SolverBackend.CUBLAS_GETRF_GETRS_BATCHED:
                return "cublas<t>getrsBatched"
            case SolverBackend.CUSOLVER_POTRF_POTRS:
                return "cusolverDnXpotrs"
            case SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED:
                return "cusolverDn<t>potrsBatched"
            case SolverBackend.CUSOLVER_SYTRF_SYTRS:
                return "cusolverDnXsytrs"


@dataclass(frozen=True, slots=True)
class LHSLayout:
    # cuSOLVER/cuBLAS interpret matrix operands as column-major. An F-order LHS
    # can be used as-is with op=N. A C-order LHS has the same memory layout as
    # the column-major representation of A.T, so solve uses op=T to recover A @ x = b.
    order: Literal["F", "C"]
    lda: int


@dataclass(frozen=True, slots=True)
class RHSLayout:
    ldb: int


@dataclass(frozen=True, slots=True, kw_only=True)
class BatchInfo:
    explicitly_batched: bool
    implicitly_batched: bool
    batch_shape: tuple[int, ...] | None
    batch_count: int

    def __post_init__(self):
        if self.batch_count < 1:
            raise ValueError(f"The batch count must be greater than zero, but got {self.batch_count}.")
        if self.explicitly_batched:
            if self.implicitly_batched:
                raise ValueError("The operand cannot be both explicitly and implicitly batched.")
            if self.batch_shape is not None:
                raise ValueError("The explicitly batched operand cannot have a batch shape.")
        elif self.implicitly_batched:
            if self.batch_shape is None:
                raise ValueError("The implicitly batched operand must have a batch shape.")
        else:
            if self.batch_shape is not None:
                raise ValueError("The non-batched operand cannot have a batch shape.")
            if self.batch_count != 1:
                raise ValueError("The non-batched operand must have a batch count of 1.")

    def __str__(self) -> str:
        if not self.explicitly_batched and not self.implicitly_batched:
            return "non-batched"
        if self.explicitly_batched:
            return f"explicit batching (batch_count={self.batch_count})"
        return f"implicit batching (batch_shape={self.batch_shape}, batch_count={self.batch_count})"


def _is_operand_sequence(operand: WrappedOperand) -> TypeGuard[Sequence[TensorHolder]]:
    return isinstance(operand, Sequence)


def get_lhs_layout(lhs: WrappedOperand, check_inplace_compatible_strides: bool = True) -> LHSLayout:
    if _is_operand_sequence(lhs):
        unique_strides = {tuple(operand.strides) for operand in lhs}
        if check_inplace_compatible_strides and len(unique_strides) != 1:
            raise ValueError(
                f"When inplace_a is True, the strides of the LHS must be the same for all batches, but got {unique_strides}."
            )
        strides = unique_strides.pop()
        shape = tuple(lhs[0].shape)
    else:
        lhs = cast(TensorHolder, lhs)
        strides = tuple(lhs.strides)
        shape = tuple(lhs.shape)

    # Store the leading dimension for the column-major view seen by GETRF/GETRS.
    if strides[-2] == 1:
        layout = LHSLayout("F", strides[-1])
    elif strides[-1] == 1:
        layout = LHSLayout("C", strides[-2])
    else:
        if check_inplace_compatible_strides:
            raise ValueError(
                f"When inplace_a is True, the LHS must have either column-major or row-major layout, but got strides {strides}."
            )
        raise AssertionError(f"Internal error: unable to determine LHS layout from strides {strides}.")

    n = shape[-2]
    if check_inplace_compatible_strides and layout.lda < max(1, n):
        raise ValueError(
            f"When inplace_a is True, the LHS leading dimension must be at least {max(1, n)}, "
            f"but got lda={layout.lda} for shape {shape[-2:]} and strides {strides[-2:]}."
        )
    return layout


def get_rhs_layout(rhs: WrappedOperand, nrhs: int, check_inplace_compatible_strides: bool = True) -> RHSLayout:
    if _is_operand_sequence(rhs):
        unique_strides = {tuple(operand.strides) for operand in rhs}
        if check_inplace_compatible_strides and len(unique_strides) != 1:
            raise ValueError(
                f"When inplace_b is True, the strides of the RHS must be the same for all batches, but got {unique_strides}."
            )
        strides = unique_strides.pop()
        shape = tuple(rhs[0].shape)
    else:
        rhs = cast(TensorHolder, rhs)
        strides = tuple(rhs.strides)
        shape = tuple(rhs.shape)

    if len(strides) == 1:
        if check_inplace_compatible_strides and strides[-1] != 1:
            raise ValueError(f"When inplace_b is True, vector RHS operands must have unit stride, but got strides {strides}.")
        return RHSLayout(shape[-1])

    if check_inplace_compatible_strides and strides[-2] != 1:
        raise ValueError(
            f"When inplace_b is True, matrix RHS operands must have column-major layout, but got strides {strides}."
        )

    ldb = strides[-1] if nrhs > 1 else shape[-2]
    n = shape[-2]
    if nrhs > 1 and check_inplace_compatible_strides and ldb < max(1, n):
        raise ValueError(
            f"When inplace_b is True, the RHS leading dimension must be at least {max(1, n)}, "
            f"but got ldb={ldb} for shape {shape[-2:]} and strides {strides[-2:]}."
        )

    return RHSLayout(ldb)


def check_inplace_lhs_storage(lhs: WrappedOperand, batch_info: BatchInfo) -> None:
    if batch_info.explicitly_batched:
        lhs = cast(Sequence[TensorHolder], lhs)
        # Full non-overlap validation is hard for arbitrary views, so
        # cheaply guard the most obvious dangerous explicit-batch case:
        # repeated views of the same matrix.
        data_ptrs = {o.data_ptr for o in lhs}
        if len(data_ptrs) != batch_info.batch_count:
            raise ValueError(
                f"When inplace_a is True, each batch in LHS must not share overlapping memory, "
                f"but only got {len(data_ptrs)} unique data pointers for {batch_info.batch_count} batches."
            )
        return

    lhs_holder = cast(TensorHolder, lhs)
    if batch_info.implicitly_batched and 0 in lhs_holder.strides[:-2]:
        # Full non-overlap validation is hard for arbitrary strided views,
        # so cheaply guard the most obvious dangerous implicit-batch case:
        # broadcasted batches (for example torch.expand) with zero batch
        # strides, where multiple batch items share one matrix.
        raise ValueError(
            f"When inplace_a is True, each batch in LHS must not share overlapping memory, "
            f"but found the implicitly batched LHS with strides {lhs_holder.strides}."
        )


def check_inplace_rhs_storage(rhs: WrappedOperand, batch_info: BatchInfo) -> None:
    if batch_info.explicitly_batched:
        rhs = cast(Sequence[TensorHolder], rhs)
        # Full non-overlap validation is hard for arbitrary views, so
        # cheaply guard the most obvious dangerous explicit-batch case:
        # repeated views of the same RHS operand.
        data_ptrs = {o.data_ptr for o in rhs}
        if len(data_ptrs) != batch_info.batch_count:
            raise ValueError(
                f"When inplace_b is True, each batch in RHS must not share overlapping memory, "
                f"but only got {len(data_ptrs)} unique data pointers for {batch_info.batch_count} batches."
            )
        return

    rhs_holder = cast(TensorHolder, rhs)
    if batch_info.implicitly_batched and 0 in rhs_holder.strides[:-2]:
        # Full non-overlap validation is hard for arbitrary strided views,
        # so cheaply guard the most obvious dangerous implicit-batch case:
        # broadcasted batches (for example torch.expand) with zero batch
        # strides, where multiple batch items share one RHS operand.
        raise ValueError(
            f"When inplace_b is True, each batch in RHS must not share overlapping memory, "
            f"but found the implicitly batched RHS with strides {rhs_holder.strides}."
        )


def get_single_or_sequence_attr(obj, attribute_name: str, check_consistency: bool = False):
    if isinstance(obj, Sequence):
        result = obj[0].__getattribute__(attribute_name)
        if check_consistency:
            for i, o in enumerate(obj, start=1):
                if get_single_or_sequence_attr(o, attribute_name) != result:
                    raise ValueError(
                        f"The {attribute_name} of the {i}th object ({o}) in the sequence "
                        f"({obj}) is different from the first object ({obj[0]})."
                    )
        return result
    else:
        return obj.__getattribute__(attribute_name)


def wrap_solver_operands(operands: Tensor | Sequence[Tensor], check_consistency: bool = True):
    explicitly_batched = isinstance(operands, Sequence)
    if isinstance(operands, Sequence):
        if len(operands) < 1:
            raise ValueError(f"The batch count must be greater than zero, but got {len(operands)}.")
        results = tensor_wrapper.wrap_operands(operands)  # type: ignore
        if check_consistency:
            # Check the consistency of the operands
            utils.get_operands_package(results)
            utils.get_operands_dtype(results)
            utils.get_operands_device_id(results)
            shapes = [o.shape for o in results]
            for i, shape in enumerate(shapes, start=1):
                if shape != shapes[0]:
                    raise ValueError(
                        f"The shape of the {i}th operand ({shape}) is not the same as the first operand ({shapes[0]})."
                    )
    else:
        results = tensor_wrapper.wrap_operand(operands)  # type: ignore
    return results, explicitly_batched


def wrap_check_solver_lhs(a: Tensor | Sequence[Tensor], check_inplace_a_layout: bool = False):
    lhs, explicitly_batched = wrap_solver_operands(a, check_consistency=True)
    implicitly_batched = False
    lhs_layout = None
    if explicitly_batched:
        # shape consistency is checked in wrap_solver_operands
        shape = lhs[0].shape
        batch_count = len(lhs)
        n0, n1 = shape
        if n0 != n1:
            raise ValueError(f"For explicitly batched LHS, the shape of each batch must be square, but got {shape}.")
        n = n0
        batch_shape = None
    else:
        shape = lhs.shape
        ndim = len(shape)
        if ndim == 2:
            batch_shape = None
            n0, n1 = shape
            batch_count = 1
        else:
            implicitly_batched = True
            *batch_shape, n0, n1 = shape
            batch_shape = tuple(batch_shape)
            batch_count = math.prod(batch_shape)
        if n0 != n1:
            raise ValueError(f"The last two dimensions of the LHS must be the same, but got {n0} and {n1}.")
        n = n0

    batch_info = BatchInfo(
        explicitly_batched=explicitly_batched,
        implicitly_batched=implicitly_batched,
        batch_shape=batch_shape,
        batch_count=batch_count,
    )
    if check_inplace_a_layout:
        check_inplace_lhs_storage(lhs, batch_info)
        # CPU inputs are copied to internal GPU buffers, so their layout does not
        # need to satisfy in-place solver requirements.
        if get_single_or_sequence_attr(lhs, "device") == "cuda":
            lhs_layout = get_lhs_layout(lhs)

    return lhs, batch_info, n, lhs_layout


def wrap_check_solver_rhs(b: Tensor | Sequence[Tensor], check_inplace_b_layout: bool = False):
    rhs, explicitly_batched = wrap_solver_operands(b, check_consistency=True)
    implicitly_batched = False
    rhs_layout = None
    if explicitly_batched:
        # shape consistency is checked in wrap_solver_operands
        shape = rhs[0].shape
        batch_count = len(rhs)
        ndim = len(shape)
        if ndim == 1:
            n, nrhs = shape[0], 1
        elif ndim == 2:
            n, nrhs = shape
        else:
            raise ValueError(f"For explicitly batched RHS, the shape of each batch must be 1D or 2D, but got {ndim}D.")
        batch_shape = None
    else:
        shape = rhs.shape
        ndim = len(shape)
        if ndim >= 3:
            implicitly_batched = True
            *batch_shape, n, nrhs = shape
            batch_shape = tuple(batch_shape)
            batch_count = math.prod(batch_shape)
        else:
            batch_shape = None
            batch_count = 1
            if ndim == 1:
                n, nrhs = shape[0], 1
            else:
                n, nrhs = shape

    batch_info = BatchInfo(
        explicitly_batched=explicitly_batched,
        implicitly_batched=implicitly_batched,
        batch_shape=batch_shape,
        batch_count=batch_count,
    )
    if check_inplace_b_layout:
        check_inplace_rhs_storage(rhs, batch_info)
        # CPU inputs are copied to internal GPU buffers, so their layout does not
        # need to satisfy in-place solver requirements.
        if get_single_or_sequence_attr(rhs, "device") == "cuda":
            rhs_layout = get_rhs_layout(rhs, nrhs)

    return rhs, batch_info, n, nrhs, rhs_layout


def parse_solver_operands(
    a: Tensor | Sequence[Tensor],
    b: Tensor | Sequence[Tensor],
    check_inplace_a_layout: bool = False,
    check_inplace_b_layout: bool = False,
):
    lhs, lhs_batch_info, n_lhs, lhs_layout = wrap_check_solver_lhs(a, check_inplace_a_layout=check_inplace_a_layout)
    rhs, rhs_batch_info, n_rhs, nrhs, rhs_layout = wrap_check_solver_rhs(b, check_inplace_b_layout=check_inplace_b_layout)
    if lhs_batch_info.batch_count != rhs_batch_info.batch_count:
        raise ValueError(
            f"The number of batches in the LHS and RHS must be the same, but "
            f"got {lhs_batch_info.batch_count} for the LHS and {rhs_batch_info.batch_count} for the RHS."
        )
    if (
        lhs_batch_info.batch_shape is not None
        and rhs_batch_info.batch_shape is not None
        and lhs_batch_info.batch_shape != rhs_batch_info.batch_shape
    ):
        raise ValueError(
            f"For implicitly batched LHS & RHS, the batch shapes must be the same, but "
            f"got {lhs_batch_info.batch_shape} for the LHS and {rhs_batch_info.batch_shape} for the RHS."
        )
    if n_lhs != n_rhs:
        raise ValueError(f"The number of rows in the LHS ({n_lhs}) and RHS ({n_rhs}) must be the same.")

    # Consistency within LHS or RHS has been checked in wrap_check_solver_lhs/rhs
    # Here we only need to check the consistency between LHS and RHS.
    package_lhs = get_single_or_sequence_attr(lhs, "name")
    device_id_lhs = get_single_or_sequence_attr(lhs, "device_id")
    dtype_name_lhs = get_single_or_sequence_attr(lhs, "dtype")

    # Package consistency within each batch was checked by wrap_solver_operands.
    package_rhs = get_single_or_sequence_attr(rhs, "name")
    device_id_rhs = get_single_or_sequence_attr(rhs, "device_id")
    dtype_name_rhs = get_single_or_sequence_attr(rhs, "dtype")

    if package_lhs != package_rhs:
        raise ValueError(f"The package for the LHS ({package_lhs}) and RHS ({package_rhs}) must be the same.")
    if device_id_lhs != device_id_rhs:
        raise ValueError(f"The device id for the LHS ({device_id_lhs}) and RHS ({device_id_rhs}) must be the same.")
    if dtype_name_lhs != dtype_name_rhs:
        raise ValueError(f"The dtype for the LHS ({dtype_name_lhs}) and RHS ({dtype_name_rhs}) must be the same.")

    return (
        lhs,
        lhs_batch_info,
        rhs,
        rhs_batch_info,
        n_lhs,
        nrhs,
        package_lhs,
        device_id_lhs,
        dtype_name_lhs,
        lhs_layout,
        rhs_layout,
    )


def parse_solver_backend(
    qualifiers: MatrixQualifier | None, dtype_name: str, batched: bool
) -> tuple[SolverBackend, cublas.FillMode]:
    """Resolve the LHS matrix qualifier and batching into a solver backend.

    Returns the routine pair to run, and the fill mode naming the triangle that holds the
    data; the LU backends report :attr:`cublas.FillMode.FULL`, singling out no triangle.

    - LU gets selected for a general qualifier, or none at all.
    - Cholesky gets selected for an LHS claimed positive definite Hermitian for a complex
      dtype, or positive definite symmetric for a real one.
    - Bunch-Kaufman gets selected for an LHS claimed symmetric without positive
      definiteness.

    .. note::

        Real Hermitian and symmetric matrices are the same, so either qualifier is
        accepted for a real dtype.
    """
    lu_backend = SolverBackend.CUBLAS_GETRF_GETRS_BATCHED if batched else SolverBackend.CUSOLVER_GETRF_GETRS

    if qualifiers is None:
        return lu_backend, cublas.FillMode.FULL

    if not isinstance(qualifiers, np.ndarray) or qualifiers.dtype != matrix_qualifiers_dtype:
        raise ValueError("The 'qualifiers' argument must be a NumPy array with dtype 'matrix_qualifiers_dtype'.")

    # DirectSolver takes one qualifier, for the LHS operand. create() returns a 0-d array,
    # which reshape normalizes along with the equivalent one-element forms.
    if qualifiers.size != 1:
        raise ValueError(
            "The 'qualifiers' argument must describe only the LHS operand 'a', so it must hold a single element, but got "
            f"{qualifiers.size}."
        )
    qualifier = qualifiers.reshape(())

    if qualifier["conjugate"]:
        raise ValueError("DirectSolver does not support a conjugate LHS operand.")

    if GeneralMatrixQualifier.is_valid(qualifier):
        return lu_backend, cublas.FillMode.FULL

    is_hermitian = HermitianMatrixQualifier.is_valid(qualifier)
    is_symmetric = SymmetricMatrixQualifier.is_valid(qualifier)
    # is_valid also guarantees uplo is UPPER or LOWER, which POTRF and SYTRF require.
    if not (is_hermitian or is_symmetric):
        raise ValueError(
            "DirectSolver supports a general, Hermitian, or symmetric LHS qualifier, but got "
            f"{GeneralMatrixQualifier.to_string(qualifier)}."
        )

    # A real matrix is Hermitian exactly when it is symmetric, so for a real dtype each
    # claim carries the other and either qualifier reaches either factorization.
    is_complex = dtype_name.startswith("complex")
    if not is_complex:
        is_hermitian = is_symmetric = True

    is_positive_definite = bool(qualifier["properties"] & MatrixProperty.POSITIVE_DEFINITE)
    uplo = cublas.FillMode(qualifier["uplo"])

    # Cholesky comes first, so it takes a real positive definite LHS, which SYTRF could
    # factorize too but at a higher cost.
    if is_positive_definite and is_hermitian:
        return (SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED if batched else SolverBackend.CUSOLVER_POTRF_POTRS), uplo
    elif is_symmetric:
        if batched:
            cholesky_hint = "a Hermitian qualifier" if is_complex else "a Hermitian or symmetric qualifier"
            raise ValueError(
                f"This LHS qualifier selects the symmetric indefinite factorization for the dtype {dtype_name}, which "
                f"cuSOLVER does not provide for batched input. Pass {cholesky_hint} asserting "
                "MatrixProperty.POSITIVE_DEFINITE to select batched Cholesky, or a general qualifier to select batched LU."
            )
        # Only a complex symmetric LHS arrives here still claiming positive definiteness,
        # and the claim is dropped rather than refused: POTRF takes a Hermitian LHS for a
        # complex dtype, so the claim selects nothing, and SYTRF applies either way.
        if is_positive_definite:
            warnings.warn(
                f"MatrixProperty.POSITIVE_DEFINITE is ignored for a symmetric LHS of the complex dtype {dtype_name}, "
                "because the Cholesky factorization requires a Hermitian one; selecting the symmetric indefinite "
                "factorization instead. To select Cholesky, pass HermitianMatrixQualifier; to avoid this warning, "
                "drop positive_definite from create().",
                UserWarning,
                # Raised from DirectSolver.__init__, so the third frame is the caller's.
                stacklevel=3,
            )
        return SolverBackend.CUSOLVER_SYTRF_SYTRS, uplo
    else:
        # A complex Hermitian LHS making no positive definite claim, which neither
        # factorization covers.
        raise ValueError(
            f"A Hermitian LHS qualifier without MatrixProperty.POSITIVE_DEFINITE is not supported for the complex "
            f"dtype {dtype_name}, because cuSOLVER has no Hermitian indefinite factorization. Set "
            "create(positive_definite=True) to select Cholesky, or pass a general qualifier to select LU."
        )


def copy_operands(
    dst: WrappedOperand,
    src: WrappedOperand,
    stream_holder: StreamHolder,
):
    if _is_operand_sequence(dst):
        if not _is_operand_sequence(src):
            raise AssertionError("The source must be a sequence if the destination is a sequence.")
        for d, s in zip(dst, src, strict=True):
            d.copy_(s, stream_holder=stream_holder)
    else:
        if _is_operand_sequence(src):
            raise AssertionError("The source must be a single operand if the destination is a single operand.")
        dst = cast(TensorHolder, dst)
        src = cast(TensorHolder, src)
        dst.copy_(src, stream_holder=stream_holder)


@dataclass(frozen=True, slots=True, kw_only=True)
class PointerTiling:
    """A pointer array holding ``count`` copies of the batch, ``stride`` elements apart::

        [A0, A1, A0 + stride, A1 + stride]  # count = 2

    Batched Cholesky uses this for ``nrhs > 1``: potrsBatched solves one column per batch
    entry, so each column becomes an entry of its own, the RHS striding by ``ldb`` and the
    LHS repeating with ``stride = 0``. Entries sharing a factor do write to it, mirroring
    the uplo triangle onto the other one, but all write the same values. Tiling by whole
    copies also leaves the first ``batch_count`` entries untiled, as potrfBatched needs.
    """

    count: int
    stride: int


def get_operands_ptr_array(
    wrapped_operands: WrappedOperand,
    batch_indices: tuple[tuple[int, ...], ...] | None = None,
    tiling: PointerTiling | None = None,
) -> TensorHolder:
    if _is_operand_sequence(wrapped_operands):
        itemsize = wrapped_operands[0].itemsize
        device_ptrs = [o.data_ptr for o in wrapped_operands]
    else:
        wrapped_operands = cast(TensorHolder, wrapped_operands)
        assert batch_indices is not None, "Internal Error."
        itemsize = wrapped_operands.itemsize
        starting_ptr = wrapped_operands.data_ptr
        offsets = wrapped_operands.strides[: len(batch_indices[0])]  # type: ignore
        device_ptrs = []
        for index in batch_indices:
            device_ptrs.append(starting_ptr + itemsize * sum(o * i for o, i in zip(offsets, index, strict=True)))
    if tiling is not None:
        device_ptrs = [ptr + itemsize * tiling.stride * copy for copy in range(tiling.count) for ptr in device_ptrs]
    return tensor_wrapper.wrap_operand(np.array(device_ptrs, dtype=np.uint64))


def update_operands_ptr_array(
    ptr_operand: TensorHolder,
    wrapped_operands: WrappedOperand,
    stream_holder: StreamHolder,
    batch_indices: tuple[tuple[int, ...], ...] | None = None,
    tiling: PointerTiling | None = None,
):
    device_ptrs = get_operands_ptr_array(wrapped_operands, batch_indices, tiling)
    ptr_operand.copy_(device_ptrs, stream_holder=stream_holder)
