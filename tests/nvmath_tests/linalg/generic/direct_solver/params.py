# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from enum import Enum

import numpy as np
import pytest

from nvmath.bindings import cublas
from nvmath.linalg._internal.solver_utils import SolverBackend
from nvmath.linalg.generic import (
    DiagonalMatrixQualifier,
    GeneralMatrixQualifier,
    HermitianMatrixQualifier,
    SymmetricMatrixQualifier,
    TriangularMatrixQualifier,
)

from ....helpers import requires_cupy, requires_torch
from .solver_utils import create_lhs, create_rhs, make_spd_matrix, make_symmetric_indefinite_matrix

# Shared framework cases for tests parameterized by framework and memory space.
# "numpy/cupy" lets sample_matrix choose NumPy or CuPy based on use_cuda.
GPU_FRAMEWORK_CASES = (
    pytest.param("numpy/cupy", True, marks=requires_cupy, id="cupy"),
    pytest.param("torch", True, marks=requires_torch, id="torch-gpu"),
)

CPU_FRAMEWORK_CASES = (
    pytest.param("numpy/cupy", False, id="numpy"),
    pytest.param("torch", False, marks=requires_torch, id="torch-cpu"),
)

GPU_FRAMEWORKS = pytest.mark.parametrize("framework, use_cuda", GPU_FRAMEWORK_CASES)
CPU_FRAMEWORKS = pytest.mark.parametrize("framework, use_cuda", CPU_FRAMEWORK_CASES)
ALL_FRAMEWORK_CASES = CPU_FRAMEWORK_CASES + GPU_FRAMEWORK_CASES
ALL_FRAMEWORKS = pytest.mark.parametrize("framework, use_cuda", ALL_FRAMEWORK_CASES)

BATCH_FORMAT_COMBINATIONS = pytest.mark.parametrize(
    "batch_shape, lhs_batch_format, rhs_batch_format",
    [
        pytest.param(None, None, None, id="none"),
        pytest.param((4,), "explicit", "explicit", id="explicit-explicit"),
        pytest.param((4,), "explicit", "implicit", id="explicit-implicit-b4"),
        pytest.param((2, 3), "explicit", "implicit", id="explicit-implicit-2x3"),
        pytest.param((3, 2), "implicit", "explicit", id="implicit-explicit"),
        pytest.param((2, 2), "implicit", "implicit", id="implicit-implicit"),
    ],
)

BATCH_FORMATS = pytest.mark.parametrize(
    "batch_shape, batch_format",
    [
        pytest.param(None, None, id="non-batched"),
        pytest.param((2,), "explicit", id="explicit"),
        pytest.param((2, 3), "implicit", id="implicit"),
    ],
)

REAL_DTYPES = ("float32", "float64")
COMPLEX_DTYPES = ("complex64", "complex128")

ALL_DTYPES = pytest.mark.parametrize("dtype", REAL_DTYPES + COMPLEX_DTYPES)
REAL_ONLY_DTYPES = pytest.mark.parametrize("dtype", REAL_DTYPES)
COMPLEX_ONLY_DTYPES = pytest.mark.parametrize("dtype", COMPLEX_DTYPES)

# The problem size the qualifier tests share, and the defaults SolverPath builds with.
N = 8
NRHS = 2
BATCH_SHAPE = (3,)


class Structure(Enum):
    """The LHS structures a matrix qualifier can describe."""

    general = 1
    symmetric = 2
    hermitian = 3
    triangular = 4
    diagonal = 5

    def create(self, **kwargs):
        """Build a qualifier of this structure, forwarding the constructor's arguments."""
        return _STRUCTURE_CONSTRUCTORS[self].create(**kwargs)


_STRUCTURE_CONSTRUCTORS = {
    Structure.general: GeneralMatrixQualifier,
    Structure.symmetric: SymmetricMatrixQualifier,
    Structure.hermitian: HermitianMatrixQualifier,
    Structure.triangular: TriangularMatrixQualifier,
    Structure.diagonal: DiagonalMatrixQualifier,
}


class QualifierShape(Enum):
    """The array forms a single-element qualifier can arrive in."""

    zero_dim = 1
    one_element = 2

    def of(self, qualifier):
        """Return `qualifier`, which create() hands back 0-d, in this form."""
        return qualifier if self is QualifierShape.zero_dim else np.atleast_1d(qualifier)


class Uplo(Enum):
    """The triangle of a square matrix that holds the data.

    Wrapping :class:`cublas.FillMode` keeps the LOWER/UPPER branching in one place: tests
    need the fill mode to build a qualifier, and a mask selecting the named triangle.
    """

    lower = 1
    upper = 2

    @property
    def fill_mode(self) -> cublas.FillMode:
        """The enum member the API takes."""
        return cublas.FillMode.LOWER if self is Uplo.lower else cublas.FillMode.UPPER

    def select(self, xp, a):
        """A mask over `a`, in the array package `xp`, that is true on this triangle."""
        ones = xp.ones_like(a)
        return (xp.tril(ones) if self is Uplo.lower else xp.triu(ones)) != 0

    def mask(self, n: int):
        """A NumPy boolean mask of shape ``(n, n)`` that is true on this triangle."""
        return self.select(np, np.ones((n, n), dtype=bool))


class SolverPath(Enum):
    """One factorization a Hermitian or symmetric LHS qualifier can select.

    A test parameterized over this enum gets the qualifier that selects the path, an LHS
    the path can factorize, and the backend selection must resolve to, from the member
    alone. Each carries, in order, that ``backend``, whether the qualifier claims
    ``positive_definite``, and whether the path accepts ``batched`` operands.
    """

    cholesky = (SolverBackend.CUSOLVER_POTRF_POTRS, True, False)
    bunch_kaufman = (SolverBackend.CUSOLVER_SYTRF_SYTRS, False, False)
    batched_cholesky = (SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED, True, True)

    def __init__(self, backend, positive_definite, batched):
        self.backend = backend
        self.positive_definite = positive_definite
        self.batched = batched

    def structure(self, dtype="float64") -> Structure:
        """The structure a user would name for an LHS of `dtype` on this path.

        Either spelling is accepted for a real dtype. They diverge for a complex one:
        POTRF factorizes Hermitian matrices and SYTRF symmetric ones.
        """
        if not self.positive_definite:
            return Structure.symmetric
        return Structure.hermitian if "complex" in str(dtype) else Structure.symmetric

    def qualifier(self, dtype="float64", uplo=Uplo.lower):
        """A qualifier naming `uplo` that selects this path for `dtype`."""
        return self.structure(dtype).create(uplo=uplo.fill_mode, positive_definite=self.positive_definite)

    def make_matrix(self, framework="numpy/cupy", dtype="float64", n=N, use_cuda=False):
        """One LHS matrix this path can factorize.

        Hermitian positive definite for Cholesky and symmetric indefinite for
        Bunch-Kaufman, which for a complex dtype differ structurally as well.
        """
        return self._matrix_builder(framework, dtype, n, use_cuda)

    def operands(self, framework="numpy/cupy", dtype="float64", use_cuda=False, *, n=N, nrhs=None, batch_format=None):
        """The canonical system for this path, batched if the path is.

        `nrhs=None` means the path's own default. `batch_format` names the form both
        operands take on a batched path, implicit by default, and must be None otherwise.
        """
        if self.batched:
            batch_format = batch_format or "implicit"
            return self.batched_operands(
                framework,
                dtype,
                use_cuda,
                n=n,
                nrhs=nrhs,
                lhs_batch_format=batch_format,
                rhs_batch_format=batch_format,
            )
        assert batch_format is None, f"The {self.name} path takes no batching form."
        b = create_rhs(framework, dtype, n, NRHS if nrhs is None else nrhs, use_cuda)
        return self.make_matrix(framework, dtype, n, use_cuda), b

    def batched_operands(
        self,
        framework="numpy/cupy",
        dtype="float64",
        use_cuda=False,
        *,
        n=N,
        nrhs=None,
        batch_shape=BATCH_SHAPE,
        lhs_batch_format="implicit",
        rhs_batch_format="implicit",
    ):
        """A batched system in the named batching forms, available on every path.

        `nrhs=None` gives a single right-hand side, spelled as a batch of ``(n,)``
        vectors when explicitly batched and ``(*batch_shape, n, 1)`` when implicitly so.
        """
        a = create_lhs(
            framework,
            dtype,
            n,
            use_cuda,
            batch_shape=batch_shape,
            batch_format=lhs_batch_format,
            make_matrix=self._matrix_builder,
        )
        b = create_rhs(framework, dtype, n, nrhs, use_cuda, batch_shape=batch_shape, batch_format=rhs_batch_format)
        return a, b

    @property
    def _matrix_builder(self):
        """The solver_utils builder for this path's matrix."""
        return make_spd_matrix if self.positive_definite else make_symmetric_indefinite_matrix


ALL_PATHS = pytest.mark.parametrize("path", SolverPath)
NON_BATCHED_PATHS = pytest.mark.parametrize("path", (SolverPath.cholesky, SolverPath.bunch_kaufman))

# Every path, crossed with the batching forms it accepts, which reach the backend
# differently: an explicit batch is a sequence of tensors gathered one data_ptr at a time,
# an implicit one a single strided tensor indexed by batch.
PATH_BATCH_FORMATS = pytest.mark.parametrize(
    "path, batch_format",
    [
        pytest.param(SolverPath.cholesky, None, id="cholesky"),
        pytest.param(SolverPath.bunch_kaufman, None, id="bunch_kaufman"),
        pytest.param(SolverPath.batched_cholesky, "explicit", id="batched_cholesky-explicit"),
        pytest.param(SolverPath.batched_cholesky, "implicit", id="batched_cholesky-implicit"),
    ],
)
