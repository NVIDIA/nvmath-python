# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the qualifiers argument, which picks the factorization: LU by default, Cholesky
when the LHS is claimed positive definite Hermitian (symmetric positive definite for a
real dtype), and Bunch-Kaufman (SYTRF/SYTRS) when it claims symmetry alone.

Cholesky, batched Cholesky and Bunch-Kaufman are the members of ``SolverPath``, which
carries the qualifier that selects a path, an LHS the path can factorize, and the backend
selection must resolve to. A test parameterized over ``ALL_PATHS`` therefore covers every
factorization without knowing which spelling or which matrix each one needs;
``PATH_BATCH_FORMATS`` crosses that with the batching forms each path accepts. Tests are
grouped by what they pin down:

- ``TestQualifierValidation``: the argument itself, independent of any factorization.
- ``TestSelection``: which backend a qualifier resolves to, asserted on ``solver.backend``
  rather than on the solution, which every backend gets right for a positive definite LHS.
- ``TestSharedContracts`` and ``TestNonBatchedContracts``: what several paths promise.
- ``TestCholesky``, ``TestBatchedCholesky``, ``TestBunchKaufman``: what one path does, or
  refuses, and the others do not.

Tests spell the qualifier the way a user would, matching the dtype: symmetric for real
operands, Hermitian for complex ones. The cross combinations, and the cases neither
spelling covers, are in ``TestSelection``.
"""

import numpy as np
import pytest

from nvmath.bindings import cusolver, cusolverDn
from nvmath.linalg._internal.solver_utils import CUSOLVER_VERSION_MISSING_POTRF_STATUS, SolverBackend
from nvmath.linalg.generic import DirectSolver, direct_solver, matrix_qualifiers_dtype

from ....helpers import requires_cupy
from ...utils import sample_matrix
from .operand_utils import copy_operand, with_lhs_layout, with_rhs_layout
from .params import (
    ALL_DTYPES,
    ALL_FRAMEWORKS,
    ALL_PATHS,
    BATCH_FORMAT_COMBINATIONS,
    BATCH_SHAPE,
    COMPLEX_ONLY_DTYPES,
    NON_BATCHED_PATHS,
    NRHS,
    PATH_BATCH_FORMATS,
    REAL_ONLY_DTYPES,
    N,
    QualifierShape,
    SolverPath,
    Structure,
    Uplo,
)
from .solver_utils import (
    create_rhs,
    hide_unreferenced_triangle,
    make_well_conditioned_matrix,
    run_stateful_test,
    verify_solution,
)

# Hermitian and symmetric describe the same real matrices, so a real LHS accepts either.
REAL_SPELLINGS = pytest.mark.parametrize("structure", (Structure.hermitian, Structure.symmetric))
BATCH_FORMATS_ONLY = pytest.mark.parametrize("batch_format", ("explicit", "implicit"))


def selected_backend(a, b, qualifiers):
    """The backend DirectSolver resolves `qualifiers` to, which construction settles."""
    with DirectSolver(a, b, qualifiers=qualifiers) as solver:
        return solver.backend


class TestQualifierValidation:
    """The qualifiers argument itself, independent of which factorization it names."""

    @requires_cupy
    @pytest.mark.parametrize("shape", QualifierShape)
    def test_single_element_forms_are_accepted(self, shape):
        """create() returns a 0-d array, accepted alongside the 1-element form."""
        path = SolverPath.cholesky
        a, b = path.operands(use_cuda=True)
        x = direct_solver(a, b, qualifiers=shape.of(path.qualifier()))
        verify_solution(a, b, x)

    @pytest.mark.parametrize("structure", (Structure.triangular, Structure.diagonal))
    def test_unsupported_structures_are_rejected(self, structure):
        """Only general, Hermitian and symmetric LHS structures map onto a factorization."""
        a, b = SolverPath.cholesky.operands()
        with pytest.raises(ValueError, match="supports a general, Hermitian, or symmetric LHS qualifier"):
            DirectSolver(a, b, qualifiers=structure.create())

    def test_conjugate_lhs_is_rejected(self):
        """No factorization here has a conjugating variant."""
        a, b = SolverPath.cholesky.operands()
        qualifiers = Structure.hermitian.create(positive_definite=True, conjugate=True)
        with pytest.raises(ValueError, match="does not support a conjugate LHS operand"):
            DirectSolver(a, b, qualifiers=qualifiers)

    def test_multi_element_qualifier_is_rejected(self):
        """DirectSolver takes a single qualifier, describing the LHS."""
        a, b = SolverPath.cholesky.operands()
        with pytest.raises(ValueError, match="must hold a single element"):
            DirectSolver(a, b, qualifiers=np.zeros(2, dtype=matrix_qualifiers_dtype))

    @pytest.mark.parametrize(
        "qualifiers",
        (
            np.array(1),
            np.array(("ge", False), dtype=[("abbreviation", "U2"), ("conjugate", np.bool_)]),
        ),
    )
    def test_invalid_dtype_is_rejected(self, qualifiers):
        """Qualifiers must use the complete public structured dtype."""
        a, b = SolverPath.cholesky.operands()
        with pytest.raises(ValueError, match="dtype 'matrix_qualifiers_dtype'"):
            DirectSolver(a, b, qualifiers=qualifiers)


class TestSelection:
    """Which backend a qualifier resolves to, asserted on rather than inferred."""

    @ALL_PATHS
    @pytest.mark.parametrize("uplo", Uplo)
    def test_path_qualifier_selects_its_backend(self, path, uplo):
        """The qualifier a user writes for a path must actually reach that path.

        uplo is crossed because it rides the same record as the structure and the claim.
        """
        a, b = path.operands()
        assert selected_backend(a, b, path.qualifier(uplo=uplo)) is path.backend

    @pytest.mark.parametrize(
        "path, expected",
        (
            (SolverPath.cholesky, SolverBackend.CUSOLVER_GETRF_GETRS),
            (SolverPath.batched_cholesky, SolverBackend.CUBLAS_GETRF_GETRS_BATCHED),
        ),
    )
    def test_no_qualifier_selects_lu(self, path, expected):
        """Omitting qualifiers leaves LU in place, on cuBLAS when the input is batched.

        The path supplies only the operands, so the expected backend is spelled out.
        """
        a, b = path.operands()
        assert selected_backend(a, b, None) is expected

    @requires_cupy
    def test_general_qualifier_selects_lu(self):
        """A general qualifier leaves LU in place, on a matrix with no structure at all."""
        a = make_well_conditioned_matrix("numpy/cupy", "float64", N, True)
        b = create_rhs("numpy/cupy", "float64", N, NRHS, True)
        qualifiers = Structure.general.create()

        assert selected_backend(a, b, qualifiers) is SolverBackend.CUSOLVER_GETRF_GETRS
        verify_solution(a, b, direct_solver(a, b, qualifiers=qualifiers))

    @requires_cupy
    @REAL_ONLY_DTYPES
    @REAL_SPELLINGS
    def test_either_spelling_selects_cholesky_for_real_dtypes(self, dtype, structure):
        """A real Hermitian matrix is symmetric, so either claim reaches Cholesky."""
        a, b = SolverPath.cholesky.operands(dtype=dtype, use_cuda=True)
        qualifiers = structure.create(positive_definite=True)

        assert selected_backend(a, b, qualifiers) is SolverBackend.CUSOLVER_POTRF_POTRS
        verify_solution(a, b, direct_solver(a, b, qualifiers=qualifiers))

    @REAL_ONLY_DTYPES
    @REAL_SPELLINGS
    def test_either_spelling_selects_bunch_kaufman_for_real_dtypes(self, dtype, structure):
        """Dropping the definiteness claim reaches Bunch-Kaufman, from either spelling."""
        a, b = SolverPath.bunch_kaufman.operands(dtype=dtype)
        qualifiers = structure.create()

        assert selected_backend(a, b, qualifiers) is SolverBackend.CUSOLVER_SYTRF_SYTRS
        verify_solution(a, b, direct_solver(a, b, qualifiers=qualifiers))

    @COMPLEX_ONLY_DTYPES
    def test_complex_symmetric_positive_definite_warns_and_uses_bunch_kaufman(self, dtype):
        """A complex symmetric LHS reaches SYTRF, and a claim it cannot use warns.

        Positive definiteness says nothing about a complex symmetric matrix, but SYTRF
        does factorize it as described, so the claim is dropped rather than refused.
        """
        a, b = SolverPath.bunch_kaufman.operands(dtype=dtype)
        qualifiers = Structure.symmetric.create(positive_definite=True)

        with pytest.warns(UserWarning, match="MatrixProperty.POSITIVE_DEFINITE is ignored"):
            x = direct_solver(a, b, qualifiers=qualifiers)
        verify_solution(a, b, x)

        with pytest.warns(UserWarning, match="MatrixProperty.POSITIVE_DEFINITE is ignored"):
            assert selected_backend(a, b, qualifiers) is SolverBackend.CUSOLVER_SYTRF_SYTRS

    @COMPLEX_ONLY_DTYPES
    def test_complex_hermitian_indefinite_is_rejected(self, dtype):
        """cuSOLVER has no hetrf, so a complex Hermitian LHS must claim definiteness."""
        a, b = SolverPath.bunch_kaufman.operands(dtype=dtype)
        with pytest.raises(ValueError, match="Hermitian LHS qualifier without MatrixProperty.POSITIVE_DEFINITE"):
            DirectSolver(a, b, qualifiers=Structure.hermitian.create())

    @BATCH_FORMATS_ONLY
    def test_batched_bunch_kaufman_is_rejected(self, batch_format):
        """cuSOLVER has no batched sytrf, so the indefinite path refuses batched input."""
        path = SolverPath.bunch_kaufman
        a, b = path.batched_operands(lhs_batch_format=batch_format, rhs_batch_format=batch_format)
        with pytest.raises(ValueError, match="which cuSOLVER does not provide for batched input"):
            DirectSolver(a, b, qualifiers=path.qualifier())


@PATH_BATCH_FORMATS
class TestSharedContracts:
    """What every factorization promises, run once per path and batching form."""

    @ALL_FRAMEWORKS
    @ALL_DTYPES
    @pytest.mark.parametrize("uplo", Uplo)
    def test_solves_system(self, path, batch_format, framework, use_cuda, dtype, uplo):
        """Solving works on every path, for every framework, dtype and uplo.

        dtype and uplo are crossed because they interact: naming the upper triangle
        flips which entries of a complex LHS POTRF has to conjugate.
        """
        a, b = path.operands(framework, dtype, use_cuda, batch_format=batch_format)
        with DirectSolver(a, b, qualifiers=path.qualifier(dtype, uplo)) as solver:
            solver.plan()
            solver.factorize().raise_if_failed()
            verify_solution(a, b, solver.solve())

    @ALL_FRAMEWORKS
    @pytest.mark.parametrize("uplo", Uplo)
    @pytest.mark.parametrize("order", ("C", "F"))
    def test_only_named_triangle_is_read(self, path, batch_format, framework, use_cuda, uplo, order):
        """Every path must read only the triangle named by uplo, in every batch entry.

        The other triangle is poisoned, so reading it corrupts the solution while the
        reference check uses the clean matrix. Both orders are covered because the LHS
        is copied into a column-major buffer, which must not transpose that triangle.
        """
        a, b = path.operands(framework, "float64", use_cuda, batch_format=batch_format)
        poisoned = with_lhs_layout(hide_unreferenced_triangle(a, uplo), order)

        x = direct_solver(poisoned, b, qualifiers=path.qualifier(uplo=uplo))

        verify_solution(a, b, x)

    @ALL_FRAMEWORKS
    def test_repeated_factorize_reads_the_user_lhs(self, path, batch_format, framework, use_cuda):
        """A second factorize() must re-read the caller's LHS, not the factors left behind.

        Every path overwrites the execution buffer, so the second answer would be wrong.
        """
        a, b = path.operands(framework, "float64", use_cuda, batch_format=batch_format)
        with DirectSolver(a, b, qualifiers=path.qualifier()) as solver:
            solver.plan()
            solver.factorize().raise_if_failed()
            verify_solution(a, b, solver.solve())

            solver.factorize().raise_if_failed()
            verify_solution(a, b, solver.solve())

    @ALL_FRAMEWORKS
    def test_stateful_reuse(self, path, batch_format, framework, use_cuda):
        """Resetting the operands and refactorizing works on every path."""
        a, b = path.operands(framework, "float64", use_cuda, batch_format=batch_format)
        a1, b1 = path.operands(framework, "float64", use_cuda, batch_format=batch_format)
        run_stateful_test(a, b, a1=a1, b1=b1, qualifiers=path.qualifier())

    @requires_cupy
    def test_honors_user_handle(self, path, batch_format):
        """Every path runs on cuSOLVER, so a user-provided handle is used, not ignored."""
        a, b = path.operands(use_cuda=True, batch_format=batch_format)
        handle = cusolverDn.create()
        try:
            x = direct_solver(a, b, options={"handle": handle}, qualifiers=path.qualifier())
            verify_solution(a, b, x)
        finally:
            cusolverDn.destroy(handle)

    @requires_cupy
    def test_inplace_a_rejects_row_major_lhs(self, path, batch_format):
        """Every path factorizes the LHS buffer in place, so it must be column-major.

        The column-major case this guard lets through is covered by the tests below.
        """
        a, b = path.operands(use_cuda=True, batch_format=batch_format)
        a_c = with_lhs_layout(a, "C")
        with pytest.raises(ValueError, match=f"{path.backend.name} backend requires a column-major LHS execution"):
            DirectSolver(a_c, b, options={"inplace_a": True}, qualifiers=path.qualifier())

    @requires_cupy
    def test_inplace_a_reset_and_refactorize(self, path, batch_format):
        """With inplace_a the LHS holds the factors, so a reset must supply a fresh one."""
        a, b = path.operands(use_cuda=True, batch_format=batch_format)
        a_f = with_lhs_layout(a, "F")
        reference = copy_operand(a_f)

        with DirectSolver(a_f, b, options={"inplace_a": True}, qualifiers=path.qualifier()) as solver:
            solver.plan()
            solver.factorize().raise_if_failed()
            verify_solution(reference, b, solver.solve())

            # a_f now holds the factors; hand back a fresh matrix and redo it.
            a1, _ = path.operands(use_cuda=True, batch_format=batch_format)
            a1_f = with_lhs_layout(a1, "F")
            reference1 = copy_operand(a1_f)
            solver.reset_operands(a=a1_f, b=b)
            solver.factorize().raise_if_failed()
            verify_solution(reference1, b, solver.solve())


@NON_BATCHED_PATHS
class TestNonBatchedContracts:
    """Contracts checked against a single matrix, where a mask over it is meaningful."""

    @requires_cupy
    @pytest.mark.parametrize("uplo", Uplo)
    def test_inplace_a_overwrites_only_the_named_triangle(self, path, uplo):
        """With inplace_a, the factor is written into the named triangle only.

        Unlike GETRF, which overwrites the whole LHS with L and U.
        """
        a, b = path.operands(use_cuda=True)
        a_f = with_lhs_layout(a, "F")
        before = copy_operand(a_f).get()

        with DirectSolver(a_f, b, options={"inplace_a": True}, qualifiers=path.qualifier(uplo=uplo)) as solver:
            solver.plan()
            solver.factorize().raise_if_failed()
            verify_solution(copy_operand(a), b, solver.solve())

        after = a_f.get()
        named = uplo.mask(N)
        assert not np.allclose(before[named], after[named]), "the factor was not written to the named triangle"
        assert np.array_equal(before[~named], after[~named]), "the unreferenced triangle was modified"

    @pytest.mark.parametrize("order", ("C", "F"))
    def test_inplace_a_with_host_lhs(self, path, order):
        """Host operands are staged through a column-major buffer, so any order is taken.

        factorize() copies that buffer back into the caller's 'a', where the
        named-triangle contract holds too: only that triangle comes back changed.
        """
        a, b = path.operands()
        a = with_lhs_layout(a, order)
        before = copy_operand(a)

        with DirectSolver(a, b, options={"inplace_a": True}, qualifiers=path.qualifier()) as solver:
            solver.plan()
            solver.factorize().raise_if_failed()
            verify_solution(before, b, solver.solve())

        named = Uplo.lower.mask(N)
        assert not np.allclose(before[named], a[named]), "the factor was not written back to the LHS"
        assert np.array_equal(before[~named], a[~named]), "the unreferenced triangle was modified"


class TestCholesky:
    """What only Cholesky does."""

    path = SolverPath.cholesky

    @requires_cupy
    def test_non_positive_definite_lhs_is_reported(self):
        """The claim is never verified, so POTRF failure surfaces as a status.

        Chaining the calls covers both reporting paths: factorize() raises under
        blocking execution, otherwise the info object does. On the one cuSOLVER that
        may report nothing here, the constructor warns instead.
        """
        a, b = self.path.operands(use_cuda=True)
        # Negating a diagonal entry keeps the matrix Hermitian but makes it indefinite.
        a[0, 0] = -a[0, 0]

        if cusolver.get_version() == CUSOLVER_VERSION_MISSING_POTRF_STATUS:
            with (
                pytest.warns(RuntimeWarning, match="negative pivot"),
                DirectSolver(a, b, qualifiers=self.path.qualifier()) as solver,
            ):
                solver.plan()
                # The factorization fails, and this cuSOLVER reports success for this LHS.
                solver.factorize().raise_if_failed()
        else:
            with DirectSolver(a, b, qualifiers=self.path.qualifier()) as solver:
                solver.plan()
                with pytest.raises(RuntimeError, match="^Factorization failed"):
                    solver.factorize().raise_if_failed()


class TestBatchedCholesky:
    """What only the batched Cholesky path does, or refuses."""

    path = SolverPath.batched_cholesky

    @ALL_FRAMEWORKS
    @BATCH_FORMAT_COMBINATIONS
    @pytest.mark.parametrize("uplo", Uplo)
    def test_solves_every_batching_form(self, framework, use_cuda, batch_shape, lhs_batch_format, rhs_batch_format, uplo):
        """Every batching form works, including the mixed ones.

        The LHS and RHS forms are independent, so each side gets explicit and implicit;
        the `none` case checks the shared helpers against the non-batched path.
        """
        a, b = self.path.batched_operands(
            framework,
            use_cuda=use_cuda,
            batch_shape=batch_shape,
            lhs_batch_format=lhs_batch_format,
            rhs_batch_format=rhs_batch_format,
        )
        with DirectSolver(a, b, qualifiers=self.path.qualifier(uplo=uplo)) as solver:
            solver.plan()
            solver.factorize().raise_if_failed()
            verify_solution(a, b, solver.solve())

    @ALL_FRAMEWORKS
    @BATCH_FORMAT_COMBINATIONS
    def test_solves_multiple_rhs(self, framework, use_cuda, batch_shape, lhs_batch_format, rhs_batch_format):
        """nrhs > 1 works in every batching form, though potrsBatched solves one column.

        The extra columns reach it as batch entries of their own, against an LHS array
        repeating every factor, which is why the batching forms are crossed again here.
        """
        a, b = self.path.batched_operands(
            framework,
            use_cuda=use_cuda,
            batch_shape=batch_shape,
            lhs_batch_format=lhs_batch_format,
            rhs_batch_format=rhs_batch_format,
            nrhs=NRHS,
        )
        with DirectSolver(a, b, qualifiers=self.path.qualifier()) as solver:
            solver.plan()
            solver.factorize().raise_if_failed()
            verify_solution(a, b, solver.solve())

    @ALL_FRAMEWORKS
    @BATCH_FORMATS_ONLY
    @pytest.mark.parametrize(
        "inplace_a, inplace_b, rhs_layout",
        ((True, False, "F"), (False, True, "F"), (True, True, "padded-F")),
    )
    def test_multiple_rhs_inplace(self, framework, use_cuda, batch_format, inplace_a, inplace_b, rhs_layout):
        """Several right-hand sides work whether or not the operands are overwritten."""
        a, b = self.path.batched_operands(
            framework,
            use_cuda=use_cuda,
            lhs_batch_format=batch_format,
            rhs_batch_format=batch_format,
            nrhs=NRHS,
        )
        a = with_lhs_layout(a, "F")
        b = with_rhs_layout(b, rhs_layout)
        a_reference = copy_operand(a)
        b_reference = copy_operand(b)

        options = {"inplace_a": inplace_a, "inplace_b": inplace_b}
        x = direct_solver(a, b, options=options, qualifiers=self.path.qualifier())

        verify_solution(a_reference, b_reference, x)

    @ALL_FRAMEWORKS
    @BATCH_FORMATS_ONLY
    def test_stateful_reuse_with_multiple_rhs(self, framework, use_cuda, batch_format):
        """A reset rebuilds the per-column pointer arrays, which only nrhs > 1 tiles."""
        kwargs = {"lhs_batch_format": batch_format, "rhs_batch_format": batch_format, "nrhs": NRHS}
        a, b = self.path.batched_operands(framework, use_cuda=use_cuda, **kwargs)
        a1, b1 = self.path.batched_operands(framework, use_cuda=use_cuda, **kwargs)
        run_stateful_test(a, b, a1=a1, b1=b1, qualifiers=self.path.qualifier())

    @requires_cupy
    def test_factorize_info_is_per_batch(self):
        """POTRF Batched reports a status per batch entry, so only the bad one is nonzero.

        Device operands make execution non-blocking, so the status can be inspected
        instead of being raised from factorize().
        """
        a, b = self.path.batched_operands(use_cuda=True)
        # Negating a diagonal entry keeps that one matrix Hermitian but makes it indefinite.
        bad_batch = 1
        a[bad_batch, 0, 0] = -a[bad_batch, 0, 0]

        with DirectSolver(a, b, qualifiers=self.path.qualifier()) as solver:
            solver.plan()
            info = solver.factorize()
            status = info.get_value()

            assert status.shape == BATCH_SHAPE
            assert status[bad_batch] != 0, "the indefinite batch entry was not reported"
            assert all(status[i] == 0 for i in range(BATCH_SHAPE[0]) if i != bad_batch), (
                f"a positive definite batch entry was reported as failed: {status}"
            )
            with pytest.raises(RuntimeError, match="^Factorization failed"):
                info.raise_if_failed()


class TestBunchKaufman:
    """What only Bunch-Kaufman does."""

    path = SolverPath.bunch_kaufman

    @requires_cupy
    @pytest.mark.parametrize("nrhs", (1, 3))
    def test_accepts_any_nrhs(self, nrhs):
        """Xsytrs takes any nrhs, including the single one the other tests here build."""
        a, b = self.path.operands(use_cuda=True, nrhs=nrhs)
        x = direct_solver(a, b, qualifiers=self.path.qualifier())
        verify_solution(a, b, x)

    @requires_cupy
    @pytest.mark.parametrize("release_method", ("factorize", "solve"))
    def test_release_workspace(self, release_method):
        """Either phase can release the workspace SYTRF and Xsytrs share.

        This is the only path whose solve() allocates a workspace rather than just
        releasing one, so it is the only one where the next phase has to allocate again.
        """
        a, b = self.path.operands(use_cuda=True)
        with DirectSolver(a, b, qualifiers=self.path.qualifier()) as solver:
            solver.plan()
            for _ in range(2):
                solver.factorize(release_workspace=release_method == "factorize").raise_if_failed()
                verify_solution(a, b, solver.solve(release_workspace=release_method == "solve"))

    @ALL_FRAMEWORKS
    @pytest.mark.parametrize("uplo", Uplo)
    def test_handles_a_two_by_two_pivot_block(self, framework, use_cuda, uplo):
        """A zero diagonal forces a 2x2 block of D, which SYTRF flags with a negative pivot.

        That is the case the int32-to-int64 pivot widening would corrupt if it dropped
        the sign, and [[0, 1], [1, 0]] admits no diagonal pivot at all: its eigenvalues
        are 1 and -1, so it is nonsingular but has no LDL^T with diagonal D.
        """
        # Built by assignment so that the operands belong to the framework under test.
        a = sample_matrix(framework, "float64", (2, 2), use_cuda)
        a[0, 0] = a[1, 1] = 0.0
        a[0, 1] = a[1, 0] = 1.0
        b = sample_matrix(framework, "float64", (2, 1), use_cuda)
        b[0, 0], b[1, 0] = 3.0, 5.0

        x = direct_solver(a, b, qualifiers=self.path.qualifier(uplo=uplo))

        verify_solution(a, b, x)

    @requires_cupy
    def test_reports_a_singular_lhs(self):
        """SYTRF reports a zero on the diagonal of D, which makes the solve impossible."""
        a, b = self.path.operands(use_cuda=True)
        a[:] = 0

        with DirectSolver(a, b, qualifiers=self.path.qualifier()) as solver:
            solver.plan()
            with pytest.raises(RuntimeError, match="^Factorization failed"):
                solver.factorize().raise_if_failed()
