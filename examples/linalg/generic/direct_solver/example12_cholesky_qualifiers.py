# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example shows how to select a Cholesky factorization instead of the default LU, by
describing the left-hand side with a matrix qualifier.

Cholesky reads only the triangle named by ``uplo``, which the NaNs below demonstrate. The
positive definite claim is not verified: an indefinite matrix is reported through
:class:`~nvmath.linalg.FactorizeInfo`.

The operands here are real, so ``a`` is described with a
:class:`~nvmath.linalg.SymmetricMatrixQualifier`; for complex operands use
:class:`~nvmath.linalg.HermitianMatrixQualifier`, as in
``example12_cholesky_stateful_reuse.py``.
"""

import numpy as np

import nvmath.linalg as la

# Matrix order and number of right-hand sides (columns of 'b').
n = 8
nrhs = 2

rng = np.random.default_rng(0)

# A symmetric positive definite matrix, built as l @ l.T from a triangular factor.
ell = np.tril(rng.standard_normal((n, n))) + (n + 1) * np.eye(n)
a = ell @ ell.T

b = np.ones((n, nrhs))

# The positive definite claim is what selects Cholesky (POTRF/POTRS) over LU.
qualifiers = la.SymmetricMatrixQualifier.create(uplo=la.FillMode.LOWER, positive_definite=True)

# Only the lower triangle is read, so the upper one may hold anything.
a_lower = a.copy()
a_lower[np.triu_indices(n, k=1)] = np.nan

x = la.direct_solver(a_lower, b, qualifiers=qualifiers)

# The NaNs were never read, so the solution is finite and solves the full system.
assert np.isfinite(x).all()

print(x)

print(f"Inputs were of types {type(a_lower)} and {type(b)}; result type is {type(x)}.")
assert isinstance(x, np.ndarray)

np.testing.assert_allclose(a @ x, b, rtol=1e-4, atol=1e-5)

# Host operands do not require an explicit device synchronization call.
