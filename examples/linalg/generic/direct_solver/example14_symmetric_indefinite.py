# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
**Symmetric indefinite** systems for :func:`~nvmath.linalg.direct_solver`: describing the
left-hand side as symmetric *without* claiming positive definiteness selects a
Bunch-Kaufman factorization (SYTRF/SYTRS).

Use it for a matrix that is symmetric but has eigenvalues of both signs. It accepts any
number of right-hand sides, but has no batched form: for a batch of matrices, use the
default LU factorization by omitting ``qualifiers``.

Only the triangle named by ``uplo`` is read, which the NaNs below demonstrate.
"""

import numpy as np

import nvmath.linalg as la

# Matrix order and number of right-hand sides.
n = 8
nrhs = 3

rng = np.random.default_rng(0)

# A symmetric matrix with eigenvalues of both signs, built as q @ diag(s) @ q.T.
q, _ = np.linalg.qr(rng.standard_normal((n, n)))
eigenvalues = np.linspace(1.0, 0.1, n) * np.resize([1.0, -1.0], n)
a = q @ np.diag(eigenvalues) @ q.T

b = rng.standard_normal((n, nrhs))

# Omitting positive_definite is what selects Bunch-Kaufman (SYTRF/SYTRS).
qualifiers = la.SymmetricMatrixQualifier.create(uplo=la.FillMode.LOWER)

# Only the lower triangle is read, so the upper one may hold anything.
a_lower = a.copy()
rows, cols = np.triu_indices(n, k=1)
a_lower[rows, cols] = np.nan

x = la.direct_solver(a_lower, b, qualifiers=qualifiers)

# The NaNs were never read, so the solution is finite and solves the full system.
assert np.isfinite(x).all()

print(x)

print(f"Inputs were of types {type(a_lower)} and {type(b)}; result type is {type(x)}.")
assert isinstance(x, np.ndarray)

np.testing.assert_allclose(a @ x, b, rtol=1e-4, atol=1e-5)

# Host operands do not require an explicit device synchronization call.
