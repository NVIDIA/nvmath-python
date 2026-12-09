# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
**Batched Cholesky** for :func:`~nvmath.linalg.direct_solver`: describing a batch of
left-hand sides as positive definite selects a Cholesky factorization, as it does for a
single matrix in ``example12_cholesky_qualifiers.py``.

Here ``a`` has shape ``(n_batch, n, n)`` and ``b`` has shape ``(n_batch, n, nrhs)``, so a
single call solves ``n_batch * nrhs`` systems.

Only the triangle named by ``uplo`` is read, in every batch entry, which the NaNs below
demonstrate.
"""

import numpy as np

import nvmath.linalg as la

# Matrix order, batch count, and number of right-hand sides per batch entry.
n = 8
n_batch = 3
nrhs = 4

rng = np.random.default_rng(0)

# A batch of symmetric positive definite matrices, each built as l @ l.T.
ell = np.tril(rng.standard_normal((n_batch, n, n))) + (n + 1) * np.eye(n)
a = ell @ ell.swapaxes(-1, -2)

# Every column differs, so each one is solved against its own matrix.
b = rng.standard_normal((n_batch, n, nrhs))

# The positive definite claim is what selects Cholesky (POTRF/POTRS) over LU.
qualifiers = la.SymmetricMatrixQualifier.create(uplo=la.FillMode.LOWER, positive_definite=True)

# Only the lower triangle of each batch entry is read, so the upper one may hold anything.
a_lower = a.copy()
rows, cols = np.triu_indices(n, k=1)
a_lower[:, rows, cols] = np.nan

x = la.direct_solver(a_lower, b, qualifiers=qualifiers)

# The NaNs were never read, so the solution is finite and solves the full system.
assert np.isfinite(x).all()

print(x)

print(f"Inputs were of types {type(a_lower)} and {type(b)}; result type is {type(x)}.")
assert isinstance(x, np.ndarray)

np.testing.assert_allclose(a @ x, b, rtol=1e-4, atol=1e-5)

# Host operands do not require an explicit device synchronization call.
