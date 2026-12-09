# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example uses a qualifier-selected Cholesky factorization with the stateful
:class:`nvmath.linalg.DirectSolver` API: the factors are computed once and reused for
every right-hand side via :meth:`~nvmath.linalg.DirectSolver.reset_operands`.

The operands here are complex, so ``a`` is described with a
:class:`~nvmath.linalg.HermitianMatrixQualifier`. Cholesky factorizes Hermitian matrices,
so this is the only accepted spelling for a complex dtype; for real operands a symmetric
qualifier works too, as in ``example12_cholesky_qualifiers.py``.

Since the positive definite claim is not verified, it is worth checking the status
returned by :meth:`~nvmath.linalg.DirectSolver.factorize`.
"""

import cupy as cp

import nvmath.linalg as la

# Matrix order and number of right-hand sides (columns of 'b').
n = 8
nrhs = 2

rng = cp.random.default_rng(0)

# A Hermitian positive definite matrix, built as l @ l^H from a triangular factor.
ell = cp.tril(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
ell += (n + 1) * cp.eye(n, dtype=cp.complex128)
a = ell @ ell.conj().T

b0 = cp.ones((n, nrhs), dtype=cp.complex128)
b1 = rng.standard_normal((n, nrhs)) + 1j * rng.standard_normal((n, nrhs))

# The positive definite claim is what selects Cholesky (POTRF/POTRS) over LU.
qualifiers = la.HermitianMatrixQualifier.create(uplo=la.FillMode.LOWER, positive_definite=True)

rtol = 1e-4
atol = 1e-5

with la.DirectSolver(a, b0, qualifiers=qualifiers) as solver:
    solver.plan()

    # Factorize once, and confirm that 'a' really was positive definite.
    info = solver.factorize()
    info.raise_if_failed()
    print(f"Factorization info: {info.get_value()}")

    x0 = solver.solve()

    # A new right-hand side reuses the existing Cholesky factors: no refactorization.
    solver.reset_operands(b=b1)
    x1 = solver.solve()

    # Synchronize the default stream, since execution may be non-blocking for GPU operands.
    cp.cuda.get_current_stream().synchronize()

print(x0)

print(f"Inputs were of types {type(a)} and {type(b0)}; result type is {type(x0)}.")
assert isinstance(x0, cp.ndarray)
assert isinstance(info, la.FactorizeInfo)

cp.testing.assert_allclose(a @ x0, b0, rtol=rtol, atol=atol)
cp.testing.assert_allclose(a @ x1, b1, rtol=rtol, atol=atol)
