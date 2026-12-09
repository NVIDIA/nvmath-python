Direct Linear Solver
====================

.. currentmodule:: nvmath.linalg

Solves the dense system ``a @ x = b`` for a square ``a`` and dense ``b``
(including implicitly and explicitly batched inputs), via a factorization on the GPU.
By default ``a`` is treated as a *general* matrix and factorized with LU. Describing ``a``
with a :ref:`matrix qualifier <matrix-tensor-qualifiers>` selects a factorization that
exploits its structure: Cholesky when ``a`` is claimed positive-definite Hermitian for a
complex dtype or positive-definite symmetric for a real one, and Bunch-Kaufman when it is
claimed symmetric without positive definiteness. Both read only the triangle named by
``uplo``. Cholesky supports batched inputs with any number of right-hand sides;
Bunch-Kaufman supports any number of right-hand sides but no batching.
No claim is ever verified: a matrix that does not hold up, whether because it is not
positive definite or because the factorization is singular, is reported through
:class:`FactorizeInfo`.
Execution is CUDA-only: host-side operands are copied to the selected device for
the factorization and solve using the triangular factors.
Native CPU execution is not available today but may be added in a future release.

.. autosummary::
   :toctree: generated/

   direct_solver
   DirectSolver
   FactorizeInfo
   InvalidDirectSolverState

.. autosummary::
   :toctree: generated/
   :template: dataclass

   DirectSolverOptions
