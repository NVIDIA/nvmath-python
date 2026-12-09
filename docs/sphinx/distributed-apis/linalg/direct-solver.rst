.. _distributed-linalg-solver:

Direct Linear Solver
====================

The distributed direct linear solver APIs (in
:ref:`nvmath.distributed.linalg <distributed-linalg-solver-api>`)
leverage the NVIDIA cuSOLVERMp library to solve dense linear systems :math:`A @ X = B`
on multi-node multi-GPU systems. By default the system is solved via an LU factorization
with partial pivoting followed by triangular solves; when the matrix :math:`A` is
described as symmetric or Hermitian positive definite (through the ``qualifiers``
argument), a Cholesky factorization is used instead.
Both a function-form (:func:`~nvmath.distributed.linalg.direct_solver`) and a
stateful class-form (:class:`~nvmath.distributed.linalg.DirectSolver`) API
are provided. On each process, the operands ``a`` and ``b`` hold only the local partitions
of :math:`A` and :math:`B` according to the specified ``distributions``;
see :class:`~nvmath.distributed.linalg.DirectSolver` for the supported distributions
and the constraints they must satisfy.

.. note::
    To use the distributed direct solver APIs you need to
    :ref:`initialize the distributed runtime <distributed-api-initialize>`
    with the NCCL communication backend.

You can find examples `here <distributed-solver-examples_>`_.

.. _distributed-linalg-solver-api:

API Reference
-------------

.. currentmodule:: nvmath.distributed.linalg

.. autosummary::
   :toctree: generated/

   direct_solver
   DirectSolver
   InvalidDirectSolverState

.. autosummary::
   :toctree: generated/
   :template: dataclass

   DirectSolverOptions

.. _distributed-solver-examples:
   https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/generic/direct_solver
