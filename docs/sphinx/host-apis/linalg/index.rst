**************
Linear Algebra
**************

.. _linalg-overview:

Overview
========

The Linear Algebra module :mod:`nvmath.linalg` in nvmath-python leverages various NVIDIA
math libraries to support dense [#]_ linear algebra computations. As of version 1.0.0, we
offer matrix multiplication APIs as well as a dense direct linear solver API.

For matrix multiplication, we offer both a generic API based on the cuBLAS and NVPL
libraries and a specialized API (:mod:`nvmath.linalg.advanced`) based on the cuBLASLt
library. See :ref:`Generic and Specialized APIs <generic specialized>` for motivation.
At a high-level, if your use case is predominantly GEMM and requires particular flexibility
in matrix data layouts, input and/or compute types, and also in choosing the algorithmic
implementation, look at the specialized APIs. Otherwise, look at the generic APIs.

For solving dense square linear systems of the form ``a @ x = b`` via LU, Cholesky or
Bunch-Kaufman factorization, we offer a generic dense direct solver
(:func:`~nvmath.linalg.direct_solver` and the stateful
:class:`~nvmath.linalg.DirectSolver`).

.. _generic-linear-algebra-apis-nvmath-linalg:
.. _linalg-api-reference:

API Reference
=============

.. module:: nvmath.linalg

.. toctree::
   :maxdepth: 1

   Shared Utilities <shared-utilities>
   Generic Matrix Multiplication <matmul>
   Advanced Matrix Multiplication <advanced-matmul>
   Direct Linear Solver <direct-solver>

.. rubric:: Footnotes

.. [#] See :ref:`Sparse Linear Algebra <sparse-overview>` for sparse operations.
