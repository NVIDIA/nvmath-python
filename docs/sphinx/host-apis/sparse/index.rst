*********************
Sparse Linear Algebra
*********************

.. experimental:: module

.. _sparse-overview:

Overview
========

Sparse tensors are vectors, matrices, and higher-dimensional generalizations with many
zeros.  Such tensors are crucial in various fields such as scientific computing, signal
processing, and deep learning due to their efficiency in storage, computation, and power.
Sparse linear algebra refers to any linear algebra where vectors or matrices are sparse.
Higher-dimensional sparse tensors may occur in deep learning.

The sparse linear algebra module :mod:`nvmath.sparse` in nvmath-python leverages various
NVIDIA math libraries to support sparse [#]_ linear algebra computations. As of the current
release, we offer the Universal Sparse Tensor (UST) to simplify managing sparsity, a generic
sparse matrix multiplication API supporting any combination of sparse formats, as well as a
specialized sparse direct solver API based on the `cuDSS library
<https://docs.nvidia.com/cuda/cudss/>`_. Distributed (multi-node multi-GPU) execution is not
currently supported.

.. _compiling-python-functions:

Compiling Python Functions
==========================

Python functions passed to :meth:`nvmath.sparse.ust.Tensor.set_kernel` and to the
``compile_matmul_*`` helpers are compiled with ``numba-cuda-mlir`` (0.4.1 or newer,
Python 3.11+). ``numba-cuda`` is not used, even if it is installed.

.. _sparse-api-reference:

API Reference
=============

.. module:: nvmath.sparse

.. toctree::
   :maxdepth: 1

   Universal Sparse Tensor <ust>
   Generic Matrix Multiplication <matmul>
   Advanced Direct Solver <advanced-solver>

.. rubric:: Footnotes

.. [#] See :ref:`Linear Algebra <linalg-overview>` for dense operations.
