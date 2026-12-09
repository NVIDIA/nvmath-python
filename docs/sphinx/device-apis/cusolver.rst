
**************************************
cuSOLVERDx APIs (:mod:`nvmath.device`)
**************************************

.. _device-api-cusolver-overview:

Overview
========

These APIs offer integration with the NVIDIA cuSOLVERDx library, providing device-level
dense matrix factorization and linear solver functions that execute directly within CUDA
kernels. Detailed documentation of cuSOLVERDx can be found in the
:cusolverdx_doc:`cuSOLVERDx documentation <index.html>`. For compiler support, see
:ref:`device-api-supported-compilers`. For supported versions, see
:ref:`device-api-supported-libraries`.

Architecture
============

The nvmath-python cuSOLVERDx API is organized into two layers:

Solver Class
------------

The :class:`~nvmath.device.Solver` class maps 1:1 to the cuSOLVERDx C++ API and exposes
every function and parameter.

Pythonic Adapters
-----------------

The API provides several adapter classes to simplify common use cases:

- :class:`~nvmath.device.CholeskySolver` - Cholesky factorization and solve for
  symmetric positive definite matrices
- :class:`~nvmath.device.LUSolver` - LU factorization without pivoting and solve for
  general matrices
- :class:`~nvmath.device.LUPivotSolver` - LU factorization with partial pivoting and
  solve for general matrices
- :class:`~nvmath.device.QRFactorize` - QR factorization of general matrices
- :class:`~nvmath.device.LQFactorize` - LQ factorization of general matrices
- :class:`~nvmath.device.QRMultiply` - multiplication by the unitary matrix Q from a QR
  factorization
- :class:`~nvmath.device.LQMultiply` - multiplication by the unitary matrix Q from an LQ
  factorization
- :class:`~nvmath.device.TriangularSolver` - solve for triangular matrices
- :class:`~nvmath.device.LeastSquaresSolver` - overdetermined or underdetermined least
  squares problems

The example below solves a symmetric positive-definite system :math:`AX = B` in shared
memory. With :class:`~nvmath.device.Solver`, the factorization and the solve need two
descriptors and the buffer sizes are computed by hand.
:class:`~nvmath.device.CholeskySolver` covers both steps and provides the sizes:

.. tabs::

   .. code-tab:: python Solver

      import numpy as np
      from numba_cuda_mlir import cuda

      from nvmath.device import Solver

      potrf = Solver(
          function="potrf",
          size=(32, 32, 1),
          precision=np.float64,
          execution="Block",
          fill_mode="lower",
          block_dim=(64, 1, 1),
      )
      potrs = Solver(
          function="potrs",
          size=(32, 32, 1),
          precision=np.float64,
          execution="Block",
          fill_mode="lower",
          block_dim=(64, 1, 1),
      )

      # leading dimension * columns * batches, for the arrangement of each matrix
      a_size = potrf.lda * potrf.n * potrf.batches_per_block
      b_size = potrs.ldb * potrs.k * potrs.batches_per_block
      block_size = potrf.block_size

      @cuda.jit
      def cholesky_solve(a, b, info):
          a_s = cuda.shared.array(a_size, dtype=potrf.value_type)
          b_s = cuda.shared.array(b_size, dtype=potrs.value_type)
          for i in range(cuda.threadIdx.x, a_size, block_size):
              a_s[i] = a[i]
          for i in range(cuda.threadIdx.x, b_size, block_size):
              b_s[i] = b[i]
          cuda.syncthreads()

          potrf.execute(a_s, info)
          cuda.syncthreads()
          potrs.execute(a_s, b_s)
          cuda.syncthreads()

          for i in range(cuda.threadIdx.x, b_size, block_size):
              b[i] = b_s[i]

   .. code-tab:: python CholeskySolver

      import numpy as np
      from numba_cuda_mlir import cuda

      from nvmath.device import CholeskySolver

      solver = CholeskySolver(
          size=(32, 32, 1),
          precision=np.float64,
          execution="Block",
          fill_mode="lower",
          block_dim=(64, 1, 1),
      )

      a_size, b_size, block_size = solver.a_size(), solver.b_size(), solver.block_size

      @cuda.jit
      def cholesky_solve(a, b, info):
          a_s = cuda.shared.array(a_size, dtype=solver.value_type)
          b_s = cuda.shared.array(b_size, dtype=solver.value_type)
          for i in range(cuda.threadIdx.x, a_size, block_size):
              a_s[i] = a[i]
          for i in range(cuda.threadIdx.x, b_size, block_size):
              b_s[i] = b[i]
          cuda.syncthreads()

          solver.factorize(a_s, info)
          cuda.syncthreads()
          solver.solve(a_s, b_s)
          cuda.syncthreads()

          for i in range(cuda.threadIdx.x, b_size, block_size):
              b[i] = b_s[i]

A complete version, including data preparation and result checking, is available for
`numba-cuda-mlir`__.

__ https://github.com/NVIDIA/nvmath-python/blob/main/examples/device/numba_cuda_mlir/linalg/direct_solver/cusolverdx_api_comparison.py

.. _device-api-cusolver-supported-functions:

Supported Functions
===================

The following table lists all supported cuSOLVERDx
functions with their corresponding Python adapters:

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Function
     - Description
     - Adapter Class
   * - :cusolverdx_doc:`potrf <get_started/functions/potrf.html>`
     - Cholesky factorization
     - :class:`~nvmath.device.CholeskySolver`
   * - :cusolverdx_doc:`potrs <get_started/functions/potrs.html>`
     - Linear system solve after Cholesky factorization
     - :class:`~nvmath.device.CholeskySolver`
   * - :cusolverdx_doc:`posv <get_started/functions/posv.html>`
     - Fused Cholesky factorization with solve
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`getrf_no_pivot <get_started/functions/getrf.html>`
     - LU factorization without pivoting
     - :class:`~nvmath.device.LUSolver`
   * - :cusolverdx_doc:`getrs_no_pivot <get_started/functions/getrs.html>`
     - LU solve without pivoting
     - :class:`~nvmath.device.LUSolver`
   * - :cusolverdx_doc:`gesv_no_pivot <get_started/functions/gesv.html>`
     - Fused LU factorization (without pivoting) with solve
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`getrf_partial_pivot <get_started/functions/getrf.html>`
     - LU factorization with partial pivoting
     - :class:`~nvmath.device.LUPivotSolver`
   * - :cusolverdx_doc:`getrs_partial_pivot <get_started/functions/getrs.html>`
     - LU solve with partial pivoting
     - :class:`~nvmath.device.LUPivotSolver`
   * - :cusolverdx_doc:`gesv_partial_pivot <get_started/functions/gesv.html>`
     - Fused LU factorization (with partial pivoting) with solve
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`geqrf <get_started/functions/geqrf.html>`
     - QR factorization
     - :class:`~nvmath.device.QRFactorize`
   * - :cusolverdx_doc:`unmqr <get_started/functions/unmqr.html>`
     - Multiplication of Q from QR factorization
     - :class:`~nvmath.device.QRMultiply`
   * - :cusolverdx_doc:`ungqr <get_started/functions/ungqr.html>` :sup:`[0.3.2]`
     - Unitary matrix Q generation from QR factorization
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`gelqf <get_started/functions/gelqf.html>`
     - LQ factorization
     - :class:`~nvmath.device.LQFactorize`
   * - :cusolverdx_doc:`unmlq <get_started/functions/unmlq.html>`
     - Multiplication of Q from LQ factorization
     - :class:`~nvmath.device.LQMultiply`
   * - :cusolverdx_doc:`unglq <get_started/functions/unglq.html>` :sup:`[0.3.2]`
     - Unitary matrix Q generation from LQ factorization
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`trsm <get_started/functions/trsm.html>`
     - Triangular matrix-matrix solve
     - :class:`~nvmath.device.TriangularSolver`
   * - :cusolverdx_doc:`gels <get_started/functions/gels.html>`
     - Overdetermined or underdetermined least squares problems
     - :class:`~nvmath.device.LeastSquaresSolver`
   * - :cusolverdx_doc:`gtsv_no_pivot <get_started/functions/gtsv.html>` :sup:`[0.3.2]`
     - General tridiagonal matrix solve without pivoting
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`htev <get_started/functions/htev.html>` :sup:`[0.3.2]`
     - Eigenvalue solver for Hermitian tridiagonal matrices
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`heev <get_started/functions/heev.html>` :sup:`[0.3.2]`
     - Eigenvalue solver for Hermitian dense matrices
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`modified_lu <get_started/functions/modified_lu.html>` :sup:`[0.4.2]`
     - Modified LU factorization without pivoting of an orthonormal matrix
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`bdsvd <get_started/functions/bdsvd.html>` :sup:`[0.4.2]`
     - Singular value decomposition of a bidiagonal matrix
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`gesvd <get_started/functions/gesvd.html>` :sup:`[0.4.2]`
     - Singular value decomposition of a general matrix
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`hegst <get_started/functions/hegst.html>` :sup:`[0.4.2]`
     - Reduction of a Hermitian-definite generalized eigenproblem to standard form
     - :class:`~nvmath.device.Solver`
   * - :cusolverdx_doc:`hegv <get_started/functions/hegv.html>` :sup:`[0.4.2]`
     - Generalized eigenvalue solver for Hermitian dense matrices
     - :class:`~nvmath.device.Solver`

Version Support
===============

.. note::

    All functions up to cuSOLVERDx 0.2.1 are fully supported, including the Pythonic
    adapters. Functions introduced in cuSOLVERDx 0.3.0 through |cusolverdx_version|
    are supported through the base :class:`~nvmath.device.Solver` class only and require
    CUDA Toolkit 13 and libmathdx 0.4.2 or newer. The experimental cluster execution is
    not supported.

    The superscript next to a function name is the libmathdx version that introduced
    it, so :sup:`[0.3.2]` marks a function added in libmathdx 0.3.2 and :sup:`[0.4.2]`
    one added in libmathdx 0.4.2.

.. _device-api-cusolver-traits:

Traits Feature Readiness
========================

This table outlines the readiness of the :cusolverdx_doc:`cuSOLVERDx traits
<api/traits.html>` in the :class:`~nvmath.device.Solver` class. The Pythonic adapters
expose only the traits relevant to their function, and those follow this table. Any
difference is documented in the relevant adapter attribute.

1. Description Traits
---------------------
These traits provide information about the function descriptor constructed using Operators.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``size_of``
     - :attr:`~nvmath.device.Solver.size`, :attr:`~nvmath.device.Solver.m`,
       :attr:`~nvmath.device.Solver.n`, :attr:`~nvmath.device.Solver.k`
     - ✅
     - ``size`` returns the ``(M, N, K)`` tuple.
   * - ``type_of``
     - :attr:`~nvmath.device.Solver.data_type`
     - ✅
     - Returns ``'real'`` or ``'complex'``.
   * - ``precision_of``
     - :attr:`~nvmath.device.Solver.precision`
     - ✅
     - Returns the NumPy floating-point type, shared by A, X, and B.
   * - ``function_of``
     - :attr:`~nvmath.device.Solver.function`
     - ✅
     - Returns the function name, for example ``'potrf'``.
   * - ``arrangement_of``
     - :attr:`~nvmath.device.Solver.arrangement`,
       :attr:`~nvmath.device.Solver.a_arrangement`,
       :attr:`~nvmath.device.Solver.b_arrangement`
     - ✅
     - ``arrangement`` also includes the arrangement of C.
   * - ``transpose_mode_of``
     - :attr:`~nvmath.device.Solver.transpose_mode`
     - ✅
     - ``None`` when not given.
   * - ``fill_mode_of``
     - :attr:`~nvmath.device.Solver.fill_mode`
     - ✅
     - ``None`` when not given.
   * - ``side_of``
     - :attr:`~nvmath.device.Solver.side`
     - ✅
     - ``None`` when not given.
   * - ``diag_of``
     - :attr:`~nvmath.device.Solver.diag`
     - ✅
     - ``None`` when not given.
   * - ``job_of``
     - :attr:`~nvmath.device.Solver.job`
     - ✅
     - Returns the ``(jobu, jobvt)`` pair. ``None`` when not given.
   * - ``eig_type_of``
     - :attr:`~nvmath.device.Solver.eig_type`
     - ✅
     - ``None`` when not given.
   * - ``leading_dimension_of``
     - :attr:`~nvmath.device.Solver.leading_dimensions`,
       :attr:`~nvmath.device.Solver.lda`, :attr:`~nvmath.device.Solver.ldb`
     - ✅
     - ``leading_dimensions`` also includes ``ldc``.
   * - ``sm_of``
     - :attr:`~nvmath.device.Solver.sm`
     - ✅
     - Returns :class:`~nvmath.device.ComputeCapability`.
   * - ``block_dim_of``
     - :attr:`~nvmath.device.Solver.block_dim`
     - ✅
     - ``None`` for ``'Thread'`` execution.
   * - ``is_thread``
     - :attr:`~nvmath.device.Solver.execution`
     - ✅
     - ``execution == 'Thread'``.
   * - ``is_block``
     - :attr:`~nvmath.device.Solver.execution`
     - ✅
     - ``execution == 'Block'``.
   * - ``is_solver``
     - N/A
     - ❌
     - Unnecessary in Python. The :class:`~nvmath.device.Solver` class acts as
       the guaranteed descriptor.
   * - ``is_solver_execution``
     - N/A
     - ❌
     - The execution state is handled internally/implicitly.
   * - ``is_complete_solver``
     - N/A
     - ❌
     - Construction of :class:`~nvmath.device.Solver` inherently validates
       completeness.
   * - ``is_complete_solver_execution``
     - N/A
     - ❌
     - Same as above.

2. Execution Traits
-------------------

2.1 Common Traits
~~~~~~~~~~~~~~~~~
These traits are available for both ``'Thread'`` and ``'Block'`` execution.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``is_thread_execution``
     - :attr:`~nvmath.device.Solver.execution`
     - ✅
     - ``execution == 'Thread'``.
   * - ``is_block_execution``
     - :attr:`~nvmath.device.Solver.execution`
     - ✅
     - ``execution == 'Block'``.
   * - ``is_cluster_execution``
     - N/A
     - ❌
     - Cluster execution is not supported.
   * - ``a_data_type``, ``b_data_type``, ``x_data_type``
     - :attr:`~nvmath.device.Solver.value_type`
     - ✅
     - One type for all matrices, as mixed precision is not supported.
   * - ``type``
     - :attr:`~nvmath.device.Solver.data_type`
     - ✅
     - Returns ``'real'`` or ``'complex'``.
   * - ``a_precision``, ``b_precision``, ``x_precision``
     - :attr:`~nvmath.device.Solver.precision`
     - ✅
     - One type for all matrices, as mixed precision is not supported.
   * - ``status_type``
     - :attr:`~nvmath.device.Solver.info_type`
     - ✅
     - Returns ``numpy.int32``.
   * - ``lda``, ``ldb``, ``ldc``
     - :attr:`~nvmath.device.Solver.lda`, :attr:`~nvmath.device.Solver.ldb`,
       :attr:`~nvmath.device.Solver.ldc`
     - ✅
     -
   * - ``a_size``, ``b_size``
     - N/A
     - ⚠️
     - Not exposed on :class:`~nvmath.device.Solver`. The Pythonic adapters provide
       ``a_size()`` and ``b_size()`` methods, or ``c_size()`` / ``bx_size()`` where the
       operand differs.
   * - ``a_arrangement``, ``b_arrangement``, ``c_arrangement``
     - :attr:`~nvmath.device.Solver.a_arrangement`,
       :attr:`~nvmath.device.Solver.b_arrangement`,
       :attr:`~nvmath.device.Solver.c_arrangement`
     - ✅
     -
   * - ``transpose``
     - :attr:`~nvmath.device.Solver.transpose_mode`
     - ✅
     - ``None`` when not given.
   * - ``fill_mode``
     - :attr:`~nvmath.device.Solver.fill_mode`
     - ✅
     - ``None`` when not given.
   * - ``side``
     - :attr:`~nvmath.device.Solver.side`
     - ✅
     - ``None`` when not given.
   * - ``diag``
     - :attr:`~nvmath.device.Solver.diag`
     - ✅
     - ``None`` when not given.
   * - ``job``, ``jobu``, ``jobvt``
     - :attr:`~nvmath.device.Solver.job`
     - ✅
     - Returns the ``(jobu, jobvt)`` pair. ``None`` when not given.
   * - ``eig_type``
     - :attr:`~nvmath.device.Solver.eig_type`
     - ✅
     - ``None`` when not given.
   * - ``sm``
     - :attr:`~nvmath.device.Solver.sm`
     - ✅
     - Returns :class:`~nvmath.device.ComputeCapability`.
   * - ``workspace_size``
     - :attr:`~nvmath.device.Solver.workspace_size`
     - ✅
     - In elements, not bytes. Requires libmathdx 0.4.2 or later.

2.2 Block Execution Traits
~~~~~~~~~~~~~~~~~~~~~~~~~~
These traits are available for ``'Block'`` execution. The corresponding
:class:`~nvmath.device.Solver` attributes are ``None`` for ``'Thread'`` execution.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``batches_per_block``
     - :attr:`~nvmath.device.Solver.batches_per_block`
     - ✅
     - Can be set to ``'suggested'`` during :class:`~nvmath.device.Solver`
       initialization. Defaults to 1.
   * - ``block_dim``
     - :attr:`~nvmath.device.Solver.block_dim`
     - ✅
     - Can be set to ``'suggested'`` during :class:`~nvmath.device.Solver`
       initialization.
   * - ``max_threads_per_block``
     - :attr:`~nvmath.device.Solver.block_size`
     - ✅
     - The product of the :attr:`~nvmath.device.Solver.block_dim` dimensions.
   * - ``shared_memory_size``, ``get_shared_memory_size()``
     - N/A
     - ❌
     - Not exposed. Compute it from the actual matrix sizes and layouts, plus
       :attr:`~nvmath.device.Solver.workspace_size`.

2.3 Cluster Execution Traits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
These traits are available only for cluster execution, which is not supported.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``blocks_per_cluster``
     - N/A
     - ❌
     - Cluster execution is not supported.
   * - ``tile_size``
     - N/A
     - ❌
     - Cluster execution is not supported.

3. Other Traits
---------------
Helper traits that verify shared memory requirements or select tuned launch parameters.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``is_supported``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.
   * - ``suggested_block_dim``
     - N/A
     - ✅
     - Automatically calculated and used if ``block_dim='suggested'`` is passed
       during :class:`~nvmath.device.Solver` initialization.
   * - ``suggested_batches_per_block``
     - N/A
     - ✅
     - Automatically calculated and used if ``batches_per_block='suggested'`` is
       passed during :class:`~nvmath.device.Solver` initialization.
   * - ``suggested_tile_size``
     - N/A
     - ❌
     - Cluster execution is not supported.

.. _device-api-cusolver-reference:

API Reference
=============

.. currentmodule:: nvmath.device

.. autosummary::
   :toctree: generated/

   Solver
   CholeskySolver
   LUSolver
   LUPivotSolver
   QRFactorize
   LQFactorize
   QRMultiply
   LQMultiply
   TriangularSolver
   LeastSquaresSolver
   compile_solver_execute
   get_solver_universal_fatbin
