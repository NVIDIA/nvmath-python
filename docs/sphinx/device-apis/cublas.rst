
************************************
cuBLASDx APIs (:mod:`nvmath.device`)
************************************

.. _device-api-cublas-overview:

Overview
========

These APIs offer integration with the NVIDIA cuBLASDx library.
Detailed documentation of cuBLASDx can be found in the
:cublasdx_doc:`cuBLASDx documentation <index.html>`. For compiler support, see
:ref:`device-api-supported-compilers`. For supported versions, see
:ref:`device-api-supported-libraries`.

.. _device-api-cublas-traits:

Traits Feature Readiness
========================

This table outlines the readiness of cuBLASDx traits in the Python API
(:mod:`nvmath.device`).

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
     - :attr:`~nvmath.device.Matmul.size`
     - ✅
     - Returns ``(m, n, k)`` tuple.
   * - ``type_of``
     - :attr:`~nvmath.device.Matmul.data_type`
     - ✅
     - Returns ``'real'`` or ``'complex'``.
   * - ``precision_of``
     - :attr:`~nvmath.device.Matmul.precision`
     - ✅
     - Returns :class:`~nvmath.device.Precision` named tuple.
   * - ``function_of``
     - :attr:`~nvmath.device.Matmul.function`
     - ✅
     - Returns the string (e.g., ``'MM'``).
   * - ``arrangement_of``
     - :attr:`~nvmath.device.Matmul.arrangement`
     - ✅
     - Returns :class:`~nvmath.device.Arrangement` named tuple.
   * - ``transpose_mode_of``
     - :attr:`~nvmath.device.Matmul.transpose_mode`
     - ✅
     - Returns :class:`~nvmath.device.TransposeMode` named tuple (marked as deprecated).
   * - ``alignment_of``
     - :attr:`~nvmath.device.Matmul.alignment`
     - ✅
     - Returns :class:`~nvmath.device.Alignment` named tuple.
   * - ``leading_dimension_of``
     - :attr:`~nvmath.device.Matmul.leading_dimension`
     - ✅
     - Returns :class:`~nvmath.device.LeadingDimension` named tuple.
   * - ``sm_of``
     - :attr:`~nvmath.device.Matmul.sm`
     - ✅
     - Returns :class:`~nvmath.device.ComputeCapability`.
   * - ``is_blas``
     - N/A
     - ❌
     - Unnecessary in Python. The :class:`~nvmath.device.Matmul` class acts as
       the guaranteed descriptor.
   * - ``is_blas_execution``
     - N/A
     - ❌
     - The execution state is handled internally/implicitly.
   * - ``is_complete_blas``
     - N/A
     - ❌
     - Construction of :class:`~nvmath.device.Matmul` inherently validates completeness.
   * - ``is_complete_blas_execution``
     - N/A
     - ❌
     - Same as above.
   * - ``side_of``
     - N/A
     - ❌
     - TRSM only. :class:`~nvmath.device.Matmul` supports only ``function='MM'``.
   * - ``fill_mode_of``
     - N/A
     - ❌
     - TRSM only. :class:`~nvmath.device.Matmul` supports only ``function='MM'``.
   * - ``diag_of``
     - N/A
     - ❌
     - TRSM only. :class:`~nvmath.device.Matmul` supports only ``function='MM'``.

2. Execution Traits (Block Traits)
----------------------------------
These traits describe execution configuration when using ``Block()`` operators.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``<a/b/c>_value_type``
     - :attr:`~nvmath.device.Matmul.a_value_type`, :attr:`~nvmath.device.Matmul.b_value_type`, :attr:`~nvmath.device.Matmul.c_value_type`
     - ✅
     - Returns the NumPy compute data type for A, B, and C.
   * - ``<a/b/c>_dim``
     - :attr:`~nvmath.device.Matmul.a_dim`, :attr:`~nvmath.device.Matmul.b_dim`, :attr:`~nvmath.device.Matmul.c_dim`
     - ✅
     - Returns the dimensions as ``(rows, columns)`` tuples. Deprecated in C++, where
       ``<a/b/c>_shape`` replaces it.
   * - ``ld<a/b/c>``
     - :attr:`~nvmath.device.Matmul.leading_dimension`
     - ✅
     - Exposed as part of the :class:`~nvmath.device.LeadingDimension` tuple.
   * - ``<a/b/c>_alignment``
     - :attr:`~nvmath.device.Matmul.alignment`
     - ✅
     - Exposed as part of the :class:`~nvmath.device.Alignment` tuple.
   * - ``<a/b/c>_size``
     - :attr:`~nvmath.device.Matmul.a_size`, :attr:`~nvmath.device.Matmul.b_size`, :attr:`~nvmath.device.Matmul.c_size`
     - ✅
     - Number of elements in matrices, inclusive of padding.
   * - ``<a/b/c>_shape``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user. Use
       :attr:`~nvmath.device.Matmul.a_dim`, :attr:`~nvmath.device.Matmul.b_dim` and
       :attr:`~nvmath.device.Matmul.c_dim` for the matrix dimensions.
   * - ``block_dim``
     - :attr:`~nvmath.device.Matmul.block_dim`
     - ✅
     - Returns :class:`~nvmath.device.Dim3` representing CUDA block dimensions.
   * - ``suggested_block_dim``
     - N/A
     - ✅
     - Automatically calculated and used if ``block_dim="suggested"`` is passed
       during :class:`~nvmath.device.Matmul` initialization.
   * - ``max_threads_per_block``
     - :attr:`~nvmath.device.Matmul.max_threads_per_block`
     - ✅
     - Calculated as ``x * y * z`` threads.

3. Other Traits
---------------
Helper traits regarding hardware support and performance suggestions.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``is_supported_smem_restrict``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.
   * - ``is_supported_rmem_restrict``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.
   * - ``suggested_leading_dimension_of``
     - N/A
     - ✅
     - Automatically calculated and used if ``leading_dimension="suggested"``
       is passed during :class:`~nvmath.device.Matmul` initialization.
   * - ``suggested_alignment_of``
     - N/A
     - ❌
     - Not exposed. :attr:`~nvmath.device.Matmul.alignment` returns the alignment in
       use.
   * - ``blocks_per_cluster_of``, ``has_blocks_per_cluster``,
       ``uses_blocks_per_cluster``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.

.. _device-api-opaque-tensors:

Opaque Tensors in Third-party Compilers
=======================================

The device functions compiled with :func:`~nvmath.device.compile_blas_execute`
(with ``execute_api='tensors'``), :func:`~nvmath.device.compile_blas_copy`,
:func:`~nvmath.device.compile_blas_clear`, and :func:`~nvmath.device.compile_blas_axpby`
take their tensors as opaque tensors. This section describes how a third-party compiler
passes them (see :ref:`device-api-third-party-ltoir`). Kernels written with the
:ref:`Numba extensions <device-api-numba>` use :class:`~nvmath.device.OpaqueTensor`
instead and do not need any of this.

Representation
--------------

An opaque tensor is a non-owning view of the data of a tensor with a given
:class:`~nvmath.device.Layout`. The layout itself is unspecified: it is fixed at compile
time by the device function, and the tensor carries only the pointer to the data and the
runtime parts of the layout. Each opaque tensor is a C struct named after the number of
runtime strides ``S`` and runtime shape extents ``D`` of its layout:

.. code-block:: c

    struct libmathdx_tensor_<S>s_<D>s {
      void* ptr;
      long long strides[S];  // present only if S > 0
      long long shape[D];    // present only if D > 0
    };

The layouts returned by :class:`~nvmath.device.Matmul` use two of these structs:

- Tensors in shared memory and register fragments, whose layouts are entirely static:

  .. code-block:: c

      struct libmathdx_tensor_0s_0s {
        void* ptr;
      };

- Tensors in global memory (:meth:`~nvmath.device.Matmul.get_layout_gmem_a` and the like),
  whose leading dimension is a runtime value:

  .. code-block:: c

      struct libmathdx_tensor_1s_0s {
        void* ptr;
        long long strides[1];  // the leading dimension, in elements
      };

Usage rules
-----------

- ``ptr`` points to the first element of the data, which must stay allocated while the
  tensor is used. Use :attr:`Layout.cosize <nvmath.device.Layout.cosize>` and
  :attr:`Layout.alignment <nvmath.device.Layout.alignment>` to size and align the
  buffer.
- Opaque tensors are passed by value, not by pointer.
- The caller must declare the device function exactly as documented by the function that
  compiles it: with the ``void`` return type and, in its LLVM IR, with the named struct
  types, such as ``%struct.libmathdx_tensor_0s_0s``. Any other declaration is undefined
  behavior.

.. _device-api-cublas-reference:

API Reference
=============

.. currentmodule:: nvmath.device

.. autosummary::
   :toctree: generated/

   Matmul
   make_tensor
   make_fragment_like
   axpby
   copy
   copy_fragment
   clear
   copy_wait

   OpaqueTensor
   Layout

   Accumulator

   DevicePipeline
   TilePipeline
   cublasdx_numba_cuda_mlir.pipeline_extensions
   cublasdx_numba.pipeline_extensions

   SharedStorageCalc

   compile_blas_execute
   compile_blas_copy
   compile_blas_clear
   compile_blas_axpby

.. autosummary::
   :toctree: generated/
   :template: namedtuple

   LeadingDimension
   TransposeMode
   Precision
   Arrangement
   Alignment
