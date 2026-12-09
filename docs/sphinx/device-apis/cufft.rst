
***********************************
cuFFTDx APIs (:mod:`nvmath.device`)
***********************************

.. _device-api-cufft-overview:

Overview
========

These APIs offer integration with the NVIDIA cuFFTDx library.
Detailed documentation of cuFFTDx can be found in the
:cufftdx_doc:`cuFFTDx documentation <index.html>`. For compiler support, see
:ref:`device-api-supported-compilers`. For supported versions, see
:ref:`device-api-supported-libraries`.

.. note::

   cuFFTDx C++ APIs with a workspace argument are currently not available in
   nvmath-python. This means that certain FFT sizes
   and configurations that require a workspace are not supported. For more information
   on which sizes and configurations require a workspace, please refer to the
   :cufftdx_doc:`cuFFTDx Supported Functionality documentation <requirements_func.html#supported-functionality>`.

.. _device-api-cufft-traits:

Traits Feature Readiness
========================

This table outlines the readiness of the :cufftdx_doc:`cuFFTDx traits <api/traits.html>`
in the Python API (:mod:`nvmath.device`).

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
     - :attr:`~nvmath.device.FFT.size`
     - ✅
     - Returns the FFT size as an ``int``.
   * - ``type_of``
     - :attr:`~nvmath.device.FFT.fft_type`
     - ✅
     - Returns ``'c2c'``, ``'r2c'``, or ``'c2r'``.
   * - ``direction_of``
     - :attr:`~nvmath.device.FFT.direction`
     - ✅
     - Returns ``'forward'`` or ``'inverse'``.
   * - ``precision_of``
     - :attr:`~nvmath.device.FFT.precision`
     - ✅
     - Returns the NumPy floating-point type.
   * - ``real_fft_layout_of``
     - :attr:`~nvmath.device.FFT.real_fft_options`
     - ✅
     - The ``'complex_layout'`` entry of the dictionary.
   * - ``real_fft_mode_of``
     - :attr:`~nvmath.device.FFT.real_fft_options`
     - ✅
     - The ``'real_mode'`` entry of the dictionary.
   * - ``sm_of``
     - :attr:`~nvmath.device.FFT.sm`
     - ✅
     - Returns :class:`~nvmath.device.ComputeCapability`.
   * - ``experimental::code_type_of``
     - N/A
     - ✅
     - Set with the ``code_type`` argument of
       :func:`~nvmath.device.compile_fft_execute`. Only LTO-IR is supported.
   * - ``is_fft``
     - N/A
     - ❌
     - Unnecessary in Python. The :class:`~nvmath.device.FFT` class acts as
       the guaranteed descriptor.
   * - ``is_fft_execution``
     - N/A
     - ❌
     - The execution state is handled internally/implicitly.
   * - ``is_complete_fft``
     - N/A
     - ❌
     - Construction of :class:`~nvmath.device.FFT` inherently validates completeness.
   * - ``is_complete_fft_execution``
     - N/A
     - ❌
     - Same as above.

2. Execution Traits
-------------------
These traits are available for both ``'Thread'`` and ``'Block'`` execution.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``value_type``
     - :attr:`~nvmath.device.FFT.value_type`
     - ✅
     - Returns the NumPy data type.
   * - ``input_type``
     - :attr:`~nvmath.device.FFT.input_type`
     - ✅
     - Returns the NumPy data type.
   * - ``output_type``
     - :attr:`~nvmath.device.FFT.output_type`
     - ✅
     - Returns the NumPy data type.
   * - ``elements_per_thread``
     - :attr:`~nvmath.device.FFT.elements_per_thread`
     - ✅
     - Can be set to ``'suggested'`` during
       :class:`~nvmath.device.FFT` initialization.
   * - ``storage_size``
     - :attr:`~nvmath.device.FFT.storage_size`
     - ✅
     -
   * - ``stride``
     - :attr:`~nvmath.device.FFT.stride`
     - ✅
     -
   * - ``implicit_type_batching``
     - :attr:`~nvmath.device.FFT.implicit_type_batching`
     - ✅
     -
   * - ``input_ept``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.
   * - ``output_ept``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.
   * - ``input_length``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.
   * - ``output_length``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.

3. Block Traits
---------------
These traits are available only for ``'Block'`` execution. The corresponding
:class:`~nvmath.device.FFT` attributes are ``None`` for ``'Thread'`` execution.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``ffts_per_block``
     - :attr:`~nvmath.device.FFT.ffts_per_block`
     - ✅
     -
   * - ``suggested_ffts_per_block``
     - N/A
     - ✅
     - Automatically calculated and used if ``ffts_per_block="suggested"``
       is passed during :class:`~nvmath.device.FFT` initialization.
   * - ``block_dim``
     - :attr:`~nvmath.device.FFT.block_dim`
     - ✅
     - Returns :class:`~nvmath.device.Dim3` representing CUDA block dimensions.
   * - ``shared_memory_size``
     - :attr:`~nvmath.device.FFT.shared_memory_size`
     - ✅
     - In bytes.
   * - ``max_threads_per_block``
     - N/A
     - ❌
     - Not exposed. Compute it from :attr:`~nvmath.device.FFT.block_dim`.
   * - ``working_group``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.
   * - ``requires_workspace``
     - N/A
     - ❌
     - Workspace APIs are not available (see the note above).
   * - ``workspace_size``
     - N/A
     - ❌
     - Same as above.
   * - ``workspace_type``
     - N/A
     - ❌
     - Same as above.

4. Other Traits
---------------
Helper traits regarding hardware support.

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

.. _device-api-cufft-reference:

API Reference
=============

.. currentmodule:: nvmath.device

.. autosummary::
   :toctree: generated/

   FFT
   compile_fft_execute
