*************************************
nvCOMPDx APIs (:mod:`nvmath.device`)
*************************************

.. _device-api-nvcomp-overview:

Overview
========

These APIs offer integration with the NVIDIA nvCOMPDx library, which provides
warp-level and block-level device functions for compressing and decompressing
chunks of data. Detailed documentation of nvCOMPDx can be found in the
:nvcompdx_doc:`nvCOMPDx documentation <index.html>`. For compiler support, see
:ref:`device-api-supported-compilers`. For supported versions, see
:ref:`device-api-supported-libraries`.

.. note::

   The ``'lz4'`` algorithm supports
   ``numpy.uint8``, ``numpy.uint16`` and ``numpy.uint32`` data, and the ``'ans'``
   algorithm supports ``numpy.uint8`` and ``numpy.float16`` data. nvCOMPDx requires
   compute capability 7.5 or higher.

.. _device-api-nvcomp-traits:

Traits Feature Readiness
========================

This table outlines the readiness of the :nvcompdx_doc:`nvCOMPDx traits <api/traits.html>`
and :nvcompdx_doc:`other methods <api/methods_other.html>` in the Python API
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
   * - ``direction_of``
     - :attr:`~nvmath.device.Compressor.direction`
     - ✅
     - Returns ``'compress'`` or ``'decompress'``.
   * - ``algorithm_of``
     - :attr:`~nvmath.device.Compressor.algorithm`
     - ✅
     - Returns ``'lz4'`` or ``'ans'``.
   * - ``datatype_of``
     - :attr:`~nvmath.device.Compressor.data_type`
     - ✅
     - Returns the NumPy data type.
   * - ``max_uncomp_chunk_size_of``
     - :attr:`~nvmath.device.Compressor.max_uncomp_chunk_size`
     - ✅
     - ``None`` if not given, which is allowed only for decompression.
   * - ``states_per_lane_of``
     - N/A
     - ❌
     - Not exposed. The ``StatesPerLane`` operator cannot be set, so
       the nvCOMPDx default is used.
   * - ``sm_of``
     - :attr:`~nvmath.device.Compressor.sm`
     - ✅
     - Returns :class:`~nvmath.device.ComputeCapability`.
   * - ``is_comp``
     - N/A
     - ❌
     - Unnecessary in Python. The :class:`~nvmath.device.Compressor` class acts
       as the guaranteed descriptor.
   * - ``is_complete_comp``
     - N/A
     - ❌
     - Construction of :class:`~nvmath.device.Compressor` inherently validates
       completeness.

2. Execution Traits
-------------------
These traits describe the execution configuration set with the ``Warp()`` or ``Block()``
operators.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Trait
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``is_warp``
     - :attr:`~nvmath.device.Compressor.execution`
     - ✅
     - ``execution == 'Warp'``.
   * - ``is_block``
     - :attr:`~nvmath.device.Compressor.execution`
     - ✅
     - ``execution == 'Block'``.
   * - ``block_dim_of``
     - :attr:`~nvmath.device.Compressor.block_dim`
     - ✅
     - Returns :class:`~nvmath.device.Dim3`. ``None`` for ``'Warp'`` execution or
       when the block is described with ``block_warp``.
   * - ``block_warp_of``
     - :attr:`~nvmath.device.Compressor.block_warp`
     - ✅
     - Returns a ``(num_warps, complete)`` tuple, derived from ``block_dim`` if
       needed. ``None`` for ``'Warp'`` execution.
   * - ``is_comp_execution``
     - N/A
     - ❌
     - The execution state is handled internally/implicitly.
   * - ``is_complete_comp_execution``
     - N/A
     - ❌
     - Same as above.

3. Other Traits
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

4. Other Methods
----------------
Size and alignment requirements of the buffers passed to the execute method.

.. list-table::
   :widths: 30 35 10 25
   :header-rows: 1

   * - C++ Method
     - Python ``nvmath.device`` Implementation
     - Status
     - Notes
   * - ``max_comp_chunk_size()``
     - :attr:`~nvmath.device.Compressor.max_comp_chunk_size`
     - ✅
     - Only available for compression.
   * - ``shmem_size_group()``
     - :attr:`~nvmath.device.Compressor.shmem_size_group`
     - ✅
     - In bytes.
   * - ``tmp_size_group()``
     - :attr:`~nvmath.device.Compressor.tmp_size_group`
     - ✅
     - In bytes.
   * - ``tmp_size_total(num_chunks)``
     - N/A
     - ❌
     - Not currently implemented or exposed to the user.
   * - ``shmem_alignment()``
     - :attr:`~nvmath.device.Compressor.shmem_alignment`
     - ✅
     - In bytes.
   * - ``tmp_alignment()``
     - :attr:`~nvmath.device.Compressor.tmp_alignment`
     - ✅
     - In bytes.
   * - ``input_alignment()``
     - :attr:`~nvmath.device.Compressor.input_alignment`
     - ✅
     - In bytes.
   * - ``output_alignment()``
     - :attr:`~nvmath.device.Compressor.output_alignment`
     - ✅
     - In bytes.

.. _device-api-nvcomp-usage:

Usage
=====

Inside a ``numba-cuda-mlir`` or CuTe DSL kernel, a chunk is compressed or decompressed
with ``Compressor.execute(input, output, input_size, output_size, shmem=None, tmp=None)``,
which maps to the C++ ``execute`` method:

- ``input`` and ``output`` hold the input and output chunk: arrays with
  ``numba-cuda-mlir``, tensors with CuTe DSL. Any data type is accepted; only their
  memory is used. For decompression, ``output`` may be ``None`` to only query the
  decompressed size.
- ``input_size`` is the size of the input chunk in bytes.
- ``output_size`` receives the size of the output chunk in bytes as a 64-bit unsigned
  integer: a ``numpy.uint64`` array whose first element is written with
  ``numba-cuda-mlir``, a pointer (for example ``sizes.iterator + chunk``) or tensor with
  CuTe DSL.
- ``shmem`` is the shared memory scratch buffer of at least
  :attr:`~nvmath.device.Compressor.shmem_size_group` bytes, and ``tmp`` is the global
  memory scratch buffer of at least :attr:`~nvmath.device.Compressor.tmp_size_group`
  bytes. Unlike in C++, both default to ``None`` (``nullptr``), which is allowed only for
  a buffer whose size is zero; a buffer the compressor needs raises an error when omitted.

The function must be called by all threads of the warp (``'Warp'`` execution) or of the
block (``'Block'`` execution). All sizes are in bytes, and every buffer must satisfy the
alignment given by the corresponding trait. When several warps or blocks work on
different chunks, each of them needs its own slice of the scratch buffers. The output size
is written by the first thread of the warp or block only, so synchronize the warp or block
(``cuda.syncwarp()`` or ``cuda.syncthreads()`` with ``numba-cuda-mlir``,
``cute.arch.sync_warp()`` or ``cute.arch.sync_threads()`` with CuTe DSL) before other
threads read it or use the output chunk.

The example below compresses a batch of chunks, one warp per chunk and four warps per
block:

.. tabs::

   .. code-tab:: python numba-cuda-mlir

      import numpy as np
      from numba_cuda_mlir import cuda

      from nvmath.device import Compressor

      WARPS_PER_BLOCK = 4

      compressor = Compressor(
          "lz4", np.uint8, "compress", "Warp", max_uncomp_chunk_size=1 << 16
      )

      @cuda.jit
      def compress(uncomp_chunks, uncomp_sizes, comp_chunks, comp_sizes, tmp):
          # one warp per chunk
          warp = cuda.threadIdx.x // 32
          chunk = cuda.blockIdx.x * WARPS_PER_BLOCK + warp
          shmem = cuda.shared.array(0, dtype=np.uint8, alignment=16)
          if chunk < uncomp_chunks.shape[0]:
              compressor.execute(
                  uncomp_chunks[chunk],
                  comp_chunks[chunk],
                  uncomp_sizes[chunk],
                  comp_sizes[chunk:],
                  shmem[warp * compressor.shmem_size_group :],
                  tmp[chunk],
              )

      # launched with WARPS_PER_BLOCK * compressor.shmem_size_group bytes of
      # dynamic shared memory:
      # compress[num_blocks, 32 * WARPS_PER_BLOCK, 0,
      #          WARPS_PER_BLOCK * compressor.shmem_size_group](...)

   .. code-tab:: python CuTe DSL

      import cutlass
      import cutlass.cute as cute
      import numpy as np
      from cutlass.memory import SmemAllocator

      from nvmath.device import Compressor

      WARPS_PER_BLOCK = 4

      compressor = Compressor(
          "lz4", np.uint8, "compress", "Warp", max_uncomp_chunk_size=1 << 16
      )
      # CuTe layouts cannot be empty, so reserve at least one byte per warp.
      shmem_tile = max(compressor.shmem_size_group, 1)

      @cute.kernel
      def compress_kernel(
          uncomp_chunks: cute.Tensor,
          uncomp_sizes: cute.Tensor,
          comp_chunks: cute.Tensor,
          comp_sizes: cute.Tensor,
          tmp: cute.Tensor,
      ):
          # one warp per chunk
          warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
          bid, _, _ = cute.arch.block_idx()
          chunk = bid * WARPS_PER_BLOCK + warp
          shmem = SmemAllocator().allocate_tensor(
              cutlass.Uint8, cute.make_layout((shmem_tile, WARPS_PER_BLOCK)), byte_alignment=16
          )
          if chunk < cute.size(uncomp_chunks, mode=[0]):
              compressor.execute(
                  uncomp_chunks[chunk, None],
                  comp_chunks[chunk, None],
                  uncomp_sizes[chunk],
                  comp_sizes.iterator + chunk,
                  shmem[None, warp],
                  tmp[chunk, None],
              )

      @cute.jit
      def compress(uncomp_chunks, uncomp_sizes, comp_chunks, comp_sizes, tmp):
          num_chunks = cute.size(uncomp_chunks, mode=[0])
          compress_kernel(uncomp_chunks, uncomp_sizes, comp_chunks, comp_sizes, tmp).launch(
              grid=(cute.ceil_div(num_chunks, WARPS_PER_BLOCK), 1, 1),
              block=(32 * WARPS_PER_BLOCK, 1, 1),
              smem=shmem_tile * WARPS_PER_BLOCK,
          )

Complete examples, including decompression and the ``'ans'`` algorithm, are available
for `numba-cuda-mlir`__ and `CuTe DSL`__.

__ https://github.com/NVIDIA/nvmath-python/tree/main/examples/device/numba_cuda_mlir/compression
__ https://github.com/NVIDIA/nvmath-python/tree/main/examples/device/cutedsl/compression

.. note::

   The LTO-IR generated for a compressor calls into pre-compiled nvCOMPDx algorithm
   implementations that libmathdx ships as a universal fatbin. With ``numba-cuda-mlir``
   and CuTe DSL the fatbin is linked automatically. Third-party compilers must link the
   fatbin returned by :func:`~nvmath.device.get_compressor_universal_fatbin`.

.. _device-api-nvcomp-reference:

API Reference
=============

.. currentmodule:: nvmath.device

.. autosummary::
   :toctree: generated/

   Compressor
   compile_compressor_execute
   get_compressor_universal_fatbin
