nvmath-python Release Notes
***************************

.. _Release Notes_v1.1.0:

nvmath-python v1.1.0
====================

.. _Release Notes_v1.1.0_Release Summary:

Release Summary
---------------

This release introduces key new features including distributed binary tensor contraction,
the Cholesky option for the single-GPU and distributed dense linear solvers, new universal
sparse tensor DSL formats and performance improvements, structured 2:4 sparsity support in
the generic SpMM operation (cuSPARSELt), support for cuDSS 1.0, device APIs for compression
based on nvCOMPDx, extended numba-cuda-mlir support, Python 3.15 support, and more. Python
overhead has been reduced across the stateful APIs, especially FFT. See the sections below
for a full list of new features, bug fixes, and deprecations. As always, we look forward to
your feedback and suggestions as we continue to improve the library to meet your needs.

.. _Release Notes_v1.1.0_New Features:

New Features
------------

.. releasenotes/notes/cudss-padded-rhs-b1d9f8a370c246e5.yaml @ b'586044af94ad5e57a4fd2cfc7a3ab0fea3ef7300'

- :class:`nvmath.sparse.advanced.DirectSolver` now accepts batched RHS matrices
  with padding between columns.

.. releasenotes/notes/1423-f38c5c56219e519f.yaml @ b'cccbc633e4eb47f3c2757583e056ac848a650f09'

- The ``execution`` argument may now be specified as str or dict in generic matmul APIs.

.. releasenotes/notes/1502-adf27c37bf00721d.yaml @ b'1c7cd375ab149cc426132b9a640c17008af836da'

- Added support for mixed ``float64`` and ``complex128`` operands in binary tensor
  contractions.

.. releasenotes/notes/1508-56083e0285a71414.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Add support for cutensorMp bindings in :mod:`nvmath.bindings.cutensorMp`.

.. releasenotes/notes/1511-4fbf6b7ef6416870.yaml @ b'2fac78af3ab9d14f786e42b863348f2a8c12ed97'

- Extended :mod:`nvmath.bindings.cusolverMp` to cuSOLVERMp 0.9.0, adding bindings for the
  polar decomposition and singular value decomposition (SVD).

.. releasenotes/notes/1512-3c12743d24205c26.yaml @ b'4c7f559c8c7e8072377b5ab469c060ffe7140620'

- :class:`nvmath.distributed.linalg.DirectSolver` and
  :func:`nvmath.distributed.linalg.direct_solver` now support a Cholesky-based
  solver in addition to the existing LU-based one.

.. releasenotes/notes/1523-e74306f0696bb4dc.yaml @ b'6a6577bd417a359b285ac871093e76598debf769'

- Improved the performance of internal CUDA stream handling, reducing the per-operation
  overhead that the stateful APIs pay to resolve their stream argument.

.. releasenotes/notes/1554-079a9136f13ba8df.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- For the non-distributed generic direct solver, both the stateful and stateless APIs now
  defer factorization status retrieval until requested, improving asynchronous execution.
  :func:`nvmath.linalg.direct_solver` also accepts ``return_info=True`` to return a
  :class:`~nvmath.linalg.FactorizeInfo` object alongside the solution.

.. releasenotes/notes/1556-7c1e4a9b3d0f6528.yaml @ b'ada0f16ee5f1a634c4cad9b223f00ab369ed910a'

- ``nvmath.linalg.SymmetricMatrixQualifier`` and ``nvmath.linalg.HermitianMatrixQualifier``
  accept a new ``positive_definite`` keyword, which records the user-supplied guarantee in
  the new ``properties`` field of ``nvmath.linalg.matrix_qualifiers_dtype``.

.. releasenotes/notes/1556-7c1e4a9b3d0f6528.yaml @ b'ada0f16ee5f1a634c4cad9b223f00ab369ed910a'

- ``nvmath.linalg.matrix_qualifiers_dtype`` gained a ``properties`` field carrying the value
  guarantees asserted through a qualifier's keyword arguments. Its default asserts nothing,
  so qualifiers built without the new keyword behave exactly as before.

.. releasenotes/notes/1565-0f3a9c1d7b2e4f68.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :meth:`nvmath.fft.FFT.create_key_from_metadata` now accepts an optional
  ``strides_in_bytes`` keyword (``bool``, default ``False``). If ``True``,
  the provided ``strides`` are interpreted as byte strides.

.. releasenotes/notes/1565-0f3a9c1d7b2e4f68.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The overhead of :meth:`nvmath.fft.FFT.create_key` and
  :meth:`nvmath.fft.FFT.create_key_from_metadata` has been significantly reduced.

.. releasenotes/notes/1565-0f3a9c1d7b2e4f68.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :meth:`nvmath.fft.FFT.reset_operand` and :meth:`nvmath.fft.FFT.reset_operand_unchecked`
  now accept an optional ``axes`` argument. This lets you reuse a cached plan with
  different transform axes when the new operand and axes produce the same FFT key.

.. releasenotes/notes/1569-c23a9a544044a841.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :class:`nvmath.linalg.DirectSolver` and :func:`nvmath.linalg.direct_solver` now accept
  a new ``qualifiers`` argument describing the left-hand side, which selects the
  factorization: Cholesky when it is claimed positive-definite Hermitian for a complex
  dtype or positive-definite symmetric for a real one, and Bunch-Kaufman when it is
  claimed symmetric without positive definiteness. Both read only the triangle named by
  ``uplo``. Cholesky supports batched inputs with any number of right-hand sides;
  Bunch-Kaufman supports any number of right-hand sides but no batching. The default
  remains LU on a general left-hand side.

.. releasenotes/notes/1601-2f5a8096eaaa5c13.yaml @ b'8888f7930f6ecdc8934e7a7d6ce5be3b506db6fb'

- Added the optional ``release_workspace`` argument to the generic dense
  :meth:`~nvmath.linalg.DirectSolver.factorize` and
  :meth:`~nvmath.linalg.DirectSolver.solve` methods.

.. releasenotes/notes/1611-new-allocators-b89e4c372b3e6cb7.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :class:`cuda.core.MemoryResource` is now accepted for Stateful APIs as allocator.

.. releasenotes/notes/1638-6c92e6584092cea3.yaml @ b'5c49cc5bfd3dd9973aee6fc181ed26598f323870'

- :meth:`nvmath.linalg.advanced.Matmul.plan` no longer waits for work previously queued
  on the stream to finish when the operands are on the GPU. The exception is
  narrow-precision (FP8/FP4) matrix multiplication with quantization scales provided as
  Python scalars, which are still copied to the GPU synchronously.

.. releasenotes/notes/1649-ffc7ffb64a1aa62c.yaml @ b'2a1fde2c08c8e6d2e56e545a872d58d6732c4715'

- In :mod:`nvmath.bindings.cublasLt`, the functions that take a ``cublasLtMatmulAlgo_t``
  (``matmul``, ``matmul_algo_init``, ``matmul_algo_check``,
  ``matmul_algo_cap_get_attribute``, ``matmul_algo_config_get_attribute``, and
  ``matmul_algo_config_set_attribute``) now accept a ``MatmulAlgo`` or
  ``MatmulHeuristicResult`` object in addition to an integer address. The ``result``
  argument of ``matmul_algo_check`` is extended the same way.

.. releasenotes/notes/1669-e952b429db574fad.yaml @ b'd25adae5bc5bb92875ae452590bd29bbea7a5801'

- The ``dtype`` argument of :meth:`nvmath.fft.FFT.create_key_from_metadata` now also
  accepts a :class:`numpy.dtype` or a NumPy scalar type (e.g. ``numpy.complex64``),
  in addition to a data-type name.

.. releasenotes/notes/1704-41739aa0199181a8.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Updated the cuBLAS, cuBLASLt, cuFFT, cuRAND, cuSOLVER, and cuSPARSE bindings in
  :mod:`nvmath.bindings` to CUDA 13.5.

.. releasenotes/notes/1758-80dd50c38135f782.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :class:`nvmath.sparse.Matmul` has a new :attr:`~nvmath.sparse.Matmul.backend`
  property that reports the backend selected by the latest
  :meth:`~nvmath.sparse.Matmul.plan` call as a :class:`nvmath.sparse.MatmulBackend`
  value: code generation, cuSPARSE, or cuSPARSELt.

.. releasenotes/notes/blocknoncyclic-deprecated-966a16768f571f44.yaml @ b'b9f0a5febe4579d75378ee0a465aa88f100bf20d'

- :class:`nvmath.distributed.distribution.BlockCyclic` now supports inferred block sizes.
  Passing ``block_sizes=None`` defers the block size resolution until the distribution is
  bound to a global shape, assigning a single contiguous block of the data to each process
  (uniform partition sizes). This allows expressing the deprecated ``BlockNonCyclic``
  distribution as a regular ``BlockCyclic``, e.g. ``BlockCyclic(process_grid,
  block_sizes=None)``. A new ``block_sizes_inferred`` property reports whether the block
  sizes are inferred.

.. releasenotes/notes/callbacks-numba-cuda-mlir-1bd60c810ea3ccf2.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :func:`nvmath.fft.compile_prolog` and :func:`nvmath.fft.compile_epilog` accept a new
  ``compiler`` option (``'numba-cuda'`` or ``'numba-cuda-mlir'``). By default,
  ``numba-cuda`` is used if it is installed, otherwise ``numba-cuda-mlir``.

.. releasenotes/notes/cublasdx-mlir-advanced-apis-19a967f10e337a44.yaml @ b'c242d2aebb89ea16c5da7d838ad7051d3ff887bc'

- The advanced cuBLASDx ``Matmul`` APIs are now supported by the
  ``numba-cuda-mlir`` compiler in addition to ``numba-cuda``. This covers the
  opaque tensor APIs (``make_tensor``, ``make_fragment_like``, ``copy``,
  ``copy_fragment``, ``copy_wait``, ``clear``, and ``axpby``), the
  ``Matmul`` layout getters, the accumulator APIs
  (``suggest_accumulator``, ``get_accumulator``, and their partitioning and
  fragment methods), the tensor-based ``Matmul.execute`` overloads, and the
  ``DevicePipeline`` and ``TilePipeline`` objects.

.. releasenotes/notes/cudss-threading-lib-discovery-b6a065f5c9a76b36.yaml @ b'bff5f266fd28a0d4421df07f1738aec5eb6893ce'

- :class:`nvmath.sparse.advanced.DirectSolver` now locates the cuDSS multithreading
  library automatically, using ``cuda-pathfinder``, if
  :attr:`nvmath.sparse.advanced.DirectSolverOptions.multithreading_lib` is not
  specified.

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The ``Solver`` device API now exposes the cuSOLVERDx ``'modified_lu'``,
  ``'bdsvd'`` and ``'gesvd'`` functions, adding modified LU factorization of
  an orthonormal matrix and singular value decomposition of bidiagonal and
  general matrices. They require libmathdx 0.4.2 or later (CUDA Toolkit 13).

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The ``job`` parameter of ``Solver`` now also accepts a sequence of two
  values, ``(job_u, job_vt)``, which selects the left and the right singular
  vectors separately for ``'bdsvd'`` and ``'gesvd'``. A single value is
  applied to both sides.

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The ``arrangement`` and ``leading_dimensions`` parameters of ``Solver`` now
  accept up to three elements, describing the third matrix used by the
  singular value decomposition functions. Omitted trailing elements of
  ``arrangement`` default to ``arr_A``, and ``leading_dimensions`` accepts 0
  for a matrix that the function does not use. The new ``c_arrangement`` and
  ``ldc`` properties expose the third element.

.. releasenotes/notes/cusolverdx-hegst-hegv-0135736936651934.yaml @ b'b8e644b4b00d7e9b0018d6b0350212d6e845568b'

- The ``Solver`` device API now exposes the cuSOLVERDx ``'hegst'`` and
  ``'hegv'`` functions, adding reduction of a Hermitian-definite generalized
  eigenproblem to standard form and the generalized eigenvalue solver for
  Hermitian dense matrices. They require libmathdx 0.4.2 or later
  (CUDA Toolkit 13).

.. releasenotes/notes/cusolverdx-hegst-hegv-0135736936651934.yaml @ b'b8e644b4b00d7e9b0018d6b0350212d6e845568b'

- The new ``eig_type`` parameter of ``Solver`` selects the form of the
  Hermitian-definite generalized eigenproblem solved by ``'hegst'`` and
  ``'hegv'``, matching LAPACK's ``itype``. It defaults to ``1``.

.. releasenotes/notes/cusolverdx-thread-execution-6ba8d42b27be4dd3.yaml @ b'9b4660d14e9312363bf10935df1600b1a05104ba'

- The cuSOLVERDx device APIs now accept ``execution='Thread'``, running an
  independent solve per thread. The block-only ``batches_per_block`` and
  ``block_dim`` parameters are rejected in this mode, and the
  ``batches_per_block``, ``block_dim`` and ``block_size`` properties are ``None``.

.. releasenotes/notes/cusolverdx-universal-fatbin-ce0af30072b627ea.yaml @ b'c712efdb52478140ce6d6136f23582d5719f5fd9'

- Added :func:`nvmath.device.get_solver_universal_fatbin`, which returns the universal
  cuSOLVERDx fatbin that third-party compilers must link together with the LTO-IR from
  :func:`nvmath.device.compile_solver_execute`. The fatbin is the same for every
  :class:`nvmath.device.Solver`, so it needs to be linked only once per program.

.. releasenotes/notes/cutensor-2.9-d406e9eacb45e4ba.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Updated the :mod:`nvmath.bindings.cutensor` bindings to support up to version 2.9.0.

.. releasenotes/notes/cutensormp-distribution-additions-554682303e4c054c.yaml @ b'c7c2b21c8c7b1424c86deda7cc459804e8c4f675'

- :class:`nvmath.distributed.distribution.BlockCyclic` distribution now fully supports n-d
  tensors.

.. releasenotes/notes/cutensormp-distribution-additions-554682303e4c054c.yaml @ b'c7c2b21c8c7b1424c86deda7cc459804e8c4f675'

- :class:`nvmath.distributed.distribution.ProcessGrid` (and consequently
  :class:`nvmath.distributed.distribution.BlockCyclic` distribution) now support replicas.
  Passing a ``replication_factor > 1`` to the ProcessGrid constructor indicates that each
  partition of the global tensor is on ``replication_factor`` processes. Note that which
  processes hold replicas depends on the process grid layout.

.. releasenotes/notes/cutensormp-distribution-additions-554682303e4c054c.yaml @ b'c7c2b21c8c7b1424c86deda7cc459804e8c4f675'

- :class:`nvmath.distributed.distribution.ProcessGrid` now supports custom process grid
  layouts. If ``replication_factor > 1``, the first dimension of the process grid shape must
  be the replication factor.

.. releasenotes/notes/cutensormp-distribution-additions-554682303e4c054c.yaml @ b'c7c2b21c8c7b1424c86deda7cc459804e8c4f675'

- :class:`nvmath.distributed.distribution.Redistribute` can now redistribute a tensor from
  or to a BlockCyclic distribution (including a distribution with replication factor > 1).

.. releasenotes/notes/cutensormp-distribution-additions-554682303e4c054c.yaml @ b'c7c2b21c8c7b1424c86deda7cc459804e8c4f675'

- Added :class:`nvmath.distributed.distribution.FullyReplicated` distribution to indicate a
  tensor that is replicated on all processes.

.. releasenotes/notes/distributed-tensor-contraction-7b4256c8b86ad8cd.yaml @ b'03d363c4762ad4ed459eda4f026c4e0094e9cd06'

- New distributed binary tensor contraction APIs to run on multi-node/multi-GPU systems,
  including :class:`nvmath.distributed.tensor.BinaryContraction` and
  :func:`nvmath.distributed.tensor.binary_contraction`.

.. releasenotes/notes/fft-key-protocol-6c51a8e2047bd930.yaml @ b'bf3f8ab2a8b5872ab8c1a8987e724fb5c75af03a'

- Added ``nvmath.fft.FFTKey``, a hashable protocol for keys that identify FFT
  problem specifications for caching and plan reuse.
  The public FFT key API annotations now use this protocol.

.. releasenotes/notes/lazy-bindings-init-7a3c9e2b1d4f8c60.yaml @ b'4da47d8262008f308588287ae1fa039f1439d195'

- ``nvmath`` and ``nvmath.bindings`` now import high-level subpackages and
  library wrappers on first access instead of loading every wrapper
  (including optional ``*Mp`` and NVSHMEM modules) during package import.
  Importing ``nvmath.bindings.cycurand`` therefore no longer pulls in
  ``fft`` / ``linalg`` / ``sparse`` / ``tensor``. Public names, ``__all__``,
  and the behavior that optional binding modules are ``None`` when
  unavailable are unchanged.

.. releasenotes/notes/macko-kernel-fc50f21483a8540b.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The :class:`nvmath.sparse.Matmul` and :func:`nvmath.sparse.matmul` APIs
  now use a specialized kernel for a binary compressed DELTA(4) SpMV
  operation with ``__half`` operands. Such a UST is created by converting a
  CSR to ``DELTA(4)`` with ``binary=True``. The operands must be on the GPU.
  The specialized kernel is based on the work of Vladimir Macko and
  Vladimir Boza. The top-level LICENSE has been modified accordingly.

.. releasenotes/notes/matmul-integer-width-ilp64-df42db30efc37b96.yaml @ b'78e0b818a4ad3b3ac915096f277de8709eeb75f7'

- Generic matrix multiplications now automatically switch to ILP64 when a matrix dimension,
  leading dimension, stride, or batch count exceeds the 32-bit integer limit. ILP64 requires
  a cuBLAS (GPU) or NVPL BLAS (CPU) that provides the ``*_64`` functions.

.. releasenotes/notes/nvcompdx-cutedsl-7c41e9a2d05b3f68.yaml @ b'b38e780fde1ad56645ecc0ee8952774679843cef'

- The nvCOMPDx device functions (:class:`nvmath.device.Compressor`) can be called from
  CuTe DSL (experimental) kernels with
  ``Compressor.execute(input, output, input_size, output_size, shmem, tmp)``, taking
  ``cute.Tensor`` or ``cute.Pointer`` buffers. The compressor traits are plain Python
  integers usable inside kernels. New CuTe DSL examples, mirroring the nvCOMPDx samples
  in CUDALibrarySamples, cover warp-level LZ4, block-level ANS, and fused ANS
  decompression with a reduction.

.. releasenotes/notes/nvcompdx-cutedsl-7c41e9a2d05b3f68.yaml @ b'b38e780fde1ad56645ecc0ee8952774679843cef'

- Added ``nvmath.device.get_compressor_universal_fatbin``, which returns the universal
  nvCOMPDx fatbin that third-party compilers must link together with the LTO-IR from
  ``nvmath.device.compile_compressor_execute``.

.. releasenotes/notes/nvcompdx-device-api-5d2a8f1c7e3b9a64.yaml @ b'dc8d94178ee0d46cd4b13869c63f3ad979129787'

- Added experimental nvCOMPDx support to :mod:`nvmath.device` with the new
  :class:`nvmath.device.Compressor` class, which describes LZ4 and ANS chunk
  compression and decompression device functions and exposes their traits (scratch
  buffer sizes, alignments, maximum compressed chunk size). The LTO-IR of the device
  function can be generated with ``nvmath.device.compile_compressor_execute`` for use
  with third-party compilers.

.. releasenotes/notes/nvcompdx-numba-cuda-mlir-019b85e6882cd5ae.yaml @ b'185b0a2dfe86338070f53df18825bb450356be37'

- The nvCOMPDx device functions (:class:`nvmath.device.Compressor`) can be called from
  ``numba-cuda-mlir`` kernels with
  ``Compressor.execute(input, output, input_size, output_size, shmem, tmp)``. The
  compressor traits are also available inside kernels. New examples, mirroring the
  nvCOMPDx samples in CUDALibrarySamples, cover warp-level LZ4, LZ4 interoperability
  with the CPU, block-level ANS, and fused ANS decompression with a reduction.

.. releasenotes/notes/nvfp4-d-scalar-scaling-a4b8d963e0f1725c.yaml @ b'04bf51d8a5044c8bd208d0cce88acdb07806d018'

- Single-GPU matmul now accepts an optional
  ``quantization_scales.d`` scalar or single-element ``float32`` tensor for
  block-scaled FP4 output. This tensor-wide normalization defaults to 1 and is
  applied before generating the per-block output scales. Reconstruct the result
  by multiplying the FP4 values by ``d_out_scale`` and dividing by the normalization.
  Distributed matmul does not support this normalization.

.. releasenotes/notes/nvmath-distributed-init-nccl-comm-983a7cd9ebedf4d6.yaml @ b'823d23c395abab7be0ab0072dedb4fb2686bb080'

- :func:`nvmath.distributed.initialize` now accepts an optional ``nccl_comm`` argument, a
  pre-existing NCCL communicator (nccl4py ``nccl.core.Communicator``), to use as parent
  communicator for the ``"nccl"`` backend instead of creating a new communicator.

.. releasenotes/notes/python-315-b3a2c1d4e5f67890.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Added Python 3.15 support.

.. releasenotes/notes/random-numba-cuda-mlir-9670f94351a3b51a.yaml @ b'9242b915c9a923e705a988a333d871754773a120'

- The cuRAND device APIs in :mod:`nvmath.device.random` now support the
  ``numba-cuda-mlir`` compiler in addition to ``numba-cuda``. See
  :ref:`device-api-supported-compilers` for details.

.. releasenotes/notes/redistribute-cutensormp-strides-dtypes-25e08bfc1ba3be9e.yaml @ b'0f5eeb3cb7ba528794e192a93f59d2505cba72cc'

- :class:`nvmath.distributed.distribution.Redistribute` API now accepts any local input
  memory layout (strides) when the redistribution is performed with the cuTENSORMp backend
  (i.e. when both the input and output distributions are compatible with BlockCyclic and the
  NCCL backend is available). Note that when the input is not in compact Fortran order,
  cuTENSORMp requires the local strides to be identical on all ranks. Redistributions
  performed with the cuFFTMp backend (Box distributions) are unchanged: the input must still
  be in C or Fortran order.

.. releasenotes/notes/redistribute-cutensormp-strides-dtypes-25e08bfc1ba3be9e.yaml @ b'0f5eeb3cb7ba528794e192a93f59d2505cba72cc'

- A new ``result_layout`` option has been added to ``RedistributeOptions`` to control the
  memory layout of the result: ``"auto"`` (the default), which gives the result the same
  layout as the input operand; ``"C"`` (row-major); ``"F"`` (column-major); or an explicit
  axis order. For redistributions performed with the cuFFTMp backend, the input and the
  result must use the same C or Fortran order.

.. releasenotes/notes/redistribute-cutensormp-strides-dtypes-25e08bfc1ba3be9e.yaml @ b'0f5eeb3cb7ba528794e192a93f59d2505cba72cc'

- Redistribution with the cuTENSORMp backend supports exactly the following data types:
  ``float16``, ``bfloat16``, ``float32``, ``float64``, ``complex64`` and ``complex128``.
  Redistributions performed with the cuFFTMp backend are unchanged and continue to support
  any data type whose element size is 4, 8, or 16 bytes.

.. releasenotes/notes/spmm-cusparselt-structured-561adaf4b1107b75.yaml @ b'fc75ae15f162c099581e6ee5a65513fdcab86aac'

- The :class:`nvmath.sparse.Matmul` and :func:`nvmath.sparse.matmul` APIs now
  dispatch a binary structured 2:4 UST to cuSPARSELt for fp16, bf16, and fp32
  operands (fp32 computes as TF32). Such a UST is created by converting to
  ``Structured(2, 4)`` with ``binary=True``. The operands must be on the GPU,
  ``a`` must not be transposed, and batching is not supported.
  :class:`~nvmath.sparse.ust.interfaces.torch_interface.TorchUST` uses the same
  dispatch path.

.. releasenotes/notes/ust-binary-conversion-4d4feaf04072590f.yaml @ b'fc75ae15f162c099581e6ee5a65513fdcab86aac'

- Added the ``binary`` option to :meth:`nvmath.sparse.ust.Tensor.convert` for
  conversions that need a compression the UST format cannot express. The
  conversion ``CSR -> Delta<N>`` packs the N-bit deltas, and the conversion
  ``DenseRight -> Structured2:4`` prunes in place and compresses the result for
  cuSPARSELt.
  :meth:`nvmath.sparse.ust.interfaces.torch_interface.TorchUST.from_torch`
  now takes the same option, together with a ``tensor_format``.

.. releasenotes/notes/ust-compact-dia-formats-14e4d54af8dae048.yaml @ b'fc75ae15f162c099581e6ee5a65513fdcab86aac'

- Added the compact (unpadded) diagonal formats ``DIAICompact``,
  ``DIAJCompact``, ``SkewDIAICompact``, and ``SkewDIAJCompact`` to
  :class:`nvmath.sparse.ust.NamedFormats`. The ``RANGE`` level format now takes
  a padding flag, which defaults to padded.

.. releasenotes/notes/ust-faster-conversion-12d0e68b9dd79ea2.yaml @ b'fc75ae15f162c099581e6ee5a65513fdcab86aac'

- Improved the performance of UST format conversions on the host. The
  conversion ``CSR -> Delta`` has a dedicated fast path.

.. releasenotes/notes/ust-jagged-formats-807b134073379572.yaml @ b'fc75ae15f162c099581e6ee5a65513fdcab86aac'

- Added the ``ConstJagged`` (fixed offset) and ``VarJagged`` (per-row offset)
  formats to :class:`nvmath.sparse.ust.NamedFormats`, based on the new
  ``CONST_OFFSET`` and ``VAR_OFFSET`` level formats. The
  :class:`nvmath.sparse.Matmul` and :func:`nvmath.sparse.matmul` APIs support
  them through code generation.


.. _Release Notes_v1.1.0_Bugs Fixed:

Bugs Fixed
----------

.. releasenotes/notes/1832-1704e5484090d801.yaml @ b'63ec10b82f1b50ff8ef249ac1fa2755391ac9b9f'

- PyTorch lazy conjugation (e.g., ``x.conj()``) is now handled identically for every
  memory and execution space. Previously, depending on the memory space and on in-place
  use, the flag was silently ignored (leading to wrong results), honored, or rejected.
  It is now honored where the underlying library can apply it: operands ``a`` and ``b``
  of the ``Matmul`` classes and the multiplicand operands of tensor contractions.
  Everywhere else (FFT, distributed FFT, ``Redistribute``, the ``DirectSolver``
  classes, ``Matmul`` operand ``c``, and contraction addend and ``out``), including the
  function forms, a lazily conjugated operand raises :class:`ValueError`; call
  ``resolve_conj()`` first. Other lazy flags (e.g., the negative bit set by
  ``x.conj().imag``) are never respected and must be resolved by the caller. See
  ``examples/tensor/contraction/example08_torch_lazy_conjugation.py`` for an example.

.. releasenotes/notes/1832-1704e5484090d801.yaml @ b'63ec10b82f1b50ff8ef249ac1fa2755391ac9b9f'

- ``reset_operands`` of :class:`nvmath.linalg.Matmul`,
  :class:`nvmath.linalg.advanced.Matmul`, :class:`nvmath.sparse.Matmul` and
  :class:`nvmath.distributed.linalg.advanced.Matmul` no longer raises a spurious
  "different conjugate flag" error when the operands are copied to the execution space.

.. releasenotes/notes/cudss-padded-rhs-b1d9f8a370c246e5.yaml @ b'586044af94ad5e57a4fd2cfc7a3ab0fea3ef7300'

- Fixed incorrect results from :class:`nvmath.sparse.advanced.DirectSolver` for
  an unbatched RHS matrix with padding between columns.

.. releasenotes/notes/cudss-win-keep-threading-layer-loaded-4f1c8a7d92b3e605.yaml @ b'44aa7f35f8da765f28798c8519a773c7f7b5771b'

- Fixed a crash (access violation) on Windows when a sparse direct solver using the cuDSS
  multithreading layer is freed.

.. releasenotes/notes/distributed-fft-reset-strides-e1c8612d98c71d28.yaml @ b'b7ef1831533cba3692081436c061b572317cf963'

- Fixed :meth:`nvmath.distributed.fft.FFT.reset_operand` to reject GPU replacement
  operands whose strides differ from those expected by the FFT plan. Previously,
  these resets could silently produce incorrect results.

.. releasenotes/notes/distributed-matmul-release-aux-scale-reset-92380baafe407a15.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- After :meth:`nvmath.distributed.linalg.advanced.Matmul.release_operands`,
  :meth:`~nvmath.distributed.linalg.advanced.Matmul.reset_operands` now correctly
  raises ``ValueError`` if the plan requires an auxiliary output scale and
  ``epilog_inputs["aux_quantization_scale"]`` is missing. If the epilog also
  requires a bias, the reset accepts both the bias and the scale in ``epilog_inputs``.

.. releasenotes/notes/distributed-matmul-scalar-scale-stream-ordering-4b4298d6e8f343f9.yaml @ b'ea61312f81f680f446e202f9db7ec7fbc7875f71'

- Fixed a potential stream-ordering race involving scalar quantization scales
  in :class:`nvmath.distributed.linalg.advanced.Matmul`.

.. releasenotes/notes/distributed-matmul-scale-reset-parity-f3859279971528ab.yaml @ b'b77341cff3a9e20c6f762ad44ae9a7870b0f5f99'

- Fixed behavior of :meth:`nvmath.distributed.linalg.advanced.Matmul.reset_operands`
  and :meth:`~nvmath.distributed.linalg.advanced.Matmul.reset_operands_unchecked` so
  that both update only the supplied quantization scales and reuse compatible device
  buffers.

.. releasenotes/notes/reset-operand-sheap-6f5be05baa4d1ce4.yaml @ b'491a5c8e6a48b6e8f3d15197c1e355d1cc2bae40'

- Fixed distributed matmul ``reset_operands()`` and Redistribute ``reset_operand()``
  accepting a new GPU operand whose NVSHMEM symmetric-heap status (i.e. whether the operand
  is on the symmetric heap or not) did not match the operand it replaces. Such a mismatch
  now raises ``TypeError``; ``reset_operand(s)_unchecked`` skips the check.

.. releasenotes/notes/torch-cpu-to-cuda-copy-blocking-70ec4d323a159496.yaml @ b'8f06542a0afcead2c1d04b0f01b2442ecffe1f6f'

- When padded PyTorch CPU operands are used for GPU execution, single-device
  and distributed API calls such as :meth:`~nvmath.linalg.Matmul.reset_operands`
  now correctly finish copying the operands to the GPU before returning.

.. releasenotes/notes/1494-72d0c853ee472a82.yaml @ b'7b6dd9d899c0e5bae99f7124f4472f4b8d2495ee'

- Fixed invalidation of tensor contraction plan preferences on planning failure.

.. releasenotes/notes/1512-3c12743d24205c26.yaml @ b'4c7f559c8c7e8072377b5ab469c060ffe7140620'

- Fixed an issue where a failed
  :meth:`nvmath.distributed.linalg.DirectSolver.factorize` left the object marked as
  factorized, so a subsequent :meth:`~nvmath.distributed.linalg.DirectSolver.solve`
  returned a result computed from the incomplete factors. The object is now left
  un-factorized and ``solve()`` raises to report that no factorization is available.

.. releasenotes/notes/1543-a806543c6688dc8e.yaml @ b'3be0e8ac0fec71b562be977d06e3fdeb6217e458'

- Fixed a failure in tensor contraction when calling ``execute()`` after
  ``release_operands()`` and ``reset_operands()`` with an explicit host ``out`` operand.

.. releasenotes/notes/1547-a586fe651ebfa979.yaml @ b'483a99a2273b8b965428a5315fef0bfa054a519b'

- Fixed tensor contraction ``free()`` method not being idempotent.

.. releasenotes/notes/1548-23bf2a1d7c2314eb.yaml @ b'45311058f502c9ea5243839318cbdd1bf076c7b0'

- Fixed tensor contractions with repeated output modes producing incorrect results; these
  now require an explicit ``out`` and fill only the matching diagonal.

.. releasenotes/notes/1560-4c8e1b7a09d5f326.yaml @ b'ac92fc9876cb2d15de34fe1536722d2aaa502002'

- Fixed an issue with redundant handlers in an internal logger used in
  :class:`nvmath.fft.FFT`. A ``logging.NullHandler`` was appended to the
  logger each time an operation that involved checking the operand layout
  without an explicit logger was called, such as :meth:`nvmath.fft.FFT.create_key`,
  :meth:`nvmath.fft.FFT.create_key_from_metadata`,
  :meth:`nvmath.fft.FFT.reset_operand`, etc. These handlers persisted for the
  lifetime of the process and made each such call progressively slower.

.. releasenotes/notes/1565-0f3a9c1d7b2e4f68.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Fixed FFT cache-key collisions for requests that differed in operand library or
  device, execution GPU, blocking behavior, workspace allocator, or result layout.
  For example, a cache could return an FFT object planned for GPU 0 when asked to
  transform the same CPU array on GPU 1. Requests could also collide when their
  callbacks specified the same LTO-IR pointer with different code sizes.

.. releasenotes/notes/1636-14f656b6a8c50004.yaml @ b'b860b69fd0bce7f010ca5cb1c55b7392838ca4d8'

- Fixed :class:`nvmath.linalg.advanced.Matmul` producing incorrect results or errors when
  :meth:`~nvmath.linalg.advanced.Matmul.plan` is called again with a different epilog.

.. releasenotes/notes/1663-1d1050c4b6428398.yaml @ b'6b4d52afb67bcec3f7a7df2e68af18a7e70e81ff'

- Fixed a race in :class:`nvmath.linalg.DirectSolver` where
  :meth:`~nvmath.linalg.DirectSolver.release_operands` or
  :meth:`~nvmath.linalg.DirectSolver.free` could release an internal buffer while a
  :meth:`~nvmath.linalg.DirectSolver.reset_operands` copy issued on a different stream
  was still pending, potentially corrupting newly allocated memory. Calling
  :meth:`~nvmath.linalg.DirectSolver.release_operands` before any computation no longer
  fails.

.. releasenotes/notes/1671-6f2b9d4a81c730e5.yaml @ b'7571fd522b93ab277bfbb718491aab99b23813ce'

- Fixed :class:`nvmath.distributed.linalg.DirectSolver` and
  :func:`nvmath.distributed.linalg.direct_solver` incorrectly rejecting
  column-major operands with one local row and padding between columns.

.. releasenotes/notes/1679-656653a6d1e985ec.yaml @ b'a1170b5fc9ce052b4bad3250b202cebe738fc409'

- Fixed an issue where ``nvmath.distributed`` operations on PyTorch CPU tensors with
  an explicit ``stream`` could leave the caller's current PyTorch CUDA stream set to
  that stream after the call returned, instead of restoring the stream that was
  current before the call.

.. releasenotes/notes/1693-de9dba01be5567ad.yaml @ b'0dd619a8fd6a132397acfb660d7c407d66660163'

- Fixed :meth:`nvmath.linalg.advanced.Matmul.reset_operands` accepting GPU operands with
  lower memory alignment than the original operands, which could cause
  :meth:`~nvmath.linalg.advanced.Matmul.execute` to fail with
  ``CUBLAS_STATUS_NOT_SUPPORTED``. A ``ValueError`` is now raised instead.

.. releasenotes/notes/1705-046e37db212e50ba.yaml @ b'13a4b90ba5cd69da81e2e6fc4e9d6076ad9d2e2a'

- Fixed ``reset_operands()`` of :class:`nvmath.tensor.BinaryContraction` and
  :class:`nvmath.tensor.TernaryContraction` rejecting non-contiguous CPU operands with the
  same layout as the original ones. CPU operands are now only required to match the shape
  and data type of the original ones, and may have different strides.

.. releasenotes/notes/1758-80dd50c38135f782.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Fixed :meth:`nvmath.sparse.Matmul.reset_operands` handling of changes to the
  number of stored elements in sparse operand ``a``. Previously, resetting ``a``
  before :meth:`~nvmath.sparse.Matmul.plan` could reject a valid operand or accept
  one with the wrong number of stored elements, and resetting a host operand ``a``
  with a different number of stored elements before planning or when using code
  generation could fail. With cuSPARSE or cuSPARSELt, a new ``a`` must match the
  number of stored elements used when planning; before planning or with code
  generation, a different number of stored elements is accepted for both host and
  device operands.

.. releasenotes/notes/1758-80dd50c38135f782.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Executing a :class:`nvmath.sparse.Matmul` could use operands from an earlier plan, or
  fail, if it was planned again after switching from code generation back to library
  dispatch, or after a failed :meth:`~nvmath.sparse.Matmul.plan` call. It now uses the
  current operands.

.. releasenotes/notes/1773-e4fff21814e509d8.yaml @ b'a54e779fc210ab92a1a2f85bcc5b17a24302aaf0'

- Fixed :class:`nvmath.fft.FFT` keys (:meth:`~nvmath.fft.FFT.create_key`,
  :meth:`~nvmath.fft.FFT.get_key`) that could be incorrect for C2R FFTs and for FFTs
  whose operand and execution are in different memory spaces. Reusing an FFT object
  based on such a key could produce incorrect results.

.. releasenotes/notes/1774-43527133bdabe1b1.yaml @ b'ea6906d5dd3f2aed6bebb7cdfffa1ee41fe1c7c3'

- Fixed in-place FFTs (``inplace=True``) not ignoring the ``result_layout`` option of
  :class:`nvmath.fft.FFTOptions` as documented. With
  ``result_layout="natural"``, some operand layouts that ``"optimized"`` accepts (for
  example, an F-order operand) were rejected with ``UnsupportedLayoutError``.

.. releasenotes/notes/allocate-symmetric-memory-axis-order-fix-0239f48704f417a5.yaml @ b'0aa316d0b11e132e406c2fc6c98bfb2c5f1d77cf'

- Fixed :func:`nvmath.distributed.allocate_symmetric_memory` raising
  ``ValueError: CudaDistributedTensor only supports 'C' or 'F' order`` when
  ``package=cupy`` and ``axis_order`` is a dense axis permutation that is
  neither C- nor F-order (3-D shapes and higher). Any dense (possibly
  permuted) ``axis_order`` is now accepted, as documented.

.. releasenotes/notes/allreduce-object-fix-254844895bf2fef4.yaml @ b'42e7ac5853647cbd5f51c1ffe1c66993ee0495e6'

- Fixed usage of some distributed APIs with Box distribution being incorrectly reported as
  error when using torch.distributed as bootstrapping mechanism.

.. releasenotes/notes/contraction-reset-host-out-5233ba5ec2d294c0.yaml @ b'05b856500d25c394232f5bf55241959f91d747ac'

- After replacing a CPU ``out`` tensor with
  :meth:`~nvmath.tensor.BinaryContraction.reset_operands` or
  :meth:`~nvmath.tensor.TernaryContraction.reset_operands`, a contraction
  that writes only to the diagonal now preserves the replacement tensor's
  off-diagonal values.

.. releasenotes/notes/cublasdx-execute-validation-and-partitioner-44afeb9d25982841.yaml @ b'1b0773f941b34380be6d619e36aa591968e43630'

- :meth:`nvmath.device.Matmul.execute` with opaque tensors now raises a typing error
  when a tensor was created from a :class:`nvmath.device.Matmul` with a different
  definition. Previously such tensors were silently reinterpreted with the receiver's
  layout and produced wrong results. To reuse a buffer, wrap it again with
  ``make_tensor(buffer, MM.get_layout_*())``.

.. releasenotes/notes/cublasdx-execute-validation-and-partitioner-44afeb9d25982841.yaml @ b'1b0773f941b34380be6d619e36aa591968e43630'

- :meth:`nvmath.device.Matmul.execute` with opaque tensors now raises a typing error
  when the tensors are not passed in A, B, C order. Previously swapped operands
  compiled and produced wrong results.

.. releasenotes/notes/cublasdx-execute-validation-and-partitioner-44afeb9d25982841.yaml @ b'1b0773f941b34380be6d619e36aa591968e43630'

- ``map_fragment_index``, ``is_thread_active``, ``is_predicated`` and
  ``is_index_in_bounds`` on an accumulator from ``Matmul.get_accumulator()`` now use
  that accumulator's layout. Previously they always used the suggested layout, so
  a manual epilogue wrote fragment elements to wrong coordinates of C.

.. releasenotes/notes/cublasdx-mlir-advanced-apis-19a967f10e337a44.yaml @ b'c242d2aebb89ea16c5da7d838ad7051d3ff887bc'

- Fixed a ``KeyError`` raised by ``make_fragment_like`` and by
  ``make_tensor`` with a dtype-converting layout when the ``Matmul`` uses a
  complex data type.

.. releasenotes/notes/cublasdx-mlir-advanced-apis-19a967f10e337a44.yaml @ b'c242d2aebb89ea16c5da7d838ad7051d3ff887bc'

- Fixed an ``Alignment must be a multiple of 8`` error raised by
  ``make_fragment_like`` for register fragments whose layout alignment is
  smaller than the pointer size.

.. releasenotes/notes/cublasdx-mlir-advanced-apis-19a967f10e337a44.yaml @ b'c242d2aebb89ea16c5da7d838ad7051d3ff887bc'

- Fixed a ``cannot be represented as a NumPy dtype`` error raised by
  ``make_tensor``, ``make_fragment_like``, and by ``copy`` and
  ``copy_fragment`` with an explicit alignment, when the ``Matmul`` uses a
  complex data type.

.. releasenotes/notes/cublasmp-matmul-replan-fix-1b5af3027ff94790.yaml @ b'edded5c13ceefc57f8cab9e8aa7849285e55a6c0'

- Fixed re-planning of a distributed matrix multiplication
  :class:`nvmath.distributed.linalg.advanced.Matmul` (calling ``plan()`` again on the same
  instance). The previous plan's epilog state is now reset in the cuBLASMp descriptor, and
  the previous plan's cuBLASMp matrix descriptors are released. Previously, re-planning with
  a different or no epilog could leave stale state behind, causing incorrect results on the
  subsequent execution.

.. releasenotes/notes/distributed-matmul-release-scale-reset-8d4ac1b6f207e953.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- After ``release_operands()``, distributed advanced matmul's ``reset_operands()``
  now correctly raises ``ValueError`` if any required operand scale is missing from
  ``quantization_scales``.

.. releasenotes/notes/fft-inplace-key-57b8df45184ea488.yaml @ b'502077c87206de51468741c0b7b305a0efd7f66b'

- Fixed FFT keys to distinguish between in-place and out-of-place operations.

.. releasenotes/notes/fix-distributed-matmul-release-scale-ownership-685de73eb386b782.yaml @ b'f21bc36eba5b85f40fc6d39e9c8451f7077b8489'

- Fixed an issue in
  :meth:`nvmath.distributed.linalg.advanced.Matmul.release_operands`
  that caused the method to clear the caller's scale factors when the scales
  were supplied as an instance of
  :class:`~nvmath.distributed.linalg.advanced.MatmulQuantizationScales`.

.. releasenotes/notes/fix-matmul-qualifiers-mutation-7a4b9c2e8d1f3056.yaml @ b'bfa57a1d28fd96d1370dd31289f4e4aa3ee3f027'

- Fixed an issue in :class:`nvmath.linalg.advanced.Matmul`,
  :class:`nvmath.sparse.Matmul`, and
  :class:`nvmath.distributed.linalg.advanced.Matmul` where the ``qualifiers`` array
  passed by the user could be modified. When operands were conjugated PyTorch tensors,
  reusing the same ``qualifiers`` array across calls gave incorrect results, and passing
  a read-only array raised an error.

.. releasenotes/notes/fix-matmul-qualifiers-mutation-7a4b9c2e8d1f3056.yaml @ b'bfa57a1d28fd96d1370dd31289f4e4aa3ee3f027'

- :class:`nvmath.linalg.advanced.Matmul`, :class:`nvmath.sparse.Matmul`, and
  :class:`nvmath.distributed.linalg.advanced.Matmul` now raise a ``ValueError`` if
  ``qualifiers`` is not a NumPy array of length 3.

.. releasenotes/notes/fix-matmul-release-scale-ownership-d9b0a93b0e8089c2.yaml @ b'ae2ee9dd628d429dd5c5d9c99f1e84ca9ce88bae'

- Fixed an issue in
  :meth:`nvmath.linalg.advanced.Matmul.release_operands`
  that caused the method to clear the caller's scale factors when the scales
  were supplied as an instance of
  :class:`~nvmath.linalg.advanced.MatmulQuantizationScales`.

.. releasenotes/notes/fix-matmul-transpose-mode-deprecation-dc4813f7e36a6687.yaml @ b'b0f1a137c6d164a80b2193442118a129638dc9d4'

- Fixed unexpected ``DeprecationWarning`` messages about ``transpose_mode``
  caused by internal property access when compiling device matrix multiplication
  operations or creating their Numba types.

.. releasenotes/notes/generic-matmul-reset-cpu-operand-strides-dc42a0c193734d8f.yaml @ b'76702c69d3aa2628d6c7e00d4055debd17467496'

- :meth:`nvmath.linalg.Matmul.reset_operands` now correctly raises
  :class:`ValueError` when a replacement operand has different strides from
  the original and the operands' memory space differs from the execution space.

.. releasenotes/notes/matmul-out-of-place-algorithms-9ea7c02d5f1346b8.yaml @ b'3b858472ea766e816b4d5252366a092b90a0c09d'

- Fixed :class:`nvmath.linalg.advanced.Matmul` selecting algorithms that only support
  in-place output for out-of-place operations, which could cause
  ``CUBLAS_STATUS_NOT_SUPPORTED`` during execution. Planning now filters these algorithms
  and raises ``RuntimeError`` if no suitable candidates remain.

.. releasenotes/notes/matmul-quantization-scale-reset-parity-9ef7038d243af744.yaml @ b'858227705cc80791351b9039746e7c1752df6e09'

- :meth:`~nvmath.linalg.advanced.Matmul.reset_operands` and
  :meth:`~nvmath.linalg.advanced.Matmul.reset_operands_unchecked` now handle
  quantization scales the same way, including before the first
  :meth:`~nvmath.linalg.advanced.Matmul.plan` and after
  :meth:`~nvmath.linalg.advanced.Matmul.release_operands`. Both update only the
  supplied scales, can switch between Python scalars and single-element tensors,
  and reuse existing device buffers when possible.

.. releasenotes/notes/matmul-release-scale-reset-6f9c2e47a81d3b50.yaml @ b'4f5271f3e0980bf60c3bd84db872b1dd9f359dc9'

- Fixed single-GPU advanced matmul not raising ``ValueError``
  when required quantization scales were omitted from ``reset_operands()``
  after ``release_operands()``.

.. releasenotes/notes/matmul-reset-cpu-operand-strides-12e7a5dabf523a52.yaml @ b'7fab68016f9df948269deb7ae1f7e5f127253fb9'

- :meth:`nvmath.linalg.advanced.Matmul.reset_operands` now correctly raises
  :class:`ValueError` when a replacement CPU matrix operand or epilog input
  tensor has different strides from the original. Previously, changing the
  CPU layout after :meth:`nvmath.linalg.advanced.Matmul.release_operands`
  could produce incorrect results.

.. releasenotes/notes/matmul-scalar-scale-stream-ordering-c75eef9223911aa8.yaml @ b'e105a6f7e76581a6cb3c5378a1efb88bf3178aa6'

- Fixed a potential stream-ordering race in :class:`nvmath.linalg.advanced.Matmul`
  when an internal scalar quantization scale buffer was deallocated while still
  in use on another CUDA stream.

.. releasenotes/notes/singleton-batch-stride-offset-7c2e91a4d5b83f60.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Fixed incorrect results in :class:`nvmath.linalg.advanced.Matmul` and
  :class:`nvmath.sparse.Matmul` for operands with a singleton batch axis
  of stride 0 (for example, created with ``expand`` or ``as_strided``)
  alongside a non-singleton batch axis.

.. releasenotes/notes/sparse-matmul-padded-host-operands-1294ff2e2c301e73.yaml @ b'30161fb34d35c80f9869cef88851759ae4a76481'

- Fixed :class:`nvmath.sparse.Matmul` returning incorrect results for
  padded CPU dense operands.

.. releasenotes/notes/sparse-matmul-padded-host-operands-1294ff2e2c301e73.yaml @ b'30161fb34d35c80f9869cef88851759ae4a76481'

- Fixed :meth:`nvmath.sparse.Matmul.reset_operands` rejecting padded
  CPU dense operands that have the same layout as the original ones.

.. releasenotes/notes/spmm-reset-operands-fixes-a2266275b99c4a60.yaml @ b'fc75ae15f162c099581e6ee5a65513fdcab86aac'

- Blocked :meth:`nvmath.sparse.Matmul.reset_operands` from silently accepting
  operand ``a`` on the GPU with a different number of nonzeros than the
  original one, for the cuSPARSE dispatch path.

.. releasenotes/notes/spmm-reset-operands-fixes-a2266275b99c4a60.yaml @ b'fc75ae15f162c099581e6ee5a65513fdcab86aac'

- :meth:`nvmath.sparse.Matmul.reset_operands` can now be called before
  :meth:`nvmath.sparse.Matmul.plan`. It previously failed with an internal
  assertion error.

.. releasenotes/notes/trmm-complex128-single-row-cublas13-3e8a5b7c1d2f9046.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Fixed :func:`nvmath.linalg.matmul` incorrectly rejecting a complex128 triangular
  matrix multiplication (TRMM) with the triangular operand on the right, a single output
  row, and 256 or more columns on every backend. This configuration is only unsupported by
  cuBLAS 12.

.. releasenotes/notes/ust-cloned-output-for-torch-injection-125b94bc8718dbb6.yaml @ b'b96edf4a50604f1af0a324e46e61590b8b4f8783'

- Ownership of the output from torch injected matmuls is fully transferred
  to the client by means of cloning the local buffer (this avoids overwriting
  the input operand in a linear/mm chain). The torch injection cache is made
  thread-local.

.. releasenotes/notes/ust-pos-crd-consistency-d51c002f173283f8.yaml @ b'fc75ae15f162c099581e6ee5a65513fdcab86aac'

- Made :meth:`nvmath.sparse.ust.Tensor.pos` and
  :meth:`nvmath.sparse.ust.Tensor.crd` consistent for levels without such an
  array. They return ``None`` for a UST created by
  :meth:`~nvmath.sparse.ust.Tensor.convert`, as they already did for one
  created by :meth:`~nvmath.sparse.ust.Tensor.from_package`, instead of an
  empty array. The string form of the UST no longer lists these levels.

.. releasenotes/notes/ust-torch-inject-alpha-beta-35ae2785dc362a27.yaml @ b'0e8cf1a752056ed273b4f4dbdcab2439cac5323a'

- For torch injected UST on addmv/addmm/baddbmm, the optional alpha/beta
  parameter is now correctly accounted for (scaling product with alpha,
  scaling bias with beta, or completely ignoring bias when beta is zero).


.. _Release Notes_v1.1.0_Breaking Changes:

Breaking Changes
----------------

.. releasenotes/notes/1554-079a9136f13ba8df.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :meth:`nvmath.linalg.DirectSolver.factorize` now returns a :class:`~nvmath.linalg.FactorizeInfo` object instead of ``None``, enabling asynchronous factorization without forced status synchronization. This is technically a breaking return-type change, though practically non-breaking for most callers: code that ignores the return value is unaffected. It only breaks callers that explicitly assert a ``None`` return value (for example, ``assert solver.factorize() is None``) or enforce ``-> None`` type annotations; to mitigate, ignore the return value or update expectations to :class:`~nvmath.linalg.FactorizeInfo`.


.. _Release Notes_v1.1.0_Breaking Changes in Experimental Python APIs:

Breaking Changes in Experimental Python APIs
--------------------------------------------

.. releasenotes/notes/1565-0f3a9c1d7b2e4f68.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :meth:`nvmath.fft.FFT.create_key_from_metadata` now requires ``package`` as its
  first argument. When updating an existing call, supply ``"numpy"``, ``"cupy"``, or
  ``"torch"`` for the array library of the operand.

  The returned key now follows the ``nvmath.fft.FFTKey`` protocol. If your code
  unpacked the previous three-element tuple, use the whole key as a hashable value
  for comparisons and cache lookups.

.. releasenotes/notes/callbacks-numba-cuda-mlir-1bd60c810ea3ccf2.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Python functions passed to the experimental :meth:`nvmath.sparse.ust.Tensor.set_kernel`
  and to the ``nvmath.sparse`` ``compile_matmul_*`` helpers are now compiled with
  ``numba-cuda-mlir`` only, which requires Python 3.11 or newer. ``numba-cuda`` is no
  longer used, even if it is installed. Functions that call ``numba-cuda``-specific APIs
  (for example ``numba.cuda.atomic`` or ``numba.cuda.np.numpy_support.farray``) must be
  ported to the equivalent ``numba-cuda-mlir`` APIs.

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- When ``arrangement`` of ``Solver`` is given as a single element, the
  omitted trailing elements now default to that element instead of
  ``'col_major'``, which matches the cuSOLVERDx default. Passing
  ``arrangement=('row_major',)`` therefore lays out B and C as row major,
  where it previously laid out B as column major.

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- When ``leading_dimensions`` of ``Solver`` is given as a single element,
  ``ldb`` now defaults to ``lda`` instead of the value deduced from ``size``
  and ``arrangement``, which matches the cuSOLVERDx default.

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The ``job`` property of ``Solver`` now returns a tuple of two values
  instead of a single string, so code reading ``solver.job`` for ``'htev'``
  and ``'heev'`` has to compare against ``job_u`` and ``job_vt``.

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The ``arrangement`` and ``leading_dimensions`` properties of ``Solver`` now
  return three elements instead of two.

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The default leading dimensions deduced for functions that take no B matrix,
  such as ``'geqrf'`` and ``'heev'``, are no longer reported as 0.


.. _Release Notes_v1.1.0_Documentation Changes:

Documentation Changes
---------------------

.. releasenotes/notes/1832-1704e5484090d801.yaml @ b'63ec10b82f1b50ff8ef249ac1fa2755391ac9b9f'

- Added a "PyTorch Lazy Flags" section to the Host APIs overview, and a note in the
  docstring of each affected stateful class on which lazy flags it supports.

.. releasenotes/notes/device-docs-cleanup-f7cf27ae876f1e95.yaml @ b'c242d2aebb89ea16c5da7d838ad7051d3ff887bc'

- The device API documentation was cleaned up. Compiler support and supported
  library versions are now collected in single tables
  (:ref:`device-api-supported-compilers` and :ref:`device-api-supported-libraries`)
  instead of per-library notes.

.. releasenotes/notes/1611-new-allocators-b89e4c372b3e6cb7.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :class:`~nvmath.BaseCUDAMemoryManagerAsync` is now documented as an accepted protocol for
  Stateful API allocators; it was previously accepted, but undocumented.

.. releasenotes/notes/cusolverdx-0-4-d4b00c9c5cc823af.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The cuSOLVERDx device API documentation now lists the ``'modified_lu'``,
  ``'bdsvd'`` and ``'gesvd'`` functions, and marks each function with the
  libmathdx version that introduced it.

.. releasenotes/notes/stream-ordered-allocator-free-3b1f0c9a742d5e86.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Documented the long-standing requirement that custom memory allocators implementing
  :class:`nvmath.BaseCUDAMemoryManager` or :class:`nvmath.BaseCUDAMemoryManagerAsync`
  must free memory in a stream-ordered fashion: the buffer must not be returned to the
  pool or to the OS until the stream it was allocated on has been drained.


.. _Release Notes_v1.1.0_Dependency Changes:

Dependency Changes
------------------

.. releasenotes/notes/cusolvermp-0.10-support-b5bd49aafbdca192.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Added support for cuSOLVERMp up to and including 0.10 (distributed dense direct
  solver).

.. releasenotes/notes/device-docs-cleanup-f7cf27ae876f1e95.yaml @ b'c242d2aebb89ea16c5da7d838ad7051d3ff887bc'

- Using the device APIs with the ``numba-cuda-mlir`` compiler now requires
  ``numba-cuda-mlir >=0.6.1, <1`` (updated from ``numba-cuda-mlir >=0.4.1, <1``).

.. releasenotes/notes/1508-56083e0285a71414.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- ``nvmath-python`` now requires ``cuda-pathfinder >=1.8.4, <2.0``.

.. releasenotes/notes/1558-c8867445f3acc03d.yaml @ b'e963fca7606da9402ba1fb0e638c38bfe547e09c'

- The ``sysctk12-distributed`` and ``sysctk13-distributed`` extras, and the
  ``cu12-distributed`` and ``cu13-distributed`` extras that include them, now accept
  ``nccl4py >=0.3.1, <1.0``.

.. releasenotes/notes/cublasmp-0.11-b7ff6b7b7366c38f.yaml @ b'29218f8aa2d599738c404ebe43c723f0766017e9'

- Added support for cuBLASMp up to and including 0.12 (distributed matrix multiplication).

.. releasenotes/notes/cudss-1-0-d2661ec3ac7cc28e.yaml @ b'bff5f266fd28a0d4421df07f1738aec5eb6893ce'

- Updated to cuDSS 1.0. cuDSS >= 1.0, < 2 is now required.

.. releasenotes/notes/cutensor-2.9-d406e9eacb45e4ba.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- ``nvmath-python`` now requires cuTENSOR >=2.8.0 (previously >=2.5.0) for
  :mod:`nvmath.tensor`, while the new :mod:`nvmath.distributed.tensor` APIs
  require cuTENSOR >=2.9.0.

.. releasenotes/notes/nccl-minimum-6fb254a3e5241375.yaml @ b'29218f8aa2d599738c404ebe43c723f0766017e9'

- All the ``distributed`` extras now require NCCL ``>=2.29.7`` (up from ``>=2.29.2``).

.. releasenotes/notes/numba-cuda-0-30-30c682f9884cc9ef.yaml @ b'116d6698aef44956f8e19807c0afda93672e745c'

- The ``nvmath-python`` package now requires ``numba-cuda >=0.30.0, <1``
  (updated from ``numba-cuda >=0.28.1, <1``).

.. releasenotes/notes/python-310-050bbfabf979dca7.yaml @ b'509a236df99e59ccf2baa5ddaf2d241a649fe72d'

- Removed Python 3.10 support.

.. releasenotes/notes/python-315-b3a2c1d4e5f67890.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Removed pywin32 as a dependency on Windows.

.. releasenotes/notes/python-315-b3a2c1d4e5f67890.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- Cython >=3.3.0 is now required at build time.

.. releasenotes/notes/sysctk-cuda-core-floor-c6990a2e8570196e.yaml @ b'0843fd66adfaa0497237bd9e10bf7abf97ae52ad'

- The ``sysctk12`` and ``sysctk13`` extras now require ``cuda-core[minimal-sysctk12]`` and
  ``cuda-core[minimal-sysctk13]``. cuda-core 1.3.1 and newer declare their cuda-bindings
  minimum only in these extras and check it when ``cuda.core`` is imported, so pip and uv no
  longer install a cuda-core that rejects the installed cuda-bindings.


.. _Release Notes_v1.1.0_Deprecations:

Deprecations
------------

.. releasenotes/notes/device-docs-cleanup-f7cf27ae876f1e95.yaml @ b'c242d2aebb89ea16c5da7d838ad7051d3ff887bc'

- The :attr:`nvmath.device.FFT.extensions` property is deprecated and emits a
  ``DeprecationWarning``. It was never implemented and always raised
  ``NotImplementedError``.

.. releasenotes/notes/numba-cuda-deprecation-e85bb95bc5e41ef8.yaml @ b'c242d2aebb89ea16c5da7d838ad7051d3ff887bc'

- ``numba-cuda`` support in the device APIs and FFT callbacks is deprecated in favor
  of ``numba-cuda-mlir`` (see :ref:`device-api-numba` and :ref:`fft-callback`).

.. releasenotes/notes/blocknoncyclic-deprecated-966a16768f571f44.yaml @ b'b9f0a5febe4579d75378ee0a465aa88f100bf20d'

- Distribution ``nvmath.distributed.distribution.BlockNonCyclic`` is deprecated; use
  :class:`nvmath.distributed.distribution.BlockCyclic` with ``block_sizes=None`` instead.

.. releasenotes/notes/cublasdx-execute-validation-and-partitioner-44afeb9d25982841.yaml @ b'1b0773f941b34380be6d619e36aa591968e43630'

- Calling ``compile_blas_map_idx2crd_partitioner``, ``compile_blas_is_thread_active``,
  ``compile_blas_is_predicated`` and ``compile_blas_is_index_in_bounds`` from
  ``nvmath.device.cublasdx`` without an ``accumulator`` layout is deprecated and emits
  a ``DeprecationWarning``. Without it they keep the previous behavior and compile from
  the suggested register layout of C, which matches only accumulators from
  ``Matmul.suggest_accumulator()``. Pass the layout of the accumulator the device
  function is called on.

.. releasenotes/notes/separate-numba-extras-8545bd8d37e693a9.yaml @ b'931e36a1c54ea0b9538347b0df1a91207f894730'

- The ``numba`` pip extra is deprecated in favor of the new ``numba-cuda`` and
  ``numba-cuda-mlir`` extras, which install a single compiler each. ``numba-cuda-mlir``
  (Python 3.11+) is the recommended compiler. The ``[*-dx]`` extras are unchanged and
  install both compilers.


.. _Release Notes_v1.1.0_Known Issues:

Known Issues
------------

.. releasenotes/notes/1810-cd01835fb3524e7d.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- The ``sysctk*`` pip extras (``sysctk12``, ``sysctk12-simt-core``, ``sysctk12-dx``,
  ``sysctk12-distributed``, and their CUDA 13 counterparts) unintentionally install the
  ``cutensor-cu12`` or ``cutensor-cu13`` wheel. These extras assume that the system CTK
  is installed and that the user provides any CUDA libraries outside the CTK, such as
  cuTENSOR. This will be fixed in nvmath-python 1.2.0, after which these extras will no
  longer install cuTENSOR. To use cuTENSOR-backed APIs (such as :mod:`nvmath.tensor` and
  :mod:`nvmath.distributed.tensor`) with these extras, install cuTENSOR explicitly (for
  example, ``pip install "nvmath-python[sysctk12]" "cutensor-cu12>=2.9.0,<3"``). The
  ``cu*`` extras are not affected.

.. releasenotes/notes/nvfp4-output-scale-saturation-a8c5620bf1d94e73.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- In advanced matrix multiplication (:class:`nvmath.linalg.advanced.Matmul` and
  :func:`nvmath.linalg.advanced.matmul`), the tensor-wide output normalization
  factor ``quantization_scales.d`` defaults to ``1``. At this setting, the largest
  representable NVFP4 output magnitude is ``2688``, the product of the maximum
  FP4 value (``6``) and the maximum E4M3 block scale (``448``). If a block needs
  a scale above ``448``, cuBLAS may cap the scale at ``448`` and clip out-of-range
  values, or return a NaN block scale. The behavior depends on the cuBLAS
  version and backend. See the NVFP4 guidance under Narrow-precision support in
  :class:`nvmath.linalg.advanced.Matmul` for mitigation options.

.. releasenotes/notes/cusparselt-sm90-fp32-hang-1db5bb438f83fb74.yaml @ b'944e86b1d91cda41d62407b44e7f7f6d8e7b1f09'

- Planning a matrix multiplication with a binary structured 2:4 ``float32`` operand hangs on
  devices with compute capability 9.0 (for example, H100) with cuSPARSELt versions before
  0.10.0, because ``cusparseLtMatmulPlanInit`` does not return. To prevent the hang,
  creating a ``Matmul`` object for this configuration raises ``NotImplementedError``. The
  issue can be circumvented by using cuSPARSELt 0.10.0 or newer, which is only available for
  CUDA 13. Other data types and compute capabilities are not affected.

.. releasenotes/notes/fp8-split-k-amax-warning-d2e09c2f1c4c4561.yaml @ b'30b40c70e9792ae45e26c24fe001693267b9be53'

- Some cuBLASLt versions can return an incorrect ``result_amax`` of zero for
  tensor-wide FP8 matrix multiplication with split-K. nvmath-python emits a
  ``RuntimeWarning`` when ``result_amax=True`` and the plan includes split-K
  algorithms, and the suggested workaround is to disable split-K, see
  :class:`~nvmath.linalg.advanced.MatmulPlanPreferences`.

.. releasenotes/notes/singleton-batch-axis-order-mismatch-3a9d5e17b2c84f06.yaml @ b'596476331b4e84d7db2b45be0a6b5d2bbd04de77'

- :class:`nvmath.linalg.advanced.Matmul`, :class:`nvmath.linalg.Matmul`, and
  :class:`nvmath.sparse.Matmul` may raise a ``ValueError`` for operands with a
  singleton batch axis whose stride differs between operands (or is 0), even though the
  batch layout is valid. As a workaround, remove the singleton batch axes from operands.

.. _Release Notes_v1.0.1:

nvmath-python v1.0.1
====================

.. _Release Notes_v1.0.1_Release Summary:

Release Summary
---------------

.. releasenotes/notes/release-summary-1-0-1-d5869179b15c1f51.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

A patch release that moves the CUDA 13 device APIs to libmathdx 0.4.2 and 0.5,
introduces the ``nvmath.tile`` namespace package, and fixes several bugs in the
device APIs. Pipelined cuBLASDx GEMMs must be updated to the new accumulator API;
see Breaking Changes below.


.. _Release Notes_v1.0.1_New Features:

New Features
------------

.. releasenotes/notes/cublasdx-pipeline-accumulator-4b8e1d2a9c6f3e57.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- Added :meth:`nvmath.device.TilePipeline.get_accumulator` and
  :meth:`nvmath.device.Accumulator.finish_accumulation` for pipelined cuBLASDx GEMMs.

.. releasenotes/notes/libmathdx-0-5-7c3e9a1f5b2d8e46.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- Added support for libmathdx 0.4.2 and 0.5 with CUDA 13.

.. releasenotes/notes/nvmath-tile-namespace-06365de659794de7.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- ``nvmath.tile`` is now a namespace package that other distributions, such as
  libmathdx, can install modules into. nvmath-python itself ships no modules there.
  See `MathDx Tile`_.


.. _Release Notes_v1.0.1_Bugs Fixed:

Bugs Fixed
----------

.. releasenotes/notes/1528-layout-stride-abs-32-bit-truncation-3f7c2a5e91b46d08.yaml @ b'394464534787052d9821562fdd2c81196005771b'

- Fixed the handling of very large tensor strides on Windows, which could make a matrix
  multiplication with ``inplace=True`` reject a valid C operand.

.. releasenotes/notes/cufftdx-convolution-performance-host-memory-cda407bfc59c15a1.yaml @ b'796805b8438da228cce4f6915c634f20ad700a2c'

- Reduced the host memory used by the ``cufftdx_convolution_performance.py`` device
  examples (``numba_cuda`` and ``numba_cuda_mlir``) from about 11 GB to about 2 GB. The
  examples now generate the input and compute the reference result on the GPU with CuPy
  instead of with NumPy on the host.

.. releasenotes/notes/cusolverdx-composed-block-dim-cff681da631b4332.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- Fixed :class:`nvmath.device.CholeskySolver`, :class:`nvmath.device.LUSolver`, and
  :class:`nvmath.device.LUPivotSolver` choosing the block dimension, batches per block,
  and leading dimensions of the solve step independently of the factorization step.
  The solve step now reuses the values of the factorization, so the two steps no longer
  disagree when ``block_dim="suggested"`` or ``block_dim`` is not set.

.. releasenotes/notes/device-cc-newer-gpu-fa6c68fda5fd5a85.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- Fixed the device APIs raising ``ValueError: too many values to unpack`` when detecting
  the compute capability of a GPU newer than compute capability 12.1, for example when
  ``sm`` or ``code_type`` is not given, or in :func:`nvmath.device.current_device_lto`
  and :func:`nvmath.device.current_device_sm`. The detected compute capability is now
  capped at 12.1, the highest one the device APIs generate code for.

.. releasenotes/notes/device-import-no-driver-aa38e121af052acc.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- Fixed :mod:`nvmath.device` failing to import on a machine without a CUDA driver when
  ``numba-cuda-mlir`` is installed. The ``numba-cuda-mlir`` integration is now enabled
  only if ``numba_cuda_mlir.cuda`` imports successfully.

.. releasenotes/notes/windows-fixes-009cd57485d99ee8.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- Fixed operations that use the pinned host memory pool failing on Windows with
  ``CUDA_ERROR_INVALID_VALUE``. The pool type is now chosen from the device attributes:
  the OS-managed host pool if supported, otherwise a NUMA host pool, otherwise none.


.. _Release Notes_v1.0.1_Breaking Changes:

Breaking Changes
----------------

.. releasenotes/notes/cublasdx-pipeline-accumulator-4b8e1d2a9c6f3e57.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- Pipelined :class:`nvmath.device.Matmul` (``with_pipeline=True``) must now obtain its
  accumulator with ``tile_pipeline.get_accumulator()`` instead of
  ``MM.suggest_accumulator()``, and must call ``accumulator.finish_accumulation()``
  after the last ``tile_pipeline.execute(accumulator)`` and before reading the results.
  Call ``finish_accumulation()`` with the same threads as ``execute()``, not inside
  ``if accumulator.is_thread_active():``. The tile pipeline must stay alive until the
  epilogue copies are done.


.. _Release Notes_v1.0.1_Dependency Changes:

Dependency Changes
------------------

.. releasenotes/notes/1559-75f30724927f0008.yaml @ b'48c7ea9aa06b75285aadac1537cbb7b0d6ff86a5'

- The ``numba`` extra, and the ``cu12-dx``, ``cu13-dx``, ``sysctk12-dx`` and
  ``sysctk13-dx`` extras that include it, now require ``numpy <2.5``. ``numba-cuda``
  releases up to and including 0.30.4 register an overload for ``numpy.row_stack`` at
  import time, and numpy 2.5 removed that alias, which made ``nvmath.device`` fail to
  import.

.. releasenotes/notes/libmathdx-0-5-7c3e9a1f5b2d8e46.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- The ``cu13-dx`` and ``sysctk13-dx`` extras now require libmathdx >=0.4.2,<0.6
  (previously >=0.3.1,<0.4.0). The ``cu12-dx`` and ``sysctk12-dx`` extras require
  libmathdx >=0.3.1.9,<0.3.2, the last libmathdx release built against CUDA 12.

.. releasenotes/notes/libmathdx-0-5-7c3e9a1f5b2d8e46.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- A system-installed libmathdx (``MATHDX_HOME``) is no longer supported. libmathdx must
  be installed from the ``nvidia-libmathdx-cu12`` or ``nvidia-libmathdx-cu13`` wheel,
  which the ``sysctk12-dx`` and ``sysctk13-dx`` extras now pull in as well.

.. releasenotes/notes/windows-fixes-009cd57485d99ee8.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- The ``mpich`` and ``openmpi`` extras no longer install an MPI implementation on
  Windows.


.. _Release Notes_v1.0.1_Known Issues:

Known Issues
------------

.. releasenotes/notes/cufftdx-suggested-launch-bounds-3530024c1f358256.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- Kernels using :class:`nvmath.device.FFT` should declare launch bounds when they push
  GPU resources to the limit, otherwise they may fail to launch with
  ``CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES``. ``FFT.max_threads_per_block`` is not available
  yet; as a workaround, compute
  ``max_threads_per_block = FFT.block_dim.x * FFT.block_dim.y * FFT.block_dim.z`` and
  pass it as ``@cuda.jit(launch_bounds=(max_threads_per_block, 1))``.

.. releasenotes/notes/numba-cuda-mlir-ctk-13-5-8c848e82b055a3a4.yaml @ b'ecf1dafcfb9eeadab539ffd740c9a40c0bf7faef'

- ``numba-cuda-mlir`` older than 0.5.2 generates code for compute capability 10.0 and
  newer that NVVM from CUDA 13.5 rejects. Use ``numba-cuda-mlir`` 0.5.2 or newer with
  CUDA 13.5.


.. _Release Notes_v1.0.0:

nvmath-python v1.0.0
====================

.. _Release Notes_v1.0.0_Release Summary:

Release Summary
---------------

.. releasenotes/notes/release-summary-9bd5c94185de0d8e.yaml @ b'5cd42ebca9be67582dae73cc59315e35ef9344da'

The first nvmath-python GA release, with key new features including the
single-GPU and distributed dense generic direct solver, performance
improvements to the sparse generic matrix multiplication API, support for
``numba-cuda-mlir`` for device APIs, support for NVFP4 in distributed
matrix multiplication, support for explicit batching in generic matrix
multiplication, and more. As always, we look forward to your feedback
and suggestions as we continue to improve the library to meet your needs.


.. _Release Notes_v1.0.0_New Features:

New Features
------------

.. releasenotes/notes/1168-e0fed5d27ac44d8c.yaml @ b'6545db3303f73f99d5fce8081e8954e3cc4dabca'

- Added :mod:`nvmath.bindings.cusolverMp` bindings for cuSOLVERMp 0.7.2 through 0.8.0.

.. releasenotes/notes/1228-ab37e279efe97beb.yaml @ b'6545db3303f73f99d5fce8081e8954e3cc4dabca'

- Reduced stream parsing overhead in :func:`nvmath.sparse.advanced.direct_solver`.

.. releasenotes/notes/1262-519ff5d553524f41.yaml @ b'6545db3303f73f99d5fce8081e8954e3cc4dabca'

- Added :mod:`nvmath.bindings.cusolverSp` bindings for the deprecated cuSolverSp library.

.. releasenotes/notes/1263-aed81edfa3dea7c4.yaml @ b'6545db3303f73f99d5fce8081e8954e3cc4dabca'

- Added :mod:`nvmath.bindings.cusparse` coverage for deprecated cuSPARSE APIs.

.. releasenotes/notes/1267-ed5c690a3dd2fef3.yaml @ b'c62a7a3e5f4526348d6c612a6f0f4779cc8b6cbc'

- Added :mod:`nvmath.bindings.cutensor` support for cuTENSOR 2.6.0.

.. releasenotes/notes/1282-61cb631bb23a36aa.yaml @ b'62d9926c77cce59539e7d28205a41651a9d6380e'

- Added :py:meth:`nvmath.linalg.generic.Matmul.reset_operands_unchecked`, a
  performance-optimized variant of :py:meth:`~nvmath.linalg.generic.Matmul.reset_operands`
  that skips operand validation and logging.

.. releasenotes/notes/1296-3c5d9f0a1b2e4d76.yaml @ b'c0ea90821f5355b91133d0909bdee8f6f4377819'

- Added distributed generic direct solver API including
  :class:`nvmath.distributed.linalg.DirectSolver` and
  :func:`nvmath.distributed.linalg.direct_solver`.

.. releasenotes/notes/1301-e8b93547df07b938.yaml @ b'000bdaeece7eb7bb8ece66e9ce817ece2eb30582'

- Added generic direct solver API including :class:`nvmath.linalg.DirectSolver` and
  :func:`nvmath.linalg.direct_solver`.

.. releasenotes/notes/1303-7da89a9fbd471102.yaml @ b'6545db3303f73f99d5fce8081e8954e3cc4dabca'

- Added new :attr:`nvmath.tensor.ContractionOptions.result_layout` option to control the
  layout of contraction output.

.. releasenotes/notes/1313-d574eb338642e6fa.yaml @ b'd66d21f12e2ea005a85fc46eaf2b1502b3068e24'

- Added experimental free-threaded support on bindings

.. releasenotes/notes/1332-60345572f5c91efd.yaml @ b'c868d023d75434652c2a895d39c6001c496dccc1'

- Improved thread-safety for :mod:`nvmath.linalg`. A :class:`Matmul` instance should now
  only be used by its creating thread.

.. releasenotes/notes/1436-cafa0875747c6d2d.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Calling ``release_operand(s)`` more than once is now safe across all stateful APIs; extra
  calls are a no-op and log an info-level message.

.. releasenotes/notes/1453-3b9f0c1d2e4a5b6c.yaml @ b'8d37db7c866a564f2739b247ee7411d659760fc2'

- Added :meth:`nvmath.fft.FFT.create_key_from_metadata`, the metadata-based counterpart to
  :meth:`nvmath.fft.FFT.create_key`. It builds an FFT key from operand metadata (``shape``,
  ``dtype``, and optional ``strides``) together with a ``memory_space``, instead of
  requiring a fully allocated operand. This is useful, for example, to estimate the
  workspace size before an operand exists. The ``execution`` space is optional and defaults
  to ``memory_space``.

.. releasenotes/notes/878-a73dec356163b6f5.yaml @ b'2a2d23101dfe4730782b9fd5c199212cdef5baaf'

- Added support for explicit batching to generic matmul.

.. releasenotes/notes/cudss-v0.8-c7b55e64a26bc97b.yaml @ b'5cd42ebca9be67582dae73cc59315e35ef9344da'

- The sparse advanced direct solver has been updated to use cuDSS ``v0.8.0``,
  and hence benefits from the performance improvements and bug fixes in this
  version.

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- The device APIs now support the MLIR-based ``numba-cuda-mlir`` compiler in
  addition to ``numba-cuda``. The ``FFT``, ``Matmul``, and ``Solver``
  objects are compiler-agnostic; the compiler is selected by the
  ``cuda.jit`` decorator used for the kernel. The ``nvmath.device.random``
  APIs and the advanced ``Matmul`` APIs (opaque tensors, accumulators, and
  pipelines) remain available only with ``numba-cuda``.

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Added the ``float32x4``, ``float64x4``, and ``uint32x4`` vector types
  (and the corresponding ``*_type`` numba types) to ``nvmath.device``.

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- The cuBLASDx ``DevicePipeline`` now accepts any input
  arrays supporting DLPack or the CUDA Array Interface.

.. releasenotes/notes/distributed-mm-drelu-epilogues-8cbb0c0c8d446b2f.yaml @ b'9372a30e4cee40cb5bd0b16f6fce49793d5e1452'

- Support DRELU and DRELU_BGRAD epilogues in distributed matrix multiplication.

.. releasenotes/notes/distributed-mm-nccl-symmetric-memory-9613cef845effd8f.yaml @ b'959a110f1987d1522100fa724eddfe75e016f1c7'

- Distributed matrix multiplication now registers operand B with NCCL symmetric memory
  whenever possible, which improves Allgather+GEMM performance.

.. releasenotes/notes/distributed-mm-nvfp4-9e9c44564b2064a8.yaml @ b'd44361e5cb5363cbb474d2ca214bf34ad5d1b64a'

- Support for NVFP4 in the distributed matrix multiplication API.

.. releasenotes/notes/nvpl-blas-26.5-fab56956b45ffcfc.yaml @ b'9b1657eb91063c611d06d674aeeeff1999e171fc'

- Update :mod:`nvmath.bindings.nvpl.blas` to NVPL 26.5.

.. releasenotes/notes/ust-cpu-memspace-2d42883dedb36948.yaml @ b'73f627437a65cccc57ea7c20599005925e293c03'

- The :class:`nvmath.sparse.Matmul` and :func:`nvmath.sparse.matmul` APIs now
  support UST operands in the CPU memory space for library dispatch as well as
  code generation.

.. releasenotes/notes/ust-emitter-v2-171c398b2c7f023f.yaml @ b'5cd42ebca9be67582dae73cc59315e35ef9344da'

- Improved performance of the generic sparse matrix multiplication (SpMM) APIs
  (:class:`nvmath.sparse.Matmul` and :func:`nvmath.sparse.matmul`) for the code
  generation path with universal sparse tensor operands due to new kernel
  emitter capabilities.


.. _Release Notes_v1.0.0_Bugs Fixed:

Bugs Fixed
----------

.. releasenotes/notes/1177-fdb1b59d88005972.yaml @ b'2a2d23101dfe4730782b9fd5c199212cdef5baaf'

- Silence deprecation warnings from cupy about :class:`cupy.cuda.ExternalStream`.

.. releasenotes/notes/1240-20d192256167651d.yaml @ b'2a2d23101dfe4730782b9fd5c199212cdef5baaf'

- Fixed a cuSPARSE handle leak which occurred when :meth:`nvmath.sparse.generic.Matmul.plan`
  was called multiple times on the same instance.

.. releasenotes/notes/1245-8e26f8ae23b3cf4c.yaml @ b'd9859cd47a1ca419e7b6439866590cae5540e8e5'

- Fixed :mod:`nvmath.bindings.nvpl` compatibility with MKL 2026.0.0.

.. releasenotes/notes/1259-a81c687578866ffe.yaml @ b'2a2d23101dfe4730782b9fd5c199212cdef5baaf'

- Fixed an incorrectly sized host memory allocation in
  :class:`nvmath.distributed.linalg.advanced.Matmul`.

.. releasenotes/notes/1270-2c0b406591eaaab1.yaml @ b'2a2d23101dfe4730782b9fd5c199212cdef5baaf'

- Fixed an incorrect ``AttributeError`` when reusing a
  :class:`nvmath.linalg.advanced.Matmul` with block scaling and tensor quantization scales;
  calling release_operands() → reset_operands() now completes without error.

.. releasenotes/notes/1325-4b2e1c8a7f9d6051.yaml @ b'af3cc6b40986e39ba2de03ff0ea3f026b5d5539f'

- Fixed :py:func:`nvmath.linalg.advanced.helpers.matmul.to_block_scale`
  to validate the full scale-tensor shape against the operand's logical
  block-scaling shape. Previously, only the trailing two dimensions
  were compared, so scale tensors with permuted batch dimensions could
  be silently accepted.

.. releasenotes/notes/1342-74adefa86d1a79a4.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Fixed logging state leaking from one example test to another

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Fixed a crash in ``get_current_device_cc()`` caused by unpacking the
  3-field ``ComputeCapability``.

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- ``FFT`` now raises a descriptive error instead of a
  cryptic ``KeyError`` when an incomplete ``real_fft_options`` dict is
  provided.

.. releasenotes/notes/remove-deprecated-device-apis-2d6d63ac6983acd0.yaml @ b'189f8f78c24fb03acf2fbe18a405a074bf0f699a'

- Exported :py:func:`nvmath.device.compile_blas_execute`, which was
  missing from the public API.

.. releasenotes/notes/remove-deprecated-device-apis-2d6d63ac6983acd0.yaml @ b'189f8f78c24fb03acf2fbe18a405a074bf0f699a'

- Fixed :py:func:`nvmath.device.compile_blas_execute` to convert its
  ``code_type`` argument with ``parse_code_type``, matching the behavior
  of the other device APIs.

.. releasenotes/notes/ust-cpu-memspace-2d42883dedb36948.yaml @ b'73f627437a65cccc57ea7c20599005925e293c03'

- Added the ``stream`` argument to the :class:`nvmath.sparse.ust.Tensor` methods
  that were missing one.


.. _Release Notes_v1.0.0_Breaking Changes:

Breaking Changes
----------------

.. releasenotes/notes/1323-6a65fe42d6ae92ca.yaml @ b'6545db3303f73f99d5fce8081e8954e3cc4dabca'

- Changed :attr:`nvmath.bindings.cufftMp.XtSubFormat.FORMAT_FORMAT_UNDEFINED` to
  :attr:`nvmath.bindings.cufftMp.XtSubFormat.FORMAT_UNDEFINED`.

.. releasenotes/notes/1405-8548c314c47df3d5.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Deprecated function ``get_mxfp8_scale_offset`` was removed. Use
  :func:`~nvmath.linalg.advanced.helpers.matmul.get_block_scale_offset` instead.

.. releasenotes/notes/1434-9c2f7a1b8e4d6035.yaml @ b'e91ca56bc6e4e366661c3623c9f9c012c2eed5de'

- ``reset_operand(s)`` now requires at least one operand to be provided across
  all stateful APIs; otherwise it raises a ``ValueError``.

.. releasenotes/notes/cudss-v0.8-c7b55e64a26bc97b.yaml @ b'5cd42ebca9be67582dae73cc59315e35ef9344da'

- The common algorithm type (``nvmath.sparse.advanced.DirectSolverAlgType``)
  for the sparse advanced direct solver has been removed in favor of new
  algorithm types specific to each phase such as
  :class:`nvmath.sparse.advanced.DirectSolverFactorizationAlg`. This is a
  result of the changes in cuDSS ``v0.8.0``.

.. releasenotes/notes/dist-fft-reshape-rename-5b6004953558f033.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Distributed FFT API: renamed reshape option to redistribute.

.. releasenotes/notes/distributed-mm-inplace-default-703086a6636bcaef.yaml @ b'75d23c0ef50b8b8db5d2a2ef1a749dcf01ac66c3'

- Distributed matrix multiplication API is now inplace by default when C is provided (result
  is stored in C).

.. releasenotes/notes/remove-deprecated-device-apis-2d6d63ac6983acd0.yaml @ b'189f8f78c24fb03acf2fbe18a405a074bf0f699a'

- Removed the deprecated cuBLASDx API surface from
  :mod:`nvmath.device.cublasdx`:

  * the ``matmul()`` factory function (construct the ``Matmul`` class
    directly instead)
  * the ``Matmul`` methods ``definition()`` and ``create()``
  * the ``Matmul`` properties ``value_type``, ``input_type``,
    ``output_type``, ``shared_memory_size``, ``files`` and ``codes``
  * direct ``Matmul(...)`` invocation, replaced by ``Matmul.execute(...)``

.. releasenotes/notes/remove-deprecated-device-apis-2d6d63ac6983acd0.yaml @ b'189f8f78c24fb03acf2fbe18a405a074bf0f699a'

- Removed the deprecated cuFFTDx API surface from
  :mod:`nvmath.device.cufftdx`:

  * the ``fft()`` factory function (construct the ``FFT`` class directly
    instead)
  * the ``FFT`` methods ``definition()`` and ``create()``
  * the ``FFT`` properties ``requires_workspace`` and ``workspace_size``,
    together with the associated workspace support
  * the ``files`` property
  * direct ``FFT(...)`` invocation, replaced by ``FFT.execute(...)``

.. releasenotes/notes/remove-deprecated-device-apis-2d6d63ac6983acd0.yaml @ b'189f8f78c24fb03acf2fbe18a405a074bf0f699a'

- Removed the deprecated ``make`` property from the numba vector-type
  wrappers in :mod:`nvmath.device.types`. Use numba types directly.

.. releasenotes/notes/renamed-redistribute-api-15b2d38d3bf0d1a7.yaml @ b'dc0e982febbac34775fa9ef59874a3e1554d4d53'

- Distributed reshape has moved to ``nvmath.distributed.distribution.Redistribute`` and the
  API has been generalized to accept any Distribution type as input and output distribution.
  Note that the specific distributions that are supported depends on the capabilities of the
  underlying library (currently cuFFTMp).

.. releasenotes/notes/sparse-mm-cusparse-unsupported-6e046831c03c4515.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Support for ``complex32`` operands in sparse matrix multiplication
  (:func:`nvmath.sparse.generic.matmul`) has been removed. Passing ``complex32`` operands
  now raises a ``TypeError``.

.. releasenotes/notes/spmm-semiring-epilog-55dd8cfc98347299.yaml @ b'5cd42ebca9be67582dae73cc59315e35ef9344da'

- The ``semiring`` and ``epilog`` parameters to the generic sparse matrix
  multiplication (SpMM) plan (:meth:`nvmath.sparse.Matmul.plan`) have been
  removed. In addition, prolog cannot be specified for the ``c`` operand.
  We plan to introduce comprehensive support for these in the near future.


.. _Release Notes_v1.0.0_Documentation Changes:

Documentation Changes
---------------------

.. releasenotes/notes/1330-7b3e1c8a2f4d9e65.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Distributed APIs are now described as distributed host APIs.

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- The device API documentation was refreshed.

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- The device API examples were restructured to mirror the CUDALibrarySamples
  layout, and ``numba-cuda-mlir`` variants of the examples were added.

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- New cuSOLVERDx examples were added, matching the cuSOLVERDx 0.3 CUDA samples.

.. releasenotes/notes/initial-bootstrap-79b06486f05a8ead.yaml @ b'8564eec2c141460b3f175e0bc455f6f83cacc8ee'

- Adopted reno as the release notes manager.


.. _Release Notes_v1.0.0_Dependency Changes:

Dependency Changes
------------------

.. releasenotes/notes/device_apis-fd5f47ecb3c1c6cc.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- The ``numba`` extra now installs ``numba-cuda-mlir`` in addition to ``numba-cuda``.

.. releasenotes/notes/support-cuda-core-v1.0-e593ca888287f25a.yaml @ b'bd88ce8582306192ca0f8cfec8aecbc85e9f4f13'

- The ``nvmath-python`` package now requires ``cuda-core >=0.5, <2``
  (updated from ``cuda-core >=0.4.2, <1``).


.. _Release Notes_v1.0.0_Known Issues:

Known Issues
------------

.. releasenotes/notes/doc-known-issue-win-torch-mkl-clash-fa8b822de464c828.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- On Windows, if both ``torch`` and ``nvmath-python[cpu]`` are installed,
  there may be two ``libiomp5md.dll`` files present in the environment:

  * one shipped with ``torch``, and
  * one coming from transitive dependency: ``nvmath-python[cpu] -> mkl -> intel_openmp``.

  By default, OMP will terminate the program with an error when attempting to load both
  copies. As a workaround, users can:

  * set ``KMP_DUPLICATE_LIB_OK=TRUE`` environment variable to silence the error, or
  * remove one of the ``libiomp5md.dll`` copies, for instance, by uninstalling
    ``intel_openmp`` package (e.g. ``pip uninstall intel-openmp``).

.. releasenotes/notes/sparse-mm-cusparse-unsupported-6e046831c03c4515.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Sparse matrix multiplication (:func:`nvmath.sparse.generic.matmul`) using the CSC format
  with ``float16`` or ``bfloat16`` operands is not supported on newer CUDA Toolkit versions
  and raises ``cuSPARSEError NOT_SUPPORTED``.

.. releasenotes/notes/torch-distributed-issue-7f4ed875c2d6437c.yaml @ b'5cd42ebca9be67582dae73cc59315e35ef9344da'

- Using the :class:`nvmath.distributed.distributions.Box` distribution with
  :class:`nvmath.distributed.fft.FFT` and
  :class:`nvmath.distributed.distributions.Redistribute` APIs may result in
  a spurious validation error. The workaround is to use an equivalent
  :class:`nvmath.distributed.distributions.Slab` distribution.


.. _Release Notes_v1.0.0_Security Issues:

Security Issues
---------------

.. releasenotes/notes/1129-46c0a46645027e87.yaml @ b'f2f7dde968048e2a341d41e05133b24483033438'

- Added :meth:`~nvmath.linalg.advanced.Algorithm.from_numpy` and
  :meth:`~nvmath.linalg.advanced.Algorithm.as_numpy` so that Matmul plans may be saved
  without pickle.


nvmath-python v0.9.0
====================

Beta9 release.

* New universal sparse tensor (UST) and generic sparse matrix multiplication API
  (:mod:`nvmath.sparse.ust`, :class:`nvmath.sparse.Matmul`).
* Support for NVFP4 in the advanced matrix multiplication API, along with new helpers
  in :mod:`nvmath.linalg.advanced.helpers.matmul`:
  :func:`~nvmath.linalg.advanced.helpers.matmul.quantize_to_fp4`,
  :func:`~nvmath.linalg.advanced.helpers.matmul.unpack_fp4`,
  :class:`~nvmath.linalg.advanced.helpers.matmul.BlockScalingFormat`,
  :func:`~nvmath.linalg.advanced.helpers.matmul.to_block_scale`,
  :func:`~nvmath.linalg.advanced.helpers.matmul.get_block_scale_offset`, and
  :func:`~nvmath.linalg.advanced.helpers.matmul.expand_block_scale`.
* Distributed matrix multiplication API:

  * Support for FP8 and MXFP8 datatypes.
  * Support for epilogs.
  * Support for inplace operation.
* New ``release_operand(s)`` methods on :class:`nvmath.fft.FFT`,
  :class:`nvmath.linalg.advanced.Matmul`, :class:`nvmath.linalg.Matmul`,
  :class:`nvmath.tensor.BinaryContraction`, :class:`nvmath.tensor.TernaryContraction`,
  :class:`nvmath.sparse.advanced.DirectSolver`,
  :class:`nvmath.distributed.fft.FFT`,
  :class:`nvmath.distributed.linalg.advanced.Matmul`, and
  :class:`nvmath.distributed.reshape.Reshape` for releasing operand memory
  while preserving the plan.
* New :class:`nvmath.distributed.ProcessGroup` abstraction
  (:class:`nvmath.distributed.MPIProcessGroup`,
  :class:`nvmath.distributed.TorchProcessGroup`) for distributed APIs, allowing for
  initialization of ``nvmath.distributed`` with either ``mpi4py`` or ``torch.distributed``
  (thus making ``mpi4py`` optional). :func:`nvmath.distributed.initialize` still directly
  accepts an ``mpi4py`` communicator for convenience.
* Added a new pip extra (numba) which installs the appropriate numba toolchain for
  callback APIs without installing device API dependencies.
* New cuSOLVERDx device API in :mod:`nvmath.device`: high-level adapter classes
  and the lower-level :class:`nvmath.device.Solver` class that mimics
  the C++ cuSOLVERDx API. The available operations depend on the installed
  libmathdx version, see the
  :ref:`supported functions table <device-api-cusolver-supported-functions>`
  for the full list, version notes, and adapter mapping.
* Bindings updated to support libmathdx 0.3.2, which extends cuSOLVERDx functionality,
  and brings improvements to cuBLASDx and cuFFTDx.
* New experimental ``reset_operand(s)_unchecked`` methods on
  :class:`nvmath.linalg.advanced.Matmul`, :class:`nvmath.tensor.BinaryContraction`,
  :class:`nvmath.tensor.TernaryContraction`, and
  :class:`nvmath.distributed.fft.FFT` to minimize overhead in repeated calls,
  analogous to :meth:`nvmath.fft.FFT.reset_operand_unchecked` which was added in
  v0.8.0.
* New :func:`nvmath.fft.estimate_workspace_size` free function for estimating FFT
  workspace size.
* Added bindings for new APIs introduced in CTK version 13.2.0
* Added support for more compute types in the tensor contraction API and
  improved property getters for :class:`nvmath.tensor.ContractionPlanPreference`.
* Optimized internal ``release`` and ``reset_operand(s)`` code paths for FFT and tensor
  contraction by retaining inner tensor references, reducing per-call overhead.
* New preference classes :class:`nvmath.sparse.advanced.DirectSolverPlanPreferences`,
  :class:`nvmath.sparse.advanced.DirectSolverFactorizationPreferences`, and
  :class:`nvmath.sparse.advanced.DirectSolverSolutionPreferences` for configuring plan,
  factorization, and solution phases in a stateless direct sparse solver API call.
* Added Python 3.14 support.

Bugs Fixed
----------

* Fixed in-place C2R FFT repeated execution silently producing wrong results due
  to the input buffer being overwritten.
* Fixed some incorrectly named enums in cuFFT bindings.
* ``pivot_eps_algorithm``, ``pivot_eps``, ``hybrid_device_memory_limit``, and
  ``hybrid_execute_mode`` properties were returning the wrong values.
* cuFFT status codes from CUDA 13 were missing.
* ``FFT.create_key()`` and ``FFT.get_key()`` had mismatched outputs.
* ``apply_mxfp8_scale()`` could overflow.
* ``BinaryContraction`` outputs were not fully-owned by user and were overwritten by
  subsequent calls to ``BinaryContraction.contract()``.
* cuDSS ``DirectSolver`` rejected valid F-order matrices with shape ``(..., m, 1)`` because
  stride validation didn't account for the dummy last dimension
  (`#53 <https://github.com/NVIDIA/nvmath-python/issues/53>`_).
* Fixed LTOIR ABI correctness for device APIs where argument names and return types
  did not match the libmathdx functions.
* Fixed a missing synchronization for host-to-device torch tensor copy.
* Fixed missing fields in the cuBLASDx Numba matmul cache key, which could lead to
  stale cached results.
* Improved error handling for unsupported cuDSS ``FactorizationInfo`` and ``PlanInfo``
  attributes, which now raise ``RuntimeError`` instead of silently returning wrong
  values.
* Fixed ``reset_operands_unchecked`` semantics for FFT to match the checked version,
  behaving correctly when called after releasing operands.

Breaking Changes
----------------

* Removed the dx extra. Users should continue to use the cu12-dx or cu13-dx extra for
  installing device API dependencies.
* ``cuda-core >=0.4.2`` is now required.
* ``libmathdx >=0.3.1`` is now required.
* ``numba-cuda >=0.28.1`` is now required.
* ``cuTensor >=2.5.0`` is now required.
* ``cuBLASMp >=0.8.1`` is now required, which no longer uses NVSHMEM. This means that
  the NVSHMEM backend is no longer required for the distributed matrix multiplication API.
* The ``operand`` parameter to :class:`nvmath.fft.FFT` and
  :class:`nvmath.distributed.fft.FFT` is now positional-only.
* The following cusolverDn bindings getter functions now return their value directly:
  :func:`nvmath.bindings.cusolverDn.get_math_mode`,
  :func:`nvmath.bindings.cusolverDn.get_emulation_strategy`,
  :func:`nvmath.bindings.cusolverDn.get_fixed_point_emulation_mantissa_control`,
  :func:`nvmath.bindings.cusolverDn.get_fixed_point_emulation_max_mantissa_bit_count`,
  :func:`nvmath.bindings.cusolverDn.get_fixed_point_emulation_mantissa_bit_offset`,
  :func:`nvmath.bindings.cusolverDn.get_emulation_special_values_support`.
* ``reset_operand(s)`` no longer accepts ``None`` to release operands across all
  stateful APIs. The new ``release_operand(s)`` methods should be used instead.
* All parameters to ``reset_operands()`` are now keyword-only for
  tensor contraction, advanced matmul, generic matmul, distributed
  matmul, and cuDSS direct solver.
* :func:`nvmath.distributed.initialize` no longer accepts ``None`` for process group
  / communicator. It requires a concrete :class:`nvmath.distributed.ProcessGroup`
  instance or mpi4py communicator.

Known Issues
------------

* cuFFT in CUDA Toolkit 12.8, 12.9 may fail to compile LTO-IR callbacks
  on Blackwell devices (compute capability 12.0). As a workaround, the
  ``compute_capability`` argument in :func:`nvmath.fft.compile_prolog` and
  :func:`nvmath.fft.compile_epilog` can be set to ``'50'``.


nvmath-python v0.8.0
====================

Beta8 release.

* New pipeline and supporting features for device matrix multiplication APIs
  that enable applications such as floating-point emulation.
* Support for inplace operation in the advanced Matmul host APIs.
* Support for implicit batching in the generic Matmul host APIs.
* Windows support for the tensor contraction APIs.
* A new experimental :meth:`nvmath.fft.FFT.reset_operand_unchecked` API
  to reduce redundant checking and minimize overhead.
* Added bindings for new APIs introduced in CTK version 13.1.
* cuBLASMp bindings updated to 0.7

Bugs Fixed
----------

* The tensor contraction API always blocked in Beta7, even if asynchronous
  execution (the default) was requested. This has been fixed.
* Fixed the outdated references in the documentation that state the CuPy
  will be installed as part of nvmath-python extras. This was no longer true
  from Beta7 onwards.
* The internal references to the tensor contraction and direct solver operands
  held in those objects relied on garbage collection to be released. This
  has been fixed, so that the references are now released when the context
  manager exits or when the object is explicitly freed.
* A performance issue has been fixed for certain tensor contractions that
  involve small contraction extents along with large batch extents.


Breaking Changes
----------------

* The ``transpose`` option has been removed from the generic matrix
  multiplication qualifiers (:class:`nvmath.linalg.GeneralMatrixQualifier`,
  :class:`nvmath.linalg.DiagonalMatrixQualifier`,
  :class:`nvmath.linalg.SquareMatrixQualifier`,
  :class:`nvmath.linalg.HermitianMatrixQualifier`,
  :class:`nvmath.linalg.SymmetricMatrixQualifier`,
  :class:`nvmath.linalg.TriangularMatrixQualifier`). The transpose
  operation that the array library provides (``a.T``) should be
  used instead.

Known Issues
------------

* The use of Python logging set to the debug level (``logging.DEBUG``) may result
  in a ``TypeError`` when
  `compiling Numba kernels <https://github.com/NVIDIA/numba-cuda/issues/454>`_.

nvmath-python v0.7.0
====================

Beta7 release.

* This release supports CUDA 12 and CUDA 13. Support for CUDA 11 has been dropped.
* New binary and ternary tensor contraction host APIs on GPU.
* New generic host Matmul APIs that support dense and structured matrices (such as
  triangular and diagonal) on GPU and CPU.
* New distributed Matmul APIs to run on multi-node/multi-GPU systems.
* Support for 64-bit integer indexing for the sparse direct solver.
* The FFT and Matmul device APIs are now implicitly linked in kernels and the
  ``link=`` argument to :func:`numba.cuda.jit` is no longer needed.
* The device APIs now use custom types that lower to NumPy (host) or Numba (device)
  types. As a result of this, :attr:`nvmath.device.FFT.value_type` and
  ``nvmath.device.Matmul.value_type`` return NumPy types.

Bugs Fixed
----------

* `nvmath-python/#47 <https://github.com/NVIDIA/nvmath-python/issues/47>`_
  Fixed a "key error" bug that prevented use of complex-to-real double precision
  distributed FFT.
* `cuda-python/#852 <https://github.com/NVIDIA/cuda-python/issues/852>`_
  An internal symbol table used when loading symbols from libraries was made
  thread-safe.

Breaking Changes
----------------

* :func:`nvmath.distributed.initialize` now requires the ``backends`` argument, which
  was introduced to support more than one communication backend (NVSHMEM, NCCL, ...).
* The ``code_type`` argument was replaced by the ``sm`` argument in
  :class:`nvmath.device.FFT` and :class:`nvmath.device.Matmul`.

Deprecations
------------

* The ``nvmath.device.fft`` and ``nvmath.device.matmul`` utility functions
  are deprecated. Use :class:`nvmath.device.FFT` and :class:`nvmath.device.Matmul` instead.
* The Slab distribution has moved to :mod:`nvmath.distributed.distribution` and
  :attr:`nvmath.distributed.fft.Slab` will be removed in the future. Use
  :class:`nvmath.distributed.distribution.Slab` instead.

nvmath-python v0.6.0
====================

Beta6 release.

* This will be the last release to support CUDA 11.
* Added support for distributed R2C/C2R FFTs, along with support for non-uniform partition
  sizes across PEs.
* The ``distribution`` option for distributed FFTs is now a required keyword-only argument.
* To enable making CuPy an optional dependency, an internal ``NDBuffer`` datastructure
  was introduced that facilitates copying tensors across memory spaces and layouts. Users
  may notice a one-time latency for each unique layout since the copy kernel is JIT compiled
  and cached.
* Replaced internal logic with
  `cuda-pathfinder <https://github.com/NVIDIA/cuda-python/tree/main/cuda_pathfinder>`_ for
  locating libraries and components.

Bugs Fixed
----------

* The :meth:`nvmath.linalg.advanced.Matmul.autotune` method in the advanced Matmul APIs may
  not have selected the best kernel, since the L2-cache wasn't cleared.
* The return status of an internal call to a CUDA API  wasn't checked, resulting
  in a misleading error regarding memory limit.
* Fixed a use-after-free issue with the batched direct sparse solver.
* Fixed a deadlock that may occur in certain circumstances during distributed FFT.
* Added appropriate constraints for cuda-bindings based on the CTK version.
* Fixed missing logging messages when a Python logger was not created with ``force=True``.


Known Issues
------------

* The minimum supported versions for CuPy and PyTorch are out-of-date and will be increased
  in the next release.
* An internal symbol table used when loading symbols from libraries needs to be made
  thread-safe. This will be done in the next release.

nvmath-python v0.5.0
====================

Beta5 release.

* New single-GPU and hybrid CPU-GPU sparse direct solver APIs supporting SciPy, CuPy,
  and PyTorch.

Known Issues
------------

* Python overhead for matmul host-APIs has increased since v0.3.0 by 21 microseconds on
  average. We are investigating.

* CUDA 12.8.0, 12.8.1 and 12.9.0 have been known to miscompile cuBLASDx in some
  rare slow-path cases (see
  `cuBLASDx <https://docs.nvidia.com/cuda/cublasdx/0.4.0/index.html>`_ for more
  details).

nvmath-python v0.4.0
====================

Beta4 release.

* New distributed FFT APIs to run on multi-node/multi-GPU systems.
* New device matrix multiplication tensor API to enable advanced techniques such as
  cooperative copy and floating-point emulation using integer tensor cores.
* Transition from CuPy to `cuda-python (cuda.core)
  <https://nvidia.github.io/cuda-python/cuda-core/latest/>`_ for core CUDA constructs.

Bugs Fixed
----------

* FFT prolog or epilog fails to compile on ``SM >= 100``.

Known Issues
------------

* Python overhead for matmul host-APIs has increased since v0.3.0 by 21 microseconds on
  average. We are investigating.

nvmath-python v0.3.0
====================

Beta3 release.

* FP8 and MXFP8 support for the advanced matrix multiplication API.
* Notebook to illustrate use of FP8 and MXFP8 in the advanced matrix multiplication API.
* Added bindings for new APIs introduced in CTK version 12.8.

Bugs Fixed
----------

* The advanced matrix multiplication API may return an incorrect result when a bias vector
  is used along with 1-D A and C operands.

API Changes
-----------

* The ``last_axis_size`` option in :class:`nvmath.fft.FFTOptions` is removed in favor of
  ``last_axis_parity`` to better reflect its semantics.

nvmath-python v0.2.1
====================

Beta2 update 1 with improved diagnostics, testing enhancements, and bug fixes.

* New tests for batched epilogs and autotuning with epilogs for the advanced matrix
  multiplication APIs.
* Added more hypothesis-based tests for host APIs.
* Improved algorithm for detecting overlapping memory operands for certain sliced tensors,
  thereby supporting such layouts for FFTs.
* Added bindings for new APIs introduced in CTK versions 12.5 and 12.6.
* Further coding style fixes toward meeting PEP8 recommendations.
* Clarified batched semantics for matrix multiplication epilogs in the documentation.
* Code snippets in API docstrings are now tested.

Bugs Fixed
----------

* C2R FFT may fail with "illegal memory access" on sliced tensors.
* Improved diagnostics to detect incompatible combinations of scale and compute types for
  matrix multiplication, that previously may have resulted in incorrect results.
* Matrix multiplication provided incorrect results when operand A is a vector (number of
  dimensions=1).

API Changes
-----------

* The ``last_axis_size`` option in :class:`nvmath.fft.FFTOptions` is now deprecated in favor
  of ``last_axis_parity`` to better reflect its semantics.

.. note::

   Deprecated APIs will be removed in the next release.

nvmath-python v0.2.0
====================

Beta2 release.

* CPU execution space support for FFT libraries that conform to FFTW3 API (for example MKL,
  NVPL).
* Support for prolog and epilog callback for FFT, written in Python.
* New device APIs for random number generation.
* Notebooks to illustrate use of advanced matrix multiplication APIs.
* Introduced hypothesis-based tests for host APIs.
* Reduced Python overhead in ``execute`` methods.

Bugs Fixed
----------

* Matrix multiplication may fail with "illegal memory access" for K=1 with DRELU and DGELU
  epilogs.

Packaging
---------

* Added support for NumPy 2.
* Removed Python 3.9 support.
* Patching changes and pynvjitlink version.

Known issues
------------

* When ``compute_type`` argument of :class:`nvmath.linalg.advanced.Matmul` is set to
  ``COMPUTE_16F``, an incompatible default for ``scale_type`` is chosen, resulting in
  incorrect results for CTKs older than 12.6 and an error for CTK 12.6 and newer. As a
  workaround we recommend setting both ``compute_type`` and ``scale_type`` in a compatible
  manner according to `supported data types table
  <https://docs.nvidia.com/cuda/cublas/#cublasltmatmul>`_.

nvmath-python v0.1.0
====================

Initial beta release, with single-GPU support only.

* FFT APIs based on cuFFT.
* Specialized matrix multiplication APIs based on cuBLASLt.
* Device APIs for FFT and matrix multiplication based on the MathDx libraries.

The required and optional dependencies are summarized in the :ref:`cheatsheet <cheatsheet>`.

*Limitations:*

* Many matrix multiplication epilogs require CTK 11.5+, and a few require CTK 11.8+.
  Refer to `cuBLAS Release Notes
  <https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/index.html
  #title-cublas-library>`_
  for more details.

Disclaimer
==========

nvmath-python is in a Beta state. Beta products may not be fully functional, may contain
errors or design flaws, and may be changed at any time without notice. We appreciate your
feedback to improve and iterate on our Beta products.
