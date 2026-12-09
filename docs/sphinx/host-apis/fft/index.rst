**********************
Fast Fourier Transform
**********************

.. _fft-overview:

Overview
========

The Fast Fourier Transform (FFT) module :mod:`nvmath.fft` in nvmath-python leverages the
NVIDIA cuFFT library and provides a powerful suite of APIs that can be directly called from
the host to efficiently perform discrete Fourier Transformations. Both stateless
function-form APIs and stateful class-form APIs are provided to support a spectrum of
N-dimensional FFT operations. These include forward and inverse complex-to-complex (C2C)
transformations, as well as complex-to-real (C2R) and real-to-complex (R2C) transforms:

- N-dimensional forward C2C FFT transform by :func:`nvmath.fft.fft`.
- N-dimensional inverse C2C FFT transform by :func:`nvmath.fft.ifft`.
- N-dimensional forward R2C FFT transform by :func:`nvmath.fft.rfft`.
- N-dimensional inverse C2R FFT transform by :func:`nvmath.fft.irfft`.
- All types of N-dimensional FFT by stateful :class:`nvmath.fft.FFT`.

Furthermore, the :class:`nvmath.fft.FFT` class includes utility APIs designed to help users
cache FFT plans, facilitating the efficient execution of repeated calculations across
various computational tasks (see :meth:`~nvmath.fft.FFT.create_key`).

The FFT transforms performed on GPU can be fused with other operations using :ref:`FFT
callbacks <fft-callback>`. This enables users to write custom functions in Python for pre or
post-processing, while leveraging Just-In-Time (JIT) and Link-Time Optimization (LTO).

Users can also choose :ref:`CPU execution <fft-gpu-cpu-execution>` to utilize all available
computational resources.

.. note::

    The API :func:`~nvmath.fft.fft` and related function-form APIs perform **N-D FFT**
    operations, similar to :func:`numpy.fft.fftn`. There are no special 1-D
    (:func:`numpy.fft.fft`) or 2-D FFT (:func:`numpy.fft.fft2`) APIs. This not only reduces
    the API surface, but also avoids the potential for incorrect use because the number of
    batch dimensions is :math:`N - 1` for :func:`numpy.fft.fft` and :math:`N - 2` for
    :func:`numpy.fft.fft2`, where :math:`N` is the operand dimension.


.. _fft-callback:

FFT Callbacks
=============

User-defined functions can be `compiled to the LTO-IR format
<https://docs.nvidia.com/cuda/cufft/index.html#lto-load-and-store-callback-routines>`_ and
provided as epilog or prolog to the FFT operation, allowing for Link-Time Optimization and
fusing. This can be used to implement DFT-based convolutions or scale the FFT output, for
example.

The FFT module comes with convenient helper functions :func:`nvmath.fft.compile_prolog` and
:func:`nvmath.fft.compile_epilog` that compile functions written in Python to LTO-IR format.
The compiler is selected with the ``compiler`` option (``'numba-cuda'`` or
``'numba-cuda-mlir'``). By default, ``numba-cuda`` is used if it is installed, otherwise
``numba-cuda-mlir``. The compiled callbacks can be passed to functional or
stateful FFT APIs as :class:`~nvmath.fft.DeviceCallable`.
Alternatively, users can compile the callbacks to LTO-IR format with a compiler of their
choice and pass them as :class:`~nvmath.fft.DeviceCallable` to the FFT call.

.. note::

   ``numba-cuda`` is deprecated in favor of ``numba-cuda-mlir`` (see
   :ref:`device-api-numba`). The callback APIs are stable and keep using ``numba-cuda``
   by default when it is installed, but we encourage compiling callbacks with
   ``numba-cuda-mlir`` by passing ``compiler='numba-cuda-mlir'``.

Examples illustrating use of prolog and epilog functions can be found in the `FFT examples
directory <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft>`_.


Setting-up
----------

The fastest way to start using cuFFT LTO with nvmath is to install it with device API
dependencies. Pip users should run the following command:

.. code-block:: bash

   pip install nvmath-python[cu12-dx]


Required dependencies
---------------------

For those who need to collect the required dependencies manually:

- LTO callbacks are supported starting with cuFFT 11.3, shipped with
  `CUDA Toolkit <https://developer.nvidia.com/cuda-downloads>`_ 12.6 Update 2.
- The target device must have compute capability 7.0 (7.5 for CTK 13) or higher.
- Using cuFFT LTO callbacks requires nvJitLink from the same CUDA toolkit or newer, within
  the same major CUDA release. For example, if cuFFT comes from CUDA Toolkit 13.X, then
  nvJitLink must come from CUDA Toolkit 13.Y, such that ``Y >= X``.
- Compiling the callbacks with the :func:`nvmath.fft.compile_prolog` and
  :func:`nvmath.fft.compile_epilog` helpers requires numba-cuda (0.30.0 or newer, not
  supported on Python 3.15) or numba-cuda-mlir (0.4.1 or newer, Python 3.11+).

For further details, refer to the `cuFFT LTO documentation
<https://docs.nvidia.com/cuda/cufft/index.html#lto-load-and-store-callback-routines>`_.


.. _fft-gpu-cpu-execution:

Execution space
===============

FFT transforms can be executed either on NVIDIA GPU or CPU. By default, the execution space
is selected based on the memory space of the operand passed to the FFT call, but it can be
explicitly controlled with :class:`~nvmath.fft.ExecutionCUDA` and
:class:`~nvmath.fft.ExecutionCPU` passed as the ``execution`` option to the call (for
example :class:`~nvmath.fft.FFT` or :func:`~nvmath.fft.fft`).


Required dependencies
---------------------

With ARM CPUs, such as NVIDIA Grace, nvmath-python can utilize `NVPL (Nvidia Performance
Libraries) <https://developer.nvidia.com/nvpl>`_ FFT to run the transform. On x86_64
architecture, the `MKL library <https://pypi.org/project/mkl/>`_ can be used.

For pip users, the fastest way to get the required dependencies is to use ``'cu12'`` /
``'cu13'`` and ``'cpu'`` extras:

.. code-block:: bash

   # for CPU-only dependencies
   pip install nvmath-python[cpu]

   # for CUDA-only dependencies (assuming CUDA 12)
   pip install nvmath-python[cu12]

   # for CUDA 12 and CPU dependencies
   pip install nvmath-python[cu12,cpu]


Custom CPU library
^^^^^^^^^^^^^^^^^^

Other libraries that conform to FFTW3 API and ship single and double precision symbols in
the single ``so`` file can be used to back the CPU FFT execution. Users who would like to
use different library for CPU FFT, or point to a custom installation of NVPL or MKL library,
can do so by including the library path in ``LD_LIBRARY_PATH`` and specifying the library
name with ``NVMATH_FFT_CPU_LIBRARY``. For example:


.. code-block:: bash

   # nvpl
   export LD_LIBRARY_PATH=/path/to/nvpl/:$LD_LIBRARY_PATH
   export NVMATH_FFT_CPU_LIBRARY=libnvpl_fftw.so.0

   # mkl
   export LD_LIBRARY_PATH=/path/to/mkl/:$LD_LIBRARY_PATH
   export NVMATH_FFT_CPU_LIBRARY=libmkl_rt.so.2


.. _fft-api-reference:

Host API Reference
==================

.. module:: nvmath.fft


FFT support (:mod:`nvmath.fft`)
-------------------------------

.. autosummary::
   :toctree: generated/

   fft
   ifft
   rfft
   irfft
   FFT
   FFTKey
   estimate_workspace_size
   compile_prolog
   compile_epilog
   UnsupportedLayoutError

.. autosummary::
   :toctree: generated/
   :template: dataclass

   FFTOptions
   FFTDirection
   ExecutionCUDA
   ExecutionCPU
   DeviceCallable
