.. _nvmath installation:

Installation
***************

nvmath-python, like most modern Python packages, provides pre-built binaries (wheels and
conda packages) to the end users. The full source code is hosted in the
`NVIDIA/nvmath-python <https://github.com/NVIDIA/nvmath-python>`_ repository.

In terms of CUDA Toolkit (CTK) choices, nvmath-python is designed and implemented to allow
building and running against 1. ``pip``-wheel, 2. ``conda``, or 3. system installation of
CTK. Having a full CTK installation at either build- or run-time is not necessary; only a
small subset, as explained below, is enough.

Host, distributed host, and device APIs (see :ref:`nvmath overview`) have different run-time
dependencies and requirements. Even among host APIs the needed underlying libraries are
different (for example, :func:`~nvmath.fft.fft` on GPUs only needs cuFFT and not cuBLAS).
Libraries are loaded only when needed. Therefore, nvmath-python is designed to have most
of its dependencies *optional*, but provides convenient installation commands for users
to quickly spin up a working Python environment.

The :ref:`cheatsheet <cheatsheet>` below captures nvmath-python's required and optional
build-time and run-time dependencies. Using the installation commands from the sections
below should support most of your needs.


.. _install from pypi:

Install from PyPI
-----------------

The pre-built wheels can be ``pip``-installed from the public PyPI. There are several
optional dependencies expressible in the standard "extras" bracket notation. The following
assumes that **CTK components are also installed via pip** (so no extra step from users is
needed; the dependencies are pulled via extras).

.. important::
    Using at least one of the ``pip`` extras described below is required for all ``pip``
    installs to ensure that nvmath-python's dependencies are correctly constrained by
    ``pip``.

    ``pip install nvmath-python`` (no extras) is a bare installation (very lightweight) for
    system admins or expert users. This requires that the user manage all dependencies.

.. list-table::
   :widths: 25 50
   :header-rows: 1

   * - Command
     - Description
   * - ``pip install nvmath-python[cu12]``
     - Install nvmath-python along with all CUDA 12 optional
       dependencies (wheels for cuBLAS/cuFFT/...) to support
       nvmath host APIs.
   * - ``pip install nvmath-python[cu12, numba]``
     - Install nvmath-python along with all CUDA 12 optional
       dependencies (wheels for cuBLAS/cuFFT/...) to support
       nvmath host & callback APIs using numba as the compiler toolchain.

       **Note**: The numba extra installs both the ``numba-cuda`` and the
       ``numba-cuda-mlir`` compilers, or only ``numba-cuda-mlir`` with Python 3.15
       [12]_. See :ref:`device-api-supported-compilers`.
   * - ``pip install nvmath-python[cu12-dx]``
     - Install nvmath-python along with all CUDA 12 optional
       dependencies (wheels for cuBLAS/cuFFT/..., Numba, ...) to support
       nvmath host & device APIs [8]_.

       **Note**: The installed numba toolchain includes both the ``numba-cuda`` and the
       ``numba-cuda-mlir`` compilers, or only ``numba-cuda-mlir`` with Python 3.15
       [12]_. See :ref:`device-api-supported-compilers`.
   * - ``pip install nvmath-python[cpu]``
     - Install nvmath-python along with all CPU optional dependencies
       (wheels for NVPL or MKL) to support optimized CPU FFT APIs.

       **Note**:

       1. NVPL supports only ARM architecture, while MKL or another FFTW3 [9]_
          compatible library may be substituted for x86 architecture.
       2. The environment variable ``NVMATH_FFT_CPU_LIBRARY`` may be used to
          provide the path to an alternate shared object which implements the
          FFTW3 (non-guru) API. Ensure ``LD_LIBRARY_PATH`` includes this
          library if it is not already in the PATH.
       3. The environment variable ``NVMATH_BLAS_CPU_LIBRARY`` may be used to
          provide the path to an alternate shared object which implements the
          BLAS ABI. ``LD_LIBRARY_PATH`` should be set properly to
          include this library if it is not already in the PATH.

   * - ``pip install nvmath-python[cu12-distributed]``
     - Install nvmath-python along with all multi-GPU multi-node (MGMN) optional
       dependencies (wheels for NVSHMEM, NCCL, cuBLASMp, cuFFTMp, ...) to support
       distributed host APIs.

       **Note**: Users must provide mpi4py (and MPI implementation) or ``torch.distributed``
       to initialize ``nvmath.distributed``.

   * - ``pip install nvmath-python[cu13-dx,cutedsl] 'nvidia-cuda-nvrtc<13.5'``
     - Install nvmath-python along with all CUDA 13 optional dependencies and CuTe DSL
       (``nvidia-cutlass-dsl``) to use the device APIs from CuTe DSL kernels (see
       :ref:`device-api-cutedsl`).

       **Note**: CuTe DSL support is experimental. As of December 2026, CuTe DSL supports
       only Python 3.11-3.14. That limitation and others are inherited by the ``cutedsl``
       extra. See the :ref:`CuTe DSL restrictions <device-api-cutedsl-restrictions>`.

   * - ``pip install nvmath-python[cu12-dx] 'cuda-toolkit[nvcc,nvrtc]==12.8.*' --extra-index-url https://download.pytorch.org/whl/cu128 torch``
     - Install nvmath-python along with all CUDA 12 optional dependencies to support
       nvmath.device APIs and a PyTorch built with CTK 12.8.

       **Note**: PyTorch has strict pinnings for some CUDA components, and builds of PyTorch
       lag behind the latest CUDA component releases. We must therefore explicitly require
       that the nvcc and nvrtc components installed for device extensions match; otherwise,
       pip will create a mismatched environment with CTK components from different releases.
       Verbose installation commands such as the one here are necessary because of
       limitations of the current wheel format and Python package index. Please see the
       PyTorch installation instructions for releases built with other CTK versions.

The options below are for adventurous users who want to manage most of the dependencies
themselves. The ``sysctk*`` extras assume that the **system CTK is installed** and that the
user provides any libraries outside the CTK needed by the APIs they use, such as cuTENSOR
and cuDSS. Only libraries that nvmath-python itself relies on, rather than ones that back
a specific API, are installed as wheels: libmathdx (``-dx`` extras; a system installation
is not supported) and NCCL (``-distributed`` extras).

.. note::

   In this release, the ``sysctk*`` extras also unintentionally install the
   ``cutensor-cu12`` or ``cutensor-cu13`` wheel. This will be fixed in nvmath-python
   1.2.0, after which these extras will no longer install cuTENSOR. To use
   cuTENSOR-backed APIs (such as :mod:`nvmath.tensor` and
   :mod:`nvmath.distributed.tensor`) with these extras, install cuTENSOR explicitly.

.. list-table::
   :widths: 25 50
   :header-rows: 1

   * - Command
     - Description
   * - ``pip install nvmath-python[sysctk12]``
     - Install nvmath-python for CUDA 12 to support
       nvmath host APIs.

       **Note**: Set ``LD_LIBRARY_PATH`` to include the CUDA libraries.

   * - ``pip install nvmath-python[sysctk12-dx]``
     - Install nvmath-python for CUDA 12 to support
       nvmath host & device APIs.

       **Note**:

       1. Set ``LD_LIBRARY_PATH`` to include the CUDA libraries.
       2. To use :mod:`nvmath.device` APIs, set ``CUDA_HOME`` (or ``CUDA_PATH``)
          to point to the system CTK.
       3. libmathdx is installed from the ``nvidia-libmathdx-cu12`` wheel;
          a system-installed libmathdx is not supported.
       4. The installed numba toolchain includes both the ``numba-cuda`` and the
          ``numba-cuda-mlir`` compilers, or only ``numba-cuda-mlir`` with Python 3.15
          [12]_. See :ref:`device-api-supported-compilers`.

   * - ``pip install nvmath-python[sysctk12-distributed]``
     - Install nvmath-python and nccl4py with no other MGMN optional dependencies to support
       distributed host APIs.

       **Note**: Users must provide mpi4py (and MPI implementation) or ``torch.distributed``
       to initialize ``nvmath.distributed``, and provide the required cuMp libraries and
       dependencies (NVSHMEM, cuFFTMp, ...).

.. hint::
    To install extras for CUDA 13, use ``13`` in the extra names instead of ``12``.

.. note::
    The ``nvmath.tile`` modules are provided by libmathdx, not by nvmath-python. See
    `MathDx Tile`_.

Install from conda
------------------

Conda packages can be installed from the `conda-forge <https://conda-forge.org>`_ channel.

.. list-table::
   :widths: 25 50
   :header-rows: 1

   * - Command
     - Description
   * - ``conda install -c conda-forge nvmath-python cuda-version=12``
     - Install nvmath-python along with all CUDA 12 optional
       dependencies (packages for cuBLAS/cuFFT/...) to support
       nvmath host APIs.
   * - ``conda install -c conda-forge nvmath-python-dx
       cuda-version=12``
     - Install nvmath-python along with all CUDA 12 optional
       dependencies (packages for cuBLAS/cuFFT/..., Numba, ...) to support
       nvmath host & device APIs.

       **Note**:

       1. ``nvmath-python-dx`` is a metapackage for ease of installing
          ``nvmath-python`` and other dependencies.
   * - ``conda install -c conda-forge nvmath-python-cpu``
     - Install nvmath-python along with all CPU optional dependencies
       (NVPL or other) to support optimized CPU FFT APIs.

       **Note**:

       1. ``nvmath-python-cpu`` is a meta-package for ease of installing
          ``nvmath-python`` and other dependencies.
       2. NVPL is for ARM architecture only. MKL or another FFTW3 [9]_ compatible
          library may be substituted for x86 architecture.
       3. The environment variable ``NVMATH_FFT_CPU_LIBRARY`` may be used to
          provide the path to an alternate shared object which implements the
          FFTW3 (non-guru) API. ``LD_LIBRARY_PATH`` should be set properly to
          include this library if it is not already in the PATH.
       4. The environment variable ``NVMATH_BLAS_CPU_LIBRARY`` may be used to
          provide the path to an alternate shared object which implements the
          BLAS ABI. ``LD_LIBRARY_PATH`` should be set properly to
          include this library if it is not already in the PATH.

   * - ``conda install -c conda-forge nvmath-python-distributed``
     - Install nvmath-python along with all MGMN optional dependencies (packages for
       NVSHMEM, cuFFTMp, ...) to support distributed host APIs.

       **Note**: mpi4py is an optional way to initialize ``nvmath.distributed``. conda-forge
       provides mpi4py and MPI packages, as well as a pass-through MPI package variant that
       may be used in order to use a system-installed MPI instead of the
       conda-forge-provided MPI implementations.

**Notes**:

- For expert users, ``conda install -c conda-forge nvmath-python=*=core*`` would be a bare
  minimal installation (very lightweight). This allows fully explicit control of all
  dependencies.
- If you installed ``conda`` from `miniforge <https://github.com/conda-forge/miniforge>`_,
  most likely the conda-forge channel is already set as the default, then the ``-c
  conda-forge`` part in the above instruction can be omitted.


Build from Source
-----------------

Once you clone the repository and go into the root directory, you can build the project from
source. There are several ways to build it since we need some CUDA headers at build time.

.. list-table::
   :widths: 25 50
   :header-rows: 1

   * - Command
     - Description
   * - ``pip install -v .``
     - Set up a build isolation (as per `PEP 517 <https://peps.python.org/pep-0517/>`_),
       install CUDA wheels and other build-time dependencies to the
       build environment, build the project, and install it to the
       current user environment together with the run-time
       dependencies.

       **Note**: in this case we get CUDA headers by installing pip wheels to the isolated
       build environment.
   * - ``CUDA_PATH=/path/to/your/cuda/installation pip install --no-build-isolation -v .``
     - Skip creating a build isolation (it would use CUDA headers from
       ``$CUDA_PATH/include`` instead), build the project, and install it to the current
       user environment together with the run-time dependencies. Use:

       - conda: After installing CUDA 12 conda packages, set the environment variable
         ``CUDA_PATH``

         * linux-64: ``CUDA_PATH=$CONDA_PREFIX/targets/x86_64-linux/``
         * linux-aarch64: ``CUDA_PATH=$CONDA_PREFIX/targets/sbsa-linux/``
         * win-64: ``CUDA_PATH=$CONDA_PREFIX\Library``

       - system CTK: Just set ``CUDA_PATH`` to the system CTK location.

**Notes**:

- If you add the "extras" notation after the dot ``.`` (for example ``.[cpu]``,
  ``.[cu12-dx]``, ...), it has the same meaning as explained in the :ref:`previous section
  <install from pypi>`.
- If you don't want the run-time dependencies to be automatically handled, add ``--no-deps``
  after the ``pip install`` command above; in this case, however, it's your responsibility
  to make sure that all the run-time requirements are met.
- By replacing ``install`` by ``wheel``, a wheel can be built targeting the current OS and
  CPython version.
- If you want inplace/editable install, add the ``-e`` flag to the command above (before the
  dot ``.``). This is suitable for local development with a system-installed CTK. However,
  our wheels rely on *non-editable builds* so that the RPATH hack can kick in. DO NOT pass
  the ``-e`` flag when building wheels!
- All optional run-time dependencies as listed below need to be manually installed.


.. _cheatsheet:

Support Matrix
--------------

Below we provide a summary of requirements to support all nvmath-python functionalities. A
dependency is *required* unless stated otherwise.

.. list-table::
   :widths: 25 25 25 25 25 25
   :header-rows: 1

   * -
     - When Building
     - When Running - host APIs
     - When Running - device APIs
     - When Running - host API callbacks
     - When Running - distributed host APIs
   * - CPU architecture & OS
     - linux-64, linux-aarch64, win-64
     - linux-64, linux-aarch64, win-64
     - linux-64, linux-aarch64, win-64
     - linux-64, linux-aarch64, win-64
     - linux-64, linux-aarch64
   * - GPU hardware
     -
     - | All hardware supported by the underlying CUDA Toolkit [5]_
       |
       | *Optional*: needed if the execution space is GPU.
     - Compute Capability 7.0+ (Volta and above)
     - Compute Capability 7.0+ (Volta and above)
     - `Data Center GPU <https://developer.nvidia.com/cuda-gpus>`_
       with Compute Capability 7.0+ (Volta and above).
       GPU connectivity: :cufftmp_hw:`requirements`
   * - CUDA driver [2]_
     -
     - | 525.60.13+ (Linux) / 527.41+ (Windows) with CUDA >=12.0
       |
       | 580+ with CUDA >=13.0
       |
       | *Optional*: needed if the execution space is GPU or for loading any CUDA library.
     - 525.60.13+ (Linux) with CUDA >=12.0
     - 525.60.13+ (Linux) with CUDA >=12.0
     - 525.60.13+ (Linux) with CUDA >=12.0
   * - Python
     - 3.11-3.15
     - 3.11-3.15
     - 3.11-3.15 [12]_
     - 3.11-3.15 [12]_
     - 3.11-3.15
   * - pip
     - 22.3.1+
     -
     -
     -
     -
   * - setuptools
     - >=77.0.3
     -
     -
     -
     -
   * - wheel
     - >=0.34.0
     -
     -
     -
     -
   * - Cython
     - >=3.3.0
     -
     -
     -
     -
   * - CUDA
     - | CUDA >=13.1
       | (only need headers from NVCC & CUDART [6]_)
     - | CUDA >=12.0
       |
       | *Optional*: depending on the math operations in use
     - | CUDA >=12.0,!=12.4.*,!=12.5.0 [7]_
       | (NVRTC, NVVM, CCCL [8]_, CUDART)
       | nvJitLink >=12.3 [11]_
     - CUDA >=12.0
     - CUDA >=12.9 (for 12.x); CUDA >=13.0.2 (for 13.x)
   * - cuda-pathfinder
     -
     - >=1.8.4,<2.0
     - >=1.8.4,<2.0
     - >=1.8.4,<2.0
     - >=1.8.4,<2.0
   * - cuda-core
     -
     - >=0.5.0
     - >=0.5.0
     - >=0.5.0
     - >=0.5.0
   * - NumPy
     -
     - >=1.25
     - >=1.25
     - >=1.25
     - >=1.25
   * - | CuPy
       | (see `CuPy installation guide <https://docs.cupy.dev/en/stable/install.html>`_)
     -
     - >=12.1 [4]_
     -
     - >=12.1 [4]_
     - >=12.1 [4]_
   * - | PyTorch
       | (see `PyTorch installation guide <https://pytorch.org/get-started/locally/>`_)
     -
     - >=1.12 (optional) [10]_
     -
     - >=1.12 (optional)
     - >=1.12 (optional)
   * - libmathdx (cuBLASDx, cuFFTDx, ...)
     -
     -
     - | >=0.3.1.9,<0.3.2 with CUDA 12
       | >=0.4.2,<0.6 with CUDA 13
       |
       | Must be installed from the ``nvidia-libmathdx-cu12`` /
         ``nvidia-libmathdx-cu13`` wheels (pulled in by the ``[*-dx]`` extras);
         system-installed libmathdx is not supported.
     -
     -
   * - numba-cuda
     -
     -
     - >=0.30.0,<1 [12]_
     - >=0.30.0,<1 [12]_
     -
   * - numba-cuda-mlir
     -
     -
     - >=0.6.1
     - >=0.6.1
     -
   * - CuTe DSL (``nvidia-cutlass-dsl``)
     -
     -
     - | >=4.9.0.dev1,<5 (optional), CUDA 13 only
       | See the :ref:`CuTe DSL restrictions <device-api-cutedsl-restrictions>`
     -
     -
   * - Math Kernel Library (MKL)
     -
     - >=2024 (optional)
     -
     -
     -
   * - NVIDIA Performance Libraries (NVPL)
     -
     - 24.7 (optional)
     -
     -
     -
   * - MGMN Math Libraries
     -
     -
     -
     -
     - | cuFFTMp >=11.4.0
       | cuBLASMp >=0.8.1,<0.13
       | cuSOLVERMp >=0.8.0,<0.11
       | cuTENSORMp, shipped in cuTENSOR >=2.9.0 [13]_


Troubleshooting
---------------

For ``pip``-users, there are known limitations (many of which are nicely captured in the
`pypackaging community project <https://pypackaging-native.github.io>`_) in Python packaging
tools. For a complex library such as nvmath-python that interacts with many native
libraries, there are user-visible caveats.

1. Be sure that there are no packages with both ``-cu12`` (for CUDA 12) and ``-cu13`` (for
   CUDA 13) suffixes coexisting in your Python environment. For example, this is a corrupted
   environment:

   .. code-block:: bash

      $ pip list
      Package            Version
      ------------------ ---------
      nvidia-cublas-cu12 12.5.2.13
      nvidia-cublas      13.0.2.14
      pip                24.0
      setuptools         70.0.0
      wheel              0.43.0

   Sometimes such conflicts could come from a dependency of the libraries that you use, so
   pay extra attention to what's installed.
2. ``pip`` does not attempt to check if the installed packages can actually be run against
   the installed GPU driver (CUDA GPU driver cannot be installed by ``pip``), so make sure
   your GPU driver is new enough to support the installed ``-cuXX`` packages [2]_. The
   driver version can be checked by executing ``nvidia-smi`` and inspecting the ``Driver
   Version`` field on the output table.
3. CuPy installed from ``pip`` currently (as of v13.3.0) only supports conda and system CTK,
   and not ``pip``-installed CUDA wheels. nvmath-python can help CuPy use the CUDA libraries
   installed to ``site-packages`` (where wheels are installed to) if ``nvmath`` is imported.
   From beta 2 (v0.2.0) onwards the libraries are "soft-loaded" (no error is raised if a
   library is not installed) when ``import nvmath`` happens. This behavior may change in a
   future release.
4. PyTorch installed from ``pip`` pins some CUDA wheels packages to version v12.6 (or v12.8
   depending on the installation method). However, nvmath-python does not pin CUDA wheels
   packages, so they will float up the latest version. This can cause a mismatch between
   compiler components when using the ``dx`` extra. In this case, it's recommended to
   manually constrain ``cuda-cccl``, ``cuda-nvcc``, ``cuda-nvrtc``, and ``cuda-runtime``
   packages to match the variant of PyTorch installed.

In general, mixing-and-matching CTK packages from ``pip``, ``conda``, and the system is
possible but can be very fragile, so it's important to understand what you're doing. The
nvmath-python internals are designed to work with everything installed either via ``pip``,
``conda``, or local system (system CTK, including `tarball extractions
<https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html
#tarball-and-zip-archive-deliverables>`_, are the fallback solution in the detection logic),
but mix-n-match makes the detection logic impossible to get right.

To help you perform an integrity check, the rule of thumb is that every single package
should only come from one place (either ``pip``, or ``conda``, or local system). For
example, if both ``nvidia-cufft-cu12`` (which is from ``pip``) and ``libcufft`` (from
``conda``) appear in the output of ``conda list``, something is almost certainly wrong.
Below is the package name mapping between ``pip`` and ``conda``, with ``XX=12``
denoting CUDA's major version:

.. list-table::
   :widths: 50 50 50
   :header-rows: 1

   * - pip (``cuda-toolkit==12``)
     - pip (``cuda-toolkit>=13``)
     - conda (``cuda-version>=12``)
   * - ``nvidia-cuda-nvcc-cuXX``
     - ``nvidia-cuda-nvcc``
     - ``cuda-nvcc``
   * - ``nvidia-cuda-nvrtc-cuXX``
     - ``nvidia-cuda-nvrtc``
     - ``cuda-nvrtc``
   * - ``nvidia-cuda-runtime-cuXX``
     - ``nvidia-cuda-runtime``
     - ``cuda-cudart-dev``
   * - ``nvidia-cuda-cccl-cuXX``
     - ``nvidia-cuda-cccl``
     - ``cuda-cccl``
   * - ``nvidia-cublas-cuXX``
     - ``nvidia-cublas``
     - ``libcublas``
   * - ``nvidia-cusolver-cuXX``
     - ``nvidia-cusolver``
     - ``libcusolver``
   * - ``nvidia-cusparse-cuXX``
     - ``nvidia-cusparse``
     - ``libcusparse``
   * - ``nvidia-cufft-cuXX``
     - ``nvidia-cufft``
     - ``libcufft``
   * - ``nvidia-curand-cuXX``
     - ``nvidia-curand``
     - ``libcurand``

Note that system packages (by design) do not show up in the output of ``conda list`` or
``pip list``. Linux users should check the installation list from your distro package
manager (``apt``, ``yum``, ``dnf``, ...). See also the `Linux Package Manager Installation
Guide <https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html
#package-manager-installation>`_ for additional information.

For more information with regard to the new CUDA 12+ package layout on conda-forge, see the
`CUDA recipe README <https://github.com/conda-forge/cuda-feedstock/tree/main/recipe>`_.

Tests
-----

This section explains how to run nvmath-python's tests. Host and Device API terminology
is explained in the :ref:`nvmath overview`.

Assuming you are in the root of the project, you can install test dependencies with

.. code-block:: bash

  pip install --group tests-cu12

Replace ``cu12`` with ``cu13`` for CUDA 13.

Device API tests, located under ``tests/example_tests/device_tests`` and
``tests/nvmath_tests/device``, additionally require:

.. code-block:: bash

  pip install --group tests-dx

See ``pyproject.toml`` for all available dependency groups.

**Example tests** run the examples in the repository:

.. code-block:: bash

  pytest tests/example_tests

**Correctness tests** cover nvmath-python's functionality:

.. code-block:: bash

  pytest tests/nvmath_tests

Or to test a single module, e.g. ``nvmath.fft``:

.. code-block:: bash

  pytest tests/nvmath_tests/fft

**Performance tests** are available for select libraries:

.. code-block:: bash

  pytest -v -s -k "perf" tests/nvmath_tests


Test Configuration
==================

nvmath-python is tested in the following environments:

.. list-table::
   :widths: 50 50

   * - CUDA
     - 12.0, 12.9, 13.3
   * - Driver
     - R525, R575, R580
   * - GPU model
     - H100, B200, RTX 4090, CG1 (Grace-Hopper)
   * - Python
     - 3.11, 3.12, 3.13, 3.14, 3.15
   * - CPU architecture
     - x86_64, aarch64
   * - Operating system
     - Ubuntu 22.04, Ubuntu 20.04, RHEL 9, Windows 11



.. rubric:: Footnotes

.. [2] nvmath-python relies on `CUDA minor version compatibility
    <https://docs.nvidia.com/deploy/cuda-compatibility
    /minor-version-compatibility.html>`_.
.. [4] CuPy is an optional run-time dependency. It is not included in
    the extras/meta-packages, and must be installed separately if desired.
.. [5] For example, Blackwell GPUs are supported starting CUDA 12.8, so they would not work
    with libraries from CUDA 12.6 or below (There is no CUDA 12.7).
.. [6] While we need some CUDA headers at build time, there is no limitation in the CUDA
    version seen at build time.
.. [7] These versions are not supported due to a known compiler bug; the ``[dx]`` extras
    already takes care of this.
.. [8] If CCCL is installed via ``pip`` manually it needs to be constrained with
    ``"nvidia-cuda-cccl-cu12>=12.4.127"`` due to a packaging issue; the ``[dx]`` extras
    already takes care of this.
.. [9] The library must ship FFTW3 symbols for single and double precision transforms in a
    single ``so`` file.
.. [10] To use ``matmul`` with FP8 or MXFP8 you need PyTorch version built with CUDA 12.8
    (``>=2.7.0`` or nightly version)
.. [11] nvJitLink before 12.3 is no longer supported by our bindings. You may replace
    an nvJitLink of an older CTK with a newer nvJitLink of the same major version.
.. [12] ``numba-cuda`` support is deprecated in favor of ``numba-cuda-mlir`` (see
    :ref:`device-api-numba`). With Python 3.15, ``numba-cuda-mlir`` is the only
    supported compiler, since ``numba-cuda`` is not available for Python 3.15.
.. [13] cuTENSORMp, which backs the distributed tensor contraction and redistribution
    APIs, ships inside the ``cutensor-cu12`` / ``cutensor-cu13`` wheels; the
    ``[cu*-distributed]`` extras include them.
