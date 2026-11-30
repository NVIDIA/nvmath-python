.. _nvmath overview:

Overview
********

The primary goal of nvmath-python is to bring the power of the NVIDIA math libraries to the
Python ecosystem. The package aims to provide intuitive Pythonic APIs giving users full
access to all the features offered by our libraries in a variety of execution spaces.

We hope to empower a wide range of Python users by providing easy access to high-performance
core math operations such as FFT, dense and sparse linear algebra, and more. This includes
the following groups of users:

1. **Practitioners**: Researchers and application programmers who require robust,
   high-performance mathematical tools.
2. **Library Package Developers**: Developers crafting libraries that rely on advanced
   mathematical operations.
3. **CUDA Kernel Authors**: Programmers who write CUDA kernels and need customized
   mathematical functionality.

The APIs provided by nvmath-python can be categorized into:

- **Host APIs**: Invoked from the host and executed in the chosen space. While all host
  APIs support the GPU execution space, select APIs also support CPU and distributed
  (multi-node multi-GPU) execution spaces.
- **Device APIs**: Called directly from within CUDA kernels. :mod:`nvmath.device` targets
  the SIMT programming model, while ``nvmath.tile`` targets tile-based programming (see
  `MathDx Tile`_).

The nvmath-python library is dedicated to delivering the following key features and
commitments:

1. **Interoperability with array and tensor libraries**: nvmath-python provides seamless
   interoperability with widely-used array libraries such as NumPy, CuPy, and PyTorch,
   through APIs compatible with their data representations. nvmath-python should not be
   regarded as a replacement, but rather as a complementary tool to these libraries.
2. **Logical Feature Parity**: While the Pythonic API surface (the number of APIs and the
   complexity of each) is more concise compared to that of the C libraries, it provides
   access to their complete functionality.
3. **Consistent Design Patterns**: Uniform design across all modules to simplify user
   experience.
4. **Transparency and Explicitness**: Avoiding implicit, costly operations such as copying
   data across the same memory space, automatic type promotion, and alterations to the user
   environment or state (current device, current stream, etc.). This allows users to perform
   the required conversion once for use in all subsequent operations instead of incurring
   hidden costs on each call.
5. **Clear, Actionable Error Messages**: Ensuring that errors are informative and helpful in
   resolving the problem.
6. **DRY Principle Compliance**: Automatically utilizing available information such as the
   current stream and memory pool to avoid redundant specification ("don't repeat
   yourself").

With nvmath-python, a few lines of code are sufficient to unlock the extensive performance
capabilities of the NVIDIA math libraries. Explore our sample Python codes and more detailed
examples in the `examples directory on GitHub
<https://github.com/NVIDIA/nvmath-python/tree/main/examples>`_.

Architecture
============

nvmath-python is designed to support integration at any level desired by the user. This
flexibility allows:

- Alice, a **Python package developer**, to utilize core math operations to compose into
  higher-level algorithms or adapt these operations into her preferred interfaces.
- Bob, an **application developer**, to use core operations directly from nvmath-python or
  indirectly through other libraries that leverage nvmath-python.
- Carol, a **researcher**, to write kernels entirely in Python that call core math
  operations such as FFT.

.. figure:: ./figures/nvmath-python.png
    :width: 1000px
    :align: center

Additionally, we offer :doc:`Python bindings <bindings/index>` that provide a 1:1 mapping
with the C APIs. These bindings, which serve as wrappers with API signatures similar to
their C counterparts, are ideal for library developers looking to integrate the capabilities
of the NVIDIA Math Libraries in a customized manner, in the event that the Pythonic APIs
don't meet their specific requirements. Conversely, our high-level Pythonic APIs deliver a
fully integrated solution suitable for native Python users as well as library developers,
encompassing both host and device APIs. Select host APIs accept **callback functions
written in Python**, which are compiled into supported formats such as LTO-IR, using
compilers like `Numba`_.

.. _host api section:

Host APIs
=========

.. _host apis:

nvmath-python provides a collection of APIs that can be directly invoked from the CPU
(host). At present, these APIs encompass a selection of functionalities within the following
categories:

- Fast Fourier Transform in :mod:`nvmath.fft`. Refer to :doc:`Fast Fourier Transform
  <host-apis/fft/index>` for details.
- Dense Linear Algebra in :mod:`nvmath.linalg`. Refer to :doc:`Linear Algebra
  <host-apis/linalg/index>` for details.
- Sparse Linear Algebra in :mod:`nvmath.sparse`. Refer to :doc:`Sparse Linear Algebra
  <host-apis/sparse/index>` for details.
- Tensor Algebra in :mod:`nvmath.tensor`. Refer to :doc:`Tensor Operations
  <host-apis/tensor/index>` for details.


.. _host api interop:

Effortless Interoperability
---------------------------

All host APIs support input arrays/tensors from NumPy, CuPy, and PyTorch while returning
output operands using the same package, thus offering effortless interoperability with these
frameworks. One example for the interoperability is shown below:

.. code-block:: python

    import numpy as np
    import nvmath

    # Create a numpy.ndarray as input
    a = np.random.random(128) + 1.j * np.random.random(128)

    # Call nvmath-python Pythonic APIs
    b = nvmath.fft.fft(a)

    # Verify that output is also a numpy.ndarray
    assert isinstance(b, np.ndarray)

.. _host api types:

Stateless and Stateful APIs
---------------------------

The host APIs within nvmath-python can be generally categorized into two types: stateless
function-form APIs and stateful class-form APIs.

**Stateless function-form APIs**, such as :func:`nvmath.fft.fft` and
:func:`nvmath.linalg.advanced.matmul`, are designed for end-to-end results
with a single function call. These APIs are ideal for one-off computations without the
need for intermediate steps, customization of algorithm selection, or cost amortization of
preparatory steps.

.. note::

    By design, nvmath-python does NOT cache plans with stateless function-form APIs. This
    is to enable library developers and others to use their own caching mechanisms with
    nvmath-python. Therefore users should use the stateful object APIs for repeated use as
    well as benchmarking to avoid incurring repeated preparatory costs, or use a cached
    API (see `caching.py
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/caching.py>`_ for an
    example implementation).


**Stateful class-form APIs**, like :class:`nvmath.fft.FFT` and
:class:`nvmath.linalg.advanced.Matmul`, offer a more flexible approach.
These APIs follow a multi-phase design pattern: problem specification,
preparation (planning), execution, and resource release.
The planning phase can potentially be expensive, but once completed, it can be reused
across multiple executions by resetting operands as needed.
As such, they not only encompass the functionality found in their
function-form counterparts but also allow for amortization of one-time costs,
making them ideal for repeated operations and performance-critical code.

For detailed information on the design principles, lifecycle phases, and best practices
for using stateful APIs, please refer to :doc:`Stateful APIs Design Principles
<stateful_apis_guide>`.


.. _generic specialized:

Generic and Specialized APIs
----------------------------

Another way of categorizing the host APIs within nvmath-python is by splitting them into
*generic* and *specialized* APIs, based on their flexibility and the scope of their
functionality:

- **Generic APIs** are designed to accommodate a broad range of operands and customization
  with these APIs is confined to options that are universally applicable across all
  supported operand types. For instance, the generic matrix multiplication API can handle
  structured matrices (such as triangular and banded, in full or packed form) in addition to
  dense full matrices, but the available options are limited to those applicable to all
  these matrix types.

- **Specialized APIs**, on the other hand, are tailored for specific types of operands,
  allowing for full customization that is available to this kind. A prime example is the
  specialized matrix multiplication API for dense matrices, which provides numerous options
  specifically suited to dense matrices.

It should be noted that the notion of generic and specialized APIs is orthogonal to the
notion of stateful versus stateless APIs. For example, dense matrix multiplication is
available through both the generic interface (:class:`stateful <nvmath.linalg.Matmul>` and
:func:`stateless <nvmath.linalg.matmul>`) and the specialized interface (:class:`stateful
<nvmath.linalg.advanced.Matmul>` and :func:`stateless <nvmath.linalg.advanced.matmul>`).

.. _high-level api logging:

Full Logging Support
--------------------

nvmath-python provides integration with the Python standard library logger from the `logging
module <https://docs.python.org/3/library/logging.html>`_ to offer full logging of the
computational details at various levels, for example debug, information, warning and error.
An example illustrating the use of the global Python logger is shown below:

.. code-block:: python

    import logging

    # Turn on logging with level set to "debug" and use a custom format for the log
    logging.basicConfig(
      level=logging.DEBUG,
      format='%(asctime)s %(levelname)-8s %(message)s',
      datefmt='%m-%d %H:%M:%S'
    )

    # Call nvmath-python Pythonic APIs
    out = nvmath.linalg.advanced.matmul(...)

Alternatively, for APIs that contain the ``options`` argument, users can set a custom logger
by directly passing it inside a dictionary or as part of the corresponding ``Options``
object, for example :attr:`nvmath.fft.FFTOptions.logger` for :func:`nvmath.fft.fft` and
:class:`nvmath.fft.FFT`. An example based on FFT is shown below:

.. code-block:: python

    import logging

    # Create a custom logger
    logger = logging.getLogger('userlogger')
    ...

    # Call nvmath-python Pythonic APIs
    out = nvmath.fft.fft(..., options={'logger': logger})

For the complete examples, refer to `global logging example
<https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/
example04_logging_global.py>`_
and `custom user logging example
<https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/
example04_logging_user.py>`_.

.. note::

  The Python logging is orthogonal to the logging provided by certain NVIDIA math libraries,
  which encapsulates low level implementation details and can be activated via either
  specific environment variables (for example ``CUBLASLT_LOG_LEVEL`` for ``cuBLASLt``) or
  programmatically through the Python bindings (for example
  :func:`nvmath.bindings.cusolverDn.logger_set_level` for ``cuSOLVER``).


.. _high-level call blocking:

Call Blocking Behavior
----------------------

By default, calls to all Pythonic host APIs that require GPU execution are *non-blocking* if
the input operands reside on the device. This means that free functions like
:func:`nvmath.linalg.advanced.matmul` or stateful class
methods like  :meth:`nvmath.fft.FFT.execute`, :meth:`nvmath.linalg.advanced.Matmul.execute`
will return immediately after the operation is launched on the GPU without waiting
for it to complete. Users are therefore responsible for
properly synchronizing the stream when needed. The default behavior can be modified by
setting the ``blocking`` attribute (default ``'auto'``) of the relevant ``Options`` object
to ``True``. For example, users may set :attr:`nvmath.fft.FFTOptions.blocking` to ``True``
and pass this options object to the corresponding FFT API calls. If the input operands are
on the host, the Pythonic API calls will always block since the computation yields an output
operand that will also reside on the host. Meanwhile, APIs that execute on the host (such as
:meth:`nvmath.fft.FFT.create_key`) always block.

.. _high-level stream semantics:


Stream Semantics
----------------

Stream semantics depend on two aspects: whether execution is blocking or non-blocking
(see :ref:`high-level call blocking`) and whether the API is a free function or a
stateful class. When execution is blocking, stream ordering is automatically handled
by nvmath-python for operations performed within the package. When execution is
non-blocking, it is the user's responsibility to ensure correct stream ordering. In
both cases, if all operations use the default stream (or a single user-provided
stream), no explicit stream ordering is needed.

For a detailed discussion of stream semantics — including the differences between
free-function and stateful-class APIs, code examples for blocking and non-blocking
scenarios, and stream-ordered deallocation pitfalls — see the dedicated
:doc:`Stream Semantics <stream_semantics>` page. For examples on stream ordering, refer to
`FFT with multiple streams
<https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/example09_streams.py>`_.

.. _high-level memory management:

Memory Management
-----------------

By default, the host APIs use the memory pool from the package that their operands belong
to. This ensures that there is no contention for memory or spurious out-of-memory errors.
However, the user also has the ability to provide their own memory allocator if they choose
to do so. In our Pythonic APIs, we support an `EMM`_-like interface as proposed and
supported by Numba for users to set their Python mempool. Taking FFT as an example, users
can set the option :attr:`nvmath.fft.FFTOptions.allocator` to a Python object complying with
the :class:`nvmath.BaseCUDAMemoryManager` protocol, and pass the options to the high-level
APIs like :func:`nvmath.fft.fft` or :class:`nvmath.fft.FFT`. Temporary memory allocations
will then be done through this interface. Internally, we use the same interface to use CuPy
or PyTorch's mempool depending on the operands.

.. note::

    nvmath's :class:`~nvmath.BaseCUDAMemoryManager` protocol is slightly different from
    Numba's EMM interface (:class:`numba.cuda.BaseCUDAMemoryManager`), but duck typing with
    an existing EMM instance (not type!) at runtime should be possible.

.. _EMM: https://nvidia.github.io/numba-cuda/user/external-memory.html

.. _host api callback section:

Host APIs with Callbacks
========================

.. _host apis callback:

Certain host APIs (such as :func:`nvmath.fft.fft` and :meth:`nvmath.fft.FFT.plan`) allow the
user to provide prolog or epilog functions *written in Python*, resulting in a *fused
kernel*. This improves performance by avoiding extra roundtrips to global memory and
effectively increases the arithmetic intensity of the operation.

.. code-block:: python

   import cupy as cp
   import nvmath

   # Create the data for the batched 1-D FFT.
   B, N = 256, 1024
   a = cp.random.rand(B, N, dtype=cp.float64) + 1j * cp.random.rand(B, N, dtype=cp.float64)

   # Compute the normalization factor.
   scale = 1.0 / N

   # Define the epilog function for the FFT.
   def rescale(data_out, offset, data, user_info, unused):
      data_out[offset] = data * scale

   # Compile the epilog to LTO-IR (in the context of the execution space).
   with a.device:
      epilog = nvmath.fft.compile_epilog(rescale, "complex128", "complex128")

   # Perform the forward FFT, applying the filter as an epilog...
   r = nvmath.fft.fft(a, axes=[-1], epilog={"ltoir": epilog})


Distributed Host APIs
=====================

The distributed host APIs perform math operations in parallel across multiple GPUs
and multiple nodes (MGMN) by leveraging NVIDIA high-performance MGMN libraries. These
APIs closely mirror the non-distributed host APIs described above, with the key
difference that they run simultaneously on multiple processes (with one process
per GPU), and the operands must be distributed across processes prior to calling
the APIs. Visit the :doc:`distributed-apis/index` section of the documentation to
learn more.

.. _device api section:

Device APIs
===========

.. _device apis:

The :doc:`device APIs <device-apis/index>` enable the user to call core mathematical
operations in their Python CUDA kernels, resulting in a *fully fused kernel*. Fusion is
essential for performance in latency-dominated cases to reduce the number of kernel
launches, and in memory-bound operations to avoid the extra roundtrip to global memory.
:mod:`nvmath.device` provides SIMT device APIs; tile-based device APIs are provided in the
``nvmath.tile`` namespace (see `MathDx Tile`_).

We currently offer support for calling FFT, matrix multiplication, linear solver, and
random number generation APIs in kernels written using `Numba`_, with plans to offer more
core operations and extend the compiler support in the future. The supported compilers
are ``numba-cuda`` and, partially, the MLIR-based ``numba-cuda-mlir`` (see
:ref:`device-api-supported-compilers`). The design of the device APIs
closely mimics that of the C++ APIs from the corresponding NVIDIA Math Libraries (MathDx
libraries :cufftdx_doc:`cuFFTDx <index.html>`,
:cublasdx_doc:`cuBLASDx <index.html>`, and
:cusolverdx_doc:`cuSOLVERDx <index.html>` for
FFT, matrix multiplication, and linear solvers, and
`cuRAND device APIs <https://docs.nvidia.com/cuda/curand/group__DEVICE.html#group__DEVICE>`_
for random number generation).

.. _commitment:

Compatibility Policy
====================

nvmath-python is no different from any Python package, in that we would not succeed without
depending on, collaborating with, and evolving alongside the Python community. Given these
considerations, we strive to meet the following commitments:

#. For the low-level Python bindings, we support each library across a defined range of
   versions and treat the Python-level interface as experimental; see the
   :ref:`bindings compatibility policy <bindings-compatibility-policy>` for details.
#. For the high-level Pythonic APIs, we maintain backward compatibility to the greatest
   extent feasible. When a breaking change is necessary,
   we issue a deprecation warning to alert users of the upcoming changes
   in the next major release. This practice ensures that
   breaking changes are clearly communicated and reserved for major version updates,
   allowing users to prepare and adapt without surprises.

   * Any attribute, parameter, method, class, function or module with an ``experimental``
     tag is excepted from this policy.

     * This aids in rapid development and deployment of novel features where the best API
       choice that covers the spectrum of use cases (and indeed even the application
       spectrum) is not yet clear. We appreciate your feedback to help us provide these
       features in a form that best suits your use case.
     * We will use the smallest scope possible for an ``experimental`` tag. For example,
       we will tag a function parameter as experimental instead of the function, or a
       specific method instead of the whole class.

#. We comply with `NEP-29`_ and support a community-defined set of core dependencies
   (CPython, NumPy, etc).

.. _NEP-29: https://numpy.org/neps/nep-0029-deprecation_policy.html

.. _Numba: https://nvidia.github.io/numba-cuda/
