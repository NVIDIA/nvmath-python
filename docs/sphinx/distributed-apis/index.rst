*********************
Distributed Host APIs
*********************

The following modules of nvmath-python offer integration with NVIDIA's
high-performance distributed computing libraries such as cuBLASMp, cuFFTMp,
cuTENSORMp, and cuSOLVERMp. Distributed Host APIs are called from host code and
execute on a multi-node multi-GPU system.

========
Overview
========

The distributed host APIs look and feel similar to their single-process
host API counterparts, with a few key differences:

* To use the APIs, the application is launched with multiple processes
  (e.g. using MPI or
  `torch.distributed <https://docs.pytorch.org/docs/stable/distributed.html>`_).

* There is one process per GPU.

* The operands on each process are the **local partition** of the global
  operands (as in the Single program, multiple data -SPMD- model) and the user
  specifies the **distribution** (:doc:`how the data is partitioned across processes
  <distribution>`). This allows the user to partition once and compose across
  distributed APIs.

* Distributed FFT requires GPU operands to be on NVSHMEM symmetric memory.
  We offer optional helpers to allocate CuPy ndarrays and PyTorch tensors
  on symmetric memory (refer to :doc:`Distributed Host API Utilities <utils>`
  for details).

.. important::
    To use the distributed APIs, you must first initialize the distributed runtime
    (see :doc:`Distributed runtime <runtime>`).

.. caution::
    :name: distributed-nccl-communicator-splits

    Distributed operations that use the NCCL backend may split the parent communicator
    during creation or planning. The `ncclCommSplit`_ documentation says the parent
    communicator should be quiescent. If earlier NCCL work is still in flight on
    that communicator, the split may hang.

    A possible workaround is to synchronize the CUDA streams used for that work on
    each participating rank before setting up or planning the next operation, such
    as a matrix multiplication, tensor contraction, or direct solve. With the
    stateful APIs, you can also construct and plan operations before entering the
    compute loop.

.. _ncclCommSplit:
   https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html#ncclcommsplit

========
Contents
========

.. toctree::
   :caption: API Reference
   :maxdepth: 2

   Distributed runtime <runtime.rst>
   Operand distribution <distribution.rst>
   Linear Algebra <linalg/index.rst>
   Fast Fourier Transform <fft/index.rst>
   Tensor Operations <tensor/index.rst>
   Distributed Host API Utilities <utils.rst>
