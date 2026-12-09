*****************************
Distributed Tensor Operations
*****************************

.. _distributed-tensor-overview:

Overview
========

The distributed tensor module :mod:`nvmath.distributed.tensor` in
nvmath-python leverages the NVIDIA cuTENSORMp library to provide APIs
to perform tensor contraction on multi-node multi-GPU systems
at scale. Currently cuTENSORMp only supports binary contraction.
Both stateless function-form APIs and stateful class-form APIs are provided.

The distributed tensor APIs are similar to their non-distributed host API counterparts
(:doc:`Tensor Operations <../../host-apis/tensor/index>`), with some key differences:

* The operands passed on each process are the **local partition** of the global operands
  and the user specifies the **distribution** (how the data is partitioned and/or replicated
  across processes).

  These APIs natively use the block-cyclic distribution
  (see :ref:`distribution-block-cyclic`), so the distribution you specify for each operand
  must be compatible with it. Note that **replicas** are supported, either through
  ``replication_factor > 1`` on the process grid (see
  :ref:`distribution-process-grid-replication`) or through
  :ref:`distribution-fully-replicated`.

* One distribution is given per operand, in the order of the einsum expression, followed
  by the distribution of the result. Many arbitrary combinations of distributions per
  operand and result are accepted, including different combinations of replication factor
  (e.g. ``a`` partitioned on mode 0, ``b`` partitioned on mode 1,
  result :class:`~nvmath.distributed.distribution.FullyReplicated`).

* **Memory layout**: cuTENSORMp currently requires the local layout of an operand
  to be either compact Fortran-order (mode 0 fastest) on every process, or exactly
  the same strides on every process. Note that cuTENSOR(Mp) supports arbitrary
  stride axis order, and the layout of the  result can be controlled with the
  :attr:`~nvmath.distributed.tensor.ContractionOptions.result_layout` option.

.. _distributed-tensor-contraction:

Binary Tensor Contraction
=========================

The distributed tensor contraction APIs (in :mod:`nvmath.distributed.tensor`) leverage
the NVIDIA cuTENSORMp library to evaluate an Einstein summation expression on
multi-node multi-GPU systems, with both a function-form
(:func:`~nvmath.distributed.tensor.binary_contraction`) and a stateful class-form
(:class:`~nvmath.distributed.tensor.BinaryContraction`) API. The contraction can be
fused with the addition of an extra operand, :math:`\alpha \; a \cdot b + \beta \; c`
(where :math:`\cdot` represents tensor contraction), with no intermediate array
materialized.

.. note::
    To use the distributed tensor APIs you need to
    :ref:`initialize the distributed runtime <distributed-api-initialize>` with the
    NCCL communication backend.

The following example contracts two operands distributed on a single mode and requests
the whole result on every process:

.. code-block:: python

    import cupy as cp

    import nvmath.distributed
    from nvmath.distributed.distribution import FullyReplicated, Slab

    # Get my process rank and device from the initialized distributed runtime.
    distributed_ctx = nvmath.distributed.get_context()
    rank = distributed_ctx.process_group.rank
    device_id = distributed_ctx.device_id

    # Global shapes of the operands of the 'ijkl,klmn->ijmn' expression.
    a_global_shape = (48, 4, 48, 4)
    b_global_shape = (48, 4, 16, 16)

    # Each process creates only the part of each operand that it owns.
    with cp.cuda.Device(device_id):
        a = cp.random.rand(*Slab.X.shape(rank, a_global_shape))
        b = cp.random.rand(*Slab.X.shape(rank, b_global_shape))

    # One distribution per operand, followed by the distribution of the result. A
    # FullyReplicated result is gathered on every process, so no redistribution is
    # needed to consume the global result.
    distributions = [Slab.X, Slab.X, FullyReplicated()]

    # result[i,j,m,n] = sum over k and l of a[i,j,k,l] * b[k,l,m,n]
    result = nvmath.distributed.tensor.binary_contraction(
        "ijkl,klmn->ijmn", a, b, distributions=distributions
    )

    # Synchronize the default stream: by default the execution is non-blocking for GPU
    # operands.
    with cp.cuda.Device(device_id):
        cp.cuda.get_current_stream().synchronize()

    # The result is fully replicated so its local shape is the global shape.
    assert result.shape == (48, 4, 16, 16)

You can find many more examples `here <distributed-tensor-contraction-examples_>`_.

.. _distributed-tensor-api-reference:

API Reference
=============

.. module:: nvmath.distributed.tensor


Tensor contraction (:mod:`nvmath.distributed.tensor`)
-----------------------------------------------------

.. autosummary::
   :toctree: generated/

   binary_contraction
   tensor_qualifiers_dtype
   BinaryContraction
   ComputeDesc
   Operator

.. autosummary::
   :toctree: generated/
   :template: dataclass

   ContractionOptions

.. _distributed-tensor-contraction-examples:
   https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/tensor/contraction
