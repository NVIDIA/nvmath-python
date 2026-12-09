********************
Operand distribution
********************

.. experimental:: module

To perform distributed math operations with ``nvmath.distributed`` you must first
specify how the operands are distributed across processes. nvmath-python supports
multiple distribution types (Slab, BlockCyclic, Box, FullyReplicated) which we'll
explain in this section.

You can use any distribution type for any distributed operation as long as nvmath-python
implements an implicit conversion to the native distribution type supported by the
operation. For example, the distributed dense linear algebra libraries
support the PBLAS 2D block-cyclic distribution and your input matrices must be
distributed in a way that conforms to this distribution type. Slab is compatible
with block-cyclic distribution for uniform partition sizes, so you can use Slab for
distributed matrix multiplication in such cases (see
`examples <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/
linalg/advanced/matmul>`_).

It's also important to consider the memory layout requirements of the distributed
operation that you're performing, and the potential implications on the distribution
of the global array. See
:ref:`Distribution, memory layout and transpose <distribution-mem-layout>` for more
information.

In the following we describe the available distribution types, as well as the
:ref:`Redistribute API <redistribute-overview>` to modify the distribution of an
operand (by shuffling its data across processes).

.. _distribution-slab:

Slab
====

Slab specifies the distribution of an N-D array that is partitioned across processes
along *a single dimension*. More formally:

- The shape of the slab on the first :math:`s_p \mathbin{\%} P` processes is
  :math:`(s_0, \ldots, \lfloor \frac{s_p}{P} \rfloor + 1, \ldots, s_{n-1})`
- The shape of the slab on the remaining processes is
  :math:`(s_0, \ldots, \lfloor \frac{s_p}{P} \rfloor, \ldots, s_{n-1})`
- Process 0 owns the first slab according to the global index order, process 1 owns
  the second slab and so on.

where:

- :math:`s_i` is the size of dimension :math:`i` of the global array
- :math:`p` is the partition dimension
- :math:`n` is the number of dimensions of the array
- :math:`P` is the number of processes

Let's look at an example with a 2D array and four processes:

.. figure:: ./figures/slab-example.png
    :width: 40%

Here we see a MxN 2D array partitioned on the X axis, where each number (and color) denotes
the slab of the global array owned by that process.

If :math:`(M, N) = (40, 64)`, the shape of the slab on every process will be
:math:`(10, 64)`.  For :math:`(M, N) = (39, 64)`, the shape of the slab on the first
three processes is :math:`(10, 64)` and the shape on the last process is :math:`(9, 64)`.

Using the ``nvmath.distributed`` APIs, you can specify the above distribution like this:

.. code-block:: python

    from nvmath.distributed.distribution import Slab

    distribution = Slab(partition_dim=0)
    # or
    distribution = Slab.X

.. tip::
    We offer convenience aliases to use with 1D/2D/3D arrays: ``Slab.X``,
    ``Slab.Y`` and ``Slab.Z`` (which partition on axis 0, 1 and 2, respectively).

.. note::
    Slab is natively supported by cuFFTMp (:doc:`distributed FFT API <fft/index>`).
    A Slab (or compatible) distribution is recommended for best performance in cuFFTMp.


.. _distribution-block-cyclic:

BlockCyclic
===========

In the block-cyclic distribution, a global N-D array is split into blocks of a specified
shape and these blocks are distributed to a grid of processes in a cyclic pattern. As a
result, each process owns a set of typically non-contiguous blocks of the global N-D array.

PBLAS uses the block-cyclic distribution to distribute dense matrices in a way that evenly
balances the computational load across processes, while at the same time optimizing
performance by being able to exploit memory locality
(`reference <https://www.netlib.org/utk/papers/sc96-scalapack/NODE8.HTM>`_).
Consider the following example:

.. figure:: ./figures/2d-block-cyclic-example.png
    :width: 60%

Here we see an NxN matrix distributed across 4 processes using a 2D block-cyclic scheme.
Each number (and color) denotes the blocks of the global matrix belonging to that
process. Each block has BxB elements and each process has 16 blocks.

BlockCyclic is thus specified by a
:class:`ProcessGrid <nvmath.distributed.distribution.ProcessGrid>` and a **block shape**.
Blocks can partition/shard on *any number of dimensions*.
Using the ``nvmath.distributed`` APIs, you can specify the above distribution like this:

.. code-block:: python

    from nvmath.distributed.distribution import ProcessGrid, BlockCyclic

    process_grid = ProcessGrid(
        shape=(2, 2), layout=ProcessGrid.Layout.ROW_MAJOR
    )
    block_sizes = (B, B)
    distribution = BlockCyclic(process_grid, block_sizes)

Note how the partitioning dimensions are determined by the process grid and block shape.
For process grid *layout* you can specify row-major, column-major, or pass any arbitrary
custom layout (see
:class:`ProcessGrid <nvmath.distributed.distribution.ProcessGrid>` for details).

.. tip::

    If ``block_sizes is None``, nvmath-python will infer block sizes when a global shape
    is known, assigning a single contiguous block of the global data to each process.

    Note that a **Slab** distribution is equivalent to a block-cyclic distribution for
    uniform partition sizes: it's the same as ``BlockCyclic(..., block_sizes=None)``
    where the process grid partitions on a single dimension. See the
    :ref:`conversion example <distribution-utils-example>` in Utilities.

Here is an example of 1D block-cyclic distribution:

.. figure:: ./figures/1d-block-cyclic-example.png
    :width: 60%

The above distribution can be specified like this:


.. code-block:: python

    from nvmath.distributed.distribution import ProcessGrid, BlockCyclic

    # layout is irrelevant in this case and can be omitted
    process_grid = ProcessGrid(shape=(1, 4))
    distribution = BlockCyclic(process_grid, (N, B))

.. note::
    Block distributions are natively supported by
    :doc:`distributed dense linear algebra APIs<linalg/index>` and
    :doc:`distributed tensor APIs<tensor/index>`.


.. _distribution-process-grid-replication:

Process grid replication
------------------------

.. versionadded:: 1.1

A :class:`ProcessGrid <nvmath.distributed.distribution.ProcessGrid>` can assign the
same shard (partition) of the global tensor to more than one process. The
``replication_factor`` of the grid is the number of processes sharing
each shard; ``prod(shape) * replication_factor`` must equal the number of processes.

A simple way to view this is to consider the grid as an *extended grid* of shape
``(replication_factor,) + shape``: the leading axis selects the **replica**, and the
remaining axes give the **grid coordinate**, which determines the shard. Two processes
hold the same data if and only if their grid coordinates are equal, i.e. if they differ
only in replica index.

When the grid is given by ``shape`` and ``layout`` (i.e. ``process_array=None``),
replication is always the outermost, slowest-varying dimension, independent of
the layout. Hence, with ``P = prod(shape)``:

- process ``rank`` belongs to replica ``rank // P``;
- process ``rank`` has grid coordinate ``rank % P``, decomposed in row-major order for
  :py:attr:`ProcessGrid.Layout.ROW_MAJOR
  <nvmath.distributed.distribution.ProcessGrid.Layout.ROW_MAJOR>` and in column-major
  order for :py:attr:`ProcessGrid.Layout.COL_MAJOR
  <nvmath.distributed.distribution.ProcessGrid.Layout.COL_MAJOR>`;
- processes ``r * P + k`` for every replica ``r`` hold the same shard.

For example, ``ProcessGrid(shape=(2, 2), layout=ProcessGrid.Layout.ROW_MAJOR,
replication_factor=2)`` on 8 processes:

.. code-block:: text

                    replica 0                     replica 1
                ------------------           ------------------
                |    0    |    1   |          |    4    |    5   |
                ------------------           ------------------
                |    2    |    3   |          |    6    |    7   |
                ------------------           ------------------

Processes in the same cell of the two replicas hold the same shard: grid coordinate
``(0, 0)`` on processes 0 and 4, ``(0, 1)`` on 1 and 5, ``(1, 0)`` on 2 and 6, and
``(1, 1)`` on 3 and 7.

With a custom ``process_array`` the mapping is obtained directly from the array: if
``replication_factor > 1``, the array has shape ``(replication_factor,) + shape``, and
``process_array[r, i1, ..., in]`` is the process owning grid coordinate
``(i1, ..., in)`` in replica ``r``, so the processes sharing a shard are the entries
of ``process_array[:, i1, ..., in]``. Because ranks within a replica may be arranged
arbitrarily in this case, the ``rank // P`` rule above doesn't apply to custom grids.

.. note::
    ``replication_factor > 1`` is currently supported by the
    :doc:`distributed tensor APIs <tensor/index>` and
    :ref:`Redistribute API <redistribute-overview>`.

    :ref:`distribution-fully-replicated` is the limiting case of a fully replicated grid
    (``replication_factor == nranks`` with a grid of shape ``(1, ..., 1)``).


.. _distribution-box:

Box
===

Given a global N-D array, a N-D box can be used to describe a subsection of the global
array by indicating the lower and upper corner of the subsection. By associating boxes
to processes we can describe a data distribution where every process owns a contiguous
rectangular subsection of the global array.

For example, consider a 8x8 2D array distributed across 3 processes using the
following boxes:

.. figure:: ./figures/box-example.png
    :width: 40%

where each number (and color) denotes the subsection of the global N-D array owned by
that process.

Using the ``nvmath.distributed`` APIs, you can specify the above distribution like this:

.. code-block:: python

    from nvmath.distributed.distribution import Box

    if process_id == 0:
        distribution = Box((0, 0), (4, 4))
    elif process_id == 1:
        distribution = Box((4, 0), (8, 4))
    elif process_id == 2:
        distribution = Box((0, 4), (8, 8))

.. note::

    Box is natively supported by cuFFTMp (:doc:`distributed FFT API <fft/index>`)
    but might not give the same performance as Slab (unless the provided Box
    is compatible with Slab).
    For further information, refer to the
    :cufftmp_doc:`cuFFTMp documentation <usage/api_usage.html#usage-with-custom-slabs-and-pencils-data-decompositions>`.


.. _distribution-fully-replicated:

FullyReplicated
===============

.. versionadded:: 1.1

A fully-replicated distribution indicates that the data is not partitioned across
processes: every process holds a copy of the entire global operand:

.. code-block:: python

    from nvmath.distributed.distribution import FullyReplicated

    distribution = FullyReplicated()

    # The local shape on each process is the global shape.
    shape = distribution.shape(rank, global_shape)  # equals global_shape

.. note::

    FullyReplicated is supported by
    cuTENSORMp (:doc:`distributed tensor APIs<tensor/index>`)
    and :ref:`Redistribute API <redistribute-overview>`.

A fully replicated distribution is the limiting case of the process grid replication
described in :ref:`distribution-process-grid-replication`: it is equivalent to a
block-cyclic distribution on a fully replicated process grid
(``ProcessGrid(shape=(1,) * ndim, replication_factor=nranks)``).

FullyReplicated can be used as the distribution of an operand or result.
For example, making the result fully replicated gives every process the whole
result without a further redistribution:

.. code-block:: python

    from nvmath.distributed.distribution import FullyReplicated, Slab

    distributions = [Slab.X, Slab.X, FullyReplicated()]
    # result is fully replicated
    result = nvmath.distributed.tensor.binary_contraction(..., distributions=distributions)


Utilities
=========

You can get the local shape of an operand according to a distribution by querying the
distribution:

.. code-block:: python

    from nvmath.distributed.distribution import Slab

    global_shape = (64, 48, 32)
    # Get the local shape on this process according to Slab.Y
    shape = Slab.Y.shape(process_id, global_shape)


If desired, you may do explicit conversion between distribution types. For example:

.. _distribution-utils-example:

.. code-block:: python

    from nvmath.distributed.distribution import ProcessGrid, BlockCyclic, Slab

    # layout is irrelevant in this case and can be omitted
    process_grid = ProcessGrid(shape=(1, 4))
    distribution = BlockCyclic(process_grid, block_sizes=None)
    slab_distribution = distribution.to(Slab)
    print(slab_distribution)  # prints "Slab(partition_dim=1, ndim=2)"


.. _redistribute-overview:

Operand redistribution
======================

You can efficiently redistribute operands across multiple processes using
the Redistribute APIs. Both stateless function-form APIs and stateful class-form APIs
are provided:

- function-form redistribute using :func:`nvmath.distributed.distribution.redistribute`.
- stateful redistribute using :class:`nvmath.distributed.distribution.Redistribute`.

Redistribute is a general-purpose API to change the distribution of operands
from one distribution to another. It accepts any distribution type. The redistribution
is achieved by shuffling data between processes.

.. versionchanged:: 1.1

    Redistribute can redistribute from/to BlockCyclic, including distributions
    with ``replication_factor > 1``. It also supports arbitrary local input strides
    in many cases, and arbitrary result stride axis order via the ``result_layout``
    option.

Example
-------

Consider a matrix that is distributed column-wise on *two processes* (each
process owning a contiguous chunk of columns). To redistribute the matrix row-wise:

.. code-block:: python

    import numpy as np
    from nvmath.distributed.distribution import Slab

    # Get my process rank.
    rank = nvmath.distributed.get_context().process_group.rank

    # The global dimensions of the matrix are 4x4. The matrix is distributed
    # column-wise, so each process has 4 rows and 2 columns.
    global_shape = (4, 4)
    local_shape = Slab.Y.shape(rank, (4, 4))

    # Initialize the matrix on each process, as a NumPy ndarray (on the CPU).
    a = np.zeros(local_shape) if rank == 0 else np.ones(local_shape)

    # Redistribute returns a new operand with its own buffer.
    b = nvmath.distributed.distribution.redistribute(a, Slab.Y, Slab.X)

    # The result is a NumPy ndarray, distributed row-wise:
    # [0] b:
    # [[0. 0. 1. 1.]
    #  [0. 0. 1. 1.]]
    #
    # [1] b:
    # [[0. 0. 1. 1.]
    #  [0. 0. 1. 1.]]
    print(f"[{rank}] b:\n{b}")


.. _distribution-mem-layout:

Distribution, memory layout and transpose
=========================================

Memory layout refers to the way that N-D arrays are stored in memory on each process.
The two primary layouts are C-order (row-major) and Fortran-order (column-major).
Memory layout is independent of the distribution of the global array, i.e. you can have
any combination of distribution and local memory layout. In practice, however, math
libraries have specific requirements on memory layout. For example, cuFFTMp requires
C-order while cuBLASMp requires Fortran-order. As such, you may find that you have
to convert the layout of your inputs. Two common ways to convert the layout are:

1. **Copy** the array to a buffer with the new layout (*expensive, preserves the
   distribution*).

   For example:

   .. code-block:: python

       # Get the local shape according to Slab.X
       a_shape = Slab.X.shape(process_id, (m, n))
       # Allocate operand on this process (NumPy uses C-order by default).
       a = np.random.rand(*a_shape)
       # Convert layout to F-order by copying to a new array (distribution is preserved)
       a = np.asfortranarray(a)

2. Get a **transposed view** (*efficient, modifies the distribution*).

   Transposing a global array *transposes the distribution*, and so always results
   in a different distribution. For example:

   .. code-block:: python

       # Get the local shape according to Slab.X
       a_shape = Slab.X.shape(process_id, (m, n))
       # Allocate operand on this process (NumPy uses C-order by default).
       a = np.random.rand(*a_shape)
       # Transpose the global array (transposing on each process)
       a = a.T  # the distribution of a is now Slab.Y

.. note::
    Transposing changes the global shape of the operand and will accordingly impact the
    distributed operation. For example, if the global shape of the input matrix A of
    distributed matrix multiplication is :math:`(k, m)`, you have to set the
    ``is_transpose`` qualifier to ``True`` for A. Similarly if B is transposed. See
    :doc:`Distributed Linear Algebra <linalg/index>` for more information.

.. hint::
    For matrices, ``transpose(Slab.X) == Slab.Y`` and ``transpose(Slab.Y) == Slab.X``.

.. seealso::
    See
    `distributed matmul examples
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/
    advanced/matmul>`_ for more examples showing the interaction between memory layout,
    transpose and distribution.


API Reference
=============

.. module:: nvmath.distributed.distribution

.. autosummary::
   :toctree: generated/

   Slab
   ProcessGrid
   BlockCyclic
   Box
   FullyReplicated
   redistribute
   Redistribute

.. autosummary::
   :toctree: generated/
   :template: dataclass

   RedistributeOptions
