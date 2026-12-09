# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example demonstrates distributed binary tensor contraction with a 2D process grid and
2D block-cyclic distribution.

Distributed tensor contraction requires a block-cyclic distribution (or one compatible
with it). Unlike Slab, which partitions a single mode, BlockCyclic supports
multi-dimensional process grids and cyclic block sizes, like the PBLAS 2D block-cyclic
distribution.

In this example, mode 0 of each operand is distributed across the rows of the process grid
and mode 1 across the columns, in cyclic blocks of 4 elements.

The global operation performed in this example is:

    result[i,k] = sum over j of a[i,j] * b[j,k]

$ mpiexec -n 4 python example13_2d_block_cyclic_4p.py
"""

import numpy as np
from cuda.core import system
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid

# Initialize nvmath.distributed.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
device_id = rank % system.get_num_devices()
# cuTENSORMp (used by nvmath.distributed.tensor) requires the NCCL communication backend.
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

assert nranks == 4, "This example requires 4 processes"

expr = "ij,jk->ik"

# The global extents of the modes of 'expr'. Both modes of every operand are partitioned
# below on a 2x2 process grid with blocks of 4 elements, so they are multiples of 2 * 4.
i, j, k = 48, 48, 48

# 2D 2x2 process grid (4 processes) with column-major layout:
# ---------
# | 0 | 2 |
# ---------
# | 1 | 3 |
# ---------
process_grid = ProcessGrid(shape=(2, 2), layout=ProcessGrid.Layout.COL_MAJOR)

# Cyclic distribution with 4x4 block size. Every mode of every operand is distributed on
# one dimension of the process grid: mode 0 on the rows and mode 1 on the columns.
distribution = BlockCyclic(process_grid, block_sizes=(4, 4))

# The distribution of each operand, followed by the distribution of the result.
distributions = [distribution, distribution, distribution]

# Each process creates the partition of each global operand that it owns. Both modes of
# each operand are distributed above, so the local shape is (48/2, 48/2) on every process.
print(f"[{rank}] local shapes: a={distribution.shape(rank, (i, j))} b={distribution.shape(rank, (j, k))}")
a = np.random.rand(*distribution.shape(rank, (i, j)))
b = np.random.rand(*distribution.shape(rank, (j, k)))

# result[i,k] = \sum_j a[i,j] * b[j,k]
result = nvmath.distributed.tensor.binary_contraction(expr, a, b, distributions=distributions)

# No synchronization is needed for CPU operands, since the execution always blocks.
# The result is the part of the global result that this process owns, as given by the
# distribution of the result.
assert result.shape == distribution.shape(rank, (i, k))
print(f"[{rank}] result shape is {result.shape}")

if rank == 0:
    print(f"Input type = {type(a), type(b)}, contraction result type = {type(result)}")
