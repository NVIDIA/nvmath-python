# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example shows what an uneven distribution implies for the memory layout of the
operands and of the result. A distribution is uneven when the global extent of a
partitioned mode is not a multiple of the block size times the number of processes, so the
mode's local extent is not the same on every process.

cuTENSORMp (used by nvmath.distributed.tensor) requires the local layout of every operand
to be either compact Fortran (mode 0 fastest) on all processes, or explicit strides that
are identical on all processes. An uneven mode breaks that when it takes part in the
strides of the other modes, which in C layout means when it is not the slowest one.

The global operation performed in this example is:

    result[i,k] = sum over j of a[i,j] * b[j,k]

$ mpiexec -n 4 python example15_uneven_distribution.py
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

expr = "ij,jk->ik"

# The global extents of the modes of 'expr'. Mode k is the uneven one: 10 elements in blocks
# of 4 are split by 4 processes into 4, 4, 2 and 0 elements. Modes i and j are even: mode i
# is partitioned in whole blocks, so every process holds 8 elements of it, and mode j is
# held in full by every process.
i, j, k = 8 * nranks, 8, 10

# Two distributions partitioning a single mode in cyclic blocks of 4 elements: 'dist_i'
# partitions mode 0 of 'a', 'dist_k' mode 1 of 'b' and of the result.
dist_i = BlockCyclic(ProcessGrid(shape=(nranks, 1)), block_sizes=(4, 4))
dist_k = BlockCyclic(ProcessGrid(shape=(1, nranks)), block_sizes=(4, 4))

a = np.random.rand(*dist_i.shape(rank, (i, j)))
# Mode k is the second mode of 'b', the fastest one in C layout, and it is uneven: the
# stride of mode j would differ between the processes (and cuTENSORMp doesn't support
# this for non-compact-Fortran layouts). Use compact Fortran layout instead, which
# also happens to avoid differing strides in this example.
b = np.asfortranarray(np.random.rand(*dist_k.shape(rank, (j, k))))

result = nvmath.distributed.tensor.binary_contraction(expr, a, b, distributions=[dist_i, dist_k, dist_k])

# The result is partitioned on the same uneven mode k, so the default result_layout="auto"
# cannot use the optimized layout here: that one is C layout, whose stride of mode i is the
# local extent of k and thus differs between the processes. It falls back to a column-major
# result instead, which is compact Fortran on every process whatever the local extents, and
# logs a warning about it.
result_strides = [s // result.itemsize for s in result.strides]
print(f"[{rank}] local shapes {a.shape}, {b.shape}, {result.shape}, result strides in elements {result_strides}")

# No synchronization is needed for CPU operands, since the execution always blocks.

# The result is the part of the global result owned by this process: the whole of mode i and
# its own part of mode k, which is empty on the last process of the run above.
assert result.shape == dist_k.shape(rank, (i, k))

if rank == 0:
    print(f"Input type = {type(a), type(b)}, contraction result type = {type(result)}")
