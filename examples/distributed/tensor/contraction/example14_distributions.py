# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates how the distributions of the operands and of the result of a
distributed binary tensor contraction are chosen independently of each other, and how that
choice determines the part of every global operand that each process must hold.

The einsum expression always describes the *global* operation, so the same contraction can
be run with many different combinations of distributions; what changes is the local data on
each process, and therefore the amount of data that must be exchanged between the processes
(cuTENSORMp selects its algorithm accordingly).

The same global contraction is run below with three combinations of distributions:

1. 'a', 'b' and the result are all partitioned on mode 0. Since mode 0 of 'b' is a
   contracted mode of the expression, the sum over that mode is carried out across the
   processes.
2. 'a' and the result are partitioned on mode 0, and 'b' is fully replicated (every process
   holds the whole of 'b', which is a good fit for a small operand that is already
   available on every process).
3. 'a' and 'b' are partitioned on mode 0, and the result is fully replicated, so every
   process ends up with the complete result (useful when the next operation needs it in
   full, and it avoids a subsequent redistribution).

The global operation performed in this example is:

    result[i,k] = sum over j of a[i,j] * b[j,k]

$ mpiexec -n 4 python example14_distributions.py
"""

import numpy as np
from cuda.core import system
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import BlockCyclic, FullyReplicated, ProcessGrid, redistribute

# Initialize nvmath.distributed.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
device_id = rank % system.get_num_devices()
# cuTENSORMp (used by nvmath.distributed.tensor) requires the NCCL communication backend.
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

expr = "ij,jk->ik"

# The global extents of the modes of 'expr'. The partitioned modes below are multiples of
# 4 times any number of processes in 1..4.
i, j, k = 48, 48, 48

# A block-cyclic distribution that partitions mode 0 across the processes.
row_wise_distribution = BlockCyclic(ProcessGrid(shape=(nranks, 1)), block_sizes=(4, 4))

# Create the global operands, identical on every process (they are small in this example).
# One shared seed makes the copies identical, required for a FullyReplicated operand.
# redistribute() is then used to get the local part for a given distribution.
rng = np.random.default_rng(0)
a_global = rng.random((i, j))
b_global = rng.random((j, k))

# Case 1: 'a', 'b' and the result are partitioned on mode 0.
dist_a, dist_b, dist_out = row_wise_distribution, row_wise_distribution, row_wise_distribution
a = redistribute(a_global, FullyReplicated(), dist_a)
b = redistribute(b_global, FullyReplicated(), dist_b)
print(f"[{rank}] Case 1: local shapes a={a.shape}, b={b.shape}, result={dist_out.shape(rank, (i, k))}")
result = nvmath.distributed.tensor.binary_contraction(expr, a, b, distributions=[dist_a, dist_b, dist_out])
assert result.shape == dist_out.shape(rank, (i, k))

# Case 2: 'a' and the result are partitioned on mode 0 and 'b' is fully replicated. Note
# that a replicated operand must hold identical data on every process.
dist_a, dist_b, dist_out = row_wise_distribution, FullyReplicated(), row_wise_distribution
a = redistribute(a_global, FullyReplicated(), dist_a)
b = b_global
print(f"[{rank}] Case 2: local shapes a={a.shape}, b={b.shape}, result={dist_out.shape(rank, (i, k))}")
result = nvmath.distributed.tensor.binary_contraction(expr, a, b, distributions=[dist_a, dist_b, dist_out])
assert result.shape == dist_out.shape(rank, (i, k))

# Case 3: 'a' and 'b' are partitioned on mode 0 and the result is fully replicated, so
# every process gets the whole result and no redistribution is needed to get it.
dist_a, dist_b, dist_out = row_wise_distribution, row_wise_distribution, FullyReplicated()
a = redistribute(a_global, FullyReplicated(), dist_a)
b = redistribute(b_global, FullyReplicated(), dist_b)
print(f"[{rank}] Case 3: local shapes a={a.shape}, b={b.shape}, result={dist_out.shape(rank, (i, k))}")
result = nvmath.distributed.tensor.binary_contraction(expr, a, b, distributions=[dist_a, dist_b, dist_out])

# No synchronization is needed for CPU operands, since the execution always blocks.
assert result.shape == (i, k)

if rank == 0:
    print(f"Input type = {type(a), type(b)}, contraction result type = {type(result)}")
