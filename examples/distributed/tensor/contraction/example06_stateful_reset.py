# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates how to reset operands in stateful distributed tensor contraction
APIs, and reuse the object for multiple executions. This is needed when the memory space
of the operands is not accessible from the execution space, or if it's desired to bind new
(compatible) operands to the stateful object.

In this example, the inputs as well as the result are NumPy ndarrays.

NOTE: A new operand must be compatible with the one it replaces: same local shape, memory
layout, data type, package and memory space, and -- since distributions can only be
specified when the contraction object is created -- same distribution. See the
documentation of BinaryContraction.reset_operands() for the complete list of requirements.

The global operation performed in this example is:

    result[i,j,m,n] = sum over k and l of a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]

$ mpiexec -n 4 python example06_stateful_reset.py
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

expr = "ijkl,klmn->ijmn"

# Global extents of the modes of 'expr' (see example02 for the reasoning behind the
# partitioned mode's extent) and distribution of the operands and of the result. 'a' has
# modes i, j, k, l; 'b' has modes k, l, m, n; and the addend c and the result have modes
# i, j, m, n.
a_global_shape = (48, 4, 48, 4)
b_global_shape = (48, 4, 8, 8)
c_global_shape = (48, 4, 8, 8)
distribution = BlockCyclic(ProcessGrid(shape=(nranks, 1, 1, 1)), block_sizes=(4, 4, 4, 4))
distributions = [distribution, distribution, distribution]

a_shape = distribution.shape(rank, a_global_shape)
b_shape = distribution.shape(rank, b_global_shape)
c_shape = distribution.shape(rank, c_global_shape)

# Each process creates the partition of each global operand that it owns.
a = np.random.rand(*a_shape)
b = np.random.rand(*b_shape)
c = np.random.rand(*c_shape)

# New operands to reset the contraction object with.
A = np.random.rand(*a_shape)
B = np.random.rand(*b_shape)
C = np.random.rand(*c_shape)

# result[i,j,m,n] = \sum_{k,l} a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]

# Create a stateful BinaryContraction object 'contraction'.
with nvmath.distributed.tensor.BinaryContraction(expr, a, b, c=c, distributions=distributions) as contraction:
    # Plan the contraction.
    contraction.plan()

    # Execute the contraction.
    result = contraction.execute(beta=1)
    assert result.shape == distribution.shape(rank, c_global_shape)

    # Reset the input operands with the new ones.
    contraction.reset_operands(a=A, b=B, c=C)

    # Re-execute the contraction with the updated input operands.
    result = contraction.execute(beta=1)

    # No synchronization is needed for CPU operands, since the execution always blocks.

if rank == 0:
    print(f"Input type = {type(A), type(B), type(C)}, contraction result type = {type(result)}")
