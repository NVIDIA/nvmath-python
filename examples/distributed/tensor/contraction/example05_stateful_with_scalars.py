# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates the use of stateful distributed binary tensor contraction
objects with scalars.

Stateful objects allow users to reuse the same contraction object for multiple
executions with different sets of scalar parameters. In this example, the inputs as well
as the result are CuPy ndarrays.

The global operation performed in this example is:

    result[i,j,m,n] = alpha * sum over k,l of a[i,j,k,l] * b[k,l,m,n] + beta * c[i,j,m,n]

$ mpiexec -n 4 python example05_stateful_with_scalars.py
"""

import cupy as cp
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid

# Initialize nvmath.distributed.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
device_id = rank % cp.cuda.runtime.getDeviceCount()
# cuTENSORMp (used by nvmath.distributed.tensor) requires the NCCL communication backend.
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

# Make the device assigned to this process the current one for all CuPy operations below.
cp.cuda.Device(device_id).use()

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

# Each process creates the partition of each global operand that it owns.
a = cp.random.rand(*distribution.shape(rank, a_global_shape))
b = cp.random.rand(*distribution.shape(rank, b_global_shape))
c = cp.random.rand(*distribution.shape(rank, c_global_shape))

with nvmath.distributed.tensor.BinaryContraction(expr, a, b, c=c, distributions=distributions) as contraction:
    # Plan the contraction.
    contraction.plan()

    # Execute the contraction.
    # NOTE: when c is specified for binary contraction, beta must be set.

    # Case 1: alpha = 1.0 (default) and beta = 1.0 (must be set)
    # result[i,j,m,n] = \sum_{k,l} a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]
    result = contraction.execute(beta=1.0)

    # Case 2: alpha = 2 and beta = 0 (equivalent to c = 0)
    # result[i,j,m,n] = \sum_{k,l} alpha * a[i,j,k,l] * b[k,l,m,n]
    alpha, beta = 2, 0
    result = contraction.execute(alpha=alpha, beta=beta)
    # NOTE: If c is not provided during the initialization of the contraction object,
    #       beta does not need to be provided.

    # Case 3: alpha = 1.0 (default) and beta = 0.2
    # result[i,j,m,n] = \sum_{k,l} a[i,j,k,l] * b[k,l,m,n] + beta * c[i,j,m,n]
    beta = 0.2
    result = contraction.execute(beta=beta)

    # Case 4: alpha = 1.4 and beta = 0.5
    # result[i,j,m,n] = \sum_{k,l} alpha * a[i,j,k,l] * b[k,l,m,n] + beta * c[i,j,m,n]
    alpha, beta = 1.4, 0.5
    result = contraction.execute(alpha=alpha, beta=beta)

# The result of each execution is the local part of the global result.
assert result.shape == distribution.shape(rank, c_global_shape)

# Synchronize the default stream, since by default the execution is non-blocking for GPU
# operands.
cp.cuda.get_current_stream().synchronize()

if rank == 0:
    print(f"Input type = {type(a), type(b), type(c)}, contraction result type = {type(result)}")
