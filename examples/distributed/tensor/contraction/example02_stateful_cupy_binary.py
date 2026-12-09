# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates the use of stateful distributed binary tensor contraction
objects. Stateful objects amortize the cost of preparation across multiple executions.

In this example, the inputs as well as the result are CuPy ndarrays.

The global operation performed in this example is:

    result[i,j,m,n] = alpha * sum over k,l of a[i,j,k,l] * b[k,l,m,n] + beta * c[i,j,m,n]

$ mpiexec -n 4 python example02_stateful_cupy_binary.py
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

# Global extents of the modes of 'expr': 'a' has modes i, j, k, l; 'b' has modes k, l, m,
# n; and the addend c and the result have modes i, j, m, n. Only mode 0 is partitioned
# below, and its extent (48) is a multiple of 4 (the block size) times any number of
# processes in 1..4, so every operand has the same local shape on every process.
a_global_shape = (48, 4, 48, 4)
b_global_shape = (48, 4, 16, 16)
c_global_shape = (48, 4, 16, 16)

# Distribute the operands and the result with a block-cyclic distribution on a process
# grid of shape (nranks, 1, 1, 1): mode 0 of each operand is distributed across the
# processes in cyclic blocks of 4 elements, while the remaining modes are held in full by
# every process.
process_grid = ProcessGrid(shape=(nranks, 1, 1, 1))
distribution = BlockCyclic(process_grid, block_sizes=(4, 4, 4, 4))

# The distribution of each operand, followed by the distribution of the result. When the
# addend c is specified, its distribution also distributes the result.
distributions = [distribution, distribution, distribution]

# Each process creates the partition of each global operand that it owns.
a = cp.random.rand(*distribution.shape(rank, a_global_shape))
b = cp.random.rand(*distribution.shape(rank, b_global_shape))
c = cp.random.rand(*distribution.shape(rank, c_global_shape))

alpha, beta = 0.3, 0.9

# result[i,j,m,n] = \sum_{k,l} alpha * a[i,j,k,l] * b[k,l,m,n] + beta * c[i,j,m,n]

# Create a stateful BinaryContraction object 'contraction'.
with nvmath.distributed.tensor.BinaryContraction(expr, a, b, c=c, distributions=distributions) as contraction:
    # Plan the contraction.
    contraction.plan()

    # Execute the contraction.
    result = contraction.execute(alpha=alpha, beta=beta)

    # Synchronize the default stream, since by default the execution is non-blocking for
    # GPU operands.
    cp.cuda.get_current_stream().synchronize()

    if rank == 0:
        print(f"Input type = {type(a)}, device = {a.device}")
        print(f"Contraction output type = {type(result)}, device = {result.device}")
    assert result.shape == distribution.shape(rank, c_global_shape)
