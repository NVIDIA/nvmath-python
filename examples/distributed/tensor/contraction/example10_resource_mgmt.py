# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example shows how to manage memory resources used by stateful distributed tensor
contraction objects. This is useful when the tensor contraction operation needs a lot of
memory and calls to the execution method on a stateful object are interleaved with calls to
other operations (including another tensor contraction) also requiring a lot of memory.

In this example, two tensor contraction operations are performed in a loop in an
interleaved manner. We assume that the available device memory is large enough for only
one tensor contraction at a time. As in any distributed operation, all the processes must
interleave the two contractions in the same order.

$ mpiexec -n 4 python example10_resource_mgmt.py
"""

import logging

import cupy as cp
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid

# Turn on logging and set the level to DEBUG to print memory management messages.
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)-8s %(message)s", datefmt="%m-%d %H:%M:%S")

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
# n; and the result has modes i, j, m, n. Mode 0 of every operand is partitioned, so it
# is a multiple of 4 times any number of processes in 1..4, which makes the local shape
# of each operand the same on every process.
a_global_shape = (96, 8, 96, 8)
b_global_shape = (96, 8, 16, 16)
distribution = BlockCyclic(ProcessGrid(shape=(nranks, 1, 1, 1)), block_sizes=(4, 4, 4, 4))
distributions = [distribution, distribution, distribution]

a_shape = distribution.shape(rank, a_global_shape)
b_shape = distribution.shape(rank, b_global_shape)

a = cp.random.rand(*a_shape)
b = cp.random.rand(*b_shape)

A = cp.random.rand(*a_shape)
B = cp.random.rand(*b_shape)

# Create and prepare two BinaryContraction objects.
contraction1 = nvmath.distributed.tensor.BinaryContraction(expr, a, b, distributions=distributions)
contraction1.plan()

contraction2 = nvmath.distributed.tensor.BinaryContraction(expr, A, B, distributions=distributions)
contraction2.plan()

num_iter = 3
# Use the BinaryContraction objects as context managers so that internal library resources
# are properly cleaned up.
with contraction1, contraction2:
    for iteration in range(num_iter):
        print(f"[{rank}] Iteration {iteration}")
        # Perform the first contraction, and request that the workspace be released at the
        # end of the operation so that there is enough memory for the second one.
        contraction1.execute(release_workspace=True)

        # Update contraction1's operands for the next iteration.
        if iteration < num_iter - 1:
            a[:] = cp.random.rand(*a_shape)
            b[:] = cp.random.rand(*b_shape)

        # Perform the second contraction, and request that the workspace be released
        # at the end of the operation so that there is enough memory for the first
        # contraction in the next iteration.
        contraction2.execute(release_workspace=True)

        # Update contraction2's operands for the next iteration.
        if iteration < num_iter - 1:
            A[:] = cp.random.rand(*a_shape)
            B[:] = cp.random.rand(*b_shape)

        # Synchronize the default stream
        cp.cuda.get_current_stream().synchronize()
