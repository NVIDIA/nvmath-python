# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates the use of inplace update of input operands in stateful
distributed tensor contraction APIs.

In this example, the inputs as well as the result are CuPy ndarrays.

NOTE: The operands should be updated inplace only when they are in a memory space that is
accessible from the execution space. In this case, the operands reside on the GPU while the
execution also happens on the GPU.

Also note that an inplace update keeps the distribution of each operand unchanged: only the
data owned by each process changes, so no data movement is needed to update the operands.

The global operation performed in this example is:

    result[i,j,m,n] = sum over k and l of a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]

$ mpiexec -n 4 python example06_stateful_inplace.py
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

a_shape = distribution.shape(rank, a_global_shape)
b_shape = distribution.shape(rank, b_global_shape)
c_shape = distribution.shape(rank, c_global_shape)

# Each process creates the partition of each global operand that it owns.
a = cp.random.rand(*a_shape)
b = cp.random.rand(*b_shape)
c = cp.random.rand(*c_shape)

# New local data for the inplace update below.
A = cp.random.rand(*a_shape)
B = cp.random.rand(*b_shape)
C = cp.random.rand(*c_shape)

# result[i,j,m,n] = \sum_{k,l} a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]

# Create a stateful BinaryContraction object 'contraction'.
with nvmath.distributed.tensor.BinaryContraction(expr, a, b, c=c, distributions=distributions) as contraction:
    # Plan the contraction.
    contraction.plan()

    # Execute the contraction.
    result = contraction.execute(beta=1)
    assert result.shape == distribution.shape(rank, c_global_shape)
    cp.cuda.get_current_stream().synchronize()

    # Inplace update the input operands 'a,b,c'.
    a[:] = A
    b[:] = B
    c[:] = C

    # Re-execute the contraction with the updated input operands.
    result = contraction.execute(beta=1)
    cp.cuda.get_current_stream().synchronize()

if rank == 0:
    print(f"Input type = {type(a), type(b), type(c)}, contraction result type = {type(result)}")
