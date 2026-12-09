# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates the use of qualifiers to specify the operators for the operands
in a distributed binary tensor contraction operation. cuTENSORMp up to and including 2.9
supports only the conjugate operator for complex operands.

The qualifiers are given as an array with one entry per operand, plus one extra entry for
the operand to be added to the result (the addend c below). Since this is a binary
contraction, the array has three entries. Note that cuTENSORMp only accepts the identity
operator for the addend.

In this example, the inputs as well as the result are CuPy ndarrays.

The global operation performed in this example is:

    result[i,j,m,n] = sum over k and l of a[i,j,k,l] * conj(b[k,l,m,n]) + c[i,j,m,n]

$ mpiexec -n 4 python example07_qualifiers.py
"""

import cupy as cp
import numpy as np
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
a = cp.random.rand(*a_shape) + 1j * cp.random.rand(*a_shape)
b = cp.random.rand(*b_shape) + 1j * cp.random.rand(*b_shape)
c = cp.random.rand(*c_shape) + 1j * cp.random.rand(*c_shape)

# Create an array of qualifiers (of length # of operands plus one, for the operand to be
# added) with the default identity operator.
qualifiers = np.full(3, nvmath.distributed.tensor.Operator.OP_IDENTITY, dtype=nvmath.distributed.tensor.tensor_qualifiers_dtype)
# Set the qualifier for operand b to conjugate.
qualifiers[1] = nvmath.distributed.tensor.Operator.OP_CONJ

# result[i,j,m,n] = \sum_{k,l} a[i,j,k,l] * b[k,l,m,n].conj() + c[i,j,m,n]
result = nvmath.distributed.tensor.binary_contraction(
    expr, a, b, c=c, distributions=distributions, qualifiers=qualifiers, beta=1
)

# Synchronize the default stream, since by default the execution is non-blocking for GPU
# operands.
cp.cuda.get_current_stream().synchronize()

assert result.shape == distribution.shape(rank, c_global_shape)

if rank == 0:
    print(f"Input type = {type(a), type(b), type(c)}, contraction result type = {type(result)}")
