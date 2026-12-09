# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates how to specify options to a distributed binary tensor
contraction operation.

In this example, we'll use NumPy ndarrays as input, and we'll look at two equivalent
ways to specify the compute type and the memory limit.

The global operation performed in this example is:

    result[i,j,m,n] = sum over k and l of a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]

$ mpiexec -n 4 python example03_options.py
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
b_global_shape = (48, 4, 16, 16)
c_global_shape = (48, 4, 16, 16)
distribution = BlockCyclic(ProcessGrid(shape=(nranks, 1, 1, 1)), block_sizes=(4, 4, 4, 4))
distributions = [distribution, distribution, distribution]

a = np.random.rand(*distribution.shape(rank, a_global_shape)).astype(np.float32)
b = np.random.rand(*distribution.shape(rank, b_global_shape)).astype(np.float32)
c = np.random.rand(*distribution.shape(rank, c_global_shape)).astype(np.float32)

# Tip: use help(nvmath.distributed.tensor.ContractionOptions) to see the available options
# and help(nvmath.distributed.tensor.ComputeDesc) to see the available compute types.

# Alternative #1 for specifying options: using the ContractionOptions class.
options = nvmath.distributed.tensor.ContractionOptions(
    compute_type=nvmath.distributed.tensor.ComputeDesc.COMPUTE_32F(), memory_limit="1GB"
)
result = nvmath.distributed.tensor.binary_contraction(expr, a, b, c=c, beta=1, distributions=distributions, options=options)

# Alternative #2 for specifying options: using a dict. The two alternatives are entirely
# equivalent.
options = {"compute_type": nvmath.distributed.tensor.ComputeDesc.COMPUTE_32F(), "memory_limit": "1GB"}
result = nvmath.distributed.tensor.binary_contraction(expr, a, b, c=c, beta=1, distributions=distributions, options=options)

# No synchronization is needed for CPU operands, since the execution always blocks.

if rank == 0:
    print(f"Inputs were of types {type(a)} and {type(b)} and the result is of type {type(result)}.")
    print(f"Inputs were of data types {a.dtype} and {b.dtype} and the result is of data type {result.dtype}.")
