# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example demonstrates usage of epilogs.

Epilogs allow you to execute extra computations after the matrix multiplication in a single
fused kernel. In this example we'll use the GELU_BIAS epilog, which adds bias to the result
and applies the GELU function.

$ mpiexec -n 4 python example08_epilog_gelu_bias.py
"""

import cupy as cp
import numpy as np
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import Slab

# Initialize nvmath.distributed.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
device_id = rank % cp.cuda.runtime.getDeviceCount()
# cuBLASMp requires NCCL communication backend.
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

# Prepare sample input data.
m, n, k = 128, 256, 512

row_wise_distribution = Slab.X
col_wise_distribution = Slab.Y

with cp.cuda.Device(device_id):
    a = cp.random.rand(*row_wise_distribution.shape(rank, (k, m)))
    b = cp.random.rand(*col_wise_distribution.shape(rank, (n, k)))
    # We're going to use col_wise_distribution for the result, meaning that the result
    # will be partitioned on the n dimension, and so the bias vector is *not* partitioned
    # across processes (i.e. it's replicated).
    # See example08_epilog_bias.py for an example where the bias is partitioned
    # across processes.
    bias = np.random.rand(m, 1) if rank == 0 else np.empty((m, 1))
    comm.Bcast(bias)  # broadcast from rank 0 so every process has the same bias
    bias = cp.asarray(bias)

# Get a transposed view to obtain column-major memory layout. Note that this
# also changes the distribution of 'a' and 'b' (see example01 for more information).
a = a.T  # 'a' is now (m, k) with col_wise_distribution
b = b.T  # 'b' is now (k, n) with row_wise_distribution

# Distributions for 'a', 'b', and result matrix 'd'
distributions = [col_wise_distribution, row_wise_distribution, col_wise_distribution]

# Perform the multiplication with GELU_BIAS epilog.
epilog = nvmath.distributed.linalg.advanced.MatmulEpilog.GELU_BIAS
result = nvmath.distributed.linalg.advanced.matmul(
    a, b, distributions=distributions, epilog=epilog, epilog_inputs={"bias": bias}
)

# Synchronize the default stream, since by default the execution is non-blocking for GPU
# operands.
with cp.cuda.Device(device_id):
    cp.cuda.get_current_stream().synchronize()
if rank == 0:
    print(
        f"Inputs were of types {type(a)} and {type(b)}, the bias type is {type(bias)}, "
        f"and the result is of type {type(result)}."
    )
