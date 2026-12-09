# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates the use of a user-provided Python logger to observe the
computational details of a distributed binary tensor contraction operation.

The global operation performed in this example is:

    result[i,j,m,n] = sum over k and l of a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]

$ mpiexec -n 4 python example04_logging_user.py
"""

import logging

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

# Create and configure a user logger.
# Any of the features provided by the logging module can be used.
# The process rank is included in the logger name, since all processes share the same
# output.
logger = logging.getLogger(f"userlogger[{rank}]")
logging.getLogger().setLevel(logging.NOTSET)

# Create a console handler for the logger and set level.
handler = logging.StreamHandler()
handler.setLevel(logging.DEBUG)

# Create a formatter and associate with handler.
formatter = logging.Formatter("%(asctime)s %(name)-12s %(levelname)-8s %(message)s", datefmt="%m-%d %H:%M:%S")
handler.setFormatter(formatter)

# Associate handler with logger, resulting in a logger with the desired level, format, and
# console output.
logger.addHandler(handler)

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

a = cp.random.rand(*distribution.shape(rank, a_global_shape))
b = cp.random.rand(*distribution.shape(rank, b_global_shape))
c = cp.random.rand(*distribution.shape(rank, c_global_shape))

# result[i,j,m,n] = \sum_{k,l} a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]
result = nvmath.distributed.tensor.binary_contraction(
    expr, a, b, c=c, beta=1, distributions=distributions, options={"logger": logger}
)

# Synchronize the default stream, since by default the execution is non-blocking for GPU
# operands.
cp.cuda.get_current_stream().synchronize()

print(f"[{rank}] Input type = {type(a), type(b), type(c)}, contraction result type = {type(result)}")
