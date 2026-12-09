# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates how to write to a pre-allocated output array with stateful
distributed tensor contraction APIs.

Whenever `out` is used, its shape must be the local shape that the distribution of the
result implies on this process, and it must be in the same memory space and of the same
package and data type as the operands. As with any other operand, the distribution of the
result is fixed when the contraction object is created, so a new output buffer provided
with reset_operands() must have the same local shape, memory layout and distribution as
the original one.

$ mpiexec -n 4 python example11_stateful_output.py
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

a = cp.random.rand(*distribution.shape(rank, a_global_shape))
b = cp.random.rand(*distribution.shape(rank, b_global_shape))

# The output operand must have the local shape that the distribution of the result implies
# on this process.
out_shape = distribution.shape(rank, c_global_shape)

# Case I: writing to a pre-allocated output array
out_buffer = cp.empty(out_shape)
with nvmath.distributed.tensor.BinaryContraction(expr, a, b, out=out_buffer, distributions=distributions) as contraction:
    contraction.plan()
    # The result is the pre-allocated output buffer.
    assert contraction.execute() is out_buffer

# Case II: with in-place update, where the output tensor is the same as the addend operand c
c = cp.random.rand(*out_shape)
with nvmath.distributed.tensor.BinaryContraction(expr, a, b, c=c, out=c, distributions=distributions) as contraction:
    contraction.plan()
    # The result is the output buffer, updated in place.
    assert contraction.execute(beta=1) is c

# Case III: writing to a slice of a pre-allocated output array with in-place update. Note
# that the local strides of the slice must be the same on every process, which is the case
# here since the local shape of the result is the same on every process.
out_i, out_j, out_m, out_n = out_shape
full_tensor = cp.random.rand(out_i, 2 * out_j, 2 * out_m, 2 * out_n)
tensor_slice = full_tensor[:, :out_j, :out_m, :out_n]

with nvmath.distributed.tensor.BinaryContraction(
    expr, a, b, c=tensor_slice, out=tensor_slice, distributions=distributions
) as contraction:
    contraction.plan()
    # The result is the slice of the pre-allocated buffer, updated in place.
    assert contraction.execute(beta=1) is tensor_slice

# Case IV: resetting the target output operand to a different buffer.
# Note that the updated tensor must be compatible with the original tensor.
c = cp.random.rand(*out_shape)
out1 = cp.empty(out_shape)
out2 = cp.empty(out_shape)

with nvmath.distributed.tensor.BinaryContraction(expr, a, b, c=c, out=out1, distributions=distributions) as contraction:
    contraction.plan()

    alpha = 1.4
    beta = 0.7
    assert contraction.execute(alpha=alpha, beta=beta) is out1

    alpha = 0.5
    beta = 0.3
    contraction.reset_operands(a=a, b=b, c=c, out=out2)
    assert contraction.execute(alpha=alpha, beta=beta) is out2

# Synchronize the default stream, since by default the execution is non-blocking for GPU
# operands.
cp.cuda.get_current_stream().synchronize()

if rank == 0:
    print(f"Input type = {type(a), type(b)}, contraction result type = {type(out2)}")
