# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates the use of multiple CUDA streams with the distributed tensor
contraction APIs.

Note that, like in the non-distributed case, it is the user's responsibility to order the
contraction with respect to the operations producing the operands and consuming the
result, on every process. In addition, all the processes must issue the contraction calls
in the same order, since these calls are collective.

$ mpiexec -n 4 python example08_streams.py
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

a = cp.random.rand(*a_shape)
b = cp.random.rand(*b_shape)
c = cp.random.rand(*c_shape)

# Create a CUDA stream to use for instantiating, planning, and first execution of a stateful
# BinaryContraction object 'contraction'.
s1 = cp.cuda.Stream()

# Create a stateful BinaryContraction object 'contraction' on stream s1.
with nvmath.distributed.tensor.BinaryContraction(
    expr, a, b, c=c, distributions=distributions, options={"blocking": "auto"}, stream=s1
) as contraction:
    # Plan the BinaryContraction on stream s1.
    contraction.plan(stream=s1)

    # Execute the BinaryContraction on stream s1.
    d = contraction.execute(beta=1, stream=s1)

    # Record an event on s1 for use later.
    e1 = s1.record()

    # Create a new stream on which the new operands for the second execution will be
    # filled.
    s2 = cp.cuda.Stream()

    # Fill the new operands on s2.
    with s2:
        a1 = cp.random.rand(*a_shape)
        b1 = cp.random.rand(*b_shape)
        c1 = cp.random.rand(*c_shape)

    # In the following blocks, we'll use stream s2 to perform subsequent operations. Note
    # that it's our responsibility as a user to ensure proper ordering, and we want to order
    # `reset_operands` after event e1 corresponding to the execute() call above.
    s2.wait_event(e1)

    # Alternatively, if we want to use stream s1 for subsequent operations (s2 only for
    # operand creation), we need to order `reset_operands` after the event for
    # cupy.random.rand on s2, e.g.: e2 = s2.record(); s1.wait_event(e2)

    # Set the new operands on stream s2.
    contraction.reset_operands(a=a1, b=b1, c=c1, stream=s2)

    # Execute the new BinaryContraction on stream s2.
    d = contraction.execute(beta=1, stream=s2)

    # Synchronize s2 at the end
    s2.synchronize()

print(f"[{rank}] Input type = {type(a1), type(b1), type(c1)}, contraction result type = {type(d)}")
