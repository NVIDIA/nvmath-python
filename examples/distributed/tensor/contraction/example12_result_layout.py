# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example demonstrates the result layout options for distributed binary tensor
contraction.

The contraction has low arithmetic intensity, so output memory access is a meaningful part
of the execution time. In this regime, choosing the strides of the *local* part of the
result can improve performance.

Note that cuTENSORMp requires the local strides of each operand, the result included, to be
either compact Fortran on every process, or explicit strides that are identical on all
processes. Since an optimized layout is derived from the local shape of the output, an
uneven distribution can yield per-process result strides that don't meet that requirement,
in which case result_layout="auto" falls back to a column-major result; see
example15_uneven_distribution.py for how an uneven distribution can change the local
strides of the operands and of the result. The distribution set below is even, so all the
processes hold the same local shape and the optimized layout is the same everywhere. With
no addend here, "auto" selects the optimized layout, so the first two rows below print the
same strides.

$ mpiexec -n 4 python example12_result_layout.py
"""

import cupy as cp
from cupyx.profiler import benchmark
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

# This hand-picked contraction has low arithmetic intensity: the only reduced mode, l, has
# extent 4, so the result is ~64x larger in bytes than both operands combined and the kernel
# is output-write bound. That makes it useful for comparing the performance impact of
# different result layouts.
expr = "ijkl,imkl->ijkm"

# Global extents of the modes of 'expr': 'a' has modes i, j, k, l; 'b' has modes i, m, k,
# l; and the result has modes i, j, k, m. Mode 0 is a free mode of every operand, and is
# partitioned, so it is a multiple of 4 times any number of processes in 1..4, which makes
# the local shape the same on every process.
a_global_shape = (96, 512, 4, 4)
b_global_shape = (96, 512, 4, 4)
distribution = BlockCyclic(ProcessGrid(shape=(nranks, 1, 1, 1)), block_sizes=(4, 4, 4, 4))
distributions = [distribution, distribution, distribution]

# Make the device assigned to this process the current one for all CuPy operations below.
cp.cuda.Device(device_id).use()

a = cp.random.rand(*distribution.shape(rank, a_global_shape), dtype=cp.float32)
b = cp.random.rand(*distribution.shape(rank, b_global_shape), dtype=cp.float32)

if rank == 0:
    print("Distributed binary contraction benchmark by result layout")
    print(f"Expression: {expr}, {a.shape=}, {b.shape=}, {nranks=}\n")

for result_layout in ("auto", "optimized", "C", "F"):
    with nvmath.distributed.tensor.BinaryContraction(
        expr, a, b, distributions=distributions, options={"result_layout": result_layout}
    ) as contraction:
        contraction.plan()
        r = contraction.execute()
        cp.cuda.get_current_stream().synchronize()

        result_strides = [s // r.itemsize for s in r.strides]

        timing = benchmark(contraction.execute, n_repeat=10)
        if rank == 0:
            print(f"{result_layout=}, {result_strides=}")
            print(f"{timing}")
