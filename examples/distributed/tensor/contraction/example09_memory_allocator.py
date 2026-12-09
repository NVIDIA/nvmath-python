# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
An example illustrating a user-provided memory allocator for a distributed binary tensor
contraction.

Every process uses its own allocator instance, bound to the device assigned to that
process by the nvmath.distributed runtime.

$ mpiexec -n 4 python example09_memory_allocator.py
"""

import cupy as cp
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid
from nvmath.memory import BaseCUDAMemoryManager, MemoryPointer


class RawCUDAMemoryManager(BaseCUDAMemoryManager):
    """
    A simple allocator using cudaMalloc and cudaFree, instead of CuPy's memory pool.
    """

    def __init__(self, device_id, rank):
        self.device_id = device_id
        self.rank = rank

    def memalloc(self, size):
        with cp.cuda.Device(self.device_id):
            device_ptr = cp.cuda.runtime.malloc(size)
        print(f"[{self.rank}] Allocated memory of size {size} bytes using {type(self).__name__}.")

        def create_finalizer():
            def finalizer():
                # NOTE: cudaFree is device synchronizing when freeing memory from cudaMalloc
                cp.cuda.runtime.free(device_ptr)
                print(f"[{self.rank}] Free'd allocated memory using {type(self).__name__}.")

            return finalizer

        return MemoryPointer(device_ptr, size, finalizer=create_finalizer())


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
b_global_shape = (48, 4, 16, 16)
c_global_shape = (48, 4, 16, 16)
distribution = BlockCyclic(ProcessGrid(shape=(nranks, 1, 1, 1)), block_sizes=(4, 4, 4, 4))
distributions = [distribution, distribution, distribution]

# Each process creates the partition of each global operand that it owns.
a = cp.random.rand(*distribution.shape(rank, a_global_shape))
b = cp.random.rand(*distribution.shape(rank, b_global_shape))
c = cp.random.rand(*distribution.shape(rank, c_global_shape))

# result[i,j,m,n] = \sum_{k,l} a[i,j,k,l] * b[k,l,m,n] + c[i,j,m,n]
result = nvmath.distributed.tensor.binary_contraction(
    expr,
    a,
    b,
    c=c,
    beta=1,
    distributions=distributions,
    options={"allocator": RawCUDAMemoryManager(device_id, rank)},
)

# Synchronize the default stream, since by default the execution is non-blocking for GPU
# operands. The workspaces allocated with the custom allocator above are released when the
# contraction object created inside binary_contraction() is destroyed.
cp.cuda.get_current_stream().synchronize()

assert result.shape == distribution.shape(rank, c_global_shape)

if rank == 0:
    print(f"Input type = {type(a), type(b), type(c)}, contraction result type = {type(result)}")
