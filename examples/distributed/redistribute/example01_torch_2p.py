# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates the use of function-form redistribution APIs with
PyTorch tensors.

The input as well as the result of the Redistribute operation are torch tensors, resulting
in effortless interoperability between nvmath-python and PyTorch.

In this example, given a 4x4 matrix which is initially distributed column-wise on two
processes, we redistribute it row-wise. This is illustrated below:

    0 0 | 1 1     0 0 1 1
    0 0 | 1 1  -> 0 0 1 1   P0
    0 0 | 1 1     -------
    0 0 | 1 1     0 0 1 1   P1
                  0 0 1 1
     P0   P1

where P0 and P1 refer to process 0 and 1, respectively. Initially, P0 holds the first
two columns and P1 the last two. After performing a redistribute operation, P0 holds the
first two rows and P1 the last two.

$ mpiexec -n 2 python example01_torch_2p.py
"""

import torch

# Initialize nvmath.distributed.
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import Slab

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
device_id = rank % torch.cuda.device_count()
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

assert nranks == 2, "This example requires two processes"

# Initialize the matrix on each process, as a torch tensor (on the GPU).

A = torch.empty((4, 2), device=device_id)

# Note that the tensor is allocated on the same device on which nvmath.distributed
# was initialized.
if rank == 0:
    print("Tensor A is on device", A.device)

# A is a torch tensor and can be operated on using in-place torch operations.
if rank == 0:
    # Initialize the sub-matrix on process 0.
    A[:] = torch.zeros((4, 2), device=device_id)
else:
    # Initialize the sub-matrix on process 1.
    A[:] = torch.ones((4, 2), device=device_id)

# Redistribute from column-wise to row-wise.
# The operation returns a new operand with its own memory buffer.
A_redistributed = nvmath.distributed.distribution.redistribute(A, Slab.Y, Slab.X)

# Synchronize the default stream
with torch.cuda.device(device_id):
    torch.cuda.default_stream().synchronize()

# The result is a torch 2D tensor, distributed row-wise:
# [0] A_redistributed:
# [[0. 0. 1. 1.]
#  [0. 0. 1. 1.]]
#
# [1] A_redistributed:
# [[0. 0. 1. 1.]
#  [0. 0. 1. 1.]]
print(f"[{rank}] A_redistributed:\n{A_redistributed}")
if rank == 0:
    print(f"Input type = {type(A)}, device = {A.device}")
    print(f"Redistribute output type = {type(A_redistributed)}, device = {A_redistributed.device}")
