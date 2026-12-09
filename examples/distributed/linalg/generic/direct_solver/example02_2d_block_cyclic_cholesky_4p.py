# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Demonstrate the Cholesky block-size requirements with a 2D block-cyclic distribution.

For a Cholesky solve, 'a' must have square blocks: ``mb_a == nb_a``. The row block size
of 'b' must also match: ``mb_b == mb_a``. The column block size of 'b' is independent.
These are requirements on the distribution's blocks, in addition to 'a' being a square
matrix. LU only requires the matching row block sizes.

On a 2x2 process grid, we solve with ``8x8`` blocks for 'a' and ``8x4`` blocks for 'b'.
See ``example02_2d_block_cyclic_multi_rhs_4p.py`` for the ownership schematic.

In ``example01_cupy_cholesky.py``, Slab.X lets the solver satisfy these requirements
automatically. Explicit BlockCyclic distributions require compatible block sizes.

$ mpiexec -n 4 python example02_2d_block_cyclic_cholesky_4p.py
"""

import cupy as cp
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid
from nvmath.distributed.linalg import direct_solver

# The distributed direct solver uses the matrix qualifiers from nvmath.linalg.
from nvmath.linalg import FillMode, SymmetricMatrixQualifier

# Initialize nvmath.distributed.
# cuSOLVERMp requires the NCCL communication backend.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
assert nranks == 4, "This example requires 4 processes for a 2x2 process grid"
device_id = rank % cp.cuda.runtime.getDeviceCount()
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

# Make this rank's device current for all CuPy operations below.
cp.cuda.Device(device_id).use()

# Global square system: 'a' is (n, n), 'b' is (n, nrhs).
n = 128
nrhs = 16
dtype = cp.float64

# 2x2 column-major process grid:
# | 0 | 2 |
# | 1 | 3 |
process_grid = ProcessGrid(shape=(2, 2), layout=ProcessGrid.Layout.COL_MAJOR)
qualifiers = SymmetricMatrixQualifier.create(uplo=FillMode.LOWER, positive_definite=True)

# Use square 8x8 blocks for 'a' and rectangular 8x4 blocks for 'b'.
# This satisfies mb_a == nb_a == mb_b == 8, while nb_b remains 4.
a_distribution = BlockCyclic(process_grid, block_sizes=(8, 8))
b_distribution = BlockCyclic(process_grid, block_sizes=(8, 4))
a_shape = a_distribution.shape(rank, (n, n))
b_shape = b_distribution.shape(rank, (n, nrhs))

# Build the symmetric positive-definite matrix A = n * I + ones((n, n)).
# Every entry starts at 1; the global diagonal gets an additional n.
# With square blocks on this 2x2 grid, ranks 0 and 3 own all diagonal blocks.
# On those ranks, the global diagonal maps to the local array's diagonal.
a = cp.ones(a_shape, dtype=dtype, order="F")
process_row, process_col = rank % 2, rank // 2
if process_row == process_col:
    idx = cp.arange(a_shape[0])
    a[idx, idx] += n

rng = cp.random.default_rng(rank)
b = cp.asfortranarray(rng.random(b_shape, dtype=dtype))

x = direct_solver(a, b, distributions=[a_distribution, b_distribution], qualifiers=qualifiers)

cp.cuda.get_current_stream().synchronize()

# inplace_b defaults to True, so the solve wrote the solution into 'b'.
assert x is b, "with inplace_b=True (the default), direct_solver should return the same object as 'b'"
assert tuple(x.shape) == tuple(b_shape), f"rank {rank}: 'x' shape {tuple(x.shape)} != local 'b' shape {tuple(b_shape)}"
assert isinstance(x, cp.ndarray), f"solution 'x' should be a cupy.ndarray, got {type(x)}"

if rank == 0:
    print(f"Solved a {n}x{n} system via Cholesky with 8x8 blocks for 'a' and 8x4 blocks for 'b'.")
