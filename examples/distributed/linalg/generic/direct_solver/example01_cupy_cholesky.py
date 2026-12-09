# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Solve a symmetric positive-definite system ``a @ x = b`` via
:func:`~nvmath.distributed.linalg.direct_solver`, using CuPy operands on the GPU.
This is the Cholesky counterpart of ``example01_cupy.py``.

A symmetric positive-definite qualifier selects Cholesky, which reads only the lower
triangle of 'a' and treats the matrix as its symmetric completion. We store random
values in the lower triangle, add n to the diagonal, and leave the upper triangle as
NaNs to illustrate that it is ignored.

$ mpiexec -n 4 python example01_cupy_cholesky.py
"""

import cupy as cp
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import Slab
from nvmath.distributed.linalg import direct_solver

# The distributed direct solver uses the matrix qualifiers from nvmath.linalg.
from nvmath.linalg import FillMode, SymmetricMatrixQualifier

# Initialize nvmath.distributed.
# cuSOLVERMp requires the NCCL communication backend.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
device_id = rank % cp.cuda.runtime.getDeviceCount()
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

# Make this rank's device current for all CuPy operations below.
cp.cuda.Device(device_id).use()

# Global square system: 'a' is (n, n), 'b' is (n, nrhs).
n = 256
nrhs = 8
dtype = cp.float64  # see docs for supported dtypes
assert n % nranks == 0, "for simplicity this example requires n divisible by the process count"
local_n = n // nranks

# Both 'a' and 'b' use a Slab.X distribution, which is a special case of
# the 2D block-cyclic distribution: each process owns a contiguous row block of the
# global tensor (process r owns rows [r * local_n : (r + 1) * local_n)).
# Slab.X is used here for simplicity, but it is generally not the most performant choice.
# cuSOLVERMp is designed around a 2D block-cyclic distribution of 'a' which balances the
# factorization work across processes; see example02_2d_block_cyclic_cholesky_4p.py.
distributions = [Slab.X, Slab.X]

# Each rank constructs its own local row slab directly.
# Seeding for reproducibility. Column-major layout is required by cuSOLVERMp.
rng = cp.random.default_rng(rank)
a = cp.full((local_n, n), cp.nan, dtype=dtype, order="F")

# Local row k belongs to global row rank * local_n + k.
# Fill only entries on or below the GLOBAL diagonal while
# entries above it stay NaN.
local_rows = cp.arange(local_n)
global_rows = rank * local_n + local_rows
global_cols = cp.arange(n)
lower_triangle = global_cols[None, :] <= global_rows[:, None]
a[lower_triangle] = rng.random((local_n, n))[lower_triangle]

# Add n to each diagonal entry. Reflecting the lower triangle across the diagonal
# defines a symmetric matrix with off-diagonal entries in [0, 1) and diagonal >= n.
# It is strictly diagonally dominant with a positive diagonal, hence positive definite.
a[local_rows, global_rows] += n

b = rng.random((local_n, nrhs)).astype(dtype, order="F")

# Select Cholesky and tell the solver to use the lower triangle.
qualifiers = SymmetricMatrixQualifier.create(uplo=FillMode.LOWER, positive_definite=True)
x = direct_solver(a, b, distributions=distributions, qualifiers=qualifiers)

# Synchronize the default stream, since execution may be non-blocking for GPU operands.
cp.cuda.get_current_stream().synchronize()

# inplace_b defaults to True, so the solve wrote the solution into 'b'
assert x is b, "with inplace_b=True (the default), direct_solver should return the same object as 'b'"
assert tuple(x.shape) == tuple(b.shape), f"solution 'x' shape {tuple(x.shape)} should match 'b' shape {tuple(b.shape)}"
assert isinstance(x, cp.ndarray), f"solution 'x' should be a cupy.ndarray, got {type(x)}"

# The NaNs in the ignored upper triangle should not propagate into the solution.
assert not bool(cp.isnan(b).any()), "solution in 'b' should not contain NaNs"

if rank == 0:
    print(f"Solved a {n}x{n} system via Cholesky with {nrhs} right-hand side(s) across {nranks} process(es).")
    print(f"Inputs were of types {type(a)} and {type(b)}; result type is {type(x)}.")
