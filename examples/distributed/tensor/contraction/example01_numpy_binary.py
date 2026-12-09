# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example demonstrates basic distributed binary tensor contraction using NumPy
arrays, using the function-form API.

nvmath-python accepts operands from multiple frameworks. The result of each operation
is a tensor of the same framework that was used to pass the inputs, and is located in
the same memory space as the inputs. NumPy operands reside in CPU memory: they are
copied to the GPU transparently to run the computation with cuTENSORMp, and the result
is copied back to CPU memory.

The einsum expression always refers to the *global* operands. Each process passes only
the part of every operand that it owns -- as specified by `distributions` -- and gets
back the part of the global result that it owns.

The global operation performed in this example is:

    result[i,j,m,n] = sum over k and l of a[i,j,k,l] * b[k,l,m,n]

$ mpiexec -n 4 python example01_numpy_binary.py
"""

import numpy as np
from cuda.core import system
from mpi4py import MPI

import nvmath.distributed
from nvmath.distributed.distribution import FullyReplicated, Slab, redistribute

# Initialize nvmath.distributed.
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
device_id = rank % system.get_num_devices()
# cuTENSORMp (used by nvmath.distributed.tensor) requires the NCCL communication backend.
nvmath.distributed.initialize(device_id, comm, backends=["nccl"])

# Global extents of the modes of the einsum expression used below: 'a' has modes i, j, k,
# l; 'b' has modes k, l, m, n; and the addend c and the result have modes i, j, m, n.
a_global_shape = (48, 4, 48, 4)
b_global_shape = (48, 4, 16, 16)
c_global_shape = (48, 4, 16, 16)

# For simplicity, every operand here is partitioned on a single mode. Slab assigns one
# contiguous slab of that mode to each process; nvmath-python converts it to the
# BlockCyclic distribution required by cuTENSORMp. Distributed tensor contraction
# requires a block-cyclic (or compatible) distribution (BlockCyclic supports process
# grids on multiple dimensions and cyclic block sizes; see examples 13, 14 and 15).
dist_a = Slab.X  # 'a' is partitioned on mode 0 (i)
dist_b = Slab.X  # 'b' is partitioned on mode 0 (k)
dist_c = Slab.X  # 'c', and the result, are partitioned on mode 0 (i)

# Each process creates the partition of each global operand that it owns. The
# distribution.shape() method gives the shape of the partition a process holds.
a = np.random.rand(*dist_a.shape(rank, a_global_shape))
b = np.random.rand(*dist_b.shape(rank, b_global_shape))

# The distributions of the operands, and of the result, are given in the order of the
# einsum expression, followed by the distribution of the result.
distributions = [dist_a, dist_b, dist_c]

result = nvmath.distributed.tensor.binary_contraction("ijkl,klmn->ijmn", a, b, distributions=distributions)

# No synchronization is needed for CPU operands, since the execution always blocks.

# The result is a NumPy ndarray with the local shape that its distribution implies.
assert isinstance(result, np.ndarray)
assert result.shape == dist_c.shape(rank, c_global_shape)

# Optionally, users may scale the contraction result with a scale factor alpha,
# and/or add an additional operand c to the contraction result with a scale factor beta.

alpha, beta = 1.3, 0.7
c = np.random.rand(*dist_c.shape(rank, c_global_shape))

# result[i,j,m,n] = \sum_{k,l} alpha * a[i,j,k,l] * b[k,l,m,n] + beta * c[i,j,m,n]
# when c is specified for binary contraction, beta must be set.
result = nvmath.distributed.tensor.binary_contraction(
    "ijkl,klmn->ijmn", a, b, c=c, distributions=distributions, alpha=alpha, beta=beta
)
assert result.shape == dist_c.shape(rank, c_global_shape)

# To illustrate the difference between nvmath-python and NumPy einsum:
# nvmath-python performs the distributed contraction across multiple GPUs as a single
# `D = α·A·B + β·C` operation: all operands and scale factors are passed to cuTENSORMp,
# which fuses and overlaps the underlying compute and communication as appropriate, and
# writes the result without intermediate arrays. NumPy, in contrast, is limited to a single
# process and evaluates the same expression as several independent operations, each
# producing a temporary array.

# redistribute() gathers the global operands and the global result on every process, so
# that the einsum expression can be applied to the global operands.
a_global = redistribute(a, dist_a, FullyReplicated())
b_global = redistribute(b, dist_b, FullyReplicated())
c_global = redistribute(c, dist_c, FullyReplicated())
result_global = redistribute(result, dist_c, FullyReplicated())
assert np.allclose(result_global, alpha * np.einsum("ijkl,klmn->ijmn", a_global, b_global) + beta * c_global)

if rank == 0:
    print(f"Input type = {type(a), type(b)}, contraction result type = {type(result)}")
