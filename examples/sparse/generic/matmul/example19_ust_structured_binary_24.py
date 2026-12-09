# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example demonstrates SpMM (sparse matrix multiplication with a dense matrix) of the
form `c := alpha a @ b + beta c`, where `a` is a binary structured 2:4 UST.

A binary 2:4 UST is dispatched to the cuSPARSELt library, which uses the sparse tensor
cores on supported devices . The operands must be on the GPU, the data type must be float16,
bfloat16 or float32 (float32 is computed as TF32), `a` must not be transposed, and batching
is not supported.

In this example, the operands are UST backed by torch tensors.
"""

import logging

import torch

import nvmath
from nvmath.sparse.ust import NamedFormats, Tensor

# The memory space (GPU ordinal).
device_id = 0

# The data type, and the problem size. Note that cuSPARSELt requires the extents to be
# multiples of 16.
dtype = torch.float16
m, k, n = 128, 128, 64

# Create a dense torch tensor and view it as UST.
a = torch.rand(m, k, dtype=dtype, device=device_id) - 0.5
a = Tensor.from_package(a)

# Convert the dense UST to the binary 2:4 UST. Note that this is NOT a view (zero-copy)
# operation since the representation changes during the conversion. With binary=True, the
# conversion prunes the dense tensor **in-place**. After pruning, the data is compressed
# in binary format for cuSPARSELt.
dense_a = a.to_package()
a = a.convert(tensor_format=NamedFormats.Structured(2, 4), binary=True)
print(f"a = \n{a}")

# Dense 'b' and 'c', viewed as UST objects.
b = torch.rand(k, n, dtype=dtype, device=device_id) - 0.5
c = torch.rand(m, n, dtype=dtype, device=device_id) - 0.5

# The reference result, computed using the pruned `a`.
alpha, beta = 2.0, 0.5
reference = alpha * (dense_a @ b) + beta * c

b = Tensor.from_package(b)
c = Tensor.from_package(c)

# Turn on logging to see what's happening under the hood.
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)-8s %(message)s", datefmt="%m-%d %H:%M:%S")

# Create a stateful object that specifies the operation c := alpha a @ b + beta c
with nvmath.sparse.Matmul(a, b, c, alpha=alpha, beta=beta) as mm:
    # Plan the SpMM operation. The planning needs to be done only
    # once for each problem specification.
    mm.plan()

    # Execute the operation.
    r = mm.execute()

    # The result `r` is `c` since the operation is in-place.
    assert r is c, "Error: the operation is not in-place."

# View the UST result as a torch tensor, and compare it against the reference.
r = r.to_package()
torch.testing.assert_close(r, reference, rtol=2**-5, atol=1e-2)
print(f"c := {alpha} a @ b + {beta} c matches the reference, with shape {tuple(r.shape)}.")
