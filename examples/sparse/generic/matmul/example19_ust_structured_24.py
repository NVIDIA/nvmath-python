# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example demonstrates SpMM (sparse matrix multiplication with a dense matrix) of the
form `c := alpha a @ b + beta c`, where `a` is a structured 2:4 UST.

Code generation is used to create a kernel in this example, and the generated code does
NOT use sparse tensor cores. See the related example with binary structured 2:4 UST in
`example19_ust_structured_binary_24.py` for the analogous dispatch version..

In this example, the operands are UST backed by torch tensors.
"""

import logging

import torch

import nvmath
from nvmath.sparse.ust import NamedFormats, Tensor

# The memory space (GPU ordinal or "cpu").
device_id = "cpu"

# The data type, and the problem size.
dtype = torch.float16
m, k, n = 128, 128, 64

# Create a dense torch tensor, and prune it to the 2:4 structure: in each group of four
# consecutive elements in a row, zero the two elements with the smallest magnitudes. Note
# that, unlike the binary conversion, the conversion to a regular 2:4 UST does not prune
# the data.
dense_a = torch.rand(m, k, dtype=dtype, device=device_id) - 0.5
strips = dense_a.view(m, k // 4, 4)
strips.scatter_(-1, strips.abs().topk(2, dim=-1, largest=False).indices, 0)

# View the pruned dense tensor as UST, and convert it to the 2:4 UST.
a = Tensor.from_package(dense_a)
a = a.convert(tensor_format=NamedFormats.Structured(2, 4))
print(f"a = \n{a}")

# Dense 'b' and 'c', viewed as UST objects.
b = torch.rand(k, n, dtype=dtype, device=device_id) - 0.5
c = torch.rand(m, n, dtype=dtype, device=device_id) - 0.5

# The reference result.
# Note that the code generation path requires beta = 1.
alpha, beta = 2.0, 1.0
reference = alpha * (dense_a @ b) + beta * c

b = Tensor.from_package(b)
c = Tensor.from_package(c)

# Turn on logging to check how the operation is performed (dispatch or codegen).
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s", datefmt="%m-%d %H:%M:%S")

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
torch.testing.assert_close(r, reference, rtol=2**-5, atol=2**-5)
print(f"c := {alpha} a @ b + {beta} c matches the reference, with shape {tuple(r.shape)}.")
