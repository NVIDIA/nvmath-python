# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates binary contraction with repeated modes in the output
("diagonal fill").

When the output subscript repeats a mode label (for example ``->iik``), the
contraction result is written only onto the matching diagonal of the provided
``out`` tensor; other elements are left unchanged. An explicit ``out`` operand
is required for this form.
"""

import cupy as cp
import numpy as np

import nvmath

# Contract A[i,j] * B[j,k] and write the rank-2 result onto the diagonal
# of a rank-3 output: out[i,i,k] += sum_j A[i,j] * B[j,k].
# Off-diagonal slices out[i,i',k] with i != i' are not modified.
expr = "ij,jk->iik"
m, n, p = 3, 4, 5

a = cp.random.rand(m, n)
b = cp.random.rand(n, p)
out = cp.random.rand(m, m, p)

try:
    tmp = cp.einsum("ij,jk->iik", a, b)
except Exception as e:
    print(f"CuPy einsum rejects repeated output labels with error: {e}")

# CuPy/NumPy einsum rejects repeated output labels, so build an equivalent reference
# by adding the standard "ij,jk->ik" result onto the diagonal of a copy of out.
result_ref = out.copy()
result_ref[np.arange(m), np.arange(m), :] += cp.einsum("ij,jk->ik", a, b)

# In-place update: out = contraction + beta * out, with only the diagonal filled.
result = nvmath.tensor.binary_contraction(expr, a, b, c=out, out=out, beta=1.0)

assert result is out
assert cp.allclose(result, result_ref)
print(f"Max abs difference vs reference: {float(cp.max(cp.abs(result_ref - out)))}")
