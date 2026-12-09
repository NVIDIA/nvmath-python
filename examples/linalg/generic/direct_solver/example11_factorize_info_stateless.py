# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example shows :func:`~nvmath.linalg.direct_solver` with ``return_info=True``.
Besides the solution ``x``, the call returns a :class:`~nvmath.linalg.FactorizeInfo`
object describing the factorization status.

Operands are real ``float64`` CuPy arrays on the GPU.
"""

import cupy as cp

import nvmath.linalg as la

n = 8
nrhs = 2

rng = cp.random.default_rng(0)
a = rng.standard_normal((n, n), dtype=cp.float64) + (n + 1) * cp.eye(n, dtype=cp.float64)
b = cp.ones((n, nrhs), dtype=cp.float64)

# Solve a @ x = b and also retrieve factorization info.
x, info = la.direct_solver(a, b, return_info=True)

# return_info=True does not force synchronization. Accessing the status may block.
print(f"Factorization info: {info.get_value()}")
info.raise_if_failed()

cp.cuda.get_current_stream().synchronize()

print(x)
print(f"Inputs were of types {type(a)} and {type(b)}; result type is {type(x)}.")
assert isinstance(x, cp.ndarray)
assert isinstance(info, la.FactorizeInfo)

cp.testing.assert_allclose(a @ x, b, rtol=1e-4, atol=1e-5)
