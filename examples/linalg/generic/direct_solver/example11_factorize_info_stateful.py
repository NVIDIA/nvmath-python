# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example shows the stateful :class:`~nvmath.linalg.DirectSolver` API. The
returned :class:`~nvmath.linalg.FactorizeInfo` can be inspected with
``get_value`` or checked with ``raise_if_failed``.
Factorization and solve use the current CuPy stream, while status is checked
on a separate stream. Users are responsible for establishing the required
cross-stream ordering.

Operands are real ``float64`` CuPy arrays on the GPU.
"""

import cupy as cp

import nvmath.linalg as la

n = 8
nrhs = 2

rng = cp.random.default_rng(0)
a = rng.standard_normal((n, n), dtype=cp.float64) + (n + 1) * cp.eye(n, dtype=cp.float64)
b = cp.ones((n, nrhs), dtype=cp.float64)

# When no stream is specified, all operations will use CuPy's current stream.
execute_stream = cp.cuda.get_current_stream()

# Create a separate nonblocking stream for status retrieval.
status_stream = cp.cuda.Stream(non_blocking=True)

with la.DirectSolver(a, b) as solver:
    solver.plan()
    info = solver.factorize()  # equivalent to solver.factorize(stream=execute_stream)

    # Record an event immediately after factorization to establish cross-stream ordering.
    factorize_event = execute_stream.record()

    x = solver.solve()

    # Although status is checked after solve is enqueued, the status stream waits
    # only for factorization.
    status_stream.wait_event(factorize_event)
    info.raise_if_failed(stream=status_stream)

    # The status is now cached, so get_value() returns immediately.
    print(f"Factorization info: {info.get_value()}")

print(x)
print(f"Inputs were of types {type(a)} and {type(b)}; result type is {type(x)}.")
assert isinstance(x, cp.ndarray)
assert isinstance(info, la.FactorizeInfo)

cp.testing.assert_allclose(a @ x, b, rtol=1e-4, atol=1e-5)
