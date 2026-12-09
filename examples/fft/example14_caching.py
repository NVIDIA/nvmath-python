# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Example showing how to reuse cached FFT objects for repeated computation.

Part 1 demonstrates basic caching: the same problem specification with
different operands reuses a planned object, while a different specification
triggers a cache miss.

Part 2 shows that operands with rearranged batch dimensions, such as (2, 3, 64)
and (3, 2, 64), can share a planned object for a 1-D FFT on the last axis.

Part 3 shows that the same FFTs along different axes can share a planned
object: x along axis 1 and x.T along axis 0.

Part 4 combines Parts 2 and 3: (64, 256) along axis 1 and (8, 8, 256) along
axis 2.

The cached implementation is provided in `caching.py`.
"""

import logging

import cupy as cp
from caching import FFTCache
from caching import fft as cached_fft

import nvmath

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s", datefmt="%m-%d %H:%M:%S")

stream = cp.cuda.get_current_stream()
cache = FFTCache()

# ---------------------------------------------------------------------------
# Part 1 — basic caching: same shape, different data
# ---------------------------------------------------------------------------

shape = 512, 256, 512
axes = 0, 1

a = cp.random.rand(*shape, dtype=cp.float64) + 1j * cp.random.rand(*shape, dtype=cp.float64)

r = cached_fft(a, axes=axes, cache=cache, stream=stream)

a[:] = 2 * a

# Cache HIT — the operand has the same layout (shape, strides, and data type) and axes as
# in the previous call, so the key matches and the planned object is reused.
r = cached_fft(a, axes=axes, cache=cache, stream=stream)

# Cache MISS — a different FFT (1-D along axis 2 instead of 2-D along axes 0 and 1), so the
# key differs and a new object is created and cached.
r = cached_fft(a, axes=(2,), cache=cache, stream=stream)

stream.synchronize()
print(f"Input type = {type(a)}, device = {a.device}")
print(f"FFT output type = {type(r)}, device = {r.device}")

# ---------------------------------------------------------------------------
# Part 2 — rearranged batch dimensions but matching FFT key
# ---------------------------------------------------------------------------

axes2 = (2,)

a2 = cp.random.rand(2, 3, 64, dtype=cp.float64) + 1j * cp.random.rand(2, 3, 64, dtype=cp.float64)
b2 = cp.random.rand(3, 2, 64, dtype=cp.float64) + 1j * cp.random.rand(3, 2, 64, dtype=cp.float64)

# a2 and b2 hold the same 6 FFTs of length 64, laid out the same way in memory. Only the
# batch shape differs, which the plan does not depend on.
key_a = nvmath.fft.FFT.create_key(a2, axes=axes2)
key_b = nvmath.fft.FFT.create_key(b2, axes=axes2)
assert key_a == key_b, "Expected matching FFT keys for rearranged batch dimensions"

# Cache MISS — new FFT size, creates and plans a new object.
r_a = cached_fft(a2, axes=axes2, cache=cache, stream=stream)

# Cache HIT — reuses the planned object via reset_operand.
r_b = cached_fft(b2, axes=axes2, cache=cache, stream=stream)

stream.synchronize()
print(f"Operand a2: shape={a2.shape}  ->  result shape={r_a.shape}")
print(f"Operand b2: shape={b2.shape}  ->  result shape={r_b.shape}")

ref_a = cp.fft.fftn(a2, axes=axes2)
ref_b = cp.fft.fftn(b2, axes=axes2)
assert cp.allclose(r_a, ref_a)
assert cp.allclose(r_b, ref_b)

# ---------------------------------------------------------------------------
# Part 3 — same FFTs along different axes
# ---------------------------------------------------------------------------

x = cp.random.rand(64, 128, dtype=cp.float64) + 1j * cp.random.rand(64, 128, dtype=cp.float64)

# Along axis 0, x.T reads the rows of x: the same FFTs on the same memory as x along
# axis 1.
key_x = nvmath.fft.FFT.create_key(x, axes=(1,))
key_xt = nvmath.fft.FFT.create_key(x.T, axes=(0,))
assert key_x == key_xt, "Expected matching FFT keys for x along axis 1 and x.T along axis 0"

# Cache MISS — new FFT size, creates and plans a new object.
r_x = cached_fft(x, axes=(1,), cache=cache, stream=stream)
num_planned = len(cache)

# Cache HIT — x.T along axis 0 reuses the plan for x along axis 1.
r_xt = cached_fft(x.T, axes=(0,), cache=cache, stream=stream)
assert len(cache) == num_planned, "Expected x.T along axis 0 to reuse the plan for x along axis 1"

stream.synchronize()
print(f"Operand x along axis 1: shape={x.shape}  ->  result shape={r_x.shape}")
print(f"Operand x.T along axis 0: shape={x.T.shape}  ->  result shape={r_xt.shape}")

ref_x = cp.fft.fftn(x, axes=(1,))
ref_xt = cp.fft.fftn(x.T, axes=(0,))
assert cp.allclose(r_x, ref_x)
assert cp.allclose(r_xt, ref_xt)

# ---------------------------------------------------------------------------
# Part 4 — batched FFTs with a different batch rank
# ---------------------------------------------------------------------------

a = cp.random.rand(64, 256, dtype=cp.float64) + 1j * cp.random.rand(64, 256, dtype=cp.float64)
b = cp.random.rand(8, 8, 256, dtype=cp.float64) + 1j * cp.random.rand(8, 8, 256, dtype=cp.float64)

# a and b hold the same 64 FFTs of length 256, laid out the same way in memory. As in
# Part 2 only the batch shape differs; here its rank, and so the FFT axis, changes too.
key_a = nvmath.fft.FFT.create_key(a, axes=(1,))
key_b = nvmath.fft.FFT.create_key(b, axes=(2,))
assert key_a == key_b, "Expected matching FFT keys for the (64, 256) and (8, 8, 256) operands"

# Cache MISS — new FFT size, creates and plans a new object.
r_a = cached_fft(a, axes=(1,), cache=cache, stream=stream)
num_planned = len(cache)

# Cache HIT — b along axis 2 reuses the plan for a along axis 1.
r_b = cached_fft(b, axes=(2,), cache=cache, stream=stream)
assert len(cache) == num_planned, "Expected the (8, 8, 256) operand to reuse the plan for the (64, 256) one"

stream.synchronize()
print(f"Operand a along axis 1: shape={a.shape}  ->  result shape={r_a.shape}")
print(f"Operand b along axis 2: shape={b.shape}  ->  result shape={r_b.shape}")

ref_a = cp.fft.fftn(a, axes=(1,))
ref_b = cp.fft.fftn(b, axes=(2,))
assert cp.allclose(r_a, ref_a)
assert cp.allclose(r_b, ref_b)

# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

cache.free()
