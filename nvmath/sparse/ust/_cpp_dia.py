# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This module defines C++ source code for the DIA kernel used by the UST.
"""

__all__ = []

cpp_diai_kernel = """
extern "C" __global__ void matmul_kernel(
    const POS* __restrict__ pos0,
    const CRD* __restrict__ diags,
    const VAL* __restrict__ A,
    const VAL *__restrict__ B,
    VAL *__restrict__ C,
    unsigned long m,
    unsigned long n,
    unsigned long l0,
    unsigned long l1) {
  const unsigned long tidx = threadIdx.x;
  const unsigned long bidx = blockIdx.x;
  const unsigned long i = bidx * blockDim.x + tidx;
  if (i < m) {
    CTP acc = 0;
    const POS numDiags = pos0[1];
    for (unsigned long d = 0, di = i; d < numDiags; d++, di += m) {
      const long o = diags[d];
      const long j = i + o;
      if (0 <= j && j < static_cast<long>(n)) {
        acc += prolog_a(static_cast<CTP>(A[di])) *
               prolog_b(static_cast<CTP>(B[j]));
      }
    }
    C[i] += static_cast<VAL>(acc);
  }
}
"""

cpp_diaic_kernel = """
extern "C" __global__ void matmul_kernel(
    const POS* __restrict__ pos0,
    const CRD* __restrict__ diags,
    const POS* __restrict__ pos1,
    const VAL* __restrict__ A,
    const VAL *__restrict__ B,
    VAL *__restrict__ C,
    unsigned long m,
    unsigned long n,
    unsigned long l0,
    unsigned long l1) {
  const unsigned long tidx = threadIdx.x;
  const unsigned long bidx = blockIdx.x;
  const unsigned long i = bidx * blockDim.x + tidx;
  if (i < m) {
    CTP acc = 0;
    const POS numDiags = pos0[1];
    for (unsigned long d = 0; d < numDiags; d++) {
      const long o = diags[d];
      const long j = i + o;
      if (0 <= j && j < static_cast<long>(n)) {
        const long di = pos1[d] + i;
        acc += prolog_a(static_cast<CTP>(A[di])) *
               prolog_b(static_cast<CTP>(B[j]));
      }
    }
    C[i] += static_cast<VAL>(acc);
  }
}
"""

cpp_diaj_kernel = """
extern "C" __global__ void matmul_kernel(
    const POS* __restrict__ pos0,
    const CRD* __restrict__ diags,
    const VAL* __restrict__ A,
    const VAL *__restrict__ B,
    VAL *__restrict__ C,
    unsigned long m,
    unsigned long n,
    unsigned long l0,
    unsigned long l1) {
  const unsigned long tidx = threadIdx.x;
  const unsigned long bidx = blockIdx.x;
  const unsigned long i = bidx * blockDim.x + tidx;
  if (i < m) {
    CTP acc = 0;
    const POS numDiags = pos0[1];
    for (unsigned long d = 0, di = 0; d < numDiags; d++, di += n) {
      const long o = diags[d];
      const long j = i + o;
      if (0 <= j && j < static_cast<long>(n)) {
        acc += static_cast<CTP>(prolog_a(A[di + j])) *
               static_cast<CTP>(prolog_b(B[j]));
      }
    }
    C[i] += static_cast<VAL>(acc);
  }
}
"""

cpp_diajc_kernel = """
extern "C" __global__ void matmul_kernel(
    const POS* __restrict__ pos0,
    const CRD* __restrict__ diags,
    const POS* __restrict__ pos1,
    const VAL* __restrict__ A,
    const VAL *__restrict__ B,
    VAL *__restrict__ C,
    unsigned long m,
    unsigned long n,
    unsigned long l0,
    unsigned long l1) {
  const unsigned long tidx = threadIdx.x;
  const unsigned long bidx = blockIdx.x;
  const unsigned long i = bidx * blockDim.x + tidx;
  if (i < m) {
    CTP acc = 0;
    const POS numDiags = pos0[1];
    for (unsigned long d = 0; d < numDiags; d++) {
      const long o = diags[d];
      const long j = i + o;
      if (0 <= j && j < static_cast<long>(n)) {
        const long dj = pos1[d] + j;
        acc += static_cast<CTP>(prolog_a(A[dj])) *
               static_cast<CTP>(prolog_b(B[j]));
      }
    }
    C[i] += static_cast<VAL>(acc);
  }
}
"""
