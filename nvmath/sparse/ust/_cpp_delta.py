# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This module defines C++ source code for the delta-compressed kernel used by the UST.

This kernel is based on the excellent work of Vladimir Macko and Vladimir Boza
presented in:
 [MACKO Blog](https://grizzlytech.dev/blog/macko-spmv)
 [MACKO Paper](https://arxiv.org/pdf/2511.13061)
"""

__all__ = []

cpp_delta_kernel = """
// MIT License
//
// Copyright (c) 2025 GrizzlyTech s.r.o.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

extern "C" __global__ void matmul_kernel(
  const POS* __restrict__ Apos,
  const CRD* __restrict__ Acrd,
  const VAL* __restrict__ Aval,
  const VAL* __restrict__ B,
  VAL* __restrict__ C,
  const unsigned long m,
  const unsigned long n,
  const unsigned long l0,
  const unsigned long l1) {

  assert(m == l0 and n == l1);

  const unsigned long lane = threadIdx.x & 31;
  const unsigned long row  = blockIdx.x * 32 + threadIdx.y;

  if (row >= m) {
    return;
  }

  const POS row_lo = Apos[row];
  const POS row_hi = Apos[row + 1];
  const POS row_al = row_lo - (row_lo & 7);

  int sum_deltas_in_row = 0;
  CTP acc = 0;

  // Perform all the warp operations (operating on "vectors" of length 8).
  for (int warp_row = row_al; warp_row < row_hi; warp_row += 32 * 8) {

    const int thread_row = warp_row + lane * 8;
    const unsigned int *Acrd_vec = reinterpret_cast<const unsigned int *>(Acrd);
    const float4       *Aval_vec = reinterpret_cast<const float4 *>(Aval);

    unsigned int deltas_raw = {0};
    float4 values_raw = {0, 0, 0, 0};
    if (thread_row < row_hi) {
      deltas_raw = Acrd_vec[thread_row / 8];
      values_raw = Aval_vec[thread_row / 8];
    }
    __half *values = reinterpret_cast<__half *>(&values_raw);

    // Zero out extra elements included at the left due to alignment. Note that
    // we do not bother with the extra elements included at the right.
#pragma unroll 8
    for (int i = 0; i < 8; i++) {
      const int idx = thread_row + i;
      if (idx < row_lo) {
        unsigned int delta_mask = ~(15 << (4 * i));
        deltas_raw &= delta_mask;
        values[i] = VAL();
      }
    }

    // Sum deltas locally.
    int sum_deltas = 0;
#pragma unroll 8
    for (int i = 0; i < 8; i++) {
      sum_deltas += int((deltas_raw >> (4 * i)) & 15);
    }

    // Sum deltas in warp.
    int tmp = sum_deltas;
    for (int offset = 1; offset <= 16; offset <<= 1) {
      int y = __shfl_up_sync(0xffffffff, tmp, offset);
      if (lane >= offset) {
        tmp += y;
      }
    }
    sum_deltas_in_row += (tmp - sum_deltas); // convert inclusive to exclusive sum

#pragma unroll 8
    for (int i = 0; i < 8; i++) {
      const int idx = thread_row + i;
      if (row_lo <= idx && idx < row_hi) {
        sum_deltas_in_row += int((deltas_raw >> (4 * i)) & 15);
        const int real_delta = sum_deltas_in_row + idx - row_lo;
        acc += __half2float(values[i]) * __half2float(B[real_delta]);
      }
    }

    sum_deltas_in_row = __shfl_sync(0xffffffff, sum_deltas_in_row, 31);

  } // end warp-loop

  // Accumulate row sum per warp. Only first thread in warp writes out.
  for (int offset = 16; offset >= 1; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffff, acc, offset);
  }
  if (lane == 0) {
    C[row] = __float2half(acc);
  }
}
"""
