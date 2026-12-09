# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates PyTorch lazy conjugation in a binary tensor contraction.

In PyTorch, ``b.conj()`` does not conjugate the data: it returns a view with the
conjugate bit set. nvmath-python honors this flag for the multiplicand operands of tensor
contractions, so the conjugation is applied by cuTENSOR without materializing a
conjugated copy of ``b``. This is equivalent to setting the ``OP_CONJ`` qualifier for
``b`` (see ``example08_qualifiers.py``).

Lazy conjugation is not supported for the addend ``c`` or the output ``out``; resolve
those with ``resolve_conj()`` first.

The inputs as well as the result are PyTorch tensors on the GPU.
"""

import torch

import nvmath

a = torch.rand(8, 8, 8, 8, dtype=torch.complex128, device="cuda")
b = torch.rand(8, 8, 8, 8, dtype=torch.complex128, device="cuda")

# A lazily conjugated view of b: no data is copied.
b_conj = b.conj()
print(f"Is b_conj lazily conjugated? {b_conj.is_conj()}")

# result[i,j,m,n] = \sum_{k,l} a[i,j,k,l] * b[k,l,m,n].conj()
result = nvmath.tensor.binary_contraction("ijkl,klmn->ijmn", a, b_conj)
reference = torch.einsum("ijkl,klmn->ijmn", a, b_conj)
assert torch.allclose(result, reference)
print("The result matches PyTorch.")
