# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for SpMM with a Delta UST: regular (any width and dtype) and binary (bit-packed,
currently Delta4 with fp16 for SpMV only), for both host and device operands.
"""

import pytest

from nvmath.sparse.generic import Matmul
from nvmath.sparse.ust import NamedFormats, Tensor

from ...utils.common_axes import DType, Framework, OperandPlacement, SparseArrayType
from .utils.data_helpers import (
    calculate_reference,
    compare_results,
    create_random_dense_matrix,
    create_random_sparse_matrix,
    create_zero_dense_matrix,
)


def _spmm(bits, binary, dtype, operand_placement, spmv, m=64, k=300, n=8, seed=0):
    """Runs the SpMM with a Delta UST, and returns the result and the reference."""
    n = 1 if spmv else n
    # The low density gives wide column gaps, so small delta widths need padding entries.
    A = create_random_sparse_matrix(Framework.torch, operand_placement, SparseArrayType.CSR, m, k, 0.02, dtype, seed)
    b = create_random_dense_matrix(Framework.torch, operand_placement, k, n, dtype, seed + 1)
    c = create_zero_dense_matrix(Framework.torch, operand_placement, m, n, dtype)
    if spmv:
        b, c = b.reshape(k), c.reshape(m)
    reference = calculate_reference(A, b, c, dtype)

    A_u = Tensor.from_package(A).convert(tensor_format=NamedFormats.DELTA(bits), binary=binary)
    with Matmul(A_u, Tensor.from_package(b), Tensor.from_package(c)) as mm:
        mm.plan()
        mm.execute()
    return c, reference


@pytest.mark.parametrize("operand_placement", [OperandPlacement.host, OperandPlacement.device])
@pytest.mark.parametrize("spmv", [True, False])
@pytest.mark.parametrize("dtype", [DType.float16, DType.float32, DType.float64, DType.complex64])
@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_delta(bits, dtype, spmv, operand_placement):
    pytest.importorskip("torch")

    c, reference = _spmm(bits, False, dtype, operand_placement, spmv)
    compare_results(c, reference, dtype)


@pytest.mark.skipif(Framework.scipy not in Framework.enabled(), reason="SciPy is required for this test")
@pytest.mark.parametrize("spmv", [True, False])
@pytest.mark.parametrize("dtype", [DType.float32, DType.complex64])
@pytest.mark.parametrize("bits", [2, 8])
def test_delta_scipy_cpu(bits, dtype, spmv):
    # SciPy CSR with NumPy b and c.
    m, k, n = 64, 300, 1 if spmv else 8
    host = OperandPlacement.host
    A = create_random_sparse_matrix(Framework.scipy, host, SparseArrayType.CSR, m, k, 0.02, dtype, seed=0)
    b = create_random_dense_matrix(Framework.numpy, host, k, n, dtype, seed=1)
    c = create_zero_dense_matrix(Framework.numpy, host, m, n, dtype)
    if spmv:
        b, c = b.reshape(k), c.reshape(m)
    reference = calculate_reference(A, b, c, dtype)

    A_u = Tensor.from_package(A).convert(tensor_format=NamedFormats.DELTA(bits))
    with Matmul(A_u, Tensor.from_package(b), Tensor.from_package(c)) as mm:
        mm.plan()
        mm.execute()
    compare_results(c, reference, dtype)


# Binary (bit-packed): only Delta4 with fp16 for SpMV has a kernel.


@pytest.mark.parametrize("operand_placement", [OperandPlacement.host, OperandPlacement.device])
def test_delta_binary(operand_placement):
    pytest.importorskip("torch")

    c, reference = _spmm(4, True, DType.float16, operand_placement, spmv=True)
    compare_results(c, reference, DType.float16)


@pytest.mark.parametrize(
    "size", [(1, 7), (1, 8), (1, 9), (1, 16), (1, 17), (9, 63), (9, 64), (9, 65), (64, 64), (65, 65), (129, 129)]
)
def test_spmv_delta(size):
    torch = pytest.importorskip("torch")

    m, n = size
    A = torch.arange(m * n, dtype=torch.float16, device="cuda").view(m, n)
    b = torch.arange(n, dtype=torch.float16, device="cuda")
    c = torch.zeros((m,), dtype=torch.float16, device="cuda")

    A = A.to_sparse_csr()
    A_u = Tensor.from_package(A)
    A_u = A_u.convert(tensor_format=NamedFormats.DELTA(4), binary=True)
    B_u = Tensor.from_package(b)
    C_u = Tensor.from_package(c)

    with Matmul(A_u, B_u, C_u, options={"codegen": True}) as mm:
        mm.plan()
        mm.execute()

    expected = torch.mv(A, b)
    compare_results(c, expected, DType.float16)


@pytest.mark.parametrize("operand_placement", [OperandPlacement.host, OperandPlacement.device])
@pytest.mark.parametrize(
    "bits, dtype, spmv",
    [(2, DType.float16, True), (8, DType.float16, True), (4, DType.float32, True), (4, DType.float16, False)],
)
def test_delta_binary_unsupported(bits, dtype, spmv, operand_placement):
    pytest.importorskip("torch")

    with pytest.raises(NotImplementedError, match="binary"):
        _spmm(bits, True, dtype, operand_placement, spmv)


def test_delta_binary_and_regular_kernels():
    pytest.importorskip("torch")

    # The binary and the regular Delta4 fp16 SpMV kernels must not be mixed up (the kernels
    # are cached per process), whichever is created first.
    for binary in (False, True, False, True):
        c, reference = _spmm(4, binary, DType.float16, OperandPlacement.device, spmv=True)
        compare_results(c, reference, DType.float16)
