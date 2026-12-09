# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext

import pytest

from nvmath.sparse.generic import Matmul
from nvmath.sparse.ust import NamedFormats, Tensor
from nvmath_tests.helpers import requires_cusparselt  # noqa: E402
from nvmath_tests.sparse.utils.common_axes import DType
from nvmath_tests.sparse.utils.utils import cusparselt_fp32_hangs


def _dense24():
    torch = pytest.importorskip("torch")
    return torch.tensor(
        [
            [0, 1, 0, 7, 8, 0, 8, 0, 0, 1, 0, 3, 7, 0, 2, 0],
            [1, 0, 0, 4, 0, 3, 9, 0, 0, 6, 0, 9, 0, 1, 0, 1],
            [0, 7, 2, 0, 2, 0, 9, 0, 0, 4, 8, 0, 0, 6, 5, 0],
            [0, 8, 0, 3, 6, 0, 9, 0, 6, 0, 0, 3, 5, 0, 1, 0],
            [0, 6, 0, 8, 0, 5, 0, 3, 7, 0, 0, 6, 4, 0, 2, 0],
            [6, 0, 6, 0, 0, 3, 0, 8, 0, 3, 5, 0, 0, 2, 2, 0],
            [8, 0, 0, 2, 0, 4, 0, 4, 0, 7, 0, 6, 0, 9, 3, 0],
            [6, 0, 0, 7, 0, 4, 0, 7, 0, 2, 0, 8, 0, 9, 0, 2],
            [0, 8, 0, 8, 0, 8, 6, 0, 6, 0, 4, 0, 7, 0, 0, 4],
            [0, 2, 0, 3, 8, 0, 0, 5, 0, 8, 0, 2, 0, 6, 0, 3],
            [0, 9, 0, 3, 9, 0, 4, 0, 5, 0, 4, 0, 0, 4, 0, 4],
            [5, 0, 0, 2, 1, 0, 7, 0, 0, 9, 3, 0, 0, 4, 9, 0],
            [0, 4, 9, 0, 3, 0, 4, 0, 2, 0, 0, 8, 0, 9, 0, 3],
            [3, 0, 0, 3, 5, 0, 0, 1, 9, 0, 4, 0, 1, 0, 9, 0],
            [0, 5, 0, 7, 0, 8, 1, 0, 0, 8, 4, 0, 7, 0, 0, 5],
            [0, 5, 0, 8, 1, 0, 0, 3, 0, 1, 1, 0, 0, 4, 2, 0],
        ],
        dtype=torch.float16,
        device="cuda",
    )


def test_structured24_plain():
    torch = pytest.importorskip("torch")

    A = _dense24()
    A_u = Tensor.from_package(A)
    structured = A_u.convert(tensor_format=NamedFormats.Structured(2, 4), binary=False)
    assert structured.extents == [16, 16]
    assert structured.levels == [16, 4, 4]
    assert structured.nse == 128
    # Prefix.
    assert torch.equal(structured._crd[2].tensor[0:8], torch.tensor([1, 3, 0, 2, 1, 3, 0, 2], dtype=torch.int32, device="cuda"))
    assert torch.equal(structured._val.tensor[0:8], torch.tensor([1, 7, 8, 8, 1, 3, 7, 2], dtype=torch.float16, device="cuda"))


# SpMM, roundtrip, lookup.

_STRUCTURED_FORMATS = [
    pytest.param((NamedFormats.Structured(1, 2), False), id="12"),
    pytest.param((NamedFormats.Structured(2, 4), False), id="24"),
    # The binary conversion requires cuSPARSELt (to prune and compress).
    pytest.param((NamedFormats.Structured(2, 4), True), id="24-binary", marks=requires_cusparselt),
]


_K_VALUES = [1, 3, 4, 7, 8, 12, 13, 15, 16, 24, 63, 64, 65, 127, 128]
_DTYPES = ["float16", "float32"]


@pytest.mark.parametrize("formatting", _STRUCTURED_FORMATS)
@pytest.mark.parametrize("kval", _K_VALUES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_structured_spmm(request, formatting, kval, dtype):
    torch = pytest.importorskip("torch")
    from nvmath.sparse.ust.interfaces.torch_interface import TorchUST

    # Note that users control m, n when constructing structured sparse matrix A,
    # but the k value is determine by dense operands B, C of the matmul.
    tensor_format, binary = formatting
    m, n, k = 16, 16, kval

    if cusparselt_fp32_hangs(binary, DType[dtype]):
        pytest.skip("cuSPARSELt before 0.10.0 hangs in plan initialization for float32 on sm_90")

    dtype = getattr(torch, dtype)
    A = _dense24().to(dtype)
    B = (torch.arange(n * k, device="cuda") % 13).to(dtype).view(n, k)  # small ints
    C = torch.zeros((m, k), dtype=dtype).cuda()

    A_u = Tensor.from_package(A)
    A_u = A_u.convert(tensor_format=tensor_format, binary=binary)
    B_u = Tensor.from_package(B)
    C_u = Tensor.from_package(C)

    # The reference (the binary conversion has pruned A in place).
    E = torch.mm(A, B)

    # Matmul: auto dispatch or codegen. The binary format dispatches to cuSPARSELt, which
    # requires the extent k of the dense operands to be a multiple of 16 bytes.
    supported = not binary or (k * dtype.itemsize) % 16 == 0
    expectation = nullcontext() if supported else pytest.raises(NotImplementedError, match="multiple of")
    with expectation, Matmul(A_u, B_u, C_u) as mm:
        mm.plan()
        mm.execute()
    if supported:
        assert torch.allclose(C, E)

    # PyTorch: torch.mm on the UST. Unlike Matmul above, this path must work for all k
    # (the operands are padded when the extent is not supported by the library).
    A_t = TorchUST.from_torch(A, tensor_format=tensor_format, binary=binary)
    assert torch.allclose(torch.mm(A_t, B), E)


@pytest.mark.parametrize("formatting", _STRUCTURED_FORMATS)
def test_structured_round_trip(formatting):
    torch = pytest.importorskip("torch")

    tensor_format, binary = formatting
    A = _dense24()
    A_u = Tensor.from_package(A)
    A_u = A_u.convert(tensor_format=tensor_format, binary=binary)
    expectation = pytest.raises(NotImplementedError, match="binary") if binary else nullcontext()
    with expectation:
        A_d = A_u.convert(tensor_format=NamedFormats.DenseMatrixRight)
        assert torch.equal(A_d.to_package(), A)


@pytest.mark.parametrize("formatting", _STRUCTURED_FORMATS)
def test_structured_get_value(formatting):
    pytest.importorskip("torch")

    tensor_format, binary = formatting
    m, n = 16, 16
    A = _dense24()
    A_u = Tensor.from_package(A)
    A_u = A_u.convert(tensor_format=tensor_format, binary=binary)
    expectation = pytest.raises(NotImplementedError, match="binary") if binary else nullcontext()
    with expectation:
        for i in range(m):
            for j in range(n):
                v = A_u.get_value([i, j])
                assert (0.0 if v is None else v) == A[i, j], f"({i}, {j})"
