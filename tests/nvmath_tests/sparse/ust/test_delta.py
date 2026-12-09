# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext

import numpy as np
import pytest
import scipy.sparse as sps

from nvmath.sparse.generic import Matmul
from nvmath.sparse.ust import NamedFormats, Tensor


def _to_ust(A):
    coo = sps.coo_array(np.asarray(A, dtype=np.float32))
    coo.sum_duplicates()
    return Tensor.from_package(coo.tocsr())


def _dense():
    return np.array(
        [
            [0, 1, 0, 2, 3, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 4, 5, 0, 0],
            [0, 6, 0, 0, 0, 7],
            [0, 0, 8, 0, 9, 0],
        ],
        dtype=np.float32,
    )


def test_delta1_plain():
    ust = _to_ust(_dense())
    delta = ust.convert(tensor_format=NamedFormats.DELTA(1), binary=False)
    assert delta.extents == [5, 6]
    assert delta.levels == [5, 6]
    assert delta.nse == 12
    np.testing.assert_array_equal(delta._pos[1].tensor, [0, 3, 3, 6, 9, 12])
    np.testing.assert_array_equal(delta._crd[1].tensor, [1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1])
    np.testing.assert_array_equal(delta._val.tensor, [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0, 7.0, 0.0, 8.0, 9.0])


def test_delta4_plain():
    ust = _to_ust(_dense())
    delta = ust.convert(tensor_format=NamedFormats.DELTA(4), binary=False)
    assert delta.extents == [5, 6]
    assert delta.levels == [5, 6]
    assert delta.nse == 9
    np.testing.assert_array_equal(delta._pos[1].tensor, [0, 3, 3, 5, 7, 9])
    np.testing.assert_array_equal(delta._crd[1].tensor, [1, 1, 0, 2, 0, 1, 3, 2, 1])
    np.testing.assert_array_equal(delta._val.tensor, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])


def test_delta4_binary():
    ust = _to_ust(_dense())
    delta = ust.convert(tensor_format=NamedFormats.DELTA(4), binary=True)
    assert delta.extents == [5, 6]
    assert delta.levels == [5, 6]
    assert delta.nse == 9
    np.testing.assert_array_equal(delta._pos[1].tensor, [0, 3, 3, 5, 7, 9])
    np.testing.assert_array_equal(delta._crd[1].tensor, [588259345, 1, -1, -1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(delta._val.tensor, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])


# SpMV, roundtrip, lookup.

_DELTA_FORMATS = [
    pytest.param((NamedFormats.DELTA(1), False), id="delta1"),
    pytest.param((NamedFormats.DELTA(4), False), id="delta4"),
    pytest.param((NamedFormats.DELTA(4), True), id="delta4-binary"),
]


@pytest.mark.parametrize("formatting", _DELTA_FORMATS)
def test_delta_spmv(formatting):
    torch = pytest.importorskip("torch")

    tensor_format, binary = formatting
    A_np = _dense()
    m, n = A_np.shape
    A = torch.from_numpy(A_np).to(dtype=torch.float16, device="cuda")
    b = torch.arange(1, n + 1, dtype=torch.float16, device="cuda")
    c = torch.zeros((m,), dtype=torch.float16, device="cuda")

    A_u = Tensor.from_package(A.to_sparse_csr())
    A_u = A_u.convert(tensor_format=tensor_format, binary=binary)
    B_u = Tensor.from_package(b)
    C_u = Tensor.from_package(c)

    with Matmul(A_u, B_u, C_u, options={"codegen": True}) as mm:
        mm.plan()
        mm.execute()

    e = torch.mv(A, b)
    assert torch.allclose(c, e)


@pytest.mark.parametrize("formatting", _DELTA_FORMATS)
def test_delta_round_trip(formatting):
    tensor_format, binary = formatting
    A_np = _dense()
    delta = _to_ust(A_np).convert(tensor_format=tensor_format, binary=binary)
    expectation = pytest.raises(NotImplementedError, match="binary") if binary else nullcontext()
    with expectation:
        csr = delta.convert(tensor_format=NamedFormats.CSR)
        B = sps.csr_array((np.asarray(csr.val), np.asarray(csr.crd(1)), np.asarray(csr.pos(1))), shape=A_np.shape)
        np.testing.assert_array_equal(B.toarray(), A_np)


@pytest.mark.parametrize("formatting", _DELTA_FORMATS)
def test_delta_get_value(formatting):
    tensor_format, binary = formatting
    A_np = _dense()
    m, n = A_np.shape
    delta = _to_ust(A_np).convert(tensor_format=tensor_format, binary=binary)
    expectation = pytest.raises(NotImplementedError, match="binary") if binary else nullcontext()
    with expectation:
        for i in range(m):
            for j in range(n):
                v = delta.get_value([i, j])
                assert (0.0 if v is None else v) == A_np[i, j], f"({i}, {j})"
