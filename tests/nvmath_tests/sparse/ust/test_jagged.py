# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import scipy.sparse as sps

from nvmath.sparse.generic import Matmul
from nvmath.sparse.ust import NamedFormats, Tensor


def _to_ust(A):
    coo = sps.coo_array(np.asarray(A, dtype=np.float32))
    coo.sum_duplicates()
    return Tensor.from_package(coo)


def _dense_at1():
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


def test_const0_jagged():
    ust = _to_ust(_dense_at1())
    cjagged = ust.convert(tensor_format=NamedFormats.ConstJagged(2, offset=0))
    assert cjagged.extents == [5, 6]
    assert cjagged.levels == [5, 6]
    assert cjagged.nse == 20
    np.testing.assert_array_equal(cjagged._pos[1].tensor, [0, 5, 5, 9, 15, 20])
    np.testing.assert_array_equal(
        cjagged._val.tensor,
        [0.0, 1.0, 0.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 8.0, 0.0, 9.0],
    )


def test_const1_jagged():
    ust = _to_ust(_dense_at1())
    cjagged = ust.convert(tensor_format=NamedFormats.ConstJagged(2, offset=1))
    assert cjagged.extents == [5, 6]
    assert cjagged.levels == [5, 6]
    assert cjagged.nse == 16
    np.testing.assert_array_equal(cjagged._pos[1].tensor, [0, 4, 4, 7, 12, 16])
    np.testing.assert_array_equal(
        cjagged._val.tensor, [1.0, 0.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 7.0, 0.0, 8.0, 0.0, 9.0]
    )


def test_var_jagged():
    ust = _to_ust(_dense_at1())
    vjagged = ust.convert(tensor_format=NamedFormats.VarJagged(2))
    print(vjagged)
    assert vjagged.extents == [5, 6]
    assert vjagged.levels == [5, 6]
    assert vjagged.nse == 14
    np.testing.assert_array_equal(vjagged._pos[1].tensor, [0, 4, 4, 6, 11, 14])
    np.testing.assert_array_equal(vjagged._crd[1].tensor, [1, 0, 2, 1, 2])
    np.testing.assert_array_equal(vjagged._val.tensor, [1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 7.0, 8.0, 0.0, 9.0])


# SpMV, roundtrip, lookup.

_JAGGED_FORMATS = [
    NamedFormats.ConstJagged(2, offset=0),
    NamedFormats.ConstJagged(2, offset=1),
    NamedFormats.VarJagged(2),
]


@pytest.mark.parametrize("tensor_format", _JAGGED_FORMATS, ids=lambda f: f.name)
def test_jagged_spmv(tensor_format):
    torch = pytest.importorskip("torch")

    A_np = _dense_at1()
    m, n = A_np.shape
    A = torch.from_numpy(A_np).to(device="cuda")
    b = torch.arange(1, n + 1, dtype=torch.float32, device="cuda")
    c = torch.zeros((m,), dtype=torch.float32, device="cuda")

    A_u = Tensor.from_package(A.to_sparse_csr())
    A_u = A_u.convert(tensor_format=tensor_format)
    B_u = Tensor.from_package(b)
    C_u = Tensor.from_package(c)

    with Matmul(A_u, B_u, C_u, options={"codegen": True}) as mm:
        mm.plan()
        mm.execute()

    e = torch.mv(A, b)
    assert torch.allclose(c, e)


@pytest.mark.parametrize("tensor_format", _JAGGED_FORMATS, ids=lambda f: f.name)
def test_jagged_round_trip(tensor_format):
    A_np = _dense_at1()
    jagged = _to_ust(A_np).convert(tensor_format=tensor_format)
    csr = jagged.convert(tensor_format=NamedFormats.CSR)
    B = sps.csr_array((np.asarray(csr.val), np.asarray(csr.crd(1)), np.asarray(csr.pos(1))), shape=A_np.shape)
    np.testing.assert_array_equal(B.toarray(), A_np)


@pytest.mark.parametrize("tensor_format", _JAGGED_FORMATS, ids=lambda f: f.name)
def test_jagged_get_value(tensor_format):
    A_np = _dense_at1()
    m, n = A_np.shape
    jagged = _to_ust(A_np).convert(tensor_format=tensor_format)
    for i in range(m):
        for j in range(n):
            v = jagged.get_value([i, j])
            assert (0.0 if v is None else v) == A_np[i, j], f"({i}, {j})"
