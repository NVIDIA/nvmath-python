# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import scipy.sparse as sps

from nvmath.sparse.generic import Matmul
from nvmath.sparse.ust import NamedFormats, Tensor, TensorFormat
from nvmath.sparse.ust.tensor_format import LevelFormat
from nvmath_tests.linalg.utils import assert_tensors_equal


def _to_ust(A):
    coo = sps.coo_array(np.asarray(A, dtype=np.float32))
    coo.sum_duplicates()
    return Tensor.from_package(coo)


def _dense_square():
    return np.array(
        [
            [5, 0, 0, 8, 0, 0],
            [0, 6, 0, 0, 0, 0],
            [1, 0, 7, 0, 0, 9],
            [0, 2, 0, 0, 0, 0],
            [0, 0, 3, 0, 0, 0],
            [0, 0, 0, 4, 0, 0],
        ],
        dtype=np.float32,
    )


def test_diai_square():
    ust = _to_ust(_dense_square())
    diai = ust.convert(tensor_format=NamedFormats.DIAI)
    assert diai.extents == [6, 6]
    assert diai.levels == [11, 6]
    np.testing.assert_array_equal(diai._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diai._crd[0].tensor, [-2, 0, 3])
    np.testing.assert_array_equal(diai._val.tensor, [0, 0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 8, 0, 9, 0, 0, 0])


def test_diaj_square():
    ust = _to_ust(_dense_square())
    diaj = ust.convert(tensor_format=NamedFormats.DIAJ)
    assert diaj.extents == [6, 6]
    assert diaj.levels == [11, 6]
    np.testing.assert_array_equal(diaj._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diaj._crd[0].tensor, [-2, 0, 3])
    np.testing.assert_array_equal(diaj._val.tensor, [1, 2, 3, 4, 0, 0, 5, 6, 7, 0, 0, 0, 0, 0, 0, 8, 0, 9])


def test_diaic_square():
    ust = _to_ust(_dense_square())
    diaic = ust.convert(tensor_format=NamedFormats.DIAICompact)
    assert diaic.extents == [6, 6]
    assert diaic.levels == [11, 6]
    np.testing.assert_array_equal(diaic._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diaic._crd[0].tensor, [-2, 0, 3])
    np.testing.assert_array_equal(diaic._pos[1].tensor, [-2, 4, 10])  # base of each diagonal
    np.testing.assert_array_equal(diaic._val.tensor, [1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 8, 0, 9])


def test_diajc_square():
    ust = _to_ust(_dense_square())
    diajc = ust.convert(tensor_format=NamedFormats.DIAJCompact)
    assert diajc.extents == [6, 6]
    assert diajc.levels == [11, 6]
    np.testing.assert_array_equal(diajc._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diajc._crd[0].tensor, [-2, 0, 3])
    np.testing.assert_array_equal(diajc._pos[1].tensor, [0, 4, 7])  # base of each diagonal
    np.testing.assert_array_equal(diajc._val.tensor, [1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 8, 0, 9])


def _dense_skinny():
    return np.array(
        [
            [3, 0, 0, 0, 6, 0, 0],
            [0, 4, 0, 0, 0, 0, 0],
            [1, 0, 5, 0, 0, 0, 7],
            [0, 2, 0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )


def test_diai_skinny():
    ust = _to_ust(_dense_skinny())
    diai = ust.convert(tensor_format=NamedFormats.DIAI)
    assert diai.extents == [4, 7]
    assert diai.levels == [10, 4]
    np.testing.assert_array_equal(diai._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diai._crd[0].tensor, [-2, 0, 4])
    np.testing.assert_array_equal(diai._val.tensor, [0, 0, 1, 2, 3, 4, 5, 0, 6, 0, 7, 0])


def test_diaj_skinny():
    ust = _to_ust(_dense_skinny())
    diaj = ust.convert(tensor_format=NamedFormats.DIAJ)
    assert diaj.extents == [4, 7]
    assert diaj.levels == [10, 7]
    np.testing.assert_array_equal(diaj._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diaj._crd[0].tensor, [-2, 0, 4])
    np.testing.assert_array_equal(diaj._val.tensor, [1, 2, 0, 0, 0, 0, 0, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 7])


def test_diaic_skinny():
    ust = _to_ust(_dense_skinny())
    diaic = ust.convert(tensor_format=NamedFormats.DIAICompact)
    assert diaic.extents == [4, 7]
    assert diaic.levels == [10, 4]
    np.testing.assert_array_equal(diaic._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diaic._crd[0].tensor, [-2, 0, 4])
    np.testing.assert_array_equal(diaic._val.tensor, [1, 2, 3, 4, 5, 0, 6, 0, 7])


def test_diajc_skinny():
    ust = _to_ust(_dense_skinny())
    diajc = ust.convert(tensor_format=NamedFormats.DIAJCompact)
    assert diajc.extents == [4, 7]
    assert diajc.levels == [10, 7]
    np.testing.assert_array_equal(diajc._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diajc._crd[0].tensor, [-2, 0, 4])
    np.testing.assert_array_equal(diajc._val.tensor, [1, 2, 3, 4, 5, 0, 6, 0, 7])


def _dense_tall():
    return np.array(
        [
            [5, 8, 0, 0],
            [1, 6, 0, 0],
            [0, 2, 7, 9],
            [0, 0, 3, 0],
            [0, 0, 0, 4],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.float32,
    )


def test_diai_tall():
    ust = _to_ust(_dense_tall())
    diai = ust.convert(tensor_format=NamedFormats.DIAI)
    assert diai.extents == [7, 4]
    assert diai.levels == [10, 7]
    np.testing.assert_array_equal(diai._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diai._crd[0].tensor, [-1, 0, 1])
    np.testing.assert_array_equal(diai._val.tensor, [0, 1, 2, 3, 4, 0, 0, 5, 6, 7, 0, 0, 0, 0, 8, 0, 9, 0, 0, 0, 0])


def test_diaj_tall():
    ust = _to_ust(_dense_tall())
    diaj = ust.convert(tensor_format=NamedFormats.DIAJ)
    assert diaj.extents == [7, 4]
    assert diaj.levels == [10, 4]
    np.testing.assert_array_equal(diaj._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diaj._crd[0].tensor, [-1, 0, 1])
    np.testing.assert_array_equal(diaj._val.tensor, [1, 2, 3, 4, 5, 6, 7, 0, 0, 8, 0, 9])


def test_diaic_tall():
    ust = _to_ust(_dense_tall())
    diaic = ust.convert(tensor_format=NamedFormats.DIAICompact)
    assert diaic.extents == [7, 4]
    assert diaic.levels == [10, 7]
    np.testing.assert_array_equal(diaic._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diaic._crd[0].tensor, [-1, 0, 1])
    np.testing.assert_array_equal(diaic._val.tensor, [1, 2, 3, 4, 5, 6, 7, 0, 8, 0, 9])


def test_diajc_tall():
    ust = _to_ust(_dense_tall())
    diajc = ust.convert(tensor_format=NamedFormats.DIAJCompact)
    assert diajc.extents == [7, 4]
    assert diajc.levels == [10, 4]
    np.testing.assert_array_equal(diajc._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(diajc._crd[0].tensor, [-1, 0, 1])
    np.testing.assert_array_equal(diajc._val.tensor, [1, 2, 3, 4, 5, 6, 7, 0, 8, 0, 9])


def _dense_skew_square():
    return np.array(
        [
            [8, 0, 0, 0, 5],
            [0, 0, 0, 4, 0],
            [0, 0, 3, 0, 7],
            [0, 2, 0, 0, 0],
            [1, 0, 6, 0, 0],
        ],
        dtype=np.float32,
    )


def test_skew_diai_square():
    ust = _to_ust(_dense_skew_square())
    sdiai = ust.convert(tensor_format=NamedFormats.SkewDIAI)
    assert sdiai.extents == [5, 5]
    assert sdiai.levels == [9, 5]
    np.testing.assert_array_equal(sdiai._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiai._crd[0].tensor, [0, 4, 6])
    np.testing.assert_array_equal(sdiai._val.tensor, [8, 0, 0, 0, 0, 5, 4, 3, 2, 1, 0, 0, 7, 0, 6])


def test_skew_diaj_square():
    ust = _to_ust(_dense_skew_square())
    sdiaj = ust.convert(tensor_format=NamedFormats.SkewDIAJ)
    assert sdiaj.extents == [5, 5]
    assert sdiaj.levels == [9, 5]
    np.testing.assert_array_equal(sdiaj._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiaj._crd[0].tensor, [0, 4, 6])
    np.testing.assert_array_equal(sdiaj._val.tensor, [8, 0, 0, 0, 0, 1, 2, 3, 4, 5, 0, 0, 6, 0, 7])


def test_skew_diaic_square():
    ust = _to_ust(_dense_skew_square())
    sdiaic = ust.convert(tensor_format=NamedFormats.SkewDIAICompact)
    assert sdiaic.extents == [5, 5]
    assert sdiaic.levels == [9, 5]
    np.testing.assert_array_equal(sdiaic._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiaic._crd[0].tensor, [0, 4, 6])
    np.testing.assert_array_equal(sdiaic._val.tensor, [8, 5, 4, 3, 2, 1, 7, 0, 6])


def test_skew_diajc_square():
    ust = _to_ust(_dense_skew_square())
    sdiajc = ust.convert(tensor_format=NamedFormats.SkewDIAJCompact)
    assert sdiajc.extents == [5, 5]
    assert sdiajc.levels == [9, 5]
    np.testing.assert_array_equal(sdiajc._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiajc._crd[0].tensor, [0, 4, 6])
    np.testing.assert_array_equal(sdiajc._val.tensor, [8, 1, 2, 3, 4, 5, 6, 0, 7])


def _dense_skew_skinny():
    return np.array(
        [
            [0, 1, 0, 0, 3, 0, 0],
            [2, 0, 0, 4, 0, 7, 0],
            [0, 0, 5, 0, 8, 0, 0],
            [0, 6, 0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )


def test_skew_diai_skinny():
    ust = _to_ust(_dense_skew_skinny())
    sdiai = ust.convert(tensor_format=NamedFormats.SkewDIAI)
    assert sdiai.extents == [4, 7]
    assert sdiai.levels == [10, 4]
    np.testing.assert_array_equal(sdiai._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiai._crd[0].tensor, [1, 4, 6])
    np.testing.assert_array_equal(sdiai._val.tensor, [1, 2, 0, 0, 3, 4, 5, 6, 0, 7, 8, 0])


def test_skew_diaj_skinny():
    ust = _to_ust(_dense_skew_skinny())
    sdiaj = ust.convert(tensor_format=NamedFormats.SkewDIAJ)
    assert sdiaj.extents == [4, 7]
    assert sdiaj.levels == [10, 7]
    np.testing.assert_array_equal(sdiaj._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiaj._crd[0].tensor, [1, 4, 6])
    np.testing.assert_array_equal(sdiaj._val.tensor, [2, 1, 0, 0, 0, 0, 0, 0, 6, 5, 4, 3, 0, 0, 0, 0, 0, 0, 8, 7, 0])


def test_skew_diaic_skinny():
    ust = _to_ust(_dense_skew_skinny())
    sdiaic = ust.convert(tensor_format=NamedFormats.SkewDIAICompact)
    assert sdiaic.extents == [4, 7]
    assert sdiaic.levels == [10, 4]
    np.testing.assert_array_equal(sdiaic._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiaic._crd[0].tensor, [1, 4, 6])
    np.testing.assert_array_equal(sdiaic._val.tensor, [1, 2, 3, 4, 5, 6, 0, 7, 8, 0])


def test_skew_diajc_skinny():
    ust = _to_ust(_dense_skew_skinny())
    sdiajc = ust.convert(tensor_format=NamedFormats.SkewDIAJCompact)
    assert sdiajc.extents == [4, 7]
    assert sdiajc.levels == [10, 7]
    np.testing.assert_array_equal(sdiajc._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiajc._crd[0].tensor, [1, 4, 6])
    np.testing.assert_array_equal(sdiajc._val.tensor, [2, 1, 6, 5, 4, 3, 0, 8, 7, 0])


def _dense_skew_tall():
    return np.array(
        [
            [0, 1, 0, 0],
            [2, 0, 0, 3],
            [0, 0, 4, 0],
            [0, 5, 0, 0],
            [6, 0, 7, 0],
            [0, 8, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.float32,
    )


def test_skew_diai_tall():
    ust = _to_ust(_dense_skew_tall())
    sdiai = ust.convert(tensor_format=NamedFormats.SkewDIAI)
    assert sdiai.extents == [7, 4]
    assert sdiai.levels == [10, 7]
    np.testing.assert_array_equal(sdiai._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiai._crd[0].tensor, [1, 4, 6])
    np.testing.assert_array_equal(sdiai._val.tensor, [1, 2, 0, 0, 0, 0, 0, 0, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 7, 8, 0])


def test_skew_diaj_tall():
    ust = _to_ust(_dense_skew_tall())
    sdiaj = ust.convert(tensor_format=NamedFormats.SkewDIAJ)
    assert sdiaj.extents == [7, 4]
    assert sdiaj.levels == [10, 4]
    np.testing.assert_array_equal(sdiaj._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiaj._crd[0].tensor, [1, 4, 6])
    np.testing.assert_array_equal(sdiaj._val.tensor, [2, 1, 0, 0, 6, 5, 4, 3, 0, 8, 7, 0])


def test_skew_diaic_tall():
    ust = _to_ust(_dense_skew_tall())
    sdiaic = ust.convert(tensor_format=NamedFormats.SkewDIAICompact)
    assert sdiaic.extents == [7, 4]
    assert sdiaic.levels == [10, 7]
    np.testing.assert_array_equal(sdiaic._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiaic._crd[0].tensor, [1, 4, 6])
    np.testing.assert_array_equal(sdiaic._val.tensor, [1, 2, 3, 4, 5, 6, 0, 7, 8, 0])


def test_skew_diajc_tall():
    ust = _to_ust(_dense_skew_tall())
    sdiajc = ust.convert(tensor_format=NamedFormats.SkewDIAJCompact)
    assert sdiajc.extents == [7, 4]
    assert sdiajc.levels == [10, 4]
    np.testing.assert_array_equal(sdiajc._pos[0].tensor, [0, 3])
    np.testing.assert_array_equal(sdiajc._crd[0].tensor, [1, 4, 6])
    np.testing.assert_array_equal(sdiajc._val.tensor, [2, 1, 6, 5, 4, 3, 0, 8, 7, 0])


# SpMV, roundtrip, lookup.

_DIA_SHAPES = {
    "square": _dense_square,
    "skinny": _dense_skinny,
    "tall": _dense_tall,
    "skew_square": _dense_skew_square,
    "skew_skinny": _dense_skew_skinny,
    "skew_tall": _dense_skew_tall,
}

_DIA_FORMATS = [
    NamedFormats.DIAI,
    NamedFormats.DIAJ,
    NamedFormats.DIAICompact,
    NamedFormats.DIAJCompact,
    NamedFormats.SkewDIAI,
    NamedFormats.SkewDIAJ,
    NamedFormats.SkewDIAICompact,
    NamedFormats.SkewDIAJCompact,
]


@pytest.mark.parametrize("shape", list(_DIA_SHAPES))
@pytest.mark.parametrize("tensor_format", _DIA_FORMATS, ids=lambda f: f.name)
def test_dia_spmv(tensor_format, shape):
    torch = pytest.importorskip("torch")

    A_np = _DIA_SHAPES[shape]()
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


@pytest.mark.parametrize("shape", list(_DIA_SHAPES))
@pytest.mark.parametrize("tensor_format", _DIA_FORMATS, ids=lambda f: f.name)
def test_dia_round_trip(tensor_format, shape):
    A_np = _DIA_SHAPES[shape]()
    dia = _to_ust(A_np).convert(tensor_format=tensor_format)
    csr = dia.convert(tensor_format=NamedFormats.CSR)
    B = sps.csr_array((np.asarray(csr.val), np.asarray(csr.crd(1)), np.asarray(csr.pos(1))), shape=A_np.shape)
    np.testing.assert_array_equal(B.toarray(), A_np)


@pytest.mark.parametrize("shape", list(_DIA_SHAPES))
@pytest.mark.parametrize("tensor_format", _DIA_FORMATS, ids=lambda f: f.name)
def test_dia_get_value(tensor_format, shape):
    A_np = _DIA_SHAPES[shape]()
    m, n = A_np.shape
    dia = _to_ust(A_np).convert(tensor_format=tensor_format)
    for i in range(m):
        for j in range(n):
            v = dia.get_value([i, j])
            assert (0.0 if v is None else v) == A_np[i, j], f"({i}, {j})"


# Bespoke formats with additional dense batching level.

_BATCHED_SHAPES = [(3, 5, 5), (2, 4, 7), (2, 7, 4)]

_b, _i, _j = NamedFormats.b, NamedFormats.i, NamedFormats.j

_BATCHED_COMPACT_FORMATS = [
    TensorFormat(
        [_b, _i, _j],
        {_j - _i: LevelFormat.COMPRESSED, _b: LevelFormat.DENSE, _i: (LevelFormat.RANGE, False)},
        name="BatchedDIAIUniformCompact",
    ),
    TensorFormat(
        [_b, _i, _j],
        {_b: LevelFormat.DENSE, _j - _i: LevelFormat.COMPRESSED, _i: (LevelFormat.RANGE, False)},
        name="BatchedDIAINonUniformCompact",
    ),
]


def _dense_batched(shape):
    # Fixed diagonals, but batch 0 is sparse so some batches miss entire diagonals.
    rng = np.random.default_rng(0)
    B, m, n = shape
    A = np.zeros(shape, dtype=np.float32)
    for d in (-2, 0, 1, 3):
        for b in range(B):
            for i in range(m):
                j = i + d
                if 0 <= j < n and rng.random() < (0.3 if b == 0 else 0.9):
                    A[b, i, j] = rng.integers(1, 9)
    return A


@pytest.mark.parametrize("shape", _BATCHED_SHAPES)
@pytest.mark.parametrize("tensor_format", _BATCHED_COMPACT_FORMATS, ids=lambda f: f.name)
def test_batched_compact_get_value(tensor_format, shape):
    torch = pytest.importorskip("torch")

    A_np = _dense_batched(shape)
    A_u = Tensor.from_package(torch.from_numpy(A_np).to_sparse_coo()).convert(tensor_format=tensor_format)
    for b in range(shape[0]):
        for i in range(shape[1]):
            for j in range(shape[2]):
                v = A_u.get_value([b, i, j])
                assert (0.0 if v is None else v) == A_np[b, i, j], f"({b}, {i}, {j})"


@pytest.mark.parametrize("shape", _BATCHED_SHAPES)
@pytest.mark.parametrize("tensor_format", _BATCHED_COMPACT_FORMATS, ids=lambda f: f.name)
def test_batched_compact_round_trip(tensor_format, shape):
    torch = pytest.importorskip("torch")

    A_np = _dense_batched(shape)
    A_u = Tensor.from_package(torch.from_numpy(A_np).to_sparse_coo()).convert(tensor_format=tensor_format)
    csr = A_u.convert(tensor_format=NamedFormats.BatchedCSR)
    pos, crd, val = (np.asarray(t) for t in (csr.pos(2), csr.crd(2), csr.val))
    B_np = np.zeros_like(A_np)
    B, m, _ = shape
    for b in range(B):
        for i in range(m):
            for q in range(pos[b * m + i], pos[b * m + i + 1]):
                B_np[b, i, crd[q]] = val[q]
    np.testing.assert_array_equal(B_np, A_np)


@pytest.mark.parametrize("shape", _BATCHED_SHAPES)
@pytest.mark.parametrize("tensor_format", _BATCHED_COMPACT_FORMATS, ids=lambda f: f.name)
def test_batched_compact_spmm(tensor_format, shape):
    torch = pytest.importorskip("torch")

    B, m, n = shape
    A = torch.from_numpy(_dense_batched(shape)).to(device="cuda")
    X = torch.rand((B, n, 3), dtype=torch.float32, device="cuda")
    C = torch.zeros((B, m, 3), dtype=torch.float32, device="cuda")

    A_u = Tensor.from_package(A.to_sparse_coo()).convert(tensor_format=tensor_format)
    with Matmul(A_u, Tensor.from_package(X), Tensor.from_package(C), options={"codegen": True}) as mm:
        mm.plan()
        mm.execute()

    assert torch.allclose(C, torch.bmm(A, X), rtol=1e-4)


@pytest.mark.parametrize("name", ["DIAI", "DIAJ"])
def test_range_default_padded(name):
    # A range level without a property is padded.
    i, j = NamedFormats.i, NamedFormats.j
    named = getattr(NamedFormats, name)
    bare = TensorFormat([i, j], {j - i: LevelFormat.COMPRESSED, (i if name == "DIAI" else j): LevelFormat.RANGE})
    assert list(bare.levels.values()) == list(named.levels.values())

    A = _dense_square()
    ust = _to_ust(A)
    a, b = ust.convert(tensor_format=named), ust.convert(tensor_format=bare)
    assert str(a) == str(b)
    np.testing.assert_array_equal(b.convert(tensor_format=NamedFormats.DensedRight(2))._val.tensor.reshape(6, 6), A)

    x = np.arange(6, dtype=np.float32)
    y = np.zeros(6, dtype=np.float32)
    with Matmul(b, Tensor.from_package(x), Tensor.from_package(y), options={"codegen": True}) as mm:
        mm.plan()
        mm.execute()
    assert_tensors_equal(y, A @ x)


def test_dia_transposed_rectangular():
    torch = pytest.importorskip("torch")

    A = torch.tensor([[1, 2, 0], [0, 3, -1]], dtype=torch.float32, device="cuda")
    b = torch.tensor([10, 20], dtype=torch.float32, device="cuda")
    c = torch.zeros(3, dtype=torch.float32, device="cuda")

    qualifiers = np.zeros((3,), dtype=np.dtype([("is_transpose", "<i4"), ("is_conjugate", "<i4")]))
    qualifiers[0]["is_transpose"] = True  # A^T
    # A = [ 1 2  0 ]      b = [ 10 ]      A^T b = [ 1*10         ]   [ 10 ]
    #     [ 0 3 -1 ]          [ 20 ]              [ 2*10 + 3*20  ] = [ 80 ]
    #                                             [-1*20         ]   [-20 ]
    A_u = Tensor.from_package(A.to_sparse_csr()).convert(tensor_format=NamedFormats.DIAI)
    with Matmul(A_u, Tensor.from_package(b), Tensor.from_package(c), qualifiers=qualifiers, options={"codegen": True}) as mm:
        mm.plan()
        mm.execute()

    assert_tensors_equal(c, A.t() @ b)
