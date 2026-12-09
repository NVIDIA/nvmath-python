# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
"""Concept exploration for NumPy custom-dtype-backed MatrixQualifiers."""

import numpy as np
import pytest

import nvmath.bindings.cublas as cublas
from nvmath._internal.qualifiers import MatrixProperty
from nvmath.linalg.generic import (
    DiagonalMatrixQualifier,
    GeneralMatrixQualifier,
    HermitianMatrixQualifier,
    SymmetricMatrixQualifier,
    TriangularMatrixQualifier,
    matrix_qualifiers_dtype,
)


@pytest.mark.parametrize(
    "constructor",
    [
        DiagonalMatrixQualifier,
        GeneralMatrixQualifier,
        HermitianMatrixQualifier,
        SymmetricMatrixQualifier,
        TriangularMatrixQualifier,
    ],
)
def test_matrix_qualifier_constructor(constructor):
    q = constructor.create()
    assert isinstance(q, np.ndarray)
    assert q.size == 1
    assert not q.shape
    assert q.dtype == matrix_qualifiers_dtype
    print(q)
    with pytest.raises(RuntimeError):
        constructor()


def test_diagonal_matrix_qualifier_rejects_invalid_incx():
    with pytest.raises(ValueError):
        DiagonalMatrixQualifier.create(incx=2)


def test_square_matrix_qualifier_rejects_invalid_uplo():
    with pytest.raises(ValueError):
        SymmetricMatrixQualifier.create(uplo="invalid")


@pytest.mark.parametrize("diag", [-1, 2], ids=["negative", "above-range"])
def test_triangular_matrix_qualifier_rejects_invalid_diag(diag):
    with pytest.raises(ValueError):
        TriangularMatrixQualifier.create(diag=diag)


def test_matrix_qualifier_set_ranges():
    q = np.empty(10, dtype=matrix_qualifiers_dtype)
    print(q)
    q[...] = GeneralMatrixQualifier.create(conjugate=True)
    print(q)
    q[6] = HermitianMatrixQualifier.create(conjugate=False)
    print(q)

    print(q["abbreviation"])

    print(q.dtype)


def test_matrix_qualifier_validity():
    g = GeneralMatrixQualifier.create()
    assert GeneralMatrixQualifier.is_valid(g)

    h = HermitianMatrixQualifier.create()
    assert HermitianMatrixQualifier.is_valid(h)

    assert not HermitianMatrixQualifier.is_valid(g)
    assert not GeneralMatrixQualifier.is_valid(h)

    g["abbreviation"] = "xx"
    assert not GeneralMatrixQualifier.is_valid(g)

    h["uplo"] = cublas.FillMode.UPPER
    assert HermitianMatrixQualifier.is_valid(h)
    h["uplo"] = -1
    assert not HermitianMatrixQualifier.is_valid(h)


def test_matrix_qualifier_attributes():
    t = TriangularMatrixQualifier.create(
        conjugate=False,
        uplo=cublas.FillMode.UPPER,
        diag=cublas.DiagType.UNIT,
    )
    assert not t["conjugate"]
    assert t["uplo"] == cublas.FillMode.UPPER
    assert t["diag"] == cublas.DiagType.UNIT


def test_matrix_qualifier_properties():
    assert HermitianMatrixQualifier.create()["properties"] == MatrixProperty.NONE
    assert SymmetricMatrixQualifier.create()["properties"] == MatrixProperty.NONE
    assert HermitianMatrixQualifier.create(positive_definite=True)["properties"] == MatrixProperty.POSITIVE_DEFINITE
    assert SymmetricMatrixQualifier.create(positive_definite=True)["properties"] == MatrixProperty.POSITIVE_DEFINITE


def test_matrix_property_name():
    assert MatrixProperty.NONE.name == "NONE"
    assert MatrixProperty.POSITIVE_DEFINITE.name == "POSITIVE_DEFINITE"
