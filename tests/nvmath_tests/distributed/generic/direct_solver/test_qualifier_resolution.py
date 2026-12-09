# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for ``DirectSolver._resolve_qualifiers_and_decide_algorithm``, which normalizes
the ``qualifiers`` argument, validates it, and derives the factorization (Cholesky vs LU)
and fill mode it selects for the dtype of 'a'.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from nvmath.bindings import cublas
from nvmath.distributed.linalg import DirectSolver
from nvmath.linalg import (
    GeneralMatrixQualifier,
    HermitianMatrixQualifier,
    SymmetricMatrixQualifier,
    TriangularMatrixQualifier,
    matrix_qualifiers_dtype,
)


# Qualifiers are positional ('a' then 'b'). The instance method reads ``self._qualifiers``
# and sets ``self._is_cholesky``/``self._uplo`` for 'a'; a symmetric/Hermitian qualifier
# that does not assert POSITIVE_DEFINITE is rejected with a ValueError. To skip the full
# distributed constructor, ``_resolve`` builds a bare instance and sets only the attributes
# it needs (declared in ``__slots__``); it reads the results back for the assertions.
def _resolve(qualifiers, dtype_a):
    solver = object.__new__(DirectSolver)
    solver._qualifiers = qualifiers
    solver._logger = logging.getLogger(__name__)
    solver._resolve_qualifiers_and_decide_algorithm(dtype_a)
    return solver._is_cholesky, solver._uplo


def test_none_leaves_both_operands_general():
    """No qualifier leaves 'a' general, so the LU path is selected."""
    is_cholesky, _ = _resolve(None, "float64")
    assert is_cholesky is False


def test_empty_sequence_leaves_both_operands_general():
    """An empty sequence describes neither operand, same as passing nothing: LU."""
    is_cholesky, _ = _resolve((), "float64")
    assert is_cholesky is False


def test_bare_qualifier_describes_a():
    """A lone qualifier describes 'a'; a positive-definite Hermitian selects Cholesky and
    carries its fill mode."""
    is_cholesky, uplo = _resolve(HermitianMatrixQualifier.create(positive_definite=True), "float64")
    assert is_cholesky is True
    assert uplo == cublas.FillMode.LOWER


def test_one_element_sequence_matches_bare_qualifier():
    """A one-element sequence resolves identically to the bare qualifier."""
    bare = _resolve(HermitianMatrixQualifier.create(positive_definite=True), "float64")
    wrapped = _resolve((HermitianMatrixQualifier.create(positive_definite=True),), "float64")
    assert wrapped == bare


def test_one_qualifier_per_operand():
    """One qualifier per operand: a positive-definite Hermitian 'a' selects Cholesky."""
    qualifiers = np.array(
        [HermitianMatrixQualifier.create(positive_definite=True), GeneralMatrixQualifier.create()],
        dtype=matrix_qualifiers_dtype,
    )
    is_cholesky, _ = _resolve(qualifiers, "float64")
    assert is_cholesky is True


def test_unsupported_shape_rejected():
    qualifiers = np.full(3, GeneralMatrixQualifier.create(), dtype=matrix_qualifiers_dtype)
    with pytest.raises(ValueError, match=r"a single qualifier describing 'a', or one per operand"):
        _resolve(qualifiers, "float64")


def test_non_qualifier_dtype_rejected():
    with pytest.raises(ValueError, match=r"must have dtype 'nvmath\.linalg\.matrix_qualifiers_dtype'"):
        _resolve(("positive_definite",), "float64")


@pytest.mark.parametrize("cls", [SymmetricMatrixQualifier, HermitianMatrixQualifier])
def test_positive_definite_qualifier_selects_cholesky(cls):
    """A symmetric/hermitian qualifier that guarantees positive definiteness drives the
    Cholesky path, carrying its fill mode through unchanged. A real dtype keeps the
    symmetric case out of the complex-symmetric rejection."""
    is_cholesky, uplo = _resolve(cls.create(uplo=cublas.FillMode.UPPER, positive_definite=True), "float64")
    assert is_cholesky is True
    assert uplo == cublas.FillMode.UPPER


def test_general_qualifier_selects_lu():
    """A general qualifier makes no positive-definite claim, so it takes the LU path."""
    is_cholesky, _ = _resolve(GeneralMatrixQualifier.create(), "float64")
    assert is_cholesky is False


@pytest.mark.parametrize("cls", [SymmetricMatrixQualifier, HermitianMatrixQualifier])
def test_structured_qualifier_without_positive_definite_rejected(cls):
    """Structure alone does not authorize Cholesky: without the positive-definite guarantee
    there is no symmetric-indefinite routine, and an LU fall-back would read the full
    matrix, dishonoring the ``uplo`` triangle and solving a different, non-symmetric system
    than the qualifier declares. So a symmetric/hermitian 'a' without POSITIVE_DEFINITE is
    rejected. A real dtype keeps the symmetric case out of the complex-symmetric
    rejection."""
    with pytest.raises(ValueError, match=r"must assert"):
        _resolve(cls.create(), "float64")


def test_wrong_structure_qualifier_for_a_rejected():
    """A structure the solver has no routine for (here triangular) is refused before the
    positive-definite question is even asked."""
    with pytest.raises(ValueError, match=r"supports a general, Hermitian, or symmetric qualifier for 'a'"):
        _resolve(TriangularMatrixQualifier.create(), "float64")


def test_symmetric_qualifier_complex_dtype_rejected():
    """A symmetric 'a' on a complex dtype is rejected during resolution: potrf factorizes
    the Hermitian interpretation, so a genuine complex-symmetric claim would be silently
    mishandled. The rejection is dtype-aware, hence exercised by passing a complex dtype."""
    with pytest.raises(ValueError, match=r"A symmetric qualifier for 'a' is not supported for the complex dtype"):
        _resolve(SymmetricMatrixQualifier.create(positive_definite=True), "complex128")


def test_positive_definite_qualifier_rejected_for_b():
    """The right-hand side is read as a general dense block; a structured 'b' is refused
    even when it carries a positive-definite guarantee."""
    qualifiers = np.array(
        [GeneralMatrixQualifier.create(), HermitianMatrixQualifier.create(positive_definite=True)],
        dtype=matrix_qualifiers_dtype,
    )
    with pytest.raises(ValueError, match=r"does not support the qualifier given for 'b': \(he,"):
        _resolve(qualifiers, "float64")
