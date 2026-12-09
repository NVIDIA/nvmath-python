# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Matrix qualifier dataclasses for describing structured matrix types and their properties in
linear algebra operations. Provides qualifiers for general, symmetric, hermitian,
triangular, and diagonal matrices with associated metadata like fill modes, conjugate flags,
and BLAS function abbreviations. Guarantees about the values of a matrix, such as positive
definiteness, are separate from its structure and are recorded in the ``properties`` field.
"""

__all__ = [
    "DiagonalMatrixQualifier",
    "GeneralMatrixQualifier",
    "HermitianMatrixQualifier",
    "MatrixQualifier",
    "matrix_qualifiers_dtype",
    "SymmetricMatrixQualifier",
    "TriangularMatrixQualifier",
]

import abc
import typing

import numpy as np
import numpy.typing as npt

import nvmath.bindings.cublas as cublas
from nvmath._internal.qualifiers import MatrixProperty
from nvmath.internal import utils

FillMode: typing.TypeAlias = cublas.FillMode
DiagType: typing.TypeAlias = cublas.DiagType


MM_QUALIFIERS_DOCUMENTATION = {
    #
    "abbreviation": """\
The two character abbreviation of the matrix qualifier.""".replace("\n", " "),
    #
    "conjugate": """\
Whether the matrix is conjugate.""".replace("\n", " "),
    #
    "uplo": """\
The :py:class:`~nvmath.bindings.cublas.FillMode` of the matrix. e.g. upper, lower...""".replace("\n", " "),
    #
    "diag": """\
The :py:class:`~nvmath.bindings.cublas.DiagType` of the matrix. e.g. unit, non-unit...""".replace("\n", " "),
    #
    "incx": """\
The direction to read the diagonal. +1 for forward; -1 for reverse.""".replace("\n", " "),
    #
    "properties": """\
The guarantees asserted about the values of the matrix; zero when nothing is asserted. It
must be set through the corresponding keyword of ``create()``, such as
``positive_definite``, and never written to directly.""".replace("\n", " "),
    #
    "positive_definite": """\
Whether the matrix is guaranteed to be positive definite, which is recorded in
``properties``. It is a claim about the values and is never verified.""".replace("\n", " "),
    #
}


# We name this variable as foo_bar_dtype, so that the docstrings format correctly
# Docstrings for custom dtypes are defined in docs/sphinx/conf.py
matrix_qualifiers_dtype = np.dtype(
    [
        ("abbreviation", "U2"),
        ("conjugate", np.bool_),
        ("uplo", np.int8),
        ("diag", np.int8),
        ("incx", np.int8),
        ("properties", np.int8),
    ]
)

"""A NumPy array of type :class:`matrix_qualifiers_dtype`.

    .. seealso::
        :class:`GeneralMatrixQualifier`, :class:`HermitianMatrixQualifier`,
        :class:`SymmetricMatrixQualifier`, :class:`TriangularMatrixQualifier`
        :class:`DiagonalMatrixQualifier`, :class:`matrix_qualifiers_dtype`
"""
MatrixQualifier: typing.TypeAlias = npt.NDArray


class MatrixQualifierConstructor(abc.ABC):
    abbreviation: typing.ClassVar[str]

    def __init__(self):
        msg = f"The {self.__class__.__name__} constructor should not be called. Use {self.__class__.__name__}.create() instead."
        raise RuntimeError(msg)

    @classmethod
    def create(
        cls,
        conjugate: bool = False,
        uplo: FillMode = FillMode.FULL,
        diag: DiagType = DiagType.NON_UNIT,
        incx: typing.Literal[-1, 1, 0] = 0,
        properties: MatrixProperty = MatrixProperty.NONE,
    ):
        return np.array((cls.abbreviation, conjugate, uplo, diag, incx, properties), dtype=matrix_qualifiers_dtype)

    @classmethod
    def is_valid(cls, other: MatrixQualifier) -> np.bool_:
        """Return ``True`` if all elements of `other` are valid examples of the
        :class:`matrix_qualifiers_dtype` constructed by this class."""
        return np.all(other["abbreviation"] == cls.abbreviation) and np.bool_(
            all(
                n in other.dtype.names  # type: ignore[operator]
                for n in ("conjugate",)
            )
        )

    @classmethod
    def to_string(cls, other: MatrixQualifier) -> str:
        """Return a pretty string representation of `other`."""
        # ``properties`` is a NumPy int in the record; ``int()`` normalizes it for the
        # enum lookup and ``str()`` renders the flag by name.
        return (
            f"({other['abbreviation']}, conjugate={other['conjugate']}, "
            f"uplo={FillMode(other['uplo']).name}, "
            f"diag={DiagType(other['diag']).name}, incx={other['incx']}, "
            f"properties={MatrixProperty(int(other['properties'])).name})"
        )


@utils.docstring_decorator(MM_QUALIFIERS_DOCUMENTATION, skip_missing=False)
class GeneralMatrixQualifier(MatrixQualifierConstructor):
    """A class which constructs and validates :class:`matrix_qualifiers_dtype` for a general
    rectangular matrix.

    Examples:

        >>> import numpy as np
        >>> from nvmath.linalg import GeneralMatrixQualifier, matrix_qualifiers_dtype

        Create a general matrix qualifier:

        >>> GeneralMatrixQualifier.create()  # doctest: +ELLIPSIS
        array(('ge', False, 2, 0, 0, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create a conjugate general matrix qualifier:

        >>> GeneralMatrixQualifier.create(conjugate=True)  # doctest: +ELLIPSIS
        array(('ge', True, 2, 0, 0, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create an array of general matrix qualifiers:

        >>> np.full(
        ...     2, GeneralMatrixQualifier.create(), dtype=matrix_qualifiers_dtype
        ... )  # doctest: +ELLIPSIS
        array([('ge', False, 2, 0, 0, 0), ('ge', False, 2, 0, 0, 0)],
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

    .. seealso::
        :class:`GeneralMatrixQualifier`, :class:`HermitianMatrixQualifier`,
        :class:`SymmetricMatrixQualifier`, :class:`TriangularMatrixQualifier`
        :class:`DiagonalMatrixQualifier`, :class:`matrix_qualifiers_dtype`
    """

    abbreviation: typing.ClassVar[str] = "ge"

    @classmethod
    def create(  # type: ignore[override]
        cls,
        conjugate: bool = False,
    ):
        """Return a :class:`np.ndarray` of type :class:`matrix_qualifiers_dtype` whose
        element describes a general matrix.

        Args:
            conjugate: {conjugate}

        """
        return super().create(conjugate=conjugate)


@utils.docstring_decorator(MM_QUALIFIERS_DOCUMENTATION, skip_missing=False)
class DiagonalMatrixQualifier(MatrixQualifierConstructor):
    """A class which constructs and validates :class:`matrix_qualifiers_dtype` for a
    diagonal matrix.

    Examples:

        >>> import numpy as np
        >>> from nvmath.linalg import (
        ...     DiagonalMatrixQualifier,
        ...     GeneralMatrixQualifier,
        ...     matrix_qualifiers_dtype,
        ... )

        Create a diagonal matrix qualifier:

        >>> DiagonalMatrixQualifier.create()  # doctest: +ELLIPSIS
        array(('dg', False, 2, 0, 1, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create a conjugate diagonal matrix qualifier:

        >>> DiagonalMatrixQualifier.create(conjugate=True)  # doctest: +ELLIPSIS
        array(('dg', True, 2, 0, 1, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create an array of matrix qualifiers with one general and one diagonal matrix:

        >>> qualifiers = np.full(
        ...     2,
        ...     GeneralMatrixQualifier.create(),
        ...     dtype=matrix_qualifiers_dtype,
        ... )
        >>> qualifiers[1] = DiagonalMatrixQualifier.create()
        >>> qualifiers  # doctest: +ELLIPSIS
        array([('ge', False, 2, 0, 0, 0), ('dg', False, 2, 0, 1, 0)],
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

    .. seealso::
        :class:`GeneralMatrixQualifier`, :class:`HermitianMatrixQualifier`,
        :class:`SymmetricMatrixQualifier`, :class:`TriangularMatrixQualifier`
        :class:`DiagonalMatrixQualifier`, :class:`matrix_qualifiers_dtype`
    """

    abbreviation: typing.ClassVar[str] = "dg"

    @classmethod
    def create(  # type: ignore[override]
        cls,
        conjugate: bool = False,
        incx: typing.Literal[-1, 1] = 1,
    ):
        """Return a :class:`np.ndarray` of type :class:`matrix_qualifiers_dtype` whose
        element describes a diagonal matrix.

        Args:
            conjugate: {conjugate}

            incx: {incx}
        """
        if incx not in (-1, 1):
            raise ValueError(f"The 'incx' parameter must be '-1' or '1' not {incx}")
        return super().create(conjugate, incx=incx)

    @classmethod
    def is_valid(cls, other):
        return super().is_valid(other) and np.all(np.logical_or(other["incx"] == -1, other["incx"] == 1))


@utils.docstring_decorator(MM_QUALIFIERS_DOCUMENTATION, skip_missing=False)
class SquareMatrixQualifier(MatrixQualifierConstructor, abc.ABC):
    @classmethod
    def create(  # type: ignore[override]
        cls,
        conjugate: bool = False,
        uplo: FillMode = FillMode.LOWER,
        **kwargs,
    ):
        if uplo not in (FillMode.UPPER, FillMode.LOWER):
            raise ValueError(f"The 'uplo' parameter must be 'UPPER' or 'LOWER', not {uplo}.")
        return super().create(conjugate, uplo=uplo, **kwargs)

    @classmethod
    def is_valid(cls, other):
        return super().is_valid(other) and np.all(
            np.logical_or(other["uplo"] == FillMode.UPPER, other["uplo"] == FillMode.LOWER)
        )


@utils.docstring_decorator(MM_QUALIFIERS_DOCUMENTATION, skip_missing=False)
class HermitianMatrixQualifier(SquareMatrixQualifier):
    """A class which constructs and validates :class:`matrix_qualifiers_dtype` for a
    hermitian matrix.

    Examples:

        >>> import numpy as np
        >>> from nvmath.linalg import (
        ...     HermitianMatrixQualifier,
        ...     GeneralMatrixQualifier,
        ...     matrix_qualifiers_dtype,
        ... )

        Create a hermitian matrix qualifier:

        >>> HermitianMatrixQualifier.create()  # doctest: +ELLIPSIS
        array(('he', False, 0, 0, 0, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create a conjugate hermitian matrix qualifier:

        >>> HermitianMatrixQualifier.create(conjugate=True)  # doctest: +ELLIPSIS
        array(('he', True, 0, 0, 0, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create a hermitian matrix qualifier which also guarantees that the values are
        positive definite, so that a Cholesky factorization may be selected:

        >>> HermitianMatrixQualifier.create(positive_definite=True)  # doctest: +ELLIPSIS
        array(('he', False, 0, 0, 0, 1),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create an array of matrix qualifiers with one general and one hermitian matrix:

        >>> qualifiers = np.full(
        ...     2,
        ...     GeneralMatrixQualifier.create(),
        ...     dtype=matrix_qualifiers_dtype,
        ... )
        >>> qualifiers[1] = HermitianMatrixQualifier.create()
        >>> qualifiers  # doctest: +ELLIPSIS
        array([('ge', False, 2, 0, 0, 0), ('he', False, 0, 0, 0, 0)],
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

    .. seealso::
        :class:`GeneralMatrixQualifier`, :class:`HermitianMatrixQualifier`,
        :class:`SymmetricMatrixQualifier`, :class:`TriangularMatrixQualifier`
        :class:`DiagonalMatrixQualifier`, :class:`matrix_qualifiers_dtype`
    """

    abbreviation: typing.ClassVar[str] = "he"

    @classmethod
    def create(  # type: ignore[override]
        cls,
        conjugate: bool = False,
        uplo: FillMode = FillMode.LOWER,
        positive_definite: bool = False,
    ):
        """Return a :class:`np.ndarray` of type :class:`matrix_qualifiers_dtype` whose
        element describes a hermitian matrix.

        Args:
            conjugate: {conjugate}

            uplo: {uplo}

            positive_definite: {positive_definite}
        """
        return super().create(
            conjugate,
            uplo,
            properties=MatrixProperty.POSITIVE_DEFINITE if positive_definite else MatrixProperty.NONE,
        )


@utils.docstring_decorator(MM_QUALIFIERS_DOCUMENTATION, skip_missing=False)
class SymmetricMatrixQualifier(SquareMatrixQualifier):
    """A class which constructs and validates :class:`matrix_qualifiers_dtype` for a
    symmetric matrix.

    Examples:

        >>> import numpy as np
        >>> from nvmath.linalg import (
        ...     SymmetricMatrixQualifier,
        ...     GeneralMatrixQualifier,
        ...     matrix_qualifiers_dtype,
        ... )

        Create a symmetric matrix qualifier:

        >>> SymmetricMatrixQualifier.create()  # doctest: +ELLIPSIS
        array(('sy', False, 0, 0, 0, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create a conjugate symmetric matrix qualifier:

        >>> SymmetricMatrixQualifier.create(conjugate=True)  # doctest: +ELLIPSIS
        array(('sy', True, 0, 0, 0, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create a symmetric matrix qualifier which also guarantees that the
        values are positive definite:

        >>> SymmetricMatrixQualifier.create(positive_definite=True)  # doctest: +ELLIPSIS
        array(('sy', False, 0, 0, 0, 1),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create an array of matrix qualifiers with one general and one symmetric matrix:

        >>> qualifiers = np.full(
        ...     2,
        ...     GeneralMatrixQualifier.create(),
        ...     dtype=matrix_qualifiers_dtype,
        ... )
        >>> qualifiers[1] = SymmetricMatrixQualifier.create()
        >>> qualifiers  # doctest: +ELLIPSIS
        array([('ge', False, 2, 0, 0, 0), ('sy', False, 0, 0, 0, 0)],
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

    .. seealso::
        :class:`GeneralMatrixQualifier`, :class:`HermitianMatrixQualifier`,
        :class:`SymmetricMatrixQualifier`, :class:`TriangularMatrixQualifier`
        :class:`DiagonalMatrixQualifier`, :class:`matrix_qualifiers_dtype`
    """

    abbreviation: typing.ClassVar[str] = "sy"

    @classmethod
    def create(  # type: ignore[override]
        cls,
        conjugate: bool = False,
        uplo: FillMode = FillMode.LOWER,
        positive_definite: bool = False,
    ):
        """Return a :class:`np.ndarray` of type :class:`matrix_qualifiers_dtype` whose
        element describes a symmetric matrix.

        Args:
            conjugate: {conjugate}

            uplo: {uplo}

            positive_definite: {positive_definite}
        """
        return super().create(
            conjugate,
            uplo,
            properties=MatrixProperty.POSITIVE_DEFINITE if positive_definite else MatrixProperty.NONE,
        )


@utils.docstring_decorator(MM_QUALIFIERS_DOCUMENTATION, skip_missing=False)
class TriangularMatrixQualifier(SquareMatrixQualifier):
    """A class which constructs and validates :class:`matrix_qualifiers_dtype` for a
    triangular matrix.

    Examples:

        >>> import numpy as np
        >>> from nvmath.linalg import (
        ...     TriangularMatrixQualifier,
        ...     GeneralMatrixQualifier,
        ...     matrix_qualifiers_dtype,
        ... )

        Create a triangular matrix qualifier:

        >>> TriangularMatrixQualifier.create()  # doctest: +ELLIPSIS
        array(('tr', False, 0, 0, 0, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create a conjugate triangular matrix qualifier:

        >>> TriangularMatrixQualifier.create(conjugate=True)  # doctest: +ELLIPSIS
        array(('tr', True, 0, 0, 0, 0),
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

        Create an array of matrix qualifiers with one general and one triangular matrix:

        >>> qualifiers = np.full(
        ...     2,
        ...     GeneralMatrixQualifier.create(),
        ...     dtype=matrix_qualifiers_dtype,
        ... )
        >>> qualifiers[1] = TriangularMatrixQualifier.create()
        >>> qualifiers  # doctest: +ELLIPSIS
        array([('ge', False, 2, 0, 0, 0), ('tr', False, 0, 0, 0, 0)],
              dtype=[('abbreviation', '<U2'), ('conjugate', '?'), ...

    .. seealso::
        :class:`GeneralMatrixQualifier`, :class:`HermitianMatrixQualifier`,
        :class:`SymmetricMatrixQualifier`, :class:`TriangularMatrixQualifier`
        :class:`DiagonalMatrixQualifier`, :class:`matrix_qualifiers_dtype`
    """

    abbreviation: typing.ClassVar[str] = "tr"

    @classmethod
    def create(  # type: ignore[override]
        cls,
        conjugate: bool = False,
        uplo: FillMode = FillMode.LOWER,
        diag: DiagType = DiagType.NON_UNIT,
    ):
        """Return a :class:`np.ndarray` of type :class:`matrix_qualifiers_dtype` whose
        element describes a triangular matrix.

        Args:
            conjugate: {conjugate}

            uplo: {uplo}

            diag: {diag}
        """
        if diag not in (DiagType.UNIT, DiagType.NON_UNIT):
            raise ValueError(f"The 'diag' parameter must be 'UNIT' or 'NON_UNIT', not {diag}.")
        return super().create(conjugate, diag=diag, uplo=uplo)

    @classmethod
    def is_valid(cls, other):
        return super().is_valid(other) and np.all(
            np.logical_or(other["diag"] == DiagType.UNIT, other["diag"] == DiagType.NON_UNIT)
        )
