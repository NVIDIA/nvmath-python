# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Qualifier vocabulary that can/should ideally be shared across nvmath domains.

Only dense linalg uses it today. It lives here, dependency-free apart
from :mod:`enum`, so that the other domains can adopt the same
encoding instead of inventing their own.
"""

__all__ = [
    "MatrixProperty",
]

import enum


class MatrixProperty(enum.IntFlag):
    """
    Guarantees about the *values* of a matrix, for use with matrix qualifiers.

    A property is recorded in the ``properties`` field of a matrix qualifier,
    where it complements the structure that the qualifier names. The structure
    says which elements are stored and how they are to be read; a property says
    nothing about that, and instead asserts something about the numbers stored
    there, which may widen the set of algorithms an operation can choose from.

    Properties compose with ``|`` and are never verified; ``NONE`` asserts
    nothing. Set them through the corresponding keyword of the qualifier's
    ``create()``, such as ``positive_definite``, rather than by writing to the
    field directly.
    """

    #: No guarantee is made about the values.
    NONE = 0

    #: The matrix is symmetric or hermitian positive definite.
    POSITIVE_DEFINITE = enum.auto()
