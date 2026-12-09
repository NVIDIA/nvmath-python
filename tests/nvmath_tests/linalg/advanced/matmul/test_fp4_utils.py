# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from nvmath.linalg.advanced.helpers.matmul import _FP4_DECODE_VALUES

from .fp4_utils import Fp4Helper


@pytest.mark.parametrize("transpose", (False, True))
def test_fp4_absdiff_matches_scalar_reference(transpose):
    helper = Fp4Helper()

    # Start with all 16 encodings of the FP4 format, including both signs of zero.
    values = list(_FP4_DECODE_VALUES)

    # Include rounding boundaries and the nearest float64 value on either side.
    for midpoint in helper.rranges[:-1]:
        values.extend((np.nextafter(midpoint, -np.inf), midpoint, np.nextafter(midpoint, np.inf)))

    # Check inputs outside the FP4 range, including values FP4 cannot represent.
    values.extend((-np.finfo(np.float64).max, np.finfo(np.float64).max, np.nan, -np.inf, np.inf))

    # Reorder duplicate values to check that each error keeps its input position.
    quantized = np.asarray([values, values[::-1]])

    # Also exercise a non-contiguous array view.
    if transpose:
        quantized = quantized.T

    # Use a fixed reference so each expected error is easy to check individually.
    errors = helper.absdiff(quantized, np.ones_like(quantized))

    # Compare every array result with the original scalar interval lookup.
    for value, error in zip(quantized.flat, errors.flat, strict=False):
        left, right = helper.range(value)
        # The error is zero inside the interval,
        # otherwise the distance to its nearest boundary.
        assert error == max(left - 1.0, 1.0 - right, 0.0)
