# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import sys

import numpy as np
import pytest

from nvmath._internal._strides_helpers import (
    compute_axis_order,
    compute_matrix_strides,
    compute_stride_order,
    compute_strides,
    to_byte_strides,
    to_element_strides,
)


@pytest.mark.parametrize(
    "element_strides,itemsize,expected",
    [
        ((), 8, ()),
        ((0, -2048, 1024, 1), 8, (0, -16384, 8192, 8)),
        ((sys.maxsize,), 2, OverflowError),
    ],
)
def test_to_byte_strides(element_strides, itemsize, expected):
    if expected is OverflowError:
        with pytest.raises(OverflowError):
            to_byte_strides(element_strides, itemsize)
    else:
        assert to_byte_strides(element_strides, itemsize) == expected


@pytest.mark.parametrize(
    "byte_strides,itemsize,expected",
    [
        ((), 8, ()),
        ((0, 8, -16), 8, (0, 1, -2)),
        ((-(2**63),), 8, (-(2**60),)),
        ((3, -3), 2, (1, -2)),
    ],
)
def test_to_element_strides(byte_strides, itemsize, expected):
    assert to_element_strides(byte_strides, itemsize) == expected


@pytest.mark.parametrize(
    "shape,order,min_stride,expected",
    [
        ((), "C", 1, ()),
        ((), "F", 1, ()),
        ((), (), 1, ()),
        ((8,), "C", 1, (1,)),
        ((2, 3, 4), "C", 1, np.empty((2, 3, 4), dtype=np.uint8, order="C").strides),
        ((2, 3, 4), "F", 1, np.empty((2, 3, 4), dtype=np.uint8, order="F").strides),
        ((2, 3, 4), (1, 0, 2), 1, (3, 1, 6)),
        ([2, 3, 4], [1, 0, 2], 1, (3, 1, 6)),
        (np.array([2, 3, 4]), np.array([1, 0, 2]), 1, (3, 1, 6)),
        ((2, 3, 4), iter((1, 0, 2)), 1, (3, 1, 6)),
        ((2, 3, 4), "C", 5, (60, 20, 5)),
        ((2, 3, 4), "F", 5, (5, 10, 30)),
        ((2, 3, 4), (1, 0, 2), 5, (15, 5, 30)),
        ((0, 4), "C", 1, (4, 1)),
        ((2, 0, 4), "C", 1, (0, 4, 1)),
        ((2, 0, 4), "F", 1, (1, 2, 0)),
        ((2, 0, 4), (2, 1, 0), 1, (0, 4, 1)),
        ((2, 3), "C", 0, (0, 0)),
        ((2, 3), (1, 0), 0, (0, 0)),
        ((2, 2**100), "C", 1, (2**100, 1)),
        ((2, 2**100), (1, 0), 1, (2**100, 1)),
        ((2, 3), "F", 2**100, (2**100, 2**101)),
        ((2, 3), (1, 0), 2**100, (3 * 2**100, 2**100)),
        ((2, 3), "K", 1, ValueError),
        ((2, 3), (0,), 1, ValueError),
        ((2, 3), (0, 0), 1, ValueError),
        ((2, 3), (0, 2), 1, ValueError),
        ((2, 3), (-1, 0), 1, ValueError),
    ],
)
def test_compute_strides(shape, order, min_stride, expected):
    if expected is ValueError:
        with pytest.raises(ValueError):
            compute_strides(shape, order, min_stride)
    else:
        assert compute_strides(shape, order, min_stride) == expected


@pytest.mark.parametrize(
    "strides,shape,expected",
    [
        ((), None, ()),
        ((1, 1), None, (0, 1)),
        ((1, 1), (2, 1), (1, 0)),
        ((2, 1, 1), (1, 2, 1), (2, 1, 0)),
        ((0, 0), (3, 2), (1, 0)),
        ((-1, 2), None, (0, 1)),
        ((1,), (2, 3), ValueError),
    ],
)
def test_compute_axis_order(strides, shape, expected):
    if expected is ValueError:
        with pytest.raises(ValueError):
            compute_axis_order(strides, shape)
    else:
        assert compute_axis_order(strides, shape) == expected


@pytest.mark.parametrize(
    "shape,strides,expected",
    [
        ((), (), ()),
        ((2, 1), (1, 1), (0, 1)),
        ((1, 2, 1), (2, 1, 1), (0, 1, 2)),
        ((3, 2), (0, 0), (0, 1)),
        ((2, 3), (-1, 2), (1, 0)),
        ((2, 3), (-(2**63), 2**63 - 1), (0, 1)),
        ((2, 3), (1,), ValueError),
    ],
)
def test_compute_stride_order(shape, strides, expected):
    if expected is ValueError:
        with pytest.raises(ValueError):
            compute_stride_order(shape, strides)
    else:
        assert compute_stride_order(shape, strides) == expected


@pytest.mark.parametrize(
    "arrangement,expected",
    [("col_major", (40, 1, 8)), ("row_major", (24, 8, 1)), ("col-major", ValueError)],
)
def test_compute_matrix_strides(arrangement, expected):
    if expected is ValueError:
        with pytest.raises(ValueError, match="arrangement"):
            compute_matrix_strides((3, 5), 8, arrangement)
    else:
        assert compute_matrix_strides((3, 5), 8, arrangement) == expected
