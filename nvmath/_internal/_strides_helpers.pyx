# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# cython: annotation_typing=False

# Keep Python annotations descriptive; native scalar types are explicit below.
from collections.abc import Iterable, Sequence

cimport cython
from cpython.number cimport PyNumber_Index
from cpython.ref cimport Py_INCREF
from cpython.sequence cimport PySequence_Check
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM
from libcpp.vector cimport vector


def to_element_strides(
    tuple byte_strides,
    Py_ssize_t itemsize
) -> tuple[int, ...]:
    """Convert byte strides to element strides by floor division.

    Does not check whether byte strides are multiples of itemsize.

    Args:
        byte_strides: Strides in bytes.
        itemsize: Element size in bytes.

    Returns:
        Element strides in the same axis order.
    """
    cdef Py_ssize_t ndim = len(byte_strides)
    cdef Py_ssize_t i, stride
    cdef object value
    cdef tuple result = PyTuple_New(ndim)
    for i in range(ndim):
        stride = byte_strides[i]
        # Keep Python floor-division semantics, including for negative strides.
        value = stride // itemsize
        # PyTuple_SET_ITEM steals a reference; value retains its own.
        Py_INCREF(value)
        PyTuple_SET_ITEM(result, i, value)
    return result


@cython.overflowcheck(True)
def to_byte_strides(
    tuple element_strides,
    Py_ssize_t itemsize
) -> tuple[int, ...]:
    """Convert element strides to byte strides with checked multiplication.

    Args:
        element_strides: Strides in elements.
        itemsize: Element size in bytes.

    Returns:
        Byte strides in the same axis order.

    Raises:
        OverflowError: A byte stride exceeds Py_ssize_t.
    """
    cdef Py_ssize_t ndim = len(element_strides)
    cdef Py_ssize_t i, stride
    cdef object value
    cdef tuple result = PyTuple_New(ndim)
    for i in range(ndim):
        stride = element_strides[i]
        value = stride * itemsize
        # PyTuple_SET_ITEM steals a reference; value retains its own.
        Py_INCREF(value)
        PyTuple_SET_ITEM(result, i, value)
    return result


cdef tuple _compute_contiguous_strides(
    object shape,
    str order,
    object min_stride
):
    """Compute C- or F-order element strides.

    Args:
        shape: Axis extents.
        order: "C" (last axis fastest) or "F" (first axis fastest).
        min_stride: Stride of the fastest axis.

    Returns:
        Element strides, one per axis, in the same order as shape.

    Raises:
        ValueError: order is neither "C" nor "F".
    """
    cdef bint column_major
    if order == "C":
        column_major = False
    elif order == "F":
        column_major = True
    else:
        raise ValueError(f"Invalid order: {order}")

    cdef Py_ssize_t ndim = len(shape)
    cdef Py_ssize_t i, axis
    cdef list strides = [None] * ndim
    cdef object stride = min_stride
    for i in range(ndim):
        axis = i if column_major else ndim - 1 - i
        strides[axis] = stride
        stride *= shape[axis]
    return tuple(strides)


cdef tuple _compute_strides_from_axes(
    object shape,
    object axis_order,
    object min_stride
):
    """Compute element strides for an axis permutation.

    Args:
        shape: Axis extents.
        axis_order: Permutation of range(len(shape)), from fastest to slowest axis.
            Sequences and one-shot iterables are accepted.
        min_stride: Stride of the fastest axis.

    Returns:
        Element strides, one per axis, in the same order as shape.

    Raises:
        ValueError: axis_order is not a permutation of range(len(shape)).
    """
    # Axis permutations are fastest-first; materialize one-shot iterators once.
    if not PySequence_Check(axis_order):
        axis_order = tuple(axis_order)
    cdef Py_ssize_t ndim = len(shape)
    cdef Py_ssize_t num_axes = len(axis_order)
    if num_axes != ndim:
        raise ValueError(f"axis_order length ({num_axes}) must equal shape length ({ndim})")

    cdef Py_ssize_t i, axis
    cdef list strides = [None] * ndim
    cdef object stride = min_stride
    for i in range(ndim):
        axis = PyNumber_Index(axis_order[i])
        if axis < 0 or axis >= ndim:
            raise ValueError(f"axis_order must be permutation of range({ndim}): {axis_order}")
        # Unfilled entries also track which axes have been visited.
        if strides[axis] is not None:
            raise ValueError(f"axis_order must not contain duplicates: {axis_order}")
        strides[axis] = stride
        stride *= shape[axis]
    return tuple(strides)


def compute_strides(
    shape: Sequence[int],
    order: str | Iterable[int] = "C",
    min_stride: int = 1
) -> tuple[int, ...]:
    """Compute element strides for a contiguous order or an axis permutation.

    Args:
        shape: Axis extents.
        order: "C" (last axis fastest), "F" (first axis fastest), or a permutation of
            range(len(shape)) listing axes from fastest to slowest.
        min_stride: Stride of the fastest axis.

    Returns:
        Element strides, one per axis, in the same order as shape.
        A zero extent makes all slower strides zero.

    Raises:
        ValueError: order is not "C", "F", or a valid permutation.
    """
    if isinstance(order, str):
        return _compute_contiguous_strides(shape, order, min_stride)
    return _compute_strides_from_axes(shape, order, min_stride)


def compute_axis_order(
    strides: Sequence[int],
    shape: Sequence[int] | None = None
) -> tuple[int, ...]:
    """Order axes by ascending signed stride.

    Args:
        strides: Strides, all in the same unit (bytes or elements).
        shape: Optional extents. When given, smaller extents sort first among
            equal strides.

    Returns:
        Axis indices sorted by stride, then extent if given, then axis index. For
        positive strides, this is fastest-first order.

    Raises:
        ValueError: shape and strides have different lengths.
    """
    cdef Py_ssize_t ndim = len(strides)
    cdef list keys
    if shape is None:
        keys = sorted(zip(strides, range(ndim), strict=True))
        return tuple(axis for _, axis in keys)
    keys = sorted(zip(strides, shape, range(ndim), strict=True))
    return tuple(axis for _, _, axis in keys)


def compute_stride_order(
    shape: Sequence[int],
    strides: Sequence[int]
) -> tuple[int, ...]:
    """Compute the slowest-first axis order used by StridedLayout.

    Args:
        shape: Axis extents.
        strides: Strides, all in the same unit (bytes or elements).

    Returns:
        Axis indices sorted by descending absolute stride. Equal nonzero magnitudes
        sort by descending extent, then axis index; zero strides sort by axis index.

    Raises:
        ValueError: shape and strides have different lengths.
    """
    cdef int ndim = len(shape)
    if len(strides) != ndim:
        raise ValueError("shape and strides must have the same length")
    cdef vector[int64_t] native_shape = shape
    cdef vector[int64_t] native_strides = strides
    cdef axis_vec_t order
    fill_stride_order(native_shape.data(), native_strides.data(), ndim, order)
    return tuple(order)


def compute_matrix_strides(
    shape: Sequence[int],
    ld: int,
    arrangement: str
) -> tuple[int, int, int]:
    """Compute strides for adjacent matrices with a specified leading dimension.

    Args:
        shape: Matrix extents (rows, columns), excluding batch dimensions.
        ld: Leading dimension in elements.
        arrangement: "col_major" or "row_major".

    Returns:
        Element strides (batch, row, column). The batch stride includes any padding
        introduced by ld.

    Raises:
        ValueError: arrangement is neither "col_major" nor "row_major".
    """
    if arrangement == "col_major":
        return (ld * shape[1], 1, ld)
    if arrangement == "row_major":
        return (ld * shape[0], ld, 1)
    raise ValueError("arrangement must be 'col_major' or 'row_major'")
