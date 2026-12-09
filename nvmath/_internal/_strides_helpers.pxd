# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# distutils: include_dirs = nvmath/internal/_layout

cimport cython
from libc.stdint cimport int32_t, int64_t
from libcpp.vector cimport vector


# Reuse nvmath/internal/include/_layout.hpp to keep StridedLayout's ordering and tie rules.
cdef extern from "../include/_layout.hpp" namespace "nvmath_strided_layout":
    ctypedef int32_t axis_t
    ctypedef vector[axis_t] axis_vec_t
    void _order_from_strides(axis_vec_t& indices, const int64_t* shape,
                             const int64_t* strides, int ndim) except + nogil


cdef inline int fill_stride_order(
    const int64_t* shape,
    const int64_t* strides,
    int ndim,
    axis_vec_t& out_axes
) except -1 nogil:
    """Fill the slowest-first axis order used by StridedLayout.

    Args:
        shape: ndim axis extents.
        strides: ndim strides in a common unit, or NULL to use ascending axis indices.
        ndim: Number of axes.
        out_axes: Output vector, resized to ndim.

    Returns:
        0 on success. The ordering matches compute_stride_order.
    """
    _order_from_strides(out_axes, shape, strides, ndim)
    return 0


cdef inline int fill_element_strides(
    const int64_t* byte_strides,
    int ndim,
    int64_t itemsize,
    int64_t* out_strides
) except -1 nogil:
    """Fill element strides by exact division of byte strides.

    Args:
        byte_strides: ndim strides in bytes.
        ndim: Number of strides.
        itemsize: Element size in bytes.
        out_strides: Output for ndim element strides; may alias byte_strides.

    Returns:
        0 on success.

    Raises:
        ValueError: A byte stride is not divisible by itemsize. Earlier entries may
            already be written.
    """
    cdef int i
    cdef int64_t stride
    for i in range(ndim):
        stride = byte_strides[i]
        if stride % itemsize != 0:
            raise ValueError("strides must be divisible by itemsize")
        out_strides[i] = stride // itemsize
    return 0


@cython.overflowcheck(True)
cdef inline int fill_byte_strides(
    const int64_t* element_strides,
    int ndim,
    int64_t itemsize,
    int64_t* out_strides
) except -1 nogil:
    """Fill byte strides with checked int64 multiplication.

    Args:
        element_strides: ndim strides in elements.
        ndim: Number of strides.
        itemsize: Element size in bytes.
        out_strides: Output for ndim byte strides; may alias element_strides.

    Returns:
        0 on success.

    Raises:
        OverflowError: A byte stride exceeds int64. Earlier entries may already be
            written.
    """
    cdef int i
    for i in range(ndim):
        out_strides[i] = element_strides[i] * itemsize
    return 0


cdef inline void _zero_empty_strides(
    int ndim,
    int64_t volume,
    int64_t* out_strides
) noexcept nogil:
    """Zero all strides of an empty tensor.

    Args:
        ndim: Number of strides.
        volume: Product of the tensor's extents.
        out_strides: Strides to zero in place if volume is zero.
    """
    cdef int i
    if volume == 0:
        for i in range(ndim):
            out_strides[i] = 0


@cython.overflowcheck(True)
cdef inline int64_t fill_contiguous_strides(
    const int64_t* shape,
    int ndim,
    char order,
    int64_t* out_strides
) except? -1 nogil:
    """Fill C- or F-order element strides and compute the tensor volume.

    Args:
        shape: ndim axis extents.
        ndim: Number of axes.
        order: 'C' (last axis fastest) or 'F' (first axis fastest).
        out_strides: Output for ndim element strides; must not overlap shape. All
            strides are zero if the volume is zero.

    Returns:
        Product of the extents.

    Raises:
        ValueError: order is neither 'C' nor 'F'.
        OverflowError: A stride or the volume exceeds int64.
    """
    cdef int i, axis, step
    if order == b'C':
        axis = ndim - 1
        step = -1
    elif order == b'F':
        axis = 0
        step = 1
    else:
        raise ValueError("order must be 'C' or 'F'")

    cdef int64_t stride = 1
    for i in range(ndim):
        out_strides[axis] = stride
        stride *= shape[axis]
        axis += step
    _zero_empty_strides(ndim, stride, out_strides)
    return stride


@cython.overflowcheck(True)
cdef inline int64_t fill_dense_strides(
    const int64_t* shape,
    int ndim,
    const axis_t* slowest_axes,
    int64_t* out_strides
) except? -1 nogil:
    """Fill element strides for a specified memory order and compute the tensor volume.

    Args:
        shape: ndim axis extents.
        ndim: Number of axes.
        slowest_axes: Permutation of range(ndim), from slowest to fastest axis. The
            caller validates the permutation.
        out_strides: Output for ndim element strides; must not overlap the inputs.
            All strides are zero if the volume is zero.

    Returns:
        Product of the extents.

    Raises:
        OverflowError: A stride or the volume exceeds int64.
    """
    cdef int i, axis
    cdef int64_t stride = 1
    for i in range(ndim - 1, -1, -1):
        axis = slowest_axes[i]
        out_strides[axis] = stride
        stride *= shape[axis]
    _zero_empty_strides(ndim, stride, out_strides)
    return stride
