# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from cpython.buffer cimport PyObject_GetBuffer, PyBuffer_Release, Py_buffer, PyBUF_STRIDES
from libc.stdint cimport intptr_t


cpdef intptr_t get_numpy_ndarray_ptr(object arr) except? 0:
    """
    Returns the address of the first element of a ``numpy.ndarray``.

    Equivalent to ``arr.ctypes.data`` but much cheaper, as the address is read
    through the buffer protocol.
    """
    cdef Py_buffer view
    # PyBUF_STRIDES works for any ndarray. Unlike PyBUF_RECORDS_RO, it does not
    # request the dtype format, which NumPy cannot provide for e.g. datetime64,
    # StringDType or ml_dtypes types.
    PyObject_GetBuffer(arr, &view, PyBUF_STRIDES)
    cdef intptr_t ptr = <intptr_t>view.buf
    PyBuffer_Release(&view)
    return ptr
