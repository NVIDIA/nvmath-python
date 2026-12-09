# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath.internal.tensor_ifc_numpy import NumpyTensor

_base = np.arange(48, dtype=np.float64).reshape(6, 8)

_ARRAYS = {
    "contiguous": _base,
    "fortran": np.asfortranarray(_base),
    "strided": _base[1::2, ::3],
    "negative_stride": _base[::-1, ::-2],
    "transposed": _base.T,
    "readonly": np.frombuffer(b"\x01\x02\x03\x04\x05\x06\x07\x08", dtype=np.uint8),
    "zero_size": np.empty((0, 4), dtype=np.float32),
    "zero_dim": np.array(3.0),
    "structured": np.zeros(4, dtype=[("a", np.int32), ("b", np.float64)]),
    "float16": np.ones(5, dtype=np.float16),
    "complex64": np.ones(5, dtype=np.complex64),
    "complex128": np.ones(5, dtype=np.complex128),
    "bool": np.ones(5, dtype=np.bool_),
    "big_endian": np.ones(5, dtype=">f8"),
    "object": np.array([1, "a", None], dtype=object),
    "datetime64": np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
    "timedelta64": np.array([1, 2], dtype="timedelta64[s]"),
}


@pytest.mark.parametrize("name", list(_ARRAYS))
def test_get_numpy_ndarray_ptr_matches_ctypes(name):
    arr = _ARRAYS[name]
    assert get_numpy_ndarray_ptr(arr) == arr.ctypes.data


@pytest.mark.parametrize("name", list(_ARRAYS))
def test_numpy_tensor_data_ptr(name):
    arr = _ARRAYS[name]
    assert NumpyTensor(arr).data_ptr == arr.ctypes.data


def test_get_numpy_ndarray_ptr_bfloat16():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    arr = np.ones(5, dtype=ml_dtypes.bfloat16)
    assert get_numpy_ndarray_ptr(arr) == arr.ctypes.data


def test_get_numpy_ndarray_ptr_not_cached():
    a, b = np.zeros(4), np.zeros(8)
    tensor = NumpyTensor(a)
    assert tensor.data_ptr == a.ctypes.data
    tensor.tensor = b
    assert tensor.data_ptr == b.ctypes.data
