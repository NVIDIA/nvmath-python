# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Interface class to encapsulate low-level calls to get algorithm capabilities information.
"""

__all__ = ["AlgoCapInterface"]

import numpy as np

from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal.attribute_ifc_factory import make_cublas_attribute_interface
from nvmath.bindings import cublasLt as cublaslt

from .enum_to_tuples import ENUM_TO_MATMUL_STAGE, ENUM_TO_MATMUL_TILE

CapEnum = cublaslt.MatmulAlgoCapAttribute

# Create a base class, _AlgoCapBase, such that each enum member in
# MatmulAlgoCapAttribute (except TILE_IDS and STAGES_IDS) is exposed
# as a read-only lowercase property. For example, if the class instance
# is stored as ``cap_ifc``, then the enum member ``ATOMIC_SYNC``
# becomes the property ``cap_ifc.atomic_sync``.
#
# The handle is a single ``MatmulHeuristicResult``. The bindings convert it with int() to
# the address of its ``algo``, and holding it keeps that memory alive.
_raw_get = cublaslt.matmul_algo_cap_get_attribute

# TILE_IDS and STAGES_IDS are excluded because they are variable-length
# arrays that require a two-phase size-then-read query. They are implemented
# as extra properties on the AlgoCapInterface subclass below.
_AlgoCapBase = make_cublas_attribute_interface(
    class_module=__name__,
    class_name="_AlgoCapBase",
    attribute_enum=CapEnum,
    get_attribute_dtype_fn=cublaslt.get_matmul_algo_cap_attribute_dtype,
    get_attribute_fn=_raw_get,
    exclude={"TILE_IDS", "STAGES_IDS"},
)


class AlgoCapInterface(_AlgoCapBase):  # type: ignore[valid-type, misc]
    """The factory base class is extended with two extra properties:
    ``tile_ids`` and ``stages_ids`` are added here because they return
    variable-length arrays via a two-phase size-then-read query."""

    def _get_array_attribute(self, name, enum_to_value_map):
        dtype = cublaslt.get_matmul_algo_cap_attribute_dtype(CapEnum[name])
        size_written = np.zeros((1,), dtype=np.uint64)

        _raw_get(self._handle, CapEnum[name].value, 0, 0, get_numpy_ndarray_ptr(size_written))

        size = size_written[0]
        if size == 0:
            return ()

        num = int(size // dtype().itemsize)
        attribute_buffer = np.zeros((num,), dtype=dtype)
        _raw_get(
            self._handle,
            CapEnum[name].value,
            get_numpy_ndarray_ptr(attribute_buffer),
            size,
            get_numpy_ndarray_ptr(size_written),
        )

        return tuple(enum_to_value_map[e] for e in attribute_buffer)

    @property
    def tile_ids(self):
        return self._get_array_attribute("TILE_IDS", ENUM_TO_MATMUL_TILE)

    @property
    def stages_ids(self):
        return self._get_array_attribute("STAGES_IDS", ENUM_TO_MATMUL_STAGE)
