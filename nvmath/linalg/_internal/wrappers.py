# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Managed wrappers for cuBLASLt descriptors.

Each wrapper owns the underlying C object and destroys it via a ``weakref.finalize``
callback once the last reference to the wrapper is dropped. The descriptor attributes are
exposed as lowercase properties, as in the corresponding ``*Interface`` base class.
"""

__all__ = ["MatmulDescriptor", "MatrixLayoutDescriptor", "MatmulPreference"]

import weakref

from nvmath.bindings import cublasLt as cublaslt

from .matmul_desc_ifc import MatmulDescInterface
from .matmul_pref_ifc import MatmulPreferenceInterface
from .matrix_layout_ifc import MatrixLayoutInterface


class MatmulDescriptor(MatmulDescInterface):  # type: ignore[valid-type, misc]
    """
    A managed wrapper for a cuBLASLt matmul descriptor (``cublasLtMatmulDesc_t``).

    Args:
        compute_type: The compute type of the matrix multiplication.
        scale_type: The data type of the scale factors (alpha and beta).
        sm_count_target: The number of SMs to target, or 0 or ``None`` for the library
            default.
        fast_accum: Whether to enable the fast accumulation mode.
    """

    def __init__(self, compute_type, scale_type, *, sm_count_target: int | None = None, fast_accum: bool | None = None):
        super().__init__(cublaslt.matmul_desc_create(compute_type, scale_type))
        self._finalizer = weakref.finalize(self, cublaslt.matmul_desc_destroy, self._handle)
        self.compute_type = compute_type
        self.scale_type = scale_type
        if sm_count_target is not None and sm_count_target > 0:
            self.sm_count_target = sm_count_target
        if fast_accum:
            self.fast_accum = fast_accum

    @property
    def ptr(self) -> int:
        return self._handle


class MatrixLayoutDescriptor(MatrixLayoutInterface):  # type: ignore[valid-type, misc]
    """
    A managed wrapper for a cuBLASLt matrix layout (``cublasLtMatrixLayout_t``).

    Args:
        dtype: The data type of the matrix elements.
        rows: The number of rows of the matrix.
        cols: The number of columns of the matrix.
        ld: The leading dimension of the matrix.
        order: The memory order of the matrix (``cublaslt.Order``).
        batch_count: The number of matrices in the batch.
        strided_batch_offset: The offset, in elements, between consecutive matrices in the
            batch.
    """

    def __init__(self, dtype, rows: int, cols: int, ld: int, *, order, batch_count: int, strided_batch_offset: int):
        super().__init__(cublaslt.matrix_layout_create(dtype, rows=rows, cols=cols, ld=ld))
        self._finalizer = weakref.finalize(self, cublaslt.matrix_layout_destroy, self._handle)
        self.order = order
        self.batch_count = batch_count
        self.strided_batch_offset = strided_batch_offset

    @property
    def ptr(self) -> int:
        return self._handle


class MatmulPreference(MatmulPreferenceInterface):  # type: ignore[valid-type, misc]
    """
    A managed wrapper for a cuBLASLt matmul preference descriptor
    (``cublasLtMatmulPreference_t``).
    """

    def __init__(self):
        super().__init__(cublaslt.matmul_preference_create())
        self._finalizer = weakref.finalize(self, cublaslt.matmul_preference_destroy, self._handle)

    @property
    def ptr(self) -> int:
        return self._handle
