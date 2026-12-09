# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import logging

import pytest

from nvmath.internal.typemaps import cudaDataType
from nvmath.linalg.generic import ExecutionCPU, ExecutionCUDA
from nvmath.linalg.generic._configuration import wrap

from . import CUBLAS_AVAILABLE, NVPL_AVAILABLE


@pytest.mark.skipif(not NVPL_AVAILABLE, reason="NVPL BLAS required for this test.")
def test_nvpl_blas_function_not_found():
    logger = logging.getLogger()
    with pytest.raises(NotImplementedError):
        wrap.nvpl_mm_function(
            execution=ExecutionCPU(),
            dtype=cudaDataType.CUDA_R_32F,
            matrix_descr_abbreviation="xx",
            logger=logger,
            batch_type="group",
            ilp64=False,
        )


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="cuBLAS required for this test.")
def test_cublas_function_not_found():
    logger = logging.getLogger()
    with pytest.raises(NotImplementedError):
        wrap.cublas_mm_function(
            execution=ExecutionCUDA(),
            dtype=cudaDataType.CUDA_R_32F,
            matrix_descr_abbreviation="xx",
            logger=logger,
            batch_type="group",
            ilp64=False,
        )


@pytest.mark.parametrize(
    ("batch_type", "lp64_name", "ilp64_name"),
    [
        ("", "dgemm", "dgemm_64"),
        ("stride", "dgemm_strided_batched", "dgemm_strided_batched_64"),
        ("group", "dgemm_grouped_batched", "dgemm_grouped_batched_64"),
        ("invalid", None, None),
    ],
)
def test_cublas_mm_function_name_ilp64(batch_type, lp64_name, ilp64_name):
    """The ILP64 cuBLAS name is the LP64 name with a trailing ``_64`` suffix."""
    dtype = cudaDataType.CUDA_R_64F
    if lp64_name is None:
        with pytest.raises(ValueError, match="batch_type is invalid"):
            wrap._cublas_mm_function_name(dtype, "ge", batch_type, ilp64=False)
        return
    assert wrap._cublas_mm_function_name(dtype, "ge", batch_type, ilp64=False) == lp64_name
    assert wrap._cublas_mm_function_name(dtype, "ge", batch_type, ilp64=True) == ilp64_name


def test_blas_dtype_abbreviation_unknown():
    with pytest.raises(ValueError):
        wrap._blas_dtype_abbreviation(cudaDataType.CUDA_R_8I)


@pytest.mark.parametrize(
    ("batch_type", "lp64_name", "ilp64_name"),
    [
        ("", "dgemm", "dgemm_64"),
        ("stride", "dgemm_batch_strided", "dgemm_batch_strided_64"),
        ("group", "dgemm_batch", "dgemm_batch_64"),
        ("invalid", None, None),
    ],
)
def test_nvpl_mm_function_name_ilp64(batch_type, lp64_name, ilp64_name):
    """The ILP64 NVPL name is the LP64 name with a trailing ``_64`` suffix."""
    dtype = cudaDataType.CUDA_R_64F
    if lp64_name is None:
        with pytest.raises(ValueError):
            wrap._nvpl_mm_function_name(dtype, "ge", batch_type, ilp64=False)
        return
    assert wrap._nvpl_mm_function_name(dtype, "ge", batch_type, ilp64=False) == lp64_name
    assert wrap._nvpl_mm_function_name(dtype, "ge", batch_type, ilp64=True) == ilp64_name
