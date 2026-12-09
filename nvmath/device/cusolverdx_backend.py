# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import os
from collections.abc import Sequence
from functools import lru_cache, partial

import numpy as np

from nvmath.bindings import mathdx
from nvmath.device.common_cuda import ComputeCapability

from .common import check_in, check_non_negative_integer_sequence, check_not_in, check_positive_integer_sequence, check_sm
from .common_backend import (
    EXECUTION_STR_TO_MATHDX,
    NP_TYPES_TO_MATHDX_PRECISION,
    NVARG_GEN_OPT_LTO,
    DescriptorWrapper,
    build_get_int_traits,
    build_get_str_trait,
)

_ENABLE_CUSOLVERDX_0_4 = mathdx.get_version_ex() >= (0, 4, 2)
_CUSOLVERDX_0_4_LIBMATHDX_VERSION = "0.4.2"

# =======================================================
# Python to mathdx translation
# =======================================================

_SOLVER_FUNCTION_TO_MATHDX = {f.name.lower(): f for f in mathdx.CusolverdxFunction}
_SOLVER_SIDE_TO_MATHDX = {s.name.lower(): s for s in mathdx.CusolverdxSide}
_SOLVER_DIAG_TO_MATHDX = {d.name.lower(): d for d in mathdx.CusolverdxDiag}
_SOLVER_FILL_MODE_TO_MATHDX = {f.name.lower(): f for f in mathdx.CusolverdxFillMode}
_SOLVER_DATA_TYPE_TO_MATHDX = {t.name.lower(): t for t in mathdx.CusolverdxType}
_SOLVER_ARRANGEMENT_TO_MATHDX = {a.name.lower(): a for a in mathdx.CusolverdxArrangement}
_SOLVER_TRANSPOSE_MODE_TO_MATHDX = {t.name.lower(): t for t in mathdx.CusolverdxTransposeMode}
_SOLVER_EXECUTION_API_TO_MATHDX = {
    "compiled_leading_dim": mathdx.CusolverdxApi.SMEM,
    "runtime_leading_dim": mathdx.CusolverdxApi.SMEM_DYNAMIC_LD,
}
_SOLVER_JOB_TO_MATHDX = {j.name.lower(): j for j in mathdx.CusolverdxJob}

# =======================================================
# Allowed input arguments
# =======================================================

ALLOWED_CUSOLVERDX_FUNCTIONS = {
    # Cholesky
    "potrf": "Cholesky factorization",
    "potrs": "Linear system solve after Cholesky factorization",
    "posv": "Fused Cholesky factorization with solve",
    # LU without pivoting
    "getrf_no_pivot": "LU factorization without pivoting",
    "getrs_no_pivot": "LU solve without pivoting",
    "gesv_no_pivot": "Fused LU without pivoting factorization with solve",
    # LU with partial pivoting
    "getrf_partial_pivot": "LU factorization with partial pivoting",
    "getrs_partial_pivot": "LU solve with partial pivoting",
    "gesv_partial_pivot": "Fused LU with partial pivoting factorization with solve",
    # QR
    "geqrf": "QR factorization",
    "unmqr": "Multiplication of Q from QR factorization",
    # LQ
    "gelqf": "LQ factorization",
    "unmlq": "Multiplication of Q from LQ factorization",
    # Triangular solve
    "trsm": "Triangular matrix-matrix solve",
    # Least squares
    "gels": "Overdetermined or underdetermined least squares problems",
    # ======= libmathdx 0.3.2 functions =======
    # QR
    "ungqr": "Q matrix generation from geqrf factorization",
    # LQ
    "unglq": "Q matrix generation from gelqf factorization",
    # Eigenvalues
    "htev": "Eigenvalue solver for Hermitian tridiagonal matrices",
    "heev": "Eigenvalue solver for Hermitian dense matrices",
    # Tridiagonal matrices
    "gtsv_no_pivot": "General tridiagonal matrix solve without pivoting",
    # ======= libmathdx 0.4.2 functions =======
    # Modified LU
    "modified_lu": "Modified LU factorization without pivoting for an orthonormal matrix",
    # Bidiagonal Singular Values
    "bdsvd": "Singular Value Decomposition of a Bidiagonal Matrix",
    # General Matrix Singular Values
    "gesvd": "Singular Value Decomposition of a General Matrix",
    # Generalized eigenvalues
    "hegst": "Reduction of a Hermitian-definite generalized eigenproblem to standard form",
    "hegv": "Generalized eigenvalue solver for Hermitian dense matrices",
}

CUSOLVERDX_0_4_ALLOWED_FUNCTIONS = (
    "ungqr",
    "unglq",
    "htev",
    "heev",
    "gtsv_no_pivot",
    "modified_lu",
    "bdsvd",
    "gesvd",
    "hegst",
    "hegv",
)

ALLOWED_REAL_NP_TYPES = [np.float32, np.float64]
ALLOWED_ARRANGEMENT = [a.name.lower() for a in mathdx.CusolverdxArrangement]
ALLOWED_DATA_TYPE = [d.name.lower() for d in mathdx.CusolverdxType]
ALLOWED_EXECUTION = ["Block", "Thread"]
ALLOWED_TRANSPOSE_MODE = [t.name.lower() for t in mathdx.CusolverdxTransposeMode]
ALLOWED_SIDE = [s.name.lower() for s in mathdx.CusolverdxSide]
ALLOWED_DIAG = [d.name.lower() for d in mathdx.CusolverdxDiag]
ALLOWED_FILL_MODE = [f.name.lower() for f in mathdx.CusolverdxFillMode]
ALLOWED_EXECUTION_API = ["compiled_leading_dim", "runtime_leading_dim"]
ALLOWED_JOB = [j.name.lower() for j in mathdx.CusolverdxJob]
ALLOWED_EIG_TYPE = [1, 2, 3]

# =======================================================
# Supported/Unsupported functions for arguments
# =======================================================

TRANSPOSE_SUPPORTED_FUNCTIONS = [
    "getrf_no_pivot",
    "getrs_no_pivot",
    "gesv_no_pivot",
    "getrf_partial_pivot",
    "getrs_partial_pivot",
    "gesv_partial_pivot",
    "geqrf",
    "gelqf",
    "unmqr",
    "unmlq",
    "gels",
    "trsm",
]
SIDE_SUPPORTED_FUNCTIONS = ["unmqr", "unmlq", "trsm"]
FILL_MODE_SUPPORTED_FUNCTIONS = ["potrf", "potrs", "posv", "trsm", "heev", "hegst", "hegv"]
DIAG_SUPPORTED_FUNCTIONS = ["trsm"]
JOB_SUPPORTED_FUNCTIONS = ["htev", "heev", "hegv", "bdsvd", "gesvd"]
EIG_TYPE_SUPPORTED_FUNCTIONS = ["hegst", "hegv"]
SVD_FUNCTIONS = ["bdsvd", "gesvd"]
JOB_SUPPORT_MAP = {
    "htev": ["no_vectors", "all_vectors", "multiply_vectors"],
    "heev": ["no_vectors", "overwrite_vectors"],
    "hegv": ["no_vectors", "overwrite_vectors"],
    # SVD functions take one job per output matrix: (jobu, jobvt)
    "bdsvd": ["no_vectors", "all_vectors", "some_vectors", "multiply_vectors"],
    "gesvd": ["no_vectors", "all_vectors", "some_vectors", "overwrite_vectors"],
}

# =======================================================
# Helper functions
# =======================================================

check_arg_supported = partial(
    check_in,
    format='For function: "{value}", parameter "{name}" is not supported. It is only supported for functions: {coll_str}',
)


def check_required_optional_provided(function, required_for, arg, arg_name):
    if arg is None:
        check_not_in(
            name=arg_name, value=function, coll=required_for, format='Parameter "{name}" is required for function "{value}".'
        )


get_str_trait = build_get_str_trait(mathdx.cusolverdx_get_trait_str_size, mathdx.cusolverdx_get_trait_str)
get_int_traits = build_get_int_traits(mathdx.cusolverdx_get_trait_int64s)

# =======================================================
# validate()
# =======================================================


def _validate_types_and_values(
    function,
    size,
    precision,
    execution,
    sm,
    arrangement,
    transpose_mode,
    side,
    diag,
    fill_mode,
    batches_per_block,
    data_type,
    leading_dimensions,
    block_dim,
    job,
    eig_type,
):
    check_in("function", function, ALLOWED_CUSOLVERDX_FUNCTIONS.keys())
    check_positive_integer_sequence(size, "size", 1, 3)
    check_in("precision", precision, ALLOWED_REAL_NP_TYPES)
    check_in("execution", execution, ALLOWED_EXECUTION)
    check_sm(sm, "cuSOLVERDx")

    if arrangement is not None:
        if isinstance(arrangement, str):
            raise ValueError(
                'Parameter "arrangement" must be a sequence of strings, not a single string. '
                f'Got: "{arrangement}". Use ("{arrangement}",) instead.'
            )
        if not isinstance(arrangement, Sequence):
            raise ValueError(f'Parameter "arrangement" must be a sequence. Got: {type(arrangement).__name__}.')
        if len(arrangement) > 3 or len(arrangement) == 0:
            raise ValueError(f'Parameter "arrangement" must be a sequence of length 1-3. Got length: {len(arrangement)}.')

        for idx, value in enumerate(arrangement):
            check_in(f"arrangement[{idx}]", value, ALLOWED_ARRANGEMENT)

    if transpose_mode is not None:
        check_in("transpose_mode", transpose_mode, ALLOWED_TRANSPOSE_MODE)

    if side is not None:
        check_in("side", side, ALLOWED_SIDE)

    if diag is not None:
        check_in("diag", diag, ALLOWED_DIAG)

    if fill_mode is not None:
        check_in("fill_mode", fill_mode, ALLOWED_FILL_MODE)

    if data_type is not None:
        check_in("data_type", data_type, ALLOWED_DATA_TYPE)

    if batches_per_block is not None and batches_per_block != "suggested":
        if not isinstance(batches_per_block, int):
            raise ValueError(
                'Parameter "batches_per_block" must be a positive integer or "suggested". '
                + f"Got: {type(batches_per_block).__name__}."
            )
        if batches_per_block < 1:
            raise ValueError(f'Parameter "batches_per_block" must be a positive integer. Got: {batches_per_block}.')

    if leading_dimensions is not None:
        check_non_negative_integer_sequence(leading_dimensions, "leading_dimensions", 1, 3)

    if block_dim is not None and block_dim != "suggested":
        check_positive_integer_sequence(block_dim, "block_dim", 1, 3)

    if job is not None:
        if not isinstance(job, Sequence):
            raise ValueError(f'Parameter "job" must be a string or a sequence of strings. Got: {type(job).__name__}.')

        normalized_job = (job,) if isinstance(job, str) else tuple(job)

        if len(normalized_job) > 2 or len(normalized_job) == 0:
            raise ValueError(f'Parameter "job" must be a sequence of length 1-2. Got length: {len(normalized_job)}.')

        for idx, value in enumerate(normalized_job):
            check_in(f"job[{idx}]", value, ALLOWED_JOB)

    if eig_type is not None:
        if not isinstance(eig_type, int) or isinstance(eig_type, bool):
            raise ValueError(f'Parameter "eig_type" must be an integer. Got: {type(eig_type).__name__}.')

        check_in("eig_type", eig_type, ALLOWED_EIG_TYPE)


def _validate_logic(
    function,
    execution,
    transpose_mode,
    side,
    diag,
    fill_mode,
    batches_per_block,
    block_dim,
    job,
    eig_type,
):
    if not _ENABLE_CUSOLVERDX_0_4 and job is not None:
        raise RuntimeError(f"job operator requires libmathdx {_CUSOLVERDX_0_4_LIBMATHDX_VERSION} or later")

    if not _ENABLE_CUSOLVERDX_0_4 and eig_type is not None:
        raise RuntimeError(f"eig_type operator requires libmathdx {_CUSOLVERDX_0_4_LIBMATHDX_VERSION} or later")

    if not _ENABLE_CUSOLVERDX_0_4 and execution == "Thread":
        raise RuntimeError(f'"Thread" execution requires libmathdx {_CUSOLVERDX_0_4_LIBMATHDX_VERSION} or later')

    if execution == "Thread":
        for name, value in (("batches_per_block", batches_per_block), ("block_dim", block_dim)):
            if value is not None:
                raise ValueError(f'Parameter "{name}" is not supported for "Thread" execution. Got: {value}.')

    if transpose_mode is not None:
        check_arg_supported("transpose_mode", function, TRANSPOSE_SUPPORTED_FUNCTIONS)
        if function in {"geqrf", "gelqf", "getrf_no_pivot", "getrf_partial_pivot"}:
            check_in(
                name="transpose_mode",
                value=transpose_mode,
                coll={"non_transposed"},
                format=f'For function "{function}", parameter "transpose_mode" only supports: {{coll_str}}. Got: "{{value}}".',
            )

    if side is not None:
        check_arg_supported("side", function, SIDE_SUPPORTED_FUNCTIONS)

    if fill_mode is not None:
        check_arg_supported("fill_mode", function, FILL_MODE_SUPPORTED_FUNCTIONS)

    if diag is not None:
        check_arg_supported("diag", function, DIAG_SUPPORTED_FUNCTIONS)

    if job is not None:
        check_arg_supported("job", function, JOB_SUPPORTED_FUNCTIONS)
        normalized_job = (job,) if isinstance(job, str) else tuple(job)

        for idx, value in enumerate(normalized_job):
            check_in(
                name=f"job[{idx}]",
                value=value,
                coll=JOB_SUPPORT_MAP[function],
                format=f'For function "{function}", parameter "job" only supports: {{coll_str}}. Got: "{{value}}".',
            )

        job_u, job_vt = normalized_job * 2 if len(normalized_job) == 1 else normalized_job

        if function not in SVD_FUNCTIONS and job_u != job_vt:
            raise ValueError(
                f'For function "{function}", parameter "job" must select the same option for both sides. Got: {job}.'
            )

        if function == "gesvd" and job_u == "overwrite_vectors" and job_vt == "overwrite_vectors":
            raise ValueError(
                f'For function "{function}", parameter "job" cannot be "overwrite_vectors" for both sides. Got: {job}.'
            )

    if eig_type is not None:
        check_arg_supported("eig_type", function, EIG_TYPE_SUPPORTED_FUNCTIONS)

    check_required_optional_provided(function, SIDE_SUPPORTED_FUNCTIONS, side, "side")
    check_required_optional_provided(function, FILL_MODE_SUPPORTED_FUNCTIONS, fill_mode, "fill_mode")
    check_required_optional_provided(function, DIAG_SUPPORTED_FUNCTIONS, diag, "diag")
    check_required_optional_provided(function, JOB_SUPPORTED_FUNCTIONS, job, "job")


def validate(
    function,
    size,
    precision,
    execution,
    sm,
    arrangement,
    transpose_mode,
    side,
    diag,
    fill_mode,
    batches_per_block,
    data_type,
    leading_dimensions,
    block_dim,
    job,
    eig_type,
):
    if function in CUSOLVERDX_0_4_ALLOWED_FUNCTIONS and not _ENABLE_CUSOLVERDX_0_4:
        raise RuntimeError(f'Function "{function}" requires libmathdx {_CUSOLVERDX_0_4_LIBMATHDX_VERSION} or later.')

    if (
        function == "gesv_no_pivot"
        and sm.major == 12
        and sm.minor == 0
        and (data_type == "real" or data_type is None)
        and "NVMATH_CUSOLVERDX_IGNORE_NVBUG_5288270_ASSERT" not in os.environ
    ):
        raise RuntimeError(
            "NVBUG 5288270: CUDA 12.8, 12.9 and 13.0 could miscompile kernels using "
            "'gesv_no_pivot' function with high register pressure when SM is set to 1200 "
            "and Type is set to 'real'. To ignore this assertion and verify correctness "
            "of the results, set the NVMATH_CUSOLVERDX_IGNORE_NVBUG_5288270_ASSERT environment variable."
        )

    _validate_types_and_values(
        function=function,
        size=size,
        precision=precision,
        execution=execution,
        sm=sm,
        arrangement=arrangement,
        transpose_mode=transpose_mode,
        side=side,
        diag=diag,
        fill_mode=fill_mode,
        batches_per_block=batches_per_block,
        data_type=data_type,
        leading_dimensions=leading_dimensions,
        block_dim=block_dim,
        job=job,
        eig_type=eig_type,
    )

    _validate_logic(
        function=function,
        execution=execution,
        transpose_mode=transpose_mode,
        side=side,
        diag=diag,
        fill_mode=fill_mode,
        batches_per_block=batches_per_block,
        block_dim=block_dim,
        job=job,
        eig_type=eig_type,
    )


# =======================================================
# generate_SOLVER()
# =======================================================


@lru_cache
def generate_SOLVER(
    function,
    size,
    precision,
    execution,
    sm,
    arrangement,
    transpose_mode,
    side,
    diag,
    fill_mode,
    batches_per_block,
    data_type,
    leading_dimensions,
    block_dim,
    execution_api,
    job,
    eig_type,
):
    check_not_in("leading_dimensions", leading_dimensions, ["suggested"])
    check_not_in("batches_per_block", batches_per_block, ["suggested"])
    check_not_in("block_dim", block_dim, ["suggested"])
    check_in("execution_api", execution_api, ALLOWED_EXECUTION_API)

    h = mathdx.cusolverdx_create_descriptor()

    assert _ENABLE_CUSOLVERDX_0_4 or function not in CUSOLVERDX_0_4_ALLOWED_FUNCTIONS
    mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.FUNCTION, _SOLVER_FUNCTION_TO_MATHDX[function])
    mathdx.cusolverdx_set_operator_int64s(h, mathdx.CusolverdxOperatorType.SIZE, 3, list(size))
    mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.PRECISION, NP_TYPES_TO_MATHDX_PRECISION[precision])
    mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.EXECUTION, EXECUTION_STR_TO_MATHDX[execution])
    mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.SM, sm.major * 100 + sm.minor * 10)

    if arrangement is not None:
        converted_arrangement = [_SOLVER_ARRANGEMENT_TO_MATHDX[a] for a in list(arrangement)]

        if not _ENABLE_CUSOLVERDX_0_4:
            converted_arrangement = converted_arrangement[:2]

        mathdx.cusolverdx_set_operator_int64s(
            h, mathdx.CusolverdxOperatorType.ARRANGEMENT, len(converted_arrangement), converted_arrangement
        )

    if side is not None:
        mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.SIDE, _SOLVER_SIDE_TO_MATHDX[side])

    if diag is not None:
        mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.DIAG, _SOLVER_DIAG_TO_MATHDX[diag])

    if fill_mode is not None:
        mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.FILL_MODE, _SOLVER_FILL_MODE_TO_MATHDX[fill_mode])

    if data_type is not None:
        mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.TYPE, _SOLVER_DATA_TYPE_TO_MATHDX[data_type])

    if block_dim is not None:
        mathdx.cusolverdx_set_operator_int64s(h, mathdx.CusolverdxOperatorType.BLOCK_DIM, 3, list(block_dim))

    if transpose_mode is not None:
        mathdx.cusolverdx_set_operator_int64(
            h, mathdx.CusolverdxOperatorType.TRANSPOSE_MODE, _SOLVER_TRANSPOSE_MODE_TO_MATHDX[transpose_mode]
        )

    if leading_dimensions is not None:
        if not _ENABLE_CUSOLVERDX_0_4:
            leading_dimensions = leading_dimensions[:2]

        mathdx.cusolverdx_set_operator_int64s(
            h, mathdx.CusolverdxOperatorType.LEADING_DIMENSION, len(leading_dimensions), list(leading_dimensions)
        )

    if batches_per_block is not None:
        mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.BATCHES_PER_BLOCK, batches_per_block)

    if job is not None:
        assert _ENABLE_CUSOLVERDX_0_4

        converted_job = [_SOLVER_JOB_TO_MATHDX[j] for j in list(job)]
        mathdx.cusolverdx_set_operator_int64s(h, mathdx.CusolverdxOperatorType.JOB, len(converted_job), converted_job)

    if eig_type is not None:
        mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.EIG_TYPE, eig_type)

    mathdx.cusolverdx_set_operator_int64(h, mathdx.CusolverdxOperatorType.API, _SOLVER_EXECUTION_API_TO_MATHDX[execution_api])

    return DescriptorWrapper(h, mathdx.cusolverdx_destroy_descriptor)


# =======================================================
# generate_code()
# =======================================================


@lru_cache
def generate_code(handle, version: ComputeCapability):
    code = mathdx.commondx_create_code()

    mathdx.commondx_set_code_option_int64(code, mathdx.CommondxOption.TARGET_SM, version.integer)

    mathdx.commondx_set_code_option_str(code, mathdx.CommondxOption.EXTRA_NVRTC_ARGS, NVARG_GEN_OPT_LTO)
    if "NVMATH_CUSOLVERDX_IGNORE_NVBUG_5288270_ASSERT" in os.environ:
        # TODO: use commondx_set_code_option_strs: currently limited to 1 argument
        mathdx.commondx_set_code_option_str(
            code, mathdx.CommondxOption.EXTRA_NVRTC_ARGS, "-DCUSOLVERDX_IGNORE_NVBUG_5288270_ASSERT"
        )

    mathdx.cusolverdx_finalize_code(code, handle)

    return DescriptorWrapper(code, mathdx.commondx_destroy_code)


# =======================================================
# get_universal_fatbin()
# =======================================================


@lru_cache
def _get_universal_fatbin_data() -> bytes:
    h = mathdx.cusolverdx_create_descriptor()

    try:
        fatbin_size = mathdx.cusolverdx_get_universal_fatbin_size(h)
        fatbin = bytearray(fatbin_size)
        mathdx.cusolverdx_get_universal_fatbin(h, fatbin_size, fatbin)
    finally:
        mathdx.cusolverdx_destroy_descriptor(h)

    return bytes(fatbin)


@lru_cache
def get_universal_fatbin(fatbin_cls: type) -> object:
    return fatbin_cls(_get_universal_fatbin_data())
