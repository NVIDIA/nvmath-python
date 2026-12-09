# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 12.0.1 to 13.5.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int64_t,
    intptr_t,
)

from enum import IntEnum as _cyb_IntEnum


# <<<< END OF PREAMBLE CONTENT >>>>

cimport cython  # NOQA

import numpy as _numpy


###############################################################################
# Enum
###############################################################################

class Status(_cyb_IntEnum):
    """
    See `cusparseStatus_t`.
    """
    SUCCESS = CUSPARSE_STATUS_SUCCESS
    NOT_INITIALIZED = CUSPARSE_STATUS_NOT_INITIALIZED
    ALLOC_FAILED = CUSPARSE_STATUS_ALLOC_FAILED
    INVALID_VALUE = CUSPARSE_STATUS_INVALID_VALUE
    ARCH_MISMATCH = CUSPARSE_STATUS_ARCH_MISMATCH
    MAPPING_ERROR = CUSPARSE_STATUS_MAPPING_ERROR
    EXECUTION_FAILED = CUSPARSE_STATUS_EXECUTION_FAILED
    INTERNAL_ERROR = CUSPARSE_STATUS_INTERNAL_ERROR
    MATRIX_TYPE_NOT_SUPPORTED = CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED
    ZERO_PIVOT = CUSPARSE_STATUS_ZERO_PIVOT
    NOT_SUPPORTED = CUSPARSE_STATUS_NOT_SUPPORTED
    INSUFFICIENT_RESOURCES = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES

class PointerMode(_cyb_IntEnum):
    """
    See `cusparsePointerMode_t`.
    """
    HOST = CUSPARSE_POINTER_MODE_HOST
    DEVICE = CUSPARSE_POINTER_MODE_DEVICE

class Action(_cyb_IntEnum):
    """
    See `cusparseAction_t`.
    """
    SYMBOLIC = CUSPARSE_ACTION_SYMBOLIC
    NUMERIC = CUSPARSE_ACTION_NUMERIC

class MatrixType(_cyb_IntEnum):
    """
    See `cusparseMatrixType_t`.
    """
    GENERAL = CUSPARSE_MATRIX_TYPE_GENERAL
    SYMMETRIC = CUSPARSE_MATRIX_TYPE_SYMMETRIC
    HERMITIAN = CUSPARSE_MATRIX_TYPE_HERMITIAN
    TRIANGULAR = CUSPARSE_MATRIX_TYPE_TRIANGULAR

class FillMode(_cyb_IntEnum):
    """
    See `cusparseFillMode_t`.
    """
    LOWER = CUSPARSE_FILL_MODE_LOWER
    UPPER = CUSPARSE_FILL_MODE_UPPER

class DiagType(_cyb_IntEnum):
    """
    See `cusparseDiagType_t`.
    """
    NON_UNIT = CUSPARSE_DIAG_TYPE_NON_UNIT
    UNIT = CUSPARSE_DIAG_TYPE_UNIT

class IndexBase(_cyb_IntEnum):
    """
    See `cusparseIndexBase_t`.
    """
    ZERO = CUSPARSE_INDEX_BASE_ZERO
    ONE = CUSPARSE_INDEX_BASE_ONE

class Operation(_cyb_IntEnum):
    """
    See `cusparseOperation_t`.
    """
    NON_TRANSPOSE = CUSPARSE_OPERATION_NON_TRANSPOSE
    TRANSPOSE = CUSPARSE_OPERATION_TRANSPOSE
    CONJUGATE_TRANSPOSE = CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE

class Direction(_cyb_IntEnum):
    """
    See `cusparseDirection_t`.
    """
    ROW = CUSPARSE_DIRECTION_ROW
    COLUMN = CUSPARSE_DIRECTION_COLUMN

class SolvePolicy(_cyb_IntEnum):
    """
    See `cusparseSolvePolicy_t`.
    """
    NO_LEVEL = CUSPARSE_SOLVE_POLICY_NO_LEVEL
    USE_LEVEL = CUSPARSE_SOLVE_POLICY_USE_LEVEL

class ColorAlg(_cyb_IntEnum):
    """
    See `cusparseColorAlg_t`.
    """
    COLOR_ALG0 = CUSPARSE_COLOR_ALG0
    COLOR_ALG1 = CUSPARSE_COLOR_ALG1

class Csr2CscAlg(_cyb_IntEnum):
    """
    See `cusparseCsr2CscAlg_t`.
    """
    DEFAULT = CUSPARSE_CSR2CSC_ALG_DEFAULT
    ALG1 = CUSPARSE_CSR2CSC_ALG1

class Format(_cyb_IntEnum):
    """
    See `cusparseFormat_t`.
    """
    CSR = CUSPARSE_FORMAT_CSR
    CSC = CUSPARSE_FORMAT_CSC
    COO = CUSPARSE_FORMAT_COO
    BLOCKED_ELL = CUSPARSE_FORMAT_BLOCKED_ELL
    BSR = CUSPARSE_FORMAT_BSR
    SLICED_ELLPACK = CUSPARSE_FORMAT_SLICED_ELLPACK

class Order(_cyb_IntEnum):
    """
    See `cusparseOrder_t`.
    """
    COL = CUSPARSE_ORDER_COL
    ROW = CUSPARSE_ORDER_ROW

class IndexType(_cyb_IntEnum):
    """
    See `cusparseIndexType_t`.
    """
    INDEX_16U = CUSPARSE_INDEX_16U
    INDEX_32I = CUSPARSE_INDEX_32I
    INDEX_64I = CUSPARSE_INDEX_64I

class SpMatAttribute(_cyb_IntEnum):
    """
    See `cusparseSpMatAttribute_t`.
    """
    FILL_MODE = CUSPARSE_SPMAT_FILL_MODE
    DIAG_TYPE = CUSPARSE_SPMAT_DIAG_TYPE
    STORAGE = CUSPARSE_SPMAT_STORAGE
    SYMMETRY_TYPE = CUSPARSE_SPMAT_SYMMETRY_TYPE

class SparseToDenseAlg(_cyb_IntEnum):
    """
    See `cusparseSparseToDenseAlg_t`.
    """
    DEFAULT = CUSPARSE_SPARSETODENSE_ALG_DEFAULT

class DenseToSparseAlg(_cyb_IntEnum):
    """
    See `cusparseDenseToSparseAlg_t`.
    """
    DEFAULT = CUSPARSE_DENSETOSPARSE_ALG_DEFAULT

class SpMVAlg(_cyb_IntEnum):
    """
    See `cusparseSpMVAlg_t`.
    """
    DEFAULT = CUSPARSE_SPMV_ALG_DEFAULT
    CSR_ALG1 = CUSPARSE_SPMV_CSR_ALG1
    CSR_ALG2 = CUSPARSE_SPMV_CSR_ALG2
    COO_ALG1 = CUSPARSE_SPMV_COO_ALG1
    COO_ALG2 = CUSPARSE_SPMV_COO_ALG2
    SELL_ALG1 = CUSPARSE_SPMV_SELL_ALG1
    BSR_ALG1 = CUSPARSE_SPMV_BSR_ALG1

class SpSVAlg(_cyb_IntEnum):
    """
    See `cusparseSpSVAlg_t`.
    """
    DEFAULT = CUSPARSE_SPSV_ALG_DEFAULT
    ALG1 = CUSPARSE_SPSV_ALG1
    ALG2 = CUSPARSE_SPSV_ALG2

class SpSMAlg(_cyb_IntEnum):
    """
    See `cusparseSpSMAlg_t`.
    """
    DEFAULT = CUSPARSE_SPSM_ALG_DEFAULT

class SpMMAlg(_cyb_IntEnum):
    """
    See `cusparseSpMMAlg_t`.
    """
    DEFAULT = CUSPARSE_SPMM_ALG_DEFAULT
    COO_ALG1 = CUSPARSE_SPMM_COO_ALG1
    COO_ALG2 = CUSPARSE_SPMM_COO_ALG2
    COO_ALG3 = CUSPARSE_SPMM_COO_ALG3
    COO_ALG4 = CUSPARSE_SPMM_COO_ALG4
    CSR_ALG1 = CUSPARSE_SPMM_CSR_ALG1
    CSR_ALG2 = CUSPARSE_SPMM_CSR_ALG2
    CSR_ALG3 = CUSPARSE_SPMM_CSR_ALG3
    BLOCKED_ELL_ALG1 = CUSPARSE_SPMM_BLOCKED_ELL_ALG1
    BSR_ALG1 = CUSPARSE_SPMM_BSR_ALG1

class SpGEMMAlg(_cyb_IntEnum):
    """
    See `cusparseSpGEMMAlg_t`.
    """
    DEFAULT = CUSPARSE_SPGEMM_DEFAULT
    CSR_ALG_DETERMINITIC = CUSPARSE_SPGEMM_CSR_ALG_DETERMINITIC
    CSR_ALG_NONDETERMINITIC = CUSPARSE_SPGEMM_CSR_ALG_NONDETERMINITIC
    ALG1 = CUSPARSE_SPGEMM_ALG1
    ALG2 = CUSPARSE_SPGEMM_ALG2
    ALG3 = CUSPARSE_SPGEMM_ALG3

class SDDMMAlg(_cyb_IntEnum):
    """
    See `cusparseSDDMMAlg_t`.
    """
    DEFAULT = CUSPARSE_SDDMM_ALG_DEFAULT

class SpMMOpAlg(_cyb_IntEnum):
    """
    See `cusparseSpMMOpAlg_t`.
    """
    DEFAULT = CUSPARSE_SPMM_OP_ALG_DEFAULT

class SpSVUpdate(_cyb_IntEnum):
    """
    See `cusparseSpSVUpdate_t`.
    """
    GENERAL = CUSPARSE_SPSV_UPDATE_GENERAL
    DIAGONAL = CUSPARSE_SPSV_UPDATE_DIAGONAL

class SpSMUpdate(_cyb_IntEnum):
    """
    See `cusparseSpSMUpdate_t`.
    """
    UPDATE_GENERAL = CUSPARSE_SPSM_UPDATE_GENERAL
    UPDATE_DIAGONAL = CUSPARSE_SPSM_UPDATE_DIAGONAL

class SpMatStorage(_cyb_IntEnum):
    """
    See `cusparseSpMatStorage_t`.
    """
    STORE_FULL = CUSPARSE_STORE_FULL
    STORE_LOWER = CUSPARSE_STORE_LOWER
    STORE_UPPER = CUSPARSE_STORE_UPPER

class SymmetryType(_cyb_IntEnum):
    """
    See `cusparseSymmetryType_t`.
    """
    GENERAL = CUSPARSE_GENERAL
    SYMMETRIC = CUSPARSE_SYMMETRIC
    HERMITIAN = CUSPARSE_HERMITIAN

class ApiParam(_cyb_IntEnum):
    """
    See `cusparseApiParam_t`.
    """
    OP = CUSPARSE_PARAM_OP
    ALG = CUSPARSE_PARAM_ALG
    BUFFER = CUSPARSE_PARAM_BUFFER

class SpMVOpAlg(_cyb_IntEnum):
    """
    See `cusparseSpMVOpAlg_t`.
    """
    DEFAULT = CUSPARSE_SPMVOP_ALG_DEFAULT
    ALG1 = CUSPARSE_SPMVOP_ALG1
    ALG2 = CUSPARSE_SPMVOP_ALG2

class SpMatConvertAlg(_cyb_IntEnum):
    """
    See `cusparseSpMatConvertAlg_t`.
    """
    DEFAULT = CUSPARSE_SPMAT_CONVERT_ALG_DEFAULT

class SpGEAMAlg(_cyb_IntEnum):
    """
    See `cusparseSpGEAMAlg_t`.
    """
    DEFAULT = CUSPARSE_SPGEAM_ALG_DEFAULT
    ALG1 = CUSPARSE_SPGEAM_ALG1


###############################################################################
# Error handling
###############################################################################

cdef class cuSPARSEError(Exception):

    def __init__(self, status):
        self.status = status
        s = Status(status)
        cdef str err = f"{s.name} ({s.value})"
        super(cuSPARSEError, self).__init__(err)

    def __reduce__(self):
        return (type(self), (self.status,))


@cython.profile(False)
cpdef inline check_status(int status):
    if status != 0:
        raise cuSPARSEError(status)


cpdef size_t sp_gemm_estimate_memory_buffersize3(
    intptr_t handle,
    int op_a,
    int op_b,
    intptr_t alpha,
    intptr_t mat_a,
    intptr_t mat_b,
    intptr_t beta,
    intptr_t mat_c,
    int compute_type,
    int alg,
    intptr_t spgemm_descr,
    float chunk_fraction,
):
    """See `cusparseSpGEMM_estimateMemory`.

    First call this function to query ``buffer_size3``. Then allocate
    ``buffer_size3`` bytes of device memory and pass that size and device
    pointer to ``sp_gemm_estimate_memory_buffersize2()``.
    """
    cdef size_t buffer_size3 = 0

    with nogil:
        __status__ = cusparseSpGEMM_estimateMemory(
            <Handle>handle, <_Operation>op_a, <_Operation>op_b,
            <const void*>alpha, <ConstSpMatDescr>mat_a,
            <ConstSpMatDescr>mat_b, <const void*>beta,
            <SpMatDescr>mat_c, <DataType>compute_type,
            <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr,
            chunk_fraction, &buffer_size3, <void*>0, <size_t*>0)

    check_status(__status__)
    return buffer_size3


cpdef size_t sp_gemm_estimate_memory_buffersize2(
    intptr_t handle,
    int op_a,
    int op_b,
    intptr_t alpha,
    intptr_t mat_a,
    intptr_t mat_b,
    intptr_t beta,
    intptr_t mat_c,
    int compute_type,
    int alg,
    intptr_t spgemm_descr,
    float chunk_fraction,
    size_t buffer_size3,
    intptr_t external_buffer3,
):
    """See `cusparseSpGEMM_estimateMemory`.

    Call this function after allocating ``buffer_size3`` bytes of device memory
    for ``external_buffer3``. The temporary ``external_buffer3`` allocation can
    be freed after this call.
    """
    cdef size_t buffer_size2 = 0

    with nogil:
        __status__ = cusparseSpGEMM_estimateMemory(
            <Handle>handle, <_Operation>op_a, <_Operation>op_b,
            <const void*>alpha, <ConstSpMatDescr>mat_a,
            <ConstSpMatDescr>mat_b, <const void*>beta,
            <SpMatDescr>mat_c, <DataType>compute_type,
            <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr,
            chunk_fraction, &buffer_size3, <void*>external_buffer3,
            &buffer_size2)

    check_status(__status__)
    return buffer_size2


###############################################################################
# Wrapper functions
###############################################################################

cpdef intptr_t create() except? 0:
    """See `cusparseCreate`."""
    cdef Handle handle
    with nogil:
        __status__ = cusparseCreate(&handle)
    check_status(__status__)
    return <intptr_t>handle


cpdef destroy(intptr_t handle):
    """See `cusparseDestroy`."""
    with nogil:
        __status__ = cusparseDestroy(<Handle>handle)
    check_status(__status__)


cpdef int get_version(intptr_t handle) except? -1:
    """See `cusparseGetVersion`."""
    cdef int version
    with nogil:
        __status__ = cusparseGetVersion(<Handle>handle, &version)
    check_status(__status__)
    return version


cpdef int get_property(int type) except? -1:
    """See `cusparseGetProperty`."""
    cdef int value
    with nogil:
        __status__ = cusparseGetProperty(<LibraryPropertyType>type, &value)
    check_status(__status__)
    return value


cpdef str get_error_name(int status):
    """See `cusparseGetErrorName`."""
    cdef const char *_output_cstr_
    cdef bytes _output_
    with nogil:
        _output_cstr_ = cusparseGetErrorName(<_Status>status)
    _output_ = _output_cstr_
    return _output_.decode()


cpdef str get_error_string(int status):
    """See `cusparseGetErrorString`."""
    cdef const char *_output_cstr_
    cdef bytes _output_
    with nogil:
        _output_cstr_ = cusparseGetErrorString(<_Status>status)
    _output_ = _output_cstr_
    return _output_.decode()


cpdef set_stream(intptr_t handle, intptr_t stream_id):
    """See `cusparseSetStream`."""
    with nogil:
        __status__ = cusparseSetStream(<Handle>handle, <Stream>stream_id)
    check_status(__status__)


cpdef intptr_t get_stream(intptr_t handle) except? 0:
    """See `cusparseGetStream`."""
    cdef Stream stream_id
    with nogil:
        __status__ = cusparseGetStream(<Handle>handle, &stream_id)
    check_status(__status__)
    return <intptr_t>stream_id


cpdef int get_pointer_mode(intptr_t handle) except? -1:
    """See `cusparseGetPointerMode`."""
    cdef _PointerMode mode
    with nogil:
        __status__ = cusparseGetPointerMode(<Handle>handle, &mode)
    check_status(__status__)
    return <int>mode


cpdef set_pointer_mode(intptr_t handle, int mode):
    """See `cusparseSetPointerMode`."""
    with nogil:
        __status__ = cusparseSetPointerMode(<Handle>handle, <_PointerMode>mode)
    check_status(__status__)


cpdef logger_open_file(log_file):
    """See `cusparseLoggerOpenFile`."""
    if not isinstance(log_file, str):
        raise TypeError("log_file must be a Python str")
    cdef bytes _temp_log_file_ = (<str>log_file).encode()
    cdef char* _log_file_ = _temp_log_file_
    with nogil:
        __status__ = cusparseLoggerOpenFile(<const char*>_log_file_)
    check_status(__status__)


cpdef logger_set_level(int level):
    """See `cusparseLoggerSetLevel`."""
    with nogil:
        __status__ = cusparseLoggerSetLevel(level)
    check_status(__status__)


cpdef logger_set_mask(int mask):
    """See `cusparseLoggerSetMask`."""
    with nogil:
        __status__ = cusparseLoggerSetMask(mask)
    check_status(__status__)


cpdef logger_force_disable():
    """See `cusparseLoggerForceDisable`."""
    with nogil:
        __status__ = cusparseLoggerForceDisable()
    check_status(__status__)


cpdef intptr_t create_mat_descr() except? 0:
    """See `cusparseCreateMatDescr`."""
    cdef MatDescr descr_a
    with nogil:
        __status__ = cusparseCreateMatDescr(&descr_a)
    check_status(__status__)
    return <intptr_t>descr_a


cpdef destroy_mat_descr(intptr_t descr_a):
    """See `cusparseDestroyMatDescr`."""
    with nogil:
        __status__ = cusparseDestroyMatDescr(<MatDescr>descr_a)
    check_status(__status__)


cpdef set_mat_type(intptr_t descr_a, int type):
    """See `cusparseSetMatType`."""
    with nogil:
        __status__ = cusparseSetMatType(<MatDescr>descr_a, <_MatrixType>type)
    check_status(__status__)


cpdef int get_mat_type(intptr_t descr_a) except? -1:
    """See `cusparseGetMatType`."""
    cdef int ret
    with nogil:
        ret = <int>cusparseGetMatType(<const MatDescr>descr_a)
    return ret


cpdef set_mat_fill_mode(intptr_t descr_a, int fill_mode):
    """See `cusparseSetMatFillMode`."""
    with nogil:
        __status__ = cusparseSetMatFillMode(<MatDescr>descr_a, <_FillMode>fill_mode)
    check_status(__status__)


cpdef int get_mat_fill_mode(intptr_t descr_a) except? -1:
    """See `cusparseGetMatFillMode`."""
    cdef int ret
    with nogil:
        ret = <int>cusparseGetMatFillMode(<const MatDescr>descr_a)
    return ret


cpdef set_mat_diag_type(intptr_t descr_a, int diag_type):
    """See `cusparseSetMatDiagType`."""
    with nogil:
        __status__ = cusparseSetMatDiagType(<MatDescr>descr_a, <_DiagType>diag_type)
    check_status(__status__)


cpdef int get_mat_diag_type(intptr_t descr_a) except? -1:
    """See `cusparseGetMatDiagType`."""
    cdef int ret
    with nogil:
        ret = <int>cusparseGetMatDiagType(<const MatDescr>descr_a)
    return ret


cpdef set_mat_index_base(intptr_t descr_a, int base):
    """See `cusparseSetMatIndexBase`."""
    with nogil:
        __status__ = cusparseSetMatIndexBase(<MatDescr>descr_a, <_IndexBase>base)
    check_status(__status__)


cpdef int get_mat_index_base(intptr_t descr_a) except? -1:
    """See `cusparseGetMatIndexBase`."""
    cdef int ret
    with nogil:
        ret = <int>cusparseGetMatIndexBase(<const MatDescr>descr_a)
    return ret


cpdef intptr_t create_csric02_info() except? 0:
    """See `cusparseCreateCsric02Info`."""
    cdef csric02Info info
    with nogil:
        __status__ = cusparseCreateCsric02Info(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_csric02_info(intptr_t info):
    """See `cusparseDestroyCsric02Info`."""
    with nogil:
        __status__ = cusparseDestroyCsric02Info(<csric02Info>info)
    check_status(__status__)


cpdef intptr_t create_bsric02_info() except? 0:
    """See `cusparseCreateBsric02Info`."""
    cdef bsric02Info info
    with nogil:
        __status__ = cusparseCreateBsric02Info(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_bsric02_info(intptr_t info):
    """See `cusparseDestroyBsric02Info`."""
    with nogil:
        __status__ = cusparseDestroyBsric02Info(<bsric02Info>info)
    check_status(__status__)


cpdef intptr_t create_csrilu02_info() except? 0:
    """See `cusparseCreateCsrilu02Info`."""
    cdef csrilu02Info info
    with nogil:
        __status__ = cusparseCreateCsrilu02Info(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_csrilu02_info(intptr_t info):
    """See `cusparseDestroyCsrilu02Info`."""
    with nogil:
        __status__ = cusparseDestroyCsrilu02Info(<csrilu02Info>info)
    check_status(__status__)


cpdef intptr_t create_bsrilu02_info() except? 0:
    """See `cusparseCreateBsrilu02Info`."""
    cdef bsrilu02Info info
    with nogil:
        __status__ = cusparseCreateBsrilu02Info(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_bsrilu02_info(intptr_t info):
    """See `cusparseDestroyBsrilu02Info`."""
    with nogil:
        __status__ = cusparseDestroyBsrilu02Info(<bsrilu02Info>info)
    check_status(__status__)


cpdef intptr_t create_bsrsv2_info() except? 0:
    """See `cusparseCreateBsrsv2Info`."""
    cdef bsrsv2Info info
    with nogil:
        __status__ = cusparseCreateBsrsv2Info(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_bsrsv2_info(intptr_t info):
    """See `cusparseDestroyBsrsv2Info`."""
    with nogil:
        __status__ = cusparseDestroyBsrsv2Info(<bsrsv2Info>info)
    check_status(__status__)


cpdef intptr_t create_bsrsm2_info() except? 0:
    """See `cusparseCreateBsrsm2Info`."""
    cdef bsrsm2Info info
    with nogil:
        __status__ = cusparseCreateBsrsm2Info(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_bsrsm2_info(intptr_t info):
    """See `cusparseDestroyBsrsm2Info`."""
    with nogil:
        __status__ = cusparseDestroyBsrsm2Info(<bsrsm2Info>info)
    check_status(__status__)


cpdef intptr_t create_csru2csr_info() except? 0:
    """See `cusparseCreateCsru2csrInfo`."""
    cdef csru2csrInfo info
    with nogil:
        __status__ = cusparseCreateCsru2csrInfo(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_csru2csr_info(intptr_t info):
    """See `cusparseDestroyCsru2csrInfo`."""
    with nogil:
        __status__ = cusparseDestroyCsru2csrInfo(<csru2csrInfo>info)
    check_status(__status__)


cpdef intptr_t create_color_info() except? 0:
    """See `cusparseCreateColorInfo`."""
    cdef cusparseColorInfo info
    with nogil:
        __status__ = cusparseCreateColorInfo(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_color_info(intptr_t info):
    """See `cusparseDestroyColorInfo`."""
    with nogil:
        __status__ = cusparseDestroyColorInfo(<cusparseColorInfo>info)
    check_status(__status__)


cpdef set_color_algs(intptr_t info, int alg):
    """See `cusparseSetColorAlgs`."""
    with nogil:
        __status__ = cusparseSetColorAlgs(<cusparseColorInfo>info, <_ColorAlg>alg)
    check_status(__status__)


cpdef int get_color_algs(intptr_t info) except? -1:
    """See `cusparseGetColorAlgs`."""
    cdef _ColorAlg alg
    with nogil:
        __status__ = cusparseGetColorAlgs(<cusparseColorInfo>info, &alg)
    check_status(__status__)
    return <int>alg


cpdef intptr_t create_prune_info() except? 0:
    """See `cusparseCreatePruneInfo`."""
    cdef pruneInfo info
    with nogil:
        __status__ = cusparseCreatePruneInfo(&info)
    check_status(__status__)
    return <intptr_t>info


cpdef destroy_prune_info(intptr_t info):
    """See `cusparseDestroyPruneInfo`."""
    with nogil:
        __status__ = cusparseDestroyPruneInfo(<pruneInfo>info)
    check_status(__status__)


cpdef sgemvi(intptr_t handle, int trans_a, int m, int n, intptr_t alpha, intptr_t a, int lda, int nnz, intptr_t x_val, intptr_t x_ind, intptr_t beta, intptr_t y, int idx_base, intptr_t p_buffer):
    """See `cusparseSgemvi`."""
    with nogil:
        __status__ = cusparseSgemvi(<Handle>handle, <_Operation>trans_a, m, n, <const float*>alpha, <const float*>a, lda, nnz, <const float*>x_val, <const int*>x_ind, <const float*>beta, <float*>y, <_IndexBase>idx_base, <void*>p_buffer)
    check_status(__status__)


cpdef int sgemvi_buffer_size(intptr_t handle, int trans_a, int m, int n, int nnz) except? -1:
    """See `cusparseSgemvi_bufferSize`."""
    cdef int p_buffer_size
    with nogil:
        __status__ = cusparseSgemvi_bufferSize(<Handle>handle, <_Operation>trans_a, m, n, nnz, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef dgemvi(intptr_t handle, int trans_a, int m, int n, intptr_t alpha, intptr_t a, int lda, int nnz, intptr_t x_val, intptr_t x_ind, intptr_t beta, intptr_t y, int idx_base, intptr_t p_buffer):
    """See `cusparseDgemvi`."""
    with nogil:
        __status__ = cusparseDgemvi(<Handle>handle, <_Operation>trans_a, m, n, <const double*>alpha, <const double*>a, lda, nnz, <const double*>x_val, <const int*>x_ind, <const double*>beta, <double*>y, <_IndexBase>idx_base, <void*>p_buffer)
    check_status(__status__)


cpdef int dgemvi_buffer_size(intptr_t handle, int trans_a, int m, int n, int nnz) except? -1:
    """See `cusparseDgemvi_bufferSize`."""
    cdef int p_buffer_size
    with nogil:
        __status__ = cusparseDgemvi_bufferSize(<Handle>handle, <_Operation>trans_a, m, n, nnz, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef cgemvi(intptr_t handle, int trans_a, int m, int n, intptr_t alpha, intptr_t a, int lda, int nnz, intptr_t x_val, intptr_t x_ind, intptr_t beta, intptr_t y, int idx_base, intptr_t p_buffer):
    """See `cusparseCgemvi`."""
    with nogil:
        __status__ = cusparseCgemvi(<Handle>handle, <_Operation>trans_a, m, n, <const cuComplex*>alpha, <const cuComplex*>a, lda, nnz, <const cuComplex*>x_val, <const int*>x_ind, <const cuComplex*>beta, <cuComplex*>y, <_IndexBase>idx_base, <void*>p_buffer)
    check_status(__status__)


cpdef int cgemvi_buffer_size(intptr_t handle, int trans_a, int m, int n, int nnz) except? -1:
    """See `cusparseCgemvi_bufferSize`."""
    cdef int p_buffer_size
    with nogil:
        __status__ = cusparseCgemvi_bufferSize(<Handle>handle, <_Operation>trans_a, m, n, nnz, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef zgemvi(intptr_t handle, int trans_a, int m, int n, intptr_t alpha, intptr_t a, int lda, int nnz, intptr_t x_val, intptr_t x_ind, intptr_t beta, intptr_t y, int idx_base, intptr_t p_buffer):
    """See `cusparseZgemvi`."""
    with nogil:
        __status__ = cusparseZgemvi(<Handle>handle, <_Operation>trans_a, m, n, <const cuDoubleComplex*>alpha, <const cuDoubleComplex*>a, lda, nnz, <const cuDoubleComplex*>x_val, <const int*>x_ind, <const cuDoubleComplex*>beta, <cuDoubleComplex*>y, <_IndexBase>idx_base, <void*>p_buffer)
    check_status(__status__)


cpdef int zgemvi_buffer_size(intptr_t handle, int trans_a, int m, int n, int nnz) except? -1:
    """See `cusparseZgemvi_bufferSize`."""
    cdef int p_buffer_size
    with nogil:
        __status__ = cusparseZgemvi_bufferSize(<Handle>handle, <_Operation>trans_a, m, n, nnz, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef sbsrmv(intptr_t handle, int dir_a, int trans_a, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y):
    """See `cusparseSbsrmv`."""
    with nogil:
        __status__ = cusparseSbsrmv(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nb, nnzb, <const float*>alpha, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const float*>x, <const float*>beta, <float*>y)
    check_status(__status__)


cpdef dbsrmv(intptr_t handle, int dir_a, int trans_a, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y):
    """See `cusparseDbsrmv`."""
    with nogil:
        __status__ = cusparseDbsrmv(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nb, nnzb, <const double*>alpha, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const double*>x, <const double*>beta, <double*>y)
    check_status(__status__)


cpdef cbsrmv(intptr_t handle, int dir_a, int trans_a, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y):
    """See `cusparseCbsrmv`."""
    with nogil:
        __status__ = cusparseCbsrmv(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nb, nnzb, <const cuComplex*>alpha, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const cuComplex*>x, <const cuComplex*>beta, <cuComplex*>y)
    check_status(__status__)


cpdef zbsrmv(intptr_t handle, int dir_a, int trans_a, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y):
    """See `cusparseZbsrmv`."""
    with nogil:
        __status__ = cusparseZbsrmv(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nb, nnzb, <const cuDoubleComplex*>alpha, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const cuDoubleComplex*>x, <const cuDoubleComplex*>beta, <cuDoubleComplex*>y)
    check_status(__status__)


cpdef sbsrxmv(intptr_t handle, int dir_a, int trans_a, int size_of_mask, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_mask_ptr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_end_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y):
    """See `cusparseSbsrxmv`."""
    with nogil:
        __status__ = cusparseSbsrxmv(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, size_of_mask, mb, nb, nnzb, <const float*>alpha, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_mask_ptr_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_end_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const float*>x, <const float*>beta, <float*>y)
    check_status(__status__)


cpdef dbsrxmv(intptr_t handle, int dir_a, int trans_a, int size_of_mask, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_mask_ptr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_end_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y):
    """See `cusparseDbsrxmv`."""
    with nogil:
        __status__ = cusparseDbsrxmv(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, size_of_mask, mb, nb, nnzb, <const double*>alpha, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_mask_ptr_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_end_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const double*>x, <const double*>beta, <double*>y)
    check_status(__status__)


cpdef cbsrxmv(intptr_t handle, int dir_a, int trans_a, int size_of_mask, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_mask_ptr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_end_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y):
    """See `cusparseCbsrxmv`."""
    with nogil:
        __status__ = cusparseCbsrxmv(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, size_of_mask, mb, nb, nnzb, <const cuComplex*>alpha, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_mask_ptr_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_end_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const cuComplex*>x, <const cuComplex*>beta, <cuComplex*>y)
    check_status(__status__)


cpdef zbsrxmv(intptr_t handle, int dir_a, int trans_a, int size_of_mask, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_mask_ptr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_end_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y):
    """See `cusparseZbsrxmv`."""
    with nogil:
        __status__ = cusparseZbsrxmv(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, size_of_mask, mb, nb, nnzb, <const cuDoubleComplex*>alpha, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_mask_ptr_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_end_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const cuDoubleComplex*>x, <const cuDoubleComplex*>beta, <cuDoubleComplex*>y)
    check_status(__status__)


cpdef int xbsrsv2_zero_pivot(intptr_t handle, intptr_t info) except? -1:
    """See `cusparseXbsrsv2_zeroPivot`."""
    cdef int position
    with nogil:
        __status__ = cusparseXbsrsv2_zeroPivot(<Handle>handle, <bsrsv2Info>info, &position)
    check_status(__status__)
    return position


cpdef int sbsrsv2_buffer_size(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info) except? -1:
    """See `cusparseSbsrsv2_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSbsrsv2_bufferSize(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dbsrsv2_buffer_size(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info) except? -1:
    """See `cusparseDbsrsv2_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDbsrsv2_bufferSize(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int cbsrsv2_buffer_size(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info) except? -1:
    """See `cusparseCbsrsv2_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCbsrsv2_bufferSize(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zbsrsv2_buffer_size(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info) except? -1:
    """See `cusparseZbsrsv2_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZbsrsv2_bufferSize(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t sbsrsv2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t info) except? 0:
    """See `cusparseSbsrsv2_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseSbsrsv2_bufferSizeExt(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_size, <bsrsv2Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dbsrsv2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t info) except? 0:
    """See `cusparseDbsrsv2_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDbsrsv2_bufferSizeExt(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_size, <bsrsv2Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t cbsrsv2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t info) except? 0:
    """See `cusparseCbsrsv2_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCbsrsv2_bufferSizeExt(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_size, <bsrsv2Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zbsrsv2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t info) except? 0:
    """See `cusparseZbsrsv2_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZbsrsv2_bufferSizeExt(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_size, <bsrsv2Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef sbsrsv2_analysis(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseSbsrsv2_analysis`."""
    with nogil:
        __status__ = cusparseSbsrsv2_analysis(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dbsrsv2_analysis(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDbsrsv2_analysis`."""
    with nogil:
        __status__ = cusparseDbsrsv2_analysis(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef cbsrsv2_analysis(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCbsrsv2_analysis`."""
    with nogil:
        __status__ = cusparseCbsrsv2_analysis(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zbsrsv2_analysis(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZbsrsv2_analysis`."""
    with nogil:
        __status__ = cusparseZbsrsv2_analysis(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef sbsrsv2_solve(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, intptr_t f, intptr_t x, int policy, intptr_t p_buffer):
    """See `cusparseSbsrsv2_solve`."""
    with nogil:
        __status__ = cusparseSbsrsv2_solve(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const float*>alpha, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, <const float*>f, <float*>x, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dbsrsv2_solve(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, intptr_t f, intptr_t x, int policy, intptr_t p_buffer):
    """See `cusparseDbsrsv2_solve`."""
    with nogil:
        __status__ = cusparseDbsrsv2_solve(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const double*>alpha, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, <const double*>f, <double*>x, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef cbsrsv2_solve(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, intptr_t f, intptr_t x, int policy, intptr_t p_buffer):
    """See `cusparseCbsrsv2_solve`."""
    with nogil:
        __status__ = cusparseCbsrsv2_solve(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const cuComplex*>alpha, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, <const cuComplex*>f, <cuComplex*>x, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zbsrsv2_solve(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, intptr_t f, intptr_t x, int policy, intptr_t p_buffer):
    """See `cusparseZbsrsv2_solve`."""
    with nogil:
        __status__ = cusparseZbsrsv2_solve(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, mb, nnzb, <const cuDoubleComplex*>alpha, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <bsrsv2Info>info, <const cuDoubleComplex*>f, <cuDoubleComplex*>x, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef sbsrmm(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int kb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t b, int ldb, intptr_t beta, intptr_t c, int ldc):
    """See `cusparseSbsrmm`."""
    with nogil:
        __status__ = cusparseSbsrmm(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_b, mb, n, kb, nnzb, <const float*>alpha, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, <const int>block_size, <const float*>b, <const int>ldb, <const float*>beta, <float*>c, ldc)
    check_status(__status__)


cpdef dbsrmm(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int kb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t b, int ldb, intptr_t beta, intptr_t c, int ldc):
    """See `cusparseDbsrmm`."""
    with nogil:
        __status__ = cusparseDbsrmm(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_b, mb, n, kb, nnzb, <const double*>alpha, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, <const int>block_size, <const double*>b, <const int>ldb, <const double*>beta, <double*>c, ldc)
    check_status(__status__)


cpdef cbsrmm(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int kb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t b, int ldb, intptr_t beta, intptr_t c, int ldc):
    """See `cusparseCbsrmm`."""
    with nogil:
        __status__ = cusparseCbsrmm(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_b, mb, n, kb, nnzb, <const cuComplex*>alpha, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, <const int>block_size, <const cuComplex*>b, <const int>ldb, <const cuComplex*>beta, <cuComplex*>c, ldc)
    check_status(__status__)


cpdef zbsrmm(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int kb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t b, int ldb, intptr_t beta, intptr_t c, int ldc):
    """See `cusparseZbsrmm`."""
    with nogil:
        __status__ = cusparseZbsrmm(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_b, mb, n, kb, nnzb, <const cuDoubleComplex*>alpha, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, <const int>block_size, <const cuDoubleComplex*>b, <const int>ldb, <const cuDoubleComplex*>beta, <cuDoubleComplex*>c, ldc)
    check_status(__status__)


cpdef int xbsrsm2_zero_pivot(intptr_t handle, intptr_t info) except? -1:
    """See `cusparseXbsrsm2_zeroPivot`."""
    cdef int position
    with nogil:
        __status__ = cusparseXbsrsm2_zeroPivot(<Handle>handle, <bsrsm2Info>info, &position)
    check_status(__status__)
    return position


cpdef int sbsrsm2_buffer_size(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? -1:
    """See `cusparseSbsrsm2_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSbsrsm2_bufferSize(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dbsrsm2_buffer_size(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? -1:
    """See `cusparseDbsrsm2_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDbsrsm2_bufferSize(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int cbsrsm2_buffer_size(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? -1:
    """See `cusparseCbsrsm2_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCbsrsm2_bufferSize(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zbsrsm2_buffer_size(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? -1:
    """See `cusparseZbsrsm2_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZbsrsm2_bufferSize(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t sbsrsm2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseSbsrsm2_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseSbsrsm2_bufferSizeExt(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_b, mb, n, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dbsrsm2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseDbsrsm2_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDbsrsm2_bufferSizeExt(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_b, mb, n, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t cbsrsm2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseCbsrsm2_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCbsrsm2_bufferSizeExt(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_b, mb, n, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zbsrsm2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseZbsrsm2_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZbsrsm2_bufferSizeExt(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_b, mb, n, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef sbsrsm2_analysis(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseSbsrsm2_analysis`."""
    with nogil:
        __status__ = cusparseSbsrsm2_analysis(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const MatDescr>descr_a, <const float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dbsrsm2_analysis(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDbsrsm2_analysis`."""
    with nogil:
        __status__ = cusparseDbsrsm2_analysis(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const MatDescr>descr_a, <const double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef cbsrsm2_analysis(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCbsrsm2_analysis`."""
    with nogil:
        __status__ = cusparseCbsrsm2_analysis(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zbsrsm2_analysis(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZbsrsm2_analysis`."""
    with nogil:
        __status__ = cusparseZbsrsm2_analysis(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef sbsrsm2_solve(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, intptr_t b, int ldb, intptr_t x, int ldx, int policy, intptr_t p_buffer):
    """See `cusparseSbsrsm2_solve`."""
    with nogil:
        __status__ = cusparseSbsrsm2_solve(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const float*>alpha, <const MatDescr>descr_a, <const float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, <const float*>b, ldb, <float*>x, ldx, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dbsrsm2_solve(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, intptr_t b, int ldb, intptr_t x, int ldx, int policy, intptr_t p_buffer):
    """See `cusparseDbsrsm2_solve`."""
    with nogil:
        __status__ = cusparseDbsrsm2_solve(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const double*>alpha, <const MatDescr>descr_a, <const double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, <const double*>b, ldb, <double*>x, ldx, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef cbsrsm2_solve(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, intptr_t b, int ldb, intptr_t x, int ldx, int policy, intptr_t p_buffer):
    """See `cusparseCbsrsm2_solve`."""
    with nogil:
        __status__ = cusparseCbsrsm2_solve(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const cuComplex*>alpha, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, <const cuComplex*>b, ldb, <cuComplex*>x, ldx, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zbsrsm2_solve(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, intptr_t b, int ldb, intptr_t x, int ldx, int policy, intptr_t p_buffer):
    """See `cusparseZbsrsm2_solve`."""
    with nogil:
        __status__ = cusparseZbsrsm2_solve(<Handle>handle, <_Direction>dir_a, <_Operation>trans_a, <_Operation>trans_xy, mb, n, nnzb, <const cuDoubleComplex*>alpha, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrsm2Info>info, <const cuDoubleComplex*>b, ldb, <cuDoubleComplex*>x, ldx, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef scsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val):
    """See `cusparseScsrilu02_numericBoost`."""
    with nogil:
        __status__ = cusparseScsrilu02_numericBoost(<Handle>handle, <csrilu02Info>info, enable_boost, <double*>tol, <float*>boost_val)
    check_status(__status__)


cpdef dcsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val):
    """See `cusparseDcsrilu02_numericBoost`."""
    with nogil:
        __status__ = cusparseDcsrilu02_numericBoost(<Handle>handle, <csrilu02Info>info, enable_boost, <double*>tol, <double*>boost_val)
    check_status(__status__)


cpdef ccsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val):
    """See `cusparseCcsrilu02_numericBoost`."""
    with nogil:
        __status__ = cusparseCcsrilu02_numericBoost(<Handle>handle, <csrilu02Info>info, enable_boost, <double*>tol, <cuComplex*>boost_val)
    check_status(__status__)


cpdef zcsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val):
    """See `cusparseZcsrilu02_numericBoost`."""
    with nogil:
        __status__ = cusparseZcsrilu02_numericBoost(<Handle>handle, <csrilu02Info>info, enable_boost, <double*>tol, <cuDoubleComplex*>boost_val)
    check_status(__status__)


cpdef int xcsrilu02_zero_pivot(intptr_t handle, intptr_t info) except? -1:
    """See `cusparseXcsrilu02_zeroPivot`."""
    cdef int position
    with nogil:
        __status__ = cusparseXcsrilu02_zeroPivot(<Handle>handle, <csrilu02Info>info, &position)
    check_status(__status__)
    return position


cpdef int scsrilu02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1:
    """See `cusparseScsrilu02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseScsrilu02_bufferSize(<Handle>handle, m, nnz, <const MatDescr>descr_a, <float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dcsrilu02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1:
    """See `cusparseDcsrilu02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDcsrilu02_bufferSize(<Handle>handle, m, nnz, <const MatDescr>descr_a, <double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int ccsrilu02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1:
    """See `cusparseCcsrilu02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCcsrilu02_bufferSize(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zcsrilu02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1:
    """See `cusparseZcsrilu02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZcsrilu02_bufferSize(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t scsrilu02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0:
    """See `cusparseScsrilu02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseScsrilu02_bufferSizeExt(<Handle>handle, m, nnz, <const MatDescr>descr_a, <float*>csr_sorted_val, <const int*>csr_sorted_row_ptr, <const int*>csr_sorted_col_ind, <csrilu02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dcsrilu02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0:
    """See `cusparseDcsrilu02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDcsrilu02_bufferSizeExt(<Handle>handle, m, nnz, <const MatDescr>descr_a, <double*>csr_sorted_val, <const int*>csr_sorted_row_ptr, <const int*>csr_sorted_col_ind, <csrilu02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t ccsrilu02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0:
    """See `cusparseCcsrilu02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCcsrilu02_bufferSizeExt(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuComplex*>csr_sorted_val, <const int*>csr_sorted_row_ptr, <const int*>csr_sorted_col_ind, <csrilu02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zcsrilu02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0:
    """See `cusparseZcsrilu02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZcsrilu02_bufferSizeExt(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuDoubleComplex*>csr_sorted_val, <const int*>csr_sorted_row_ptr, <const int*>csr_sorted_col_ind, <csrilu02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef scsrilu02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseScsrilu02_analysis`."""
    with nogil:
        __status__ = cusparseScsrilu02_analysis(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dcsrilu02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDcsrilu02_analysis`."""
    with nogil:
        __status__ = cusparseDcsrilu02_analysis(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef ccsrilu02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCcsrilu02_analysis`."""
    with nogil:
        __status__ = cusparseCcsrilu02_analysis(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zcsrilu02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZcsrilu02_analysis`."""
    with nogil:
        __status__ = cusparseZcsrilu02_analysis(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef scsrilu02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseScsrilu02`."""
    with nogil:
        __status__ = cusparseScsrilu02(<Handle>handle, m, nnz, <const MatDescr>descr_a, <float*>csr_sorted_val_a_val_m, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dcsrilu02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDcsrilu02`."""
    with nogil:
        __status__ = cusparseDcsrilu02(<Handle>handle, m, nnz, <const MatDescr>descr_a, <double*>csr_sorted_val_a_val_m, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef ccsrilu02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCcsrilu02`."""
    with nogil:
        __status__ = cusparseCcsrilu02(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuComplex*>csr_sorted_val_a_val_m, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zcsrilu02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZcsrilu02`."""
    with nogil:
        __status__ = cusparseZcsrilu02(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuDoubleComplex*>csr_sorted_val_a_val_m, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef sbsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val):
    """See `cusparseSbsrilu02_numericBoost`."""
    with nogil:
        __status__ = cusparseSbsrilu02_numericBoost(<Handle>handle, <bsrilu02Info>info, enable_boost, <double*>tol, <float*>boost_val)
    check_status(__status__)


cpdef dbsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val):
    """See `cusparseDbsrilu02_numericBoost`."""
    with nogil:
        __status__ = cusparseDbsrilu02_numericBoost(<Handle>handle, <bsrilu02Info>info, enable_boost, <double*>tol, <double*>boost_val)
    check_status(__status__)


cpdef cbsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val):
    """See `cusparseCbsrilu02_numericBoost`."""
    with nogil:
        __status__ = cusparseCbsrilu02_numericBoost(<Handle>handle, <bsrilu02Info>info, enable_boost, <double*>tol, <cuComplex*>boost_val)
    check_status(__status__)


cpdef zbsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val):
    """See `cusparseZbsrilu02_numericBoost`."""
    with nogil:
        __status__ = cusparseZbsrilu02_numericBoost(<Handle>handle, <bsrilu02Info>info, enable_boost, <double*>tol, <cuDoubleComplex*>boost_val)
    check_status(__status__)


cpdef int xbsrilu02_zero_pivot(intptr_t handle, intptr_t info) except? -1:
    """See `cusparseXbsrilu02_zeroPivot`."""
    cdef int position
    with nogil:
        __status__ = cusparseXbsrilu02_zeroPivot(<Handle>handle, <bsrilu02Info>info, &position)
    check_status(__status__)
    return position


cpdef int sbsrilu02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1:
    """See `cusparseSbsrilu02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSbsrilu02_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dbsrilu02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1:
    """See `cusparseDbsrilu02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDbsrilu02_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int cbsrilu02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1:
    """See `cusparseCbsrilu02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCbsrilu02_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zbsrilu02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1:
    """See `cusparseZbsrilu02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZbsrilu02_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t sbsrilu02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseSbsrilu02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseSbsrilu02_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrilu02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dbsrilu02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseDbsrilu02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDbsrilu02_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrilu02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t cbsrilu02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseCbsrilu02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCbsrilu02_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrilu02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zbsrilu02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseZbsrilu02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZbsrilu02_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsrilu02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef sbsrilu02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseSbsrilu02_analysis`."""
    with nogil:
        __status__ = cusparseSbsrilu02_analysis(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dbsrilu02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDbsrilu02_analysis`."""
    with nogil:
        __status__ = cusparseDbsrilu02_analysis(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef cbsrilu02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCbsrilu02_analysis`."""
    with nogil:
        __status__ = cusparseCbsrilu02_analysis(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zbsrilu02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZbsrilu02_analysis`."""
    with nogil:
        __status__ = cusparseZbsrilu02_analysis(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef sbsrilu02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseSbsrilu02`."""
    with nogil:
        __status__ = cusparseSbsrilu02(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dbsrilu02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDbsrilu02`."""
    with nogil:
        __status__ = cusparseDbsrilu02(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef cbsrilu02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCbsrilu02`."""
    with nogil:
        __status__ = cusparseCbsrilu02(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zbsrilu02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZbsrilu02`."""
    with nogil:
        __status__ = cusparseZbsrilu02(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsrilu02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef int xcsric02_zero_pivot(intptr_t handle, intptr_t info) except? -1:
    """See `cusparseXcsric02_zeroPivot`."""
    cdef int position
    with nogil:
        __status__ = cusparseXcsric02_zeroPivot(<Handle>handle, <csric02Info>info, &position)
    check_status(__status__)
    return position


cpdef int scsric02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1:
    """See `cusparseScsric02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseScsric02_bufferSize(<Handle>handle, m, nnz, <const MatDescr>descr_a, <float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dcsric02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1:
    """See `cusparseDcsric02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDcsric02_bufferSize(<Handle>handle, m, nnz, <const MatDescr>descr_a, <double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int ccsric02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1:
    """See `cusparseCcsric02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCcsric02_bufferSize(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zcsric02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1:
    """See `cusparseZcsric02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZcsric02_bufferSize(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t scsric02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0:
    """See `cusparseScsric02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseScsric02_bufferSizeExt(<Handle>handle, m, nnz, <const MatDescr>descr_a, <float*>csr_sorted_val, <const int*>csr_sorted_row_ptr, <const int*>csr_sorted_col_ind, <csric02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dcsric02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0:
    """See `cusparseDcsric02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDcsric02_bufferSizeExt(<Handle>handle, m, nnz, <const MatDescr>descr_a, <double*>csr_sorted_val, <const int*>csr_sorted_row_ptr, <const int*>csr_sorted_col_ind, <csric02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t ccsric02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0:
    """See `cusparseCcsric02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCcsric02_bufferSizeExt(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuComplex*>csr_sorted_val, <const int*>csr_sorted_row_ptr, <const int*>csr_sorted_col_ind, <csric02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zcsric02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0:
    """See `cusparseZcsric02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZcsric02_bufferSizeExt(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuDoubleComplex*>csr_sorted_val, <const int*>csr_sorted_row_ptr, <const int*>csr_sorted_col_ind, <csric02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef scsric02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseScsric02_analysis`."""
    with nogil:
        __status__ = cusparseScsric02_analysis(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dcsric02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDcsric02_analysis`."""
    with nogil:
        __status__ = cusparseDcsric02_analysis(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef ccsric02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCcsric02_analysis`."""
    with nogil:
        __status__ = cusparseCcsric02_analysis(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zcsric02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZcsric02_analysis`."""
    with nogil:
        __status__ = cusparseZcsric02_analysis(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef scsric02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseScsric02`."""
    with nogil:
        __status__ = cusparseScsric02(<Handle>handle, m, nnz, <const MatDescr>descr_a, <float*>csr_sorted_val_a_val_m, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dcsric02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDcsric02`."""
    with nogil:
        __status__ = cusparseDcsric02(<Handle>handle, m, nnz, <const MatDescr>descr_a, <double*>csr_sorted_val_a_val_m, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef ccsric02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCcsric02`."""
    with nogil:
        __status__ = cusparseCcsric02(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuComplex*>csr_sorted_val_a_val_m, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zcsric02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZcsric02`."""
    with nogil:
        __status__ = cusparseZcsric02(<Handle>handle, m, nnz, <const MatDescr>descr_a, <cuDoubleComplex*>csr_sorted_val_a_val_m, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <csric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef int xbsric02_zero_pivot(intptr_t handle, intptr_t info) except? -1:
    """See `cusparseXbsric02_zeroPivot`."""
    cdef int position
    with nogil:
        __status__ = cusparseXbsric02_zeroPivot(<Handle>handle, <bsric02Info>info, &position)
    check_status(__status__)
    return position


cpdef int sbsric02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1:
    """See `cusparseSbsric02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSbsric02_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dbsric02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1:
    """See `cusparseDbsric02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDbsric02_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int cbsric02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1:
    """See `cusparseCbsric02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCbsric02_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zbsric02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1:
    """See `cusparseZbsric02_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZbsric02_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t sbsric02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseSbsric02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseSbsric02_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsric02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dbsric02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseDbsric02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDbsric02_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsric02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t cbsric02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseCbsric02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCbsric02_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsric02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zbsric02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0:
    """See `cusparseZbsric02_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZbsric02_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_size, <bsric02Info>info, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef sbsric02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_input_buffer):
    """See `cusparseSbsric02_analysis`."""
    with nogil:
        __status__ = cusparseSbsric02_analysis(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <const float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, <_SolvePolicy>policy, <void*>p_input_buffer)
    check_status(__status__)


cpdef dbsric02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_input_buffer):
    """See `cusparseDbsric02_analysis`."""
    with nogil:
        __status__ = cusparseDbsric02_analysis(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <const double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, <_SolvePolicy>policy, <void*>p_input_buffer)
    check_status(__status__)


cpdef cbsric02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_input_buffer):
    """See `cusparseCbsric02_analysis`."""
    with nogil:
        __status__ = cusparseCbsric02_analysis(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, <_SolvePolicy>policy, <void*>p_input_buffer)
    check_status(__status__)


cpdef zbsric02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_input_buffer):
    """See `cusparseZbsric02_analysis`."""
    with nogil:
        __status__ = cusparseZbsric02_analysis(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, <_SolvePolicy>policy, <void*>p_input_buffer)
    check_status(__status__)


cpdef sbsric02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseSbsric02`."""
    with nogil:
        __status__ = cusparseSbsric02(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef dbsric02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseDbsric02`."""
    with nogil:
        __status__ = cusparseDbsric02(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef cbsric02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseCbsric02`."""
    with nogil:
        __status__ = cusparseCbsric02(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef zbsric02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer):
    """See `cusparseZbsric02`."""
    with nogil:
        __status__ = cusparseZbsric02(<Handle>handle, <_Direction>dir_a, mb, nnzb, <const MatDescr>descr_a, <cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, block_dim, <bsric02Info>info, <_SolvePolicy>policy, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sgtsv2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0:
    """See `cusparseSgtsv2_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSgtsv2_bufferSizeExt(<Handle>handle, m, n, <const float*>dl, <const float*>d, <const float*>du, <const float*>b, ldb, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t dgtsv2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0:
    """See `cusparseDgtsv2_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDgtsv2_bufferSizeExt(<Handle>handle, m, n, <const double*>dl, <const double*>d, <const double*>du, <const double*>b, ldb, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t cgtsv2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0:
    """See `cusparseCgtsv2_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCgtsv2_bufferSizeExt(<Handle>handle, m, n, <const cuComplex*>dl, <const cuComplex*>d, <const cuComplex*>du, <const cuComplex*>b, ldb, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t zgtsv2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0:
    """See `cusparseZgtsv2_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZgtsv2_bufferSizeExt(<Handle>handle, m, n, <const cuDoubleComplex*>dl, <const cuDoubleComplex*>d, <const cuDoubleComplex*>du, <const cuDoubleComplex*>b, ldb, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef sgtsv2(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer):
    """See `cusparseSgtsv2`."""
    with nogil:
        __status__ = cusparseSgtsv2(<Handle>handle, m, n, <const float*>dl, <const float*>d, <const float*>du, <float*>b, ldb, <void*>p_buffer)
    check_status(__status__)


cpdef dgtsv2(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer):
    """See `cusparseDgtsv2`."""
    with nogil:
        __status__ = cusparseDgtsv2(<Handle>handle, m, n, <const double*>dl, <const double*>d, <const double*>du, <double*>b, ldb, <void*>p_buffer)
    check_status(__status__)


cpdef cgtsv2(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer):
    """See `cusparseCgtsv2`."""
    with nogil:
        __status__ = cusparseCgtsv2(<Handle>handle, m, n, <const cuComplex*>dl, <const cuComplex*>d, <const cuComplex*>du, <cuComplex*>b, ldb, <void*>p_buffer)
    check_status(__status__)


cpdef zgtsv2(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer):
    """See `cusparseZgtsv2`."""
    with nogil:
        __status__ = cusparseZgtsv2(<Handle>handle, m, n, <const cuDoubleComplex*>dl, <const cuDoubleComplex*>d, <const cuDoubleComplex*>du, <cuDoubleComplex*>b, ldb, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sgtsv2_nopivot_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0:
    """See `cusparseSgtsv2_nopivot_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSgtsv2_nopivot_bufferSizeExt(<Handle>handle, m, n, <const float*>dl, <const float*>d, <const float*>du, <const float*>b, ldb, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t dgtsv2_nopivot_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0:
    """See `cusparseDgtsv2_nopivot_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDgtsv2_nopivot_bufferSizeExt(<Handle>handle, m, n, <const double*>dl, <const double*>d, <const double*>du, <const double*>b, ldb, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t cgtsv2_nopivot_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0:
    """See `cusparseCgtsv2_nopivot_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCgtsv2_nopivot_bufferSizeExt(<Handle>handle, m, n, <const cuComplex*>dl, <const cuComplex*>d, <const cuComplex*>du, <const cuComplex*>b, ldb, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t zgtsv2_nopivot_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0:
    """See `cusparseZgtsv2_nopivot_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZgtsv2_nopivot_bufferSizeExt(<Handle>handle, m, n, <const cuDoubleComplex*>dl, <const cuDoubleComplex*>d, <const cuDoubleComplex*>du, <const cuDoubleComplex*>b, ldb, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef sgtsv2_nopivot(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer):
    """See `cusparseSgtsv2_nopivot`."""
    with nogil:
        __status__ = cusparseSgtsv2_nopivot(<Handle>handle, m, n, <const float*>dl, <const float*>d, <const float*>du, <float*>b, ldb, <void*>p_buffer)
    check_status(__status__)


cpdef dgtsv2_nopivot(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer):
    """See `cusparseDgtsv2_nopivot`."""
    with nogil:
        __status__ = cusparseDgtsv2_nopivot(<Handle>handle, m, n, <const double*>dl, <const double*>d, <const double*>du, <double*>b, ldb, <void*>p_buffer)
    check_status(__status__)


cpdef cgtsv2_nopivot(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer):
    """See `cusparseCgtsv2_nopivot`."""
    with nogil:
        __status__ = cusparseCgtsv2_nopivot(<Handle>handle, m, n, <const cuComplex*>dl, <const cuComplex*>d, <const cuComplex*>du, <cuComplex*>b, ldb, <void*>p_buffer)
    check_status(__status__)


cpdef zgtsv2_nopivot(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer):
    """See `cusparseZgtsv2_nopivot`."""
    with nogil:
        __status__ = cusparseZgtsv2_nopivot(<Handle>handle, m, n, <const cuDoubleComplex*>dl, <const cuDoubleComplex*>d, <const cuDoubleComplex*>du, <cuDoubleComplex*>b, ldb, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sgtsv2strided_batch_buffer_size_ext(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride) except? 0:
    """See `cusparseSgtsv2StridedBatch_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSgtsv2StridedBatch_bufferSizeExt(<Handle>handle, m, <const float*>dl, <const float*>d, <const float*>du, <const float*>x, batch_count, batch_stride, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t dgtsv2strided_batch_buffer_size_ext(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride) except? 0:
    """See `cusparseDgtsv2StridedBatch_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDgtsv2StridedBatch_bufferSizeExt(<Handle>handle, m, <const double*>dl, <const double*>d, <const double*>du, <const double*>x, batch_count, batch_stride, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t cgtsv2strided_batch_buffer_size_ext(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride) except? 0:
    """See `cusparseCgtsv2StridedBatch_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCgtsv2StridedBatch_bufferSizeExt(<Handle>handle, m, <const cuComplex*>dl, <const cuComplex*>d, <const cuComplex*>du, <const cuComplex*>x, batch_count, batch_stride, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef size_t zgtsv2strided_batch_buffer_size_ext(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride) except? 0:
    """See `cusparseZgtsv2StridedBatch_bufferSizeExt`."""
    cdef size_t buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZgtsv2StridedBatch_bufferSizeExt(<Handle>handle, m, <const cuDoubleComplex*>dl, <const cuDoubleComplex*>d, <const cuDoubleComplex*>du, <const cuDoubleComplex*>x, batch_count, batch_stride, &buffer_size_in_bytes)
    check_status(__status__)
    return buffer_size_in_bytes


cpdef sgtsv2strided_batch(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride, intptr_t p_buffer):
    """See `cusparseSgtsv2StridedBatch`."""
    with nogil:
        __status__ = cusparseSgtsv2StridedBatch(<Handle>handle, m, <const float*>dl, <const float*>d, <const float*>du, <float*>x, batch_count, batch_stride, <void*>p_buffer)
    check_status(__status__)


cpdef dgtsv2strided_batch(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride, intptr_t p_buffer):
    """See `cusparseDgtsv2StridedBatch`."""
    with nogil:
        __status__ = cusparseDgtsv2StridedBatch(<Handle>handle, m, <const double*>dl, <const double*>d, <const double*>du, <double*>x, batch_count, batch_stride, <void*>p_buffer)
    check_status(__status__)


cpdef cgtsv2strided_batch(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride, intptr_t p_buffer):
    """See `cusparseCgtsv2StridedBatch`."""
    with nogil:
        __status__ = cusparseCgtsv2StridedBatch(<Handle>handle, m, <const cuComplex*>dl, <const cuComplex*>d, <const cuComplex*>du, <cuComplex*>x, batch_count, batch_stride, <void*>p_buffer)
    check_status(__status__)


cpdef zgtsv2strided_batch(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride, intptr_t p_buffer):
    """See `cusparseZgtsv2StridedBatch`."""
    with nogil:
        __status__ = cusparseZgtsv2StridedBatch(<Handle>handle, m, <const cuDoubleComplex*>dl, <const cuDoubleComplex*>d, <const cuDoubleComplex*>du, <cuDoubleComplex*>x, batch_count, batch_stride, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sgtsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count) except? 0:
    """See `cusparseSgtsvInterleavedBatch_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSgtsvInterleavedBatch_bufferSizeExt(<Handle>handle, algo, m, <const float*>dl, <const float*>d, <const float*>du, <const float*>x, batch_count, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t dgtsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count) except? 0:
    """See `cusparseDgtsvInterleavedBatch_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDgtsvInterleavedBatch_bufferSizeExt(<Handle>handle, algo, m, <const double*>dl, <const double*>d, <const double*>du, <const double*>x, batch_count, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t cgtsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count) except? 0:
    """See `cusparseCgtsvInterleavedBatch_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCgtsvInterleavedBatch_bufferSizeExt(<Handle>handle, algo, m, <const cuComplex*>dl, <const cuComplex*>d, <const cuComplex*>du, <const cuComplex*>x, batch_count, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t zgtsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count) except? 0:
    """See `cusparseZgtsvInterleavedBatch_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZgtsvInterleavedBatch_bufferSizeExt(<Handle>handle, algo, m, <const cuDoubleComplex*>dl, <const cuDoubleComplex*>d, <const cuDoubleComplex*>du, <const cuDoubleComplex*>x, batch_count, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef sgtsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, intptr_t p_buffer):
    """See `cusparseSgtsvInterleavedBatch`."""
    with nogil:
        __status__ = cusparseSgtsvInterleavedBatch(<Handle>handle, algo, m, <float*>dl, <float*>d, <float*>du, <float*>x, batch_count, <void*>p_buffer)
    check_status(__status__)


cpdef dgtsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, intptr_t p_buffer):
    """See `cusparseDgtsvInterleavedBatch`."""
    with nogil:
        __status__ = cusparseDgtsvInterleavedBatch(<Handle>handle, algo, m, <double*>dl, <double*>d, <double*>du, <double*>x, batch_count, <void*>p_buffer)
    check_status(__status__)


cpdef cgtsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, intptr_t p_buffer):
    """See `cusparseCgtsvInterleavedBatch`."""
    with nogil:
        __status__ = cusparseCgtsvInterleavedBatch(<Handle>handle, algo, m, <cuComplex*>dl, <cuComplex*>d, <cuComplex*>du, <cuComplex*>x, batch_count, <void*>p_buffer)
    check_status(__status__)


cpdef zgtsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, intptr_t p_buffer):
    """See `cusparseZgtsvInterleavedBatch`."""
    with nogil:
        __status__ = cusparseZgtsvInterleavedBatch(<Handle>handle, algo, m, <cuDoubleComplex*>dl, <cuDoubleComplex*>d, <cuDoubleComplex*>du, <cuDoubleComplex*>x, batch_count, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sgpsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count) except? 0:
    """See `cusparseSgpsvInterleavedBatch_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSgpsvInterleavedBatch_bufferSizeExt(<Handle>handle, algo, m, <const float*>ds, <const float*>dl, <const float*>d, <const float*>du, <const float*>dw, <const float*>x, batch_count, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t dgpsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count) except? 0:
    """See `cusparseDgpsvInterleavedBatch_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDgpsvInterleavedBatch_bufferSizeExt(<Handle>handle, algo, m, <const double*>ds, <const double*>dl, <const double*>d, <const double*>du, <const double*>dw, <const double*>x, batch_count, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t cgpsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count) except? 0:
    """See `cusparseCgpsvInterleavedBatch_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCgpsvInterleavedBatch_bufferSizeExt(<Handle>handle, algo, m, <const cuComplex*>ds, <const cuComplex*>dl, <const cuComplex*>d, <const cuComplex*>du, <const cuComplex*>dw, <const cuComplex*>x, batch_count, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t zgpsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count) except? 0:
    """See `cusparseZgpsvInterleavedBatch_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZgpsvInterleavedBatch_bufferSizeExt(<Handle>handle, algo, m, <const cuDoubleComplex*>ds, <const cuDoubleComplex*>dl, <const cuDoubleComplex*>d, <const cuDoubleComplex*>du, <const cuDoubleComplex*>dw, <const cuDoubleComplex*>x, batch_count, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef sgpsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count, intptr_t p_buffer):
    """See `cusparseSgpsvInterleavedBatch`."""
    with nogil:
        __status__ = cusparseSgpsvInterleavedBatch(<Handle>handle, algo, m, <float*>ds, <float*>dl, <float*>d, <float*>du, <float*>dw, <float*>x, batch_count, <void*>p_buffer)
    check_status(__status__)


cpdef dgpsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count, intptr_t p_buffer):
    """See `cusparseDgpsvInterleavedBatch`."""
    with nogil:
        __status__ = cusparseDgpsvInterleavedBatch(<Handle>handle, algo, m, <double*>ds, <double*>dl, <double*>d, <double*>du, <double*>dw, <double*>x, batch_count, <void*>p_buffer)
    check_status(__status__)


cpdef cgpsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count, intptr_t p_buffer):
    """See `cusparseCgpsvInterleavedBatch`."""
    with nogil:
        __status__ = cusparseCgpsvInterleavedBatch(<Handle>handle, algo, m, <cuComplex*>ds, <cuComplex*>dl, <cuComplex*>d, <cuComplex*>du, <cuComplex*>dw, <cuComplex*>x, batch_count, <void*>p_buffer)
    check_status(__status__)


cpdef zgpsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count, intptr_t p_buffer):
    """See `cusparseZgpsvInterleavedBatch`."""
    with nogil:
        __status__ = cusparseZgpsvInterleavedBatch(<Handle>handle, algo, m, <cuDoubleComplex*>ds, <cuDoubleComplex*>dl, <cuDoubleComplex*>d, <cuDoubleComplex*>du, <cuDoubleComplex*>dw, <cuDoubleComplex*>x, batch_count, <void*>p_buffer)
    check_status(__status__)


cpdef size_t scsrgeam2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0:
    """See `cusparseScsrgeam2_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseScsrgeam2_bufferSizeExt(<Handle>handle, m, n, <const float*>alpha, <const MatDescr>descr_a, nnz_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const float*>beta, <const MatDescr>descr_b, nnz_b, <const float*>csr_sorted_val_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <const float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t dcsrgeam2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0:
    """See `cusparseDcsrgeam2_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDcsrgeam2_bufferSizeExt(<Handle>handle, m, n, <const double*>alpha, <const MatDescr>descr_a, nnz_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const double*>beta, <const MatDescr>descr_b, nnz_b, <const double*>csr_sorted_val_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <const double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t ccsrgeam2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0:
    """See `cusparseCcsrgeam2_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCcsrgeam2_bufferSizeExt(<Handle>handle, m, n, <const cuComplex*>alpha, <const MatDescr>descr_a, nnz_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const cuComplex*>beta, <const MatDescr>descr_b, nnz_b, <const cuComplex*>csr_sorted_val_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <const cuComplex*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t zcsrgeam2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0:
    """See `cusparseZcsrgeam2_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZcsrgeam2_bufferSizeExt(<Handle>handle, m, n, <const cuDoubleComplex*>alpha, <const MatDescr>descr_a, nnz_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const cuDoubleComplex*>beta, <const MatDescr>descr_b, nnz_b, <const cuDoubleComplex*>csr_sorted_val_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <const cuDoubleComplex*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef xcsrgeam2nnz(intptr_t handle, int m, int n, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t workspace):
    """See `cusparseXcsrgeam2Nnz`."""
    with nogil:
        __status__ = cusparseXcsrgeam2Nnz(<Handle>handle, m, n, <const MatDescr>descr_a, nnz_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const MatDescr>descr_b, nnz_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <int*>csr_sorted_row_ptr_c, <int*>nnz_total_dev_host_ptr, <void*>workspace)
    check_status(__status__)


cpdef scsrgeam2(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer):
    """See `cusparseScsrgeam2`."""
    with nogil:
        __status__ = cusparseScsrgeam2(<Handle>handle, m, n, <const float*>alpha, <const MatDescr>descr_a, nnz_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const float*>beta, <const MatDescr>descr_b, nnz_b, <const float*>csr_sorted_val_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <float*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <void*>p_buffer)
    check_status(__status__)


cpdef dcsrgeam2(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer):
    """See `cusparseDcsrgeam2`."""
    with nogil:
        __status__ = cusparseDcsrgeam2(<Handle>handle, m, n, <const double*>alpha, <const MatDescr>descr_a, nnz_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const double*>beta, <const MatDescr>descr_b, nnz_b, <const double*>csr_sorted_val_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <double*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <void*>p_buffer)
    check_status(__status__)


cpdef ccsrgeam2(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer):
    """See `cusparseCcsrgeam2`."""
    with nogil:
        __status__ = cusparseCcsrgeam2(<Handle>handle, m, n, <const cuComplex*>alpha, <const MatDescr>descr_a, nnz_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const cuComplex*>beta, <const MatDescr>descr_b, nnz_b, <const cuComplex*>csr_sorted_val_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <cuComplex*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <void*>p_buffer)
    check_status(__status__)


cpdef zcsrgeam2(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer):
    """See `cusparseZcsrgeam2`."""
    with nogil:
        __status__ = cusparseZcsrgeam2(<Handle>handle, m, n, <const cuDoubleComplex*>alpha, <const MatDescr>descr_a, nnz_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const cuDoubleComplex*>beta, <const MatDescr>descr_b, nnz_b, <const cuDoubleComplex*>csr_sorted_val_b, <const int*>csr_sorted_row_ptr_b, <const int*>csr_sorted_col_ind_b, <const MatDescr>descr_c, <cuDoubleComplex*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <void*>p_buffer)
    check_status(__status__)


cpdef scsrcolor(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t fraction_to_color, intptr_t ncolors, intptr_t coloring, intptr_t reordering, intptr_t info):
    """See `cusparseScsrcolor`."""
    with nogil:
        __status__ = cusparseScsrcolor(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const float*>fraction_to_color, <int*>ncolors, <int*>coloring, <int*>reordering, <const cusparseColorInfo>info)
    check_status(__status__)


cpdef dcsrcolor(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t fraction_to_color, intptr_t ncolors, intptr_t coloring, intptr_t reordering, intptr_t info):
    """See `cusparseDcsrcolor`."""
    with nogil:
        __status__ = cusparseDcsrcolor(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const double*>fraction_to_color, <int*>ncolors, <int*>coloring, <int*>reordering, <const cusparseColorInfo>info)
    check_status(__status__)


cpdef ccsrcolor(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t fraction_to_color, intptr_t ncolors, intptr_t coloring, intptr_t reordering, intptr_t info):
    """See `cusparseCcsrcolor`."""
    with nogil:
        __status__ = cusparseCcsrcolor(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const float*>fraction_to_color, <int*>ncolors, <int*>coloring, <int*>reordering, <const cusparseColorInfo>info)
    check_status(__status__)


cpdef zcsrcolor(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t fraction_to_color, intptr_t ncolors, intptr_t coloring, intptr_t reordering, intptr_t info):
    """See `cusparseZcsrcolor`."""
    with nogil:
        __status__ = cusparseZcsrcolor(<Handle>handle, m, nnz, <const MatDescr>descr_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const double*>fraction_to_color, <int*>ncolors, <int*>coloring, <int*>reordering, <const cusparseColorInfo>info)
    check_status(__status__)


cpdef snnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t a, int lda, intptr_t nnz_per_row_col, intptr_t nnz_total_dev_host_ptr):
    """See `cusparseSnnz`."""
    with nogil:
        __status__ = cusparseSnnz(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const float*>a, lda, <int*>nnz_per_row_col, <int*>nnz_total_dev_host_ptr)
    check_status(__status__)


cpdef dnnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t a, int lda, intptr_t nnz_per_row_col, intptr_t nnz_total_dev_host_ptr):
    """See `cusparseDnnz`."""
    with nogil:
        __status__ = cusparseDnnz(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const double*>a, lda, <int*>nnz_per_row_col, <int*>nnz_total_dev_host_ptr)
    check_status(__status__)


cpdef cnnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t a, int lda, intptr_t nnz_per_row_col, intptr_t nnz_total_dev_host_ptr):
    """See `cusparseCnnz`."""
    with nogil:
        __status__ = cusparseCnnz(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuComplex*>a, lda, <int*>nnz_per_row_col, <int*>nnz_total_dev_host_ptr)
    check_status(__status__)


cpdef znnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t a, int lda, intptr_t nnz_per_row_col, intptr_t nnz_total_dev_host_ptr):
    """See `cusparseZnnz`."""
    with nogil:
        __status__ = cusparseZnnz(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuDoubleComplex*>a, lda, <int*>nnz_per_row_col, <int*>nnz_total_dev_host_ptr)
    check_status(__status__)


cpdef snnz_compress(intptr_t handle, int m, intptr_t descr, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t nnz_per_row, intptr_t nnz_c, float tol):
    """See `cusparseSnnz_compress`."""
    with nogil:
        __status__ = cusparseSnnz_compress(<Handle>handle, m, <const MatDescr>descr, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <int*>nnz_per_row, <int*>nnz_c, tol)
    check_status(__status__)


cpdef dnnz_compress(intptr_t handle, int m, intptr_t descr, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t nnz_per_row, intptr_t nnz_c, double tol):
    """See `cusparseDnnz_compress`."""
    with nogil:
        __status__ = cusparseDnnz_compress(<Handle>handle, m, <const MatDescr>descr, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <int*>nnz_per_row, <int*>nnz_c, tol)
    check_status(__status__)


cpdef cnnz_compress(intptr_t handle, int m, intptr_t descr, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t nnz_per_row, intptr_t nnz_c, complex tol):
    """See `cusparseCnnz_compress`."""
    cdef cuComplex _tol_ = cuComplex(tol.real, tol.imag)
    with nogil:
        __status__ = cusparseCnnz_compress(<Handle>handle, m, <const MatDescr>descr, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <int*>nnz_per_row, <int*>nnz_c, <cuComplex>_tol_)
    check_status(__status__)


cpdef znnz_compress(intptr_t handle, int m, intptr_t descr, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t nnz_per_row, intptr_t nnz_c, complex tol):
    """See `cusparseZnnz_compress`."""
    cdef cuDoubleComplex _tol_ = cuDoubleComplex(tol.real, tol.imag)
    with nogil:
        __status__ = cusparseZnnz_compress(<Handle>handle, m, <const MatDescr>descr, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <int*>nnz_per_row, <int*>nnz_c, <cuDoubleComplex>_tol_)
    check_status(__status__)


cpdef scsr2csr_compress(intptr_t handle, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_col_ind_a, intptr_t csr_sorted_row_ptr_a, int nnz_a, intptr_t nnz_per_row, intptr_t csr_sorted_val_c, intptr_t csr_sorted_col_ind_c, intptr_t csr_sorted_row_ptr_c, float tol):
    """See `cusparseScsr2csr_compress`."""
    with nogil:
        __status__ = cusparseScsr2csr_compress(<Handle>handle, m, n, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_col_ind_a, <const int*>csr_sorted_row_ptr_a, nnz_a, <const int*>nnz_per_row, <float*>csr_sorted_val_c, <int*>csr_sorted_col_ind_c, <int*>csr_sorted_row_ptr_c, tol)
    check_status(__status__)


cpdef dcsr2csr_compress(intptr_t handle, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_col_ind_a, intptr_t csr_sorted_row_ptr_a, int nnz_a, intptr_t nnz_per_row, intptr_t csr_sorted_val_c, intptr_t csr_sorted_col_ind_c, intptr_t csr_sorted_row_ptr_c, double tol):
    """See `cusparseDcsr2csr_compress`."""
    with nogil:
        __status__ = cusparseDcsr2csr_compress(<Handle>handle, m, n, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_col_ind_a, <const int*>csr_sorted_row_ptr_a, nnz_a, <const int*>nnz_per_row, <double*>csr_sorted_val_c, <int*>csr_sorted_col_ind_c, <int*>csr_sorted_row_ptr_c, tol)
    check_status(__status__)


cpdef ccsr2csr_compress(intptr_t handle, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_col_ind_a, intptr_t csr_sorted_row_ptr_a, int nnz_a, intptr_t nnz_per_row, intptr_t csr_sorted_val_c, intptr_t csr_sorted_col_ind_c, intptr_t csr_sorted_row_ptr_c, complex tol):
    """See `cusparseCcsr2csr_compress`."""
    cdef cuComplex _tol_ = cuComplex(tol.real, tol.imag)
    with nogil:
        __status__ = cusparseCcsr2csr_compress(<Handle>handle, m, n, <const MatDescr>descr_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_col_ind_a, <const int*>csr_sorted_row_ptr_a, nnz_a, <const int*>nnz_per_row, <cuComplex*>csr_sorted_val_c, <int*>csr_sorted_col_ind_c, <int*>csr_sorted_row_ptr_c, <cuComplex>_tol_)
    check_status(__status__)


cpdef zcsr2csr_compress(intptr_t handle, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_col_ind_a, intptr_t csr_sorted_row_ptr_a, int nnz_a, intptr_t nnz_per_row, intptr_t csr_sorted_val_c, intptr_t csr_sorted_col_ind_c, intptr_t csr_sorted_row_ptr_c, complex tol):
    """See `cusparseZcsr2csr_compress`."""
    cdef cuDoubleComplex _tol_ = cuDoubleComplex(tol.real, tol.imag)
    with nogil:
        __status__ = cusparseZcsr2csr_compress(<Handle>handle, m, n, <const MatDescr>descr_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_col_ind_a, <const int*>csr_sorted_row_ptr_a, nnz_a, <const int*>nnz_per_row, <cuDoubleComplex*>csr_sorted_val_c, <int*>csr_sorted_col_ind_c, <int*>csr_sorted_row_ptr_c, <cuDoubleComplex>_tol_)
    check_status(__status__)


cpdef xcoo2csr(intptr_t handle, intptr_t coo_row_ind, int nnz, int m, intptr_t csr_sorted_row_ptr, int idx_base):
    """See `cusparseXcoo2csr`."""
    with nogil:
        __status__ = cusparseXcoo2csr(<Handle>handle, <const int*>coo_row_ind, nnz, m, <int*>csr_sorted_row_ptr, <_IndexBase>idx_base)
    check_status(__status__)


cpdef xcsr2coo(intptr_t handle, intptr_t csr_sorted_row_ptr, int nnz, int m, intptr_t coo_row_ind, int idx_base):
    """See `cusparseXcsr2coo`."""
    with nogil:
        __status__ = cusparseXcsr2coo(<Handle>handle, <const int*>csr_sorted_row_ptr, nnz, m, <int*>coo_row_ind, <_IndexBase>idx_base)
    check_status(__status__)


cpdef xcsr2bsr_nnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr):
    """See `cusparseXcsr2bsrNnz`."""
    with nogil:
        __status__ = cusparseXcsr2bsrNnz(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <int*>bsr_sorted_row_ptr_c, <int*>nnz_total_dev_host_ptr)
    check_status(__status__)


cpdef scsr2bsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c):
    """See `cusparseScsr2bsr`."""
    with nogil:
        __status__ = cusparseScsr2bsr(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <float*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c)
    check_status(__status__)


cpdef dcsr2bsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c):
    """See `cusparseDcsr2bsr`."""
    with nogil:
        __status__ = cusparseDcsr2bsr(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <double*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c)
    check_status(__status__)


cpdef ccsr2bsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c):
    """See `cusparseCcsr2bsr`."""
    with nogil:
        __status__ = cusparseCcsr2bsr(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <cuComplex*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c)
    check_status(__status__)


cpdef zcsr2bsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c):
    """See `cusparseZcsr2bsr`."""
    with nogil:
        __status__ = cusparseZcsr2bsr(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <cuDoubleComplex*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c)
    check_status(__status__)


cpdef sbsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseSbsr2csr`."""
    with nogil:
        __status__ = cusparseSbsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <float*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef dbsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseDbsr2csr`."""
    with nogil:
        __status__ = cusparseDbsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <double*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef cbsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseCbsr2csr`."""
    with nogil:
        __status__ = cusparseCbsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <cuComplex*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef zbsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseZbsr2csr`."""
    with nogil:
        __status__ = cusparseZbsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, block_dim, <const MatDescr>descr_c, <cuDoubleComplex*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef int sgebsr2gebsc_buffer_size(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? -1:
    """See `cusparseSgebsr2gebsc_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSgebsr2gebsc_bufferSize(<Handle>handle, mb, nb, nnzb, <const float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dgebsr2gebsc_buffer_size(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? -1:
    """See `cusparseDgebsr2gebsc_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDgebsr2gebsc_bufferSize(<Handle>handle, mb, nb, nnzb, <const double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int cgebsr2gebsc_buffer_size(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? -1:
    """See `cusparseCgebsr2gebsc_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCgebsr2gebsc_bufferSize(<Handle>handle, mb, nb, nnzb, <const cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zgebsr2gebsc_buffer_size(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? -1:
    """See `cusparseZgebsr2gebsc_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZgebsr2gebsc_bufferSize(<Handle>handle, mb, nb, nnzb, <const cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t sgebsr2gebsc_buffer_size_ext(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? 0:
    """See `cusparseSgebsr2gebsc_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseSgebsr2gebsc_bufferSizeExt(<Handle>handle, mb, nb, nnzb, <const float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dgebsr2gebsc_buffer_size_ext(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? 0:
    """See `cusparseDgebsr2gebsc_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDgebsr2gebsc_bufferSizeExt(<Handle>handle, mb, nb, nnzb, <const double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t cgebsr2gebsc_buffer_size_ext(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? 0:
    """See `cusparseCgebsr2gebsc_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCgebsr2gebsc_bufferSizeExt(<Handle>handle, mb, nb, nnzb, <const cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zgebsr2gebsc_buffer_size_ext(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? 0:
    """See `cusparseZgebsr2gebsc_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZgebsr2gebsc_bufferSizeExt(<Handle>handle, mb, nb, nnzb, <const cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef sgebsr2gebsc(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim, intptr_t bsc_val, intptr_t bsc_row_ind, intptr_t bsc_col_ptr, int copy_values, int idx_base, intptr_t p_buffer):
    """See `cusparseSgebsr2gebsc`."""
    with nogil:
        __status__ = cusparseSgebsr2gebsc(<Handle>handle, mb, nb, nnzb, <const float*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, <float*>bsc_val, <int*>bsc_row_ind, <int*>bsc_col_ptr, <_Action>copy_values, <_IndexBase>idx_base, <void*>p_buffer)
    check_status(__status__)


cpdef dgebsr2gebsc(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim, intptr_t bsc_val, intptr_t bsc_row_ind, intptr_t bsc_col_ptr, int copy_values, int idx_base, intptr_t p_buffer):
    """See `cusparseDgebsr2gebsc`."""
    with nogil:
        __status__ = cusparseDgebsr2gebsc(<Handle>handle, mb, nb, nnzb, <const double*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, <double*>bsc_val, <int*>bsc_row_ind, <int*>bsc_col_ptr, <_Action>copy_values, <_IndexBase>idx_base, <void*>p_buffer)
    check_status(__status__)


cpdef cgebsr2gebsc(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim, intptr_t bsc_val, intptr_t bsc_row_ind, intptr_t bsc_col_ptr, int copy_values, int idx_base, intptr_t p_buffer):
    """See `cusparseCgebsr2gebsc`."""
    with nogil:
        __status__ = cusparseCgebsr2gebsc(<Handle>handle, mb, nb, nnzb, <const cuComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, <cuComplex*>bsc_val, <int*>bsc_row_ind, <int*>bsc_col_ptr, <_Action>copy_values, <_IndexBase>idx_base, <void*>p_buffer)
    check_status(__status__)


cpdef zgebsr2gebsc(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim, intptr_t bsc_val, intptr_t bsc_row_ind, intptr_t bsc_col_ptr, int copy_values, int idx_base, intptr_t p_buffer):
    """See `cusparseZgebsr2gebsc`."""
    with nogil:
        __status__ = cusparseZgebsr2gebsc(<Handle>handle, mb, nb, nnzb, <const cuDoubleComplex*>bsr_sorted_val, <const int*>bsr_sorted_row_ptr, <const int*>bsr_sorted_col_ind, row_block_dim, col_block_dim, <cuDoubleComplex*>bsc_val, <int*>bsc_row_ind, <int*>bsc_col_ptr, <_Action>copy_values, <_IndexBase>idx_base, <void*>p_buffer)
    check_status(__status__)


cpdef xgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseXgebsr2csr`."""
    with nogil:
        __status__ = cusparseXgebsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim, col_block_dim, <const MatDescr>descr_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef sgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseSgebsr2csr`."""
    with nogil:
        __status__ = cusparseSgebsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim, col_block_dim, <const MatDescr>descr_c, <float*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef dgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseDgebsr2csr`."""
    with nogil:
        __status__ = cusparseDgebsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim, col_block_dim, <const MatDescr>descr_c, <double*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef cgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseCgebsr2csr`."""
    with nogil:
        __status__ = cusparseCgebsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim, col_block_dim, <const MatDescr>descr_c, <cuComplex*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef zgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c):
    """See `cusparseZgebsr2csr`."""
    with nogil:
        __status__ = cusparseZgebsr2csr(<Handle>handle, <_Direction>dir_a, mb, nb, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim, col_block_dim, <const MatDescr>descr_c, <cuDoubleComplex*>csr_sorted_val_c, <int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c)
    check_status(__status__)


cpdef int scsr2gebsr_buffer_size(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? -1:
    """See `cusparseScsr2gebsr_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseScsr2gebsr_bufferSize(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, row_block_dim, col_block_dim, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dcsr2gebsr_buffer_size(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? -1:
    """See `cusparseDcsr2gebsr_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDcsr2gebsr_bufferSize(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, row_block_dim, col_block_dim, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int ccsr2gebsr_buffer_size(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? -1:
    """See `cusparseCcsr2gebsr_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCcsr2gebsr_bufferSize(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, row_block_dim, col_block_dim, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zcsr2gebsr_buffer_size(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? -1:
    """See `cusparseZcsr2gebsr_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZcsr2gebsr_bufferSize(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, row_block_dim, col_block_dim, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t scsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? 0:
    """See `cusparseScsr2gebsr_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseScsr2gebsr_bufferSizeExt(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, row_block_dim, col_block_dim, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dcsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? 0:
    """See `cusparseDcsr2gebsr_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDcsr2gebsr_bufferSizeExt(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, row_block_dim, col_block_dim, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t ccsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? 0:
    """See `cusparseCcsr2gebsr_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCcsr2gebsr_bufferSizeExt(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, row_block_dim, col_block_dim, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zcsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? 0:
    """See `cusparseZcsr2gebsr_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZcsr2gebsr_bufferSizeExt(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, row_block_dim, col_block_dim, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef xcsr2gebsr_nnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_row_ptr_c, int row_block_dim, int col_block_dim, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer):
    """See `cusparseXcsr2gebsrNnz`."""
    with nogil:
        __status__ = cusparseXcsr2gebsrNnz(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const MatDescr>descr_c, <int*>bsr_sorted_row_ptr_c, row_block_dim, col_block_dim, <int*>nnz_total_dev_host_ptr, <void*>p_buffer)
    check_status(__status__)


cpdef scsr2gebsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim, int col_block_dim, intptr_t p_buffer):
    """See `cusparseScsr2gebsr`."""
    with nogil:
        __status__ = cusparseScsr2gebsr(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const MatDescr>descr_c, <float*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c, row_block_dim, col_block_dim, <void*>p_buffer)
    check_status(__status__)


cpdef dcsr2gebsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim, int col_block_dim, intptr_t p_buffer):
    """See `cusparseDcsr2gebsr`."""
    with nogil:
        __status__ = cusparseDcsr2gebsr(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const MatDescr>descr_c, <double*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c, row_block_dim, col_block_dim, <void*>p_buffer)
    check_status(__status__)


cpdef ccsr2gebsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim, int col_block_dim, intptr_t p_buffer):
    """See `cusparseCcsr2gebsr`."""
    with nogil:
        __status__ = cusparseCcsr2gebsr(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const MatDescr>descr_c, <cuComplex*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c, row_block_dim, col_block_dim, <void*>p_buffer)
    check_status(__status__)


cpdef zcsr2gebsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim, int col_block_dim, intptr_t p_buffer):
    """See `cusparseZcsr2gebsr`."""
    with nogil:
        __status__ = cusparseZcsr2gebsr(<Handle>handle, <_Direction>dir_a, m, n, <const MatDescr>descr_a, <const cuDoubleComplex*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const MatDescr>descr_c, <cuDoubleComplex*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c, row_block_dim, col_block_dim, <void*>p_buffer)
    check_status(__status__)


cpdef int sgebsr2gebsr_buffer_size(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? -1:
    """See `cusparseSgebsr2gebsr_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSgebsr2gebsr_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, row_block_dim_c, col_block_dim_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int dgebsr2gebsr_buffer_size(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? -1:
    """See `cusparseDgebsr2gebsr_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDgebsr2gebsr_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, row_block_dim_c, col_block_dim_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int cgebsr2gebsr_buffer_size(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? -1:
    """See `cusparseCgebsr2gebsr_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCgebsr2gebsr_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, row_block_dim_c, col_block_dim_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef int zgebsr2gebsr_buffer_size(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? -1:
    """See `cusparseZgebsr2gebsr_bufferSize`."""
    cdef int p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZgebsr2gebsr_bufferSize(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, row_block_dim_c, col_block_dim_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t sgebsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? 0:
    """See `cusparseSgebsr2gebsr_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseSgebsr2gebsr_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, row_block_dim_c, col_block_dim_c, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t dgebsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? 0:
    """See `cusparseDgebsr2gebsr_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseDgebsr2gebsr_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, row_block_dim_c, col_block_dim_c, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t cgebsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? 0:
    """See `cusparseCgebsr2gebsr_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseCgebsr2gebsr_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, row_block_dim_c, col_block_dim_c, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef size_t zgebsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? 0:
    """See `cusparseZgebsr2gebsr_bufferSizeExt`."""
    cdef size_t p_buffer_size
    with nogil:
        __status__ = cusparseZgebsr2gebsr_bufferSizeExt(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, row_block_dim_c, col_block_dim_c, &p_buffer_size)
    check_status(__status__)
    return p_buffer_size


cpdef xgebsr2gebsr_nnz(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_row_ptr_c, int row_block_dim_c, int col_block_dim_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer):
    """See `cusparseXgebsr2gebsrNnz`."""
    with nogil:
        __status__ = cusparseXgebsr2gebsrNnz(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, <const MatDescr>descr_c, <int*>bsr_sorted_row_ptr_c, row_block_dim_c, col_block_dim_c, <int*>nnz_total_dev_host_ptr, <void*>p_buffer)
    check_status(__status__)


cpdef sgebsr2gebsr(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim_c, int col_block_dim_c, intptr_t p_buffer):
    """See `cusparseSgebsr2gebsr`."""
    with nogil:
        __status__ = cusparseSgebsr2gebsr(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const float*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, <const MatDescr>descr_c, <float*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c, row_block_dim_c, col_block_dim_c, <void*>p_buffer)
    check_status(__status__)


cpdef dgebsr2gebsr(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim_c, int col_block_dim_c, intptr_t p_buffer):
    """See `cusparseDgebsr2gebsr`."""
    with nogil:
        __status__ = cusparseDgebsr2gebsr(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const double*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, <const MatDescr>descr_c, <double*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c, row_block_dim_c, col_block_dim_c, <void*>p_buffer)
    check_status(__status__)


cpdef cgebsr2gebsr(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim_c, int col_block_dim_c, intptr_t p_buffer):
    """See `cusparseCgebsr2gebsr`."""
    with nogil:
        __status__ = cusparseCgebsr2gebsr(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const cuComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, <const MatDescr>descr_c, <cuComplex*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c, row_block_dim_c, col_block_dim_c, <void*>p_buffer)
    check_status(__status__)


cpdef zgebsr2gebsr(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim_c, int col_block_dim_c, intptr_t p_buffer):
    """See `cusparseZgebsr2gebsr`."""
    with nogil:
        __status__ = cusparseZgebsr2gebsr(<Handle>handle, <_Direction>dir_a, mb, nb, nnzb, <const MatDescr>descr_a, <const cuDoubleComplex*>bsr_sorted_val_a, <const int*>bsr_sorted_row_ptr_a, <const int*>bsr_sorted_col_ind_a, row_block_dim_a, col_block_dim_a, <const MatDescr>descr_c, <cuDoubleComplex*>bsr_sorted_val_c, <int*>bsr_sorted_row_ptr_c, <int*>bsr_sorted_col_ind_c, row_block_dim_c, col_block_dim_c, <void*>p_buffer)
    check_status(__status__)


cpdef create_identity_permutation(intptr_t handle, int n, intptr_t p):
    """See `cusparseCreateIdentityPermutation`."""
    with nogil:
        __status__ = cusparseCreateIdentityPermutation(<Handle>handle, n, <int*>p)
    check_status(__status__)


cpdef size_t xcoosort_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t coo_rows_a, intptr_t coo_cols_a) except? 0:
    """See `cusparseXcoosort_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseXcoosort_bufferSizeExt(<Handle>handle, m, n, nnz, <const int*>coo_rows_a, <const int*>coo_cols_a, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef xcoosort_by_row(intptr_t handle, int m, int n, int nnz, intptr_t coo_rows_a, intptr_t coo_cols_a, intptr_t p, intptr_t p_buffer):
    """See `cusparseXcoosortByRow`."""
    with nogil:
        __status__ = cusparseXcoosortByRow(<Handle>handle, m, n, nnz, <int*>coo_rows_a, <int*>coo_cols_a, <int*>p, <void*>p_buffer)
    check_status(__status__)


cpdef xcoosort_by_column(intptr_t handle, int m, int n, int nnz, intptr_t coo_rows_a, intptr_t coo_cols_a, intptr_t p, intptr_t p_buffer):
    """See `cusparseXcoosortByColumn`."""
    with nogil:
        __status__ = cusparseXcoosortByColumn(<Handle>handle, m, n, nnz, <int*>coo_rows_a, <int*>coo_cols_a, <int*>p, <void*>p_buffer)
    check_status(__status__)


cpdef size_t xcsrsort_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_row_ptr_a, intptr_t csr_col_ind_a) except? 0:
    """See `cusparseXcsrsort_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseXcsrsort_bufferSizeExt(<Handle>handle, m, n, nnz, <const int*>csr_row_ptr_a, <const int*>csr_col_ind_a, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef xcsrsort(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_row_ptr_a, intptr_t csr_col_ind_a, intptr_t p, intptr_t p_buffer):
    """See `cusparseXcsrsort`."""
    with nogil:
        __status__ = cusparseXcsrsort(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <const int*>csr_row_ptr_a, <int*>csr_col_ind_a, <int*>p, <void*>p_buffer)
    check_status(__status__)


cpdef size_t xcscsort_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csc_col_ptr_a, intptr_t csc_row_ind_a) except? 0:
    """See `cusparseXcscsort_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseXcscsort_bufferSizeExt(<Handle>handle, m, n, nnz, <const int*>csc_col_ptr_a, <const int*>csc_row_ind_a, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef xcscsort(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csc_col_ptr_a, intptr_t csc_row_ind_a, intptr_t p, intptr_t p_buffer):
    """See `cusparseXcscsort`."""
    with nogil:
        __status__ = cusparseXcscsort(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <const int*>csc_col_ptr_a, <int*>csc_row_ind_a, <int*>p, <void*>p_buffer)
    check_status(__status__)


cpdef size_t scsru2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info) except? 0:
    """See `cusparseScsru2csr_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseScsru2csr_bufferSizeExt(<Handle>handle, m, n, nnz, <float*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t dcsru2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info) except? 0:
    """See `cusparseDcsru2csr_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDcsru2csr_bufferSizeExt(<Handle>handle, m, n, nnz, <double*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t ccsru2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info) except? 0:
    """See `cusparseCcsru2csr_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseCcsru2csr_bufferSizeExt(<Handle>handle, m, n, nnz, <cuComplex*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t zcsru2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info) except? 0:
    """See `cusparseZcsru2csr_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseZcsru2csr_bufferSizeExt(<Handle>handle, m, n, nnz, <cuDoubleComplex*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef scsru2csr(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer):
    """See `cusparseScsru2csr`."""
    with nogil:
        __status__ = cusparseScsru2csr(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <float*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef dcsru2csr(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer):
    """See `cusparseDcsru2csr`."""
    with nogil:
        __status__ = cusparseDcsru2csr(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <double*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef ccsru2csr(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer):
    """See `cusparseCcsru2csr`."""
    with nogil:
        __status__ = cusparseCcsru2csr(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <cuComplex*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef zcsru2csr(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer):
    """See `cusparseZcsru2csr`."""
    with nogil:
        __status__ = cusparseZcsru2csr(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <cuDoubleComplex*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef scsr2csru(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer):
    """See `cusparseScsr2csru`."""
    with nogil:
        __status__ = cusparseScsr2csru(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <float*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef dcsr2csru(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer):
    """See `cusparseDcsr2csru`."""
    with nogil:
        __status__ = cusparseDcsr2csru(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <double*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef ccsr2csru(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer):
    """See `cusparseCcsr2csru`."""
    with nogil:
        __status__ = cusparseCcsr2csru(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <cuComplex*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef zcsr2csru(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer):
    """See `cusparseZcsr2csru`."""
    with nogil:
        __status__ = cusparseZcsr2csru(<Handle>handle, m, n, nnz, <const MatDescr>descr_a, <cuDoubleComplex*>csr_val, <const int*>csr_row_ptr, <int*>csr_col_ind, <csru2csrInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sprune_dense2csr_buffer_size_ext(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0:
    """See `cusparseSpruneDense2csr_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSpruneDense2csr_bufferSizeExt(<Handle>handle, m, n, <const float*>a, lda, <const float*>threshold, <const MatDescr>descr_c, <const float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t dprune_dense2csr_buffer_size_ext(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0:
    """See `cusparseDpruneDense2csr_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDpruneDense2csr_bufferSizeExt(<Handle>handle, m, n, <const double*>a, lda, <const double*>threshold, <const MatDescr>descr_c, <const double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef sprune_dense2csr_nnz(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer):
    """See `cusparseSpruneDense2csrNnz`."""
    with nogil:
        __status__ = cusparseSpruneDense2csrNnz(<Handle>handle, m, n, <const float*>a, lda, <const float*>threshold, <const MatDescr>descr_c, <int*>csr_row_ptr_c, <int*>nnz_total_dev_host_ptr, <void*>p_buffer)
    check_status(__status__)


cpdef dprune_dense2csr_nnz(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer):
    """See `cusparseDpruneDense2csrNnz`."""
    with nogil:
        __status__ = cusparseDpruneDense2csrNnz(<Handle>handle, m, n, <const double*>a, lda, <const double*>threshold, <const MatDescr>descr_c, <int*>csr_sorted_row_ptr_c, <int*>nnz_total_dev_host_ptr, <void*>p_buffer)
    check_status(__status__)


cpdef sprune_dense2csr(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer):
    """See `cusparseSpruneDense2csr`."""
    with nogil:
        __status__ = cusparseSpruneDense2csr(<Handle>handle, m, n, <const float*>a, lda, <const float*>threshold, <const MatDescr>descr_c, <float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <void*>p_buffer)
    check_status(__status__)


cpdef dprune_dense2csr(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer):
    """See `cusparseDpruneDense2csr`."""
    with nogil:
        __status__ = cusparseDpruneDense2csr(<Handle>handle, m, n, <const double*>a, lda, <const double*>threshold, <const MatDescr>descr_c, <double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sprune_csr2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0:
    """See `cusparseSpruneCsr2csr_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSpruneCsr2csr_bufferSizeExt(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const float*>threshold, <const MatDescr>descr_c, <const float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t dprune_csr2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0:
    """See `cusparseDpruneCsr2csr_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDpruneCsr2csr_bufferSizeExt(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const double*>threshold, <const MatDescr>descr_c, <const double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef sprune_csr2csr_nnz(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer):
    """See `cusparseSpruneCsr2csrNnz`."""
    with nogil:
        __status__ = cusparseSpruneCsr2csrNnz(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const float*>threshold, <const MatDescr>descr_c, <int*>csr_sorted_row_ptr_c, <int*>nnz_total_dev_host_ptr, <void*>p_buffer)
    check_status(__status__)


cpdef dprune_csr2csr_nnz(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer):
    """See `cusparseDpruneCsr2csrNnz`."""
    with nogil:
        __status__ = cusparseDpruneCsr2csrNnz(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const double*>threshold, <const MatDescr>descr_c, <int*>csr_sorted_row_ptr_c, <int*>nnz_total_dev_host_ptr, <void*>p_buffer)
    check_status(__status__)


cpdef sprune_csr2csr(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer):
    """See `cusparseSpruneCsr2csr`."""
    with nogil:
        __status__ = cusparseSpruneCsr2csr(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const float*>threshold, <const MatDescr>descr_c, <float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <void*>p_buffer)
    check_status(__status__)


cpdef dprune_csr2csr(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer):
    """See `cusparseDpruneCsr2csr`."""
    with nogil:
        __status__ = cusparseDpruneCsr2csr(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, <const double*>threshold, <const MatDescr>descr_c, <double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sprune_dense2csr_by_percentage_buffer_size_ext(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info) except? 0:
    """See `cusparseSpruneDense2csrByPercentage_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSpruneDense2csrByPercentage_bufferSizeExt(<Handle>handle, m, n, <const float*>a, lda, percentage, <const MatDescr>descr_c, <const float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, <pruneInfo>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t dprune_dense2csr_by_percentage_buffer_size_ext(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info) except? 0:
    """See `cusparseDpruneDense2csrByPercentage_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDpruneDense2csrByPercentage_bufferSizeExt(<Handle>handle, m, n, <const double*>a, lda, percentage, <const MatDescr>descr_c, <const double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, <pruneInfo>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef sprune_dense2csr_nnz_by_percentage(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t info, intptr_t p_buffer):
    """See `cusparseSpruneDense2csrNnzByPercentage`."""
    with nogil:
        __status__ = cusparseSpruneDense2csrNnzByPercentage(<Handle>handle, m, n, <const float*>a, lda, percentage, <const MatDescr>descr_c, <int*>csr_row_ptr_c, <int*>nnz_total_dev_host_ptr, <pruneInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef dprune_dense2csr_nnz_by_percentage(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t info, intptr_t p_buffer):
    """See `cusparseDpruneDense2csrNnzByPercentage`."""
    with nogil:
        __status__ = cusparseDpruneDense2csrNnzByPercentage(<Handle>handle, m, n, <const double*>a, lda, percentage, <const MatDescr>descr_c, <int*>csr_row_ptr_c, <int*>nnz_total_dev_host_ptr, <pruneInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef sprune_dense2csr_by_percentage(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info, intptr_t p_buffer):
    """See `cusparseSpruneDense2csrByPercentage`."""
    with nogil:
        __status__ = cusparseSpruneDense2csrByPercentage(<Handle>handle, m, n, <const float*>a, lda, percentage, <const MatDescr>descr_c, <float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <pruneInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef dprune_dense2csr_by_percentage(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info, intptr_t p_buffer):
    """See `cusparseDpruneDense2csrByPercentage`."""
    with nogil:
        __status__ = cusparseDpruneDense2csrByPercentage(<Handle>handle, m, n, <const double*>a, lda, percentage, <const MatDescr>descr_c, <double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <pruneInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef size_t sprune_csr2csr_by_percentage_buffer_size_ext(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info) except? 0:
    """See `cusparseSpruneCsr2csrByPercentage_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseSpruneCsr2csrByPercentage_bufferSizeExt(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, percentage, <const MatDescr>descr_c, <const float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, <pruneInfo>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef size_t dprune_csr2csr_by_percentage_buffer_size_ext(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info) except? 0:
    """See `cusparseDpruneCsr2csrByPercentage_bufferSizeExt`."""
    cdef size_t p_buffer_size_in_bytes
    with nogil:
        __status__ = cusparseDpruneCsr2csrByPercentage_bufferSizeExt(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, percentage, <const MatDescr>descr_c, <const double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <const int*>csr_sorted_col_ind_c, <pruneInfo>info, &p_buffer_size_in_bytes)
    check_status(__status__)
    return p_buffer_size_in_bytes


cpdef sprune_csr2csr_nnz_by_percentage(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t info, intptr_t p_buffer):
    """See `cusparseSpruneCsr2csrNnzByPercentage`."""
    with nogil:
        __status__ = cusparseSpruneCsr2csrNnzByPercentage(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, percentage, <const MatDescr>descr_c, <int*>csr_sorted_row_ptr_c, <int*>nnz_total_dev_host_ptr, <pruneInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef dprune_csr2csr_nnz_by_percentage(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t info, intptr_t p_buffer):
    """See `cusparseDpruneCsr2csrNnzByPercentage`."""
    with nogil:
        __status__ = cusparseDpruneCsr2csrNnzByPercentage(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, percentage, <const MatDescr>descr_c, <int*>csr_sorted_row_ptr_c, <int*>nnz_total_dev_host_ptr, <pruneInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef sprune_csr2csr_by_percentage(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info, intptr_t p_buffer):
    """See `cusparseSpruneCsr2csrByPercentage`."""
    with nogil:
        __status__ = cusparseSpruneCsr2csrByPercentage(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const float*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, percentage, <const MatDescr>descr_c, <float*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <pruneInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef dprune_csr2csr_by_percentage(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info, intptr_t p_buffer):
    """See `cusparseDpruneCsr2csrByPercentage`."""
    with nogil:
        __status__ = cusparseDpruneCsr2csrByPercentage(<Handle>handle, m, n, nnz_a, <const MatDescr>descr_a, <const double*>csr_sorted_val_a, <const int*>csr_sorted_row_ptr_a, <const int*>csr_sorted_col_ind_a, percentage, <const MatDescr>descr_c, <double*>csr_sorted_val_c, <const int*>csr_sorted_row_ptr_c, <int*>csr_sorted_col_ind_c, <pruneInfo>info, <void*>p_buffer)
    check_status(__status__)


cpdef csr2csc_ex2(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t csc_val, intptr_t csc_col_ptr, intptr_t csc_row_ind, int val_type, int copy_values, int idx_base, int alg, intptr_t buffer):
    """See `cusparseCsr2cscEx2`."""
    with nogil:
        __status__ = cusparseCsr2cscEx2(<Handle>handle, m, n, nnz, <const void*>csr_val, <const int*>csr_row_ptr, <const int*>csr_col_ind, <void*>csc_val, <int*>csc_col_ptr, <int*>csc_row_ind, <DataType>val_type, <_Action>copy_values, <_IndexBase>idx_base, <_Csr2CscAlg>alg, <void*>buffer)
    check_status(__status__)


cpdef size_t csr2csc_ex2_buffer_size(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t csc_val, intptr_t csc_col_ptr, intptr_t csc_row_ind, int val_type, int copy_values, int idx_base, int alg) except? 0:
    """See `cusparseCsr2cscEx2_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseCsr2cscEx2_bufferSize(<Handle>handle, m, n, nnz, <const void*>csr_val, <const int*>csr_row_ptr, <const int*>csr_col_ind, <void*>csc_val, <int*>csc_col_ptr, <int*>csc_row_ind, <DataType>val_type, <_Action>copy_values, <_IndexBase>idx_base, <_Csr2CscAlg>alg, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef intptr_t create_sp_vec(int64_t size, int64_t nnz, intptr_t indices, intptr_t values, int idx_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateSpVec`."""
    cdef SpVecDescr sp_vec_descr
    with nogil:
        __status__ = cusparseCreateSpVec(&sp_vec_descr, size, nnz, <void*>indices, <void*>values, <_IndexType>idx_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_vec_descr


cpdef intptr_t create_const_sp_vec(int64_t size, int64_t nnz, intptr_t indices, intptr_t values, int idx_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateConstSpVec`."""
    cdef ConstSpVecDescr sp_vec_descr
    with nogil:
        __status__ = cusparseCreateConstSpVec(&sp_vec_descr, size, nnz, <const void*>indices, <const void*>values, <_IndexType>idx_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_vec_descr


cpdef destroy_sp_vec(intptr_t sp_vec_descr):
    """See `cusparseDestroySpVec`."""
    with nogil:
        __status__ = cusparseDestroySpVec(<ConstSpVecDescr>sp_vec_descr)
    check_status(__status__)


cpdef tuple sp_vec_get(intptr_t sp_vec_descr):
    """See `cusparseSpVecGet`."""
    cdef int64_t size
    cdef int64_t nnz
    cdef void* indices
    cdef void* values
    cdef _IndexType idx_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseSpVecGet(<SpVecDescr>sp_vec_descr, &size, &nnz, &indices, &values, &idx_type, &idx_base, &value_type)
    check_status(__status__)
    return (size, nnz, <intptr_t>indices, <intptr_t>values, <int>idx_type, <int>idx_base, <int>value_type)


cpdef tuple const_sp_vec_get(intptr_t sp_vec_descr):
    """See `cusparseConstSpVecGet`."""
    cdef int64_t size
    cdef int64_t nnz
    cdef const void* indices
    cdef const void* values
    cdef _IndexType idx_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseConstSpVecGet(<ConstSpVecDescr>sp_vec_descr, &size, &nnz, &indices, &values, &idx_type, &idx_base, &value_type)
    check_status(__status__)
    return (size, nnz, <intptr_t>indices, <intptr_t>values, <int>idx_type, <int>idx_base, <int>value_type)


cpdef int sp_vec_get_index_base(intptr_t sp_vec_descr) except? -1:
    """See `cusparseSpVecGetIndexBase`."""
    cdef _IndexBase idx_base
    with nogil:
        __status__ = cusparseSpVecGetIndexBase(<ConstSpVecDescr>sp_vec_descr, &idx_base)
    check_status(__status__)
    return <int>idx_base


cpdef intptr_t sp_vec_get_values(intptr_t sp_vec_descr) except? -1:
    """See `cusparseSpVecGetValues`."""
    cdef void* values
    with nogil:
        __status__ = cusparseSpVecGetValues(<SpVecDescr>sp_vec_descr, &values)
    check_status(__status__)
    return <intptr_t>values


cpdef intptr_t const_sp_vec_get_values(intptr_t sp_vec_descr) except? -1:
    """See `cusparseConstSpVecGetValues`."""
    cdef const void* values
    with nogil:
        __status__ = cusparseConstSpVecGetValues(<ConstSpVecDescr>sp_vec_descr, &values)
    check_status(__status__)
    return <intptr_t>values


cpdef sp_vec_set_values(intptr_t sp_vec_descr, intptr_t values):
    """See `cusparseSpVecSetValues`."""
    with nogil:
        __status__ = cusparseSpVecSetValues(<SpVecDescr>sp_vec_descr, <void*>values)
    check_status(__status__)


cpdef intptr_t create_dn_vec(int64_t size, intptr_t values, int value_type) except? 0:
    """See `cusparseCreateDnVec`."""
    cdef DnVecDescr dn_vec_descr
    with nogil:
        __status__ = cusparseCreateDnVec(&dn_vec_descr, size, <void*>values, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>dn_vec_descr


cpdef intptr_t create_const_dn_vec(int64_t size, intptr_t values, int value_type) except? 0:
    """See `cusparseCreateConstDnVec`."""
    cdef ConstDnVecDescr dn_vec_descr
    with nogil:
        __status__ = cusparseCreateConstDnVec(&dn_vec_descr, size, <const void*>values, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>dn_vec_descr


cpdef destroy_dn_vec(intptr_t dn_vec_descr):
    """See `cusparseDestroyDnVec`."""
    with nogil:
        __status__ = cusparseDestroyDnVec(<ConstDnVecDescr>dn_vec_descr)
    check_status(__status__)


cpdef tuple dn_vec_get(intptr_t dn_vec_descr):
    """See `cusparseDnVecGet`."""
    cdef int64_t size
    cdef void* values
    cdef DataType value_type
    with nogil:
        __status__ = cusparseDnVecGet(<DnVecDescr>dn_vec_descr, &size, &values, &value_type)
    check_status(__status__)
    return (size, <intptr_t>values, <int>value_type)


cpdef tuple const_dn_vec_get(intptr_t dn_vec_descr):
    """See `cusparseConstDnVecGet`."""
    cdef int64_t size
    cdef const void* values
    cdef DataType value_type
    with nogil:
        __status__ = cusparseConstDnVecGet(<ConstDnVecDescr>dn_vec_descr, &size, &values, &value_type)
    check_status(__status__)
    return (size, <intptr_t>values, <int>value_type)


cpdef intptr_t dn_vec_get_values(intptr_t dn_vec_descr) except? -1:
    """See `cusparseDnVecGetValues`."""
    cdef void* values
    with nogil:
        __status__ = cusparseDnVecGetValues(<DnVecDescr>dn_vec_descr, &values)
    check_status(__status__)
    return <intptr_t>values


cpdef intptr_t const_dn_vec_get_values(intptr_t dn_vec_descr) except? -1:
    """See `cusparseConstDnVecGetValues`."""
    cdef const void* values
    with nogil:
        __status__ = cusparseConstDnVecGetValues(<ConstDnVecDescr>dn_vec_descr, &values)
    check_status(__status__)
    return <intptr_t>values


cpdef dn_vec_set_values(intptr_t dn_vec_descr, intptr_t values):
    """See `cusparseDnVecSetValues`."""
    with nogil:
        __status__ = cusparseDnVecSetValues(<DnVecDescr>dn_vec_descr, <void*>values)
    check_status(__status__)


cpdef destroy_sp_mat(intptr_t sp_mat_descr):
    """See `cusparseDestroySpMat`."""
    with nogil:
        __status__ = cusparseDestroySpMat(<ConstSpMatDescr>sp_mat_descr)
    check_status(__status__)


cpdef int sp_mat_get_format(intptr_t sp_mat_descr) except? -1:
    """See `cusparseSpMatGetFormat`."""
    cdef _Format format
    with nogil:
        __status__ = cusparseSpMatGetFormat(<ConstSpMatDescr>sp_mat_descr, &format)
    check_status(__status__)
    return <int>format


cpdef int sp_mat_get_index_base(intptr_t sp_mat_descr) except? -1:
    """See `cusparseSpMatGetIndexBase`."""
    cdef _IndexBase idx_base
    with nogil:
        __status__ = cusparseSpMatGetIndexBase(<ConstSpMatDescr>sp_mat_descr, &idx_base)
    check_status(__status__)
    return <int>idx_base


cpdef intptr_t sp_mat_get_values(intptr_t sp_mat_descr) except? -1:
    """See `cusparseSpMatGetValues`."""
    cdef void* values
    with nogil:
        __status__ = cusparseSpMatGetValues(<SpMatDescr>sp_mat_descr, &values)
    check_status(__status__)
    return <intptr_t>values


cpdef intptr_t const_sp_mat_get_values(intptr_t sp_mat_descr) except? -1:
    """See `cusparseConstSpMatGetValues`."""
    cdef const void* values
    with nogil:
        __status__ = cusparseConstSpMatGetValues(<ConstSpMatDescr>sp_mat_descr, &values)
    check_status(__status__)
    return <intptr_t>values


cpdef sp_mat_set_values(intptr_t sp_mat_descr, intptr_t values):
    """See `cusparseSpMatSetValues`."""
    with nogil:
        __status__ = cusparseSpMatSetValues(<SpMatDescr>sp_mat_descr, <void*>values)
    check_status(__status__)


cpdef tuple sp_mat_get_size(intptr_t sp_mat_descr):
    """See `cusparseSpMatGetSize`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t nnz
    with nogil:
        __status__ = cusparseSpMatGetSize(<ConstSpMatDescr>sp_mat_descr, &rows, &cols, &nnz)
    check_status(__status__)
    return (rows, cols, nnz)


cpdef int sp_mat_get_strided_batch(intptr_t sp_mat_descr) except? -1:
    """See `cusparseSpMatGetStridedBatch`."""
    cdef int batch_count
    with nogil:
        __status__ = cusparseSpMatGetStridedBatch(<ConstSpMatDescr>sp_mat_descr, &batch_count)
    check_status(__status__)
    return batch_count


cpdef coo_set_strided_batch(intptr_t sp_mat_descr, int batch_count, int64_t batch_stride):
    """See `cusparseCooSetStridedBatch`."""
    with nogil:
        __status__ = cusparseCooSetStridedBatch(<SpMatDescr>sp_mat_descr, batch_count, batch_stride)
    check_status(__status__)


cpdef csr_set_strided_batch(intptr_t sp_mat_descr, int batch_count, int64_t offsets_batch_stride, int64_t columns_values_batch_stride):
    """See `cusparseCsrSetStridedBatch`."""
    with nogil:
        __status__ = cusparseCsrSetStridedBatch(<SpMatDescr>sp_mat_descr, batch_count, offsets_batch_stride, columns_values_batch_stride)
    check_status(__status__)


######################### Python specific utility #########################

cdef dict sp_mat_attribute_sizes = {
    CUSPARSE_SPMAT_FILL_MODE: _numpy.int32,
    CUSPARSE_SPMAT_DIAG_TYPE: _numpy.int32,
    CUSPARSE_SPMAT_STORAGE: _numpy.int32,
    CUSPARSE_SPMAT_SYMMETRY_TYPE: _numpy.int32,
}

cpdef get_sp_mat_attribute_dtype(int attr):
    """Get the Python data type of the corresponding :class:`SpMatAttribute` attribute.

    Args:
        attr (:class:`SpMatAttribute`): The attribute to query.

    Returns:
        The data type of the queried attribute.

    .. note:: This API has no C counterpart and is a convenient helper for
        allocating memory for :func:`sp_mat_get_attribute`, :func:`sp_mat_set_attribute`.
    """
    return sp_mat_attribute_sizes[attr]

###########################################################################

cpdef sp_mat_get_attribute(intptr_t sp_mat_descr, int attribute, intptr_t data, size_t data_size):
    """See `cusparseSpMatGetAttribute`."""
    with nogil:
        __status__ = cusparseSpMatGetAttribute(<ConstSpMatDescr>sp_mat_descr, <_SpMatAttribute>attribute, <void*>data, data_size)
    check_status(__status__)


cpdef sp_mat_set_attribute(intptr_t sp_mat_descr, int attribute, intptr_t data, size_t data_size):
    """See `cusparseSpMatSetAttribute`."""
    with nogil:
        __status__ = cusparseSpMatSetAttribute(<SpMatDescr>sp_mat_descr, <_SpMatAttribute>attribute, <void*>data, data_size)
    check_status(__status__)


cpdef intptr_t create_csr(int64_t rows, int64_t cols, int64_t nnz, intptr_t csr_row_offsets, intptr_t csr_col_ind, intptr_t csr_values, int csr_row_offsets_type, int csr_col_ind_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateCsr`."""
    cdef SpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateCsr(&sp_mat_descr, rows, cols, nnz, <void*>csr_row_offsets, <void*>csr_col_ind, <void*>csr_values, <_IndexType>csr_row_offsets_type, <_IndexType>csr_col_ind_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef intptr_t create_const_csr(int64_t rows, int64_t cols, int64_t nnz, intptr_t csr_row_offsets, intptr_t csr_col_ind, intptr_t csr_values, int csr_row_offsets_type, int csr_col_ind_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateConstCsr`."""
    cdef ConstSpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateConstCsr(&sp_mat_descr, rows, cols, nnz, <const void*>csr_row_offsets, <const void*>csr_col_ind, <const void*>csr_values, <_IndexType>csr_row_offsets_type, <_IndexType>csr_col_ind_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef intptr_t create_csc(int64_t rows, int64_t cols, int64_t nnz, intptr_t csc_col_offsets, intptr_t csc_row_ind, intptr_t csc_values, int csc_col_offsets_type, int csc_row_ind_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateCsc`."""
    cdef SpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateCsc(&sp_mat_descr, rows, cols, nnz, <void*>csc_col_offsets, <void*>csc_row_ind, <void*>csc_values, <_IndexType>csc_col_offsets_type, <_IndexType>csc_row_ind_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef intptr_t create_const_csc(int64_t rows, int64_t cols, int64_t nnz, intptr_t csc_col_offsets, intptr_t csc_row_ind, intptr_t csc_values, int csc_col_offsets_type, int csc_row_ind_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateConstCsc`."""
    cdef ConstSpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateConstCsc(&sp_mat_descr, rows, cols, nnz, <const void*>csc_col_offsets, <const void*>csc_row_ind, <const void*>csc_values, <_IndexType>csc_col_offsets_type, <_IndexType>csc_row_ind_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef tuple csr_get(intptr_t sp_mat_descr):
    """See `cusparseCsrGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t nnz
    cdef void* csr_row_offsets
    cdef void* csr_col_ind
    cdef void* csr_values
    cdef _IndexType csr_row_offsets_type
    cdef _IndexType csr_col_ind_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseCsrGet(<SpMatDescr>sp_mat_descr, &rows, &cols, &nnz, &csr_row_offsets, &csr_col_ind, &csr_values, &csr_row_offsets_type, &csr_col_ind_type, &idx_base, &value_type)
    check_status(__status__)
    return (rows, cols, nnz, <intptr_t>csr_row_offsets, <intptr_t>csr_col_ind, <intptr_t>csr_values, <int>csr_row_offsets_type, <int>csr_col_ind_type, <int>idx_base, <int>value_type)


cpdef tuple const_csr_get(intptr_t sp_mat_descr):
    """See `cusparseConstCsrGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t nnz
    cdef const void* csr_row_offsets
    cdef const void* csr_col_ind
    cdef const void* csr_values
    cdef _IndexType csr_row_offsets_type
    cdef _IndexType csr_col_ind_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseConstCsrGet(<ConstSpMatDescr>sp_mat_descr, &rows, &cols, &nnz, &csr_row_offsets, &csr_col_ind, &csr_values, &csr_row_offsets_type, &csr_col_ind_type, &idx_base, &value_type)
    check_status(__status__)
    return (rows, cols, nnz, <intptr_t>csr_row_offsets, <intptr_t>csr_col_ind, <intptr_t>csr_values, <int>csr_row_offsets_type, <int>csr_col_ind_type, <int>idx_base, <int>value_type)


cpdef tuple csc_get(intptr_t sp_mat_descr):
    """See `cusparseCscGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t nnz
    cdef void* csc_col_offsets
    cdef void* csc_row_ind
    cdef void* csc_values
    cdef _IndexType csc_col_offsets_type
    cdef _IndexType csc_row_ind_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseCscGet(<SpMatDescr>sp_mat_descr, &rows, &cols, &nnz, &csc_col_offsets, &csc_row_ind, &csc_values, &csc_col_offsets_type, &csc_row_ind_type, &idx_base, &value_type)
    check_status(__status__)
    return (rows, cols, nnz, <intptr_t>csc_col_offsets, <intptr_t>csc_row_ind, <intptr_t>csc_values, <int>csc_col_offsets_type, <int>csc_row_ind_type, <int>idx_base, <int>value_type)


cpdef tuple const_csc_get(intptr_t sp_mat_descr):
    """See `cusparseConstCscGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t nnz
    cdef const void* csc_col_offsets
    cdef const void* csc_row_ind
    cdef const void* csc_values
    cdef _IndexType csc_col_offsets_type
    cdef _IndexType csc_row_ind_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseConstCscGet(<ConstSpMatDescr>sp_mat_descr, &rows, &cols, &nnz, &csc_col_offsets, &csc_row_ind, &csc_values, &csc_col_offsets_type, &csc_row_ind_type, &idx_base, &value_type)
    check_status(__status__)
    return (rows, cols, nnz, <intptr_t>csc_col_offsets, <intptr_t>csc_row_ind, <intptr_t>csc_values, <int>csc_col_offsets_type, <int>csc_row_ind_type, <int>idx_base, <int>value_type)


cpdef csr_set_pointers(intptr_t sp_mat_descr, intptr_t csr_row_offsets, intptr_t csr_col_ind, intptr_t csr_values):
    """See `cusparseCsrSetPointers`."""
    with nogil:
        __status__ = cusparseCsrSetPointers(<SpMatDescr>sp_mat_descr, <void*>csr_row_offsets, <void*>csr_col_ind, <void*>csr_values)
    check_status(__status__)


cpdef csc_set_pointers(intptr_t sp_mat_descr, intptr_t csc_col_offsets, intptr_t csc_row_ind, intptr_t csc_values):
    """See `cusparseCscSetPointers`."""
    with nogil:
        __status__ = cusparseCscSetPointers(<SpMatDescr>sp_mat_descr, <void*>csc_col_offsets, <void*>csc_row_ind, <void*>csc_values)
    check_status(__status__)


cpdef intptr_t create_coo(int64_t rows, int64_t cols, int64_t nnz, intptr_t coo_row_ind, intptr_t coo_col_ind, intptr_t coo_values, int coo_idx_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateCoo`."""
    cdef SpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateCoo(&sp_mat_descr, rows, cols, nnz, <void*>coo_row_ind, <void*>coo_col_ind, <void*>coo_values, <_IndexType>coo_idx_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef intptr_t create_const_coo(int64_t rows, int64_t cols, int64_t nnz, intptr_t coo_row_ind, intptr_t coo_col_ind, intptr_t coo_values, int coo_idx_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateConstCoo`."""
    cdef ConstSpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateConstCoo(&sp_mat_descr, rows, cols, nnz, <const void*>coo_row_ind, <const void*>coo_col_ind, <const void*>coo_values, <_IndexType>coo_idx_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef tuple coo_get(intptr_t sp_mat_descr):
    """See `cusparseCooGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t nnz
    cdef void* coo_row_ind
    cdef void* coo_col_ind
    cdef void* coo_values
    cdef _IndexType idx_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseCooGet(<SpMatDescr>sp_mat_descr, &rows, &cols, &nnz, &coo_row_ind, &coo_col_ind, &coo_values, &idx_type, &idx_base, &value_type)
    check_status(__status__)
    return (rows, cols, nnz, <intptr_t>coo_row_ind, <intptr_t>coo_col_ind, <intptr_t>coo_values, <int>idx_type, <int>idx_base, <int>value_type)


cpdef tuple const_coo_get(intptr_t sp_mat_descr):
    """See `cusparseConstCooGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t nnz
    cdef const void* coo_row_ind
    cdef const void* coo_col_ind
    cdef const void* coo_values
    cdef _IndexType idx_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseConstCooGet(<ConstSpMatDescr>sp_mat_descr, &rows, &cols, &nnz, &coo_row_ind, &coo_col_ind, &coo_values, &idx_type, &idx_base, &value_type)
    check_status(__status__)
    return (rows, cols, nnz, <intptr_t>coo_row_ind, <intptr_t>coo_col_ind, <intptr_t>coo_values, <int>idx_type, <int>idx_base, <int>value_type)


cpdef coo_set_pointers(intptr_t sp_mat_descr, intptr_t coo_rows, intptr_t coo_columns, intptr_t coo_values):
    """See `cusparseCooSetPointers`."""
    with nogil:
        __status__ = cusparseCooSetPointers(<SpMatDescr>sp_mat_descr, <void*>coo_rows, <void*>coo_columns, <void*>coo_values)
    check_status(__status__)


cpdef intptr_t create_blocked_ell(int64_t rows, int64_t cols, int64_t ell_block_size, int64_t ell_cols, intptr_t ell_col_ind, intptr_t ell_value, int ell_idx_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateBlockedEll`."""
    cdef SpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateBlockedEll(&sp_mat_descr, rows, cols, ell_block_size, ell_cols, <void*>ell_col_ind, <void*>ell_value, <_IndexType>ell_idx_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef intptr_t create_const_blocked_ell(int64_t rows, int64_t cols, int64_t ell_block_size, int64_t ell_cols, intptr_t ell_col_ind, intptr_t ell_value, int ell_idx_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateConstBlockedEll`."""
    cdef ConstSpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateConstBlockedEll(&sp_mat_descr, rows, cols, ell_block_size, ell_cols, <const void*>ell_col_ind, <const void*>ell_value, <_IndexType>ell_idx_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef tuple blocked_ell_get(intptr_t sp_mat_descr):
    """See `cusparseBlockedEllGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t ell_block_size
    cdef int64_t ell_cols
    cdef void* ell_col_ind
    cdef void* ell_value
    cdef _IndexType ell_idx_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseBlockedEllGet(<SpMatDescr>sp_mat_descr, &rows, &cols, &ell_block_size, &ell_cols, &ell_col_ind, &ell_value, &ell_idx_type, &idx_base, &value_type)
    check_status(__status__)
    return (rows, cols, ell_block_size, ell_cols, <intptr_t>ell_col_ind, <intptr_t>ell_value, <int>ell_idx_type, <int>idx_base, <int>value_type)


cpdef tuple const_blocked_ell_get(intptr_t sp_mat_descr):
    """See `cusparseConstBlockedEllGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t ell_block_size
    cdef int64_t ell_cols
    cdef const void* ell_col_ind
    cdef const void* ell_value
    cdef _IndexType ell_idx_type
    cdef _IndexBase idx_base
    cdef DataType value_type
    with nogil:
        __status__ = cusparseConstBlockedEllGet(<ConstSpMatDescr>sp_mat_descr, &rows, &cols, &ell_block_size, &ell_cols, &ell_col_ind, &ell_value, &ell_idx_type, &idx_base, &value_type)
    check_status(__status__)
    return (rows, cols, ell_block_size, ell_cols, <intptr_t>ell_col_ind, <intptr_t>ell_value, <int>ell_idx_type, <int>idx_base, <int>value_type)


cpdef intptr_t create_dn_mat(int64_t rows, int64_t cols, int64_t ld, intptr_t values, int value_type, int order) except? 0:
    """See `cusparseCreateDnMat`."""
    cdef DnMatDescr dn_mat_descr
    with nogil:
        __status__ = cusparseCreateDnMat(&dn_mat_descr, rows, cols, ld, <void*>values, <DataType>value_type, <_Order>order)
    check_status(__status__)
    return <intptr_t>dn_mat_descr


cpdef intptr_t create_const_dn_mat(int64_t rows, int64_t cols, int64_t ld, intptr_t values, int value_type, int order) except? 0:
    """See `cusparseCreateConstDnMat`."""
    cdef ConstDnMatDescr dn_mat_descr
    with nogil:
        __status__ = cusparseCreateConstDnMat(&dn_mat_descr, rows, cols, ld, <const void*>values, <DataType>value_type, <_Order>order)
    check_status(__status__)
    return <intptr_t>dn_mat_descr


cpdef destroy_dn_mat(intptr_t dn_mat_descr):
    """See `cusparseDestroyDnMat`."""
    with nogil:
        __status__ = cusparseDestroyDnMat(<ConstDnMatDescr>dn_mat_descr)
    check_status(__status__)


cpdef tuple dn_mat_get(intptr_t dn_mat_descr):
    """See `cusparseDnMatGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t ld
    cdef void* values
    cdef DataType type
    cdef _Order order
    with nogil:
        __status__ = cusparseDnMatGet(<DnMatDescr>dn_mat_descr, &rows, &cols, &ld, &values, &type, &order)
    check_status(__status__)
    return (rows, cols, ld, <intptr_t>values, <int>type, <int>order)


cpdef tuple const_dn_mat_get(intptr_t dn_mat_descr):
    """See `cusparseConstDnMatGet`."""
    cdef int64_t rows
    cdef int64_t cols
    cdef int64_t ld
    cdef const void* values
    cdef DataType type
    cdef _Order order
    with nogil:
        __status__ = cusparseConstDnMatGet(<ConstDnMatDescr>dn_mat_descr, &rows, &cols, &ld, &values, &type, &order)
    check_status(__status__)
    return (rows, cols, ld, <intptr_t>values, <int>type, <int>order)


cpdef intptr_t dn_mat_get_values(intptr_t dn_mat_descr) except? -1:
    """See `cusparseDnMatGetValues`."""
    cdef void* values
    with nogil:
        __status__ = cusparseDnMatGetValues(<DnMatDescr>dn_mat_descr, &values)
    check_status(__status__)
    return <intptr_t>values


cpdef intptr_t const_dn_mat_get_values(intptr_t dn_mat_descr) except? -1:
    """See `cusparseConstDnMatGetValues`."""
    cdef const void* values
    with nogil:
        __status__ = cusparseConstDnMatGetValues(<ConstDnMatDescr>dn_mat_descr, &values)
    check_status(__status__)
    return <intptr_t>values


cpdef dn_mat_set_values(intptr_t dn_mat_descr, intptr_t values):
    """See `cusparseDnMatSetValues`."""
    with nogil:
        __status__ = cusparseDnMatSetValues(<DnMatDescr>dn_mat_descr, <void*>values)
    check_status(__status__)


cpdef dn_mat_set_strided_batch(intptr_t dn_mat_descr, int batch_count, int64_t batch_stride):
    """See `cusparseDnMatSetStridedBatch`."""
    with nogil:
        __status__ = cusparseDnMatSetStridedBatch(<DnMatDescr>dn_mat_descr, batch_count, batch_stride)
    check_status(__status__)


cpdef tuple dn_mat_get_strided_batch(intptr_t dn_mat_descr):
    """See `cusparseDnMatGetStridedBatch`."""
    cdef int batch_count
    cdef int64_t batch_stride
    with nogil:
        __status__ = cusparseDnMatGetStridedBatch(<ConstDnMatDescr>dn_mat_descr, &batch_count, &batch_stride)
    check_status(__status__)
    return (batch_count, batch_stride)


cpdef axpby(intptr_t handle, intptr_t alpha, intptr_t vec_x, intptr_t beta, intptr_t vec_y):
    """See `cusparseAxpby`."""
    with nogil:
        __status__ = cusparseAxpby(<Handle>handle, <const void*>alpha, <ConstSpVecDescr>vec_x, <const void*>beta, <DnVecDescr>vec_y)
    check_status(__status__)


cpdef gather(intptr_t handle, intptr_t vec_y, intptr_t vec_x):
    """See `cusparseGather`."""
    with nogil:
        __status__ = cusparseGather(<Handle>handle, <ConstDnVecDescr>vec_y, <SpVecDescr>vec_x)
    check_status(__status__)


cpdef scatter(intptr_t handle, intptr_t vec_x, intptr_t vec_y):
    """See `cusparseScatter`."""
    with nogil:
        __status__ = cusparseScatter(<Handle>handle, <ConstSpVecDescr>vec_x, <DnVecDescr>vec_y)
    check_status(__status__)


cpdef rot(intptr_t handle, intptr_t c_coeff, intptr_t s_coeff, intptr_t vec_x, intptr_t vec_y):
    """See `cusparseRot`."""
    with nogil:
        __status__ = cusparseRot(<Handle>handle, <const void*>c_coeff, <const void*>s_coeff, <SpVecDescr>vec_x, <DnVecDescr>vec_y)
    check_status(__status__)


cpdef size_t sp_vv_buffer_size(intptr_t handle, int op_x, intptr_t vec_x, intptr_t vec_y, intptr_t result, int compute_type) except? 0:
    """See `cusparseSpVV_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpVV_bufferSize(<Handle>handle, <_Operation>op_x, <ConstSpVecDescr>vec_x, <ConstDnVecDescr>vec_y, <const void*>result, <DataType>compute_type, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef sp_vv(intptr_t handle, int op_x, intptr_t vec_x, intptr_t vec_y, intptr_t result, int compute_type, intptr_t external_buffer):
    """See `cusparseSpVV`."""
    with nogil:
        __status__ = cusparseSpVV(<Handle>handle, <_Operation>op_x, <ConstSpVecDescr>vec_x, <ConstDnVecDescr>vec_y, <void*>result, <DataType>compute_type, <void*>external_buffer)
    check_status(__status__)


cpdef size_t sparse_to_dense_buffer_size(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg) except? 0:
    """See `cusparseSparseToDense_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSparseToDense_bufferSize(<Handle>handle, <ConstSpMatDescr>mat_a, <DnMatDescr>mat_b, <_SparseToDenseAlg>alg, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef sparse_to_dense(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg, intptr_t external_buffer):
    """See `cusparseSparseToDense`."""
    with nogil:
        __status__ = cusparseSparseToDense(<Handle>handle, <ConstSpMatDescr>mat_a, <DnMatDescr>mat_b, <_SparseToDenseAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef size_t dense_to_sparse_buffer_size(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg) except? 0:
    """See `cusparseDenseToSparse_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseDenseToSparse_bufferSize(<Handle>handle, <ConstDnMatDescr>mat_a, <SpMatDescr>mat_b, <_DenseToSparseAlg>alg, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef dense_to_sparse_analysis(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg, intptr_t external_buffer):
    """See `cusparseDenseToSparse_analysis`."""
    with nogil:
        __status__ = cusparseDenseToSparse_analysis(<Handle>handle, <ConstDnMatDescr>mat_a, <SpMatDescr>mat_b, <_DenseToSparseAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef dense_to_sparse_convert(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg, intptr_t external_buffer):
    """See `cusparseDenseToSparse_convert`."""
    with nogil:
        __status__ = cusparseDenseToSparse_convert(<Handle>handle, <ConstDnMatDescr>mat_a, <SpMatDescr>mat_b, <_DenseToSparseAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef sp_mv(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, int compute_type, int alg, intptr_t external_buffer):
    """See `cusparseSpMV`."""
    with nogil:
        __status__ = cusparseSpMV(<Handle>handle, <_Operation>op_a, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <const void*>beta, <DnVecDescr>vec_y, <DataType>compute_type, <_SpMVAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef size_t sp_mv_buffer_size(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, int compute_type, int alg) except? 0:
    """See `cusparseSpMV_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpMV_bufferSize(<Handle>handle, <_Operation>op_a, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <const void*>beta, <DnVecDescr>vec_y, <DataType>compute_type, <_SpMVAlg>alg, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef intptr_t sp_sv_create_descr() except? 0:
    """See `cusparseSpSV_createDescr`."""
    cdef SpSVDescr descr
    with nogil:
        __status__ = cusparseSpSV_createDescr(&descr)
    check_status(__status__)
    return <intptr_t>descr


cpdef sp_sv_destroy_descr(intptr_t descr):
    """See `cusparseSpSV_destroyDescr`."""
    with nogil:
        __status__ = cusparseSpSV_destroyDescr(<SpSVDescr>descr)
    check_status(__status__)


cpdef size_t sp_sv_buffer_size(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, int compute_type, int alg, intptr_t spsv_descr) except? 0:
    """See `cusparseSpSV_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpSV_bufferSize(<Handle>handle, <_Operation>op_a, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <DnVecDescr>vec_y, <DataType>compute_type, <_SpSVAlg>alg, <SpSVDescr>spsv_descr, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef sp_sv_analysis(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, int compute_type, int alg, intptr_t spsv_descr, intptr_t external_buffer):
    """See `cusparseSpSV_analysis`."""
    with nogil:
        __status__ = cusparseSpSV_analysis(<Handle>handle, <_Operation>op_a, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <DnVecDescr>vec_y, <DataType>compute_type, <_SpSVAlg>alg, <SpSVDescr>spsv_descr, <void*>external_buffer)
    check_status(__status__)


cpdef sp_sv_solve(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, int compute_type, int alg, intptr_t spsv_descr):
    """See `cusparseSpSV_solve`."""
    with nogil:
        __status__ = cusparseSpSV_solve(<Handle>handle, <_Operation>op_a, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <DnVecDescr>vec_y, <DataType>compute_type, <_SpSVAlg>alg, <SpSVDescr>spsv_descr)
    check_status(__status__)


cpdef intptr_t sp_sm_create_descr() except? 0:
    """See `cusparseSpSM_createDescr`."""
    cdef SpSMDescr descr
    with nogil:
        __status__ = cusparseSpSM_createDescr(&descr)
    check_status(__status__)
    return <intptr_t>descr


cpdef sp_sm_destroy_descr(intptr_t descr):
    """See `cusparseSpSM_destroyDescr`."""
    with nogil:
        __status__ = cusparseSpSM_destroyDescr(<SpSMDescr>descr)
    check_status(__status__)


cpdef size_t sp_sm_buffer_size(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spsm_descr) except? 0:
    """See `cusparseSpSM_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpSM_bufferSize(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnMatDescr>mat_b, <DnMatDescr>mat_c, <DataType>compute_type, <_SpSMAlg>alg, <SpSMDescr>spsm_descr, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef sp_sm_analysis(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spsm_descr, intptr_t external_buffer):
    """See `cusparseSpSM_analysis`."""
    with nogil:
        __status__ = cusparseSpSM_analysis(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnMatDescr>mat_b, <DnMatDescr>mat_c, <DataType>compute_type, <_SpSMAlg>alg, <SpSMDescr>spsm_descr, <void*>external_buffer)
    check_status(__status__)


cpdef sp_sm_solve(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spsm_descr):
    """See `cusparseSpSM_solve`."""
    with nogil:
        __status__ = cusparseSpSM_solve(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnMatDescr>mat_b, <DnMatDescr>mat_c, <DataType>compute_type, <_SpSMAlg>alg, <SpSMDescr>spsm_descr)
    check_status(__status__)


cpdef size_t sp_mm_buffer_size(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg) except? 0:
    """See `cusparseSpMM_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpMM_bufferSize(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnMatDescr>mat_b, <const void*>beta, <DnMatDescr>mat_c, <DataType>compute_type, <_SpMMAlg>alg, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef sp_mm_preprocess(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t external_buffer):
    """See `cusparseSpMM_preprocess`."""
    with nogil:
        __status__ = cusparseSpMM_preprocess(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnMatDescr>mat_b, <const void*>beta, <DnMatDescr>mat_c, <DataType>compute_type, <_SpMMAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef sp_mm(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t external_buffer):
    """See `cusparseSpMM`."""
    with nogil:
        __status__ = cusparseSpMM(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnMatDescr>mat_b, <const void*>beta, <DnMatDescr>mat_c, <DataType>compute_type, <_SpMMAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef intptr_t sp_gemm_create_descr() except? 0:
    """See `cusparseSpGEMM_createDescr`."""
    cdef SpGEMMDescr descr
    with nogil:
        __status__ = cusparseSpGEMM_createDescr(&descr)
    check_status(__status__)
    return <intptr_t>descr


cpdef sp_gemm_destroy_descr(intptr_t descr):
    """See `cusparseSpGEMM_destroyDescr`."""
    with nogil:
        __status__ = cusparseSpGEMM_destroyDescr(<SpGEMMDescr>descr)
    check_status(__status__)


cpdef size_t sp_gemm_work_estimation(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr, intptr_t external_buffer1) except? 0:
    """See `cusparseSpGEMM_workEstimation`."""
    cdef size_t buffer_size1
    with nogil:
        __status__ = cusparseSpGEMM_workEstimation(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstSpMatDescr>mat_b, <const void*>beta, <SpMatDescr>mat_c, <DataType>compute_type, <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr, &buffer_size1, <void*>external_buffer1)
    check_status(__status__)
    return buffer_size1


cpdef int64_t sp_gemm_get_num_products(intptr_t spgemm_descr) except? -1:
    """See `cusparseSpGEMM_getNumProducts`."""
    cdef int64_t num_prods
    with nogil:
        __status__ = cusparseSpGEMM_getNumProducts(<SpGEMMDescr>spgemm_descr, &num_prods)
    check_status(__status__)
    return num_prods


cpdef sp_gemm_compute(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr, intptr_t buffer_size2, intptr_t external_buffer2):
    """See `cusparseSpGEMM_compute`."""
    with nogil:
        __status__ = cusparseSpGEMM_compute(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstSpMatDescr>mat_b, <const void*>beta, <SpMatDescr>mat_c, <DataType>compute_type, <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr, <size_t*>buffer_size2, <void*>external_buffer2)
    check_status(__status__)


cpdef sp_gemm_copy(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr):
    """See `cusparseSpGEMM_copy`."""
    with nogil:
        __status__ = cusparseSpGEMM_copy(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstSpMatDescr>mat_b, <const void*>beta, <SpMatDescr>mat_c, <DataType>compute_type, <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr)
    check_status(__status__)


cpdef size_t sp_gemm_reuse_work_estimation(intptr_t handle, int op_a, int op_b, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int alg, intptr_t spgemm_descr, intptr_t external_buffer1) except? 0:
    """See `cusparseSpGEMMreuse_workEstimation`."""
    cdef size_t buffer_size1
    with nogil:
        __status__ = cusparseSpGEMMreuse_workEstimation(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <ConstSpMatDescr>mat_a, <ConstSpMatDescr>mat_b, <SpMatDescr>mat_c, <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr, &buffer_size1, <void*>external_buffer1)
    check_status(__status__)
    return buffer_size1


cpdef tuple sp_gemm_reuse_nnz(intptr_t handle, int op_a, int op_b, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int alg, intptr_t spgemm_descr, intptr_t external_buffer2, intptr_t external_buffer3, intptr_t external_buffer4):
    """See `cusparseSpGEMMreuse_nnz`."""
    cdef size_t buffer_size2
    cdef size_t buffer_size3
    cdef size_t buffer_size4
    with nogil:
        __status__ = cusparseSpGEMMreuse_nnz(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <ConstSpMatDescr>mat_a, <ConstSpMatDescr>mat_b, <SpMatDescr>mat_c, <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr, &buffer_size2, <void*>external_buffer2, &buffer_size3, <void*>external_buffer3, &buffer_size4, <void*>external_buffer4)
    check_status(__status__)
    return (buffer_size2, buffer_size3, buffer_size4)


cpdef size_t sp_gemm_reuse_copy(intptr_t handle, int op_a, int op_b, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int alg, intptr_t spgemm_descr, intptr_t external_buffer5) except? 0:
    """See `cusparseSpGEMMreuse_copy`."""
    cdef size_t buffer_size5
    with nogil:
        __status__ = cusparseSpGEMMreuse_copy(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <ConstSpMatDescr>mat_a, <ConstSpMatDescr>mat_b, <SpMatDescr>mat_c, <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr, &buffer_size5, <void*>external_buffer5)
    check_status(__status__)
    return buffer_size5


cpdef sp_gemm_reuse_compute(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr):
    """See `cusparseSpGEMMreuse_compute`."""
    with nogil:
        __status__ = cusparseSpGEMMreuse_compute(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstSpMatDescr>mat_b, <const void*>beta, <SpMatDescr>mat_c, <DataType>compute_type, <_SpGEMMAlg>alg, <SpGEMMDescr>spgemm_descr)
    check_status(__status__)


cpdef sddmm_buffer_size(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t buffer_size):
    """See `cusparseSDDMM_bufferSize`."""
    with nogil:
        __status__ = cusparseSDDMM_bufferSize(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstDnMatDescr>mat_a, <ConstDnMatDescr>mat_b, <const void*>beta, <SpMatDescr>mat_c, <DataType>compute_type, <_SDDMMAlg>alg, <size_t*>buffer_size)
    check_status(__status__)


cpdef sddmm_preprocess(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t external_buffer):
    """See `cusparseSDDMM_preprocess`."""
    with nogil:
        __status__ = cusparseSDDMM_preprocess(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstDnMatDescr>mat_a, <ConstDnMatDescr>mat_b, <const void*>beta, <SpMatDescr>mat_c, <DataType>compute_type, <_SDDMMAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef sddmm(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t external_buffer):
    """See `cusparseSDDMM`."""
    with nogil:
        __status__ = cusparseSDDMM(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <ConstDnMatDescr>mat_a, <ConstDnMatDescr>mat_b, <const void*>beta, <SpMatDescr>mat_c, <DataType>compute_type, <_SDDMMAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef tuple sp_mm_op_create_plan(intptr_t handle, int op_a, int op_b, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t add_operation_ltoir_buffer, size_t add_operation_buffer_size, intptr_t mul_operation_ltoir_buffer, size_t mul_operation_buffer_size, intptr_t epilogue_ltoir_buffer, size_t epilogue_buffer_size):
    """See `cusparseSpMMOp_createPlan`."""
    cdef SpMMOpPlan plan
    cdef size_t sp_mm_workspace_size
    with nogil:
        __status__ = cusparseSpMMOp_createPlan(<Handle>handle, &plan, <_Operation>op_a, <_Operation>op_b, <ConstSpMatDescr>mat_a, <ConstDnMatDescr>mat_b, <DnMatDescr>mat_c, <DataType>compute_type, <_SpMMOpAlg>alg, <const void*>add_operation_ltoir_buffer, add_operation_buffer_size, <const void*>mul_operation_ltoir_buffer, mul_operation_buffer_size, <const void*>epilogue_ltoir_buffer, epilogue_buffer_size, &sp_mm_workspace_size)
    check_status(__status__)
    return (<intptr_t>plan, sp_mm_workspace_size)


cpdef sp_mm_op(intptr_t plan, intptr_t external_buffer):
    """See `cusparseSpMMOp`."""
    with nogil:
        __status__ = cusparseSpMMOp(<SpMMOpPlan>plan, <void*>external_buffer)
    check_status(__status__)


cpdef sp_mm_op_destroy_plan(intptr_t plan):
    """See `cusparseSpMMOp_destroyPlan`."""
    with nogil:
        __status__ = cusparseSpMMOp_destroyPlan(<SpMMOpPlan>plan)
    check_status(__status__)


cpdef bsr_set_strided_batch(intptr_t sp_mat_descr, int batch_count, int64_t offsets_batch_stride, int64_t columns_batch_stride, int64_t values_batch_stride):
    """See `cusparseBsrSetStridedBatch`."""
    with nogil:
        __status__ = cusparseBsrSetStridedBatch(<SpMatDescr>sp_mat_descr, batch_count, offsets_batch_stride, columns_batch_stride, values_batch_stride)
    check_status(__status__)


cpdef intptr_t create_bsr(int64_t brows, int64_t bcols, int64_t bnnz, int64_t row_block_size, int64_t col_block_size, intptr_t bsr_row_offsets, intptr_t bsr_col_ind, intptr_t bsr_values, int bsr_row_offsets_type, int bsr_col_ind_type, int idx_base, int value_type, int order) except? 0:
    """See `cusparseCreateBsr`."""
    cdef SpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateBsr(&sp_mat_descr, brows, bcols, bnnz, row_block_size, col_block_size, <void*>bsr_row_offsets, <void*>bsr_col_ind, <void*>bsr_values, <_IndexType>bsr_row_offsets_type, <_IndexType>bsr_col_ind_type, <_IndexBase>idx_base, <DataType>value_type, <_Order>order)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef intptr_t create_const_bsr(int64_t brows, int64_t bcols, int64_t bnnz, int64_t row_block_dim, int64_t col_block_dim, intptr_t bsr_row_offsets, intptr_t bsr_col_ind, intptr_t bsr_values, int bsr_row_offsets_type, int bsr_col_ind_type, int idx_base, int value_type, int order) except? 0:
    """See `cusparseCreateConstBsr`."""
    cdef ConstSpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateConstBsr(&sp_mat_descr, brows, bcols, bnnz, row_block_dim, col_block_dim, <const void*>bsr_row_offsets, <const void*>bsr_col_ind, <const void*>bsr_values, <_IndexType>bsr_row_offsets_type, <_IndexType>bsr_col_ind_type, <_IndexBase>idx_base, <DataType>value_type, <_Order>order)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef intptr_t create_sliced_ell(int64_t rows, int64_t cols, int64_t nnz, int64_t sell_values_size, int64_t slice_size, intptr_t sell_slice_offsets, intptr_t sell_col_ind, intptr_t sell_values, int sell_slice_offsets_type, int sell_col_ind_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateSlicedEll`."""
    cdef SpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateSlicedEll(&sp_mat_descr, rows, cols, nnz, sell_values_size, slice_size, <void*>sell_slice_offsets, <void*>sell_col_ind, <void*>sell_values, <_IndexType>sell_slice_offsets_type, <_IndexType>sell_col_ind_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef intptr_t create_const_sliced_ell(int64_t rows, int64_t cols, int64_t nnz, int64_t sell_values_size, int64_t slice_size, intptr_t sell_slice_offsets, intptr_t sell_col_ind, intptr_t sell_values, int sell_slice_offsets_type, int sell_col_ind_type, int idx_base, int value_type) except? 0:
    """See `cusparseCreateConstSlicedEll`."""
    cdef ConstSpMatDescr sp_mat_descr
    with nogil:
        __status__ = cusparseCreateConstSlicedEll(&sp_mat_descr, rows, cols, nnz, sell_values_size, slice_size, <const void*>sell_slice_offsets, <const void*>sell_col_ind, <const void*>sell_values, <_IndexType>sell_slice_offsets_type, <_IndexType>sell_col_ind_type, <_IndexBase>idx_base, <DataType>value_type)
    check_status(__status__)
    return <intptr_t>sp_mat_descr


cpdef sp_sv_update_matrix(intptr_t handle, intptr_t spsv_descr, intptr_t new_values, int update_part):
    """See `cusparseSpSV_updateMatrix`."""
    with nogil:
        __status__ = cusparseSpSV_updateMatrix(<Handle>handle, <SpSVDescr>spsv_descr, <void*>new_values, <_SpSVUpdate>update_part)
    check_status(__status__)


cpdef sp_mv_preprocess(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, int compute_type, int alg, intptr_t external_buffer):
    """See `cusparseSpMV_preprocess`."""
    with nogil:
        __status__ = cusparseSpMV_preprocess(<Handle>handle, <_Operation>op_a, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <const void*>beta, <DnVecDescr>vec_y, <DataType>compute_type, <_SpMVAlg>alg, <void*>external_buffer)
    check_status(__status__)


cpdef sp_sm_update_matrix(intptr_t handle, intptr_t spsm_descr, intptr_t new_values, int update_part):
    """See `cusparseSpSM_updateMatrix`."""
    with nogil:
        __status__ = cusparseSpSM_updateMatrix(<Handle>handle, <SpSMDescr>spsm_descr, <void*>new_values, <_SpSMUpdate>update_part)
    check_status(__status__)


cpdef intptr_t sp_mv_op_create_descr(intptr_t handle, int op_a, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, intptr_t vec_z, int compute_type, int alg, intptr_t buffer) except? 0:
    """See `cusparseSpMVOp_createDescr`."""
    cdef SpMVOpDescr desc
    with nogil:
        __status__ = cusparseSpMVOp_createDescr(<Handle>handle, &desc, <_Operation>op_a, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <DnVecDescr>vec_y, <DnVecDescr>vec_z, <DataType>compute_type, <_SpMVOpAlg>alg, <void*>buffer)
    check_status(__status__)
    return <intptr_t>desc


cpdef sp_mv_op_destroy_descr(intptr_t desc):
    """See `cusparseSpMVOp_destroyDescr`."""
    with nogil:
        __status__ = cusparseSpMVOp_destroyDescr(<SpMVOpDescr>desc)
    check_status(__status__)


cpdef intptr_t sp_mv_op_create_plan(intptr_t handle, intptr_t desc, intptr_t code, size_t code_size) except? 0:
    """See `cusparseSpMVOp_createPlan`."""
    cdef SpMVOpPlan plan
    with nogil:
        __status__ = cusparseSpMVOp_createPlan(<Handle>handle, <SpMVOpDescr>desc, &plan, <const void*>code, code_size)
    check_status(__status__)
    return <intptr_t>plan


cpdef sp_mv_op_destroy_plan(intptr_t plan):
    """See `cusparseSpMVOp_destroyPlan`."""
    with nogil:
        __status__ = cusparseSpMVOp_destroyPlan(<SpMVOpPlan>plan)
    check_status(__status__)


cpdef sp_mv_op_set_global_user_data(intptr_t handle, intptr_t plan, intptr_t global_data_name, intptr_t input_data, size_t data_size):
    """See `cusparseSpMVOp_setGlobalUserData`."""
    with nogil:
        __status__ = cusparseSpMVOp_setGlobalUserData(<Handle>handle, <SpMVOpPlan>plan, <const char*>global_data_name, <void*>input_data, data_size)
    check_status(__status__)


cpdef sp_mv_op(intptr_t handle, intptr_t plan, intptr_t alpha, intptr_t beta, intptr_t vec_x, intptr_t vec_y, intptr_t vec_z):
    """See `cusparseSpMVOp`."""
    with nogil:
        __status__ = cusparseSpMVOp(<Handle>handle, <SpMVOpPlan>plan, <const void*>alpha, <const void*>beta, <ConstDnVecDescr>vec_x, <ConstDnVecDescr>vec_y, <DnVecDescr>vec_z)
    check_status(__status__)


cpdef size_t sp_mv_op_buffer_size(intptr_t handle, int op_a, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, intptr_t vec_z, int compute_type, int alg) except? 0:
    """See `cusparseSpMVOp_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpMVOp_bufferSize(<Handle>handle, <_Operation>op_a, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <DnVecDescr>vec_y, <DnVecDescr>vec_z, <DataType>compute_type, <_SpMVOpAlg>alg, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef intptr_t sp_mv_create_descr() except? 0:
    """See `cusparseSpMV_createDescr`."""
    cdef SpMVDescr descr
    with nogil:
        __status__ = cusparseSpMV_createDescr(&descr)
    check_status(__status__)
    return <intptr_t>descr


cpdef sp_mv_destroy_descr(intptr_t descr):
    """See `cusparseSpMV_destroyDescr`."""
    with nogil:
        __status__ = cusparseSpMV_destroyDescr(<SpMVDescr>descr)
    check_status(__status__)


######################### Python specific utility #########################

cdef dict api_param_sizes = {
    CUSPARSE_PARAM_OP: _numpy.int32,
    CUSPARSE_PARAM_ALG: _numpy.int32,
    CUSPARSE_PARAM_BUFFER: _numpy.intp,
}

cpdef get_api_param_dtype(int attr):
    """Get the Python data type of the corresponding :class:`ApiParam` attribute.

    Args:
        attr (:class:`ApiParam`): The attribute to query.

    Returns:
        The data type of the queried attribute.

    .. note:: This API has no C counterpart and is a convenient helper for
        allocating memory for :func:`sp_mv_descr_get_param`, :func:`sp_mv_descr_set_param`.
    """
    return api_param_sizes[attr]

###########################################################################

cpdef sp_mv_descr_set_param(intptr_t descr, int param, intptr_t data, size_t data_size):
    """See `cusparseSpMVDescrSetParam`."""
    with nogil:
        __status__ = cusparseSpMVDescrSetParam(<SpMVDescr>descr, <_ApiParam>param, <void*>data, data_size)
    check_status(__status__)


cpdef sp_mv_descr_get_param(intptr_t descr, int param, intptr_t data, size_t data_size):
    """See `cusparseSpMVDescrGetParam`."""
    with nogil:
        __status__ = cusparseSpMVDescrGetParam(<SpMVDescr>descr, <_ApiParam>param, <void*>data, data_size)
    check_status(__status__)


cpdef sp_mv_generic(intptr_t handle, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, intptr_t vec_z, int compute_type, intptr_t descr):
    """See `cusparseSpMVGeneric`."""
    with nogil:
        __status__ = cusparseSpMVGeneric(<Handle>handle, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <const void*>beta, <ConstDnVecDescr>vec_y, <DnVecDescr>vec_z, <DataType>compute_type, <SpMVDescr>descr)
    check_status(__status__)


cpdef size_t sp_mv_generic_buffer_size(intptr_t handle, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, intptr_t vec_z, int compute_type, intptr_t descr) except? 0:
    """See `cusparseSpMVGeneric_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpMVGeneric_bufferSize(<Handle>handle, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <const void*>beta, <ConstDnVecDescr>vec_y, <DnVecDescr>vec_z, <DataType>compute_type, <SpMVDescr>descr, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef sp_mv_generic_preprocess(intptr_t handle, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, intptr_t vec_z, int compute_type, intptr_t descr):
    """See `cusparseSpMVGeneric_preprocess`."""
    with nogil:
        __status__ = cusparseSpMVGeneric_preprocess(<Handle>handle, <const void*>alpha, <ConstSpMatDescr>mat_a, <ConstDnVecDescr>vec_x, <const void*>beta, <ConstDnVecDescr>vec_y, <DnVecDescr>vec_z, <DataType>compute_type, <SpMVDescr>descr)
    check_status(__status__)


cpdef sp_mat_get_sizes(intptr_t sp_mat_descr, intptr_t sizes):
    """See `cusparseSpMatGetSizes`."""
    with nogil:
        __status__ = cusparseSpMatGetSizes(<ConstSpMatDescr>sp_mat_descr, <cusparseSpMatSizes_t*>sizes)
    check_status(__status__)


cpdef sp_mat_set_pointers(intptr_t sp_mat_descr, intptr_t pointers):
    """See `cusparseSpMatSetPointers`."""
    with nogil:
        __status__ = cusparseSpMatSetPointers(<SpMatDescr>sp_mat_descr, <const cusparseSpMatPointers_t*>pointers)
    check_status(__status__)


cpdef sp_mat_get_pointers(intptr_t sp_mat_descr, intptr_t pointers):
    """See `cusparseSpMatGetPointers`."""
    with nogil:
        __status__ = cusparseSpMatGetPointers(<SpMatDescr>sp_mat_descr, <cusparseSpMatPointers_t*>pointers)
    check_status(__status__)


cpdef intptr_t sp_mat_convert_descr_create() except? 0:
    """See `cusparseSpMatConvertDescrCreate`."""
    cdef SpMatConvertDescr descr
    with nogil:
        __status__ = cusparseSpMatConvertDescrCreate(&descr)
    check_status(__status__)
    return <intptr_t>descr


cpdef sp_mat_convert_descr_destroy(intptr_t descr):
    """See `cusparseSpMatConvertDescrDestroy`."""
    with nogil:
        __status__ = cusparseSpMatConvertDescrDestroy(<SpMatConvertDescr>descr)
    check_status(__status__)


cpdef size_t sp_mat_convert_buffer_size(intptr_t handle, int op_a, intptr_t source_descr, intptr_t target_descr, int copy_values, int alg, intptr_t convert_descr) except? 0:
    """See `cusparseSpMatConvert_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpMatConvert_bufferSize(<Handle>handle, <_Operation>op_a, <ConstSpMatDescr>source_descr, <SpMatDescr>target_descr, <_Action>copy_values, <_SpMatConvertAlg>alg, <SpMatConvertDescr>convert_descr, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef sp_mat_convert_analysis(intptr_t handle, int op_a, intptr_t source_descr, intptr_t target_descr, int copy_values, int alg, intptr_t convert_descr, intptr_t external_buffer):
    """See `cusparseSpMatConvert_analysis`."""
    with nogil:
        __status__ = cusparseSpMatConvert_analysis(<Handle>handle, <_Operation>op_a, <ConstSpMatDescr>source_descr, <SpMatDescr>target_descr, <_Action>copy_values, <_SpMatConvertAlg>alg, <SpMatConvertDescr>convert_descr, <void*>external_buffer)
    check_status(__status__)


cpdef sp_mat_convert(intptr_t handle, int op_a, intptr_t source_descr, intptr_t target_descr, int copy_values, int alg, intptr_t convert_descr, intptr_t external_buffer):
    """See `cusparseSpMatConvert`."""
    with nogil:
        __status__ = cusparseSpMatConvert(<Handle>handle, <_Operation>op_a, <ConstSpMatDescr>source_descr, <SpMatDescr>target_descr, <_Action>copy_values, <_SpMatConvertAlg>alg, <SpMatConvertDescr>convert_descr, <void*>external_buffer)
    check_status(__status__)


cpdef intptr_t sp_geam_create_descr() except? 0:
    """See `cusparseSpGEAM_createDescr`."""
    cdef SpGEAMDescr descr
    with nogil:
        __status__ = cusparseSpGEAM_createDescr(&descr)
    check_status(__status__)
    return <intptr_t>descr


cpdef sp_geam_destroy_descr(intptr_t descr):
    """See `cusparseSpGEAM_destroyDescr`."""
    with nogil:
        __status__ = cusparseSpGEAM_destroyDescr(<SpGEAMDescr>descr)
    check_status(__status__)


cpdef size_t sp_geam_buffer_size(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t beta, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spgeam_descr) except? 0:
    """See `cusparseSpGEAM_bufferSize`."""
    cdef size_t buffer_size
    with nogil:
        __status__ = cusparseSpGEAM_bufferSize(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <SpMatDescr>mat_a, <const void*>beta, <SpMatDescr>mat_b, <SpMatDescr>mat_c, <DataType>compute_type, <_SpGEAMAlg>alg, <SpGEAMDescr>spgeam_descr, &buffer_size)
    check_status(__status__)
    return buffer_size


cpdef sp_geam_nnz(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t beta, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spgeam_descr, intptr_t external_buffer):
    """See `cusparseSpGEAM_nnz`."""
    with nogil:
        __status__ = cusparseSpGEAM_nnz(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <SpMatDescr>mat_a, <const void*>beta, <SpMatDescr>mat_b, <SpMatDescr>mat_c, <DataType>compute_type, <_SpGEAMAlg>alg, <SpGEAMDescr>spgeam_descr, <void*>external_buffer)
    check_status(__status__)


cpdef sp_geam(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t beta, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spgeam_descr, intptr_t external_buffer):
    """See `cusparseSpGEAM`."""
    with nogil:
        __status__ = cusparseSpGEAM(<Handle>handle, <_Operation>op_a, <_Operation>op_b, <const void*>alpha, <SpMatDescr>mat_a, <const void*>beta, <SpMatDescr>mat_b, <SpMatDescr>mat_c, <DataType>compute_type, <_SpGEAMAlg>alg, <SpGEAMDescr>spgeam_descr, <void*>external_buffer)
    check_status(__status__)
del _cyb_IntEnum
