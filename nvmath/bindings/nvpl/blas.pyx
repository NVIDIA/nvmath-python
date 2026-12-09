# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 25.5 to 26.5. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int32_t,
    int64_t,
    intptr_t,
)

from enum import IntEnum as _cyb_IntEnum


# <<<< END OF PREAMBLE CONTENT >>>>

cimport cython  # NOQA

from .._internal.utils cimport get_resource_ptr, nullable_unique_ptr


###############################################################################
# Enum
###############################################################################

class Order(_cyb_IntEnum):
    """
    See `CBLAS_ORDER`.
    """
    RowMajor = CblasRowMajor
    ColMajor = CblasColMajor

class Transpose(_cyb_IntEnum):
    """
    See `CBLAS_TRANSPOSE`.
    """
    NoTrans = CblasNoTrans
    Trans = CblasTrans
    ConjTrans = CblasConjTrans

class UPLO(_cyb_IntEnum):
    """
    See `CBLAS_UPLO`.
    """
    Upper = CblasUpper
    Lower = CblasLower

class Diag(_cyb_IntEnum):
    """
    See `CBLAS_DIAG`.
    """
    NonUnit = CblasNonUnit
    Unit = CblasUnit

class Side(_cyb_IntEnum):
    """
    See `CBLAS_SIDE`.
    """
    Left = CblasLeft
    Right = CblasRight

# Backward-compatible aliases for the pre-PEP8 class names (an earlier cybind
# bug converted SCREAMING_CASE type names like CBLAS_ORDER into ORDER instead
# of Order; new code should use the PEP8 names below).
ORDER = Order
TRANSPOSE = Transpose
DIAG = Diag
SIDE = Side


###############################################################################
# Types
###############################################################################


###############################################################################
# Error handling
###############################################################################


###############################################################################
# Convenience wrappers/adapters
###############################################################################


###############################################################################
# Wrapper functions
###############################################################################

cpdef int mkl_set_num_threads_local(int nth) except? -1:
    """See `MKL_mkl_set_num_threads_local`."""
    cdef int ret
    with nogil:
        ret = MKL_mkl_set_num_threads_local(nth)
    return ret


cpdef void mkl_set_num_threads(int nth) except*:
    """See `MKL_mkl_set_num_threads`."""
    with nogil:
        MKL_mkl_set_num_threads(nth)


cpdef void openblas_set_num_threads(int num_threads) except*:
    """See `openblas_openblas_set_num_threads`."""
    with nogil:
        openblas_openblas_set_num_threads(num_threads)


cpdef int openblas_set_num_threads_local(int num_threads) except? -1:
    """See `openblas_openblas_set_num_threads_local`."""
    cdef int ret
    with nogil:
        ret = openblas_openblas_set_num_threads_local(num_threads)
    return ret


cpdef int get_version() except? -1:
    """See `nvpl_blas_get_version`."""
    cdef int ret
    with nogil:
        ret = nvpl_blas_get_version()
    return ret


cpdef int get_max_threads() except? -1:
    """See `nvpl_blas_get_max_threads`."""
    cdef int ret
    with nogil:
        ret = nvpl_blas_get_max_threads()
    return ret


cpdef void set_num_threads(int nthr) except*:
    """See `nvpl_blas_set_num_threads`."""
    with nogil:
        nvpl_blas_set_num_threads(nthr)


cpdef int set_num_threads_local(int nthr_local) except? -1:
    """See `nvpl_blas_set_num_threads_local`."""
    cdef int ret
    with nogil:
        ret = nvpl_blas_set_num_threads_local(nthr_local)
    return ret


cpdef void sgemm(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_sgemm`."""
    with nogil:
        cblas_sgemm(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>m, <const nvpl_int_t>n, <const nvpl_int_t>k, <const float>alpha, <const float*>a, <const nvpl_int_t>lda, <const float*>b, <const nvpl_int_t>ldb, <const float>beta, <float*>c, <const nvpl_int_t>ldc)


cpdef void ssymm(int order, int side, int uplo, int32_t m, int32_t n, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_ssymm`."""
    with nogil:
        cblas_ssymm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int_t>m, <const nvpl_int_t>n, <const float>alpha, <const float*>a, <const nvpl_int_t>lda, <const float*>b, <const nvpl_int_t>ldb, <const float>beta, <float*>c, <const nvpl_int_t>ldc)


cpdef void ssyrk(int order, int uplo, int trans, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, float beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_ssyrk`."""
    with nogil:
        cblas_ssyrk(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const float>alpha, <const float*>a, <const nvpl_int_t>lda, <const float>beta, <float*>c, <const nvpl_int_t>ldc)


cpdef void ssyr2k(int order, int uplo, int trans, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_ssyr2k`."""
    with nogil:
        cblas_ssyr2k(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const float>alpha, <const float*>a, <const nvpl_int_t>lda, <const float*>b, <const nvpl_int_t>ldb, <const float>beta, <float*>c, <const nvpl_int_t>ldc)


cpdef void strmm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*:
    """See `cblas_strmm`."""
    with nogil:
        cblas_strmm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int_t>m, <const nvpl_int_t>n, <const float>alpha, <const float*>a, <const nvpl_int_t>lda, <float*>b, <const nvpl_int_t>ldb)


cpdef void strsm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*:
    """See `cblas_strsm`."""
    with nogil:
        cblas_strsm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int_t>m, <const nvpl_int_t>n, <const float>alpha, <const float*>a, <const nvpl_int_t>lda, <float*>b, <const nvpl_int_t>ldb)


cpdef void dgemm(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_dgemm`."""
    with nogil:
        cblas_dgemm(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>m, <const nvpl_int_t>n, <const nvpl_int_t>k, <const double>alpha, <const double*>a, <const nvpl_int_t>lda, <const double*>b, <const nvpl_int_t>ldb, <const double>beta, <double*>c, <const nvpl_int_t>ldc)


cpdef void dsymm(int order, int side, int uplo, int32_t m, int32_t n, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_dsymm`."""
    with nogil:
        cblas_dsymm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int_t>m, <const nvpl_int_t>n, <const double>alpha, <const double*>a, <const nvpl_int_t>lda, <const double*>b, <const nvpl_int_t>ldb, <const double>beta, <double*>c, <const nvpl_int_t>ldc)


cpdef void dsyrk(int order, int uplo, int trans, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, double beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_dsyrk`."""
    with nogil:
        cblas_dsyrk(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const double>alpha, <const double*>a, <const nvpl_int_t>lda, <const double>beta, <double*>c, <const nvpl_int_t>ldc)


cpdef void dsyr2k(int order, int uplo, int trans, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_dsyr2k`."""
    with nogil:
        cblas_dsyr2k(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const double>alpha, <const double*>a, <const nvpl_int_t>lda, <const double*>b, <const nvpl_int_t>ldb, <const double>beta, <double*>c, <const nvpl_int_t>ldc)


cpdef void dtrmm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*:
    """See `cblas_dtrmm`."""
    with nogil:
        cblas_dtrmm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int_t>m, <const nvpl_int_t>n, <const double>alpha, <const double*>a, <const nvpl_int_t>lda, <double*>b, <const nvpl_int_t>ldb)


cpdef void dtrsm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*:
    """See `cblas_dtrsm`."""
    with nogil:
        cblas_dtrsm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int_t>m, <const nvpl_int_t>n, <const double>alpha, <const double*>a, <const nvpl_int_t>lda, <double*>b, <const nvpl_int_t>ldb)


cpdef void cgemm(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_cgemm`."""
    with nogil:
        cblas_cgemm(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>m, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void csymm(int order, int side, int uplo, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_csymm`."""
    with nogil:
        cblas_csymm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int_t>m, <const nvpl_int_t>n, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void csyrk(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_csyrk`."""
    with nogil:
        cblas_csyrk(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void csyr2k(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_csyr2k`."""
    with nogil:
        cblas_csyr2k(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void ctrmm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*:
    """See `cblas_ctrmm`."""
    with nogil:
        cblas_ctrmm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int_t>m, <const nvpl_int_t>n, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <void*>b, <const nvpl_int_t>ldb)


cpdef void ctrsm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*:
    """See `cblas_ctrsm`."""
    with nogil:
        cblas_ctrsm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int_t>m, <const nvpl_int_t>n, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <void*>b, <const nvpl_int_t>ldb)


cpdef void zgemm(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_zgemm`."""
    with nogil:
        cblas_zgemm(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>m, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void zsymm(int order, int side, int uplo, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_zsymm`."""
    with nogil:
        cblas_zsymm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int_t>m, <const nvpl_int_t>n, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void zsyrk(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_zsyrk`."""
    with nogil:
        cblas_zsyrk(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void zsyr2k(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_zsyr2k`."""
    with nogil:
        cblas_zsyr2k(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void ztrmm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*:
    """See `cblas_ztrmm`."""
    with nogil:
        cblas_ztrmm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int_t>m, <const nvpl_int_t>n, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <void*>b, <const nvpl_int_t>ldb)


cpdef void ztrsm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*:
    """See `cblas_ztrsm`."""
    with nogil:
        cblas_ztrsm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int_t>m, <const nvpl_int_t>n, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <void*>b, <const nvpl_int_t>ldb)


cpdef void chemm(int order, int side, int uplo, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_chemm`."""
    with nogil:
        cblas_chemm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int_t>m, <const nvpl_int_t>n, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void cherk(int order, int uplo, int trans, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, float beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_cherk`."""
    with nogil:
        cblas_cherk(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const float>alpha, <const void*>a, <const nvpl_int_t>lda, <const float>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void cher2k(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_cher2k`."""
    with nogil:
        cblas_cher2k(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const float>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void zhemm(int order, int side, int uplo, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_zhemm`."""
    with nogil:
        cblas_zhemm(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int_t>m, <const nvpl_int_t>n, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void zherk(int order, int uplo, int trans, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, double beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_zherk`."""
    with nogil:
        cblas_zherk(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const double>alpha, <const void*>a, <const nvpl_int_t>lda, <const double>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void zher2k(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_zher2k`."""
    with nogil:
        cblas_zher2k(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const double>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void sgemm_batch(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int32_t group_count, intptr_t group_size) except*:
    """See `cblas_sgemm_batch`."""
    with nogil:
        cblas_sgemm_batch(<_Order>order, <_Transpose*>trans_a_array, <_Transpose*>trans_b_array, <nvpl_int_t*>m_array, <nvpl_int_t*>n_array, <nvpl_int_t*>k_array, <const float*>alpha_array, <const float**>a_array, <nvpl_int_t*>lda_array, <const float**>b_array, <nvpl_int_t*>ldb_array, <const float*>beta_array, <float**>c_array, <nvpl_int_t*>ldc_array, <nvpl_int_t>group_count, <nvpl_int_t*>group_size)


cpdef void dgemm_batch(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int32_t group_count, intptr_t group_size) except*:
    """See `cblas_dgemm_batch`."""
    with nogil:
        cblas_dgemm_batch(<_Order>order, <_Transpose*>trans_a_array, <_Transpose*>trans_b_array, <nvpl_int_t*>m_array, <nvpl_int_t*>n_array, <nvpl_int_t*>k_array, <const double*>alpha_array, <const double**>a_array, <nvpl_int_t*>lda_array, <const double**>b_array, <nvpl_int_t*>ldb_array, <const double*>beta_array, <double**>c_array, <nvpl_int_t*>ldc_array, <nvpl_int_t>group_count, <nvpl_int_t*>group_size)


cpdef void cgemm_batch(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int32_t group_count, intptr_t group_size) except*:
    """See `cblas_cgemm_batch`."""
    with nogil:
        cblas_cgemm_batch(<_Order>order, <_Transpose*>trans_a_array, <_Transpose*>trans_b_array, <nvpl_int_t*>m_array, <nvpl_int_t*>n_array, <nvpl_int_t*>k_array, <const void*>alpha_array, <const void**>a_array, <nvpl_int_t*>lda_array, <const void**>b_array, <nvpl_int_t*>ldb_array, <const void*>beta_array, <void**>c_array, <nvpl_int_t*>ldc_array, <nvpl_int_t>group_count, <nvpl_int_t*>group_size)


cpdef void zgemm_batch(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int32_t group_count, intptr_t group_size) except*:
    """See `cblas_zgemm_batch`."""
    with nogil:
        cblas_zgemm_batch(<_Order>order, <_Transpose*>trans_a_array, <_Transpose*>trans_b_array, <nvpl_int_t*>m_array, <nvpl_int_t*>n_array, <nvpl_int_t*>k_array, <const void*>alpha_array, <const void**>a_array, <nvpl_int_t*>lda_array, <const void**>b_array, <nvpl_int_t*>ldb_array, <const void*>beta_array, <void**>c_array, <nvpl_int_t*>ldc_array, <nvpl_int_t>group_count, <nvpl_int_t*>group_size)


cpdef void sgemm_batch_strided(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, int32_t stridea, intptr_t b, int32_t ldb, int32_t strideb, float beta, intptr_t c, int32_t ldc, int32_t stridec, int32_t batch_size) except*:
    """See `cblas_sgemm_batch_strided`."""
    with nogil:
        cblas_sgemm_batch_strided(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>m, <const nvpl_int_t>n, <const nvpl_int_t>k, <const float>alpha, <const float*>a, <const nvpl_int_t>lda, <const nvpl_int_t>stridea, <const float*>b, <const nvpl_int_t>ldb, <const nvpl_int_t>strideb, <const float>beta, <float*>c, <const nvpl_int_t>ldc, <const nvpl_int_t>stridec, <const nvpl_int_t>batch_size)


cpdef void dgemm_batch_strided(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, int32_t stridea, intptr_t b, int32_t ldb, int32_t strideb, double beta, intptr_t c, int32_t ldc, int32_t stridec, int32_t batch_size) except*:
    """See `cblas_dgemm_batch_strided`."""
    with nogil:
        cblas_dgemm_batch_strided(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>m, <const nvpl_int_t>n, <const nvpl_int_t>k, <const double>alpha, <const double*>a, <const nvpl_int_t>lda, <const nvpl_int_t>stridea, <const double*>b, <const nvpl_int_t>ldb, <const nvpl_int_t>strideb, <const double>beta, <double*>c, <const nvpl_int_t>ldc, <const nvpl_int_t>stridec, <const nvpl_int_t>batch_size)


cpdef void cgemm_batch_strided(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, int32_t stridea, intptr_t b, int32_t ldb, int32_t strideb, intptr_t beta, intptr_t c, int32_t ldc, int32_t stridec, int32_t batch_size) except*:
    """See `cblas_cgemm_batch_strided`."""
    with nogil:
        cblas_cgemm_batch_strided(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>m, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const nvpl_int_t>stridea, <const void*>b, <const nvpl_int_t>ldb, <const nvpl_int_t>strideb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc, <const nvpl_int_t>stridec, <const nvpl_int_t>batch_size)


cpdef void zgemm_batch_strided(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, int32_t stridea, intptr_t b, int32_t ldb, int32_t strideb, intptr_t beta, intptr_t c, int32_t ldc, int32_t stridec, int32_t batch_size) except*:
    """See `cblas_zgemm_batch_strided`."""
    with nogil:
        cblas_zgemm_batch_strided(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>m, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const nvpl_int_t>stridea, <const void*>b, <const nvpl_int_t>ldb, <const nvpl_int_t>strideb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc, <const nvpl_int_t>stridec, <const nvpl_int_t>batch_size)


cpdef void sgemmt(int order, int uplo, int trans_a, int trans_b, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_sgemmt`."""
    with nogil:
        cblas_sgemmt(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>n, <const nvpl_int_t>k, <const float>alpha, <const float*>a, <const nvpl_int_t>lda, <const float*>b, <const nvpl_int_t>ldb, <const float>beta, <float*>c, <const nvpl_int_t>ldc)


cpdef void dgemmt(int order, int uplo, int trans_a, int trans_b, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_dgemmt`."""
    with nogil:
        cblas_dgemmt(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>n, <const nvpl_int_t>k, <const double>alpha, <const double*>a, <const nvpl_int_t>lda, <const double*>b, <const nvpl_int_t>ldb, <const double>beta, <double*>c, <const nvpl_int_t>ldc)


cpdef void cgemmt(int order, int uplo, int trans_a, int trans_b, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_cgemmt`."""
    with nogil:
        cblas_cgemmt(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void zgemmt(int order, int uplo, int trans_a, int trans_b, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*:
    """See `cblas_zgemmt`."""
    with nogil:
        cblas_zgemmt(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int_t>n, <const nvpl_int_t>k, <const void*>alpha, <const void*>a, <const nvpl_int_t>lda, <const void*>b, <const nvpl_int_t>ldb, <const void*>beta, <void*>c, <const nvpl_int_t>ldc)


cpdef void sgemm_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_sgemm_64`."""
    with nogil:
        cblas_sgemm_64(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const float>alpha, <const float*>a, <const nvpl_int64_t>lda, <const float*>b, <const nvpl_int64_t>ldb, <const float>beta, <float*>c, <const nvpl_int64_t>ldc)


cpdef void ssymm_64(int order, int side, int uplo, int64_t m, int64_t n, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_ssymm_64`."""
    with nogil:
        cblas_ssymm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const float>alpha, <const float*>a, <const nvpl_int64_t>lda, <const float*>b, <const nvpl_int64_t>ldb, <const float>beta, <float*>c, <const nvpl_int64_t>ldc)


cpdef void ssyrk_64(int order, int uplo, int trans, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, float beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_ssyrk_64`."""
    with nogil:
        cblas_ssyrk_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const float>alpha, <const float*>a, <const nvpl_int64_t>lda, <const float>beta, <float*>c, <const nvpl_int64_t>ldc)


cpdef void ssyr2k_64(int order, int uplo, int trans, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_ssyr2k_64`."""
    with nogil:
        cblas_ssyr2k_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const float>alpha, <const float*>a, <const nvpl_int64_t>lda, <const float*>b, <const nvpl_int64_t>ldb, <const float>beta, <float*>c, <const nvpl_int64_t>ldc)


cpdef void strmm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*:
    """See `cblas_strmm_64`."""
    with nogil:
        cblas_strmm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const float>alpha, <const float*>a, <const nvpl_int64_t>lda, <float*>b, <const nvpl_int64_t>ldb)


cpdef void strsm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*:
    """See `cblas_strsm_64`."""
    with nogil:
        cblas_strsm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const float>alpha, <const float*>a, <const nvpl_int64_t>lda, <float*>b, <const nvpl_int64_t>ldb)


cpdef void dgemm_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_dgemm_64`."""
    with nogil:
        cblas_dgemm_64(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const double>alpha, <const double*>a, <const nvpl_int64_t>lda, <const double*>b, <const nvpl_int64_t>ldb, <const double>beta, <double*>c, <const nvpl_int64_t>ldc)


cpdef void dsymm_64(int order, int side, int uplo, int64_t m, int64_t n, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_dsymm_64`."""
    with nogil:
        cblas_dsymm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const double>alpha, <const double*>a, <const nvpl_int64_t>lda, <const double*>b, <const nvpl_int64_t>ldb, <const double>beta, <double*>c, <const nvpl_int64_t>ldc)


cpdef void dsyrk_64(int order, int uplo, int trans, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, double beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_dsyrk_64`."""
    with nogil:
        cblas_dsyrk_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const double>alpha, <const double*>a, <const nvpl_int64_t>lda, <const double>beta, <double*>c, <const nvpl_int64_t>ldc)


cpdef void dsyr2k_64(int order, int uplo, int trans, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_dsyr2k_64`."""
    with nogil:
        cblas_dsyr2k_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const double>alpha, <const double*>a, <const nvpl_int64_t>lda, <const double*>b, <const nvpl_int64_t>ldb, <const double>beta, <double*>c, <const nvpl_int64_t>ldc)


cpdef void dtrmm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*:
    """See `cblas_dtrmm_64`."""
    with nogil:
        cblas_dtrmm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const double>alpha, <const double*>a, <const nvpl_int64_t>lda, <double*>b, <const nvpl_int64_t>ldb)


cpdef void dtrsm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*:
    """See `cblas_dtrsm_64`."""
    with nogil:
        cblas_dtrsm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const double>alpha, <const double*>a, <const nvpl_int64_t>lda, <double*>b, <const nvpl_int64_t>ldb)


cpdef void cgemm_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_cgemm_64`."""
    with nogil:
        cblas_cgemm_64(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void csymm_64(int order, int side, int uplo, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_csymm_64`."""
    with nogil:
        cblas_csymm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void csyrk_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_csyrk_64`."""
    with nogil:
        cblas_csyrk_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void csyr2k_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_csyr2k_64`."""
    with nogil:
        cblas_csyr2k_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void ctrmm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*:
    """See `cblas_ctrmm_64`."""
    with nogil:
        cblas_ctrmm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <void*>b, <const nvpl_int64_t>ldb)


cpdef void ctrsm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*:
    """See `cblas_ctrsm_64`."""
    with nogil:
        cblas_ctrsm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <void*>b, <const nvpl_int64_t>ldb)


cpdef void zgemm_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_zgemm_64`."""
    with nogil:
        cblas_zgemm_64(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void zsymm_64(int order, int side, int uplo, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_zsymm_64`."""
    with nogil:
        cblas_zsymm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void zsyrk_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_zsyrk_64`."""
    with nogil:
        cblas_zsyrk_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void zsyr2k_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_zsyr2k_64`."""
    with nogil:
        cblas_zsyr2k_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void ztrmm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*:
    """See `cblas_ztrmm_64`."""
    with nogil:
        cblas_ztrmm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <void*>b, <const nvpl_int64_t>ldb)


cpdef void ztrsm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*:
    """See `cblas_ztrsm_64`."""
    with nogil:
        cblas_ztrsm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Diag>diag, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <void*>b, <const nvpl_int64_t>ldb)


cpdef void chemm_64(int order, int side, int uplo, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_chemm_64`."""
    with nogil:
        cblas_chemm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void cherk_64(int order, int uplo, int trans, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, float beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_cherk_64`."""
    with nogil:
        cblas_cherk_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const float>alpha, <const void*>a, <const nvpl_int64_t>lda, <const float>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void cher2k_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_cher2k_64`."""
    with nogil:
        cblas_cher2k_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const float>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void zhemm_64(int order, int side, int uplo, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_zhemm_64`."""
    with nogil:
        cblas_zhemm_64(<const _Order>order, <const _Side>side, <const _UPLO>uplo, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void zherk_64(int order, int uplo, int trans, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, double beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_zherk_64`."""
    with nogil:
        cblas_zherk_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const double>alpha, <const void*>a, <const nvpl_int64_t>lda, <const double>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void zher2k_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_zher2k_64`."""
    with nogil:
        cblas_zher2k_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const double>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void sgemmt_64(int order, int uplo, int trans_a, int trans_b, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_sgemmt_64`."""
    with nogil:
        cblas_sgemmt_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const float>alpha, <const float*>a, <const nvpl_int64_t>lda, <const float*>b, <const nvpl_int64_t>ldb, <const float>beta, <float*>c, <const nvpl_int64_t>ldc)


cpdef void dgemmt_64(int order, int uplo, int trans_a, int trans_b, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_dgemmt_64`."""
    with nogil:
        cblas_dgemmt_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const double>alpha, <const double*>a, <const nvpl_int64_t>lda, <const double*>b, <const nvpl_int64_t>ldb, <const double>beta, <double*>c, <const nvpl_int64_t>ldc)


cpdef void cgemmt_64(int order, int uplo, int trans_a, int trans_b, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_cgemmt_64`."""
    with nogil:
        cblas_cgemmt_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void zgemmt_64(int order, int uplo, int trans_a, int trans_b, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*:
    """See `cblas_zgemmt_64`."""
    with nogil:
        cblas_zgemmt_64(<const _Order>order, <const _UPLO>uplo, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const void*>b, <const nvpl_int64_t>ldb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc)


cpdef void sgemm_batch_64(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int64_t group_count, intptr_t group_size) except*:
    """See `cblas_sgemm_batch_64`."""
    with nogil:
        cblas_sgemm_batch_64(<_Order>order, <_Transpose*>trans_a_array, <_Transpose*>trans_b_array, <nvpl_int64_t*>m_array, <nvpl_int64_t*>n_array, <nvpl_int64_t*>k_array, <const float*>alpha_array, <const float**>a_array, <nvpl_int64_t*>lda_array, <const float**>b_array, <nvpl_int64_t*>ldb_array, <const float*>beta_array, <float**>c_array, <nvpl_int64_t*>ldc_array, <nvpl_int64_t>group_count, <nvpl_int64_t*>group_size)


cpdef void dgemm_batch_64(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int64_t group_count, intptr_t group_size) except*:
    """See `cblas_dgemm_batch_64`."""
    with nogil:
        cblas_dgemm_batch_64(<_Order>order, <_Transpose*>trans_a_array, <_Transpose*>trans_b_array, <nvpl_int64_t*>m_array, <nvpl_int64_t*>n_array, <nvpl_int64_t*>k_array, <const double*>alpha_array, <const double**>a_array, <nvpl_int64_t*>lda_array, <const double**>b_array, <nvpl_int64_t*>ldb_array, <const double*>beta_array, <double**>c_array, <nvpl_int64_t*>ldc_array, <nvpl_int64_t>group_count, <nvpl_int64_t*>group_size)


cpdef void cgemm_batch_64(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int64_t group_count, intptr_t group_size) except*:
    """See `cblas_cgemm_batch_64`."""
    with nogil:
        cblas_cgemm_batch_64(<_Order>order, <_Transpose*>trans_a_array, <_Transpose*>trans_b_array, <nvpl_int64_t*>m_array, <nvpl_int64_t*>n_array, <nvpl_int64_t*>k_array, <const void*>alpha_array, <const void**>a_array, <nvpl_int64_t*>lda_array, <const void**>b_array, <nvpl_int64_t*>ldb_array, <const void*>beta_array, <void**>c_array, <nvpl_int64_t*>ldc_array, <nvpl_int64_t>group_count, <nvpl_int64_t*>group_size)


cpdef void zgemm_batch_64(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int64_t group_count, intptr_t group_size) except*:
    """See `cblas_zgemm_batch_64`."""
    with nogil:
        cblas_zgemm_batch_64(<_Order>order, <_Transpose*>trans_a_array, <_Transpose*>trans_b_array, <nvpl_int64_t*>m_array, <nvpl_int64_t*>n_array, <nvpl_int64_t*>k_array, <const void*>alpha_array, <const void**>a_array, <nvpl_int64_t*>lda_array, <const void**>b_array, <nvpl_int64_t*>ldb_array, <const void*>beta_array, <void**>c_array, <nvpl_int64_t*>ldc_array, <nvpl_int64_t>group_count, <nvpl_int64_t*>group_size)


cpdef void sgemm_batch_strided_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, int64_t stridea, intptr_t b, int64_t ldb, int64_t strideb, float beta, intptr_t c, int64_t ldc, int64_t stridec, int64_t batch_size) except*:
    """See `cblas_sgemm_batch_strided_64`."""
    with nogil:
        cblas_sgemm_batch_strided_64(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const float>alpha, <const float*>a, <const nvpl_int64_t>lda, <const nvpl_int64_t>stridea, <const float*>b, <const nvpl_int64_t>ldb, <const nvpl_int64_t>strideb, <const float>beta, <float*>c, <const nvpl_int64_t>ldc, <const nvpl_int64_t>stridec, <const nvpl_int64_t>batch_size)


cpdef void dgemm_batch_strided_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, int64_t stridea, intptr_t b, int64_t ldb, int64_t strideb, double beta, intptr_t c, int64_t ldc, int64_t stridec, int64_t batch_size) except*:
    """See `cblas_dgemm_batch_strided_64`."""
    with nogil:
        cblas_dgemm_batch_strided_64(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const double>alpha, <const double*>a, <const nvpl_int64_t>lda, <const nvpl_int64_t>stridea, <const double*>b, <const nvpl_int64_t>ldb, <const nvpl_int64_t>strideb, <const double>beta, <double*>c, <const nvpl_int64_t>ldc, <const nvpl_int64_t>stridec, <const nvpl_int64_t>batch_size)


cpdef void cgemm_batch_strided_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, int64_t stridea, intptr_t b, int64_t ldb, int64_t strideb, intptr_t beta, intptr_t c, int64_t ldc, int64_t stridec, int64_t batch_size) except*:
    """See `cblas_cgemm_batch_strided_64`."""
    with nogil:
        cblas_cgemm_batch_strided_64(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const nvpl_int64_t>stridea, <const void*>b, <const nvpl_int64_t>ldb, <const nvpl_int64_t>strideb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc, <const nvpl_int64_t>stridec, <const nvpl_int64_t>batch_size)


cpdef void zgemm_batch_strided_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, int64_t stridea, intptr_t b, int64_t ldb, int64_t strideb, intptr_t beta, intptr_t c, int64_t ldc, int64_t stridec, int64_t batch_size) except*:
    """See `cblas_zgemm_batch_strided_64`."""
    with nogil:
        cblas_zgemm_batch_strided_64(<const _Order>order, <const _Transpose>trans_a, <const _Transpose>trans_b, <const nvpl_int64_t>m, <const nvpl_int64_t>n, <const nvpl_int64_t>k, <const void*>alpha, <const void*>a, <const nvpl_int64_t>lda, <const nvpl_int64_t>stridea, <const void*>b, <const nvpl_int64_t>ldb, <const nvpl_int64_t>strideb, <const void*>beta, <void*>c, <const nvpl_int64_t>ldc, <const nvpl_int64_t>stridec, <const nvpl_int64_t>batch_size)
del _cyb_IntEnum
