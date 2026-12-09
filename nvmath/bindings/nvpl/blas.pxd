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


# <<<< END OF PREAMBLE CONTENT >>>>

from .cyblas cimport *


###############################################################################
# Types
###############################################################################

ctypedef nvpl_scomplex_t Scomplex
ctypedef nvpl_dcomplex_t Dcomplex


###############################################################################
# Enum
###############################################################################

ctypedef CBLAS_ORDER _Order
ctypedef CBLAS_TRANSPOSE _Transpose
ctypedef CBLAS_UPLO _UPLO
ctypedef CBLAS_DIAG _Diag
ctypedef CBLAS_SIDE _Side

# Backward-compatible aliases for the pre-PEP8 underscore-prefixed ctypedef
# names (see the matching ORDER/TRANSPOSE/DIAG/SIDE aliases in blas.pyx; UPLO
# is exempt because it is an abbreviation, not a word).
ctypedef CBLAS_ORDER _ORDER
ctypedef CBLAS_TRANSPOSE _TRANSPOSE
ctypedef CBLAS_DIAG _DIAG
ctypedef CBLAS_SIDE _SIDE


###############################################################################
# Convenience wrappers/adapters
###############################################################################


###############################################################################
# Functions
###############################################################################

cpdef int mkl_set_num_threads_local(int nth) except? -1
cpdef void mkl_set_num_threads(int nth) except*
cpdef void openblas_set_num_threads(int num_threads) except*
cpdef int openblas_set_num_threads_local(int num_threads) except? -1
cpdef int get_version() except? -1
cpdef int get_max_threads() except? -1
cpdef void set_num_threads(int nthr) except*
cpdef int set_num_threads_local(int nthr_local) except? -1
cpdef void sgemm(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*
cpdef void ssymm(int order, int side, int uplo, int32_t m, int32_t n, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*
cpdef void ssyrk(int order, int uplo, int trans, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, float beta, intptr_t c, int32_t ldc) except*
cpdef void ssyr2k(int order, int uplo, int trans, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*
cpdef void strmm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*
cpdef void strsm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*
cpdef void dgemm(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*
cpdef void dsymm(int order, int side, int uplo, int32_t m, int32_t n, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*
cpdef void dsyrk(int order, int uplo, int trans, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, double beta, intptr_t c, int32_t ldc) except*
cpdef void dsyr2k(int order, int uplo, int trans, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*
cpdef void dtrmm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*
cpdef void dtrsm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*
cpdef void cgemm(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void csymm(int order, int side, int uplo, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void csyrk(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void csyr2k(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void ctrmm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*
cpdef void ctrsm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*
cpdef void zgemm(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void zsymm(int order, int side, int uplo, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void zsyrk(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void zsyr2k(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void ztrmm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*
cpdef void ztrsm(int order, int side, int uplo, int trans_a, int diag, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb) except*
cpdef void chemm(int order, int side, int uplo, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void cherk(int order, int uplo, int trans, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, float beta, intptr_t c, int32_t ldc) except*
cpdef void cher2k(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*
cpdef void zhemm(int order, int side, int uplo, int32_t m, int32_t n, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void zherk(int order, int uplo, int trans, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, double beta, intptr_t c, int32_t ldc) except*
cpdef void zher2k(int order, int uplo, int trans, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*
cpdef void sgemm_batch(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int32_t group_count, intptr_t group_size) except*
cpdef void dgemm_batch(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int32_t group_count, intptr_t group_size) except*
cpdef void cgemm_batch(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int32_t group_count, intptr_t group_size) except*
cpdef void zgemm_batch(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int32_t group_count, intptr_t group_size) except*
cpdef void sgemm_batch_strided(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, int32_t stridea, intptr_t b, int32_t ldb, int32_t strideb, float beta, intptr_t c, int32_t ldc, int32_t stridec, int32_t batch_size) except*
cpdef void dgemm_batch_strided(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, int32_t stridea, intptr_t b, int32_t ldb, int32_t strideb, double beta, intptr_t c, int32_t ldc, int32_t stridec, int32_t batch_size) except*
cpdef void cgemm_batch_strided(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, int32_t stridea, intptr_t b, int32_t ldb, int32_t strideb, intptr_t beta, intptr_t c, int32_t ldc, int32_t stridec, int32_t batch_size) except*
cpdef void zgemm_batch_strided(int order, int trans_a, int trans_b, int32_t m, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, int32_t stridea, intptr_t b, int32_t ldb, int32_t strideb, intptr_t beta, intptr_t c, int32_t ldc, int32_t stridec, int32_t batch_size) except*
cpdef void sgemmt(int order, int uplo, int trans_a, int trans_b, int32_t n, int32_t k, float alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, float beta, intptr_t c, int32_t ldc) except*
cpdef void dgemmt(int order, int uplo, int trans_a, int trans_b, int32_t n, int32_t k, double alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, double beta, intptr_t c, int32_t ldc) except*
cpdef void cgemmt(int order, int uplo, int trans_a, int trans_b, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void zgemmt(int order, int uplo, int trans_a, int trans_b, int32_t n, int32_t k, intptr_t alpha, intptr_t a, int32_t lda, intptr_t b, int32_t ldb, intptr_t beta, intptr_t c, int32_t ldc) except*
cpdef void sgemm_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*
cpdef void ssymm_64(int order, int side, int uplo, int64_t m, int64_t n, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*
cpdef void ssyrk_64(int order, int uplo, int trans, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, float beta, intptr_t c, int64_t ldc) except*
cpdef void ssyr2k_64(int order, int uplo, int trans, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*
cpdef void strmm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*
cpdef void strsm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*
cpdef void dgemm_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*
cpdef void dsymm_64(int order, int side, int uplo, int64_t m, int64_t n, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*
cpdef void dsyrk_64(int order, int uplo, int trans, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, double beta, intptr_t c, int64_t ldc) except*
cpdef void dsyr2k_64(int order, int uplo, int trans, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*
cpdef void dtrmm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*
cpdef void dtrsm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*
cpdef void cgemm_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void csymm_64(int order, int side, int uplo, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void csyrk_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void csyr2k_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void ctrmm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*
cpdef void ctrsm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*
cpdef void zgemm_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void zsymm_64(int order, int side, int uplo, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void zsyrk_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void zsyr2k_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void ztrmm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*
cpdef void ztrsm_64(int order, int side, int uplo, int trans_a, int diag, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb) except*
cpdef void chemm_64(int order, int side, int uplo, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void cherk_64(int order, int uplo, int trans, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, float beta, intptr_t c, int64_t ldc) except*
cpdef void cher2k_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*
cpdef void zhemm_64(int order, int side, int uplo, int64_t m, int64_t n, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void zherk_64(int order, int uplo, int trans, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, double beta, intptr_t c, int64_t ldc) except*
cpdef void zher2k_64(int order, int uplo, int trans, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*
cpdef void sgemmt_64(int order, int uplo, int trans_a, int trans_b, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, float beta, intptr_t c, int64_t ldc) except*
cpdef void dgemmt_64(int order, int uplo, int trans_a, int trans_b, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, double beta, intptr_t c, int64_t ldc) except*
cpdef void cgemmt_64(int order, int uplo, int trans_a, int trans_b, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void zgemmt_64(int order, int uplo, int trans_a, int trans_b, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, intptr_t b, int64_t ldb, intptr_t beta, intptr_t c, int64_t ldc) except*
cpdef void sgemm_batch_64(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int64_t group_count, intptr_t group_size) except*
cpdef void dgemm_batch_64(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int64_t group_count, intptr_t group_size) except*
cpdef void cgemm_batch_64(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int64_t group_count, intptr_t group_size) except*
cpdef void zgemm_batch_64(int order, intptr_t trans_a_array, intptr_t trans_b_array, intptr_t m_array, intptr_t n_array, intptr_t k_array, intptr_t alpha_array, intptr_t a_array, intptr_t lda_array, intptr_t b_array, intptr_t ldb_array, intptr_t beta_array, intptr_t c_array, intptr_t ldc_array, int64_t group_count, intptr_t group_size) except*
cpdef void sgemm_batch_strided_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, intptr_t a, int64_t lda, int64_t stridea, intptr_t b, int64_t ldb, int64_t strideb, float beta, intptr_t c, int64_t ldc, int64_t stridec, int64_t batch_size) except*
cpdef void dgemm_batch_strided_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha, intptr_t a, int64_t lda, int64_t stridea, intptr_t b, int64_t ldb, int64_t strideb, double beta, intptr_t c, int64_t ldc, int64_t stridec, int64_t batch_size) except*
cpdef void cgemm_batch_strided_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, int64_t stridea, intptr_t b, int64_t ldb, int64_t strideb, intptr_t beta, intptr_t c, int64_t ldc, int64_t stridec, int64_t batch_size) except*
cpdef void zgemm_batch_strided_64(int order, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, intptr_t alpha, intptr_t a, int64_t lda, int64_t stridea, intptr_t b, int64_t ldb, int64_t strideb, intptr_t beta, intptr_t c, int64_t ldc, int64_t stridec, int64_t batch_size) except*
