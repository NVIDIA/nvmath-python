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


# <<<< END OF PREAMBLE CONTENT >>>>

cimport cython

from libc.stddef cimport size_t
from libc.stdint cimport intptr_t

from .cycusparse cimport *


###############################################################################
# Types
###############################################################################

ctypedef cusparseHandle_t Handle
ctypedef cusparseMatDescr_t MatDescr
ctypedef bsrsv2Info_t Bsrsv2Info
ctypedef bsrsm2Info_t Bsrsm2Info
ctypedef csric02Info_t Csric02Info
ctypedef bsric02Info_t Bsric02Info
ctypedef csrilu02Info_t Csrilu02Info
ctypedef bsrilu02Info_t Bsrilu02Info
ctypedef csru2csrInfo_t Csru2csrInfo
ctypedef cusparseColorInfo_t CusparseColorInfo
ctypedef pruneInfo_t PruneInfo
ctypedef cusparseSpVecDescr_t SpVecDescr
ctypedef cusparseDnVecDescr_t DnVecDescr
ctypedef cusparseSpMatDescr_t SpMatDescr
ctypedef cusparseDnMatDescr_t DnMatDescr
ctypedef cusparseConstSpVecDescr_t ConstSpVecDescr
ctypedef cusparseConstDnVecDescr_t ConstDnVecDescr
ctypedef cusparseConstSpMatDescr_t ConstSpMatDescr
ctypedef cusparseConstDnMatDescr_t ConstDnMatDescr
ctypedef cusparseSpSVDescr_t SpSVDescr
ctypedef cusparseSpSMDescr_t SpSMDescr
ctypedef cusparseSpGEMMDescr_t SpGEMMDescr
ctypedef cusparseSpMMOpPlan_t SpMMOpPlan
ctypedef cusparseSpMVOpDescr_t SpMVOpDescr
ctypedef cusparseSpMVOpPlan_t SpMVOpPlan
ctypedef cusparseSpMVDescr_t SpMVDescr
ctypedef cusparseSpMatConvertDescr_t SpMatConvertDescr
ctypedef cusparseSpGEAMDescr_t SpGEAMDescr
ctypedef cusparseLoggerCallback_t LoggerCallback
ctypedef cusparseSpMatPointers_t SpMatPointers
ctypedef cusparseSpMatSizes_t SpMatSizes

# Backward-compatibility aliases for pre-UpperCamelCase opaque type names.
ctypedef Bsrsv2Info bsrsv2Info
ctypedef Bsrsm2Info bsrsm2Info
ctypedef Csric02Info csric02Info
ctypedef Bsric02Info bsric02Info
ctypedef Csrilu02Info csrilu02Info
ctypedef Bsrilu02Info bsrilu02Info
ctypedef Csru2csrInfo csru2csrInfo
ctypedef CusparseColorInfo cusparseColorInfo
ctypedef PruneInfo pruneInfo

ctypedef cudaStream_t Stream
ctypedef cudaDataType DataType
ctypedef libraryPropertyType_t LibraryPropertyType


###############################################################################
# Enum
###############################################################################

ctypedef cusparseStatus_t _Status
ctypedef cusparsePointerMode_t _PointerMode
ctypedef cusparseAction_t _Action
ctypedef cusparseMatrixType_t _MatrixType
ctypedef cusparseFillMode_t _FillMode
ctypedef cusparseDiagType_t _DiagType
ctypedef cusparseIndexBase_t _IndexBase
ctypedef cusparseOperation_t _Operation
ctypedef cusparseDirection_t _Direction
ctypedef cusparseSolvePolicy_t _SolvePolicy
ctypedef cusparseColorAlg_t _ColorAlg
ctypedef cusparseCsr2CscAlg_t _Csr2CscAlg
ctypedef cusparseFormat_t _Format
ctypedef cusparseOrder_t _Order
ctypedef cusparseIndexType_t _IndexType
ctypedef cusparseSpMatAttribute_t _SpMatAttribute
ctypedef cusparseSparseToDenseAlg_t _SparseToDenseAlg
ctypedef cusparseDenseToSparseAlg_t _DenseToSparseAlg
ctypedef cusparseSpMVAlg_t _SpMVAlg
ctypedef cusparseSpSVAlg_t _SpSVAlg
ctypedef cusparseSpSMAlg_t _SpSMAlg
ctypedef cusparseSpMMAlg_t _SpMMAlg
ctypedef cusparseSpGEMMAlg_t _SpGEMMAlg
ctypedef cusparseSDDMMAlg_t _SDDMMAlg
ctypedef cusparseSpMMOpAlg_t _SpMMOpAlg
ctypedef cusparseSpSVUpdate_t _SpSVUpdate
ctypedef cusparseSpSMUpdate_t _SpSMUpdate
ctypedef cusparseSpMatStorage_t _SpMatStorage
ctypedef cusparseSymmetryType_t _SymmetryType
ctypedef cusparseApiParam_t _ApiParam
ctypedef cusparseSpMVOpAlg_t _SpMVOpAlg
ctypedef cusparseSpMatConvertAlg_t _SpMatConvertAlg
ctypedef cusparseSpGEAMAlg_t _SpGEAMAlg


###############################################################################
# Functions
###############################################################################

cpdef size_t sp_gemm_estimate_memory_buffersize3(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr, float chunk_fraction)

cpdef size_t sp_gemm_estimate_memory_buffersize2(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr, float chunk_fraction, size_t buffer_size3, intptr_t external_buffer3)

cpdef intptr_t create() except? 0
cpdef destroy(intptr_t handle)
cpdef int get_version(intptr_t handle) except? -1
cpdef int get_property(int type) except? -1
cpdef str get_error_name(int status)
cpdef str get_error_string(int status)
cpdef set_stream(intptr_t handle, intptr_t stream_id)
cpdef intptr_t get_stream(intptr_t handle) except? 0
cpdef int get_pointer_mode(intptr_t handle) except? -1
cpdef set_pointer_mode(intptr_t handle, int mode)
cpdef logger_open_file(log_file)
cpdef logger_set_level(int level)
cpdef logger_set_mask(int mask)
cpdef logger_force_disable()
cpdef intptr_t create_mat_descr() except? 0
cpdef destroy_mat_descr(intptr_t descr_a)
cpdef set_mat_type(intptr_t descr_a, int type)
cpdef int get_mat_type(intptr_t descr_a) except? -1
cpdef set_mat_fill_mode(intptr_t descr_a, int fill_mode)
cpdef int get_mat_fill_mode(intptr_t descr_a) except? -1
cpdef set_mat_diag_type(intptr_t descr_a, int diag_type)
cpdef int get_mat_diag_type(intptr_t descr_a) except? -1
cpdef set_mat_index_base(intptr_t descr_a, int base)
cpdef int get_mat_index_base(intptr_t descr_a) except? -1
cpdef intptr_t create_csric02_info() except? 0
cpdef destroy_csric02_info(intptr_t info)
cpdef intptr_t create_bsric02_info() except? 0
cpdef destroy_bsric02_info(intptr_t info)
cpdef intptr_t create_csrilu02_info() except? 0
cpdef destroy_csrilu02_info(intptr_t info)
cpdef intptr_t create_bsrilu02_info() except? 0
cpdef destroy_bsrilu02_info(intptr_t info)
cpdef intptr_t create_bsrsv2_info() except? 0
cpdef destroy_bsrsv2_info(intptr_t info)
cpdef intptr_t create_bsrsm2_info() except? 0
cpdef destroy_bsrsm2_info(intptr_t info)
cpdef intptr_t create_csru2csr_info() except? 0
cpdef destroy_csru2csr_info(intptr_t info)
cpdef intptr_t create_color_info() except? 0
cpdef destroy_color_info(intptr_t info)
cpdef set_color_algs(intptr_t info, int alg)
cpdef int get_color_algs(intptr_t info) except? -1
cpdef intptr_t create_prune_info() except? 0
cpdef destroy_prune_info(intptr_t info)
cpdef sgemvi(intptr_t handle, int trans_a, int m, int n, intptr_t alpha, intptr_t a, int lda, int nnz, intptr_t x_val, intptr_t x_ind, intptr_t beta, intptr_t y, int idx_base, intptr_t p_buffer)
cpdef int sgemvi_buffer_size(intptr_t handle, int trans_a, int m, int n, int nnz) except? -1
cpdef dgemvi(intptr_t handle, int trans_a, int m, int n, intptr_t alpha, intptr_t a, int lda, int nnz, intptr_t x_val, intptr_t x_ind, intptr_t beta, intptr_t y, int idx_base, intptr_t p_buffer)
cpdef int dgemvi_buffer_size(intptr_t handle, int trans_a, int m, int n, int nnz) except? -1
cpdef cgemvi(intptr_t handle, int trans_a, int m, int n, intptr_t alpha, intptr_t a, int lda, int nnz, intptr_t x_val, intptr_t x_ind, intptr_t beta, intptr_t y, int idx_base, intptr_t p_buffer)
cpdef int cgemvi_buffer_size(intptr_t handle, int trans_a, int m, int n, int nnz) except? -1
cpdef zgemvi(intptr_t handle, int trans_a, int m, int n, intptr_t alpha, intptr_t a, int lda, int nnz, intptr_t x_val, intptr_t x_ind, intptr_t beta, intptr_t y, int idx_base, intptr_t p_buffer)
cpdef int zgemvi_buffer_size(intptr_t handle, int trans_a, int m, int n, int nnz) except? -1
cpdef sbsrmv(intptr_t handle, int dir_a, int trans_a, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y)
cpdef dbsrmv(intptr_t handle, int dir_a, int trans_a, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y)
cpdef cbsrmv(intptr_t handle, int dir_a, int trans_a, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y)
cpdef zbsrmv(intptr_t handle, int dir_a, int trans_a, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y)
cpdef sbsrxmv(intptr_t handle, int dir_a, int trans_a, int size_of_mask, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_mask_ptr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_end_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y)
cpdef dbsrxmv(intptr_t handle, int dir_a, int trans_a, int size_of_mask, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_mask_ptr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_end_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y)
cpdef cbsrxmv(intptr_t handle, int dir_a, int trans_a, int size_of_mask, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_mask_ptr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_end_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y)
cpdef zbsrxmv(intptr_t handle, int dir_a, int trans_a, int size_of_mask, int mb, int nb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_mask_ptr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_end_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t x, intptr_t beta, intptr_t y)
cpdef int xbsrsv2_zero_pivot(intptr_t handle, intptr_t info) except? -1
cpdef int sbsrsv2_buffer_size(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info) except? -1
cpdef int dbsrsv2_buffer_size(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info) except? -1
cpdef int cbsrsv2_buffer_size(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info) except? -1
cpdef int zbsrsv2_buffer_size(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info) except? -1
cpdef size_t sbsrsv2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t info) except? 0
cpdef size_t dbsrsv2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t info) except? 0
cpdef size_t cbsrsv2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t info) except? 0
cpdef size_t zbsrsv2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t info) except? 0
cpdef sbsrsv2_analysis(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef dbsrsv2_analysis(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef cbsrsv2_analysis(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef zbsrsv2_analysis(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef sbsrsv2_solve(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, intptr_t f, intptr_t x, int policy, intptr_t p_buffer)
cpdef dbsrsv2_solve(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, intptr_t f, intptr_t x, int policy, intptr_t p_buffer)
cpdef cbsrsv2_solve(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, intptr_t f, intptr_t x, int policy, intptr_t p_buffer)
cpdef zbsrsv2_solve(intptr_t handle, int dir_a, int trans_a, int mb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t info, intptr_t f, intptr_t x, int policy, intptr_t p_buffer)
cpdef sbsrmm(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int kb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t b, int ldb, intptr_t beta, intptr_t c, int ldc)
cpdef dbsrmm(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int kb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t b, int ldb, intptr_t beta, intptr_t c, int ldc)
cpdef cbsrmm(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int kb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t b, int ldb, intptr_t beta, intptr_t c, int ldc)
cpdef zbsrmm(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int kb, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_size, intptr_t b, int ldb, intptr_t beta, intptr_t c, int ldc)
cpdef int xbsrsm2_zero_pivot(intptr_t handle, intptr_t info) except? -1
cpdef int sbsrsm2_buffer_size(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? -1
cpdef int dbsrsm2_buffer_size(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? -1
cpdef int cbsrsm2_buffer_size(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? -1
cpdef int zbsrsm2_buffer_size(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? -1
cpdef size_t sbsrsm2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t dbsrsm2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t cbsrsm2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t zbsrsm2_buffer_size_ext(intptr_t handle, int dir_a, int trans_a, int trans_b, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef sbsrsm2_analysis(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, int policy, intptr_t p_buffer)
cpdef dbsrsm2_analysis(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, int policy, intptr_t p_buffer)
cpdef cbsrsm2_analysis(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, int policy, intptr_t p_buffer)
cpdef zbsrsm2_analysis(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, int policy, intptr_t p_buffer)
cpdef sbsrsm2_solve(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, intptr_t b, int ldb, intptr_t x, int ldx, int policy, intptr_t p_buffer)
cpdef dbsrsm2_solve(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, intptr_t b, int ldb, intptr_t x, int ldx, int policy, intptr_t p_buffer)
cpdef cbsrsm2_solve(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, intptr_t b, int ldb, intptr_t x, int ldx, int policy, intptr_t p_buffer)
cpdef zbsrsm2_solve(intptr_t handle, int dir_a, int trans_a, int trans_xy, int mb, int n, int nnzb, intptr_t alpha, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info, intptr_t b, int ldb, intptr_t x, int ldx, int policy, intptr_t p_buffer)
cpdef scsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val)
cpdef dcsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val)
cpdef ccsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val)
cpdef zcsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val)
cpdef int xcsrilu02_zero_pivot(intptr_t handle, intptr_t info) except? -1
cpdef int scsrilu02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1
cpdef int dcsrilu02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1
cpdef int ccsrilu02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1
cpdef int zcsrilu02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1
cpdef size_t scsrilu02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0
cpdef size_t dcsrilu02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0
cpdef size_t ccsrilu02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0
cpdef size_t zcsrilu02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0
cpdef scsrilu02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef dcsrilu02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef ccsrilu02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef zcsrilu02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef scsrilu02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef dcsrilu02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef ccsrilu02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef zcsrilu02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef sbsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val)
cpdef dbsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val)
cpdef cbsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val)
cpdef zbsrilu02_numeric_boost(intptr_t handle, intptr_t info, int enable_boost, intptr_t tol, intptr_t boost_val)
cpdef int xbsrilu02_zero_pivot(intptr_t handle, intptr_t info) except? -1
cpdef int sbsrilu02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1
cpdef int dbsrilu02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1
cpdef int cbsrilu02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1
cpdef int zbsrilu02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1
cpdef size_t sbsrilu02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t dbsrilu02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t cbsrilu02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t zbsrilu02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef sbsrilu02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef dbsrilu02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef cbsrilu02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef zbsrilu02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef sbsrilu02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef dbsrilu02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef cbsrilu02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef zbsrilu02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef int xcsric02_zero_pivot(intptr_t handle, intptr_t info) except? -1
cpdef int scsric02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1
cpdef int dcsric02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1
cpdef int ccsric02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1
cpdef int zcsric02_buffer_size(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info) except? -1
cpdef size_t scsric02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0
cpdef size_t dcsric02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0
cpdef size_t ccsric02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0
cpdef size_t zcsric02_buffer_size_ext(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val, intptr_t csr_sorted_row_ptr, intptr_t csr_sorted_col_ind, intptr_t info) except? 0
cpdef scsric02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef dcsric02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef ccsric02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef zcsric02_analysis(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef scsric02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef dcsric02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef ccsric02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef zcsric02(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a_val_m, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t info, int policy, intptr_t p_buffer)
cpdef int xbsric02_zero_pivot(intptr_t handle, intptr_t info) except? -1
cpdef int sbsric02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1
cpdef int dbsric02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1
cpdef int cbsric02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1
cpdef int zbsric02_buffer_size(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info) except? -1
cpdef size_t sbsric02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t dbsric02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t cbsric02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef size_t zbsric02_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_size, intptr_t info) except? 0
cpdef sbsric02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_input_buffer)
cpdef dbsric02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_input_buffer)
cpdef cbsric02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_input_buffer)
cpdef zbsric02_analysis(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_input_buffer)
cpdef sbsric02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef dbsric02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef cbsric02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef zbsric02(intptr_t handle, int dir_a, int mb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int block_dim, intptr_t info, int policy, intptr_t p_buffer)
cpdef size_t sgtsv2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0
cpdef size_t dgtsv2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0
cpdef size_t cgtsv2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0
cpdef size_t zgtsv2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0
cpdef sgtsv2(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer)
cpdef dgtsv2(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer)
cpdef cgtsv2(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer)
cpdef zgtsv2(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer)
cpdef size_t sgtsv2_nopivot_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0
cpdef size_t dgtsv2_nopivot_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0
cpdef size_t cgtsv2_nopivot_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0
cpdef size_t zgtsv2_nopivot_buffer_size_ext(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb) except? 0
cpdef sgtsv2_nopivot(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer)
cpdef dgtsv2_nopivot(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer)
cpdef cgtsv2_nopivot(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer)
cpdef zgtsv2_nopivot(intptr_t handle, int m, int n, intptr_t dl, intptr_t d, intptr_t du, intptr_t b, int ldb, intptr_t p_buffer)
cpdef size_t sgtsv2strided_batch_buffer_size_ext(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride) except? 0
cpdef size_t dgtsv2strided_batch_buffer_size_ext(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride) except? 0
cpdef size_t cgtsv2strided_batch_buffer_size_ext(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride) except? 0
cpdef size_t zgtsv2strided_batch_buffer_size_ext(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride) except? 0
cpdef sgtsv2strided_batch(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride, intptr_t p_buffer)
cpdef dgtsv2strided_batch(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride, intptr_t p_buffer)
cpdef cgtsv2strided_batch(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride, intptr_t p_buffer)
cpdef zgtsv2strided_batch(intptr_t handle, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, int batch_stride, intptr_t p_buffer)
cpdef size_t sgtsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count) except? 0
cpdef size_t dgtsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count) except? 0
cpdef size_t cgtsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count) except? 0
cpdef size_t zgtsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count) except? 0
cpdef sgtsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, intptr_t p_buffer)
cpdef dgtsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, intptr_t p_buffer)
cpdef cgtsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, intptr_t p_buffer)
cpdef zgtsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t dl, intptr_t d, intptr_t du, intptr_t x, int batch_count, intptr_t p_buffer)
cpdef size_t sgpsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count) except? 0
cpdef size_t dgpsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count) except? 0
cpdef size_t cgpsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count) except? 0
cpdef size_t zgpsv_interleaved_batch_buffer_size_ext(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count) except? 0
cpdef sgpsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count, intptr_t p_buffer)
cpdef dgpsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count, intptr_t p_buffer)
cpdef cgpsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count, intptr_t p_buffer)
cpdef zgpsv_interleaved_batch(intptr_t handle, int algo, int m, intptr_t ds, intptr_t dl, intptr_t d, intptr_t du, intptr_t dw, intptr_t x, int batch_count, intptr_t p_buffer)
cpdef size_t scsrgeam2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0
cpdef size_t dcsrgeam2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0
cpdef size_t ccsrgeam2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0
cpdef size_t zcsrgeam2_buffer_size_ext(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0
cpdef xcsrgeam2nnz(intptr_t handle, int m, int n, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t workspace)
cpdef scsrgeam2(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer)
cpdef dcsrgeam2(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer)
cpdef ccsrgeam2(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer)
cpdef zcsrgeam2(intptr_t handle, int m, int n, intptr_t alpha, intptr_t descr_a, int nnz_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t beta, intptr_t descr_b, int nnz_b, intptr_t csr_sorted_val_b, intptr_t csr_sorted_row_ptr_b, intptr_t csr_sorted_col_ind_b, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer)
cpdef scsrcolor(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t fraction_to_color, intptr_t ncolors, intptr_t coloring, intptr_t reordering, intptr_t info)
cpdef dcsrcolor(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t fraction_to_color, intptr_t ncolors, intptr_t coloring, intptr_t reordering, intptr_t info)
cpdef ccsrcolor(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t fraction_to_color, intptr_t ncolors, intptr_t coloring, intptr_t reordering, intptr_t info)
cpdef zcsrcolor(intptr_t handle, int m, int nnz, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t fraction_to_color, intptr_t ncolors, intptr_t coloring, intptr_t reordering, intptr_t info)
cpdef snnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t a, int lda, intptr_t nnz_per_row_col, intptr_t nnz_total_dev_host_ptr)
cpdef dnnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t a, int lda, intptr_t nnz_per_row_col, intptr_t nnz_total_dev_host_ptr)
cpdef cnnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t a, int lda, intptr_t nnz_per_row_col, intptr_t nnz_total_dev_host_ptr)
cpdef znnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t a, int lda, intptr_t nnz_per_row_col, intptr_t nnz_total_dev_host_ptr)
cpdef snnz_compress(intptr_t handle, int m, intptr_t descr, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t nnz_per_row, intptr_t nnz_c, float tol)
cpdef dnnz_compress(intptr_t handle, int m, intptr_t descr, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t nnz_per_row, intptr_t nnz_c, double tol)
cpdef cnnz_compress(intptr_t handle, int m, intptr_t descr, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t nnz_per_row, intptr_t nnz_c, complex tol)
cpdef znnz_compress(intptr_t handle, int m, intptr_t descr, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t nnz_per_row, intptr_t nnz_c, complex tol)
cpdef scsr2csr_compress(intptr_t handle, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_col_ind_a, intptr_t csr_sorted_row_ptr_a, int nnz_a, intptr_t nnz_per_row, intptr_t csr_sorted_val_c, intptr_t csr_sorted_col_ind_c, intptr_t csr_sorted_row_ptr_c, float tol)
cpdef dcsr2csr_compress(intptr_t handle, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_col_ind_a, intptr_t csr_sorted_row_ptr_a, int nnz_a, intptr_t nnz_per_row, intptr_t csr_sorted_val_c, intptr_t csr_sorted_col_ind_c, intptr_t csr_sorted_row_ptr_c, double tol)
cpdef ccsr2csr_compress(intptr_t handle, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_col_ind_a, intptr_t csr_sorted_row_ptr_a, int nnz_a, intptr_t nnz_per_row, intptr_t csr_sorted_val_c, intptr_t csr_sorted_col_ind_c, intptr_t csr_sorted_row_ptr_c, complex tol)
cpdef zcsr2csr_compress(intptr_t handle, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_col_ind_a, intptr_t csr_sorted_row_ptr_a, int nnz_a, intptr_t nnz_per_row, intptr_t csr_sorted_val_c, intptr_t csr_sorted_col_ind_c, intptr_t csr_sorted_row_ptr_c, complex tol)
cpdef xcoo2csr(intptr_t handle, intptr_t coo_row_ind, int nnz, int m, intptr_t csr_sorted_row_ptr, int idx_base)
cpdef xcsr2coo(intptr_t handle, intptr_t csr_sorted_row_ptr, int nnz, int m, intptr_t coo_row_ind, int idx_base)
cpdef xcsr2bsr_nnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr)
cpdef scsr2bsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c)
cpdef dcsr2bsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c)
cpdef ccsr2bsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c)
cpdef zcsr2bsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c)
cpdef sbsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef dbsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef cbsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef zbsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef int sgebsr2gebsc_buffer_size(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? -1
cpdef int dgebsr2gebsc_buffer_size(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? -1
cpdef int cgebsr2gebsc_buffer_size(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? -1
cpdef int zgebsr2gebsc_buffer_size(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? -1
cpdef size_t sgebsr2gebsc_buffer_size_ext(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? 0
cpdef size_t dgebsr2gebsc_buffer_size_ext(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? 0
cpdef size_t cgebsr2gebsc_buffer_size_ext(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? 0
cpdef size_t zgebsr2gebsc_buffer_size_ext(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim) except? 0
cpdef sgebsr2gebsc(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim, intptr_t bsc_val, intptr_t bsc_row_ind, intptr_t bsc_col_ptr, int copy_values, int idx_base, intptr_t p_buffer)
cpdef dgebsr2gebsc(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim, intptr_t bsc_val, intptr_t bsc_row_ind, intptr_t bsc_col_ptr, int copy_values, int idx_base, intptr_t p_buffer)
cpdef cgebsr2gebsc(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim, intptr_t bsc_val, intptr_t bsc_row_ind, intptr_t bsc_col_ptr, int copy_values, int idx_base, intptr_t p_buffer)
cpdef zgebsr2gebsc(intptr_t handle, int mb, int nb, int nnzb, intptr_t bsr_sorted_val, intptr_t bsr_sorted_row_ptr, intptr_t bsr_sorted_col_ind, int row_block_dim, int col_block_dim, intptr_t bsc_val, intptr_t bsc_row_ind, intptr_t bsc_col_ptr, int copy_values, int idx_base, intptr_t p_buffer)
cpdef xgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef sgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef dgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef cgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef zgebsr2csr(intptr_t handle, int dir_a, int mb, int nb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim, int col_block_dim, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c)
cpdef int scsr2gebsr_buffer_size(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? -1
cpdef int dcsr2gebsr_buffer_size(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? -1
cpdef int ccsr2gebsr_buffer_size(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? -1
cpdef int zcsr2gebsr_buffer_size(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? -1
cpdef size_t scsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? 0
cpdef size_t dcsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? 0
cpdef size_t ccsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? 0
cpdef size_t zcsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, int row_block_dim, int col_block_dim) except? 0
cpdef xcsr2gebsr_nnz(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_row_ptr_c, int row_block_dim, int col_block_dim, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer)
cpdef scsr2gebsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim, int col_block_dim, intptr_t p_buffer)
cpdef dcsr2gebsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim, int col_block_dim, intptr_t p_buffer)
cpdef ccsr2gebsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim, int col_block_dim, intptr_t p_buffer)
cpdef zcsr2gebsr(intptr_t handle, int dir_a, int m, int n, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim, int col_block_dim, intptr_t p_buffer)
cpdef int sgebsr2gebsr_buffer_size(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? -1
cpdef int dgebsr2gebsr_buffer_size(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? -1
cpdef int cgebsr2gebsr_buffer_size(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? -1
cpdef int zgebsr2gebsr_buffer_size(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? -1
cpdef size_t sgebsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? 0
cpdef size_t dgebsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? 0
cpdef size_t cgebsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? 0
cpdef size_t zgebsr2gebsr_buffer_size_ext(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, int row_block_dim_c, int col_block_dim_c) except? 0
cpdef xgebsr2gebsr_nnz(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_row_ptr_c, int row_block_dim_c, int col_block_dim_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer)
cpdef sgebsr2gebsr(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim_c, int col_block_dim_c, intptr_t p_buffer)
cpdef dgebsr2gebsr(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim_c, int col_block_dim_c, intptr_t p_buffer)
cpdef cgebsr2gebsr(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim_c, int col_block_dim_c, intptr_t p_buffer)
cpdef zgebsr2gebsr(intptr_t handle, int dir_a, int mb, int nb, int nnzb, intptr_t descr_a, intptr_t bsr_sorted_val_a, intptr_t bsr_sorted_row_ptr_a, intptr_t bsr_sorted_col_ind_a, int row_block_dim_a, int col_block_dim_a, intptr_t descr_c, intptr_t bsr_sorted_val_c, intptr_t bsr_sorted_row_ptr_c, intptr_t bsr_sorted_col_ind_c, int row_block_dim_c, int col_block_dim_c, intptr_t p_buffer)
cpdef create_identity_permutation(intptr_t handle, int n, intptr_t p)
cpdef size_t xcoosort_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t coo_rows_a, intptr_t coo_cols_a) except? 0
cpdef xcoosort_by_row(intptr_t handle, int m, int n, int nnz, intptr_t coo_rows_a, intptr_t coo_cols_a, intptr_t p, intptr_t p_buffer)
cpdef xcoosort_by_column(intptr_t handle, int m, int n, int nnz, intptr_t coo_rows_a, intptr_t coo_cols_a, intptr_t p, intptr_t p_buffer)
cpdef size_t xcsrsort_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_row_ptr_a, intptr_t csr_col_ind_a) except? 0
cpdef xcsrsort(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_row_ptr_a, intptr_t csr_col_ind_a, intptr_t p, intptr_t p_buffer)
cpdef size_t xcscsort_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csc_col_ptr_a, intptr_t csc_row_ind_a) except? 0
cpdef xcscsort(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csc_col_ptr_a, intptr_t csc_row_ind_a, intptr_t p, intptr_t p_buffer)
cpdef size_t scsru2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info) except? 0
cpdef size_t dcsru2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info) except? 0
cpdef size_t ccsru2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info) except? 0
cpdef size_t zcsru2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info) except? 0
cpdef scsru2csr(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer)
cpdef dcsru2csr(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer)
cpdef ccsru2csr(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer)
cpdef zcsru2csr(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer)
cpdef scsr2csru(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer)
cpdef dcsr2csru(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer)
cpdef ccsr2csru(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer)
cpdef zcsr2csru(intptr_t handle, int m, int n, int nnz, intptr_t descr_a, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t info, intptr_t p_buffer)
cpdef size_t sprune_dense2csr_buffer_size_ext(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0
cpdef size_t dprune_dense2csr_buffer_size_ext(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0
cpdef sprune_dense2csr_nnz(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer)
cpdef dprune_dense2csr_nnz(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer)
cpdef sprune_dense2csr(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer)
cpdef dprune_dense2csr(intptr_t handle, int m, int n, intptr_t a, int lda, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer)
cpdef size_t sprune_csr2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0
cpdef size_t dprune_csr2csr_buffer_size_ext(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c) except? 0
cpdef sprune_csr2csr_nnz(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer)
cpdef dprune_csr2csr_nnz(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t p_buffer)
cpdef sprune_csr2csr(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer)
cpdef dprune_csr2csr(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, intptr_t threshold, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t p_buffer)
cpdef size_t sprune_dense2csr_by_percentage_buffer_size_ext(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info) except? 0
cpdef size_t dprune_dense2csr_by_percentage_buffer_size_ext(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info) except? 0
cpdef sprune_dense2csr_nnz_by_percentage(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t info, intptr_t p_buffer)
cpdef dprune_dense2csr_nnz_by_percentage(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t info, intptr_t p_buffer)
cpdef sprune_dense2csr_by_percentage(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info, intptr_t p_buffer)
cpdef dprune_dense2csr_by_percentage(intptr_t handle, int m, int n, intptr_t a, int lda, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info, intptr_t p_buffer)
cpdef size_t sprune_csr2csr_by_percentage_buffer_size_ext(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info) except? 0
cpdef size_t dprune_csr2csr_by_percentage_buffer_size_ext(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info) except? 0
cpdef sprune_csr2csr_nnz_by_percentage(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t info, intptr_t p_buffer)
cpdef dprune_csr2csr_nnz_by_percentage(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_row_ptr_c, intptr_t nnz_total_dev_host_ptr, intptr_t info, intptr_t p_buffer)
cpdef sprune_csr2csr_by_percentage(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info, intptr_t p_buffer)
cpdef dprune_csr2csr_by_percentage(intptr_t handle, int m, int n, int nnz_a, intptr_t descr_a, intptr_t csr_sorted_val_a, intptr_t csr_sorted_row_ptr_a, intptr_t csr_sorted_col_ind_a, float percentage, intptr_t descr_c, intptr_t csr_sorted_val_c, intptr_t csr_sorted_row_ptr_c, intptr_t csr_sorted_col_ind_c, intptr_t info, intptr_t p_buffer)
cpdef csr2csc_ex2(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t csc_val, intptr_t csc_col_ptr, intptr_t csc_row_ind, int val_type, int copy_values, int idx_base, int alg, intptr_t buffer)
cpdef size_t csr2csc_ex2_buffer_size(intptr_t handle, int m, int n, int nnz, intptr_t csr_val, intptr_t csr_row_ptr, intptr_t csr_col_ind, intptr_t csc_val, intptr_t csc_col_ptr, intptr_t csc_row_ind, int val_type, int copy_values, int idx_base, int alg) except? 0
cpdef intptr_t create_sp_vec(int64_t size, int64_t nnz, intptr_t indices, intptr_t values, int idx_type, int idx_base, int value_type) except? 0
cpdef intptr_t create_const_sp_vec(int64_t size, int64_t nnz, intptr_t indices, intptr_t values, int idx_type, int idx_base, int value_type) except? 0
cpdef destroy_sp_vec(intptr_t sp_vec_descr)
cpdef tuple sp_vec_get(intptr_t sp_vec_descr)
cpdef tuple const_sp_vec_get(intptr_t sp_vec_descr)
cpdef int sp_vec_get_index_base(intptr_t sp_vec_descr) except? -1
cpdef intptr_t sp_vec_get_values(intptr_t sp_vec_descr) except? -1
cpdef intptr_t const_sp_vec_get_values(intptr_t sp_vec_descr) except? -1
cpdef sp_vec_set_values(intptr_t sp_vec_descr, intptr_t values)
cpdef intptr_t create_dn_vec(int64_t size, intptr_t values, int value_type) except? 0
cpdef intptr_t create_const_dn_vec(int64_t size, intptr_t values, int value_type) except? 0
cpdef destroy_dn_vec(intptr_t dn_vec_descr)
cpdef tuple dn_vec_get(intptr_t dn_vec_descr)
cpdef tuple const_dn_vec_get(intptr_t dn_vec_descr)
cpdef intptr_t dn_vec_get_values(intptr_t dn_vec_descr) except? -1
cpdef intptr_t const_dn_vec_get_values(intptr_t dn_vec_descr) except? -1
cpdef dn_vec_set_values(intptr_t dn_vec_descr, intptr_t values)
cpdef destroy_sp_mat(intptr_t sp_mat_descr)
cpdef int sp_mat_get_format(intptr_t sp_mat_descr) except? -1
cpdef int sp_mat_get_index_base(intptr_t sp_mat_descr) except? -1
cpdef intptr_t sp_mat_get_values(intptr_t sp_mat_descr) except? -1
cpdef intptr_t const_sp_mat_get_values(intptr_t sp_mat_descr) except? -1
cpdef sp_mat_set_values(intptr_t sp_mat_descr, intptr_t values)
cpdef tuple sp_mat_get_size(intptr_t sp_mat_descr)
cpdef int sp_mat_get_strided_batch(intptr_t sp_mat_descr) except? -1
cpdef coo_set_strided_batch(intptr_t sp_mat_descr, int batch_count, int64_t batch_stride)
cpdef csr_set_strided_batch(intptr_t sp_mat_descr, int batch_count, int64_t offsets_batch_stride, int64_t columns_values_batch_stride)
cpdef get_sp_mat_attribute_dtype(int attr)
cpdef sp_mat_get_attribute(intptr_t sp_mat_descr, int attribute, intptr_t data, size_t data_size)
cpdef sp_mat_set_attribute(intptr_t sp_mat_descr, int attribute, intptr_t data, size_t data_size)
cpdef intptr_t create_csr(int64_t rows, int64_t cols, int64_t nnz, intptr_t csr_row_offsets, intptr_t csr_col_ind, intptr_t csr_values, int csr_row_offsets_type, int csr_col_ind_type, int idx_base, int value_type) except? 0
cpdef intptr_t create_const_csr(int64_t rows, int64_t cols, int64_t nnz, intptr_t csr_row_offsets, intptr_t csr_col_ind, intptr_t csr_values, int csr_row_offsets_type, int csr_col_ind_type, int idx_base, int value_type) except? 0
cpdef intptr_t create_csc(int64_t rows, int64_t cols, int64_t nnz, intptr_t csc_col_offsets, intptr_t csc_row_ind, intptr_t csc_values, int csc_col_offsets_type, int csc_row_ind_type, int idx_base, int value_type) except? 0
cpdef intptr_t create_const_csc(int64_t rows, int64_t cols, int64_t nnz, intptr_t csc_col_offsets, intptr_t csc_row_ind, intptr_t csc_values, int csc_col_offsets_type, int csc_row_ind_type, int idx_base, int value_type) except? 0
cpdef tuple csr_get(intptr_t sp_mat_descr)
cpdef tuple const_csr_get(intptr_t sp_mat_descr)
cpdef tuple csc_get(intptr_t sp_mat_descr)
cpdef tuple const_csc_get(intptr_t sp_mat_descr)
cpdef csr_set_pointers(intptr_t sp_mat_descr, intptr_t csr_row_offsets, intptr_t csr_col_ind, intptr_t csr_values)
cpdef csc_set_pointers(intptr_t sp_mat_descr, intptr_t csc_col_offsets, intptr_t csc_row_ind, intptr_t csc_values)
cpdef intptr_t create_coo(int64_t rows, int64_t cols, int64_t nnz, intptr_t coo_row_ind, intptr_t coo_col_ind, intptr_t coo_values, int coo_idx_type, int idx_base, int value_type) except? 0
cpdef intptr_t create_const_coo(int64_t rows, int64_t cols, int64_t nnz, intptr_t coo_row_ind, intptr_t coo_col_ind, intptr_t coo_values, int coo_idx_type, int idx_base, int value_type) except? 0
cpdef tuple coo_get(intptr_t sp_mat_descr)
cpdef tuple const_coo_get(intptr_t sp_mat_descr)
cpdef coo_set_pointers(intptr_t sp_mat_descr, intptr_t coo_rows, intptr_t coo_columns, intptr_t coo_values)
cpdef intptr_t create_blocked_ell(int64_t rows, int64_t cols, int64_t ell_block_size, int64_t ell_cols, intptr_t ell_col_ind, intptr_t ell_value, int ell_idx_type, int idx_base, int value_type) except? 0
cpdef intptr_t create_const_blocked_ell(int64_t rows, int64_t cols, int64_t ell_block_size, int64_t ell_cols, intptr_t ell_col_ind, intptr_t ell_value, int ell_idx_type, int idx_base, int value_type) except? 0
cpdef tuple blocked_ell_get(intptr_t sp_mat_descr)
cpdef tuple const_blocked_ell_get(intptr_t sp_mat_descr)
cpdef intptr_t create_dn_mat(int64_t rows, int64_t cols, int64_t ld, intptr_t values, int value_type, int order) except? 0
cpdef intptr_t create_const_dn_mat(int64_t rows, int64_t cols, int64_t ld, intptr_t values, int value_type, int order) except? 0
cpdef destroy_dn_mat(intptr_t dn_mat_descr)
cpdef tuple dn_mat_get(intptr_t dn_mat_descr)
cpdef tuple const_dn_mat_get(intptr_t dn_mat_descr)
cpdef intptr_t dn_mat_get_values(intptr_t dn_mat_descr) except? -1
cpdef intptr_t const_dn_mat_get_values(intptr_t dn_mat_descr) except? -1
cpdef dn_mat_set_values(intptr_t dn_mat_descr, intptr_t values)
cpdef dn_mat_set_strided_batch(intptr_t dn_mat_descr, int batch_count, int64_t batch_stride)
cpdef tuple dn_mat_get_strided_batch(intptr_t dn_mat_descr)
cpdef axpby(intptr_t handle, intptr_t alpha, intptr_t vec_x, intptr_t beta, intptr_t vec_y)
cpdef gather(intptr_t handle, intptr_t vec_y, intptr_t vec_x)
cpdef scatter(intptr_t handle, intptr_t vec_x, intptr_t vec_y)
cpdef rot(intptr_t handle, intptr_t c_coeff, intptr_t s_coeff, intptr_t vec_x, intptr_t vec_y)
cpdef size_t sp_vv_buffer_size(intptr_t handle, int op_x, intptr_t vec_x, intptr_t vec_y, intptr_t result, int compute_type) except? 0
cpdef sp_vv(intptr_t handle, int op_x, intptr_t vec_x, intptr_t vec_y, intptr_t result, int compute_type, intptr_t external_buffer)
cpdef size_t sparse_to_dense_buffer_size(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg) except? 0
cpdef sparse_to_dense(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg, intptr_t external_buffer)
cpdef size_t dense_to_sparse_buffer_size(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg) except? 0
cpdef dense_to_sparse_analysis(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg, intptr_t external_buffer)
cpdef dense_to_sparse_convert(intptr_t handle, intptr_t mat_a, intptr_t mat_b, int alg, intptr_t external_buffer)
cpdef sp_mv(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, int compute_type, int alg, intptr_t external_buffer)
cpdef size_t sp_mv_buffer_size(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, int compute_type, int alg) except? 0
cpdef intptr_t sp_sv_create_descr() except? 0
cpdef sp_sv_destroy_descr(intptr_t descr)
cpdef size_t sp_sv_buffer_size(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, int compute_type, int alg, intptr_t spsv_descr) except? 0
cpdef sp_sv_analysis(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, int compute_type, int alg, intptr_t spsv_descr, intptr_t external_buffer)
cpdef sp_sv_solve(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, int compute_type, int alg, intptr_t spsv_descr)
cpdef intptr_t sp_sm_create_descr() except? 0
cpdef sp_sm_destroy_descr(intptr_t descr)
cpdef size_t sp_sm_buffer_size(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spsm_descr) except? 0
cpdef sp_sm_analysis(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spsm_descr, intptr_t external_buffer)
cpdef sp_sm_solve(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spsm_descr)
cpdef size_t sp_mm_buffer_size(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg) except? 0
cpdef sp_mm_preprocess(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t external_buffer)
cpdef sp_mm(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t external_buffer)
cpdef intptr_t sp_gemm_create_descr() except? 0
cpdef sp_gemm_destroy_descr(intptr_t descr)
cpdef size_t sp_gemm_work_estimation(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr, intptr_t external_buffer1) except? 0
cpdef int64_t sp_gemm_get_num_products(intptr_t spgemm_descr) except? -1
cpdef sp_gemm_compute(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr, intptr_t buffer_size2, intptr_t external_buffer2)
cpdef sp_gemm_copy(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr)
cpdef size_t sp_gemm_reuse_work_estimation(intptr_t handle, int op_a, int op_b, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int alg, intptr_t spgemm_descr, intptr_t external_buffer1) except? 0
cpdef tuple sp_gemm_reuse_nnz(intptr_t handle, int op_a, int op_b, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int alg, intptr_t spgemm_descr, intptr_t external_buffer2, intptr_t external_buffer3, intptr_t external_buffer4)
cpdef size_t sp_gemm_reuse_copy(intptr_t handle, int op_a, int op_b, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int alg, intptr_t spgemm_descr, intptr_t external_buffer5) except? 0
cpdef sp_gemm_reuse_compute(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t spgemm_descr)
cpdef sddmm_buffer_size(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t buffer_size)
cpdef sddmm_preprocess(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t external_buffer)
cpdef sddmm(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t mat_b, intptr_t beta, intptr_t mat_c, int compute_type, int alg, intptr_t external_buffer)
cpdef tuple sp_mm_op_create_plan(intptr_t handle, int op_a, int op_b, intptr_t mat_a, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t add_operation_ltoir_buffer, size_t add_operation_buffer_size, intptr_t mul_operation_ltoir_buffer, size_t mul_operation_buffer_size, intptr_t epilogue_ltoir_buffer, size_t epilogue_buffer_size)
cpdef sp_mm_op(intptr_t plan, intptr_t external_buffer)
cpdef sp_mm_op_destroy_plan(intptr_t plan)
cpdef bsr_set_strided_batch(intptr_t sp_mat_descr, int batch_count, int64_t offsets_batch_stride, int64_t columns_batch_stride, int64_t values_batch_stride)
cpdef intptr_t create_bsr(int64_t brows, int64_t bcols, int64_t bnnz, int64_t row_block_size, int64_t col_block_size, intptr_t bsr_row_offsets, intptr_t bsr_col_ind, intptr_t bsr_values, int bsr_row_offsets_type, int bsr_col_ind_type, int idx_base, int value_type, int order) except? 0
cpdef intptr_t create_const_bsr(int64_t brows, int64_t bcols, int64_t bnnz, int64_t row_block_dim, int64_t col_block_dim, intptr_t bsr_row_offsets, intptr_t bsr_col_ind, intptr_t bsr_values, int bsr_row_offsets_type, int bsr_col_ind_type, int idx_base, int value_type, int order) except? 0
cpdef intptr_t create_sliced_ell(int64_t rows, int64_t cols, int64_t nnz, int64_t sell_values_size, int64_t slice_size, intptr_t sell_slice_offsets, intptr_t sell_col_ind, intptr_t sell_values, int sell_slice_offsets_type, int sell_col_ind_type, int idx_base, int value_type) except? 0
cpdef intptr_t create_const_sliced_ell(int64_t rows, int64_t cols, int64_t nnz, int64_t sell_values_size, int64_t slice_size, intptr_t sell_slice_offsets, intptr_t sell_col_ind, intptr_t sell_values, int sell_slice_offsets_type, int sell_col_ind_type, int idx_base, int value_type) except? 0
cpdef sp_sv_update_matrix(intptr_t handle, intptr_t spsv_descr, intptr_t new_values, int update_part)
cpdef sp_mv_preprocess(intptr_t handle, int op_a, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, int compute_type, int alg, intptr_t external_buffer)
cpdef sp_sm_update_matrix(intptr_t handle, intptr_t spsm_descr, intptr_t new_values, int update_part)
cpdef intptr_t sp_mv_op_create_descr(intptr_t handle, int op_a, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, intptr_t vec_z, int compute_type, int alg, intptr_t buffer) except? 0
cpdef sp_mv_op_destroy_descr(intptr_t desc)
cpdef intptr_t sp_mv_op_create_plan(intptr_t handle, intptr_t desc, intptr_t code, size_t code_size) except? 0
cpdef sp_mv_op_destroy_plan(intptr_t plan)
cpdef sp_mv_op_set_global_user_data(intptr_t handle, intptr_t plan, intptr_t global_data_name, intptr_t input_data, size_t data_size)
cpdef sp_mv_op(intptr_t handle, intptr_t plan, intptr_t alpha, intptr_t beta, intptr_t vec_x, intptr_t vec_y, intptr_t vec_z)
cpdef size_t sp_mv_op_buffer_size(intptr_t handle, int op_a, intptr_t mat_a, intptr_t vec_x, intptr_t vec_y, intptr_t vec_z, int compute_type, int alg) except? 0
cpdef intptr_t sp_mv_create_descr() except? 0
cpdef sp_mv_destroy_descr(intptr_t descr)
cpdef get_api_param_dtype(int attr)
cpdef sp_mv_descr_set_param(intptr_t descr, int param, intptr_t data, size_t data_size)
cpdef sp_mv_descr_get_param(intptr_t descr, int param, intptr_t data, size_t data_size)
cpdef sp_mv_generic(intptr_t handle, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, intptr_t vec_z, int compute_type, intptr_t descr)
cpdef size_t sp_mv_generic_buffer_size(intptr_t handle, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, intptr_t vec_z, int compute_type, intptr_t descr) except? 0
cpdef sp_mv_generic_preprocess(intptr_t handle, intptr_t alpha, intptr_t mat_a, intptr_t vec_x, intptr_t beta, intptr_t vec_y, intptr_t vec_z, int compute_type, intptr_t descr)
cpdef sp_mat_get_sizes(intptr_t sp_mat_descr, intptr_t sizes)
cpdef sp_mat_set_pointers(intptr_t sp_mat_descr, intptr_t pointers)
cpdef sp_mat_get_pointers(intptr_t sp_mat_descr, intptr_t pointers)
cpdef intptr_t sp_mat_convert_descr_create() except? 0
cpdef sp_mat_convert_descr_destroy(intptr_t descr)
cpdef size_t sp_mat_convert_buffer_size(intptr_t handle, int op_a, intptr_t source_descr, intptr_t target_descr, int copy_values, int alg, intptr_t convert_descr) except? 0
cpdef sp_mat_convert_analysis(intptr_t handle, int op_a, intptr_t source_descr, intptr_t target_descr, int copy_values, int alg, intptr_t convert_descr, intptr_t external_buffer)
cpdef sp_mat_convert(intptr_t handle, int op_a, intptr_t source_descr, intptr_t target_descr, int copy_values, int alg, intptr_t convert_descr, intptr_t external_buffer)
cpdef intptr_t sp_geam_create_descr() except? 0
cpdef sp_geam_destroy_descr(intptr_t descr)
cpdef size_t sp_geam_buffer_size(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t beta, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spgeam_descr) except? 0
cpdef sp_geam_nnz(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t beta, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spgeam_descr, intptr_t external_buffer)
cpdef sp_geam(intptr_t handle, int op_a, int op_b, intptr_t alpha, intptr_t mat_a, intptr_t beta, intptr_t mat_b, intptr_t mat_c, int compute_type, int alg, intptr_t spgeam_descr, intptr_t external_buffer)
