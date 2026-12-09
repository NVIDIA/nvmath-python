# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 2.5.0 to 2.9.0. Do not modify it directly.
# This layer exposes the C header to Cython as-is.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int32_t,
    int64_t,
    uint32_t,
    uint64_t,
)


# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stddef cimport size_t
from libc.stdint cimport int32_t, int64_t, uint32_t, uint64_t, intptr_t

from ._internal.common_types cimport cudaDataType, cudaDataType_t, cudaStream_t
from nvmath.bindings.cycutensor cimport cutensorStatus_t, cutensorOperator_t, cutensorComputeDescriptor_t, _CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR



###############################################################################
# Types (structs, enums, ...)
###############################################################################

# enums
ctypedef enum cutensorMpAlgo_t "cutensorMpAlgo_t":
    CUTENSORMP_ALGO_DEFAULT "CUTENSORMP_ALGO_DEFAULT" = 0

ctypedef enum cutensorMpPlanAttribute_t "cutensorMpPlanAttribute_t":
    CUTENSORMP_PLAN_REQUIRED_WORKSPACE_DEVICE "CUTENSORMP_PLAN_REQUIRED_WORKSPACE_DEVICE" = 0
    CUTENSORMP_PLAN_REQUIRED_WORKSPACE_HOST "CUTENSORMP_PLAN_REQUIRED_WORKSPACE_HOST" = 1

ctypedef enum cutensorMpTensorDescriptorAttribute_t "cutensorMpTensorDescriptorAttribute_t":
    CUTENSORMP_TENSOR_DESCRIPTOR_NUM_MODES "CUTENSORMP_TENSOR_DESCRIPTOR_NUM_MODES" = 0
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_EXTENT "CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_EXTENT" = 1
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_ELEMENT_STRIDE "CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_ELEMENT_STRIDE" = 2
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_BLOCK_SIZE "CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_BLOCK_SIZE" = 3
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_BLOCK_STRIDE "CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_BLOCK_STRIDE" = 4
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_STORAGE_SIZE "CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_STORAGE_SIZE" = 5


# types
ctypedef void* ncclComm_t 'ncclComm_t'

ctypedef void* cutensorMpHandle_t 'cutensorMpHandle_t'

ctypedef void* cutensorMpTensorDescriptor_t 'cutensorMpTensorDescriptor_t'

ctypedef void* cutensorMpPlanPreference_t 'cutensorMpPlanPreference_t'

ctypedef void* cutensorMpPlan_t 'cutensorMpPlan_t'

ctypedef void* cutensorMpOperationDescriptor_t 'cutensorMpOperationDescriptor_t'

ctypedef void* cutensorMpContractionDescriptor_t 'cutensorMpContractionDescriptor_t'

ctypedef void* cutensorMpContractionPlan_t 'cutensorMpContractionPlan_t'


###############################################################################
# Functions
###############################################################################

cdef cutensorStatus_t cutensorMpCreate(cutensorMpHandle_t* handle, ncclComm_t comm, int local_device_id, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpDestroy(cutensorMpHandle_t handle) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpCreateTensorDescriptor(const cutensorMpHandle_t handle, cutensorMpTensorDescriptor_t* desc, const uint32_t numModes, const int64_t extent[], const int64_t elementStride[], const int64_t blockSize[], const int64_t blockStride[], const int64_t nranksPerMode[], const uint32_t nranks, const int32_t ranks[], const cudaDataType_t dataType) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpDestroyTensorDescriptor(cutensorMpTensorDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpCreateContraction(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descA, const int32_t modesA[], cutensorOperator_t opA, const cutensorMpTensorDescriptor_t descB, const int32_t modesB[], cutensorOperator_t opB, const cutensorMpTensorDescriptor_t descC, const int32_t modesC[], cutensorOperator_t opC, const cutensorMpTensorDescriptor_t descD, const int32_t modesD[], const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpDestroyOperationDescriptor(cutensorMpOperationDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpCreatePlanPreference(const cutensorMpHandle_t handle, cutensorMpPlanPreference_t* pref, const cutensorMpAlgo_t cutensormp_algo, const uint64_t cutensormp_workspace_size_device, const uint64_t cutensormp_workspace_size_host) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpDestroyPlanPreference(cutensorMpPlanPreference_t pref) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpCreatePlan(const cutensorMpHandle_t handle, cutensorMpPlan_t* plan, const cutensorMpOperationDescriptor_t desc, const cutensorMpPlanPreference_t pref) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpDestroyPlan(cutensorMpPlan_t plan) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpPlanGetAttribute(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const cutensorMpPlanAttribute_t attribute, void* buf, const size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpContract(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* alpha, const void* A, const void* B, const void* beta, const void* C, void* D, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpClearOperationCache(cutensorMpHandle_t handle) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpTensorDescriptorGetAttribute(cutensorMpHandle_t handle, cutensorMpTensorDescriptor_t desc, cutensorMpTensorDescriptorAttribute_t attribute, void* buf, size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpCreateRedistribution(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descDst, const int32_t modesDst[], const cutensorMpTensorDescriptor_t descSrc, const int32_t modesSrc[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpCreateUnfolding(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descSrc, const uint32_t numGroups, const int32_t groupModeIndices[], const int64_t groupSize[], const cutensorMpTensorDescriptor_t descDst) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpCreateFolding(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descSrc, const cutensorMpTensorDescriptor_t descDst, const uint32_t numGroups, const int32_t groupModeIndices[], const int64_t groupSize[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpSetStream(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpRedistribute(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, void* dst, const void* src, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpUnfold(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* src, void* dst, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
cdef cutensorStatus_t cutensorMpFold(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* src, void* dst, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil
