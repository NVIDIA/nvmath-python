# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 2.5.0 to 2.9.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int32_t,
    int64_t,
    uint32_t,
    uint64_t,
)


# <<<< END OF PREAMBLE CONTENT >>>>

from ._internal cimport cutensorMp as _cutensorMp


###############################################################################
# Wrapper functions
###############################################################################

cdef cutensorStatus_t cutensorMpCreate(cutensorMpHandle_t* handle, ncclComm_t comm, int local_device_id, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpCreate(handle, comm, local_device_id, stream)


cdef cutensorStatus_t cutensorMpDestroy(cutensorMpHandle_t handle) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpDestroy(handle)


cdef cutensorStatus_t cutensorMpCreateTensorDescriptor(const cutensorMpHandle_t handle, cutensorMpTensorDescriptor_t* desc, const uint32_t numModes, const int64_t extent[], const int64_t elementStride[], const int64_t blockSize[], const int64_t blockStride[], const int64_t nranksPerMode[], const uint32_t nranks, const int32_t ranks[], const cudaDataType_t dataType) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpCreateTensorDescriptor(handle, desc, numModes, extent, elementStride, blockSize, blockStride, nranksPerMode, nranks, ranks, dataType)


cdef cutensorStatus_t cutensorMpDestroyTensorDescriptor(cutensorMpTensorDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpDestroyTensorDescriptor(desc)


cdef cutensorStatus_t cutensorMpCreateContraction(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descA, const int32_t modesA[], cutensorOperator_t opA, const cutensorMpTensorDescriptor_t descB, const int32_t modesB[], cutensorOperator_t opB, const cutensorMpTensorDescriptor_t descC, const int32_t modesC[], cutensorOperator_t opC, const cutensorMpTensorDescriptor_t descD, const int32_t modesD[], const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpCreateContraction(handle, desc, descA, modesA, opA, descB, modesB, opB, descC, modesC, opC, descD, modesD, descCompute)


cdef cutensorStatus_t cutensorMpDestroyOperationDescriptor(cutensorMpOperationDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpDestroyOperationDescriptor(desc)


cdef cutensorStatus_t cutensorMpCreatePlanPreference(const cutensorMpHandle_t handle, cutensorMpPlanPreference_t* pref, const cutensorMpAlgo_t cutensormp_algo, const uint64_t cutensormp_workspace_size_device, const uint64_t cutensormp_workspace_size_host) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpCreatePlanPreference(handle, pref, cutensormp_algo, cutensormp_workspace_size_device, cutensormp_workspace_size_host)


cdef cutensorStatus_t cutensorMpDestroyPlanPreference(cutensorMpPlanPreference_t pref) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpDestroyPlanPreference(pref)


cdef cutensorStatus_t cutensorMpCreatePlan(const cutensorMpHandle_t handle, cutensorMpPlan_t* plan, const cutensorMpOperationDescriptor_t desc, const cutensorMpPlanPreference_t pref) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpCreatePlan(handle, plan, desc, pref)


cdef cutensorStatus_t cutensorMpDestroyPlan(cutensorMpPlan_t plan) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpDestroyPlan(plan)


cdef cutensorStatus_t cutensorMpPlanGetAttribute(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const cutensorMpPlanAttribute_t attribute, void* buf, const size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpPlanGetAttribute(handle, plan, attribute, buf, sizeInBytes)


cdef cutensorStatus_t cutensorMpContract(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* alpha, const void* A, const void* B, const void* beta, const void* C, void* D, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpContract(handle, plan, alpha, A, B, beta, C, D, device_workspace, host_workspace)


cdef cutensorStatus_t cutensorMpClearOperationCache(cutensorMpHandle_t handle) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpClearOperationCache(handle)


cdef cutensorStatus_t cutensorMpTensorDescriptorGetAttribute(cutensorMpHandle_t handle, cutensorMpTensorDescriptor_t desc, cutensorMpTensorDescriptorAttribute_t attribute, void* buf, size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpTensorDescriptorGetAttribute(handle, desc, attribute, buf, sizeInBytes)


cdef cutensorStatus_t cutensorMpCreateRedistribution(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descDst, const int32_t modesDst[], const cutensorMpTensorDescriptor_t descSrc, const int32_t modesSrc[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpCreateRedistribution(handle, desc, descDst, modesDst, descSrc, modesSrc)


cdef cutensorStatus_t cutensorMpCreateUnfolding(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descSrc, const uint32_t numGroups, const int32_t groupModeIndices[], const int64_t groupSize[], const cutensorMpTensorDescriptor_t descDst) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpCreateUnfolding(handle, desc, descSrc, numGroups, groupModeIndices, groupSize, descDst)


cdef cutensorStatus_t cutensorMpCreateFolding(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descSrc, const cutensorMpTensorDescriptor_t descDst, const uint32_t numGroups, const int32_t groupModeIndices[], const int64_t groupSize[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpCreateFolding(handle, desc, descSrc, descDst, numGroups, groupModeIndices, groupSize)


cdef cutensorStatus_t cutensorMpSetStream(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpSetStream(handle, plan, stream)


cdef cutensorStatus_t cutensorMpRedistribute(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, void* dst, const void* src, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpRedistribute(handle, plan, dst, src, device_workspace, host_workspace)


cdef cutensorStatus_t cutensorMpUnfold(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* src, void* dst, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpUnfold(handle, plan, src, dst, device_workspace, host_workspace)


cdef cutensorStatus_t cutensorMpFold(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* src, void* dst, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    return _cutensorMp._cutensorMpFold(handle, plan, src, dst, device_workspace, host_workspace)
