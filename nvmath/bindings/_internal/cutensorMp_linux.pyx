# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 2.5.0 to 2.9.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int32_t,
    int64_t,
    intptr_t,
    uint32_t,
    uint64_t,
)

cdef extern from * nogil:
    """
    #if defined(_MSC_VER) && !defined(__clang__)
        #include <intrin.h>
        static __forceinline int atomic_int_load(int *p) {
            int v = *(int volatile *)p; _ReadBarrier(); return v;
        }
        static __forceinline void atomic_int_store(int *p, int v) {
            _WriteBarrier(); *(int volatile *)p = v;
        }
    #elif defined(__cplusplus)
        /* GCC/Clang __atomic builtins work in any C++ standard without headers */
        static inline int atomic_int_load(int *p) {
            return __atomic_load_n(p, __ATOMIC_ACQUIRE);
        }
        static inline void atomic_int_store(int *p, int v) {
            __atomic_store_n(p, v, __ATOMIC_RELEASE);
        }
    #else
        #include <stdatomic.h>
        static inline int atomic_int_load(int *p) {
            return (int)atomic_load_explicit((atomic_int *)p, memory_order_acquire);
        }
        static inline void atomic_int_store(int *p, int v) {
            atomic_store_explicit((atomic_int *)p, v, memory_order_release);
        }
    #endif

    """
    cdef int _cyb_atomic_int_load "atomic_int_load"(int *p) nogil
    cdef void _cyb_atomic_int_store "atomic_int_store"(int *p, int v) nogil

cdef extern from "<dlfcn.h>":
    void* _cyb_dlsym "dlsym"(void*, const char*) nogil
    const void * _cyb_RTLD_DEFAULT "RTLD_DEFAULT"

import threading as _cyb_threading

cdef int _cyb___py_cutensorMp_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .utils import FunctionNotFoundError, NotSupportedError
from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################

cdef void* __cutensorMpCreate = NULL
cdef void* __cutensorMpDestroy = NULL
cdef void* __cutensorMpCreateTensorDescriptor = NULL
cdef void* __cutensorMpDestroyTensorDescriptor = NULL
cdef void* __cutensorMpCreateContraction = NULL
cdef void* __cutensorMpDestroyOperationDescriptor = NULL
cdef void* __cutensorMpCreatePlanPreference = NULL
cdef void* __cutensorMpDestroyPlanPreference = NULL
cdef void* __cutensorMpCreatePlan = NULL
cdef void* __cutensorMpDestroyPlan = NULL
cdef void* __cutensorMpPlanGetAttribute = NULL
cdef void* __cutensorMpContract = NULL
cdef void* __cutensorMpClearOperationCache = NULL
cdef void* __cutensorMpTensorDescriptorGetAttribute = NULL
cdef void* __cutensorMpCreateRedistribution = NULL
cdef void* __cutensorMpCreateUnfolding = NULL
cdef void* __cutensorMpCreateFolding = NULL
cdef void* __cutensorMpSetStream = NULL
cdef void* __cutensorMpRedistribute = NULL
cdef void* __cutensorMpUnfold = NULL
cdef void* __cutensorMpFold = NULL

cdef enum: _cyb_cutensorMp_n_functions = 21
cdef void** _cyb_cutensorMp_slots[_cyb_cutensorMp_n_functions]
cdef const char* _cyb_cutensorMp_names[_cyb_cutensorMp_n_functions]
_cyb_cutensorMp_slots[0] = &__cutensorMpCreate; _cyb_cutensorMp_names[0] = b'cutensorMpCreate'
_cyb_cutensorMp_slots[1] = &__cutensorMpDestroy; _cyb_cutensorMp_names[1] = b'cutensorMpDestroy'
_cyb_cutensorMp_slots[2] = &__cutensorMpCreateTensorDescriptor; _cyb_cutensorMp_names[2] = b'cutensorMpCreateTensorDescriptor'
_cyb_cutensorMp_slots[3] = &__cutensorMpDestroyTensorDescriptor; _cyb_cutensorMp_names[3] = b'cutensorMpDestroyTensorDescriptor'
_cyb_cutensorMp_slots[4] = &__cutensorMpCreateContraction; _cyb_cutensorMp_names[4] = b'cutensorMpCreateContraction'
_cyb_cutensorMp_slots[5] = &__cutensorMpDestroyOperationDescriptor; _cyb_cutensorMp_names[5] = b'cutensorMpDestroyOperationDescriptor'
_cyb_cutensorMp_slots[6] = &__cutensorMpCreatePlanPreference; _cyb_cutensorMp_names[6] = b'cutensorMpCreatePlanPreference'
_cyb_cutensorMp_slots[7] = &__cutensorMpDestroyPlanPreference; _cyb_cutensorMp_names[7] = b'cutensorMpDestroyPlanPreference'
_cyb_cutensorMp_slots[8] = &__cutensorMpCreatePlan; _cyb_cutensorMp_names[8] = b'cutensorMpCreatePlan'
_cyb_cutensorMp_slots[9] = &__cutensorMpDestroyPlan; _cyb_cutensorMp_names[9] = b'cutensorMpDestroyPlan'
_cyb_cutensorMp_slots[10] = &__cutensorMpPlanGetAttribute; _cyb_cutensorMp_names[10] = b'cutensorMpPlanGetAttribute'
_cyb_cutensorMp_slots[11] = &__cutensorMpContract; _cyb_cutensorMp_names[11] = b'cutensorMpContract'
_cyb_cutensorMp_slots[12] = &__cutensorMpClearOperationCache; _cyb_cutensorMp_names[12] = b'cutensorMpClearOperationCache'
_cyb_cutensorMp_slots[13] = &__cutensorMpTensorDescriptorGetAttribute; _cyb_cutensorMp_names[13] = b'cutensorMpTensorDescriptorGetAttribute'
_cyb_cutensorMp_slots[14] = &__cutensorMpCreateRedistribution; _cyb_cutensorMp_names[14] = b'cutensorMpCreateRedistribution'
_cyb_cutensorMp_slots[15] = &__cutensorMpCreateUnfolding; _cyb_cutensorMp_names[15] = b'cutensorMpCreateUnfolding'
_cyb_cutensorMp_slots[16] = &__cutensorMpCreateFolding; _cyb_cutensorMp_names[16] = b'cutensorMpCreateFolding'
_cyb_cutensorMp_slots[17] = &__cutensorMpSetStream; _cyb_cutensorMp_names[17] = b'cutensorMpSetStream'
_cyb_cutensorMp_slots[18] = &__cutensorMpRedistribute; _cyb_cutensorMp_names[18] = b'cutensorMpRedistribute'
_cyb_cutensorMp_slots[19] = &__cutensorMpUnfold; _cyb_cutensorMp_names[19] = b'cutensorMpUnfold'
_cyb_cutensorMp_slots[20] = &__cutensorMpFold; _cyb_cutensorMp_names[20] = b'cutensorMpFold'

cdef int _init_cutensorMp() except -1 nogil:
    global _cyb___py_cutensorMp_init
    cdef void* handle = NULL
    cdef Py_ssize_t i
    with gil, _cyb_symbol_lock:
        if _cyb___py_cutensorMp_init: return 0

        for i in range(_cyb_cutensorMp_n_functions):
            _cyb_cutensorMp_slots[i][0] = _cyb_dlsym(_cyb_RTLD_DEFAULT, _cyb_cutensorMp_names[i])
            if _cyb_cutensorMp_slots[i][0] == NULL:
                if handle == NULL:
                    handle = load_library()
                _cyb_cutensorMp_slots[i][0] = _cyb_dlsym(handle, _cyb_cutensorMp_names[i])

        _cyb_atomic_int_store(<int *>&_cyb___py_cutensorMp_init, 1)
        return 0

cdef inline int _check_or_init_cutensorMp() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_cutensorMp_init):
        return 0

    return _init_cutensorMp()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_cutensorMp()
    cdef dict data = {}
    cdef Py_ssize_t i
    for i in range(_cyb_cutensorMp_n_functions):
        data['__' + _cyb_cutensorMp_names[i].decode()] = <intptr_t>_cyb_cutensorMp_slots[i][0]
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef void* load_library() except* with gil:
    cdef uintptr_t handle = load_nvidia_dynamic_lib("cutensorMp")._handle_uint
    return <void*>handle


###############################################################################
# Wrapper functions
###############################################################################

cdef cutensorStatus_t _cutensorMpCreate(cutensorMpHandle_t* handle, ncclComm_t comm, int local_device_id, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpCreate
    _check_or_init_cutensorMp()
    if __cutensorMpCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpCreate is not found")
    return (<cutensorStatus_t (*)(cutensorMpHandle_t*, ncclComm_t, int, cudaStream_t) noexcept nogil>__cutensorMpCreate)(
        handle, comm, local_device_id, stream)


cdef cutensorStatus_t _cutensorMpDestroy(cutensorMpHandle_t handle) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpDestroy
    _check_or_init_cutensorMp()
    if __cutensorMpDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpDestroy is not found")
    return (<cutensorStatus_t (*)(cutensorMpHandle_t) noexcept nogil>__cutensorMpDestroy)(
        handle)


cdef cutensorStatus_t _cutensorMpCreateTensorDescriptor(const cutensorMpHandle_t handle, cutensorMpTensorDescriptor_t* desc, const uint32_t numModes, const int64_t extent[], const int64_t elementStride[], const int64_t blockSize[], const int64_t blockStride[], const int64_t nranksPerMode[], const uint32_t nranks, const int32_t ranks[], const cudaDataType_t dataType) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpCreateTensorDescriptor
    _check_or_init_cutensorMp()
    if __cutensorMpCreateTensorDescriptor == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpCreateTensorDescriptor is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, cutensorMpTensorDescriptor_t*, const uint32_t, const int64_t*, const int64_t*, const int64_t*, const int64_t*, const int64_t*, const uint32_t, const int32_t*, const cudaDataType_t) noexcept nogil>__cutensorMpCreateTensorDescriptor)(
        handle, desc, numModes, extent, elementStride, blockSize, blockStride, nranksPerMode, nranks, ranks, dataType)


cdef cutensorStatus_t _cutensorMpDestroyTensorDescriptor(cutensorMpTensorDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpDestroyTensorDescriptor
    _check_or_init_cutensorMp()
    if __cutensorMpDestroyTensorDescriptor == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpDestroyTensorDescriptor is not found")
    return (<cutensorStatus_t (*)(cutensorMpTensorDescriptor_t) noexcept nogil>__cutensorMpDestroyTensorDescriptor)(
        desc)


cdef cutensorStatus_t _cutensorMpCreateContraction(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descA, const int32_t modesA[], cutensorOperator_t opA, const cutensorMpTensorDescriptor_t descB, const int32_t modesB[], cutensorOperator_t opB, const cutensorMpTensorDescriptor_t descC, const int32_t modesC[], cutensorOperator_t opC, const cutensorMpTensorDescriptor_t descD, const int32_t modesD[], const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpCreateContraction
    _check_or_init_cutensorMp()
    if __cutensorMpCreateContraction == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpCreateContraction is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, cutensorMpOperationDescriptor_t*, const cutensorMpTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorMpTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorMpTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorMpTensorDescriptor_t, const int32_t*, const cutensorComputeDescriptor_t) noexcept nogil>__cutensorMpCreateContraction)(
        handle, desc, descA, modesA, opA, descB, modesB, opB, descC, modesC, opC, descD, modesD, descCompute)


cdef cutensorStatus_t _cutensorMpDestroyOperationDescriptor(cutensorMpOperationDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpDestroyOperationDescriptor
    _check_or_init_cutensorMp()
    if __cutensorMpDestroyOperationDescriptor == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpDestroyOperationDescriptor is not found")
    return (<cutensorStatus_t (*)(cutensorMpOperationDescriptor_t) noexcept nogil>__cutensorMpDestroyOperationDescriptor)(
        desc)


cdef cutensorStatus_t _cutensorMpCreatePlanPreference(const cutensorMpHandle_t handle, cutensorMpPlanPreference_t* pref, const cutensorMpAlgo_t cutensormp_algo, const uint64_t cutensormp_workspace_size_device, const uint64_t cutensormp_workspace_size_host) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpCreatePlanPreference
    _check_or_init_cutensorMp()
    if __cutensorMpCreatePlanPreference == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpCreatePlanPreference is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, cutensorMpPlanPreference_t*, const cutensorMpAlgo_t, const uint64_t, const uint64_t) noexcept nogil>__cutensorMpCreatePlanPreference)(
        handle, pref, cutensormp_algo, cutensormp_workspace_size_device, cutensormp_workspace_size_host)


cdef cutensorStatus_t _cutensorMpDestroyPlanPreference(cutensorMpPlanPreference_t pref) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpDestroyPlanPreference
    _check_or_init_cutensorMp()
    if __cutensorMpDestroyPlanPreference == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpDestroyPlanPreference is not found")
    return (<cutensorStatus_t (*)(cutensorMpPlanPreference_t) noexcept nogil>__cutensorMpDestroyPlanPreference)(
        pref)


cdef cutensorStatus_t _cutensorMpCreatePlan(const cutensorMpHandle_t handle, cutensorMpPlan_t* plan, const cutensorMpOperationDescriptor_t desc, const cutensorMpPlanPreference_t pref) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpCreatePlan
    _check_or_init_cutensorMp()
    if __cutensorMpCreatePlan == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpCreatePlan is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, cutensorMpPlan_t*, const cutensorMpOperationDescriptor_t, const cutensorMpPlanPreference_t) noexcept nogil>__cutensorMpCreatePlan)(
        handle, plan, desc, pref)


cdef cutensorStatus_t _cutensorMpDestroyPlan(cutensorMpPlan_t plan) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpDestroyPlan
    _check_or_init_cutensorMp()
    if __cutensorMpDestroyPlan == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpDestroyPlan is not found")
    return (<cutensorStatus_t (*)(cutensorMpPlan_t) noexcept nogil>__cutensorMpDestroyPlan)(
        plan)


cdef cutensorStatus_t _cutensorMpPlanGetAttribute(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const cutensorMpPlanAttribute_t attribute, void* buf, const size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpPlanGetAttribute
    _check_or_init_cutensorMp()
    if __cutensorMpPlanGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpPlanGetAttribute is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, const cutensorMpPlan_t, const cutensorMpPlanAttribute_t, void*, const size_t) noexcept nogil>__cutensorMpPlanGetAttribute)(
        handle, plan, attribute, buf, sizeInBytes)


cdef cutensorStatus_t _cutensorMpContract(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* alpha, const void* A, const void* B, const void* beta, const void* C, void* D, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpContract
    _check_or_init_cutensorMp()
    if __cutensorMpContract == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpContract is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, const cutensorMpPlan_t, const void*, const void*, const void*, const void*, const void*, void*, void*, void*) noexcept nogil>__cutensorMpContract)(
        handle, plan, alpha, A, B, beta, C, D, device_workspace, host_workspace)


cdef cutensorStatus_t _cutensorMpClearOperationCache(cutensorMpHandle_t handle) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpClearOperationCache
    _check_or_init_cutensorMp()
    if __cutensorMpClearOperationCache == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpClearOperationCache is not found")
    return (<cutensorStatus_t (*)(cutensorMpHandle_t) noexcept nogil>__cutensorMpClearOperationCache)(
        handle)


cdef cutensorStatus_t _cutensorMpTensorDescriptorGetAttribute(cutensorMpHandle_t handle, cutensorMpTensorDescriptor_t desc, cutensorMpTensorDescriptorAttribute_t attribute, void* buf, size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpTensorDescriptorGetAttribute
    _check_or_init_cutensorMp()
    if __cutensorMpTensorDescriptorGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpTensorDescriptorGetAttribute is not found")
    return (<cutensorStatus_t (*)(cutensorMpHandle_t, cutensorMpTensorDescriptor_t, cutensorMpTensorDescriptorAttribute_t, void*, size_t) noexcept nogil>__cutensorMpTensorDescriptorGetAttribute)(
        handle, desc, attribute, buf, sizeInBytes)


cdef cutensorStatus_t _cutensorMpCreateRedistribution(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descDst, const int32_t modesDst[], const cutensorMpTensorDescriptor_t descSrc, const int32_t modesSrc[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpCreateRedistribution
    _check_or_init_cutensorMp()
    if __cutensorMpCreateRedistribution == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpCreateRedistribution is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, cutensorMpOperationDescriptor_t*, const cutensorMpTensorDescriptor_t, const int32_t*, const cutensorMpTensorDescriptor_t, const int32_t*) noexcept nogil>__cutensorMpCreateRedistribution)(
        handle, desc, descDst, modesDst, descSrc, modesSrc)


cdef cutensorStatus_t _cutensorMpCreateUnfolding(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descSrc, const uint32_t numGroups, const int32_t groupModeIndices[], const int64_t groupSize[], const cutensorMpTensorDescriptor_t descDst) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpCreateUnfolding
    _check_or_init_cutensorMp()
    if __cutensorMpCreateUnfolding == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpCreateUnfolding is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, cutensorMpOperationDescriptor_t*, const cutensorMpTensorDescriptor_t, const uint32_t, const int32_t*, const int64_t*, const cutensorMpTensorDescriptor_t) noexcept nogil>__cutensorMpCreateUnfolding)(
        handle, desc, descSrc, numGroups, groupModeIndices, groupSize, descDst)


cdef cutensorStatus_t _cutensorMpCreateFolding(const cutensorMpHandle_t handle, cutensorMpOperationDescriptor_t* desc, const cutensorMpTensorDescriptor_t descSrc, const cutensorMpTensorDescriptor_t descDst, const uint32_t numGroups, const int32_t groupModeIndices[], const int64_t groupSize[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpCreateFolding
    _check_or_init_cutensorMp()
    if __cutensorMpCreateFolding == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpCreateFolding is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, cutensorMpOperationDescriptor_t*, const cutensorMpTensorDescriptor_t, const cutensorMpTensorDescriptor_t, const uint32_t, const int32_t*, const int64_t*) noexcept nogil>__cutensorMpCreateFolding)(
        handle, desc, descSrc, descDst, numGroups, groupModeIndices, groupSize)


cdef cutensorStatus_t _cutensorMpSetStream(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpSetStream
    _check_or_init_cutensorMp()
    if __cutensorMpSetStream == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpSetStream is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, const cutensorMpPlan_t, const cudaStream_t) noexcept nogil>__cutensorMpSetStream)(
        handle, plan, stream)


cdef cutensorStatus_t _cutensorMpRedistribute(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, void* dst, const void* src, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpRedistribute
    _check_or_init_cutensorMp()
    if __cutensorMpRedistribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpRedistribute is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, const cutensorMpPlan_t, void*, const void*, void*, void*) noexcept nogil>__cutensorMpRedistribute)(
        handle, plan, dst, src, device_workspace, host_workspace)


cdef cutensorStatus_t _cutensorMpUnfold(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* src, void* dst, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpUnfold
    _check_or_init_cutensorMp()
    if __cutensorMpUnfold == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpUnfold is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, const cutensorMpPlan_t, const void*, void*, void*, void*) noexcept nogil>__cutensorMpUnfold)(
        handle, plan, src, dst, device_workspace, host_workspace)


cdef cutensorStatus_t _cutensorMpFold(const cutensorMpHandle_t handle, const cutensorMpPlan_t plan, const void* src, void* dst, void* device_workspace, void* host_workspace) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorMpFold
    _check_or_init_cutensorMp()
    if __cutensorMpFold == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorMpFold is not found")
    return (<cutensorStatus_t (*)(const cutensorMpHandle_t, const cutensorMpPlan_t, const void*, void*, void*, void*) noexcept nogil>__cutensorMpFold)(
        handle, plan, src, dst, device_workspace, host_workspace)
