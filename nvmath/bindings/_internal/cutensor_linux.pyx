# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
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

cdef int _cyb___py_cutensor_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .utils import FunctionNotFoundError, NotSupportedError
from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################

cdef void* __cutensorCreate = NULL
cdef void* __cutensorDestroy = NULL
cdef void* __cutensorHandleResizePlanCache = NULL
cdef void* __cutensorHandleWritePlanCacheToFile = NULL
cdef void* __cutensorHandleReadPlanCacheFromFile = NULL
cdef void* __cutensorWriteKernelCacheToFile = NULL
cdef void* __cutensorReadKernelCacheFromFile = NULL
cdef void* __cutensorCreateTensorDescriptor = NULL
cdef void* __cutensorDestroyTensorDescriptor = NULL
cdef void* __cutensorCreateElementwiseTrinary = NULL
cdef void* __cutensorElementwiseTrinaryExecute = NULL
cdef void* __cutensorCreateElementwiseBinary = NULL
cdef void* __cutensorElementwiseBinaryExecute = NULL
cdef void* __cutensorCreatePermutation = NULL
cdef void* __cutensorPermute = NULL
cdef void* __cutensorCreateContraction = NULL
cdef void* __cutensorDestroyOperationDescriptor = NULL
cdef void* __cutensorOperationDescriptorSetAttribute = NULL
cdef void* __cutensorOperationDescriptorGetAttribute = NULL
cdef void* __cutensorCreatePlanPreference = NULL
cdef void* __cutensorDestroyPlanPreference = NULL
cdef void* __cutensorPlanPreferenceGetAttribute = NULL
cdef void* __cutensorPlanPreferenceSetAttribute = NULL
cdef void* __cutensorPlanGetAttribute = NULL
cdef void* __cutensorEstimateWorkspaceSize = NULL
cdef void* __cutensorCreatePlan = NULL
cdef void* __cutensorDestroyPlan = NULL
cdef void* __cutensorContract = NULL
cdef void* __cutensorCreateReduction = NULL
cdef void* __cutensorReduce = NULL
cdef void* __cutensorCreateContractionTrinary = NULL
cdef void* __cutensorContractTrinary = NULL
cdef void* __cutensorCreateBlockSparseTensorDescriptor = NULL
cdef void* __cutensorDestroyBlockSparseTensorDescriptor = NULL
cdef void* __cutensorCreateBlockSparseContraction = NULL
cdef void* __cutensorBlockSparseContract = NULL
cdef void* __cutensorGetErrorString = NULL
cdef void* __cutensorGetVersion = NULL
cdef void* __cutensorGetCudartVersion = NULL
cdef void* __cutensorLoggerSetCallback = NULL
cdef void* __cutensorLoggerSetFile = NULL
cdef void* __cutensorLoggerOpenFile = NULL
cdef void* __cutensorLoggerSetLevel = NULL
cdef void* __cutensorLoggerSetMask = NULL
cdef void* __cutensorLoggerForceDisable = NULL

cdef enum: _cyb_cutensor_n_functions = 45
cdef void** _cyb_cutensor_slots[_cyb_cutensor_n_functions]
cdef const char* _cyb_cutensor_names[_cyb_cutensor_n_functions]
_cyb_cutensor_slots[0] = &__cutensorCreate; _cyb_cutensor_names[0] = b'cutensorCreate'
_cyb_cutensor_slots[1] = &__cutensorDestroy; _cyb_cutensor_names[1] = b'cutensorDestroy'
_cyb_cutensor_slots[2] = &__cutensorHandleResizePlanCache; _cyb_cutensor_names[2] = b'cutensorHandleResizePlanCache'
_cyb_cutensor_slots[3] = &__cutensorHandleWritePlanCacheToFile; _cyb_cutensor_names[3] = b'cutensorHandleWritePlanCacheToFile'
_cyb_cutensor_slots[4] = &__cutensorHandleReadPlanCacheFromFile; _cyb_cutensor_names[4] = b'cutensorHandleReadPlanCacheFromFile'
_cyb_cutensor_slots[5] = &__cutensorWriteKernelCacheToFile; _cyb_cutensor_names[5] = b'cutensorWriteKernelCacheToFile'
_cyb_cutensor_slots[6] = &__cutensorReadKernelCacheFromFile; _cyb_cutensor_names[6] = b'cutensorReadKernelCacheFromFile'
_cyb_cutensor_slots[7] = &__cutensorCreateTensorDescriptor; _cyb_cutensor_names[7] = b'cutensorCreateTensorDescriptor'
_cyb_cutensor_slots[8] = &__cutensorDestroyTensorDescriptor; _cyb_cutensor_names[8] = b'cutensorDestroyTensorDescriptor'
_cyb_cutensor_slots[9] = &__cutensorCreateElementwiseTrinary; _cyb_cutensor_names[9] = b'cutensorCreateElementwiseTrinary'
_cyb_cutensor_slots[10] = &__cutensorElementwiseTrinaryExecute; _cyb_cutensor_names[10] = b'cutensorElementwiseTrinaryExecute'
_cyb_cutensor_slots[11] = &__cutensorCreateElementwiseBinary; _cyb_cutensor_names[11] = b'cutensorCreateElementwiseBinary'
_cyb_cutensor_slots[12] = &__cutensorElementwiseBinaryExecute; _cyb_cutensor_names[12] = b'cutensorElementwiseBinaryExecute'
_cyb_cutensor_slots[13] = &__cutensorCreatePermutation; _cyb_cutensor_names[13] = b'cutensorCreatePermutation'
_cyb_cutensor_slots[14] = &__cutensorPermute; _cyb_cutensor_names[14] = b'cutensorPermute'
_cyb_cutensor_slots[15] = &__cutensorCreateContraction; _cyb_cutensor_names[15] = b'cutensorCreateContraction'
_cyb_cutensor_slots[16] = &__cutensorDestroyOperationDescriptor; _cyb_cutensor_names[16] = b'cutensorDestroyOperationDescriptor'
_cyb_cutensor_slots[17] = &__cutensorOperationDescriptorSetAttribute; _cyb_cutensor_names[17] = b'cutensorOperationDescriptorSetAttribute'
_cyb_cutensor_slots[18] = &__cutensorOperationDescriptorGetAttribute; _cyb_cutensor_names[18] = b'cutensorOperationDescriptorGetAttribute'
_cyb_cutensor_slots[19] = &__cutensorCreatePlanPreference; _cyb_cutensor_names[19] = b'cutensorCreatePlanPreference'
_cyb_cutensor_slots[20] = &__cutensorDestroyPlanPreference; _cyb_cutensor_names[20] = b'cutensorDestroyPlanPreference'
_cyb_cutensor_slots[21] = &__cutensorPlanPreferenceGetAttribute; _cyb_cutensor_names[21] = b'cutensorPlanPreferenceGetAttribute'
_cyb_cutensor_slots[22] = &__cutensorPlanPreferenceSetAttribute; _cyb_cutensor_names[22] = b'cutensorPlanPreferenceSetAttribute'
_cyb_cutensor_slots[23] = &__cutensorPlanGetAttribute; _cyb_cutensor_names[23] = b'cutensorPlanGetAttribute'
_cyb_cutensor_slots[24] = &__cutensorEstimateWorkspaceSize; _cyb_cutensor_names[24] = b'cutensorEstimateWorkspaceSize'
_cyb_cutensor_slots[25] = &__cutensorCreatePlan; _cyb_cutensor_names[25] = b'cutensorCreatePlan'
_cyb_cutensor_slots[26] = &__cutensorDestroyPlan; _cyb_cutensor_names[26] = b'cutensorDestroyPlan'
_cyb_cutensor_slots[27] = &__cutensorContract; _cyb_cutensor_names[27] = b'cutensorContract'
_cyb_cutensor_slots[28] = &__cutensorCreateReduction; _cyb_cutensor_names[28] = b'cutensorCreateReduction'
_cyb_cutensor_slots[29] = &__cutensorReduce; _cyb_cutensor_names[29] = b'cutensorReduce'
_cyb_cutensor_slots[30] = &__cutensorCreateContractionTrinary; _cyb_cutensor_names[30] = b'cutensorCreateContractionTrinary'
_cyb_cutensor_slots[31] = &__cutensorContractTrinary; _cyb_cutensor_names[31] = b'cutensorContractTrinary'
_cyb_cutensor_slots[32] = &__cutensorCreateBlockSparseTensorDescriptor; _cyb_cutensor_names[32] = b'cutensorCreateBlockSparseTensorDescriptor'
_cyb_cutensor_slots[33] = &__cutensorDestroyBlockSparseTensorDescriptor; _cyb_cutensor_names[33] = b'cutensorDestroyBlockSparseTensorDescriptor'
_cyb_cutensor_slots[34] = &__cutensorCreateBlockSparseContraction; _cyb_cutensor_names[34] = b'cutensorCreateBlockSparseContraction'
_cyb_cutensor_slots[35] = &__cutensorBlockSparseContract; _cyb_cutensor_names[35] = b'cutensorBlockSparseContract'
_cyb_cutensor_slots[36] = &__cutensorGetErrorString; _cyb_cutensor_names[36] = b'cutensorGetErrorString'
_cyb_cutensor_slots[37] = &__cutensorGetVersion; _cyb_cutensor_names[37] = b'cutensorGetVersion'
_cyb_cutensor_slots[38] = &__cutensorGetCudartVersion; _cyb_cutensor_names[38] = b'cutensorGetCudartVersion'
_cyb_cutensor_slots[39] = &__cutensorLoggerSetCallback; _cyb_cutensor_names[39] = b'cutensorLoggerSetCallback'
_cyb_cutensor_slots[40] = &__cutensorLoggerSetFile; _cyb_cutensor_names[40] = b'cutensorLoggerSetFile'
_cyb_cutensor_slots[41] = &__cutensorLoggerOpenFile; _cyb_cutensor_names[41] = b'cutensorLoggerOpenFile'
_cyb_cutensor_slots[42] = &__cutensorLoggerSetLevel; _cyb_cutensor_names[42] = b'cutensorLoggerSetLevel'
_cyb_cutensor_slots[43] = &__cutensorLoggerSetMask; _cyb_cutensor_names[43] = b'cutensorLoggerSetMask'
_cyb_cutensor_slots[44] = &__cutensorLoggerForceDisable; _cyb_cutensor_names[44] = b'cutensorLoggerForceDisable'

cdef int _init_cutensor() except -1 nogil:
    global _cyb___py_cutensor_init
    cdef void* handle = NULL
    cdef Py_ssize_t i
    with gil, _cyb_symbol_lock:
        if _cyb___py_cutensor_init: return 0

        for i in range(_cyb_cutensor_n_functions):
            _cyb_cutensor_slots[i][0] = _cyb_dlsym(_cyb_RTLD_DEFAULT, _cyb_cutensor_names[i])
            if _cyb_cutensor_slots[i][0] == NULL:
                if handle == NULL:
                    handle = load_library()
                _cyb_cutensor_slots[i][0] = _cyb_dlsym(handle, _cyb_cutensor_names[i])

        _cyb_atomic_int_store(<int *>&_cyb___py_cutensor_init, 1)
        return 0

cdef inline int _check_or_init_cutensor() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_cutensor_init):
        return 0

    return _init_cutensor()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_cutensor()
    cdef dict data = {}
    cdef Py_ssize_t i
    for i in range(_cyb_cutensor_n_functions):
        data['__' + _cyb_cutensor_names[i].decode()] = <intptr_t>_cyb_cutensor_slots[i][0]
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef void* load_library() except* with gil:
    cdef uintptr_t handle = load_nvidia_dynamic_lib("cutensor")._handle_uint
    return <void*>handle


###############################################################################
# Wrapper functions
###############################################################################

cdef cutensorStatus_t _cutensorCreate(cutensorHandle_t* handle) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreate
    _check_or_init_cutensor()
    if __cutensorCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreate is not found")
    return (<cutensorStatus_t (*)(cutensorHandle_t*) noexcept nogil>__cutensorCreate)(
        handle)


cdef cutensorStatus_t _cutensorDestroy(cutensorHandle_t handle) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorDestroy
    _check_or_init_cutensor()
    if __cutensorDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorDestroy is not found")
    return (<cutensorStatus_t (*)(cutensorHandle_t) noexcept nogil>__cutensorDestroy)(
        handle)


cdef cutensorStatus_t _cutensorHandleResizePlanCache(cutensorHandle_t handle, const uint32_t numEntries) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorHandleResizePlanCache
    _check_or_init_cutensor()
    if __cutensorHandleResizePlanCache == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorHandleResizePlanCache is not found")
    return (<cutensorStatus_t (*)(cutensorHandle_t, const uint32_t) noexcept nogil>__cutensorHandleResizePlanCache)(
        handle, numEntries)


cdef cutensorStatus_t _cutensorHandleWritePlanCacheToFile(const cutensorHandle_t handle, const char filename[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorHandleWritePlanCacheToFile
    _check_or_init_cutensor()
    if __cutensorHandleWritePlanCacheToFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorHandleWritePlanCacheToFile is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const char*) noexcept nogil>__cutensorHandleWritePlanCacheToFile)(
        handle, filename)


cdef cutensorStatus_t _cutensorHandleReadPlanCacheFromFile(cutensorHandle_t handle, const char filename[], uint32_t* numCachelinesRead) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorHandleReadPlanCacheFromFile
    _check_or_init_cutensor()
    if __cutensorHandleReadPlanCacheFromFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorHandleReadPlanCacheFromFile is not found")
    return (<cutensorStatus_t (*)(cutensorHandle_t, const char*, uint32_t*) noexcept nogil>__cutensorHandleReadPlanCacheFromFile)(
        handle, filename, numCachelinesRead)


cdef cutensorStatus_t _cutensorWriteKernelCacheToFile(const cutensorHandle_t handle, const char filename[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorWriteKernelCacheToFile
    _check_or_init_cutensor()
    if __cutensorWriteKernelCacheToFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorWriteKernelCacheToFile is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const char*) noexcept nogil>__cutensorWriteKernelCacheToFile)(
        handle, filename)


cdef cutensorStatus_t _cutensorReadKernelCacheFromFile(cutensorHandle_t handle, const char filename[]) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorReadKernelCacheFromFile
    _check_or_init_cutensor()
    if __cutensorReadKernelCacheFromFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorReadKernelCacheFromFile is not found")
    return (<cutensorStatus_t (*)(cutensorHandle_t, const char*) noexcept nogil>__cutensorReadKernelCacheFromFile)(
        handle, filename)


cdef cutensorStatus_t _cutensorCreateTensorDescriptor(const cutensorHandle_t handle, cutensorTensorDescriptor_t* desc, const uint32_t numModes, const int64_t extent[], const int64_t stride[], cudaDataType_t dataType, uint32_t alignmentRequirement) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreateTensorDescriptor
    _check_or_init_cutensor()
    if __cutensorCreateTensorDescriptor == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreateTensorDescriptor is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorTensorDescriptor_t*, const uint32_t, const int64_t*, const int64_t*, cudaDataType_t, uint32_t) noexcept nogil>__cutensorCreateTensorDescriptor)(
        handle, desc, numModes, extent, stride, dataType, alignmentRequirement)


cdef cutensorStatus_t _cutensorDestroyTensorDescriptor(cutensorTensorDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorDestroyTensorDescriptor
    _check_or_init_cutensor()
    if __cutensorDestroyTensorDescriptor == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorDestroyTensorDescriptor is not found")
    return (<cutensorStatus_t (*)(cutensorTensorDescriptor_t) noexcept nogil>__cutensorDestroyTensorDescriptor)(
        desc)


cdef cutensorStatus_t _cutensorCreateElementwiseTrinary(const cutensorHandle_t handle, cutensorOperationDescriptor_t* desc, const cutensorTensorDescriptor_t descA, const int32_t modeA[], cutensorOperator_t opA, const cutensorTensorDescriptor_t descB, const int32_t modeB[], cutensorOperator_t opB, const cutensorTensorDescriptor_t descC, const int32_t modeC[], cutensorOperator_t opC, const cutensorTensorDescriptor_t descD, const int32_t modeD[], cutensorOperator_t opAB, cutensorOperator_t opABC, const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreateElementwiseTrinary
    _check_or_init_cutensor()
    if __cutensorCreateElementwiseTrinary == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreateElementwiseTrinary is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t*, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, cutensorOperator_t, const cutensorComputeDescriptor_t) noexcept nogil>__cutensorCreateElementwiseTrinary)(
        handle, desc, descA, modeA, opA, descB, modeB, opB, descC, modeC, opC, descD, modeD, opAB, opABC, descCompute)


cdef cutensorStatus_t _cutensorElementwiseTrinaryExecute(const cutensorHandle_t handle, const cutensorPlan_t plan, const void* alpha, const void* A, const void* beta, const void* B, const void* gamma, const void* C, void* D, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorElementwiseTrinaryExecute
    _check_or_init_cutensor()
    if __cutensorElementwiseTrinaryExecute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorElementwiseTrinaryExecute is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorPlan_t, const void*, const void*, const void*, const void*, const void*, const void*, void*, cudaStream_t) noexcept nogil>__cutensorElementwiseTrinaryExecute)(
        handle, plan, alpha, A, beta, B, gamma, C, D, stream)


cdef cutensorStatus_t _cutensorCreateElementwiseBinary(const cutensorHandle_t handle, cutensorOperationDescriptor_t* desc, const cutensorTensorDescriptor_t descA, const int32_t modeA[], cutensorOperator_t opA, const cutensorTensorDescriptor_t descC, const int32_t modeC[], cutensorOperator_t opC, const cutensorTensorDescriptor_t descD, const int32_t modeD[], cutensorOperator_t opAC, const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreateElementwiseBinary
    _check_or_init_cutensor()
    if __cutensorCreateElementwiseBinary == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreateElementwiseBinary is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t*, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorComputeDescriptor_t) noexcept nogil>__cutensorCreateElementwiseBinary)(
        handle, desc, descA, modeA, opA, descC, modeC, opC, descD, modeD, opAC, descCompute)


cdef cutensorStatus_t _cutensorElementwiseBinaryExecute(const cutensorHandle_t handle, const cutensorPlan_t plan, const void* alpha, const void* A, const void* gamma, const void* C, void* D, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorElementwiseBinaryExecute
    _check_or_init_cutensor()
    if __cutensorElementwiseBinaryExecute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorElementwiseBinaryExecute is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorPlan_t, const void*, const void*, const void*, const void*, void*, cudaStream_t) noexcept nogil>__cutensorElementwiseBinaryExecute)(
        handle, plan, alpha, A, gamma, C, D, stream)


cdef cutensorStatus_t _cutensorCreatePermutation(const cutensorHandle_t handle, cutensorOperationDescriptor_t* desc, const cutensorTensorDescriptor_t descA, const int32_t modeA[], cutensorOperator_t opA, const cutensorTensorDescriptor_t descB, const int32_t modeB[], const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreatePermutation
    _check_or_init_cutensor()
    if __cutensorCreatePermutation == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreatePermutation is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t*, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, const cutensorComputeDescriptor_t) noexcept nogil>__cutensorCreatePermutation)(
        handle, desc, descA, modeA, opA, descB, modeB, descCompute)


cdef cutensorStatus_t _cutensorPermute(const cutensorHandle_t handle, const cutensorPlan_t plan, const void* alpha, const void* A, void* B, const cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorPermute
    _check_or_init_cutensor()
    if __cutensorPermute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorPermute is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorPlan_t, const void*, const void*, void*, const cudaStream_t) noexcept nogil>__cutensorPermute)(
        handle, plan, alpha, A, B, stream)


cdef cutensorStatus_t _cutensorCreateContraction(const cutensorHandle_t handle, cutensorOperationDescriptor_t* desc, const cutensorTensorDescriptor_t descA, const int32_t modeA[], cutensorOperator_t opA, const cutensorTensorDescriptor_t descB, const int32_t modeB[], cutensorOperator_t opB, const cutensorTensorDescriptor_t descC, const int32_t modeC[], cutensorOperator_t opC, const cutensorTensorDescriptor_t descD, const int32_t modeD[], const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreateContraction
    _check_or_init_cutensor()
    if __cutensorCreateContraction == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreateContraction is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t*, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, const cutensorComputeDescriptor_t) noexcept nogil>__cutensorCreateContraction)(
        handle, desc, descA, modeA, opA, descB, modeB, opB, descC, modeC, opC, descD, modeD, descCompute)


cdef cutensorStatus_t _cutensorDestroyOperationDescriptor(cutensorOperationDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorDestroyOperationDescriptor
    _check_or_init_cutensor()
    if __cutensorDestroyOperationDescriptor == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorDestroyOperationDescriptor is not found")
    return (<cutensorStatus_t (*)(cutensorOperationDescriptor_t) noexcept nogil>__cutensorDestroyOperationDescriptor)(
        desc)


cdef cutensorStatus_t _cutensorOperationDescriptorSetAttribute(const cutensorHandle_t handle, cutensorOperationDescriptor_t desc, cutensorOperationDescriptorAttribute_t attr, const void* buf, size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorOperationDescriptorSetAttribute
    _check_or_init_cutensor()
    if __cutensorOperationDescriptorSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorOperationDescriptorSetAttribute is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t, cutensorOperationDescriptorAttribute_t, const void*, size_t) noexcept nogil>__cutensorOperationDescriptorSetAttribute)(
        handle, desc, attr, buf, sizeInBytes)


cdef cutensorStatus_t _cutensorOperationDescriptorGetAttribute(const cutensorHandle_t handle, cutensorOperationDescriptor_t desc, cutensorOperationDescriptorAttribute_t attr, void* buf, size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorOperationDescriptorGetAttribute
    _check_or_init_cutensor()
    if __cutensorOperationDescriptorGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorOperationDescriptorGetAttribute is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t, cutensorOperationDescriptorAttribute_t, void*, size_t) noexcept nogil>__cutensorOperationDescriptorGetAttribute)(
        handle, desc, attr, buf, sizeInBytes)


cdef cutensorStatus_t _cutensorCreatePlanPreference(const cutensorHandle_t handle, cutensorPlanPreference_t* pref, cutensorAlgo_t algo, cutensorJitMode_t jitMode) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreatePlanPreference
    _check_or_init_cutensor()
    if __cutensorCreatePlanPreference == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreatePlanPreference is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorPlanPreference_t*, cutensorAlgo_t, cutensorJitMode_t) noexcept nogil>__cutensorCreatePlanPreference)(
        handle, pref, algo, jitMode)


cdef cutensorStatus_t _cutensorDestroyPlanPreference(cutensorPlanPreference_t pref) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorDestroyPlanPreference
    _check_or_init_cutensor()
    if __cutensorDestroyPlanPreference == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorDestroyPlanPreference is not found")
    return (<cutensorStatus_t (*)(cutensorPlanPreference_t) noexcept nogil>__cutensorDestroyPlanPreference)(
        pref)


cdef cutensorStatus_t _cutensorPlanPreferenceGetAttribute(const cutensorHandle_t handle, cutensorPlanPreference_t pref, cutensorPlanPreferenceAttribute_t attr, void* buf, size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorPlanPreferenceGetAttribute
    _check_or_init_cutensor()
    if __cutensorPlanPreferenceGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorPlanPreferenceGetAttribute is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorPlanPreference_t, cutensorPlanPreferenceAttribute_t, void*, size_t) noexcept nogil>__cutensorPlanPreferenceGetAttribute)(
        handle, pref, attr, buf, sizeInBytes)


cdef cutensorStatus_t _cutensorPlanPreferenceSetAttribute(const cutensorHandle_t handle, cutensorPlanPreference_t pref, cutensorPlanPreferenceAttribute_t attr, const void* buf, size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorPlanPreferenceSetAttribute
    _check_or_init_cutensor()
    if __cutensorPlanPreferenceSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorPlanPreferenceSetAttribute is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorPlanPreference_t, cutensorPlanPreferenceAttribute_t, const void*, size_t) noexcept nogil>__cutensorPlanPreferenceSetAttribute)(
        handle, pref, attr, buf, sizeInBytes)


cdef cutensorStatus_t _cutensorPlanGetAttribute(const cutensorHandle_t handle, const cutensorPlan_t plan, cutensorPlanAttribute_t attr, void* buf, size_t sizeInBytes) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorPlanGetAttribute
    _check_or_init_cutensor()
    if __cutensorPlanGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorPlanGetAttribute is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorPlan_t, cutensorPlanAttribute_t, void*, size_t) noexcept nogil>__cutensorPlanGetAttribute)(
        handle, plan, attr, buf, sizeInBytes)


cdef cutensorStatus_t _cutensorEstimateWorkspaceSize(const cutensorHandle_t handle, const cutensorOperationDescriptor_t desc, const cutensorPlanPreference_t planPref, const cutensorWorksizePreference_t workspacePref, uint64_t* workspaceSizeEstimate) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorEstimateWorkspaceSize
    _check_or_init_cutensor()
    if __cutensorEstimateWorkspaceSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorEstimateWorkspaceSize is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorOperationDescriptor_t, const cutensorPlanPreference_t, const cutensorWorksizePreference_t, uint64_t*) noexcept nogil>__cutensorEstimateWorkspaceSize)(
        handle, desc, planPref, workspacePref, workspaceSizeEstimate)


cdef cutensorStatus_t _cutensorCreatePlan(const cutensorHandle_t handle, cutensorPlan_t* plan, const cutensorOperationDescriptor_t desc, const cutensorPlanPreference_t pref, uint64_t workspaceSizeLimit) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreatePlan
    _check_or_init_cutensor()
    if __cutensorCreatePlan == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreatePlan is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorPlan_t*, const cutensorOperationDescriptor_t, const cutensorPlanPreference_t, uint64_t) noexcept nogil>__cutensorCreatePlan)(
        handle, plan, desc, pref, workspaceSizeLimit)


cdef cutensorStatus_t _cutensorDestroyPlan(cutensorPlan_t plan) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorDestroyPlan
    _check_or_init_cutensor()
    if __cutensorDestroyPlan == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorDestroyPlan is not found")
    return (<cutensorStatus_t (*)(cutensorPlan_t) noexcept nogil>__cutensorDestroyPlan)(
        plan)


cdef cutensorStatus_t _cutensorContract(const cutensorHandle_t handle, const cutensorPlan_t plan, const void* alpha, const void* A, const void* B, const void* beta, const void* C, void* D, void* workspace, uint64_t workspaceSize, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorContract
    _check_or_init_cutensor()
    if __cutensorContract == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorContract is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorPlan_t, const void*, const void*, const void*, const void*, const void*, void*, void*, uint64_t, cudaStream_t) noexcept nogil>__cutensorContract)(
        handle, plan, alpha, A, B, beta, C, D, workspace, workspaceSize, stream)


cdef cutensorStatus_t _cutensorCreateReduction(const cutensorHandle_t handle, cutensorOperationDescriptor_t* desc, const cutensorTensorDescriptor_t descA, const int32_t modeA[], cutensorOperator_t opA, const cutensorTensorDescriptor_t descC, const int32_t modeC[], cutensorOperator_t opC, const cutensorTensorDescriptor_t descD, const int32_t modeD[], cutensorOperator_t opReduce, const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreateReduction
    _check_or_init_cutensor()
    if __cutensorCreateReduction == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreateReduction is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t*, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorComputeDescriptor_t) noexcept nogil>__cutensorCreateReduction)(
        handle, desc, descA, modeA, opA, descC, modeC, opC, descD, modeD, opReduce, descCompute)


cdef cutensorStatus_t _cutensorReduce(const cutensorHandle_t handle, const cutensorPlan_t plan, const void* alpha, const void* A, const void* beta, const void* C, void* D, void* workspace, uint64_t workspaceSize, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorReduce
    _check_or_init_cutensor()
    if __cutensorReduce == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorReduce is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorPlan_t, const void*, const void*, const void*, const void*, void*, void*, uint64_t, cudaStream_t) noexcept nogil>__cutensorReduce)(
        handle, plan, alpha, A, beta, C, D, workspace, workspaceSize, stream)


cdef cutensorStatus_t _cutensorCreateContractionTrinary(const cutensorHandle_t handle, cutensorOperationDescriptor_t* desc, const cutensorTensorDescriptor_t descA, const int32_t modeA[], cutensorOperator_t opA, const cutensorTensorDescriptor_t descB, const int32_t modeB[], cutensorOperator_t opB, const cutensorTensorDescriptor_t descC, const int32_t modeC[], cutensorOperator_t opC, const cutensorTensorDescriptor_t descD, const int32_t modeD[], cutensorOperator_t opD, const cutensorTensorDescriptor_t descE, const int32_t modeE[], const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreateContractionTrinary
    _check_or_init_cutensor()
    if __cutensorCreateContractionTrinary == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreateContractionTrinary is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t*, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorTensorDescriptor_t, const int32_t*, const cutensorComputeDescriptor_t) noexcept nogil>__cutensorCreateContractionTrinary)(
        handle, desc, descA, modeA, opA, descB, modeB, opB, descC, modeC, opC, descD, modeD, opD, descE, modeE, descCompute)


cdef cutensorStatus_t _cutensorContractTrinary(const cutensorHandle_t handle, const cutensorPlan_t plan, const void* alpha, const void* A, const void* B, const void* C, const void* beta, const void* D, void* E, void* workspace, uint64_t workspaceSize, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorContractTrinary
    _check_or_init_cutensor()
    if __cutensorContractTrinary == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorContractTrinary is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorPlan_t, const void*, const void*, const void*, const void*, const void*, const void*, void*, void*, uint64_t, cudaStream_t) noexcept nogil>__cutensorContractTrinary)(
        handle, plan, alpha, A, B, C, beta, D, E, workspace, workspaceSize, stream)


cdef cutensorStatus_t _cutensorCreateBlockSparseTensorDescriptor(cutensorHandle_t handle, cutensorBlockSparseTensorDescriptor_t* desc, const uint32_t numModes, const uint64_t numNonZeroBlocks, const uint32_t numSectionsPerMode[], const int64_t extent[], const int32_t nonZeroCoordinates[], const int64_t stride[], cudaDataType_t dataType) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreateBlockSparseTensorDescriptor
    _check_or_init_cutensor()
    if __cutensorCreateBlockSparseTensorDescriptor == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreateBlockSparseTensorDescriptor is not found")
    return (<cutensorStatus_t (*)(cutensorHandle_t, cutensorBlockSparseTensorDescriptor_t*, const uint32_t, const uint64_t, const uint32_t*, const int64_t*, const int32_t*, const int64_t*, cudaDataType_t) noexcept nogil>__cutensorCreateBlockSparseTensorDescriptor)(
        handle, desc, numModes, numNonZeroBlocks, numSectionsPerMode, extent, nonZeroCoordinates, stride, dataType)


cdef cutensorStatus_t _cutensorDestroyBlockSparseTensorDescriptor(cutensorBlockSparseTensorDescriptor_t desc) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorDestroyBlockSparseTensorDescriptor
    _check_or_init_cutensor()
    if __cutensorDestroyBlockSparseTensorDescriptor == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorDestroyBlockSparseTensorDescriptor is not found")
    return (<cutensorStatus_t (*)(cutensorBlockSparseTensorDescriptor_t) noexcept nogil>__cutensorDestroyBlockSparseTensorDescriptor)(
        desc)


cdef cutensorStatus_t _cutensorCreateBlockSparseContraction(const cutensorHandle_t handle, cutensorOperationDescriptor_t* desc, const cutensorBlockSparseTensorDescriptor_t descA, const int32_t modeA[], cutensorOperator_t opA, const cutensorBlockSparseTensorDescriptor_t descB, const int32_t modeB[], cutensorOperator_t opB, const cutensorBlockSparseTensorDescriptor_t descC, const int32_t modeC[], cutensorOperator_t opC, const cutensorBlockSparseTensorDescriptor_t descD, const int32_t modeD[], const cutensorComputeDescriptor_t descCompute) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorCreateBlockSparseContraction
    _check_or_init_cutensor()
    if __cutensorCreateBlockSparseContraction == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorCreateBlockSparseContraction is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, cutensorOperationDescriptor_t*, const cutensorBlockSparseTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorBlockSparseTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorBlockSparseTensorDescriptor_t, const int32_t*, cutensorOperator_t, const cutensorBlockSparseTensorDescriptor_t, const int32_t*, const cutensorComputeDescriptor_t) noexcept nogil>__cutensorCreateBlockSparseContraction)(
        handle, desc, descA, modeA, opA, descB, modeB, opB, descC, modeC, opC, descD, modeD, descCompute)


cdef cutensorStatus_t _cutensorBlockSparseContract(const cutensorHandle_t handle, const cutensorPlan_t plan, const void* alpha, const void* const A[], const void* const B[], const void* beta, const void* const C[], void* const D[], void* workspace, uint64_t workspaceSize, cudaStream_t stream) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorBlockSparseContract
    _check_or_init_cutensor()
    if __cutensorBlockSparseContract == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorBlockSparseContract is not found")
    return (<cutensorStatus_t (*)(const cutensorHandle_t, const cutensorPlan_t, const void*, const void* const*, const void* const*, const void*, const void* const*, void* const*, void*, uint64_t, cudaStream_t) noexcept nogil>__cutensorBlockSparseContract)(
        handle, plan, alpha, A, B, beta, C, D, workspace, workspaceSize, stream)


cdef const char* _cutensorGetErrorString(const cutensorStatus_t error) except?NULL nogil:
    global __cutensorGetErrorString
    _check_or_init_cutensor()
    if __cutensorGetErrorString == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorGetErrorString is not found")
    return (<const char* (*)(const cutensorStatus_t) noexcept nogil>__cutensorGetErrorString)(
        error)


cdef size_t _cutensorGetVersion() except?0 nogil:
    global __cutensorGetVersion
    _check_or_init_cutensor()
    if __cutensorGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorGetVersion is not found")
    return (<size_t (*)() noexcept nogil>__cutensorGetVersion)(
        )


cdef size_t _cutensorGetCudartVersion() except?0 nogil:
    global __cutensorGetCudartVersion
    _check_or_init_cutensor()
    if __cutensorGetCudartVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorGetCudartVersion is not found")
    return (<size_t (*)() noexcept nogil>__cutensorGetCudartVersion)(
        )


cdef cutensorStatus_t _cutensorLoggerSetCallback(cutensorLoggerCallback_t callback) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorLoggerSetCallback
    _check_or_init_cutensor()
    if __cutensorLoggerSetCallback == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorLoggerSetCallback is not found")
    return (<cutensorStatus_t (*)(cutensorLoggerCallback_t) noexcept nogil>__cutensorLoggerSetCallback)(
        callback)


cdef cutensorStatus_t _cutensorLoggerSetFile(FILE* file) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorLoggerSetFile
    _check_or_init_cutensor()
    if __cutensorLoggerSetFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorLoggerSetFile is not found")
    return (<cutensorStatus_t (*)(FILE*) noexcept nogil>__cutensorLoggerSetFile)(
        file)


cdef cutensorStatus_t _cutensorLoggerOpenFile(const char* logFile) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorLoggerOpenFile
    _check_or_init_cutensor()
    if __cutensorLoggerOpenFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorLoggerOpenFile is not found")
    return (<cutensorStatus_t (*)(const char*) noexcept nogil>__cutensorLoggerOpenFile)(
        logFile)


cdef cutensorStatus_t _cutensorLoggerSetLevel(int32_t level) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorLoggerSetLevel
    _check_or_init_cutensor()
    if __cutensorLoggerSetLevel == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorLoggerSetLevel is not found")
    return (<cutensorStatus_t (*)(int32_t) noexcept nogil>__cutensorLoggerSetLevel)(
        level)


cdef cutensorStatus_t _cutensorLoggerSetMask(int32_t mask) except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorLoggerSetMask
    _check_or_init_cutensor()
    if __cutensorLoggerSetMask == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorLoggerSetMask is not found")
    return (<cutensorStatus_t (*)(int32_t) noexcept nogil>__cutensorLoggerSetMask)(
        mask)


cdef cutensorStatus_t _cutensorLoggerForceDisable() except?_CUTENSORSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cutensorLoggerForceDisable
    _check_or_init_cutensor()
    if __cutensorLoggerForceDisable == NULL:
        with gil:
            raise FunctionNotFoundError("function cutensorLoggerForceDisable is not found")
    return (<cutensorStatus_t (*)() noexcept nogil>__cutensorLoggerForceDisable)(
        )
