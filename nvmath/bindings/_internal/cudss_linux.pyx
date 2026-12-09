# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 1.0.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int64_t,
    intptr_t,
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

cdef int _cyb___py_cudss_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .utils import FunctionNotFoundError, NotSupportedError
from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################

cdef void* __cudssConfigSet = NULL
cdef void* __cudssConfigGet = NULL
cdef void* __cudssDataSet = NULL
cdef void* __cudssDataGet = NULL
cdef void* __cudssExecute = NULL
cdef void* __cudssSetStream = NULL
cdef void* __cudssSetMgStreams = NULL
cdef void* __cudssSetCommLayer = NULL
cdef void* __cudssSetThreadingLayer = NULL
cdef void* __cudssSetJitCacheDir = NULL
cdef void* __cudssConfigCreate = NULL
cdef void* __cudssConfigDestroy = NULL
cdef void* __cudssDataCreate = NULL
cdef void* __cudssDataDestroy = NULL
cdef void* __cudssCreate = NULL
cdef void* __cudssCreateMg = NULL
cdef void* __cudssDestroy = NULL
cdef void* __cudssGetProperty = NULL
cdef void* __cudssMatrixCreateDn = NULL
cdef void* __cudssMatrixCreateCsr = NULL
cdef void* __cudssMatrixCreateBatchDn = NULL
cdef void* __cudssMatrixCreateBatchCsr = NULL
cdef void* __cudssMatrixDestroy = NULL
cdef void* __cudssMatrixGetDn = NULL
cdef void* __cudssMatrixGetCsr = NULL
cdef void* __cudssMatrixSetValues = NULL
cdef void* __cudssMatrixSetCsrPointers = NULL
cdef void* __cudssMatrixGetBatchDn = NULL
cdef void* __cudssMatrixGetBatchCsr = NULL
cdef void* __cudssMatrixSetBatchValues = NULL
cdef void* __cudssMatrixSetBatchCsrPointers = NULL
cdef void* __cudssMatrixGetFormat = NULL
cdef void* __cudssMatrixSetDistributionRow1d = NULL
cdef void* __cudssMatrixGetDistributionRow1d = NULL
cdef void* __cudssGetDeviceMemHandler = NULL
cdef void* __cudssSetDeviceMemHandler = NULL
cdef void* __cudssGetPinnedMemHandler = NULL
cdef void* __cudssSetPinnedMemHandler = NULL
cdef void* __cudssLoggerSetCallback = NULL
cdef void* __cudssLoggerSetFile = NULL
cdef void* __cudssLoggerOpenFile = NULL
cdef void* __cudssLoggerSetLevel = NULL
cdef void* __cudssLoggerSetMask = NULL
cdef void* __cudssLoggerForceDisable = NULL

cdef enum: _cyb_cudss_n_functions = 44
cdef void** _cyb_cudss_slots[_cyb_cudss_n_functions]
cdef const char* _cyb_cudss_names[_cyb_cudss_n_functions]
_cyb_cudss_slots[0] = &__cudssConfigSet; _cyb_cudss_names[0] = b'cudssConfigSet'
_cyb_cudss_slots[1] = &__cudssConfigGet; _cyb_cudss_names[1] = b'cudssConfigGet'
_cyb_cudss_slots[2] = &__cudssDataSet; _cyb_cudss_names[2] = b'cudssDataSet'
_cyb_cudss_slots[3] = &__cudssDataGet; _cyb_cudss_names[3] = b'cudssDataGet'
_cyb_cudss_slots[4] = &__cudssExecute; _cyb_cudss_names[4] = b'cudssExecute'
_cyb_cudss_slots[5] = &__cudssSetStream; _cyb_cudss_names[5] = b'cudssSetStream'
_cyb_cudss_slots[6] = &__cudssSetMgStreams; _cyb_cudss_names[6] = b'cudssSetMgStreams'
_cyb_cudss_slots[7] = &__cudssSetCommLayer; _cyb_cudss_names[7] = b'cudssSetCommLayer'
_cyb_cudss_slots[8] = &__cudssSetThreadingLayer; _cyb_cudss_names[8] = b'cudssSetThreadingLayer'
_cyb_cudss_slots[9] = &__cudssSetJitCacheDir; _cyb_cudss_names[9] = b'cudssSetJitCacheDir'
_cyb_cudss_slots[10] = &__cudssConfigCreate; _cyb_cudss_names[10] = b'cudssConfigCreate'
_cyb_cudss_slots[11] = &__cudssConfigDestroy; _cyb_cudss_names[11] = b'cudssConfigDestroy'
_cyb_cudss_slots[12] = &__cudssDataCreate; _cyb_cudss_names[12] = b'cudssDataCreate'
_cyb_cudss_slots[13] = &__cudssDataDestroy; _cyb_cudss_names[13] = b'cudssDataDestroy'
_cyb_cudss_slots[14] = &__cudssCreate; _cyb_cudss_names[14] = b'cudssCreate'
_cyb_cudss_slots[15] = &__cudssCreateMg; _cyb_cudss_names[15] = b'cudssCreateMg'
_cyb_cudss_slots[16] = &__cudssDestroy; _cyb_cudss_names[16] = b'cudssDestroy'
_cyb_cudss_slots[17] = &__cudssGetProperty; _cyb_cudss_names[17] = b'cudssGetProperty'
_cyb_cudss_slots[18] = &__cudssMatrixCreateDn; _cyb_cudss_names[18] = b'cudssMatrixCreateDn'
_cyb_cudss_slots[19] = &__cudssMatrixCreateCsr; _cyb_cudss_names[19] = b'cudssMatrixCreateCsr'
_cyb_cudss_slots[20] = &__cudssMatrixCreateBatchDn; _cyb_cudss_names[20] = b'cudssMatrixCreateBatchDn'
_cyb_cudss_slots[21] = &__cudssMatrixCreateBatchCsr; _cyb_cudss_names[21] = b'cudssMatrixCreateBatchCsr'
_cyb_cudss_slots[22] = &__cudssMatrixDestroy; _cyb_cudss_names[22] = b'cudssMatrixDestroy'
_cyb_cudss_slots[23] = &__cudssMatrixGetDn; _cyb_cudss_names[23] = b'cudssMatrixGetDn'
_cyb_cudss_slots[24] = &__cudssMatrixGetCsr; _cyb_cudss_names[24] = b'cudssMatrixGetCsr'
_cyb_cudss_slots[25] = &__cudssMatrixSetValues; _cyb_cudss_names[25] = b'cudssMatrixSetValues'
_cyb_cudss_slots[26] = &__cudssMatrixSetCsrPointers; _cyb_cudss_names[26] = b'cudssMatrixSetCsrPointers'
_cyb_cudss_slots[27] = &__cudssMatrixGetBatchDn; _cyb_cudss_names[27] = b'cudssMatrixGetBatchDn'
_cyb_cudss_slots[28] = &__cudssMatrixGetBatchCsr; _cyb_cudss_names[28] = b'cudssMatrixGetBatchCsr'
_cyb_cudss_slots[29] = &__cudssMatrixSetBatchValues; _cyb_cudss_names[29] = b'cudssMatrixSetBatchValues'
_cyb_cudss_slots[30] = &__cudssMatrixSetBatchCsrPointers; _cyb_cudss_names[30] = b'cudssMatrixSetBatchCsrPointers'
_cyb_cudss_slots[31] = &__cudssMatrixGetFormat; _cyb_cudss_names[31] = b'cudssMatrixGetFormat'
_cyb_cudss_slots[32] = &__cudssMatrixSetDistributionRow1d; _cyb_cudss_names[32] = b'cudssMatrixSetDistributionRow1d'
_cyb_cudss_slots[33] = &__cudssMatrixGetDistributionRow1d; _cyb_cudss_names[33] = b'cudssMatrixGetDistributionRow1d'
_cyb_cudss_slots[34] = &__cudssGetDeviceMemHandler; _cyb_cudss_names[34] = b'cudssGetDeviceMemHandler'
_cyb_cudss_slots[35] = &__cudssSetDeviceMemHandler; _cyb_cudss_names[35] = b'cudssSetDeviceMemHandler'
_cyb_cudss_slots[36] = &__cudssGetPinnedMemHandler; _cyb_cudss_names[36] = b'cudssGetPinnedMemHandler'
_cyb_cudss_slots[37] = &__cudssSetPinnedMemHandler; _cyb_cudss_names[37] = b'cudssSetPinnedMemHandler'
_cyb_cudss_slots[38] = &__cudssLoggerSetCallback; _cyb_cudss_names[38] = b'cudssLoggerSetCallback'
_cyb_cudss_slots[39] = &__cudssLoggerSetFile; _cyb_cudss_names[39] = b'cudssLoggerSetFile'
_cyb_cudss_slots[40] = &__cudssLoggerOpenFile; _cyb_cudss_names[40] = b'cudssLoggerOpenFile'
_cyb_cudss_slots[41] = &__cudssLoggerSetLevel; _cyb_cudss_names[41] = b'cudssLoggerSetLevel'
_cyb_cudss_slots[42] = &__cudssLoggerSetMask; _cyb_cudss_names[42] = b'cudssLoggerSetMask'
_cyb_cudss_slots[43] = &__cudssLoggerForceDisable; _cyb_cudss_names[43] = b'cudssLoggerForceDisable'

cdef int _init_cudss() except -1 nogil:
    global _cyb___py_cudss_init
    cdef void* handle = NULL
    cdef Py_ssize_t i
    with gil, _cyb_symbol_lock:
        if _cyb___py_cudss_init: return 0

        for i in range(_cyb_cudss_n_functions):
            _cyb_cudss_slots[i][0] = _cyb_dlsym(_cyb_RTLD_DEFAULT, _cyb_cudss_names[i])
            if _cyb_cudss_slots[i][0] == NULL:
                if handle == NULL:
                    handle = load_library()
                _cyb_cudss_slots[i][0] = _cyb_dlsym(handle, _cyb_cudss_names[i])

        _cyb_atomic_int_store(<int *>&_cyb___py_cudss_init, 1)
        return 0

cdef inline int _check_or_init_cudss() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_cudss_init):
        return 0

    return _init_cudss()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_cudss()
    cdef dict data = {}
    cdef Py_ssize_t i
    for i in range(_cyb_cudss_n_functions):
        data['__' + _cyb_cudss_names[i].decode()] = <intptr_t>_cyb_cudss_slots[i][0]
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef void* load_library() except* with gil:
    cdef uintptr_t handle = load_nvidia_dynamic_lib("cudss")._handle_uint
    return <void*>handle


###############################################################################
# Wrapper functions
###############################################################################

cdef cudssStatus_t _cudssConfigSet(cudssConfig_t config, cudssConfigParam_t param, const void* value, size_t sizeInBytes) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssConfigSet
    _check_or_init_cudss()
    if __cudssConfigSet == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssConfigSet is not found")
    return (<cudssStatus_t (*)(cudssConfig_t, cudssConfigParam_t, const void*, size_t) noexcept nogil>__cudssConfigSet)(
        config, param, value, sizeInBytes)


cdef cudssStatus_t _cudssConfigGet(const cudssConfig_t config, cudssConfigParam_t param, void* value, size_t sizeInBytes, size_t* sizeWritten) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssConfigGet
    _check_or_init_cudss()
    if __cudssConfigGet == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssConfigGet is not found")
    return (<cudssStatus_t (*)(const cudssConfig_t, cudssConfigParam_t, void*, size_t, size_t*) noexcept nogil>__cudssConfigGet)(
        config, param, value, sizeInBytes, sizeWritten)


cdef cudssStatus_t _cudssDataSet(const cudssHandle_t handle, cudssData_t data, cudssDataParam_t param, const void* value, size_t sizeInBytes) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssDataSet
    _check_or_init_cudss()
    if __cudssDataSet == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssDataSet is not found")
    return (<cudssStatus_t (*)(const cudssHandle_t, cudssData_t, cudssDataParam_t, const void*, size_t) noexcept nogil>__cudssDataSet)(
        handle, data, param, value, sizeInBytes)


cdef cudssStatus_t _cudssDataGet(const cudssHandle_t handle, const cudssData_t data, cudssDataParam_t param, void* value, size_t sizeInBytes, size_t* sizeWritten) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssDataGet
    _check_or_init_cudss()
    if __cudssDataGet == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssDataGet is not found")
    return (<cudssStatus_t (*)(const cudssHandle_t, const cudssData_t, cudssDataParam_t, void*, size_t, size_t*) noexcept nogil>__cudssDataGet)(
        handle, data, param, value, sizeInBytes, sizeWritten)


cdef cudssStatus_t _cudssExecute(cudssHandle_t handle, int phase, const cudssConfig_t config, cudssData_t data, const cudssMatrix_t inputMatrix, cudssMatrix_t solution, const cudssMatrix_t rhs) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssExecute
    _check_or_init_cudss()
    if __cudssExecute == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssExecute is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, int, const cudssConfig_t, cudssData_t, const cudssMatrix_t, cudssMatrix_t, const cudssMatrix_t) noexcept nogil>__cudssExecute)(
        handle, phase, config, data, inputMatrix, solution, rhs)


cdef cudssStatus_t _cudssSetStream(cudssHandle_t handle, cudaStream_t stream) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssSetStream
    _check_or_init_cudss()
    if __cudssSetStream == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssSetStream is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, cudaStream_t) noexcept nogil>__cudssSetStream)(
        handle, stream)


cdef cudssStatus_t _cudssSetMgStreams(cudssHandle_t handle, const cudaStream_t* streams, int stream_count) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssSetMgStreams
    _check_or_init_cudss()
    if __cudssSetMgStreams == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssSetMgStreams is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, const cudaStream_t*, int) noexcept nogil>__cudssSetMgStreams)(
        handle, streams, stream_count)


cdef cudssStatus_t _cudssSetCommLayer(cudssHandle_t handle, const char* commLibFileName) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssSetCommLayer
    _check_or_init_cudss()
    if __cudssSetCommLayer == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssSetCommLayer is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, const char*) noexcept nogil>__cudssSetCommLayer)(
        handle, commLibFileName)


cdef cudssStatus_t _cudssSetThreadingLayer(cudssHandle_t handle, const char* thrLibFileName) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssSetThreadingLayer
    _check_or_init_cudss()
    if __cudssSetThreadingLayer == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssSetThreadingLayer is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, const char*) noexcept nogil>__cudssSetThreadingLayer)(
        handle, thrLibFileName)


cdef cudssStatus_t _cudssSetJitCacheDir(cudssHandle_t handle, const char* cacheDir) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssSetJitCacheDir
    _check_or_init_cudss()
    if __cudssSetJitCacheDir == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssSetJitCacheDir is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, const char*) noexcept nogil>__cudssSetJitCacheDir)(
        handle, cacheDir)


cdef cudssStatus_t _cudssConfigCreate(cudssConfig_t* config) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssConfigCreate
    _check_or_init_cudss()
    if __cudssConfigCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssConfigCreate is not found")
    return (<cudssStatus_t (*)(cudssConfig_t*) noexcept nogil>__cudssConfigCreate)(
        config)


cdef cudssStatus_t _cudssConfigDestroy(cudssConfig_t config) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssConfigDestroy
    _check_or_init_cudss()
    if __cudssConfigDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssConfigDestroy is not found")
    return (<cudssStatus_t (*)(cudssConfig_t) noexcept nogil>__cudssConfigDestroy)(
        config)


cdef cudssStatus_t _cudssDataCreate(const cudssHandle_t handle, cudssData_t* data) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssDataCreate
    _check_or_init_cudss()
    if __cudssDataCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssDataCreate is not found")
    return (<cudssStatus_t (*)(const cudssHandle_t, cudssData_t*) noexcept nogil>__cudssDataCreate)(
        handle, data)


cdef cudssStatus_t _cudssDataDestroy(cudssHandle_t handle, cudssData_t data) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssDataDestroy
    _check_or_init_cudss()
    if __cudssDataDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssDataDestroy is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, cudssData_t) noexcept nogil>__cudssDataDestroy)(
        handle, data)


cdef cudssStatus_t _cudssCreate(cudssHandle_t* handle) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssCreate
    _check_or_init_cudss()
    if __cudssCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssCreate is not found")
    return (<cudssStatus_t (*)(cudssHandle_t*) noexcept nogil>__cudssCreate)(
        handle)


cdef cudssStatus_t _cudssCreateMg(cudssHandle_t* handle, int device_count, const int* device_indices) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssCreateMg
    _check_or_init_cudss()
    if __cudssCreateMg == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssCreateMg is not found")
    return (<cudssStatus_t (*)(cudssHandle_t*, int, const int*) noexcept nogil>__cudssCreateMg)(
        handle, device_count, device_indices)


cdef cudssStatus_t _cudssDestroy(cudssHandle_t handle) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssDestroy
    _check_or_init_cudss()
    if __cudssDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssDestroy is not found")
    return (<cudssStatus_t (*)(cudssHandle_t) noexcept nogil>__cudssDestroy)(
        handle)


cdef cudssStatus_t _cudssGetProperty(libraryPropertyType propertyType, int* value) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssGetProperty
    _check_or_init_cudss()
    if __cudssGetProperty == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssGetProperty is not found")
    return (<cudssStatus_t (*)(libraryPropertyType, int*) noexcept nogil>__cudssGetProperty)(
        propertyType, value)


cdef cudssStatus_t _cudssMatrixCreateDn(cudssMatrix_t* matrix, int64_t nrows, int64_t ncols, int64_t ld, const void* values, cudaDataType_t valueType, cudssLayout_t layout) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixCreateDn
    _check_or_init_cudss()
    if __cudssMatrixCreateDn == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixCreateDn is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t*, int64_t, int64_t, int64_t, const void*, cudaDataType_t, cudssLayout_t) noexcept nogil>__cudssMatrixCreateDn)(
        matrix, nrows, ncols, ld, values, valueType, layout)


cdef cudssStatus_t _cudssMatrixCreateCsr(cudssMatrix_t* matrix, int64_t nrows, int64_t ncols, int64_t nnz, const void* rowStart, const void* rowEnd, const void* colIndices, const void* values, cudaDataType_t offsetType, cudaDataType_t indexType, cudaDataType_t valueType, cudssMatrixType_t mtype, cudssMatrixViewType_t mview, cudssIndexBase_t indexBase) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixCreateCsr
    _check_or_init_cudss()
    if __cudssMatrixCreateCsr == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixCreateCsr is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t*, int64_t, int64_t, int64_t, const void*, const void*, const void*, const void*, cudaDataType_t, cudaDataType_t, cudaDataType_t, cudssMatrixType_t, cudssMatrixViewType_t, cudssIndexBase_t) noexcept nogil>__cudssMatrixCreateCsr)(
        matrix, nrows, ncols, nnz, rowStart, rowEnd, colIndices, values, offsetType, indexType, valueType, mtype, mview, indexBase)


cdef cudssStatus_t _cudssMatrixCreateBatchDn(cudssMatrix_t* matrix, int64_t batchCount, const void* nrows, const void* ncols, const void* ld, const void* const* values, cudaDataType_t integerType, cudaDataType_t valueType, cudssLayout_t layout) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixCreateBatchDn
    _check_or_init_cudss()
    if __cudssMatrixCreateBatchDn == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixCreateBatchDn is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t*, int64_t, const void*, const void*, const void*, const void* const*, cudaDataType_t, cudaDataType_t, cudssLayout_t) noexcept nogil>__cudssMatrixCreateBatchDn)(
        matrix, batchCount, nrows, ncols, ld, values, integerType, valueType, layout)


cdef cudssStatus_t _cudssMatrixCreateBatchCsr(cudssMatrix_t* matrix, int64_t batchCount, const void* nrows, const void* ncols, const void* nnz, const void* const* rowStart, const void* const* rowEnd, const void* const* colIndices, const void* const* values, cudaDataType_t offsetType, cudaDataType_t indexType, cudaDataType_t valueType, cudssMatrixType_t mtype, cudssMatrixViewType_t mview, cudssIndexBase_t indexBase) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixCreateBatchCsr
    _check_or_init_cudss()
    if __cudssMatrixCreateBatchCsr == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixCreateBatchCsr is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t*, int64_t, const void*, const void*, const void*, const void* const*, const void* const*, const void* const*, const void* const*, cudaDataType_t, cudaDataType_t, cudaDataType_t, cudssMatrixType_t, cudssMatrixViewType_t, cudssIndexBase_t) noexcept nogil>__cudssMatrixCreateBatchCsr)(
        matrix, batchCount, nrows, ncols, nnz, rowStart, rowEnd, colIndices, values, offsetType, indexType, valueType, mtype, mview, indexBase)


cdef cudssStatus_t _cudssMatrixDestroy(cudssMatrix_t matrix) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixDestroy
    _check_or_init_cudss()
    if __cudssMatrixDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixDestroy is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t) noexcept nogil>__cudssMatrixDestroy)(
        matrix)


cdef cudssStatus_t _cudssMatrixGetDn(const cudssMatrix_t matrix, int64_t* nrows, int64_t* ncols, int64_t* ld, void** values, cudaDataType_t* valueType, cudssLayout_t* layout) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixGetDn
    _check_or_init_cudss()
    if __cudssMatrixGetDn == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixGetDn is not found")
    return (<cudssStatus_t (*)(const cudssMatrix_t, int64_t*, int64_t*, int64_t*, void**, cudaDataType_t*, cudssLayout_t*) noexcept nogil>__cudssMatrixGetDn)(
        matrix, nrows, ncols, ld, values, valueType, layout)


cdef cudssStatus_t _cudssMatrixGetCsr(const cudssMatrix_t matrix, int64_t* nrows, int64_t* ncols, int64_t* nnz, void** rowStart, void** rowEnd, void** colIndices, void** values, cudaDataType_t* offsetType, cudaDataType_t* indexType, cudaDataType_t* valueType, cudssMatrixType_t* mtype, cudssMatrixViewType_t* mview, cudssIndexBase_t* indexBase) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixGetCsr
    _check_or_init_cudss()
    if __cudssMatrixGetCsr == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixGetCsr is not found")
    return (<cudssStatus_t (*)(const cudssMatrix_t, int64_t*, int64_t*, int64_t*, void**, void**, void**, void**, cudaDataType_t*, cudaDataType_t*, cudaDataType_t*, cudssMatrixType_t*, cudssMatrixViewType_t*, cudssIndexBase_t*) noexcept nogil>__cudssMatrixGetCsr)(
        matrix, nrows, ncols, nnz, rowStart, rowEnd, colIndices, values, offsetType, indexType, valueType, mtype, mview, indexBase)


cdef cudssStatus_t _cudssMatrixSetValues(cudssMatrix_t matrix, const void* values) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixSetValues
    _check_or_init_cudss()
    if __cudssMatrixSetValues == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixSetValues is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t, const void*) noexcept nogil>__cudssMatrixSetValues)(
        matrix, values)


cdef cudssStatus_t _cudssMatrixSetCsrPointers(cudssMatrix_t matrix, const void* rowStart, const void* rowEnd, const void* colIndices, const void* values) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixSetCsrPointers
    _check_or_init_cudss()
    if __cudssMatrixSetCsrPointers == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixSetCsrPointers is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t, const void*, const void*, const void*, const void*) noexcept nogil>__cudssMatrixSetCsrPointers)(
        matrix, rowStart, rowEnd, colIndices, values)


cdef cudssStatus_t _cudssMatrixGetBatchDn(const cudssMatrix_t matrix, int64_t* batchCount, void** nrows, void** ncols, void** ld, void*** values, cudaDataType_t* integerType, cudaDataType_t* valueType, cudssLayout_t* layout) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixGetBatchDn
    _check_or_init_cudss()
    if __cudssMatrixGetBatchDn == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixGetBatchDn is not found")
    return (<cudssStatus_t (*)(const cudssMatrix_t, int64_t*, void**, void**, void**, void***, cudaDataType_t*, cudaDataType_t*, cudssLayout_t*) noexcept nogil>__cudssMatrixGetBatchDn)(
        matrix, batchCount, nrows, ncols, ld, values, integerType, valueType, layout)


cdef cudssStatus_t _cudssMatrixGetBatchCsr(const cudssMatrix_t matrix, int64_t* batchCount, void** nrows, void** ncols, void** nnz, void*** rowStart, void*** rowEnd, void*** colIndices, void*** values, cudaDataType_t* offsetType, cudaDataType_t* indexType, cudaDataType_t* valueType, cudssMatrixType_t* mtype, cudssMatrixViewType_t* mview, cudssIndexBase_t* indexBase) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixGetBatchCsr
    _check_or_init_cudss()
    if __cudssMatrixGetBatchCsr == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixGetBatchCsr is not found")
    return (<cudssStatus_t (*)(const cudssMatrix_t, int64_t*, void**, void**, void**, void***, void***, void***, void***, cudaDataType_t*, cudaDataType_t*, cudaDataType_t*, cudssMatrixType_t*, cudssMatrixViewType_t*, cudssIndexBase_t*) noexcept nogil>__cudssMatrixGetBatchCsr)(
        matrix, batchCount, nrows, ncols, nnz, rowStart, rowEnd, colIndices, values, offsetType, indexType, valueType, mtype, mview, indexBase)


cdef cudssStatus_t _cudssMatrixSetBatchValues(cudssMatrix_t matrix, const void* const* values) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixSetBatchValues
    _check_or_init_cudss()
    if __cudssMatrixSetBatchValues == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixSetBatchValues is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t, const void* const*) noexcept nogil>__cudssMatrixSetBatchValues)(
        matrix, values)


cdef cudssStatus_t _cudssMatrixSetBatchCsrPointers(cudssMatrix_t matrix, const void* const* rowStart, const void* const* rowEnd, const void* const* colIndices, const void* const* values) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixSetBatchCsrPointers
    _check_or_init_cudss()
    if __cudssMatrixSetBatchCsrPointers == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixSetBatchCsrPointers is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t, const void* const*, const void* const*, const void* const*, const void* const*) noexcept nogil>__cudssMatrixSetBatchCsrPointers)(
        matrix, rowStart, rowEnd, colIndices, values)


cdef cudssStatus_t _cudssMatrixGetFormat(const cudssMatrix_t matrix, int* format) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixGetFormat
    _check_or_init_cudss()
    if __cudssMatrixGetFormat == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixGetFormat is not found")
    return (<cudssStatus_t (*)(const cudssMatrix_t, int*) noexcept nogil>__cudssMatrixGetFormat)(
        matrix, format)


cdef cudssStatus_t _cudssMatrixSetDistributionRow1d(cudssMatrix_t matrix, int64_t first_row, int64_t last_row) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixSetDistributionRow1d
    _check_or_init_cudss()
    if __cudssMatrixSetDistributionRow1d == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixSetDistributionRow1d is not found")
    return (<cudssStatus_t (*)(cudssMatrix_t, int64_t, int64_t) noexcept nogil>__cudssMatrixSetDistributionRow1d)(
        matrix, first_row, last_row)


cdef cudssStatus_t _cudssMatrixGetDistributionRow1d(const cudssMatrix_t matrix, int64_t* first_row, int64_t* last_row) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssMatrixGetDistributionRow1d
    _check_or_init_cudss()
    if __cudssMatrixGetDistributionRow1d == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssMatrixGetDistributionRow1d is not found")
    return (<cudssStatus_t (*)(const cudssMatrix_t, int64_t*, int64_t*) noexcept nogil>__cudssMatrixGetDistributionRow1d)(
        matrix, first_row, last_row)


cdef cudssStatus_t _cudssGetDeviceMemHandler(const cudssHandle_t handle, cudssDeviceMemHandler_t* handler) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssGetDeviceMemHandler
    _check_or_init_cudss()
    if __cudssGetDeviceMemHandler == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssGetDeviceMemHandler is not found")
    return (<cudssStatus_t (*)(const cudssHandle_t, cudssDeviceMemHandler_t*) noexcept nogil>__cudssGetDeviceMemHandler)(
        handle, handler)


cdef cudssStatus_t _cudssSetDeviceMemHandler(cudssHandle_t handle, const cudssDeviceMemHandler_t* handler) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssSetDeviceMemHandler
    _check_or_init_cudss()
    if __cudssSetDeviceMemHandler == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssSetDeviceMemHandler is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, const cudssDeviceMemHandler_t*) noexcept nogil>__cudssSetDeviceMemHandler)(
        handle, handler)


cdef cudssStatus_t _cudssGetPinnedMemHandler(const cudssHandle_t handle, cudssPinnedMemHandler_t* handler) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssGetPinnedMemHandler
    _check_or_init_cudss()
    if __cudssGetPinnedMemHandler == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssGetPinnedMemHandler is not found")
    return (<cudssStatus_t (*)(const cudssHandle_t, cudssPinnedMemHandler_t*) noexcept nogil>__cudssGetPinnedMemHandler)(
        handle, handler)


cdef cudssStatus_t _cudssSetPinnedMemHandler(cudssHandle_t handle, const cudssPinnedMemHandler_t* handler) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssSetPinnedMemHandler
    _check_or_init_cudss()
    if __cudssSetPinnedMemHandler == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssSetPinnedMemHandler is not found")
    return (<cudssStatus_t (*)(cudssHandle_t, const cudssPinnedMemHandler_t*) noexcept nogil>__cudssSetPinnedMemHandler)(
        handle, handler)


cdef cudssStatus_t _cudssLoggerSetCallback(cudssLoggerCallback_t callback) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssLoggerSetCallback
    _check_or_init_cudss()
    if __cudssLoggerSetCallback == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssLoggerSetCallback is not found")
    return (<cudssStatus_t (*)(cudssLoggerCallback_t) noexcept nogil>__cudssLoggerSetCallback)(
        callback)


cdef cudssStatus_t _cudssLoggerSetFile(FILE* file) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssLoggerSetFile
    _check_or_init_cudss()
    if __cudssLoggerSetFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssLoggerSetFile is not found")
    return (<cudssStatus_t (*)(FILE*) noexcept nogil>__cudssLoggerSetFile)(
        file)


cdef cudssStatus_t _cudssLoggerOpenFile(const char* logFile) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssLoggerOpenFile
    _check_or_init_cudss()
    if __cudssLoggerOpenFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssLoggerOpenFile is not found")
    return (<cudssStatus_t (*)(const char*) noexcept nogil>__cudssLoggerOpenFile)(
        logFile)


cdef cudssStatus_t _cudssLoggerSetLevel(int level) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssLoggerSetLevel
    _check_or_init_cudss()
    if __cudssLoggerSetLevel == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssLoggerSetLevel is not found")
    return (<cudssStatus_t (*)(int) noexcept nogil>__cudssLoggerSetLevel)(
        level)


cdef cudssStatus_t _cudssLoggerSetMask(int mask) except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssLoggerSetMask
    _check_or_init_cudss()
    if __cudssLoggerSetMask == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssLoggerSetMask is not found")
    return (<cudssStatus_t (*)(int) noexcept nogil>__cudssLoggerSetMask)(
        mask)


cdef cudssStatus_t _cudssLoggerForceDisable() except?_CUDSSSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cudssLoggerForceDisable
    _check_or_init_cudss()
    if __cudssLoggerForceDisable == NULL:
        with gil:
            raise FunctionNotFoundError("function cudssLoggerForceDisable is not found")
    return (<cudssStatus_t (*)() noexcept nogil>__cudssLoggerForceDisable)(
        )
