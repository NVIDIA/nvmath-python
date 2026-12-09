# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 0.7.1 to 0.8.1. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from cpython cimport (
    PyMem_Free as _cyb_PyMem_Free,
    PyUnicode_AsWideCharString as _cyb_PyUnicode_AsWideCharString,
)
from libc.stddef cimport wchar_t as _cyb_wchar_t
from libc.stdint cimport (
    int32_t,
    int64_t,
    intptr_t,
    uint32_t,
    uintptr_t,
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

cdef extern from "<windows.h>":
    void* _cyb_LoadLibraryExW "LoadLibraryExW"(const _cyb_wchar_t*, void*, unsigned long) nogil
    ctypedef void* HMODULE
    void* _cyb_GetProcAddress "GetProcAddress"(HMODULE, const char*) nogil
    unsigned long _cyb_LOAD_LIBRARY_SEARCH_SYSTEM32 "LOAD_LIBRARY_SEARCH_SYSTEM32"

import threading as _cyb_threading

cdef int _cyb_get_cuda_version():
    cdef int err, driver_ver = 0
    cdef _cyb_wchar_t* wpath = _cyb_PyUnicode_AsWideCharString("nvcuda.dll", NULL)
    cdef uintptr_t handle

    # Load driver to check version
    with nogil:
        handle = <uintptr_t>_cyb_LoadLibraryExW(wpath, NULL, _cyb_LOAD_LIBRARY_SEARCH_SYSTEM32)
    _cyb_PyMem_Free(wpath)
    if handle == 0:
        raise NotSupportedError('CUDA driver is not found')
    cuDriverGetVersion = _cyb_GetProcAddress(<HMODULE>handle, 'cuDriverGetVersion')
    if cuDriverGetVersion == NULL:
        raise RuntimeError('Did not find cuDriverGetVersion symbol in nvcuda.dll')
    err = (<int (*)(int*) noexcept nogil>cuDriverGetVersion)(&driver_ver)
    if err != 0:
        raise RuntimeError(f'cuDriverGetVersion returned error code {err}')

    return driver_ver

cdef int _cyb___py_cusparseLt_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .utils import FunctionNotFoundError, NotSupportedError

from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################

cdef void* __cusparseLtGetErrorName = NULL
cdef void* __cusparseLtGetErrorString = NULL
cdef void* __cusparseLtInit = NULL
cdef void* __cusparseLtDestroy = NULL
cdef void* __cusparseLtGetVersion = NULL
cdef void* __cusparseLtGetProperty = NULL
cdef void* __cusparseLtDenseDescriptorInit = NULL
cdef void* __cusparseLtStructuredDescriptorInit = NULL
cdef void* __cusparseLtMatDescriptorDestroy = NULL
cdef void* __cusparseLtMatDescSetAttribute = NULL
cdef void* __cusparseLtMatDescGetAttribute = NULL
cdef void* __cusparseLtMatmulDescriptorInit = NULL
cdef void* __cusparseLtMatmulDescSetAttribute = NULL
cdef void* __cusparseLtMatmulDescGetAttribute = NULL
cdef void* __cusparseLtMatmulAlgSelectionInit = NULL
cdef void* __cusparseLtMatmulAlgSetAttribute = NULL
cdef void* __cusparseLtMatmulAlgGetAttribute = NULL
cdef void* __cusparseLtMatmulGetWorkspace = NULL
cdef void* __cusparseLtMatmulPlanInit = NULL
cdef void* __cusparseLtMatmulPlanDestroy = NULL
cdef void* __cusparseLtMatmul = NULL
cdef void* __cusparseLtMatmulSearch = NULL
cdef void* __cusparseLtSpMMAPrune = NULL
cdef void* __cusparseLtSpMMAPruneCheck = NULL
cdef void* __cusparseLtSpMMAPrune2 = NULL
cdef void* __cusparseLtSpMMAPruneCheck2 = NULL
cdef void* __cusparseLtSpMMACompressedSize = NULL
cdef void* __cusparseLtSpMMACompress = NULL
cdef void* __cusparseLtSpMMACompressedSize2 = NULL
cdef void* __cusparseLtSpMMACompress2 = NULL
cdef void* __cusparseLtMatmulAlgSelectionDestroy = NULL

cdef int _init_cusparseLt() except -1 nogil:
    global _cyb___py_cusparseLt_init

    cdef int err
    cdef uintptr_t handle
    cdef int driver_ver
    with gil, _cyb_symbol_lock:
        if _cyb___py_cusparseLt_init: return 0

        driver_ver = _cyb_get_cuda_version()
        handle = load_library(driver_ver)
        global __cusparseLtGetErrorName
        __cusparseLtGetErrorName = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtGetErrorName')

        global __cusparseLtGetErrorString
        __cusparseLtGetErrorString = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtGetErrorString')

        global __cusparseLtInit
        __cusparseLtInit = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtInit')

        global __cusparseLtDestroy
        __cusparseLtDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtDestroy')

        global __cusparseLtGetVersion
        __cusparseLtGetVersion = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtGetVersion')

        global __cusparseLtGetProperty
        __cusparseLtGetProperty = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtGetProperty')

        global __cusparseLtDenseDescriptorInit
        __cusparseLtDenseDescriptorInit = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtDenseDescriptorInit')

        global __cusparseLtStructuredDescriptorInit
        __cusparseLtStructuredDescriptorInit = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtStructuredDescriptorInit')

        global __cusparseLtMatDescriptorDestroy
        __cusparseLtMatDescriptorDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatDescriptorDestroy')

        global __cusparseLtMatDescSetAttribute
        __cusparseLtMatDescSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatDescSetAttribute')

        global __cusparseLtMatDescGetAttribute
        __cusparseLtMatDescGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatDescGetAttribute')

        global __cusparseLtMatmulDescriptorInit
        __cusparseLtMatmulDescriptorInit = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulDescriptorInit')

        global __cusparseLtMatmulDescSetAttribute
        __cusparseLtMatmulDescSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulDescSetAttribute')

        global __cusparseLtMatmulDescGetAttribute
        __cusparseLtMatmulDescGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulDescGetAttribute')

        global __cusparseLtMatmulAlgSelectionInit
        __cusparseLtMatmulAlgSelectionInit = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulAlgSelectionInit')

        global __cusparseLtMatmulAlgSetAttribute
        __cusparseLtMatmulAlgSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulAlgSetAttribute')

        global __cusparseLtMatmulAlgGetAttribute
        __cusparseLtMatmulAlgGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulAlgGetAttribute')

        global __cusparseLtMatmulGetWorkspace
        __cusparseLtMatmulGetWorkspace = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulGetWorkspace')

        global __cusparseLtMatmulPlanInit
        __cusparseLtMatmulPlanInit = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulPlanInit')

        global __cusparseLtMatmulPlanDestroy
        __cusparseLtMatmulPlanDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulPlanDestroy')

        global __cusparseLtMatmul
        __cusparseLtMatmul = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmul')

        global __cusparseLtMatmulSearch
        __cusparseLtMatmulSearch = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulSearch')

        global __cusparseLtSpMMAPrune
        __cusparseLtSpMMAPrune = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtSpMMAPrune')

        global __cusparseLtSpMMAPruneCheck
        __cusparseLtSpMMAPruneCheck = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtSpMMAPruneCheck')

        global __cusparseLtSpMMAPrune2
        __cusparseLtSpMMAPrune2 = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtSpMMAPrune2')

        global __cusparseLtSpMMAPruneCheck2
        __cusparseLtSpMMAPruneCheck2 = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtSpMMAPruneCheck2')

        global __cusparseLtSpMMACompressedSize
        __cusparseLtSpMMACompressedSize = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtSpMMACompressedSize')

        global __cusparseLtSpMMACompress
        __cusparseLtSpMMACompress = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtSpMMACompress')

        global __cusparseLtSpMMACompressedSize2
        __cusparseLtSpMMACompressedSize2 = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtSpMMACompressedSize2')

        global __cusparseLtSpMMACompress2
        __cusparseLtSpMMACompress2 = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtSpMMACompress2')

        global __cusparseLtMatmulAlgSelectionDestroy
        __cusparseLtMatmulAlgSelectionDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cusparseLtMatmulAlgSelectionDestroy')

        _cyb_atomic_int_store(<int *>&_cyb___py_cusparseLt_init, 1)
        return 0

cdef inline int _check_or_init_cusparseLt() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_cusparseLt_init):
        return 0

    return _init_cusparseLt()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_cusparseLt()
    cdef dict data = {}
    global __cusparseLtGetErrorName
    data["__cusparseLtGetErrorName"] = <intptr_t>__cusparseLtGetErrorName

    global __cusparseLtGetErrorString
    data["__cusparseLtGetErrorString"] = <intptr_t>__cusparseLtGetErrorString

    global __cusparseLtInit
    data["__cusparseLtInit"] = <intptr_t>__cusparseLtInit

    global __cusparseLtDestroy
    data["__cusparseLtDestroy"] = <intptr_t>__cusparseLtDestroy

    global __cusparseLtGetVersion
    data["__cusparseLtGetVersion"] = <intptr_t>__cusparseLtGetVersion

    global __cusparseLtGetProperty
    data["__cusparseLtGetProperty"] = <intptr_t>__cusparseLtGetProperty

    global __cusparseLtDenseDescriptorInit
    data["__cusparseLtDenseDescriptorInit"] = <intptr_t>__cusparseLtDenseDescriptorInit

    global __cusparseLtStructuredDescriptorInit
    data["__cusparseLtStructuredDescriptorInit"] = <intptr_t>__cusparseLtStructuredDescriptorInit

    global __cusparseLtMatDescriptorDestroy
    data["__cusparseLtMatDescriptorDestroy"] = <intptr_t>__cusparseLtMatDescriptorDestroy

    global __cusparseLtMatDescSetAttribute
    data["__cusparseLtMatDescSetAttribute"] = <intptr_t>__cusparseLtMatDescSetAttribute

    global __cusparseLtMatDescGetAttribute
    data["__cusparseLtMatDescGetAttribute"] = <intptr_t>__cusparseLtMatDescGetAttribute

    global __cusparseLtMatmulDescriptorInit
    data["__cusparseLtMatmulDescriptorInit"] = <intptr_t>__cusparseLtMatmulDescriptorInit

    global __cusparseLtMatmulDescSetAttribute
    data["__cusparseLtMatmulDescSetAttribute"] = <intptr_t>__cusparseLtMatmulDescSetAttribute

    global __cusparseLtMatmulDescGetAttribute
    data["__cusparseLtMatmulDescGetAttribute"] = <intptr_t>__cusparseLtMatmulDescGetAttribute

    global __cusparseLtMatmulAlgSelectionInit
    data["__cusparseLtMatmulAlgSelectionInit"] = <intptr_t>__cusparseLtMatmulAlgSelectionInit

    global __cusparseLtMatmulAlgSetAttribute
    data["__cusparseLtMatmulAlgSetAttribute"] = <intptr_t>__cusparseLtMatmulAlgSetAttribute

    global __cusparseLtMatmulAlgGetAttribute
    data["__cusparseLtMatmulAlgGetAttribute"] = <intptr_t>__cusparseLtMatmulAlgGetAttribute

    global __cusparseLtMatmulGetWorkspace
    data["__cusparseLtMatmulGetWorkspace"] = <intptr_t>__cusparseLtMatmulGetWorkspace

    global __cusparseLtMatmulPlanInit
    data["__cusparseLtMatmulPlanInit"] = <intptr_t>__cusparseLtMatmulPlanInit

    global __cusparseLtMatmulPlanDestroy
    data["__cusparseLtMatmulPlanDestroy"] = <intptr_t>__cusparseLtMatmulPlanDestroy

    global __cusparseLtMatmul
    data["__cusparseLtMatmul"] = <intptr_t>__cusparseLtMatmul

    global __cusparseLtMatmulSearch
    data["__cusparseLtMatmulSearch"] = <intptr_t>__cusparseLtMatmulSearch

    global __cusparseLtSpMMAPrune
    data["__cusparseLtSpMMAPrune"] = <intptr_t>__cusparseLtSpMMAPrune

    global __cusparseLtSpMMAPruneCheck
    data["__cusparseLtSpMMAPruneCheck"] = <intptr_t>__cusparseLtSpMMAPruneCheck

    global __cusparseLtSpMMAPrune2
    data["__cusparseLtSpMMAPrune2"] = <intptr_t>__cusparseLtSpMMAPrune2

    global __cusparseLtSpMMAPruneCheck2
    data["__cusparseLtSpMMAPruneCheck2"] = <intptr_t>__cusparseLtSpMMAPruneCheck2

    global __cusparseLtSpMMACompressedSize
    data["__cusparseLtSpMMACompressedSize"] = <intptr_t>__cusparseLtSpMMACompressedSize

    global __cusparseLtSpMMACompress
    data["__cusparseLtSpMMACompress"] = <intptr_t>__cusparseLtSpMMACompress

    global __cusparseLtSpMMACompressedSize2
    data["__cusparseLtSpMMACompressedSize2"] = <intptr_t>__cusparseLtSpMMACompressedSize2

    global __cusparseLtSpMMACompress2
    data["__cusparseLtSpMMACompress2"] = <intptr_t>__cusparseLtSpMMACompress2

    global __cusparseLtMatmulAlgSelectionDestroy
    data["__cusparseLtMatmulAlgSelectionDestroy"] = <intptr_t>__cusparseLtMatmulAlgSelectionDestroy
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef uintptr_t load_library(const int driver_ver) except* with gil:
    return load_nvidia_dynamic_lib("cusparseLt")._handle_uint


###############################################################################
# Wrapper functions
###############################################################################

cdef const char* _cusparseLtGetErrorName(cusparseStatus_t status) except?NULL nogil:
    global __cusparseLtGetErrorName
    _check_or_init_cusparseLt()
    if __cusparseLtGetErrorName == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtGetErrorName is not found")
    return (<const char* (*)(cusparseStatus_t) noexcept nogil>__cusparseLtGetErrorName)(
        status)


cdef const char* _cusparseLtGetErrorString(cusparseStatus_t status) except?NULL nogil:
    global __cusparseLtGetErrorString
    _check_or_init_cusparseLt()
    if __cusparseLtGetErrorString == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtGetErrorString is not found")
    return (<const char* (*)(cusparseStatus_t) noexcept nogil>__cusparseLtGetErrorString)(
        status)


cdef cusparseStatus_t _cusparseLtInit(cusparseLtHandle_t* handle) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtInit
    _check_or_init_cusparseLt()
    if __cusparseLtInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtInit is not found")
    return (<cusparseStatus_t (*)(cusparseLtHandle_t*) noexcept nogil>__cusparseLtInit)(
        handle)


cdef cusparseStatus_t _cusparseLtDestroy(const cusparseLtHandle_t* handle) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtDestroy
    _check_or_init_cusparseLt()
    if __cusparseLtDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtDestroy is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*) noexcept nogil>__cusparseLtDestroy)(
        handle)


cdef cusparseStatus_t _cusparseLtGetVersion(const cusparseLtHandle_t* handle, int* version) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtGetVersion
    _check_or_init_cusparseLt()
    if __cusparseLtGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtGetVersion is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, int*) noexcept nogil>__cusparseLtGetVersion)(
        handle, version)


cdef cusparseStatus_t _cusparseLtGetProperty(libraryPropertyType propertyType, int* value) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtGetProperty
    _check_or_init_cusparseLt()
    if __cusparseLtGetProperty == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtGetProperty is not found")
    return (<cusparseStatus_t (*)(libraryPropertyType, int*) noexcept nogil>__cusparseLtGetProperty)(
        propertyType, value)


cdef cusparseStatus_t _cusparseLtDenseDescriptorInit(const cusparseLtHandle_t* handle, cusparseLtMatDescriptor_t* matDescr, int64_t rows, int64_t cols, int64_t ld, uint32_t alignment, cudaDataType valueType, cusparseOrder_t order) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtDenseDescriptorInit
    _check_or_init_cusparseLt()
    if __cusparseLtDenseDescriptorInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtDenseDescriptorInit is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatDescriptor_t*, int64_t, int64_t, int64_t, uint32_t, cudaDataType, cusparseOrder_t) noexcept nogil>__cusparseLtDenseDescriptorInit)(
        handle, matDescr, rows, cols, ld, alignment, valueType, order)


cdef cusparseStatus_t _cusparseLtStructuredDescriptorInit(const cusparseLtHandle_t* handle, cusparseLtMatDescriptor_t* matDescr, int64_t rows, int64_t cols, int64_t ld, uint32_t alignment, cudaDataType valueType, cusparseOrder_t order, cusparseLtSparsity_t sparsity) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtStructuredDescriptorInit
    _check_or_init_cusparseLt()
    if __cusparseLtStructuredDescriptorInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtStructuredDescriptorInit is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatDescriptor_t*, int64_t, int64_t, int64_t, uint32_t, cudaDataType, cusparseOrder_t, cusparseLtSparsity_t) noexcept nogil>__cusparseLtStructuredDescriptorInit)(
        handle, matDescr, rows, cols, ld, alignment, valueType, order, sparsity)


cdef cusparseStatus_t _cusparseLtMatDescriptorDestroy(const cusparseLtMatDescriptor_t* matDescr) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatDescriptorDestroy
    _check_or_init_cusparseLt()
    if __cusparseLtMatDescriptorDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatDescriptorDestroy is not found")
    return (<cusparseStatus_t (*)(const cusparseLtMatDescriptor_t*) noexcept nogil>__cusparseLtMatDescriptorDestroy)(
        matDescr)


cdef cusparseStatus_t _cusparseLtMatDescSetAttribute(const cusparseLtHandle_t* handle, cusparseLtMatDescriptor_t* matmulDescr, cusparseLtMatDescAttribute_t matAttribute, const void* data, size_t dataSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatDescSetAttribute
    _check_or_init_cusparseLt()
    if __cusparseLtMatDescSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatDescSetAttribute is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatDescriptor_t*, cusparseLtMatDescAttribute_t, const void*, size_t) noexcept nogil>__cusparseLtMatDescSetAttribute)(
        handle, matmulDescr, matAttribute, data, dataSize)


cdef cusparseStatus_t _cusparseLtMatDescGetAttribute(const cusparseLtHandle_t* handle, const cusparseLtMatDescriptor_t* matmulDescr, cusparseLtMatDescAttribute_t matAttribute, void* data, size_t dataSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatDescGetAttribute
    _check_or_init_cusparseLt()
    if __cusparseLtMatDescGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatDescGetAttribute is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatDescriptor_t*, cusparseLtMatDescAttribute_t, void*, size_t) noexcept nogil>__cusparseLtMatDescGetAttribute)(
        handle, matmulDescr, matAttribute, data, dataSize)


cdef cusparseStatus_t _cusparseLtMatmulDescriptorInit(const cusparseLtHandle_t* handle, cusparseLtMatmulDescriptor_t* matmulDescr, cusparseOperation_t opA, cusparseOperation_t opB, const cusparseLtMatDescriptor_t* matA, const cusparseLtMatDescriptor_t* matB, const cusparseLtMatDescriptor_t* matC, const cusparseLtMatDescriptor_t* matD, cusparseComputeType computeType) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulDescriptorInit
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulDescriptorInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulDescriptorInit is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatmulDescriptor_t*, cusparseOperation_t, cusparseOperation_t, const cusparseLtMatDescriptor_t*, const cusparseLtMatDescriptor_t*, const cusparseLtMatDescriptor_t*, const cusparseLtMatDescriptor_t*, cusparseComputeType) noexcept nogil>__cusparseLtMatmulDescriptorInit)(
        handle, matmulDescr, opA, opB, matA, matB, matC, matD, computeType)


cdef cusparseStatus_t _cusparseLtMatmulDescSetAttribute(const cusparseLtHandle_t* handle, cusparseLtMatmulDescriptor_t* matmulDescr, cusparseLtMatmulDescAttribute_t matmulAttribute, const void* data, size_t dataSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulDescSetAttribute
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulDescSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulDescSetAttribute is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatmulDescriptor_t*, cusparseLtMatmulDescAttribute_t, const void*, size_t) noexcept nogil>__cusparseLtMatmulDescSetAttribute)(
        handle, matmulDescr, matmulAttribute, data, dataSize)


cdef cusparseStatus_t _cusparseLtMatmulDescGetAttribute(const cusparseLtHandle_t* handle, const cusparseLtMatmulDescriptor_t* matmulDescr, cusparseLtMatmulDescAttribute_t matmulAttribute, void* data, size_t dataSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulDescGetAttribute
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulDescGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulDescGetAttribute is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatmulDescriptor_t*, cusparseLtMatmulDescAttribute_t, void*, size_t) noexcept nogil>__cusparseLtMatmulDescGetAttribute)(
        handle, matmulDescr, matmulAttribute, data, dataSize)


cdef cusparseStatus_t _cusparseLtMatmulAlgSelectionInit(const cusparseLtHandle_t* handle, cusparseLtMatmulAlgSelection_t* algSelection, const cusparseLtMatmulDescriptor_t* matmulDescr, cusparseLtMatmulAlg_t alg) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulAlgSelectionInit
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulAlgSelectionInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulAlgSelectionInit is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatmulAlgSelection_t*, const cusparseLtMatmulDescriptor_t*, cusparseLtMatmulAlg_t) noexcept nogil>__cusparseLtMatmulAlgSelectionInit)(
        handle, algSelection, matmulDescr, alg)


cdef cusparseStatus_t _cusparseLtMatmulAlgSetAttribute(const cusparseLtHandle_t* handle, cusparseLtMatmulAlgSelection_t* algSelection, cusparseLtMatmulAlgAttribute_t attribute, const void* data, size_t dataSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulAlgSetAttribute
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulAlgSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulAlgSetAttribute is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatmulAlgSelection_t*, cusparseLtMatmulAlgAttribute_t, const void*, size_t) noexcept nogil>__cusparseLtMatmulAlgSetAttribute)(
        handle, algSelection, attribute, data, dataSize)


cdef cusparseStatus_t _cusparseLtMatmulAlgGetAttribute(const cusparseLtHandle_t* handle, const cusparseLtMatmulAlgSelection_t* algSelection, cusparseLtMatmulAlgAttribute_t attribute, void* data, size_t dataSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulAlgGetAttribute
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulAlgGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulAlgGetAttribute is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatmulAlgSelection_t*, cusparseLtMatmulAlgAttribute_t, void*, size_t) noexcept nogil>__cusparseLtMatmulAlgGetAttribute)(
        handle, algSelection, attribute, data, dataSize)


cdef cusparseStatus_t _cusparseLtMatmulGetWorkspace(const cusparseLtHandle_t* handle, const cusparseLtMatmulPlan_t* plan, size_t* workspaceSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulGetWorkspace
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulGetWorkspace == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulGetWorkspace is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatmulPlan_t*, size_t*) noexcept nogil>__cusparseLtMatmulGetWorkspace)(
        handle, plan, workspaceSize)


cdef cusparseStatus_t _cusparseLtMatmulPlanInit(const cusparseLtHandle_t* handle, cusparseLtMatmulPlan_t* plan, const cusparseLtMatmulDescriptor_t* matmulDescr, const cusparseLtMatmulAlgSelection_t* algSelection) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulPlanInit
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulPlanInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulPlanInit is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatmulPlan_t*, const cusparseLtMatmulDescriptor_t*, const cusparseLtMatmulAlgSelection_t*) noexcept nogil>__cusparseLtMatmulPlanInit)(
        handle, plan, matmulDescr, algSelection)


cdef cusparseStatus_t _cusparseLtMatmulPlanDestroy(const cusparseLtMatmulPlan_t* plan) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulPlanDestroy
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulPlanDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulPlanDestroy is not found")
    return (<cusparseStatus_t (*)(const cusparseLtMatmulPlan_t*) noexcept nogil>__cusparseLtMatmulPlanDestroy)(
        plan)


cdef cusparseStatus_t _cusparseLtMatmul(const cusparseLtHandle_t* handle, const cusparseLtMatmulPlan_t* plan, const void* alpha, const void* d_A, const void* d_B, const void* beta, const void* d_C, void* d_D, void* workspace, cudaStream_t* streams, int32_t numStreams) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmul
    _check_or_init_cusparseLt()
    if __cusparseLtMatmul == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmul is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatmulPlan_t*, const void*, const void*, const void*, const void*, const void*, void*, void*, cudaStream_t*, int32_t) noexcept nogil>__cusparseLtMatmul)(
        handle, plan, alpha, d_A, d_B, beta, d_C, d_D, workspace, streams, numStreams)


cdef cusparseStatus_t _cusparseLtMatmulSearch(const cusparseLtHandle_t* handle, cusparseLtMatmulPlan_t* plan, const void* alpha, const void* d_A, const void* d_B, const void* beta, const void* d_C, void* d_D, void* workspace, cudaStream_t* streams, int32_t numStreams) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulSearch
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulSearch == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulSearch is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, cusparseLtMatmulPlan_t*, const void*, const void*, const void*, const void*, const void*, void*, void*, cudaStream_t*, int32_t) noexcept nogil>__cusparseLtMatmulSearch)(
        handle, plan, alpha, d_A, d_B, beta, d_C, d_D, workspace, streams, numStreams)


cdef cusparseStatus_t _cusparseLtSpMMAPrune(const cusparseLtHandle_t* handle, const cusparseLtMatmulDescriptor_t* matmulDescr, const void* d_in, void* d_out, cusparseLtPruneAlg_t pruneAlg, cudaStream_t stream) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtSpMMAPrune
    _check_or_init_cusparseLt()
    if __cusparseLtSpMMAPrune == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtSpMMAPrune is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatmulDescriptor_t*, const void*, void*, cusparseLtPruneAlg_t, cudaStream_t) noexcept nogil>__cusparseLtSpMMAPrune)(
        handle, matmulDescr, d_in, d_out, pruneAlg, stream)


cdef cusparseStatus_t _cusparseLtSpMMAPruneCheck(const cusparseLtHandle_t* handle, const cusparseLtMatmulDescriptor_t* matmulDescr, const void* d_in, int* valid, cudaStream_t stream) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtSpMMAPruneCheck
    _check_or_init_cusparseLt()
    if __cusparseLtSpMMAPruneCheck == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtSpMMAPruneCheck is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatmulDescriptor_t*, const void*, int*, cudaStream_t) noexcept nogil>__cusparseLtSpMMAPruneCheck)(
        handle, matmulDescr, d_in, valid, stream)


cdef cusparseStatus_t _cusparseLtSpMMAPrune2(const cusparseLtHandle_t* handle, const cusparseLtMatDescriptor_t* sparseMatDescr, int isSparseA, cusparseOperation_t op, const void* d_in, void* d_out, cusparseLtPruneAlg_t pruneAlg, cudaStream_t stream) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtSpMMAPrune2
    _check_or_init_cusparseLt()
    if __cusparseLtSpMMAPrune2 == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtSpMMAPrune2 is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatDescriptor_t*, int, cusparseOperation_t, const void*, void*, cusparseLtPruneAlg_t, cudaStream_t) noexcept nogil>__cusparseLtSpMMAPrune2)(
        handle, sparseMatDescr, isSparseA, op, d_in, d_out, pruneAlg, stream)


cdef cusparseStatus_t _cusparseLtSpMMAPruneCheck2(const cusparseLtHandle_t* handle, const cusparseLtMatDescriptor_t* sparseMatDescr, int isSparseA, cusparseOperation_t op, const void* d_in, int* d_valid, cudaStream_t stream) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtSpMMAPruneCheck2
    _check_or_init_cusparseLt()
    if __cusparseLtSpMMAPruneCheck2 == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtSpMMAPruneCheck2 is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatDescriptor_t*, int, cusparseOperation_t, const void*, int*, cudaStream_t) noexcept nogil>__cusparseLtSpMMAPruneCheck2)(
        handle, sparseMatDescr, isSparseA, op, d_in, d_valid, stream)


cdef cusparseStatus_t _cusparseLtSpMMACompressedSize(const cusparseLtHandle_t* handle, const cusparseLtMatmulPlan_t* plan, size_t* compressedSize, size_t* compressedBufferSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtSpMMACompressedSize
    _check_or_init_cusparseLt()
    if __cusparseLtSpMMACompressedSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtSpMMACompressedSize is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatmulPlan_t*, size_t*, size_t*) noexcept nogil>__cusparseLtSpMMACompressedSize)(
        handle, plan, compressedSize, compressedBufferSize)


cdef cusparseStatus_t _cusparseLtSpMMACompress(const cusparseLtHandle_t* handle, const cusparseLtMatmulPlan_t* plan, const void* d_dense, void* d_compressed, void* d_compressed_buffer, cudaStream_t stream) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtSpMMACompress
    _check_or_init_cusparseLt()
    if __cusparseLtSpMMACompress == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtSpMMACompress is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatmulPlan_t*, const void*, void*, void*, cudaStream_t) noexcept nogil>__cusparseLtSpMMACompress)(
        handle, plan, d_dense, d_compressed, d_compressed_buffer, stream)


cdef cusparseStatus_t _cusparseLtSpMMACompressedSize2(const cusparseLtHandle_t* handle, const cusparseLtMatDescriptor_t* sparseMatDescr, size_t* compressedSize, size_t* compressedBufferSize) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtSpMMACompressedSize2
    _check_or_init_cusparseLt()
    if __cusparseLtSpMMACompressedSize2 == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtSpMMACompressedSize2 is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatDescriptor_t*, size_t*, size_t*) noexcept nogil>__cusparseLtSpMMACompressedSize2)(
        handle, sparseMatDescr, compressedSize, compressedBufferSize)


cdef cusparseStatus_t _cusparseLtSpMMACompress2(const cusparseLtHandle_t* handle, const cusparseLtMatDescriptor_t* sparseMatDescr, int isSparseA, cusparseOperation_t op, const void* d_dense, void* d_compressed, void* d_compressed_buffer, cudaStream_t stream) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtSpMMACompress2
    _check_or_init_cusparseLt()
    if __cusparseLtSpMMACompress2 == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtSpMMACompress2 is not found")
    return (<cusparseStatus_t (*)(const cusparseLtHandle_t*, const cusparseLtMatDescriptor_t*, int, cusparseOperation_t, const void*, void*, void*, cudaStream_t) noexcept nogil>__cusparseLtSpMMACompress2)(
        handle, sparseMatDescr, isSparseA, op, d_dense, d_compressed, d_compressed_buffer, stream)


cdef cusparseStatus_t _cusparseLtMatmulAlgSelectionDestroy(const cusparseLtMatmulAlgSelection_t* algSelection) except?_CUSPARSESTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusparseLtMatmulAlgSelectionDestroy
    _check_or_init_cusparseLt()
    if __cusparseLtMatmulAlgSelectionDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cusparseLtMatmulAlgSelectionDestroy is not found")
    return (<cusparseStatus_t (*)(const cusparseLtMatmulAlgSelection_t*) noexcept nogil>__cusparseLtMatmulAlgSelectionDestroy)(
        algSelection)
