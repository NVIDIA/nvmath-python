# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 12.0.1 to 13.5.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from cpython cimport (
    PyMem_Free as _cyb_PyMem_Free,
    PyUnicode_AsWideCharString as _cyb_PyUnicode_AsWideCharString,
)
from libc.stddef cimport wchar_t as _cyb_wchar_t
from libc.stdint cimport (
    int64_t,
    intptr_t,
    uint64_t,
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

cdef int _cyb___py_cublasLt_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .utils import FunctionNotFoundError, NotSupportedError

from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################

cdef void* __cublasLtCreate = NULL
cdef void* __cublasLtDestroy = NULL
cdef void* __cublasLtGetStatusName = NULL
cdef void* __cublasLtGetStatusString = NULL
cdef void* __cublasLtGetVersion = NULL
cdef void* __cublasLtGetCudartVersion = NULL
cdef void* __cublasLtGetProperty = NULL
cdef void* __cublasLtHeuristicsCacheGetCapacity = NULL
cdef void* __cublasLtHeuristicsCacheSetCapacity = NULL
cdef void* __cublasLtMatmul = NULL
cdef void* __cublasLtMatrixTransform = NULL
cdef void* __cublasLtMatrixLayoutCreate = NULL
cdef void* __cublasLtMatrixLayoutDestroy = NULL
cdef void* __cublasLtMatrixLayoutSetAttribute = NULL
cdef void* __cublasLtMatrixLayoutGetAttribute = NULL
cdef void* __cublasLtMatmulDescCreate = NULL
cdef void* __cublasLtMatmulDescDestroy = NULL
cdef void* __cublasLtMatmulDescSetAttribute = NULL
cdef void* __cublasLtMatmulDescGetAttribute = NULL
cdef void* __cublasLtMatrixTransformDescCreate = NULL
cdef void* __cublasLtMatrixTransformDescDestroy = NULL
cdef void* __cublasLtMatrixTransformDescSetAttribute = NULL
cdef void* __cublasLtMatrixTransformDescGetAttribute = NULL
cdef void* __cublasLtMatmulPreferenceCreate = NULL
cdef void* __cublasLtMatmulPreferenceDestroy = NULL
cdef void* __cublasLtMatmulPreferenceSetAttribute = NULL
cdef void* __cublasLtMatmulPreferenceGetAttribute = NULL
cdef void* __cublasLtMatmulAlgoGetHeuristic = NULL
cdef void* __cublasLtMatmulAlgoGetIds = NULL
cdef void* __cublasLtMatmulAlgoInit = NULL
cdef void* __cublasLtMatmulAlgoCheck = NULL
cdef void* __cublasLtMatmulAlgoCapGetAttribute = NULL
cdef void* __cublasLtMatmulAlgoConfigSetAttribute = NULL
cdef void* __cublasLtMatmulAlgoConfigGetAttribute = NULL
cdef void* __cublasLtLoggerSetCallback = NULL
cdef void* __cublasLtLoggerSetFile = NULL
cdef void* __cublasLtLoggerOpenFile = NULL
cdef void* __cublasLtLoggerSetLevel = NULL
cdef void* __cublasLtLoggerSetMask = NULL
cdef void* __cublasLtLoggerForceDisable = NULL
cdef void* __cublasLtDisableCpuInstructionsSetMask = NULL
cdef void* __cublasLtGroupedMatrixLayoutCreate = NULL
cdef void* __cublasLtEmulationDescCreate = NULL
cdef void* __cublasLtEmulationDescDestroy = NULL
cdef void* __cublasLtEmulationDescSetAttribute = NULL
cdef void* __cublasLtEmulationDescGetAttribute = NULL
cdef void* __cublasLtMatmulAlgoGetHeuristicForStream = NULL
cdef void* __cublasLtMatmulAlgoCheckForStream = NULL

cdef int _init_cublasLt() except -1 nogil:
    global _cyb___py_cublasLt_init

    cdef int err
    cdef uintptr_t handle
    cdef int driver_ver
    with gil, _cyb_symbol_lock:
        if _cyb___py_cublasLt_init: return 0

        driver_ver = _cyb_get_cuda_version()
        handle = load_library(driver_ver)
        global __cublasLtCreate
        __cublasLtCreate = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtCreate')

        global __cublasLtDestroy
        __cublasLtDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtDestroy')

        global __cublasLtGetStatusName
        __cublasLtGetStatusName = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtGetStatusName')

        global __cublasLtGetStatusString
        __cublasLtGetStatusString = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtGetStatusString')

        global __cublasLtGetVersion
        __cublasLtGetVersion = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtGetVersion')

        global __cublasLtGetCudartVersion
        __cublasLtGetCudartVersion = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtGetCudartVersion')

        global __cublasLtGetProperty
        __cublasLtGetProperty = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtGetProperty')

        global __cublasLtHeuristicsCacheGetCapacity
        __cublasLtHeuristicsCacheGetCapacity = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtHeuristicsCacheGetCapacity')

        global __cublasLtHeuristicsCacheSetCapacity
        __cublasLtHeuristicsCacheSetCapacity = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtHeuristicsCacheSetCapacity')

        global __cublasLtMatmul
        __cublasLtMatmul = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmul')

        global __cublasLtMatrixTransform
        __cublasLtMatrixTransform = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixTransform')

        global __cublasLtMatrixLayoutCreate
        __cublasLtMatrixLayoutCreate = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixLayoutCreate')

        global __cublasLtMatrixLayoutDestroy
        __cublasLtMatrixLayoutDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixLayoutDestroy')

        global __cublasLtMatrixLayoutSetAttribute
        __cublasLtMatrixLayoutSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixLayoutSetAttribute')

        global __cublasLtMatrixLayoutGetAttribute
        __cublasLtMatrixLayoutGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixLayoutGetAttribute')

        global __cublasLtMatmulDescCreate
        __cublasLtMatmulDescCreate = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulDescCreate')

        global __cublasLtMatmulDescDestroy
        __cublasLtMatmulDescDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulDescDestroy')

        global __cublasLtMatmulDescSetAttribute
        __cublasLtMatmulDescSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulDescSetAttribute')

        global __cublasLtMatmulDescGetAttribute
        __cublasLtMatmulDescGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulDescGetAttribute')

        global __cublasLtMatrixTransformDescCreate
        __cublasLtMatrixTransformDescCreate = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixTransformDescCreate')

        global __cublasLtMatrixTransformDescDestroy
        __cublasLtMatrixTransformDescDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixTransformDescDestroy')

        global __cublasLtMatrixTransformDescSetAttribute
        __cublasLtMatrixTransformDescSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixTransformDescSetAttribute')

        global __cublasLtMatrixTransformDescGetAttribute
        __cublasLtMatrixTransformDescGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatrixTransformDescGetAttribute')

        global __cublasLtMatmulPreferenceCreate
        __cublasLtMatmulPreferenceCreate = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulPreferenceCreate')

        global __cublasLtMatmulPreferenceDestroy
        __cublasLtMatmulPreferenceDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulPreferenceDestroy')

        global __cublasLtMatmulPreferenceSetAttribute
        __cublasLtMatmulPreferenceSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulPreferenceSetAttribute')

        global __cublasLtMatmulPreferenceGetAttribute
        __cublasLtMatmulPreferenceGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulPreferenceGetAttribute')

        global __cublasLtMatmulAlgoGetHeuristic
        __cublasLtMatmulAlgoGetHeuristic = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoGetHeuristic')

        global __cublasLtMatmulAlgoGetIds
        __cublasLtMatmulAlgoGetIds = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoGetIds')

        global __cublasLtMatmulAlgoInit
        __cublasLtMatmulAlgoInit = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoInit')

        global __cublasLtMatmulAlgoCheck
        __cublasLtMatmulAlgoCheck = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoCheck')

        global __cublasLtMatmulAlgoCapGetAttribute
        __cublasLtMatmulAlgoCapGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoCapGetAttribute')

        global __cublasLtMatmulAlgoConfigSetAttribute
        __cublasLtMatmulAlgoConfigSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoConfigSetAttribute')

        global __cublasLtMatmulAlgoConfigGetAttribute
        __cublasLtMatmulAlgoConfigGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoConfigGetAttribute')

        global __cublasLtLoggerSetCallback
        __cublasLtLoggerSetCallback = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtLoggerSetCallback')

        global __cublasLtLoggerSetFile
        __cublasLtLoggerSetFile = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtLoggerSetFile')

        global __cublasLtLoggerOpenFile
        __cublasLtLoggerOpenFile = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtLoggerOpenFile')

        global __cublasLtLoggerSetLevel
        __cublasLtLoggerSetLevel = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtLoggerSetLevel')

        global __cublasLtLoggerSetMask
        __cublasLtLoggerSetMask = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtLoggerSetMask')

        global __cublasLtLoggerForceDisable
        __cublasLtLoggerForceDisable = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtLoggerForceDisable')

        global __cublasLtDisableCpuInstructionsSetMask
        __cublasLtDisableCpuInstructionsSetMask = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtDisableCpuInstructionsSetMask')

        global __cublasLtGroupedMatrixLayoutCreate
        __cublasLtGroupedMatrixLayoutCreate = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtGroupedMatrixLayoutCreate')

        global __cublasLtEmulationDescCreate
        __cublasLtEmulationDescCreate = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtEmulationDescCreate')

        global __cublasLtEmulationDescDestroy
        __cublasLtEmulationDescDestroy = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtEmulationDescDestroy')

        global __cublasLtEmulationDescSetAttribute
        __cublasLtEmulationDescSetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtEmulationDescSetAttribute')

        global __cublasLtEmulationDescGetAttribute
        __cublasLtEmulationDescGetAttribute = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtEmulationDescGetAttribute')

        global __cublasLtMatmulAlgoGetHeuristicForStream
        __cublasLtMatmulAlgoGetHeuristicForStream = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoGetHeuristicForStream')

        global __cublasLtMatmulAlgoCheckForStream
        __cublasLtMatmulAlgoCheckForStream = _cyb_GetProcAddress(<HMODULE>handle, 'cublasLtMatmulAlgoCheckForStream')

        _cyb_atomic_int_store(<int *>&_cyb___py_cublasLt_init, 1)
        return 0

cdef inline int _check_or_init_cublasLt() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_cublasLt_init):
        return 0

    return _init_cublasLt()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_cublasLt()
    cdef dict data = {}
    global __cublasLtCreate
    data["__cublasLtCreate"] = <intptr_t>__cublasLtCreate

    global __cublasLtDestroy
    data["__cublasLtDestroy"] = <intptr_t>__cublasLtDestroy

    global __cublasLtGetStatusName
    data["__cublasLtGetStatusName"] = <intptr_t>__cublasLtGetStatusName

    global __cublasLtGetStatusString
    data["__cublasLtGetStatusString"] = <intptr_t>__cublasLtGetStatusString

    global __cublasLtGetVersion
    data["__cublasLtGetVersion"] = <intptr_t>__cublasLtGetVersion

    global __cublasLtGetCudartVersion
    data["__cublasLtGetCudartVersion"] = <intptr_t>__cublasLtGetCudartVersion

    global __cublasLtGetProperty
    data["__cublasLtGetProperty"] = <intptr_t>__cublasLtGetProperty

    global __cublasLtHeuristicsCacheGetCapacity
    data["__cublasLtHeuristicsCacheGetCapacity"] = <intptr_t>__cublasLtHeuristicsCacheGetCapacity

    global __cublasLtHeuristicsCacheSetCapacity
    data["__cublasLtHeuristicsCacheSetCapacity"] = <intptr_t>__cublasLtHeuristicsCacheSetCapacity

    global __cublasLtMatmul
    data["__cublasLtMatmul"] = <intptr_t>__cublasLtMatmul

    global __cublasLtMatrixTransform
    data["__cublasLtMatrixTransform"] = <intptr_t>__cublasLtMatrixTransform

    global __cublasLtMatrixLayoutCreate
    data["__cublasLtMatrixLayoutCreate"] = <intptr_t>__cublasLtMatrixLayoutCreate

    global __cublasLtMatrixLayoutDestroy
    data["__cublasLtMatrixLayoutDestroy"] = <intptr_t>__cublasLtMatrixLayoutDestroy

    global __cublasLtMatrixLayoutSetAttribute
    data["__cublasLtMatrixLayoutSetAttribute"] = <intptr_t>__cublasLtMatrixLayoutSetAttribute

    global __cublasLtMatrixLayoutGetAttribute
    data["__cublasLtMatrixLayoutGetAttribute"] = <intptr_t>__cublasLtMatrixLayoutGetAttribute

    global __cublasLtMatmulDescCreate
    data["__cublasLtMatmulDescCreate"] = <intptr_t>__cublasLtMatmulDescCreate

    global __cublasLtMatmulDescDestroy
    data["__cublasLtMatmulDescDestroy"] = <intptr_t>__cublasLtMatmulDescDestroy

    global __cublasLtMatmulDescSetAttribute
    data["__cublasLtMatmulDescSetAttribute"] = <intptr_t>__cublasLtMatmulDescSetAttribute

    global __cublasLtMatmulDescGetAttribute
    data["__cublasLtMatmulDescGetAttribute"] = <intptr_t>__cublasLtMatmulDescGetAttribute

    global __cublasLtMatrixTransformDescCreate
    data["__cublasLtMatrixTransformDescCreate"] = <intptr_t>__cublasLtMatrixTransformDescCreate

    global __cublasLtMatrixTransformDescDestroy
    data["__cublasLtMatrixTransformDescDestroy"] = <intptr_t>__cublasLtMatrixTransformDescDestroy

    global __cublasLtMatrixTransformDescSetAttribute
    data["__cublasLtMatrixTransformDescSetAttribute"] = <intptr_t>__cublasLtMatrixTransformDescSetAttribute

    global __cublasLtMatrixTransformDescGetAttribute
    data["__cublasLtMatrixTransformDescGetAttribute"] = <intptr_t>__cublasLtMatrixTransformDescGetAttribute

    global __cublasLtMatmulPreferenceCreate
    data["__cublasLtMatmulPreferenceCreate"] = <intptr_t>__cublasLtMatmulPreferenceCreate

    global __cublasLtMatmulPreferenceDestroy
    data["__cublasLtMatmulPreferenceDestroy"] = <intptr_t>__cublasLtMatmulPreferenceDestroy

    global __cublasLtMatmulPreferenceSetAttribute
    data["__cublasLtMatmulPreferenceSetAttribute"] = <intptr_t>__cublasLtMatmulPreferenceSetAttribute

    global __cublasLtMatmulPreferenceGetAttribute
    data["__cublasLtMatmulPreferenceGetAttribute"] = <intptr_t>__cublasLtMatmulPreferenceGetAttribute

    global __cublasLtMatmulAlgoGetHeuristic
    data["__cublasLtMatmulAlgoGetHeuristic"] = <intptr_t>__cublasLtMatmulAlgoGetHeuristic

    global __cublasLtMatmulAlgoGetIds
    data["__cublasLtMatmulAlgoGetIds"] = <intptr_t>__cublasLtMatmulAlgoGetIds

    global __cublasLtMatmulAlgoInit
    data["__cublasLtMatmulAlgoInit"] = <intptr_t>__cublasLtMatmulAlgoInit

    global __cublasLtMatmulAlgoCheck
    data["__cublasLtMatmulAlgoCheck"] = <intptr_t>__cublasLtMatmulAlgoCheck

    global __cublasLtMatmulAlgoCapGetAttribute
    data["__cublasLtMatmulAlgoCapGetAttribute"] = <intptr_t>__cublasLtMatmulAlgoCapGetAttribute

    global __cublasLtMatmulAlgoConfigSetAttribute
    data["__cublasLtMatmulAlgoConfigSetAttribute"] = <intptr_t>__cublasLtMatmulAlgoConfigSetAttribute

    global __cublasLtMatmulAlgoConfigGetAttribute
    data["__cublasLtMatmulAlgoConfigGetAttribute"] = <intptr_t>__cublasLtMatmulAlgoConfigGetAttribute

    global __cublasLtLoggerSetCallback
    data["__cublasLtLoggerSetCallback"] = <intptr_t>__cublasLtLoggerSetCallback

    global __cublasLtLoggerSetFile
    data["__cublasLtLoggerSetFile"] = <intptr_t>__cublasLtLoggerSetFile

    global __cublasLtLoggerOpenFile
    data["__cublasLtLoggerOpenFile"] = <intptr_t>__cublasLtLoggerOpenFile

    global __cublasLtLoggerSetLevel
    data["__cublasLtLoggerSetLevel"] = <intptr_t>__cublasLtLoggerSetLevel

    global __cublasLtLoggerSetMask
    data["__cublasLtLoggerSetMask"] = <intptr_t>__cublasLtLoggerSetMask

    global __cublasLtLoggerForceDisable
    data["__cublasLtLoggerForceDisable"] = <intptr_t>__cublasLtLoggerForceDisable

    global __cublasLtDisableCpuInstructionsSetMask
    data["__cublasLtDisableCpuInstructionsSetMask"] = <intptr_t>__cublasLtDisableCpuInstructionsSetMask

    global __cublasLtGroupedMatrixLayoutCreate
    data["__cublasLtGroupedMatrixLayoutCreate"] = <intptr_t>__cublasLtGroupedMatrixLayoutCreate

    global __cublasLtEmulationDescCreate
    data["__cublasLtEmulationDescCreate"] = <intptr_t>__cublasLtEmulationDescCreate

    global __cublasLtEmulationDescDestroy
    data["__cublasLtEmulationDescDestroy"] = <intptr_t>__cublasLtEmulationDescDestroy

    global __cublasLtEmulationDescSetAttribute
    data["__cublasLtEmulationDescSetAttribute"] = <intptr_t>__cublasLtEmulationDescSetAttribute

    global __cublasLtEmulationDescGetAttribute
    data["__cublasLtEmulationDescGetAttribute"] = <intptr_t>__cublasLtEmulationDescGetAttribute

    global __cublasLtMatmulAlgoGetHeuristicForStream
    data["__cublasLtMatmulAlgoGetHeuristicForStream"] = <intptr_t>__cublasLtMatmulAlgoGetHeuristicForStream

    global __cublasLtMatmulAlgoCheckForStream
    data["__cublasLtMatmulAlgoCheckForStream"] = <intptr_t>__cublasLtMatmulAlgoCheckForStream
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef uintptr_t load_library(const int driver_ver) except* with gil:
    return load_nvidia_dynamic_lib("cublasLt")._handle_uint


###############################################################################
# Wrapper functions
###############################################################################

cdef cublasStatus_t _cublasLtCreate(cublasLtHandle_t* lightHandle) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtCreate
    _check_or_init_cublasLt()
    if __cublasLtCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtCreate is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t*) noexcept nogil>__cublasLtCreate)(
        lightHandle)


cdef cublasStatus_t _cublasLtDestroy(cublasLtHandle_t lightHandle) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtDestroy
    _check_or_init_cublasLt()
    if __cublasLtDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtDestroy is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t) noexcept nogil>__cublasLtDestroy)(
        lightHandle)


cdef const char* _cublasLtGetStatusName(cublasStatus_t status) except?NULL nogil:
    global __cublasLtGetStatusName
    _check_or_init_cublasLt()
    if __cublasLtGetStatusName == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtGetStatusName is not found")
    return (<const char* (*)(cublasStatus_t) noexcept nogil>__cublasLtGetStatusName)(
        status)


cdef const char* _cublasLtGetStatusString(cublasStatus_t status) except?NULL nogil:
    global __cublasLtGetStatusString
    _check_or_init_cublasLt()
    if __cublasLtGetStatusString == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtGetStatusString is not found")
    return (<const char* (*)(cublasStatus_t) noexcept nogil>__cublasLtGetStatusString)(
        status)


cdef size_t _cublasLtGetVersion() except?0 nogil:
    global __cublasLtGetVersion
    _check_or_init_cublasLt()
    if __cublasLtGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtGetVersion is not found")
    return (<size_t (*)() noexcept nogil>__cublasLtGetVersion)(
        )


cdef size_t _cublasLtGetCudartVersion() except?0 nogil:
    global __cublasLtGetCudartVersion
    _check_or_init_cublasLt()
    if __cublasLtGetCudartVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtGetCudartVersion is not found")
    return (<size_t (*)() noexcept nogil>__cublasLtGetCudartVersion)(
        )


cdef cublasStatus_t _cublasLtGetProperty(libraryPropertyType type, int* value) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtGetProperty
    _check_or_init_cublasLt()
    if __cublasLtGetProperty == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtGetProperty is not found")
    return (<cublasStatus_t (*)(libraryPropertyType, int*) noexcept nogil>__cublasLtGetProperty)(
        type, value)


cdef cublasStatus_t _cublasLtHeuristicsCacheGetCapacity(size_t* capacity) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtHeuristicsCacheGetCapacity
    _check_or_init_cublasLt()
    if __cublasLtHeuristicsCacheGetCapacity == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtHeuristicsCacheGetCapacity is not found")
    return (<cublasStatus_t (*)(size_t*) noexcept nogil>__cublasLtHeuristicsCacheGetCapacity)(
        capacity)


cdef cublasStatus_t _cublasLtHeuristicsCacheSetCapacity(size_t capacity) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtHeuristicsCacheSetCapacity
    _check_or_init_cublasLt()
    if __cublasLtHeuristicsCacheSetCapacity == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtHeuristicsCacheSetCapacity is not found")
    return (<cublasStatus_t (*)(size_t) noexcept nogil>__cublasLtHeuristicsCacheSetCapacity)(
        capacity)


cdef cublasStatus_t _cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc, const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc, const void* B, cublasLtMatrixLayout_t Bdesc, const void* beta, const void* C, cublasLtMatrixLayout_t Cdesc, void* D, cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo, void* workspace, size_t workspaceSizeInBytes, cudaStream_t stream) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmul
    _check_or_init_cublasLt()
    if __cublasLtMatmul == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmul is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) noexcept nogil>__cublasLtMatmul)(
        lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes, stream)


cdef cublasStatus_t _cublasLtMatrixTransform(cublasLtHandle_t lightHandle, cublasLtMatrixTransformDesc_t transformDesc, const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc, const void* beta, const void* B, cublasLtMatrixLayout_t Bdesc, void* C, cublasLtMatrixLayout_t Cdesc, cudaStream_t stream) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixTransform
    _check_or_init_cublasLt()
    if __cublasLtMatrixTransform == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixTransform is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatrixTransformDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t, cudaStream_t) noexcept nogil>__cublasLtMatrixTransform)(
        lightHandle, transformDesc, alpha, A, Adesc, beta, B, Bdesc, C, Cdesc, stream)


cdef cublasStatus_t _cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* matLayout, cudaDataType type, uint64_t rows, uint64_t cols, int64_t ld) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixLayoutCreate
    _check_or_init_cublasLt()
    if __cublasLtMatrixLayoutCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixLayoutCreate is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType, uint64_t, uint64_t, int64_t) noexcept nogil>__cublasLtMatrixLayoutCreate)(
        matLayout, type, rows, cols, ld)


cdef cublasStatus_t _cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixLayoutDestroy
    _check_or_init_cublasLt()
    if __cublasLtMatrixLayoutDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixLayoutDestroy is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixLayout_t) noexcept nogil>__cublasLtMatrixLayoutDestroy)(
        matLayout)


cdef cublasStatus_t _cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout, cublasLtMatrixLayoutAttribute_t attr, const void* buf, size_t sizeInBytes) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixLayoutSetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatrixLayoutSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixLayoutSetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t) noexcept nogil>__cublasLtMatrixLayoutSetAttribute)(
        matLayout, attr, buf, sizeInBytes)


cdef cublasStatus_t _cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t matLayout, cublasLtMatrixLayoutAttribute_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixLayoutGetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatrixLayoutGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixLayoutGetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, void*, size_t, size_t*) noexcept nogil>__cublasLtMatrixLayoutGetAttribute)(
        matLayout, attr, buf, sizeInBytes, sizeWritten)


cdef cublasStatus_t _cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* matmulDesc, cublasComputeType_t computeType, cudaDataType_t scaleType) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulDescCreate
    _check_or_init_cublasLt()
    if __cublasLtMatmulDescCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulDescCreate is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t) noexcept nogil>__cublasLtMatmulDescCreate)(
        matmulDesc, computeType, scaleType)


cdef cublasStatus_t _cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulDescDestroy
    _check_or_init_cublasLt()
    if __cublasLtMatmulDescDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulDescDestroy is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulDesc_t) noexcept nogil>__cublasLtMatmulDescDestroy)(
        matmulDesc)


cdef cublasStatus_t _cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc, cublasLtMatmulDescAttributes_t attr, const void* buf, size_t sizeInBytes) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulDescSetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatmulDescSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulDescSetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t) noexcept nogil>__cublasLtMatmulDescSetAttribute)(
        matmulDesc, attr, buf, sizeInBytes)


cdef cublasStatus_t _cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t matmulDesc, cublasLtMatmulDescAttributes_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulDescGetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatmulDescGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulDescGetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, void*, size_t, size_t*) noexcept nogil>__cublasLtMatmulDescGetAttribute)(
        matmulDesc, attr, buf, sizeInBytes, sizeWritten)


cdef cublasStatus_t _cublasLtMatrixTransformDescCreate(cublasLtMatrixTransformDesc_t* transformDesc, cudaDataType scaleType) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixTransformDescCreate
    _check_or_init_cublasLt()
    if __cublasLtMatrixTransformDescCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixTransformDescCreate is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixTransformDesc_t*, cudaDataType) noexcept nogil>__cublasLtMatrixTransformDescCreate)(
        transformDesc, scaleType)


cdef cublasStatus_t _cublasLtMatrixTransformDescDestroy(cublasLtMatrixTransformDesc_t transformDesc) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixTransformDescDestroy
    _check_or_init_cublasLt()
    if __cublasLtMatrixTransformDescDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixTransformDescDestroy is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixTransformDesc_t) noexcept nogil>__cublasLtMatrixTransformDescDestroy)(
        transformDesc)


cdef cublasStatus_t _cublasLtMatrixTransformDescSetAttribute(cublasLtMatrixTransformDesc_t transformDesc, cublasLtMatrixTransformDescAttributes_t attr, const void* buf, size_t sizeInBytes) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixTransformDescSetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatrixTransformDescSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixTransformDescSetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixTransformDesc_t, cublasLtMatrixTransformDescAttributes_t, const void*, size_t) noexcept nogil>__cublasLtMatrixTransformDescSetAttribute)(
        transformDesc, attr, buf, sizeInBytes)


cdef cublasStatus_t _cublasLtMatrixTransformDescGetAttribute(cublasLtMatrixTransformDesc_t transformDesc, cublasLtMatrixTransformDescAttributes_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatrixTransformDescGetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatrixTransformDescGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatrixTransformDescGetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixTransformDesc_t, cublasLtMatrixTransformDescAttributes_t, void*, size_t, size_t*) noexcept nogil>__cublasLtMatrixTransformDescGetAttribute)(
        transformDesc, attr, buf, sizeInBytes, sizeWritten)


cdef cublasStatus_t _cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* pref) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulPreferenceCreate
    _check_or_init_cublasLt()
    if __cublasLtMatmulPreferenceCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulPreferenceCreate is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulPreference_t*) noexcept nogil>__cublasLtMatmulPreferenceCreate)(
        pref)


cdef cublasStatus_t _cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulPreferenceDestroy
    _check_or_init_cublasLt()
    if __cublasLtMatmulPreferenceDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulPreferenceDestroy is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulPreference_t) noexcept nogil>__cublasLtMatmulPreferenceDestroy)(
        pref)


cdef cublasStatus_t _cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref, cublasLtMatmulPreferenceAttributes_t attr, const void* buf, size_t sizeInBytes) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulPreferenceSetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatmulPreferenceSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulPreferenceSetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t) noexcept nogil>__cublasLtMatmulPreferenceSetAttribute)(
        pref, attr, buf, sizeInBytes)


cdef cublasStatus_t _cublasLtMatmulPreferenceGetAttribute(cublasLtMatmulPreference_t pref, cublasLtMatmulPreferenceAttributes_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulPreferenceGetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatmulPreferenceGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulPreferenceGetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, void*, size_t, size_t*) noexcept nogil>__cublasLtMatmulPreferenceGetAttribute)(
        pref, attr, buf, sizeInBytes, sizeWritten)


cdef cublasStatus_t _cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc, cublasLtMatmulPreference_t preference, int requestedAlgoCount, cublasLtMatmulHeuristicResult_t heuristicResultsArray[], int* returnAlgoCount) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoGetHeuristic
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoGetHeuristic == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoGetHeuristic is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*) noexcept nogil>__cublasLtMatmulAlgoGetHeuristic)(
        lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference, requestedAlgoCount, heuristicResultsArray, returnAlgoCount)


cdef cublasStatus_t _cublasLtMatmulAlgoGetIds(cublasLtHandle_t lightHandle, cublasComputeType_t computeType, cudaDataType_t scaleType, cudaDataType_t Atype, cudaDataType_t Btype, cudaDataType_t Ctype, cudaDataType_t Dtype, int requestedAlgoCount, int algoIdsArray[], int* returnAlgoCount) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoGetIds
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoGetIds == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoGetIds is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t, cublasComputeType_t, cudaDataType_t, cudaDataType_t, cudaDataType_t, cudaDataType_t, cudaDataType_t, int, int*, int*) noexcept nogil>__cublasLtMatmulAlgoGetIds)(
        lightHandle, computeType, scaleType, Atype, Btype, Ctype, Dtype, requestedAlgoCount, algoIdsArray, returnAlgoCount)


cdef cublasStatus_t _cublasLtMatmulAlgoInit(cublasLtHandle_t lightHandle, cublasComputeType_t computeType, cudaDataType_t scaleType, cudaDataType_t Atype, cudaDataType_t Btype, cudaDataType_t Ctype, cudaDataType_t Dtype, int algoId, cublasLtMatmulAlgo_t* algo) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoInit
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoInit is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t, cublasComputeType_t, cudaDataType_t, cudaDataType_t, cudaDataType_t, cudaDataType_t, cudaDataType_t, int, cublasLtMatmulAlgo_t*) noexcept nogil>__cublasLtMatmulAlgoInit)(
        lightHandle, computeType, scaleType, Atype, Btype, Ctype, Dtype, algoId, algo)


cdef cublasStatus_t _cublasLtMatmulAlgoCheck(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo, cublasLtMatmulHeuristicResult_t* result) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoCheck
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoCheck == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoCheck is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, cublasLtMatmulHeuristicResult_t*) noexcept nogil>__cublasLtMatmulAlgoCheck)(
        lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, algo, result)


cdef cublasStatus_t _cublasLtMatmulAlgoCapGetAttribute(const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoCapAttributes_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoCapGetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoCapGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoCapGetAttribute is not found")
    return (<cublasStatus_t (*)(const cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoCapAttributes_t, void*, size_t, size_t*) noexcept nogil>__cublasLtMatmulAlgoCapGetAttribute)(
        algo, attr, buf, sizeInBytes, sizeWritten)


cdef cublasStatus_t _cublasLtMatmulAlgoConfigSetAttribute(cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr, const void* buf, size_t sizeInBytes) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoConfigSetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoConfigSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoConfigSetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoConfigAttributes_t, const void*, size_t) noexcept nogil>__cublasLtMatmulAlgoConfigSetAttribute)(
        algo, attr, buf, sizeInBytes)


cdef cublasStatus_t _cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoConfigGetAttribute
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoConfigGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoConfigGetAttribute is not found")
    return (<cublasStatus_t (*)(const cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoConfigAttributes_t, void*, size_t, size_t*) noexcept nogil>__cublasLtMatmulAlgoConfigGetAttribute)(
        algo, attr, buf, sizeInBytes, sizeWritten)


cdef cublasStatus_t _cublasLtLoggerSetCallback(cublasLtLoggerCallback_t callback) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtLoggerSetCallback
    _check_or_init_cublasLt()
    if __cublasLtLoggerSetCallback == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtLoggerSetCallback is not found")
    return (<cublasStatus_t (*)(cublasLtLoggerCallback_t) noexcept nogil>__cublasLtLoggerSetCallback)(
        callback)


cdef cublasStatus_t _cublasLtLoggerSetFile(FILE* file) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtLoggerSetFile
    _check_or_init_cublasLt()
    if __cublasLtLoggerSetFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtLoggerSetFile is not found")
    return (<cublasStatus_t (*)(FILE*) noexcept nogil>__cublasLtLoggerSetFile)(
        file)


cdef cublasStatus_t _cublasLtLoggerOpenFile(const char* logFile) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtLoggerOpenFile
    _check_or_init_cublasLt()
    if __cublasLtLoggerOpenFile == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtLoggerOpenFile is not found")
    return (<cublasStatus_t (*)(const char*) noexcept nogil>__cublasLtLoggerOpenFile)(
        logFile)


cdef cublasStatus_t _cublasLtLoggerSetLevel(int level) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtLoggerSetLevel
    _check_or_init_cublasLt()
    if __cublasLtLoggerSetLevel == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtLoggerSetLevel is not found")
    return (<cublasStatus_t (*)(int) noexcept nogil>__cublasLtLoggerSetLevel)(
        level)


cdef cublasStatus_t _cublasLtLoggerSetMask(int mask) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtLoggerSetMask
    _check_or_init_cublasLt()
    if __cublasLtLoggerSetMask == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtLoggerSetMask is not found")
    return (<cublasStatus_t (*)(int) noexcept nogil>__cublasLtLoggerSetMask)(
        mask)


cdef cublasStatus_t _cublasLtLoggerForceDisable() except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtLoggerForceDisable
    _check_or_init_cublasLt()
    if __cublasLtLoggerForceDisable == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtLoggerForceDisable is not found")
    return (<cublasStatus_t (*)() noexcept nogil>__cublasLtLoggerForceDisable)(
        )


cdef unsigned _cublasLtDisableCpuInstructionsSetMask(unsigned mask) except?0 nogil:
    global __cublasLtDisableCpuInstructionsSetMask
    _check_or_init_cublasLt()
    if __cublasLtDisableCpuInstructionsSetMask == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtDisableCpuInstructionsSetMask is not found")
    return (<unsigned (*)(unsigned) noexcept nogil>__cublasLtDisableCpuInstructionsSetMask)(
        mask)


cdef cublasStatus_t _cublasLtGroupedMatrixLayoutCreate(cublasLtMatrixLayout_t* matLayout, cudaDataType type, int groupCount, const void* rows_array, const void* cols_array, const void* ld_array) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtGroupedMatrixLayoutCreate
    _check_or_init_cublasLt()
    if __cublasLtGroupedMatrixLayoutCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtGroupedMatrixLayoutCreate is not found")
    return (<cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType, int, const void*, const void*, const void*) noexcept nogil>__cublasLtGroupedMatrixLayoutCreate)(
        matLayout, type, groupCount, rows_array, cols_array, ld_array)


cdef cublasStatus_t _cublasLtEmulationDescCreate(cublasLtEmulationDesc_t* emulationDesc) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtEmulationDescCreate
    _check_or_init_cublasLt()
    if __cublasLtEmulationDescCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtEmulationDescCreate is not found")
    return (<cublasStatus_t (*)(cublasLtEmulationDesc_t*) noexcept nogil>__cublasLtEmulationDescCreate)(
        emulationDesc)


cdef cublasStatus_t _cublasLtEmulationDescDestroy(cublasLtEmulationDesc_t emulationDesc) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtEmulationDescDestroy
    _check_or_init_cublasLt()
    if __cublasLtEmulationDescDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtEmulationDescDestroy is not found")
    return (<cublasStatus_t (*)(cublasLtEmulationDesc_t) noexcept nogil>__cublasLtEmulationDescDestroy)(
        emulationDesc)


cdef cublasStatus_t _cublasLtEmulationDescSetAttribute(cublasLtEmulationDesc_t emulationDesc, cublasLtEmulationDescAttributes_t attr, const void* buf, size_t sizeInBytes) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtEmulationDescSetAttribute
    _check_or_init_cublasLt()
    if __cublasLtEmulationDescSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtEmulationDescSetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtEmulationDesc_t, cublasLtEmulationDescAttributes_t, const void*, size_t) noexcept nogil>__cublasLtEmulationDescSetAttribute)(
        emulationDesc, attr, buf, sizeInBytes)


cdef cublasStatus_t _cublasLtEmulationDescGetAttribute(cublasLtEmulationDesc_t emulationDesc, cublasLtEmulationDescAttributes_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtEmulationDescGetAttribute
    _check_or_init_cublasLt()
    if __cublasLtEmulationDescGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtEmulationDescGetAttribute is not found")
    return (<cublasStatus_t (*)(cublasLtEmulationDesc_t, cublasLtEmulationDescAttributes_t, void*, size_t, size_t*) noexcept nogil>__cublasLtEmulationDescGetAttribute)(
        emulationDesc, attr, buf, sizeInBytes, sizeWritten)


cdef cublasStatus_t _cublasLtMatmulAlgoGetHeuristicForStream(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc, cublasLtMatmulPreference_t preference, int requestedAlgoCount, cublasLtMatmulHeuristicResult_t heuristicResultsArray[], int* returnAlgoCount, cudaStream_t stream) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoGetHeuristicForStream
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoGetHeuristicForStream == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoGetHeuristicForStream is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*, cudaStream_t) noexcept nogil>__cublasLtMatmulAlgoGetHeuristicForStream)(
        lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference, requestedAlgoCount, heuristicResultsArray, returnAlgoCount, stream)


cdef cublasStatus_t _cublasLtMatmulAlgoCheckForStream(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo, cublasLtMatmulHeuristicResult_t* result, cudaStream_t stream) except?_CUBLASSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasLtMatmulAlgoCheckForStream
    _check_or_init_cublasLt()
    if __cublasLtMatmulAlgoCheckForStream == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasLtMatmulAlgoCheckForStream is not found")
    return (<cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, cublasLtMatmulHeuristicResult_t*, cudaStream_t) noexcept nogil>__cublasLtMatmulAlgoCheckForStream)(
        lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, algo, result, stream)
