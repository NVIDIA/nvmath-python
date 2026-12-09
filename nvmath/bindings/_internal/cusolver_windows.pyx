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
    intptr_t,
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

cdef int _cyb___py_cusolver_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .utils import FunctionNotFoundError, NotSupportedError

from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################

cdef void* __cusolverGetProperty = NULL
cdef void* __cusolverGetVersion = NULL

cdef int _init_cusolver() except -1 nogil:
    global _cyb___py_cusolver_init

    cdef int err
    cdef uintptr_t handle
    cdef int driver_ver
    with gil, _cyb_symbol_lock:
        if _cyb___py_cusolver_init: return 0

        driver_ver = _cyb_get_cuda_version()
        handle = load_library(driver_ver)
        global __cusolverGetProperty
        __cusolverGetProperty = _cyb_GetProcAddress(<HMODULE>handle, 'cusolverGetProperty')

        global __cusolverGetVersion
        __cusolverGetVersion = _cyb_GetProcAddress(<HMODULE>handle, 'cusolverGetVersion')

        _cyb_atomic_int_store(<int *>&_cyb___py_cusolver_init, 1)
        return 0

cdef inline int _check_or_init_cusolver() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_cusolver_init):
        return 0

    return _init_cusolver()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_cusolver()
    cdef dict data = {}
    global __cusolverGetProperty
    data["__cusolverGetProperty"] = <intptr_t>__cusolverGetProperty

    global __cusolverGetVersion
    data["__cusolverGetVersion"] = <intptr_t>__cusolverGetVersion
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef uintptr_t load_library(const int driver_ver) except* with gil:
    return load_nvidia_dynamic_lib("cusolver")._handle_uint


###############################################################################
# Wrapper functions
###############################################################################

cdef cusolverStatus_t _cusolverGetProperty(libraryPropertyType type, int* value) except?_CUSOLVERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusolverGetProperty
    _check_or_init_cusolver()
    if __cusolverGetProperty == NULL:
        with gil:
            raise FunctionNotFoundError("function cusolverGetProperty is not found")
    return (<cusolverStatus_t (*)(libraryPropertyType, int*) noexcept nogil>__cusolverGetProperty)(
        type, value)


cdef cusolverStatus_t _cusolverGetVersion(int* version) except?_CUSOLVERSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cusolverGetVersion
    _check_or_init_cusolver()
    if __cusolverGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function cusolverGetVersion is not found")
    return (<cusolverStatus_t (*)(int*) noexcept nogil>__cusolverGetVersion)(
        version)
