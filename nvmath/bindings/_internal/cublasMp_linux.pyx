# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.8.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int64_t,
    intptr_t,
    uint32_t,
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

cdef int _cyb___py_cublasMp_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .utils import FunctionNotFoundError, NotSupportedError
from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################

cdef void* __cublasMpCreate = NULL
cdef void* __cublasMpDestroy = NULL
cdef void* __cublasMpSetStream = NULL
cdef void* __cublasMpGetStream = NULL
cdef void* __cublasMpSetEmulationStrategy = NULL
cdef void* __cublasMpGetEmulationStrategy = NULL
cdef void* __cublasMpGetVersion = NULL
cdef void* __cublasMpGridCreate = NULL
cdef void* __cublasMpGridDestroy = NULL
cdef void* __cublasMpBufferRegister = NULL
cdef void* __cublasMpBufferDeregister = NULL
cdef void* __cublasMpMatrixDescriptorCreate = NULL
cdef void* __cublasMpMatrixDescriptorDestroy = NULL
cdef void* __cublasMpMatrixDescriptorInit = NULL
cdef void* __cublasMpMatmulDescriptorCreate = NULL
cdef void* __cublasMpMatmulDescriptorDestroy = NULL
cdef void* __cublasMpMatmulDescriptorInit = NULL
cdef void* __cublasMpMatmulDescriptorSetAttribute = NULL
cdef void* __cublasMpMatmulDescriptorGetAttribute = NULL
cdef void* __cublasMpTrsm_bufferSize = NULL
cdef void* __cublasMpTrsm = NULL
cdef void* __cublasMpGemm_bufferSize = NULL
cdef void* __cublasMpGemm = NULL
cdef void* __cublasMpMatmul_bufferSize = NULL
cdef void* __cublasMpMatmul = NULL
cdef void* __cublasMpSyrk_bufferSize = NULL
cdef void* __cublasMpSyrk = NULL
cdef void* __cublasMpNumroc = NULL
cdef void* __cublasMpGetStatusString = NULL
cdef void* __cublasMpGemr2D_bufferSize = NULL
cdef void* __cublasMpGemr2D = NULL
cdef void* __cublasMpTrmr2D_bufferSize = NULL
cdef void* __cublasMpTrmr2D = NULL
cdef void* __cublasMpGeadd_bufferSize = NULL
cdef void* __cublasMpGeadd = NULL
cdef void* __cublasMpTradd_bufferSize = NULL
cdef void* __cublasMpTradd = NULL
cdef void* __cublasMpMalloc = NULL
cdef void* __cublasMpFree = NULL

cdef int _init_cublasMp() except -1 nogil:
    global _cyb___py_cublasMp_init
    cdef void* handle = NULL
    with gil, _cyb_symbol_lock:
        if _cyb___py_cublasMp_init: return 0

        global __cublasMpCreate
        __cublasMpCreate = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpCreate')
        if __cublasMpCreate == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpCreate = _cyb_dlsym(handle, 'cublasMpCreate')

        global __cublasMpDestroy
        __cublasMpDestroy = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpDestroy')
        if __cublasMpDestroy == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpDestroy = _cyb_dlsym(handle, 'cublasMpDestroy')

        global __cublasMpSetStream
        __cublasMpSetStream = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpSetStream')
        if __cublasMpSetStream == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpSetStream = _cyb_dlsym(handle, 'cublasMpSetStream')

        global __cublasMpGetStream
        __cublasMpGetStream = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGetStream')
        if __cublasMpGetStream == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGetStream = _cyb_dlsym(handle, 'cublasMpGetStream')

        global __cublasMpSetEmulationStrategy
        __cublasMpSetEmulationStrategy = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpSetEmulationStrategy')
        if __cublasMpSetEmulationStrategy == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpSetEmulationStrategy = _cyb_dlsym(handle, 'cublasMpSetEmulationStrategy')

        global __cublasMpGetEmulationStrategy
        __cublasMpGetEmulationStrategy = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGetEmulationStrategy')
        if __cublasMpGetEmulationStrategy == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGetEmulationStrategy = _cyb_dlsym(handle, 'cublasMpGetEmulationStrategy')

        global __cublasMpGetVersion
        __cublasMpGetVersion = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGetVersion')
        if __cublasMpGetVersion == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGetVersion = _cyb_dlsym(handle, 'cublasMpGetVersion')

        global __cublasMpGridCreate
        __cublasMpGridCreate = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGridCreate')
        if __cublasMpGridCreate == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGridCreate = _cyb_dlsym(handle, 'cublasMpGridCreate')

        global __cublasMpGridDestroy
        __cublasMpGridDestroy = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGridDestroy')
        if __cublasMpGridDestroy == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGridDestroy = _cyb_dlsym(handle, 'cublasMpGridDestroy')

        global __cublasMpBufferRegister
        __cublasMpBufferRegister = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpBufferRegister')
        if __cublasMpBufferRegister == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpBufferRegister = _cyb_dlsym(handle, 'cublasMpBufferRegister')

        global __cublasMpBufferDeregister
        __cublasMpBufferDeregister = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpBufferDeregister')
        if __cublasMpBufferDeregister == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpBufferDeregister = _cyb_dlsym(handle, 'cublasMpBufferDeregister')

        global __cublasMpMatrixDescriptorCreate
        __cublasMpMatrixDescriptorCreate = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatrixDescriptorCreate')
        if __cublasMpMatrixDescriptorCreate == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatrixDescriptorCreate = _cyb_dlsym(handle, 'cublasMpMatrixDescriptorCreate')

        global __cublasMpMatrixDescriptorDestroy
        __cublasMpMatrixDescriptorDestroy = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatrixDescriptorDestroy')
        if __cublasMpMatrixDescriptorDestroy == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatrixDescriptorDestroy = _cyb_dlsym(handle, 'cublasMpMatrixDescriptorDestroy')

        global __cublasMpMatrixDescriptorInit
        __cublasMpMatrixDescriptorInit = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatrixDescriptorInit')
        if __cublasMpMatrixDescriptorInit == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatrixDescriptorInit = _cyb_dlsym(handle, 'cublasMpMatrixDescriptorInit')

        global __cublasMpMatmulDescriptorCreate
        __cublasMpMatmulDescriptorCreate = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatmulDescriptorCreate')
        if __cublasMpMatmulDescriptorCreate == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatmulDescriptorCreate = _cyb_dlsym(handle, 'cublasMpMatmulDescriptorCreate')

        global __cublasMpMatmulDescriptorDestroy
        __cublasMpMatmulDescriptorDestroy = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatmulDescriptorDestroy')
        if __cublasMpMatmulDescriptorDestroy == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatmulDescriptorDestroy = _cyb_dlsym(handle, 'cublasMpMatmulDescriptorDestroy')

        global __cublasMpMatmulDescriptorInit
        __cublasMpMatmulDescriptorInit = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatmulDescriptorInit')
        if __cublasMpMatmulDescriptorInit == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatmulDescriptorInit = _cyb_dlsym(handle, 'cublasMpMatmulDescriptorInit')

        global __cublasMpMatmulDescriptorSetAttribute
        __cublasMpMatmulDescriptorSetAttribute = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatmulDescriptorSetAttribute')
        if __cublasMpMatmulDescriptorSetAttribute == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatmulDescriptorSetAttribute = _cyb_dlsym(handle, 'cublasMpMatmulDescriptorSetAttribute')

        global __cublasMpMatmulDescriptorGetAttribute
        __cublasMpMatmulDescriptorGetAttribute = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatmulDescriptorGetAttribute')
        if __cublasMpMatmulDescriptorGetAttribute == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatmulDescriptorGetAttribute = _cyb_dlsym(handle, 'cublasMpMatmulDescriptorGetAttribute')

        global __cublasMpTrsm_bufferSize
        __cublasMpTrsm_bufferSize = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpTrsm_bufferSize')
        if __cublasMpTrsm_bufferSize == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpTrsm_bufferSize = _cyb_dlsym(handle, 'cublasMpTrsm_bufferSize')

        global __cublasMpTrsm
        __cublasMpTrsm = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpTrsm')
        if __cublasMpTrsm == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpTrsm = _cyb_dlsym(handle, 'cublasMpTrsm')

        global __cublasMpGemm_bufferSize
        __cublasMpGemm_bufferSize = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGemm_bufferSize')
        if __cublasMpGemm_bufferSize == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGemm_bufferSize = _cyb_dlsym(handle, 'cublasMpGemm_bufferSize')

        global __cublasMpGemm
        __cublasMpGemm = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGemm')
        if __cublasMpGemm == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGemm = _cyb_dlsym(handle, 'cublasMpGemm')

        global __cublasMpMatmul_bufferSize
        __cublasMpMatmul_bufferSize = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatmul_bufferSize')
        if __cublasMpMatmul_bufferSize == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatmul_bufferSize = _cyb_dlsym(handle, 'cublasMpMatmul_bufferSize')

        global __cublasMpMatmul
        __cublasMpMatmul = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMatmul')
        if __cublasMpMatmul == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMatmul = _cyb_dlsym(handle, 'cublasMpMatmul')

        global __cublasMpSyrk_bufferSize
        __cublasMpSyrk_bufferSize = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpSyrk_bufferSize')
        if __cublasMpSyrk_bufferSize == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpSyrk_bufferSize = _cyb_dlsym(handle, 'cublasMpSyrk_bufferSize')

        global __cublasMpSyrk
        __cublasMpSyrk = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpSyrk')
        if __cublasMpSyrk == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpSyrk = _cyb_dlsym(handle, 'cublasMpSyrk')

        global __cublasMpNumroc
        __cublasMpNumroc = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpNumroc')
        if __cublasMpNumroc == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpNumroc = _cyb_dlsym(handle, 'cublasMpNumroc')

        global __cublasMpGetStatusString
        __cublasMpGetStatusString = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGetStatusString')
        if __cublasMpGetStatusString == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGetStatusString = _cyb_dlsym(handle, 'cublasMpGetStatusString')

        global __cublasMpGemr2D_bufferSize
        __cublasMpGemr2D_bufferSize = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGemr2D_bufferSize')
        if __cublasMpGemr2D_bufferSize == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGemr2D_bufferSize = _cyb_dlsym(handle, 'cublasMpGemr2D_bufferSize')

        global __cublasMpGemr2D
        __cublasMpGemr2D = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGemr2D')
        if __cublasMpGemr2D == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGemr2D = _cyb_dlsym(handle, 'cublasMpGemr2D')

        global __cublasMpTrmr2D_bufferSize
        __cublasMpTrmr2D_bufferSize = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpTrmr2D_bufferSize')
        if __cublasMpTrmr2D_bufferSize == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpTrmr2D_bufferSize = _cyb_dlsym(handle, 'cublasMpTrmr2D_bufferSize')

        global __cublasMpTrmr2D
        __cublasMpTrmr2D = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpTrmr2D')
        if __cublasMpTrmr2D == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpTrmr2D = _cyb_dlsym(handle, 'cublasMpTrmr2D')

        global __cublasMpGeadd_bufferSize
        __cublasMpGeadd_bufferSize = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGeadd_bufferSize')
        if __cublasMpGeadd_bufferSize == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGeadd_bufferSize = _cyb_dlsym(handle, 'cublasMpGeadd_bufferSize')

        global __cublasMpGeadd
        __cublasMpGeadd = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpGeadd')
        if __cublasMpGeadd == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpGeadd = _cyb_dlsym(handle, 'cublasMpGeadd')

        global __cublasMpTradd_bufferSize
        __cublasMpTradd_bufferSize = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpTradd_bufferSize')
        if __cublasMpTradd_bufferSize == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpTradd_bufferSize = _cyb_dlsym(handle, 'cublasMpTradd_bufferSize')

        global __cublasMpTradd
        __cublasMpTradd = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpTradd')
        if __cublasMpTradd == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpTradd = _cyb_dlsym(handle, 'cublasMpTradd')

        global __cublasMpMalloc
        __cublasMpMalloc = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpMalloc')
        if __cublasMpMalloc == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpMalloc = _cyb_dlsym(handle, 'cublasMpMalloc')

        global __cublasMpFree
        __cublasMpFree = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'cublasMpFree')
        if __cublasMpFree == NULL:
            if handle == NULL:
                handle = load_library()
            __cublasMpFree = _cyb_dlsym(handle, 'cublasMpFree')

        _cyb_atomic_int_store(<int *>&_cyb___py_cublasMp_init, 1)
        return 0

cdef inline int _check_or_init_cublasMp() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_cublasMp_init):
        return 0

    return _init_cublasMp()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_cublasMp()
    cdef dict data = {}
    global __cublasMpCreate
    data["__cublasMpCreate"] = <intptr_t>__cublasMpCreate

    global __cublasMpDestroy
    data["__cublasMpDestroy"] = <intptr_t>__cublasMpDestroy

    global __cublasMpSetStream
    data["__cublasMpSetStream"] = <intptr_t>__cublasMpSetStream

    global __cublasMpGetStream
    data["__cublasMpGetStream"] = <intptr_t>__cublasMpGetStream

    global __cublasMpSetEmulationStrategy
    data["__cublasMpSetEmulationStrategy"] = <intptr_t>__cublasMpSetEmulationStrategy

    global __cublasMpGetEmulationStrategy
    data["__cublasMpGetEmulationStrategy"] = <intptr_t>__cublasMpGetEmulationStrategy

    global __cublasMpGetVersion
    data["__cublasMpGetVersion"] = <intptr_t>__cublasMpGetVersion

    global __cublasMpGridCreate
    data["__cublasMpGridCreate"] = <intptr_t>__cublasMpGridCreate

    global __cublasMpGridDestroy
    data["__cublasMpGridDestroy"] = <intptr_t>__cublasMpGridDestroy

    global __cublasMpBufferRegister
    data["__cublasMpBufferRegister"] = <intptr_t>__cublasMpBufferRegister

    global __cublasMpBufferDeregister
    data["__cublasMpBufferDeregister"] = <intptr_t>__cublasMpBufferDeregister

    global __cublasMpMatrixDescriptorCreate
    data["__cublasMpMatrixDescriptorCreate"] = <intptr_t>__cublasMpMatrixDescriptorCreate

    global __cublasMpMatrixDescriptorDestroy
    data["__cublasMpMatrixDescriptorDestroy"] = <intptr_t>__cublasMpMatrixDescriptorDestroy

    global __cublasMpMatrixDescriptorInit
    data["__cublasMpMatrixDescriptorInit"] = <intptr_t>__cublasMpMatrixDescriptorInit

    global __cublasMpMatmulDescriptorCreate
    data["__cublasMpMatmulDescriptorCreate"] = <intptr_t>__cublasMpMatmulDescriptorCreate

    global __cublasMpMatmulDescriptorDestroy
    data["__cublasMpMatmulDescriptorDestroy"] = <intptr_t>__cublasMpMatmulDescriptorDestroy

    global __cublasMpMatmulDescriptorInit
    data["__cublasMpMatmulDescriptorInit"] = <intptr_t>__cublasMpMatmulDescriptorInit

    global __cublasMpMatmulDescriptorSetAttribute
    data["__cublasMpMatmulDescriptorSetAttribute"] = <intptr_t>__cublasMpMatmulDescriptorSetAttribute

    global __cublasMpMatmulDescriptorGetAttribute
    data["__cublasMpMatmulDescriptorGetAttribute"] = <intptr_t>__cublasMpMatmulDescriptorGetAttribute

    global __cublasMpTrsm_bufferSize
    data["__cublasMpTrsm_bufferSize"] = <intptr_t>__cublasMpTrsm_bufferSize

    global __cublasMpTrsm
    data["__cublasMpTrsm"] = <intptr_t>__cublasMpTrsm

    global __cublasMpGemm_bufferSize
    data["__cublasMpGemm_bufferSize"] = <intptr_t>__cublasMpGemm_bufferSize

    global __cublasMpGemm
    data["__cublasMpGemm"] = <intptr_t>__cublasMpGemm

    global __cublasMpMatmul_bufferSize
    data["__cublasMpMatmul_bufferSize"] = <intptr_t>__cublasMpMatmul_bufferSize

    global __cublasMpMatmul
    data["__cublasMpMatmul"] = <intptr_t>__cublasMpMatmul

    global __cublasMpSyrk_bufferSize
    data["__cublasMpSyrk_bufferSize"] = <intptr_t>__cublasMpSyrk_bufferSize

    global __cublasMpSyrk
    data["__cublasMpSyrk"] = <intptr_t>__cublasMpSyrk

    global __cublasMpNumroc
    data["__cublasMpNumroc"] = <intptr_t>__cublasMpNumroc

    global __cublasMpGetStatusString
    data["__cublasMpGetStatusString"] = <intptr_t>__cublasMpGetStatusString

    global __cublasMpGemr2D_bufferSize
    data["__cublasMpGemr2D_bufferSize"] = <intptr_t>__cublasMpGemr2D_bufferSize

    global __cublasMpGemr2D
    data["__cublasMpGemr2D"] = <intptr_t>__cublasMpGemr2D

    global __cublasMpTrmr2D_bufferSize
    data["__cublasMpTrmr2D_bufferSize"] = <intptr_t>__cublasMpTrmr2D_bufferSize

    global __cublasMpTrmr2D
    data["__cublasMpTrmr2D"] = <intptr_t>__cublasMpTrmr2D

    global __cublasMpGeadd_bufferSize
    data["__cublasMpGeadd_bufferSize"] = <intptr_t>__cublasMpGeadd_bufferSize

    global __cublasMpGeadd
    data["__cublasMpGeadd"] = <intptr_t>__cublasMpGeadd

    global __cublasMpTradd_bufferSize
    data["__cublasMpTradd_bufferSize"] = <intptr_t>__cublasMpTradd_bufferSize

    global __cublasMpTradd
    data["__cublasMpTradd"] = <intptr_t>__cublasMpTradd

    global __cublasMpMalloc
    data["__cublasMpMalloc"] = <intptr_t>__cublasMpMalloc

    global __cublasMpFree
    data["__cublasMpFree"] = <intptr_t>__cublasMpFree
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef void* load_library() except* with gil:
    cdef uintptr_t handle = load_nvidia_dynamic_lib("cublasmp")._handle_uint
    return <void*>handle


###############################################################################
# Wrapper functions
###############################################################################

cdef cublasMpStatus_t _cublasMpCreate(cublasMpHandle_t* handle, cudaStream_t stream) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpCreate
    _check_or_init_cublasMp()
    if __cublasMpCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpCreate is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t*, cudaStream_t) noexcept nogil>__cublasMpCreate)(
        handle, stream)


cdef cublasMpStatus_t _cublasMpDestroy(cublasMpHandle_t handle) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpDestroy
    _check_or_init_cublasMp()
    if __cublasMpDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpDestroy is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t) noexcept nogil>__cublasMpDestroy)(
        handle)


cdef cublasMpStatus_t _cublasMpSetStream(cublasMpHandle_t handle, cudaStream_t stream) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpSetStream
    _check_or_init_cublasMp()
    if __cublasMpSetStream == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpSetStream is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cudaStream_t) noexcept nogil>__cublasMpSetStream)(
        handle, stream)


cdef cublasMpStatus_t _cublasMpGetStream(cublasMpHandle_t handle, cudaStream_t* stream) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGetStream
    _check_or_init_cublasMp()
    if __cublasMpGetStream == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGetStream is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cudaStream_t*) noexcept nogil>__cublasMpGetStream)(
        handle, stream)


cdef cublasMpStatus_t _cublasMpSetEmulationStrategy(cublasMpHandle_t handle, cublasMpEmulationStrategy_t emulationStrategy) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpSetEmulationStrategy
    _check_or_init_cublasMp()
    if __cublasMpSetEmulationStrategy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpSetEmulationStrategy is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasMpEmulationStrategy_t) noexcept nogil>__cublasMpSetEmulationStrategy)(
        handle, emulationStrategy)


cdef cublasMpStatus_t _cublasMpGetEmulationStrategy(cublasMpHandle_t handle, cublasMpEmulationStrategy_t* emulationStrategy) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGetEmulationStrategy
    _check_or_init_cublasMp()
    if __cublasMpGetEmulationStrategy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGetEmulationStrategy is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasMpEmulationStrategy_t*) noexcept nogil>__cublasMpGetEmulationStrategy)(
        handle, emulationStrategy)


cdef cublasMpStatus_t _cublasMpGetVersion(int* version) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGetVersion
    _check_or_init_cublasMp()
    if __cublasMpGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGetVersion is not found")
    return (<cublasMpStatus_t (*)(int*) noexcept nogil>__cublasMpGetVersion)(
        version)


cdef cublasMpStatus_t _cublasMpGridCreate(int64_t nprow, int64_t npcol, cublasMpGridLayout_t layout, ncclComm_t comm, cublasMpGrid_t* grid) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGridCreate
    _check_or_init_cublasMp()
    if __cublasMpGridCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGridCreate is not found")
    return (<cublasMpStatus_t (*)(int64_t, int64_t, cublasMpGridLayout_t, ncclComm_t, cublasMpGrid_t*) noexcept nogil>__cublasMpGridCreate)(
        nprow, npcol, layout, comm, grid)


cdef cublasMpStatus_t _cublasMpGridDestroy(cublasMpGrid_t grid) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGridDestroy
    _check_or_init_cublasMp()
    if __cublasMpGridDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGridDestroy is not found")
    return (<cublasMpStatus_t (*)(cublasMpGrid_t) noexcept nogil>__cublasMpGridDestroy)(
        grid)


cdef cublasMpStatus_t _cublasMpBufferRegister(cublasMpGrid_t grid, void* ptr, size_t size) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpBufferRegister
    _check_or_init_cublasMp()
    if __cublasMpBufferRegister == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpBufferRegister is not found")
    return (<cublasMpStatus_t (*)(cublasMpGrid_t, void*, size_t) noexcept nogil>__cublasMpBufferRegister)(
        grid, ptr, size)


cdef cublasMpStatus_t _cublasMpBufferDeregister(cublasMpGrid_t grid, void* ptr) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpBufferDeregister
    _check_or_init_cublasMp()
    if __cublasMpBufferDeregister == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpBufferDeregister is not found")
    return (<cublasMpStatus_t (*)(cublasMpGrid_t, void*) noexcept nogil>__cublasMpBufferDeregister)(
        grid, ptr)


cdef cublasMpStatus_t _cublasMpMatrixDescriptorCreate(int64_t m, int64_t n, int64_t mb, int64_t nb, int64_t rsrc, int64_t csrc, int64_t lld, cudaDataType_t type, cublasMpGrid_t grid, cublasMpMatrixDescriptor_t* desc) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatrixDescriptorCreate
    _check_or_init_cublasMp()
    if __cublasMpMatrixDescriptorCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatrixDescriptorCreate is not found")
    return (<cublasMpStatus_t (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaDataType_t, cublasMpGrid_t, cublasMpMatrixDescriptor_t*) noexcept nogil>__cublasMpMatrixDescriptorCreate)(
        m, n, mb, nb, rsrc, csrc, lld, type, grid, desc)


cdef cublasMpStatus_t _cublasMpMatrixDescriptorDestroy(cublasMpMatrixDescriptor_t desc) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatrixDescriptorDestroy
    _check_or_init_cublasMp()
    if __cublasMpMatrixDescriptorDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatrixDescriptorDestroy is not found")
    return (<cublasMpStatus_t (*)(cublasMpMatrixDescriptor_t) noexcept nogil>__cublasMpMatrixDescriptorDestroy)(
        desc)


cdef cublasMpStatus_t _cublasMpMatrixDescriptorInit(int64_t m, int64_t n, int64_t mb, int64_t nb, int64_t rsrc, int64_t csrc, int64_t lld, cudaDataType_t type, cublasMpGrid_t grid, cublasMpMatrixDescriptor_t desc) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatrixDescriptorInit
    _check_or_init_cublasMp()
    if __cublasMpMatrixDescriptorInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatrixDescriptorInit is not found")
    return (<cublasMpStatus_t (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaDataType_t, cublasMpGrid_t, cublasMpMatrixDescriptor_t) noexcept nogil>__cublasMpMatrixDescriptorInit)(
        m, n, mb, nb, rsrc, csrc, lld, type, grid, desc)


cdef cublasMpStatus_t _cublasMpMatmulDescriptorCreate(cublasMpMatmulDescriptor_t* matmulDesc, cublasComputeType_t computeType) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatmulDescriptorCreate
    _check_or_init_cublasMp()
    if __cublasMpMatmulDescriptorCreate == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatmulDescriptorCreate is not found")
    return (<cublasMpStatus_t (*)(cublasMpMatmulDescriptor_t*, cublasComputeType_t) noexcept nogil>__cublasMpMatmulDescriptorCreate)(
        matmulDesc, computeType)


cdef cublasMpStatus_t _cublasMpMatmulDescriptorDestroy(cublasMpMatmulDescriptor_t matmulDesc) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatmulDescriptorDestroy
    _check_or_init_cublasMp()
    if __cublasMpMatmulDescriptorDestroy == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatmulDescriptorDestroy is not found")
    return (<cublasMpStatus_t (*)(cublasMpMatmulDescriptor_t) noexcept nogil>__cublasMpMatmulDescriptorDestroy)(
        matmulDesc)


cdef cublasMpStatus_t _cublasMpMatmulDescriptorInit(cublasMpMatmulDescriptor_t matmulDesc, cublasComputeType_t computeType) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatmulDescriptorInit
    _check_or_init_cublasMp()
    if __cublasMpMatmulDescriptorInit == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatmulDescriptorInit is not found")
    return (<cublasMpStatus_t (*)(cublasMpMatmulDescriptor_t, cublasComputeType_t) noexcept nogil>__cublasMpMatmulDescriptorInit)(
        matmulDesc, computeType)


cdef cublasMpStatus_t _cublasMpMatmulDescriptorSetAttribute(cublasMpMatmulDescriptor_t matmulDesc, cublasMpMatmulDescriptorAttribute_t attr, const void* buf, size_t sizeInBytes) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatmulDescriptorSetAttribute
    _check_or_init_cublasMp()
    if __cublasMpMatmulDescriptorSetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatmulDescriptorSetAttribute is not found")
    return (<cublasMpStatus_t (*)(cublasMpMatmulDescriptor_t, cublasMpMatmulDescriptorAttribute_t, const void*, size_t) noexcept nogil>__cublasMpMatmulDescriptorSetAttribute)(
        matmulDesc, attr, buf, sizeInBytes)


cdef cublasMpStatus_t _cublasMpMatmulDescriptorGetAttribute(cublasMpMatmulDescriptor_t matmulDesc, cublasMpMatmulDescriptorAttribute_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatmulDescriptorGetAttribute
    _check_or_init_cublasMp()
    if __cublasMpMatmulDescriptorGetAttribute == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatmulDescriptorGetAttribute is not found")
    return (<cublasMpStatus_t (*)(cublasMpMatmulDescriptor_t, cublasMpMatmulDescriptorAttribute_t, void*, size_t, size_t*) noexcept nogil>__cublasMpMatmulDescriptorGetAttribute)(
        matmulDesc, attr, buf, sizeInBytes, sizeWritten)


cdef cublasMpStatus_t _cublasMpTrsm_bufferSize(cublasMpHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, cublasComputeType_t computeType, size_t* workspaceSizeInBytesOnDevice, size_t* workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpTrsm_bufferSize
    _check_or_init_cublasMp()
    if __cublasMpTrsm_bufferSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpTrsm_bufferSize is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, cublasComputeType_t, size_t*, size_t*) noexcept nogil>__cublasMpTrsm_bufferSize)(
        handle, side, uplo, trans, diag, m, n, alpha, a, ia, ja, descA, b, ib, jb, descB, computeType, workspaceSizeInBytesOnDevice, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpTrsm(cublasMpHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, cublasComputeType_t computeType, void* d_work, size_t workspaceSizeInBytesOnDevice, void* h_work, size_t workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpTrsm
    _check_or_init_cublasMp()
    if __cublasMpTrsm == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpTrsm is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t, cublasDiagType_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, cublasComputeType_t, void*, size_t, void*, size_t) noexcept nogil>__cublasMpTrsm)(
        handle, side, uplo, trans, diag, m, n, alpha, a, ia, ja, descA, b, ib, jb, descB, computeType, d_work, workspaceSizeInBytesOnDevice, h_work, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpGemm_bufferSize(cublasMpHandle_t handle, cublasOperation_t transA, cublasOperation_t transB, int64_t m, int64_t n, int64_t k, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, const void* beta, void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, cublasComputeType_t computeType, size_t* workspaceSizeInBytesOnDevice, size_t* workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGemm_bufferSize
    _check_or_init_cublasMp()
    if __cublasMpGemm_bufferSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGemm_bufferSize is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasOperation_t, cublasOperation_t, int64_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, cublasComputeType_t, size_t*, size_t*) noexcept nogil>__cublasMpGemm_bufferSize)(
        handle, transA, transB, m, n, k, alpha, a, ia, ja, descA, b, ib, jb, descB, beta, c, ic, jc, descC, computeType, workspaceSizeInBytesOnDevice, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpGemm(cublasMpHandle_t handle, cublasOperation_t transA, cublasOperation_t transB, int64_t m, int64_t n, int64_t k, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, const void* beta, void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, cublasComputeType_t computeType, void* d_work, size_t workspaceSizeInBytesOnDevice, void* h_work, size_t workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGemm
    _check_or_init_cublasMp()
    if __cublasMpGemm == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGemm is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasOperation_t, cublasOperation_t, int64_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, cublasComputeType_t, void*, size_t, void*, size_t) noexcept nogil>__cublasMpGemm)(
        handle, transA, transB, m, n, k, alpha, a, ia, ja, descA, b, ib, jb, descB, beta, c, ic, jc, descC, computeType, d_work, workspaceSizeInBytesOnDevice, h_work, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpMatmul_bufferSize(cublasMpHandle_t handle, cublasMpMatmulDescriptor_t matmulDesc, int64_t m, int64_t n, int64_t k, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, const void* beta, const void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, void* d, int64_t id, int64_t jd, cublasMpMatrixDescriptor_t descD, size_t* workspaceSizeInBytesOnDevice, size_t* workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatmul_bufferSize
    _check_or_init_cublasMp()
    if __cublasMpMatmul_bufferSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatmul_bufferSize is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasMpMatmulDescriptor_t, int64_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, size_t*, size_t*) noexcept nogil>__cublasMpMatmul_bufferSize)(
        handle, matmulDesc, m, n, k, alpha, a, ia, ja, descA, b, ib, jb, descB, beta, c, ic, jc, descC, d, id, jd, descD, workspaceSizeInBytesOnDevice, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpMatmul(cublasMpHandle_t handle, cublasMpMatmulDescriptor_t matmulDesc, int64_t m, int64_t n, int64_t k, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, const void* beta, const void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, void* d, int64_t id, int64_t jd, cublasMpMatrixDescriptor_t descD, void* d_work, size_t workspaceSizeInBytesOnDevice, void* h_work, size_t workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMatmul
    _check_or_init_cublasMp()
    if __cublasMpMatmul == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMatmul is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasMpMatmulDescriptor_t, int64_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, size_t, void*, size_t) noexcept nogil>__cublasMpMatmul)(
        handle, matmulDesc, m, n, k, alpha, a, ia, ja, descA, b, ib, jb, descB, beta, c, ic, jc, descC, d, id, jd, descD, d_work, workspaceSizeInBytesOnDevice, h_work, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpSyrk_bufferSize(cublasMpHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* beta, void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, cublasComputeType_t computeType, size_t* workspaceSizeInBytesOnDevice, size_t* workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpSyrk_bufferSize
    _check_or_init_cublasMp()
    if __cublasMpSyrk_bufferSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpSyrk_bufferSize is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, cublasComputeType_t, size_t*, size_t*) noexcept nogil>__cublasMpSyrk_bufferSize)(
        handle, uplo, trans, n, k, alpha, a, ia, ja, descA, beta, c, ic, jc, descC, computeType, workspaceSizeInBytesOnDevice, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpSyrk(cublasMpHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* beta, void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, cublasComputeType_t computeType, void* d_work, size_t workspaceSizeInBytesOnDevice, void* h_work, size_t workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpSyrk
    _check_or_init_cublasMp()
    if __cublasMpSyrk == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpSyrk is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, cublasComputeType_t, void*, size_t, void*, size_t) noexcept nogil>__cublasMpSyrk)(
        handle, uplo, trans, n, k, alpha, a, ia, ja, descA, beta, c, ic, jc, descC, computeType, d_work, workspaceSizeInBytesOnDevice, h_work, workspaceSizeInBytesOnHost)


cdef int64_t _cublasMpNumroc(int64_t n, int64_t nb, uint32_t iproc, uint32_t isrcproc, uint32_t nprocs) except?-42 nogil:
    global __cublasMpNumroc
    _check_or_init_cublasMp()
    if __cublasMpNumroc == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpNumroc is not found")
    return (<int64_t (*)(int64_t, int64_t, uint32_t, uint32_t, uint32_t) noexcept nogil>__cublasMpNumroc)(
        n, nb, iproc, isrcproc, nprocs)


cdef const char* _cublasMpGetStatusString(cublasMpStatus_t status) except?NULL nogil:
    global __cublasMpGetStatusString
    _check_or_init_cublasMp()
    if __cublasMpGetStatusString == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGetStatusString is not found")
    return (<const char* (*)(cublasMpStatus_t) noexcept nogil>__cublasMpGetStatusString)(
        status)


cdef cublasMpStatus_t _cublasMpGemr2D_bufferSize(cublasMpHandle_t handle, int64_t m, int64_t n, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, size_t* workspaceSizeInBytesOnDevice, size_t* workspaceSizeInBytesOnHost, ncclComm_t global_comm) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGemr2D_bufferSize
    _check_or_init_cublasMp()
    if __cublasMpGemr2D_bufferSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGemr2D_bufferSize is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, int64_t, int64_t, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, size_t*, size_t*, ncclComm_t) noexcept nogil>__cublasMpGemr2D_bufferSize)(
        handle, m, n, a, ia, ja, descA, b, ib, jb, descB, workspaceSizeInBytesOnDevice, workspaceSizeInBytesOnHost, global_comm)


cdef cublasMpStatus_t _cublasMpGemr2D(cublasMpHandle_t handle, int64_t m, int64_t n, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, void* d_work, size_t workspaceSizeInBytesOnDevice, void* h_work, size_t workspaceSizeInBytesOnHost, ncclComm_t global_comm) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGemr2D
    _check_or_init_cublasMp()
    if __cublasMpGemr2D == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGemr2D is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, int64_t, int64_t, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, size_t, void*, size_t, ncclComm_t) noexcept nogil>__cublasMpGemr2D)(
        handle, m, n, a, ia, ja, descA, b, ib, jb, descB, d_work, workspaceSizeInBytesOnDevice, h_work, workspaceSizeInBytesOnHost, global_comm)


cdef cublasMpStatus_t _cublasMpTrmr2D_bufferSize(cublasMpHandle_t handle, cublasFillMode_t uplo, cublasDiagType_t diag, int64_t m, int64_t n, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, size_t* workspaceSizeInBytesOnDevice, size_t* workspaceSizeInBytesOnHost, ncclComm_t global_comm) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpTrmr2D_bufferSize
    _check_or_init_cublasMp()
    if __cublasMpTrmr2D_bufferSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpTrmr2D_bufferSize is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasFillMode_t, cublasDiagType_t, int64_t, int64_t, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, size_t*, size_t*, ncclComm_t) noexcept nogil>__cublasMpTrmr2D_bufferSize)(
        handle, uplo, diag, m, n, a, ia, ja, descA, b, ib, jb, descB, workspaceSizeInBytesOnDevice, workspaceSizeInBytesOnHost, global_comm)


cdef cublasMpStatus_t _cublasMpTrmr2D(cublasMpHandle_t handle, cublasFillMode_t uplo, cublasDiagType_t diag, int64_t m, int64_t n, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, void* b, int64_t ib, int64_t jb, cublasMpMatrixDescriptor_t descB, void* d_work, size_t workspaceSizeInBytesOnDevice, void* h_work, size_t workspaceSizeInBytesOnHost, ncclComm_t global_comm) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpTrmr2D
    _check_or_init_cublasMp()
    if __cublasMpTrmr2D == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpTrmr2D is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasFillMode_t, cublasDiagType_t, int64_t, int64_t, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, size_t, void*, size_t, ncclComm_t) noexcept nogil>__cublasMpTrmr2D)(
        handle, uplo, diag, m, n, a, ia, ja, descA, b, ib, jb, descB, d_work, workspaceSizeInBytesOnDevice, h_work, workspaceSizeInBytesOnHost, global_comm)


cdef cublasMpStatus_t _cublasMpGeadd_bufferSize(cublasMpHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* beta, void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, size_t* workspaceSizeInBytesOnDevice, size_t* workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGeadd_bufferSize
    _check_or_init_cublasMp()
    if __cublasMpGeadd_bufferSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGeadd_bufferSize is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasOperation_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, size_t*, size_t*) noexcept nogil>__cublasMpGeadd_bufferSize)(
        handle, trans, m, n, alpha, a, ia, ja, descA, beta, c, ic, jc, descC, workspaceSizeInBytesOnDevice, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpGeadd(cublasMpHandle_t handle, cublasOperation_t trans, int64_t m, int64_t n, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* beta, void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, void* d_work, size_t workspaceSizeInBytesOnDevice, void* h_work, size_t workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpGeadd
    _check_or_init_cublasMp()
    if __cublasMpGeadd == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpGeadd is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasOperation_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, size_t, void*, size_t) noexcept nogil>__cublasMpGeadd)(
        handle, trans, m, n, alpha, a, ia, ja, descA, beta, c, ic, jc, descC, d_work, workspaceSizeInBytesOnDevice, h_work, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpTradd_bufferSize(cublasMpHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t m, int64_t n, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* beta, void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, size_t* workspaceSizeInBytesOnDevice, size_t* workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpTradd_bufferSize
    _check_or_init_cublasMp()
    if __cublasMpTradd_bufferSize == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpTradd_bufferSize is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, size_t*, size_t*) noexcept nogil>__cublasMpTradd_bufferSize)(
        handle, uplo, trans, m, n, alpha, a, ia, ja, descA, beta, c, ic, jc, descC, workspaceSizeInBytesOnDevice, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpTradd(cublasMpHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t m, int64_t n, const void* alpha, const void* a, int64_t ia, int64_t ja, cublasMpMatrixDescriptor_t descA, const void* beta, void* c, int64_t ic, int64_t jc, cublasMpMatrixDescriptor_t descC, void* d_work, size_t workspaceSizeInBytesOnDevice, void* h_work, size_t workspaceSizeInBytesOnHost) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpTradd
    _check_or_init_cublasMp()
    if __cublasMpTradd == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpTradd is not found")
    return (<cublasMpStatus_t (*)(cublasMpHandle_t, cublasFillMode_t, cublasOperation_t, int64_t, int64_t, const void*, const void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, const void*, void*, int64_t, int64_t, cublasMpMatrixDescriptor_t, void*, size_t, void*, size_t) noexcept nogil>__cublasMpTradd)(
        handle, uplo, trans, m, n, alpha, a, ia, ja, descA, beta, c, ic, jc, descC, d_work, workspaceSizeInBytesOnDevice, h_work, workspaceSizeInBytesOnHost)


cdef cublasMpStatus_t _cublasMpMalloc(cublasMpGrid_t grid, void** ptr, size_t size) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpMalloc
    _check_or_init_cublasMp()
    if __cublasMpMalloc == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpMalloc is not found")
    return (<cublasMpStatus_t (*)(cublasMpGrid_t, void**, size_t) noexcept nogil>__cublasMpMalloc)(
        grid, ptr, size)


cdef cublasMpStatus_t _cublasMpFree(cublasMpGrid_t grid, void* ptr) except?_CUBLASMPSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __cublasMpFree
    _check_or_init_cublasMp()
    if __cublasMpFree == NULL:
        with gil:
            raise FunctionNotFoundError("function cublasMpFree is not found")
    return (<cublasMpStatus_t (*)(cublasMpGrid_t, void*) noexcept nogil>__cublasMpFree)(
        grid, ptr)
