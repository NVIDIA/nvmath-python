# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 12.0.1 to 13.5.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t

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
    void* _cyb_dlopen "dlopen"(const char*, int) nogil
    const char* _cyb_dlerror "dlerror"() nogil
    void* _cyb_dlsym "dlsym"(void*, const char*) nogil
    enum: _cyb_RTLD_NOW "RTLD_NOW"
    enum: _cyb_RTLD_GLOBAL "RTLD_GLOBAL"
    const void * _cyb_RTLD_DEFAULT "RTLD_DEFAULT"

import threading as _cyb_threading

cdef int _cyb_get_cuda_version():
    cdef void* handle = NULL
    cdef int err, driver_ver = 0

    # Load driver to check version
    handle = _cyb_dlopen('libcuda.so.1', _cyb_RTLD_NOW | _cyb_RTLD_GLOBAL)
    if handle == NULL:
        err_msg = _cyb_dlerror()
        raise NotSupportedError(f'CUDA driver is not found ({err_msg.decode()})')
    cuDriverGetVersion = _cyb_dlsym(handle, "cuDriverGetVersion")
    if cuDriverGetVersion == NULL:
        raise RuntimeError('Did not find cuDriverGetVersion symbol in libcuda.so.1')
    err = (<int (*)(int*) noexcept nogil>cuDriverGetVersion)(&driver_ver)
    if err != 0:
        raise RuntimeError(f'cuDriverGetVersion returned error code {err}')

    return driver_ver

cdef int _cyb___py_curand_init = 0
cdef dict _cyb_func_ptrs = None
cdef object _cyb_symbol_lock = _cyb_threading.Lock()

# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport uintptr_t

from .utils import FunctionNotFoundError, NotSupportedError

from cuda.pathfinder import load_nvidia_dynamic_lib


###############################################################################
# Wrapper init
###############################################################################

cdef void* __curandCreateGenerator = NULL
cdef void* __curandCreateGeneratorHost = NULL
cdef void* __curandDestroyGenerator = NULL
cdef void* __curandGetVersion = NULL
cdef void* __curandGetProperty = NULL
cdef void* __curandSetStream = NULL
cdef void* __curandSetPseudoRandomGeneratorSeed = NULL
cdef void* __curandSetGeneratorOffset = NULL
cdef void* __curandSetGeneratorOrdering = NULL
cdef void* __curandSetQuasiRandomGeneratorDimensions = NULL
cdef void* __curandGenerate = NULL
cdef void* __curandGenerateLongLong = NULL
cdef void* __curandGenerateUniform = NULL
cdef void* __curandGenerateUniformDouble = NULL
cdef void* __curandGenerateNormal = NULL
cdef void* __curandGenerateNormalDouble = NULL
cdef void* __curandGenerateLogNormal = NULL
cdef void* __curandGenerateLogNormalDouble = NULL
cdef void* __curandCreatePoissonDistribution = NULL
cdef void* __curandDestroyDistribution = NULL
cdef void* __curandGeneratePoisson = NULL
cdef void* __curandGeneratePoissonMethod = NULL
cdef void* __curandGenerateBinomial = NULL
cdef void* __curandGenerateBinomialMethod = NULL
cdef void* __curandGenerateSeeds = NULL
cdef void* __curandGetDirectionVectors32 = NULL
cdef void* __curandGetScrambleConstants32 = NULL
cdef void* __curandGetDirectionVectors64 = NULL
cdef void* __curandGetScrambleConstants64 = NULL

cdef int _init_curand() except -1 nogil:
    global _cyb___py_curand_init
    cdef void* handle = NULL
    cdef int driver_ver
    with gil, _cyb_symbol_lock:
        if _cyb___py_curand_init: return 0

        driver_ver = _cyb_get_cuda_version()
        global __curandCreateGenerator
        __curandCreateGenerator = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandCreateGenerator')
        if __curandCreateGenerator == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandCreateGenerator = _cyb_dlsym(handle, 'curandCreateGenerator')

        global __curandCreateGeneratorHost
        __curandCreateGeneratorHost = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandCreateGeneratorHost')
        if __curandCreateGeneratorHost == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandCreateGeneratorHost = _cyb_dlsym(handle, 'curandCreateGeneratorHost')

        global __curandDestroyGenerator
        __curandDestroyGenerator = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandDestroyGenerator')
        if __curandDestroyGenerator == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandDestroyGenerator = _cyb_dlsym(handle, 'curandDestroyGenerator')

        global __curandGetVersion
        __curandGetVersion = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGetVersion')
        if __curandGetVersion == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGetVersion = _cyb_dlsym(handle, 'curandGetVersion')

        global __curandGetProperty
        __curandGetProperty = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGetProperty')
        if __curandGetProperty == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGetProperty = _cyb_dlsym(handle, 'curandGetProperty')

        global __curandSetStream
        __curandSetStream = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandSetStream')
        if __curandSetStream == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandSetStream = _cyb_dlsym(handle, 'curandSetStream')

        global __curandSetPseudoRandomGeneratorSeed
        __curandSetPseudoRandomGeneratorSeed = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandSetPseudoRandomGeneratorSeed')
        if __curandSetPseudoRandomGeneratorSeed == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandSetPseudoRandomGeneratorSeed = _cyb_dlsym(handle, 'curandSetPseudoRandomGeneratorSeed')

        global __curandSetGeneratorOffset
        __curandSetGeneratorOffset = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandSetGeneratorOffset')
        if __curandSetGeneratorOffset == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandSetGeneratorOffset = _cyb_dlsym(handle, 'curandSetGeneratorOffset')

        global __curandSetGeneratorOrdering
        __curandSetGeneratorOrdering = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandSetGeneratorOrdering')
        if __curandSetGeneratorOrdering == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandSetGeneratorOrdering = _cyb_dlsym(handle, 'curandSetGeneratorOrdering')

        global __curandSetQuasiRandomGeneratorDimensions
        __curandSetQuasiRandomGeneratorDimensions = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandSetQuasiRandomGeneratorDimensions')
        if __curandSetQuasiRandomGeneratorDimensions == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandSetQuasiRandomGeneratorDimensions = _cyb_dlsym(handle, 'curandSetQuasiRandomGeneratorDimensions')

        global __curandGenerate
        __curandGenerate = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerate')
        if __curandGenerate == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerate = _cyb_dlsym(handle, 'curandGenerate')

        global __curandGenerateLongLong
        __curandGenerateLongLong = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateLongLong')
        if __curandGenerateLongLong == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateLongLong = _cyb_dlsym(handle, 'curandGenerateLongLong')

        global __curandGenerateUniform
        __curandGenerateUniform = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateUniform')
        if __curandGenerateUniform == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateUniform = _cyb_dlsym(handle, 'curandGenerateUniform')

        global __curandGenerateUniformDouble
        __curandGenerateUniformDouble = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateUniformDouble')
        if __curandGenerateUniformDouble == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateUniformDouble = _cyb_dlsym(handle, 'curandGenerateUniformDouble')

        global __curandGenerateNormal
        __curandGenerateNormal = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateNormal')
        if __curandGenerateNormal == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateNormal = _cyb_dlsym(handle, 'curandGenerateNormal')

        global __curandGenerateNormalDouble
        __curandGenerateNormalDouble = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateNormalDouble')
        if __curandGenerateNormalDouble == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateNormalDouble = _cyb_dlsym(handle, 'curandGenerateNormalDouble')

        global __curandGenerateLogNormal
        __curandGenerateLogNormal = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateLogNormal')
        if __curandGenerateLogNormal == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateLogNormal = _cyb_dlsym(handle, 'curandGenerateLogNormal')

        global __curandGenerateLogNormalDouble
        __curandGenerateLogNormalDouble = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateLogNormalDouble')
        if __curandGenerateLogNormalDouble == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateLogNormalDouble = _cyb_dlsym(handle, 'curandGenerateLogNormalDouble')

        global __curandCreatePoissonDistribution
        __curandCreatePoissonDistribution = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandCreatePoissonDistribution')
        if __curandCreatePoissonDistribution == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandCreatePoissonDistribution = _cyb_dlsym(handle, 'curandCreatePoissonDistribution')

        global __curandDestroyDistribution
        __curandDestroyDistribution = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandDestroyDistribution')
        if __curandDestroyDistribution == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandDestroyDistribution = _cyb_dlsym(handle, 'curandDestroyDistribution')

        global __curandGeneratePoisson
        __curandGeneratePoisson = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGeneratePoisson')
        if __curandGeneratePoisson == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGeneratePoisson = _cyb_dlsym(handle, 'curandGeneratePoisson')

        global __curandGeneratePoissonMethod
        __curandGeneratePoissonMethod = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGeneratePoissonMethod')
        if __curandGeneratePoissonMethod == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGeneratePoissonMethod = _cyb_dlsym(handle, 'curandGeneratePoissonMethod')

        global __curandGenerateBinomial
        __curandGenerateBinomial = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateBinomial')
        if __curandGenerateBinomial == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateBinomial = _cyb_dlsym(handle, 'curandGenerateBinomial')

        global __curandGenerateBinomialMethod
        __curandGenerateBinomialMethod = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateBinomialMethod')
        if __curandGenerateBinomialMethod == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateBinomialMethod = _cyb_dlsym(handle, 'curandGenerateBinomialMethod')

        global __curandGenerateSeeds
        __curandGenerateSeeds = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGenerateSeeds')
        if __curandGenerateSeeds == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGenerateSeeds = _cyb_dlsym(handle, 'curandGenerateSeeds')

        global __curandGetDirectionVectors32
        __curandGetDirectionVectors32 = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGetDirectionVectors32')
        if __curandGetDirectionVectors32 == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGetDirectionVectors32 = _cyb_dlsym(handle, 'curandGetDirectionVectors32')

        global __curandGetScrambleConstants32
        __curandGetScrambleConstants32 = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGetScrambleConstants32')
        if __curandGetScrambleConstants32 == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGetScrambleConstants32 = _cyb_dlsym(handle, 'curandGetScrambleConstants32')

        global __curandGetDirectionVectors64
        __curandGetDirectionVectors64 = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGetDirectionVectors64')
        if __curandGetDirectionVectors64 == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGetDirectionVectors64 = _cyb_dlsym(handle, 'curandGetDirectionVectors64')

        global __curandGetScrambleConstants64
        __curandGetScrambleConstants64 = _cyb_dlsym(_cyb_RTLD_DEFAULT, 'curandGetScrambleConstants64')
        if __curandGetScrambleConstants64 == NULL:
            if handle == NULL:
                handle = load_library(driver_ver)
            __curandGetScrambleConstants64 = _cyb_dlsym(handle, 'curandGetScrambleConstants64')

        _cyb_atomic_int_store(<int *>&_cyb___py_curand_init, 1)
        return 0

cdef inline int _check_or_init_curand() except -1 nogil:
    if _cyb_atomic_int_load(<int *>&_cyb___py_curand_init):
        return 0

    return _init_curand()


cpdef dict _inspect_function_pointers():
    global _cyb_func_ptrs
    if _cyb_func_ptrs is not None:
        return _cyb_func_ptrs

    _check_or_init_curand()
    cdef dict data = {}
    global __curandCreateGenerator
    data["__curandCreateGenerator"] = <intptr_t>__curandCreateGenerator

    global __curandCreateGeneratorHost
    data["__curandCreateGeneratorHost"] = <intptr_t>__curandCreateGeneratorHost

    global __curandDestroyGenerator
    data["__curandDestroyGenerator"] = <intptr_t>__curandDestroyGenerator

    global __curandGetVersion
    data["__curandGetVersion"] = <intptr_t>__curandGetVersion

    global __curandGetProperty
    data["__curandGetProperty"] = <intptr_t>__curandGetProperty

    global __curandSetStream
    data["__curandSetStream"] = <intptr_t>__curandSetStream

    global __curandSetPseudoRandomGeneratorSeed
    data["__curandSetPseudoRandomGeneratorSeed"] = <intptr_t>__curandSetPseudoRandomGeneratorSeed

    global __curandSetGeneratorOffset
    data["__curandSetGeneratorOffset"] = <intptr_t>__curandSetGeneratorOffset

    global __curandSetGeneratorOrdering
    data["__curandSetGeneratorOrdering"] = <intptr_t>__curandSetGeneratorOrdering

    global __curandSetQuasiRandomGeneratorDimensions
    data["__curandSetQuasiRandomGeneratorDimensions"] = <intptr_t>__curandSetQuasiRandomGeneratorDimensions

    global __curandGenerate
    data["__curandGenerate"] = <intptr_t>__curandGenerate

    global __curandGenerateLongLong
    data["__curandGenerateLongLong"] = <intptr_t>__curandGenerateLongLong

    global __curandGenerateUniform
    data["__curandGenerateUniform"] = <intptr_t>__curandGenerateUniform

    global __curandGenerateUniformDouble
    data["__curandGenerateUniformDouble"] = <intptr_t>__curandGenerateUniformDouble

    global __curandGenerateNormal
    data["__curandGenerateNormal"] = <intptr_t>__curandGenerateNormal

    global __curandGenerateNormalDouble
    data["__curandGenerateNormalDouble"] = <intptr_t>__curandGenerateNormalDouble

    global __curandGenerateLogNormal
    data["__curandGenerateLogNormal"] = <intptr_t>__curandGenerateLogNormal

    global __curandGenerateLogNormalDouble
    data["__curandGenerateLogNormalDouble"] = <intptr_t>__curandGenerateLogNormalDouble

    global __curandCreatePoissonDistribution
    data["__curandCreatePoissonDistribution"] = <intptr_t>__curandCreatePoissonDistribution

    global __curandDestroyDistribution
    data["__curandDestroyDistribution"] = <intptr_t>__curandDestroyDistribution

    global __curandGeneratePoisson
    data["__curandGeneratePoisson"] = <intptr_t>__curandGeneratePoisson

    global __curandGeneratePoissonMethod
    data["__curandGeneratePoissonMethod"] = <intptr_t>__curandGeneratePoissonMethod

    global __curandGenerateBinomial
    data["__curandGenerateBinomial"] = <intptr_t>__curandGenerateBinomial

    global __curandGenerateBinomialMethod
    data["__curandGenerateBinomialMethod"] = <intptr_t>__curandGenerateBinomialMethod

    global __curandGenerateSeeds
    data["__curandGenerateSeeds"] = <intptr_t>__curandGenerateSeeds

    global __curandGetDirectionVectors32
    data["__curandGetDirectionVectors32"] = <intptr_t>__curandGetDirectionVectors32

    global __curandGetScrambleConstants32
    data["__curandGetScrambleConstants32"] = <intptr_t>__curandGetScrambleConstants32

    global __curandGetDirectionVectors64
    data["__curandGetDirectionVectors64"] = <intptr_t>__curandGetDirectionVectors64

    global __curandGetScrambleConstants64
    data["__curandGetScrambleConstants64"] = <intptr_t>__curandGetScrambleConstants64
    _cyb_func_ptrs = data
    return data


cpdef _inspect_function_pointer(str name):
    global _cyb_func_ptrs
    if _cyb_func_ptrs is None:
        _cyb_func_ptrs = _inspect_function_pointers()
    return _cyb_func_ptrs[name]




cdef void* load_library(const int driver_ver) except* with gil:
    cdef uintptr_t handle = load_nvidia_dynamic_lib("curand")._handle_uint
    return <void*>handle


###############################################################################
# Wrapper functions
###############################################################################

cdef curandStatus_t _curandCreateGenerator(curandGenerator_t* generator, curandRngType_t rng_type) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandCreateGenerator
    _check_or_init_curand()
    if __curandCreateGenerator == NULL:
        with gil:
            raise FunctionNotFoundError("function curandCreateGenerator is not found")
    return (<curandStatus_t (*)(curandGenerator_t*, curandRngType_t) noexcept nogil>__curandCreateGenerator)(
        generator, rng_type)


cdef curandStatus_t _curandCreateGeneratorHost(curandGenerator_t* generator, curandRngType_t rng_type) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandCreateGeneratorHost
    _check_or_init_curand()
    if __curandCreateGeneratorHost == NULL:
        with gil:
            raise FunctionNotFoundError("function curandCreateGeneratorHost is not found")
    return (<curandStatus_t (*)(curandGenerator_t*, curandRngType_t) noexcept nogil>__curandCreateGeneratorHost)(
        generator, rng_type)


cdef curandStatus_t _curandDestroyGenerator(curandGenerator_t generator) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandDestroyGenerator
    _check_or_init_curand()
    if __curandDestroyGenerator == NULL:
        with gil:
            raise FunctionNotFoundError("function curandDestroyGenerator is not found")
    return (<curandStatus_t (*)(curandGenerator_t) noexcept nogil>__curandDestroyGenerator)(
        generator)


cdef curandStatus_t _curandGetVersion(int* version) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGetVersion
    _check_or_init_curand()
    if __curandGetVersion == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGetVersion is not found")
    return (<curandStatus_t (*)(int*) noexcept nogil>__curandGetVersion)(
        version)


cdef curandStatus_t _curandGetProperty(libraryPropertyType type, int* value) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGetProperty
    _check_or_init_curand()
    if __curandGetProperty == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGetProperty is not found")
    return (<curandStatus_t (*)(libraryPropertyType, int*) noexcept nogil>__curandGetProperty)(
        type, value)


cdef curandStatus_t _curandSetStream(curandGenerator_t generator, cudaStream_t stream) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandSetStream
    _check_or_init_curand()
    if __curandSetStream == NULL:
        with gil:
            raise FunctionNotFoundError("function curandSetStream is not found")
    return (<curandStatus_t (*)(curandGenerator_t, cudaStream_t) noexcept nogil>__curandSetStream)(
        generator, stream)


cdef curandStatus_t _curandSetPseudoRandomGeneratorSeed(curandGenerator_t generator, unsigned long long seed) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandSetPseudoRandomGeneratorSeed
    _check_or_init_curand()
    if __curandSetPseudoRandomGeneratorSeed == NULL:
        with gil:
            raise FunctionNotFoundError("function curandSetPseudoRandomGeneratorSeed is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned long long) noexcept nogil>__curandSetPseudoRandomGeneratorSeed)(
        generator, seed)


cdef curandStatus_t _curandSetGeneratorOffset(curandGenerator_t generator, unsigned long long offset) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandSetGeneratorOffset
    _check_or_init_curand()
    if __curandSetGeneratorOffset == NULL:
        with gil:
            raise FunctionNotFoundError("function curandSetGeneratorOffset is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned long long) noexcept nogil>__curandSetGeneratorOffset)(
        generator, offset)


cdef curandStatus_t _curandSetGeneratorOrdering(curandGenerator_t generator, curandOrdering_t order) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandSetGeneratorOrdering
    _check_or_init_curand()
    if __curandSetGeneratorOrdering == NULL:
        with gil:
            raise FunctionNotFoundError("function curandSetGeneratorOrdering is not found")
    return (<curandStatus_t (*)(curandGenerator_t, curandOrdering_t) noexcept nogil>__curandSetGeneratorOrdering)(
        generator, order)


cdef curandStatus_t _curandSetQuasiRandomGeneratorDimensions(curandGenerator_t generator, unsigned int num_dimensions) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandSetQuasiRandomGeneratorDimensions
    _check_or_init_curand()
    if __curandSetQuasiRandomGeneratorDimensions == NULL:
        with gil:
            raise FunctionNotFoundError("function curandSetQuasiRandomGeneratorDimensions is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned int) noexcept nogil>__curandSetQuasiRandomGeneratorDimensions)(
        generator, num_dimensions)


cdef curandStatus_t _curandGenerate(curandGenerator_t generator, unsigned int* outputPtr, size_t num) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerate
    _check_or_init_curand()
    if __curandGenerate == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerate is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned int*, size_t) noexcept nogil>__curandGenerate)(
        generator, outputPtr, num)


cdef curandStatus_t _curandGenerateLongLong(curandGenerator_t generator, unsigned long long* outputPtr, size_t num) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateLongLong
    _check_or_init_curand()
    if __curandGenerateLongLong == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateLongLong is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned long long*, size_t) noexcept nogil>__curandGenerateLongLong)(
        generator, outputPtr, num)


cdef curandStatus_t _curandGenerateUniform(curandGenerator_t generator, float* outputPtr, size_t num) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateUniform
    _check_or_init_curand()
    if __curandGenerateUniform == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateUniform is not found")
    return (<curandStatus_t (*)(curandGenerator_t, float*, size_t) noexcept nogil>__curandGenerateUniform)(
        generator, outputPtr, num)


cdef curandStatus_t _curandGenerateUniformDouble(curandGenerator_t generator, double* outputPtr, size_t num) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateUniformDouble
    _check_or_init_curand()
    if __curandGenerateUniformDouble == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateUniformDouble is not found")
    return (<curandStatus_t (*)(curandGenerator_t, double*, size_t) noexcept nogil>__curandGenerateUniformDouble)(
        generator, outputPtr, num)


cdef curandStatus_t _curandGenerateNormal(curandGenerator_t generator, float* outputPtr, size_t n, float mean, float stddev) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateNormal
    _check_or_init_curand()
    if __curandGenerateNormal == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateNormal is not found")
    return (<curandStatus_t (*)(curandGenerator_t, float*, size_t, float, float) noexcept nogil>__curandGenerateNormal)(
        generator, outputPtr, n, mean, stddev)


cdef curandStatus_t _curandGenerateNormalDouble(curandGenerator_t generator, double* outputPtr, size_t n, double mean, double stddev) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateNormalDouble
    _check_or_init_curand()
    if __curandGenerateNormalDouble == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateNormalDouble is not found")
    return (<curandStatus_t (*)(curandGenerator_t, double*, size_t, double, double) noexcept nogil>__curandGenerateNormalDouble)(
        generator, outputPtr, n, mean, stddev)


cdef curandStatus_t _curandGenerateLogNormal(curandGenerator_t generator, float* outputPtr, size_t n, float mean, float stddev) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateLogNormal
    _check_or_init_curand()
    if __curandGenerateLogNormal == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateLogNormal is not found")
    return (<curandStatus_t (*)(curandGenerator_t, float*, size_t, float, float) noexcept nogil>__curandGenerateLogNormal)(
        generator, outputPtr, n, mean, stddev)


cdef curandStatus_t _curandGenerateLogNormalDouble(curandGenerator_t generator, double* outputPtr, size_t n, double mean, double stddev) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateLogNormalDouble
    _check_or_init_curand()
    if __curandGenerateLogNormalDouble == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateLogNormalDouble is not found")
    return (<curandStatus_t (*)(curandGenerator_t, double*, size_t, double, double) noexcept nogil>__curandGenerateLogNormalDouble)(
        generator, outputPtr, n, mean, stddev)


cdef curandStatus_t _curandCreatePoissonDistribution(double lambda_, curandDiscreteDistribution_t* discrete_distribution) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandCreatePoissonDistribution
    _check_or_init_curand()
    if __curandCreatePoissonDistribution == NULL:
        with gil:
            raise FunctionNotFoundError("function curandCreatePoissonDistribution is not found")
    return (<curandStatus_t (*)(double, curandDiscreteDistribution_t*) noexcept nogil>__curandCreatePoissonDistribution)(
        lambda_, discrete_distribution)


cdef curandStatus_t _curandDestroyDistribution(curandDiscreteDistribution_t discrete_distribution) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandDestroyDistribution
    _check_or_init_curand()
    if __curandDestroyDistribution == NULL:
        with gil:
            raise FunctionNotFoundError("function curandDestroyDistribution is not found")
    return (<curandStatus_t (*)(curandDiscreteDistribution_t) noexcept nogil>__curandDestroyDistribution)(
        discrete_distribution)


cdef curandStatus_t _curandGeneratePoisson(curandGenerator_t generator, unsigned int* outputPtr, size_t n, double lambda_) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGeneratePoisson
    _check_or_init_curand()
    if __curandGeneratePoisson == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGeneratePoisson is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned int*, size_t, double) noexcept nogil>__curandGeneratePoisson)(
        generator, outputPtr, n, lambda_)


cdef curandStatus_t _curandGeneratePoissonMethod(curandGenerator_t generator, unsigned int* outputPtr, size_t n, double lambda_, curandMethod_t method) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGeneratePoissonMethod
    _check_or_init_curand()
    if __curandGeneratePoissonMethod == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGeneratePoissonMethod is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned int*, size_t, double, curandMethod_t) noexcept nogil>__curandGeneratePoissonMethod)(
        generator, outputPtr, n, lambda_, method)


cdef curandStatus_t _curandGenerateBinomial(curandGenerator_t generator, unsigned int* outputPtr, size_t num, unsigned int n, double p) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateBinomial
    _check_or_init_curand()
    if __curandGenerateBinomial == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateBinomial is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned int*, size_t, unsigned int, double) noexcept nogil>__curandGenerateBinomial)(
        generator, outputPtr, num, n, p)


cdef curandStatus_t _curandGenerateBinomialMethod(curandGenerator_t generator, unsigned int* outputPtr, size_t num, unsigned int n, double p, curandMethod_t method) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateBinomialMethod
    _check_or_init_curand()
    if __curandGenerateBinomialMethod == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateBinomialMethod is not found")
    return (<curandStatus_t (*)(curandGenerator_t, unsigned int*, size_t, unsigned int, double, curandMethod_t) noexcept nogil>__curandGenerateBinomialMethod)(
        generator, outputPtr, num, n, p, method)


cdef curandStatus_t _curandGenerateSeeds(curandGenerator_t generator) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGenerateSeeds
    _check_or_init_curand()
    if __curandGenerateSeeds == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGenerateSeeds is not found")
    return (<curandStatus_t (*)(curandGenerator_t) noexcept nogil>__curandGenerateSeeds)(
        generator)


cdef curandStatus_t _curandGetDirectionVectors32(curandDirectionVectors32_t* vectors[], curandDirectionVectorSet_t set) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGetDirectionVectors32
    _check_or_init_curand()
    if __curandGetDirectionVectors32 == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGetDirectionVectors32 is not found")
    return (<curandStatus_t (*)(curandDirectionVectors32_t**, curandDirectionVectorSet_t) noexcept nogil>__curandGetDirectionVectors32)(
        vectors, set)


cdef curandStatus_t _curandGetScrambleConstants32(unsigned int** constants) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGetScrambleConstants32
    _check_or_init_curand()
    if __curandGetScrambleConstants32 == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGetScrambleConstants32 is not found")
    return (<curandStatus_t (*)(unsigned int**) noexcept nogil>__curandGetScrambleConstants32)(
        constants)


cdef curandStatus_t _curandGetDirectionVectors64(curandDirectionVectors64_t* vectors[], curandDirectionVectorSet_t set) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGetDirectionVectors64
    _check_or_init_curand()
    if __curandGetDirectionVectors64 == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGetDirectionVectors64 is not found")
    return (<curandStatus_t (*)(curandDirectionVectors64_t**, curandDirectionVectorSet_t) noexcept nogil>__curandGetDirectionVectors64)(
        vectors, set)


cdef curandStatus_t _curandGetScrambleConstants64(unsigned long long** constants) except?_CURANDSTATUS_T_INTERNAL_LOADING_ERROR nogil:
    global __curandGetScrambleConstants64
    _check_or_init_curand()
    if __curandGetScrambleConstants64 == NULL:
        with gil:
            raise FunctionNotFoundError("function curandGetScrambleConstants64 is not found")
    return (<curandStatus_t (*)(unsigned long long**) noexcept nogil>__curandGetScrambleConstants64)(
        constants)
