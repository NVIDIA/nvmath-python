# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 12.0.1 to 13.5.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t

from enum import IntEnum as _cyb_IntEnum


# <<<< END OF PREAMBLE CONTENT >>>>

cimport cython  # NOQA
cimport cpython
from cpython.memoryview cimport PyMemoryView_FromMemory

import numpy as _numpy


###############################################################################
# Enum
###############################################################################

class Status(_cyb_IntEnum):
    """
    See `curandStatus`.
    """
    SUCCESS = CURAND_STATUS_SUCCESS
    VERSION_MISMATCH = CURAND_STATUS_VERSION_MISMATCH
    NOT_INITIALIZED = CURAND_STATUS_NOT_INITIALIZED
    ALLOCATION_FAILED = CURAND_STATUS_ALLOCATION_FAILED
    TYPE_ERROR = CURAND_STATUS_TYPE_ERROR
    OUT_OF_RANGE = CURAND_STATUS_OUT_OF_RANGE
    LENGTH_NOT_MULTIPLE = CURAND_STATUS_LENGTH_NOT_MULTIPLE
    DOUBLE_PRECISION_REQUIRED = CURAND_STATUS_DOUBLE_PRECISION_REQUIRED
    LAUNCH_FAILURE = CURAND_STATUS_LAUNCH_FAILURE
    PREEXISTING_FAILURE = CURAND_STATUS_PREEXISTING_FAILURE
    INITIALIZATION_FAILED = CURAND_STATUS_INITIALIZATION_FAILED
    ARCH_MISMATCH = CURAND_STATUS_ARCH_MISMATCH
    INTERNAL_ERROR = CURAND_STATUS_INTERNAL_ERROR

class RngType(_cyb_IntEnum):
    """
    See `curandRngType`.
    """
    TEST = CURAND_RNG_TEST
    PSEUDO_DEFAULT = CURAND_RNG_PSEUDO_DEFAULT
    PSEUDO_XORWOW = CURAND_RNG_PSEUDO_XORWOW
    PSEUDO_MRG32K3A = CURAND_RNG_PSEUDO_MRG32K3A
    PSEUDO_MTGP32 = CURAND_RNG_PSEUDO_MTGP32
    PSEUDO_MT19937 = CURAND_RNG_PSEUDO_MT19937
    PSEUDO_PHILOX4_32_10 = CURAND_RNG_PSEUDO_PHILOX4_32_10
    QUASI_DEFAULT = CURAND_RNG_QUASI_DEFAULT
    QUASI_SOBOL32 = CURAND_RNG_QUASI_SOBOL32
    QUASI_SCRAMBLED_SOBOL32 = CURAND_RNG_QUASI_SCRAMBLED_SOBOL32
    QUASI_SOBOL64 = CURAND_RNG_QUASI_SOBOL64
    QUASI_SCRAMBLED_SOBOL64 = CURAND_RNG_QUASI_SCRAMBLED_SOBOL64

class Ordering(_cyb_IntEnum):
    """
    See `curandOrdering`.
    """
    PSEUDO_BEST = CURAND_ORDERING_PSEUDO_BEST
    PSEUDO_DEFAULT = CURAND_ORDERING_PSEUDO_DEFAULT
    PSEUDO_SEEDED = CURAND_ORDERING_PSEUDO_SEEDED
    PSEUDO_LEGACY = CURAND_ORDERING_PSEUDO_LEGACY
    PSEUDO_DYNAMIC = CURAND_ORDERING_PSEUDO_DYNAMIC
    QUASI_DEFAULT = CURAND_ORDERING_QUASI_DEFAULT

class DirectionVectorSet(_cyb_IntEnum):
    """
    See `curandDirectionVectorSet`.
    """
    DIRECTION_VECTORS_32_JOEKUO6 = CURAND_DIRECTION_VECTORS_32_JOEKUO6
    SCRAMBLED_DIRECTION_VECTORS_32_JOEKUO6 = CURAND_SCRAMBLED_DIRECTION_VECTORS_32_JOEKUO6
    DIRECTION_VECTORS_64_JOEKUO6 = CURAND_DIRECTION_VECTORS_64_JOEKUO6
    SCRAMBLED_DIRECTION_VECTORS_64_JOEKUO6 = CURAND_SCRAMBLED_DIRECTION_VECTORS_64_JOEKUO6

class Method(_cyb_IntEnum):
    """
    See `curandMethod`.
    """
    METHOD_CHOOSE_BEST = CURAND_CHOOSE_BEST
    METHOD_ITR = CURAND_ITR
    METHOD_KNUTH = CURAND_KNUTH
    METHOD_HITR = CURAND_HITR
    METHOD_M1 = CURAND_M1
    METHOD_M2 = CURAND_M2
    METHOD_BINARY_SEARCH = CURAND_BINARY_SEARCH
    METHOD_DISCRETE_GAUSS = CURAND_DISCRETE_GAUSS
    METHOD_REJECTION = CURAND_REJECTION
    METHOD_DEVICE_API = CURAND_DEVICE_API
    METHOD_FAST_REJECTION = CURAND_FAST_REJECTION
    METHOD_3RD = CURAND_3RD
    METHOD_DEFINITION = CURAND_DEFINITION
    METHOD_POISSON = CURAND_POISSON



###############################################################################
# Error handling
###############################################################################

cdef class cuRANDError(Exception):

    def __init__(self, status):
        self.status = status
        s = Status(status)
        cdef str err = f"{s.name} ({s.value})"
        super(cuRANDError, self).__init__(err)

    def __reduce__(self):
        return (type(self), (self.status,))


@cython.profile(False)
cpdef inline check_status(int status):
    if status != 0:
        raise cuRANDError(status)


###############################################################################
# Wrapper functions
###############################################################################

cpdef intptr_t create_generator(int rng_type) except? 0:
    """See `curandCreateGenerator`."""
    cdef Generator generator
    with nogil:
        __status__ = curandCreateGenerator(&generator, <_RngType>rng_type)
    check_status(__status__)
    return <intptr_t>generator


cpdef intptr_t create_generator_host(int rng_type) except? 0:
    """See `curandCreateGeneratorHost`."""
    cdef Generator generator
    with nogil:
        __status__ = curandCreateGeneratorHost(&generator, <_RngType>rng_type)
    check_status(__status__)
    return <intptr_t>generator


cpdef destroy_generator(intptr_t generator):
    """See `curandDestroyGenerator`."""
    with nogil:
        __status__ = curandDestroyGenerator(<Generator>generator)
    check_status(__status__)


cpdef int get_version() except? -1:
    """See `curandGetVersion`."""
    cdef int version
    with nogil:
        __status__ = curandGetVersion(&version)
    check_status(__status__)
    return version


cpdef int get_property(int type) except? -1:
    """See `curandGetProperty`."""
    cdef int value
    with nogil:
        __status__ = curandGetProperty(<LibraryPropertyType>type, &value)
    check_status(__status__)
    return value


cpdef set_stream(intptr_t generator, intptr_t stream):
    """See `curandSetStream`."""
    with nogil:
        __status__ = curandSetStream(<Generator>generator, <Stream>stream)
    check_status(__status__)


cpdef set_pseudo_random_generator_seed(intptr_t generator, unsigned long long seed):
    """See `curandSetPseudoRandomGeneratorSeed`."""
    with nogil:
        __status__ = curandSetPseudoRandomGeneratorSeed(<Generator>generator, seed)
    check_status(__status__)


cpdef set_generator_offset(intptr_t generator, unsigned long long offset):
    """See `curandSetGeneratorOffset`."""
    with nogil:
        __status__ = curandSetGeneratorOffset(<Generator>generator, offset)
    check_status(__status__)


cpdef set_generator_ordering(intptr_t generator, int order):
    """See `curandSetGeneratorOrdering`."""
    with nogil:
        __status__ = curandSetGeneratorOrdering(<Generator>generator, <_Ordering>order)
    check_status(__status__)


cpdef set_quasi_random_generator_dimensions(intptr_t generator, unsigned int num_dimensions):
    """See `curandSetQuasiRandomGeneratorDimensions`."""
    with nogil:
        __status__ = curandSetQuasiRandomGeneratorDimensions(<Generator>generator, num_dimensions)
    check_status(__status__)


cpdef generate(intptr_t generator, intptr_t output_ptr, size_t num):
    """See `curandGenerate`."""
    with nogil:
        __status__ = curandGenerate(<Generator>generator, <unsigned int*>output_ptr, num)
    check_status(__status__)


cpdef generate_long_long(intptr_t generator, intptr_t output_ptr, size_t num):
    """See `curandGenerateLongLong`."""
    with nogil:
        __status__ = curandGenerateLongLong(<Generator>generator, <unsigned long long*>output_ptr, num)
    check_status(__status__)


cpdef generate_uniform(intptr_t generator, intptr_t output_ptr, size_t num):
    """See `curandGenerateUniform`."""
    with nogil:
        __status__ = curandGenerateUniform(<Generator>generator, <float*>output_ptr, num)
    check_status(__status__)


cpdef generate_uniform_double(intptr_t generator, intptr_t output_ptr, size_t num):
    """See `curandGenerateUniformDouble`."""
    with nogil:
        __status__ = curandGenerateUniformDouble(<Generator>generator, <double*>output_ptr, num)
    check_status(__status__)


cpdef generate_normal(intptr_t generator, intptr_t output_ptr, size_t n, float mean, float stddev):
    """See `curandGenerateNormal`."""
    with nogil:
        __status__ = curandGenerateNormal(<Generator>generator, <float*>output_ptr, n, mean, stddev)
    check_status(__status__)


cpdef generate_normal_double(intptr_t generator, intptr_t output_ptr, size_t n, double mean, double stddev):
    """See `curandGenerateNormalDouble`."""
    with nogil:
        __status__ = curandGenerateNormalDouble(<Generator>generator, <double*>output_ptr, n, mean, stddev)
    check_status(__status__)


cpdef generate_log_normal(intptr_t generator, intptr_t output_ptr, size_t n, float mean, float stddev):
    """See `curandGenerateLogNormal`."""
    with nogil:
        __status__ = curandGenerateLogNormal(<Generator>generator, <float*>output_ptr, n, mean, stddev)
    check_status(__status__)


cpdef generate_log_normal_double(intptr_t generator, intptr_t output_ptr, size_t n, double mean, double stddev):
    """See `curandGenerateLogNormalDouble`."""
    with nogil:
        __status__ = curandGenerateLogNormalDouble(<Generator>generator, <double*>output_ptr, n, mean, stddev)
    check_status(__status__)


cpdef intptr_t create_poisson_distribution(double lambda_) except? 0:
    """See `curandCreatePoissonDistribution`."""
    cdef DiscreteDistribution discrete_distribution
    with nogil:
        __status__ = curandCreatePoissonDistribution(lambda_, &discrete_distribution)
    check_status(__status__)
    return <intptr_t>discrete_distribution


cpdef destroy_distribution(intptr_t discrete_distribution):
    """See `curandDestroyDistribution`."""
    with nogil:
        __status__ = curandDestroyDistribution(<DiscreteDistribution>discrete_distribution)
    check_status(__status__)


cpdef generate_poisson(intptr_t generator, intptr_t output_ptr, size_t n, double lambda_):
    """See `curandGeneratePoisson`."""
    with nogil:
        __status__ = curandGeneratePoisson(<Generator>generator, <unsigned int*>output_ptr, n, lambda_)
    check_status(__status__)


cpdef generate_poisson_method(intptr_t generator, intptr_t output_ptr, size_t n, double lambda_, int method):
    """See `curandGeneratePoissonMethod`."""
    with nogil:
        __status__ = curandGeneratePoissonMethod(<Generator>generator, <unsigned int*>output_ptr, n, lambda_, <_Method>method)
    check_status(__status__)


cpdef generate_binomial(intptr_t generator, intptr_t output_ptr, size_t num, unsigned int n, double p):
    """See `curandGenerateBinomial`."""
    with nogil:
        __status__ = curandGenerateBinomial(<Generator>generator, <unsigned int*>output_ptr, num, n, p)
    check_status(__status__)


cpdef generate_binomial_method(intptr_t generator, intptr_t output_ptr, size_t num, unsigned int n, double p, int method):
    """See `curandGenerateBinomialMethod`."""
    with nogil:
        __status__ = curandGenerateBinomialMethod(<Generator>generator, <unsigned int*>output_ptr, num, n, p, <_Method>method)
    check_status(__status__)


cpdef generate_seeds(intptr_t generator):
    """See `curandGenerateSeeds`."""
    with nogil:
        __status__ = curandGenerateSeeds(<Generator>generator)
    check_status(__status__)




cpdef get_scramble_constants32(size_t size):
    """Get scramble constants for 32-bit scrambled Sobol' .

    Args:
        size(size_t): The number of dimensions.

    Returns:
        numpy.ndarray: a array of shape ``(size,)``.

    .. seealso:: `curandGetScrambleConstants32`
    """
    if size > 20000:
        raise ValueError("size cannot exceed 20,000 dimensions")
    cdef unsigned int* constants
    with nogil:
        status = curandGetScrambleConstants32(&constants)
    check_status(status)
    cdef object buf = PyMemoryView_FromMemory(
        <char*><intptr_t>constants, size * sizeof(unsigned int), cpython.PyBUF_READ)
    return _numpy.ndarray((size,), buffer=buf, dtype=_numpy.uint32)


cpdef get_scramble_constants64(size_t size):
    """Get scramble constants for 64-bit scrambled Sobol' .

    Args:
        size(size_t): The number of dimensions.

    Returns:
        numpy.ndarray: a array of shape ``(size,)``.

    .. seealso:: `curandGetScrambleConstants64`
    """
    if size > 20000:
        raise ValueError("size cannot exceed 20,000 dimensions")
    cdef unsigned long long* constants
    with nogil:
        status = curandGetScrambleConstants64(&constants)
    check_status(status)
    cdef object buf = PyMemoryView_FromMemory(
        <char*><intptr_t>constants, size * sizeof(unsigned long long), cpython.PyBUF_READ)
    return _numpy.ndarray((size,), buffer=buf, dtype=_numpy.uint64)


cpdef get_direction_vectors32(int set_, size_t size):
    """Get direction vectors for 32-bit quasirandom number generation.

    Args:
        set_(DirectionVectorSet): Which set of direction vectors to use.
        size(size_t): The number of dimensions.

    Returns:
        numpy.ndarray: a array of shape ``(size, 32)``.

    .. seealso:: `curandGetDirectionVectors32`
    """
    if size > 20000:
        raise ValueError("size cannot exceed 20,000 dimensions")
    cdef curandDirectionVectors32_t* vec
    with nogil:
        status = curandGetDirectionVectors32(&vec, <_DirectionVectorSet>set_)
    check_status(status)
    cdef object buf = PyMemoryView_FromMemory(
        <char*><intptr_t>vec, size * sizeof(curandDirectionVectors32_t), cpython.PyBUF_READ)
    return _numpy.ndarray((size, 32,), buffer=buf, dtype=_numpy.uint32)


cpdef get_direction_vectors64(int set_, size_t size):
    """Get direction vectors for 64-bit quasirandom number generation.

    Args:
        set_(DirectionVectorSet): Which set of direction vectors to use.
        size(size_t): The number of dimensions.

    Returns:
        numpy.ndarray: a array of shape ``(size, 64)``.

    .. seealso:: `curandGetDirectionVectors64`
    """
    if size > 20000:
        raise ValueError("size cannot exceed 20,000 dimensions")
    cdef curandDirectionVectors64_t* vec
    with nogil:
        status = curandGetDirectionVectors64(&vec, <_DirectionVectorSet>set_)
    check_status(status)
    cdef object buf = PyMemoryView_FromMemory(
        <char*><intptr_t>vec, size * sizeof(curandDirectionVectors64_t), cpython.PyBUF_READ)
    return _numpy.ndarray((size, 64,), buffer=buf, dtype=_numpy.uint64)
del _cyb_IntEnum
