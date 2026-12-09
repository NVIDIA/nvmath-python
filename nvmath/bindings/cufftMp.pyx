# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 11.2.6 to 11.4.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int64_t,
    intptr_t,
)
from libcpp.vector cimport vector as _cyb_vector
from nvmath.bindings._internal.utils cimport (
    get_resource_ptr as _cyb_get_resource_ptr,
    nullable_unique_ptr as _cyb_nullable_unique_ptr,
)

from enum import IntEnum as _cyb_IntEnum


# <<<< END OF PREAMBLE CONTENT >>>>

cimport cython  # NOQA
from libc.stdint cimport int64_t
from libcpp.vector cimport vector

from ._internal.utils cimport (get_resource_ptr, get_resource_ptrs, nullable_unique_ptr)


###############################################################################
# Enum
###############################################################################

class LibFormat(_cyb_IntEnum):
    """
    See `libFormat_t`.
    """
    CUFFT = LIB_FORMAT_CUFFT
    UNDEFINED = LIB_FORMAT_UNDEFINED

class Result(_cyb_IntEnum):
    """
    See `cufftResult`.
    """
    SUCCESS = CUFFT_SUCCESS
    INVALID_PLAN = CUFFT_INVALID_PLAN
    ALLOC_FAILED = CUFFT_ALLOC_FAILED
    INVALID_TYPE = CUFFT_INVALID_TYPE
    INVALID_VALUE = CUFFT_INVALID_VALUE
    INTERNAL_ERROR = CUFFT_INTERNAL_ERROR
    EXEC_FAILED = CUFFT_EXEC_FAILED
    SETUP_FAILED = CUFFT_SETUP_FAILED
    INVALID_SIZE = CUFFT_INVALID_SIZE
    UNALIGNED_DATA = CUFFT_UNALIGNED_DATA
    INCOMPLETE_PARAMETER_LIST = CUFFT_INCOMPLETE_PARAMETER_LIST
    INVALID_DEVICE = CUFFT_INVALID_DEVICE
    PARSE_ERROR = CUFFT_PARSE_ERROR
    NO_WORKSPACE = CUFFT_NO_WORKSPACE
    NOT_IMPLEMENTED = CUFFT_NOT_IMPLEMENTED
    LICENSE_ERROR = CUFFT_LICENSE_ERROR
    NOT_SUPPORTED = CUFFT_NOT_SUPPORTED

class Type(_cyb_IntEnum):
    """
    See `cufftType`.
    """
    R2C = CUFFT_R2C
    C2R = CUFFT_C2R
    C2C = CUFFT_C2C
    D2Z = CUFFT_D2Z
    Z2D = CUFFT_Z2D
    Z2Z = CUFFT_Z2Z

class Compatibility(_cyb_IntEnum):
    """
    See `cufftCompatibility`.
    """
    FFTW_PADDING = CUFFT_COMPATIBILITY_FFTW_PADDING

class Property(_cyb_IntEnum):
    """
    See `cufftProperty`.
    """
    PATIENT_JIT = NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT
    MAX_NUM_HOST_THREADS = NVFFT_PLAN_PROPERTY_INT64_MAX_NUM_HOST_THREADS

class XtSubFormat(_cyb_IntEnum):
    """
    See `cufftXtSubFormat`.
    """
    FORMAT_INPUT = CUFFT_XT_FORMAT_INPUT
    FORMAT_OUTPUT = CUFFT_XT_FORMAT_OUTPUT
    FORMAT_INPLACE = CUFFT_XT_FORMAT_INPLACE
    FORMAT_INPLACE_SHUFFLED = CUFFT_XT_FORMAT_INPLACE_SHUFFLED
    FORMAT_1D_INPUT_SHUFFLED = CUFFT_XT_FORMAT_1D_INPUT_SHUFFLED
    FORMAT_DISTRIBUTED_INPUT = CUFFT_XT_FORMAT_DISTRIBUTED_INPUT
    FORMAT_DISTRIBUTED_OUTPUT = CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT
    FORMAT_UNDEFINED = CUFFT_FORMAT_UNDEFINED

class XtCopyType(_cyb_IntEnum):
    """
    See `cufftXtCopyType`.
    """
    HOST_TO_DEVICE = CUFFT_COPY_HOST_TO_DEVICE
    DEVICE_TO_HOST = CUFFT_COPY_DEVICE_TO_HOST
    DEVICE_TO_DEVICE = CUFFT_COPY_DEVICE_TO_DEVICE
    UNDEFINED = CUFFT_COPY_UNDEFINED

class XtQueryType(_cyb_IntEnum):
    """
    See `cufftXtQueryType`.
    """
    QUERY_1D_FACTORS = CUFFT_QUERY_1D_FACTORS
    QUERY_UNDEFINED = CUFFT_QUERY_UNDEFINED

class XtWorkAreaPolicy(_cyb_IntEnum):
    """
    See `cufftXtWorkAreaPolicy`.
    """
    MINIMAL = CUFFT_WORKAREA_MINIMAL
    USER = CUFFT_WORKAREA_USER
    PERFORMANCE = CUFFT_WORKAREA_PERFORMANCE

class XtCallbackType(_cyb_IntEnum):
    """
    See `cufftXtCallbackType`.
    """
    LD_COMPLEX = CUFFT_CB_LD_COMPLEX
    LD_COMPLEX_DOUBLE = CUFFT_CB_LD_COMPLEX_DOUBLE
    LD_REAL = CUFFT_CB_LD_REAL
    LD_REAL_DOUBLE = CUFFT_CB_LD_REAL_DOUBLE
    ST_COMPLEX = CUFFT_CB_ST_COMPLEX
    ST_COMPLEX_DOUBLE = CUFFT_CB_ST_COMPLEX_DOUBLE
    ST_REAL = CUFFT_CB_ST_REAL
    ST_REAL_DOUBLE = CUFFT_CB_ST_REAL_DOUBLE
    UNDEFINED = CUFFT_CB_UNDEFINED

class MpCommType(_cyb_IntEnum):
    """
    See `cufftMpCommType`.
    """
    COMM_MPI = CUFFT_COMM_MPI
    COMM_NONE = CUFFT_COMM_NONE


###############################################################################
# Error handling
###############################################################################

cdef dict STATUS = {
    CUFFT_SUCCESS                   : 'CUFFT_SUCCESS',
    CUFFT_INVALID_PLAN              : 'CUFFT_INVALID_PLAN',
    CUFFT_ALLOC_FAILED              : 'CUFFT_ALLOC_FAILED',
    CUFFT_INVALID_TYPE              : 'CUFFT_INVALID_TYPE',
    CUFFT_INVALID_VALUE             : 'CUFFT_INVALID_VALUE',
    CUFFT_INTERNAL_ERROR            : 'CUFFT_INTERNAL_ERROR',
    CUFFT_EXEC_FAILED               : 'CUFFT_EXEC_FAILED',
    CUFFT_SETUP_FAILED              : 'CUFFT_SETUP_FAILED',
    CUFFT_INVALID_SIZE              : 'CUFFT_INVALID_SIZE',
    CUFFT_UNALIGNED_DATA            : 'CUFFT_UNALIGNED_DATA',
    CUFFT_INCOMPLETE_PARAMETER_LIST : 'CUFFT_INCOMPLETE_PARAMETER_LIST',
    CUFFT_INVALID_DEVICE            : 'CUFFT_INVALID_DEVICE',
    CUFFT_PARSE_ERROR               : 'CUFFT_PARSE_ERROR',
    CUFFT_NO_WORKSPACE              : 'CUFFT_NO_WORKSPACE',
    CUFFT_NOT_IMPLEMENTED           : 'CUFFT_NOT_IMPLEMENTED',
    CUFFT_LICENSE_ERROR             : 'CUFFT_LICENSE_ERROR',
    CUFFT_NOT_SUPPORTED             : 'CUFFT_NOT_SUPPORTED',
}


class cuFFTMpError(Exception):

    def __init__(self, status):
        self.status = status
        cdef str err = STATUS[status]
        super(cuFFTMpError, self).__init__(err)

    def __reduce__(self):
        return (type(self), (self.status,))


@cython.profile(False)
cpdef inline check_status(int status):
    if status != 0:
        raise cuFFTMpError(status)


###############################################################################
# Wrapper functions
###############################################################################

cpdef plan1d(intptr_t plan, int nx, int type, int batch):
    """See `cufftPlan1d`."""
    with nogil:
        __status__ = cufftPlan1d(<cufftHandle*>plan, nx, <_Type>type, batch)
    check_status(__status__)


cpdef plan2d(intptr_t plan, int nx, int ny, int type):
    """See `cufftPlan2d`."""
    with nogil:
        __status__ = cufftPlan2d(<cufftHandle*>plan, nx, ny, <_Type>type)
    check_status(__status__)


cpdef plan3d(intptr_t plan, int nx, int ny, int nz, int type):
    """See `cufftPlan3d`."""
    with nogil:
        __status__ = cufftPlan3d(<cufftHandle*>plan, nx, ny, nz, <_Type>type)
    check_status(__status__)


cpdef plan_many(intptr_t plan, int rank, n, inembed, int istride, int idist, onembed, int ostride, int odist, int type, int batch):
    """See `cufftPlanMany`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _n_
    _cyb_get_resource_ptr[int](_n_, n, <int*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _inembed_
    _cyb_get_resource_ptr[int](_inembed_, inembed, <int*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _onembed_
    _cyb_get_resource_ptr[int](_onembed_, onembed, <int*>NULL)
    with nogil:
        __status__ = cufftPlanMany(<cufftHandle*>plan, rank, <int*>(_n_.data()), <int*>(_inembed_.data()), istride, idist, <int*>(_onembed_.data()), ostride, odist, <_Type>type, batch)
    check_status(__status__)


cpdef size_t make_plan1d(int plan, int nx, int type, int batch) except? -1:
    """See `cufftMakePlan1d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftMakePlan1d(<cufftHandle>plan, nx, <_Type>type, batch, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t make_plan2d(int plan, int nx, int ny, int type) except? -1:
    """See `cufftMakePlan2d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftMakePlan2d(<cufftHandle>plan, nx, ny, <_Type>type, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t make_plan3d(int plan, int nx, int ny, int nz, int type) except? -1:
    """See `cufftMakePlan3d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftMakePlan3d(<cufftHandle>plan, nx, ny, nz, <_Type>type, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t make_plan_many(int plan, int rank, n, inembed, int istride, int idist, onembed, int ostride, int odist, int type, int batch) except? -1:
    """See `cufftMakePlanMany`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _n_
    _cyb_get_resource_ptr[int](_n_, n, <int*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _inembed_
    _cyb_get_resource_ptr[int](_inembed_, inembed, <int*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _onembed_
    _cyb_get_resource_ptr[int](_onembed_, onembed, <int*>NULL)
    cdef size_t work_size
    with nogil:
        __status__ = cufftMakePlanMany(<cufftHandle>plan, rank, <int*>(_n_.data()), <int*>(_inembed_.data()), istride, idist, <int*>(_onembed_.data()), ostride, odist, <_Type>type, batch, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t make_plan_many64(int plan, int rank, n, inembed, long long int istride, long long int idist, onembed, long long int ostride, long long int odist, int type, long long int batch) except? -1:
    """See `cufftMakePlanMany64`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _n_
    _cyb_get_resource_ptr[int64_t](_n_, n, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _inembed_
    _cyb_get_resource_ptr[int64_t](_inembed_, inembed, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _onembed_
    _cyb_get_resource_ptr[int64_t](_onembed_, onembed, <int64_t*>NULL)
    cdef size_t work_size
    with nogil:
        __status__ = cufftMakePlanMany64(<cufftHandle>plan, rank, <long long int*>(_n_.data()), <long long int*>(_inembed_.data()), istride, idist, <long long int*>(_onembed_.data()), ostride, odist, <_Type>type, batch, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t get_size_many64(int plan, int rank, n, inembed, long long int istride, long long int idist, onembed, long long int ostride, long long int odist, int type, long long int batch) except? -1:
    """See `cufftGetSizeMany64`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _n_
    _cyb_get_resource_ptr[int64_t](_n_, n, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _inembed_
    _cyb_get_resource_ptr[int64_t](_inembed_, inembed, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _onembed_
    _cyb_get_resource_ptr[int64_t](_onembed_, onembed, <int64_t*>NULL)
    cdef size_t work_size
    with nogil:
        __status__ = cufftGetSizeMany64(<cufftHandle>plan, rank, <long long int*>(_n_.data()), <long long int*>(_inembed_.data()), istride, idist, <long long int*>(_onembed_.data()), ostride, odist, <_Type>type, batch, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t estimate1d(int nx, int type, int batch) except? -1:
    """See `cufftEstimate1d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftEstimate1d(nx, <_Type>type, batch, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t estimate2d(int nx, int ny, int type) except? -1:
    """See `cufftEstimate2d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftEstimate2d(nx, ny, <_Type>type, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t estimate3d(int nx, int ny, int nz, int type) except? -1:
    """See `cufftEstimate3d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftEstimate3d(nx, ny, nz, <_Type>type, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t estimate_many(int rank, n, inembed, int istride, int idist, onembed, int ostride, int odist, int type, int batch) except? -1:
    """See `cufftEstimateMany`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _n_
    _cyb_get_resource_ptr[int](_n_, n, <int*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _inembed_
    _cyb_get_resource_ptr[int](_inembed_, inembed, <int*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _onembed_
    _cyb_get_resource_ptr[int](_onembed_, onembed, <int*>NULL)
    cdef size_t work_size
    with nogil:
        __status__ = cufftEstimateMany(rank, <int*>(_n_.data()), <int*>(_inembed_.data()), istride, idist, <int*>(_onembed_.data()), ostride, odist, <_Type>type, batch, &work_size)
    check_status(__status__)
    return work_size


cpdef int create() except? -1:
    """See `cufftCreate`."""
    cdef cufftHandle handle
    with nogil:
        __status__ = cufftCreate(&handle)
    check_status(__status__)
    return <int>handle


cpdef size_t get_size1d(int handle, int nx, int type, int batch) except? -1:
    """See `cufftGetSize1d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftGetSize1d(<cufftHandle>handle, nx, <_Type>type, batch, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t get_size2d(int handle, int nx, int ny, int type) except? -1:
    """See `cufftGetSize2d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftGetSize2d(<cufftHandle>handle, nx, ny, <_Type>type, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t get_size3d(int handle, int nx, int ny, int nz, int type) except? -1:
    """See `cufftGetSize3d`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftGetSize3d(<cufftHandle>handle, nx, ny, nz, <_Type>type, &work_size)
    check_status(__status__)
    return work_size


cpdef size_t get_size_many(int handle, int rank, intptr_t n, intptr_t inembed, int istride, int idist, intptr_t onembed, int ostride, int odist, int type, int batch) except? -1:
    """See `cufftGetSizeMany`."""
    cdef size_t work_area
    with nogil:
        __status__ = cufftGetSizeMany(<cufftHandle>handle, rank, <int*>n, <int*>inembed, istride, idist, <int*>onembed, ostride, odist, <_Type>type, batch, &work_area)
    check_status(__status__)
    return work_area


cpdef size_t get_size(int handle) except? -1:
    """See `cufftGetSize`."""
    cdef size_t work_size
    with nogil:
        __status__ = cufftGetSize(<cufftHandle>handle, &work_size)
    check_status(__status__)
    return work_size


cpdef set_work_area(int plan, intptr_t work_area):
    """See `cufftSetWorkArea`."""
    with nogil:
        __status__ = cufftSetWorkArea(<cufftHandle>plan, <void*>work_area)
    check_status(__status__)


cpdef set_auto_allocation(int plan, int auto_allocate):
    """See `cufftSetAutoAllocation`."""
    with nogil:
        __status__ = cufftSetAutoAllocation(<cufftHandle>plan, auto_allocate)
    check_status(__status__)


cpdef exec_c2c(int plan, intptr_t idata, intptr_t odata, int direction):
    """See `cufftExecC2C`."""
    with nogil:
        __status__ = cufftExecC2C(<cufftHandle>plan, <cufftComplex*>idata, <cufftComplex*>odata, direction)
    check_status(__status__)


cpdef exec_r2c(int plan, intptr_t idata, intptr_t odata):
    """See `cufftExecR2C`."""
    with nogil:
        __status__ = cufftExecR2C(<cufftHandle>plan, <cufftReal*>idata, <cufftComplex*>odata)
    check_status(__status__)


cpdef exec_c2r(int plan, intptr_t idata, intptr_t odata):
    """See `cufftExecC2R`."""
    with nogil:
        __status__ = cufftExecC2R(<cufftHandle>plan, <cufftComplex*>idata, <cufftReal*>odata)
    check_status(__status__)


cpdef exec_z2z(int plan, intptr_t idata, intptr_t odata, int direction):
    """See `cufftExecZ2Z`."""
    with nogil:
        __status__ = cufftExecZ2Z(<cufftHandle>plan, <cufftDoubleComplex*>idata, <cufftDoubleComplex*>odata, direction)
    check_status(__status__)


cpdef exec_d2z(int plan, intptr_t idata, intptr_t odata):
    """See `cufftExecD2Z`."""
    with nogil:
        __status__ = cufftExecD2Z(<cufftHandle>plan, <cufftDoubleReal*>idata, <cufftDoubleComplex*>odata)
    check_status(__status__)


cpdef exec_z2d(int plan, intptr_t idata, intptr_t odata):
    """See `cufftExecZ2D`."""
    with nogil:
        __status__ = cufftExecZ2D(<cufftHandle>plan, <cufftDoubleComplex*>idata, <cufftDoubleReal*>odata)
    check_status(__status__)


cpdef set_stream(int plan, intptr_t stream):
    """See `cufftSetStream`."""
    with nogil:
        __status__ = cufftSetStream(<cufftHandle>plan, <Stream>stream)
    check_status(__status__)


cpdef destroy(int plan):
    """See `cufftDestroy`."""
    with nogil:
        __status__ = cufftDestroy(<cufftHandle>plan)
    check_status(__status__)


cpdef int get_version() except? -1:
    """See `cufftGetVersion`."""
    cdef int version
    with nogil:
        __status__ = cufftGetVersion(&version)
    check_status(__status__)
    return version


cpdef int get_property(int type) except? -1:
    """See `cufftGetProperty`."""
    cdef int value
    with nogil:
        __status__ = cufftGetProperty(<LibraryPropertyType>type, &value)
    check_status(__status__)
    return value


cpdef set_plan_property_int64(int plan, int property, long long int input_value_int):
    """See `cufftSetPlanPropertyInt64`."""
    with nogil:
        __status__ = cufftSetPlanPropertyInt64(<cufftHandle>plan, <_Property>property, <const long long int>input_value_int)
    check_status(__status__)


cpdef long long int get_plan_property_int64(int plan, int property) except? -1:
    """See `cufftGetPlanPropertyInt64`."""
    cdef long long int return_ptr_value
    with nogil:
        __status__ = cufftGetPlanPropertyInt64(<cufftHandle>plan, <_Property>property, &return_ptr_value)
    check_status(__status__)
    return return_ptr_value


cpdef reset_plan_property(int plan, int property):
    """See `cufftResetPlanProperty`."""
    with nogil:
        __status__ = cufftResetPlanProperty(<cufftHandle>plan, <_Property>property)
    check_status(__status__)


cpdef xt_set_gpus(int handle, int n_gpus, which_gpus):
    """See `cufftXtSetGPUs`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int] ] _which_gpus_
    _cyb_get_resource_ptr[int](_which_gpus_, which_gpus, <int*>NULL)
    with nogil:
        __status__ = cufftXtSetGPUs(<cufftHandle>handle, n_gpus, <int*>(_which_gpus_.data()))
    check_status(__status__)


cpdef intptr_t xt_malloc(int plan, int format) except? -1:
    """See `cufftXtMalloc`."""
    cdef cudaLibXtDesc* descriptor
    with nogil:
        __status__ = cufftXtMalloc(<cufftHandle>plan, &descriptor, <_XtSubFormat>format)
    check_status(__status__)
    return <intptr_t>descriptor


cpdef xt_memcpy(int plan, intptr_t dst_pointer, intptr_t src_pointer, int type):
    """See `cufftXtMemcpy`."""
    with nogil:
        __status__ = cufftXtMemcpy(<cufftHandle>plan, <void*>dst_pointer, <void*>src_pointer, <_XtCopyType>type)
    check_status(__status__)


cpdef xt_free(intptr_t descriptor):
    """See `cufftXtFree`."""
    with nogil:
        __status__ = cufftXtFree(<cudaLibXtDesc*>descriptor)
    check_status(__status__)


cpdef xt_set_work_area(int plan, intptr_t work_area):
    """See `cufftXtSetWorkArea`."""
    with nogil:
        __status__ = cufftXtSetWorkArea(<cufftHandle>plan, <void**>work_area)
    check_status(__status__)


cpdef xt_exec_descriptor_c2c(int plan, intptr_t input, intptr_t output, int direction):
    """See `cufftXtExecDescriptorC2C`."""
    with nogil:
        __status__ = cufftXtExecDescriptorC2C(<cufftHandle>plan, <cudaLibXtDesc*>input, <cudaLibXtDesc*>output, direction)
    check_status(__status__)


cpdef xt_exec_descriptor_r2c(int plan, intptr_t input, intptr_t output):
    """See `cufftXtExecDescriptorR2C`."""
    with nogil:
        __status__ = cufftXtExecDescriptorR2C(<cufftHandle>plan, <cudaLibXtDesc*>input, <cudaLibXtDesc*>output)
    check_status(__status__)


cpdef xt_exec_descriptor_c2r(int plan, intptr_t input, intptr_t output):
    """See `cufftXtExecDescriptorC2R`."""
    with nogil:
        __status__ = cufftXtExecDescriptorC2R(<cufftHandle>plan, <cudaLibXtDesc*>input, <cudaLibXtDesc*>output)
    check_status(__status__)


cpdef xt_exec_descriptor_z2z(int plan, intptr_t input, intptr_t output, int direction):
    """See `cufftXtExecDescriptorZ2Z`."""
    with nogil:
        __status__ = cufftXtExecDescriptorZ2Z(<cufftHandle>plan, <cudaLibXtDesc*>input, <cudaLibXtDesc*>output, direction)
    check_status(__status__)


cpdef xt_exec_descriptor_d2z(int plan, intptr_t input, intptr_t output):
    """See `cufftXtExecDescriptorD2Z`."""
    with nogil:
        __status__ = cufftXtExecDescriptorD2Z(<cufftHandle>plan, <cudaLibXtDesc*>input, <cudaLibXtDesc*>output)
    check_status(__status__)


cpdef xt_exec_descriptor_z2d(int plan, intptr_t input, intptr_t output):
    """See `cufftXtExecDescriptorZ2D`."""
    with nogil:
        __status__ = cufftXtExecDescriptorZ2D(<cufftHandle>plan, <cudaLibXtDesc*>input, <cudaLibXtDesc*>output)
    check_status(__status__)


cpdef xt_query_plan(int plan, intptr_t query_struct, int query_type):
    """See `cufftXtQueryPlan`."""
    with nogil:
        __status__ = cufftXtQueryPlan(<cufftHandle>plan, <void*>query_struct, <_XtQueryType>query_type)
    check_status(__status__)


cpdef xt_clear_callback(int plan, int cb_type):
    """See `cufftXtClearCallback`."""
    with nogil:
        __status__ = cufftXtClearCallback(<cufftHandle>plan, <_XtCallbackType>cb_type)
    check_status(__status__)


cpdef xt_set_callback_shared_size(int plan, int cb_type, size_t shared_size):
    """See `cufftXtSetCallbackSharedSize`."""
    with nogil:
        __status__ = cufftXtSetCallbackSharedSize(<cufftHandle>plan, <_XtCallbackType>cb_type, shared_size)
    check_status(__status__)


cpdef size_t xt_make_plan_many(int plan, int rank, n, inembed, long long int istride, long long int idist, int inputtype, onembed, long long int ostride, long long int odist, int outputtype, long long int batch, int executiontype) except? 0:
    """See `cufftXtMakePlanMany`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _n_
    _cyb_get_resource_ptr[int64_t](_n_, n, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _inembed_
    _cyb_get_resource_ptr[int64_t](_inembed_, inembed, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _onembed_
    _cyb_get_resource_ptr[int64_t](_onembed_, onembed, <int64_t*>NULL)
    cdef size_t work_size
    with nogil:
        __status__ = cufftXtMakePlanMany(<cufftHandle>plan, rank, <long long int*>(_n_.data()), <long long int*>(_inembed_.data()), istride, idist, <DataType>inputtype, <long long int*>(_onembed_.data()), ostride, odist, <DataType>outputtype, batch, &work_size, <DataType>executiontype)
    check_status(__status__)
    return work_size


cpdef size_t xt_get_size_many(int plan, int rank, n, inembed, long long int istride, long long int idist, int inputtype, onembed, long long int ostride, long long int odist, int outputtype, long long int batch, int executiontype) except? 0:
    """See `cufftXtGetSizeMany`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _n_
    _cyb_get_resource_ptr[int64_t](_n_, n, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _inembed_
    _cyb_get_resource_ptr[int64_t](_inembed_, inembed, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _onembed_
    _cyb_get_resource_ptr[int64_t](_onembed_, onembed, <int64_t*>NULL)
    cdef size_t work_size
    with nogil:
        __status__ = cufftXtGetSizeMany(<cufftHandle>plan, rank, <long long int*>(_n_.data()), <long long int*>(_inembed_.data()), istride, idist, <DataType>inputtype, <long long int*>(_onembed_.data()), ostride, odist, <DataType>outputtype, batch, &work_size, <DataType>executiontype)
    check_status(__status__)
    return work_size


cpdef xt_exec(int plan, intptr_t input, intptr_t output, int direction):
    """See `cufftXtExec`."""
    with nogil:
        __status__ = cufftXtExec(<cufftHandle>plan, <void*>input, <void*>output, direction)
    check_status(__status__)


cpdef xt_exec_descriptor(int plan, intptr_t input, intptr_t output, int direction):
    """See `cufftXtExecDescriptor`."""
    with nogil:
        __status__ = cufftXtExecDescriptor(<cufftHandle>plan, <cudaLibXtDesc*>input, <cudaLibXtDesc*>output, direction)
    check_status(__status__)


cpdef xt_set_work_area_policy(int plan, int policy, intptr_t work_size):
    """See `cufftXtSetWorkAreaPolicy`."""
    with nogil:
        __status__ = cufftXtSetWorkAreaPolicy(<cufftHandle>plan, <_XtWorkAreaPolicy>policy, <size_t*>work_size)
    check_status(__status__)


cpdef attach_comm(int plan, int comm_type, intptr_t comm_handle):
    """See `cufftMpAttachComm`."""
    with nogil:
        __status__ = cufftMpAttachComm(<cufftHandle>plan, <_MpCommType>comm_type, <void*>comm_handle)
    check_status(__status__)


cpdef xt_set_distribution(int plan, int rank, lower_input, upper_input, lower_output, upper_output, strides_input, strides_output):
    """See `cufftXtSetDistribution`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _lower_input_
    _cyb_get_resource_ptr[int64_t](_lower_input_, lower_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _upper_input_
    _cyb_get_resource_ptr[int64_t](_upper_input_, upper_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _lower_output_
    _cyb_get_resource_ptr[int64_t](_lower_output_, lower_output, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _upper_output_
    _cyb_get_resource_ptr[int64_t](_upper_output_, upper_output, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _strides_input_
    _cyb_get_resource_ptr[int64_t](_strides_input_, strides_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _strides_output_
    _cyb_get_resource_ptr[int64_t](_strides_output_, strides_output, <int64_t*>NULL)
    with nogil:
        __status__ = cufftXtSetDistribution(<cufftHandle>plan, rank, <const long long int*>(_lower_input_.data()), <const long long int*>(_upper_input_.data()), <const long long int*>(_lower_output_.data()), <const long long int*>(_upper_output_.data()), <const long long int*>(_strides_input_.data()), <const long long int*>(_strides_output_.data()))
    check_status(__status__)


cpdef xt_set_subformat_default(int plan, int subformat_forward, int subformat_inverse):
    """See `cufftXtSetSubformatDefault`."""
    with nogil:
        __status__ = cufftXtSetSubformatDefault(<cufftHandle>plan, <_XtSubFormat>subformat_forward, <_XtSubFormat>subformat_inverse)
    check_status(__status__)


cpdef intptr_t create_reshape() except? -1:
    """See `cufftMpCreateReshape`."""
    cdef ReshapeHandle handle
    with nogil:
        __status__ = cufftMpCreateReshape(&handle)
    check_status(__status__)
    return <intptr_t>handle


cpdef attach_reshape_comm(intptr_t handle, int comm_type, intptr_t comm_handle):
    """See `cufftMpAttachReshapeComm`."""
    with nogil:
        __status__ = cufftMpAttachReshapeComm(<ReshapeHandle>handle, <_MpCommType>comm_type, <void*>comm_handle)
    check_status(__status__)


cpdef size_t get_reshape_size(intptr_t handle) except? -1:
    """See `cufftMpGetReshapeSize`."""
    cdef size_t workspace_size
    with nogil:
        __status__ = cufftMpGetReshapeSize(<ReshapeHandle>handle, &workspace_size)
    check_status(__status__)
    return workspace_size


cpdef make_reshape_11_2(intptr_t handle, size_t element_size, int rank, lower_input, upper_input, lower_output, upper_output, strides_input, strides_output):
    """See `__cufftMpMakeReshape_11_2`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _lower_input_
    _cyb_get_resource_ptr[int64_t](_lower_input_, lower_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _upper_input_
    _cyb_get_resource_ptr[int64_t](_upper_input_, upper_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _lower_output_
    _cyb_get_resource_ptr[int64_t](_lower_output_, lower_output, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _upper_output_
    _cyb_get_resource_ptr[int64_t](_upper_output_, upper_output, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _strides_input_
    _cyb_get_resource_ptr[int64_t](_strides_input_, strides_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _strides_output_
    _cyb_get_resource_ptr[int64_t](_strides_output_, strides_output, <int64_t*>NULL)
    with nogil:
        __status__ = __cufftMpMakeReshape_11_2(<ReshapeHandle>handle, element_size, rank, <const long long int*>(_lower_input_.data()), <const long long int*>(_upper_input_.data()), <const long long int*>(_lower_output_.data()), <const long long int*>(_upper_output_.data()), <const long long int*>(_strides_input_.data()), <const long long int*>(_strides_output_.data()))
    check_status(__status__)


cpdef exec_reshape_async(intptr_t handle, intptr_t data_out, intptr_t data_in, intptr_t workspace, intptr_t stream):
    """See `cufftMpExecReshapeAsync`."""
    with nogil:
        __status__ = cufftMpExecReshapeAsync(<ReshapeHandle>handle, <void*>data_out, <const void*>data_in, <void*>workspace, <Stream>stream)
    check_status(__status__)


cpdef destroy_reshape(intptr_t handle):
    """See `cufftMpDestroyReshape`."""
    with nogil:
        __status__ = cufftMpDestroyReshape(<ReshapeHandle>handle)
    check_status(__status__)


cpdef make_reshape_11_4(intptr_t handle, size_t element_size, int rank, lower_input, upper_input, strides_input, lower_output, upper_output, strides_output, intptr_t comm_handle, int comm_type):
    """See `__cufftMpMakeReshape_11_4`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _lower_input_
    _cyb_get_resource_ptr[int64_t](_lower_input_, lower_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _upper_input_
    _cyb_get_resource_ptr[int64_t](_upper_input_, upper_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _strides_input_
    _cyb_get_resource_ptr[int64_t](_strides_input_, strides_input, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _lower_output_
    _cyb_get_resource_ptr[int64_t](_lower_output_, lower_output, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _upper_output_
    _cyb_get_resource_ptr[int64_t](_upper_output_, upper_output, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _strides_output_
    _cyb_get_resource_ptr[int64_t](_strides_output_, strides_output, <int64_t*>NULL)
    with nogil:
        __status__ = __cufftMpMakeReshape_11_4(<ReshapeHandle>handle, element_size, rank, <const long long int*>(_lower_input_.data()), <const long long int*>(_upper_input_.data()), <const long long int*>(_strides_input_.data()), <const long long int*>(_lower_output_.data()), <const long long int*>(_upper_output_.data()), <const long long int*>(_strides_output_.data()), <void*>comm_handle, <_MpCommType>comm_type)
    check_status(__status__)


cpdef make_reshape(intptr_t handle, size_t element_size, int rank, lower_input, upper_input, strides_input, lower_output, upper_output, strides_output, intptr_t comm_handle, int comm_type):
    # get_version() call takes about 100-200 ns
    cdef int version = get_version()
    if version < 11400:
        attach_reshape_comm(handle, comm_type, comm_handle)
        make_reshape_11_2(handle, element_size, rank, lower_input, upper_input, lower_output, upper_output, strides_input, strides_output)
    else:
        make_reshape_11_4(handle, element_size, rank, lower_input, upper_input, strides_input, lower_output, upper_output, strides_output, comm_handle, comm_type)


cpdef intptr_t set_descriptor_data(intptr_t descriptor, intptr_t data, int subformat):
    """This is not part of the cuFFTMp API. This is a hack to allow calling
    xt_exec_descriptor by reusing a descriptor. The motivation is that the regular
    xt_exec API allows us to pass our own data buffers and set the direction, but
    doesn't allow setting the subformat (distribution)."""
    cdef cudaLibXtDesc* desc = <cudaLibXtDesc*>descriptor
    cdef intptr_t ptr = <intptr_t>(desc.descriptor.data[0])
    desc.descriptor.data[0] = <void*>data
    desc.subFormat = subformat
    # return the previous data ptr
    return ptr
del _cyb_IntEnum
