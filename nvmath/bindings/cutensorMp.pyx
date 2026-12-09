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
from libcpp.vector cimport vector as _cyb_vector
from nvmath.bindings._internal.utils cimport (
    get_resource_ptr as _cyb_get_resource_ptr,
    nullable_unique_ptr as _cyb_nullable_unique_ptr,
)

from enum import IntEnum as _cyb_IntEnum


# <<<< END OF PREAMBLE CONTENT >>>>

cimport cython  # NOQA
from libcpp.vector cimport vector

from ._internal.utils cimport get_resource_ptr, get_resource_ptrs, nullable_unique_ptr
from .cutensor import Status
from enum import IntEnum as _IntEnum

import numpy as _numpy


###############################################################################
# Enum
###############################################################################

class Algo(_cyb_IntEnum):
    """
    See `cutensorMpAlgo_t`.
    """
    DEFAULT = CUTENSORMP_ALGO_DEFAULT

class PlanAttribute(_cyb_IntEnum):
    """
    See `cutensorMpPlanAttribute_t`.
    """
    REQUIRED_WORKSPACE_DEVICE = CUTENSORMP_PLAN_REQUIRED_WORKSPACE_DEVICE
    REQUIRED_WORKSPACE_HOST = CUTENSORMP_PLAN_REQUIRED_WORKSPACE_HOST

class TensorDescriptorAttribute(_cyb_IntEnum):
    """
    See `cutensorMpTensorDescriptorAttribute_t`.
    """
    NUM_MODES = CUTENSORMP_TENSOR_DESCRIPTOR_NUM_MODES
    LOCAL_EXTENT = CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_EXTENT
    LOCAL_ELEMENT_STRIDE = CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_ELEMENT_STRIDE
    LOCAL_BLOCK_SIZE = CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_BLOCK_SIZE
    LOCAL_BLOCK_STRIDE = CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_BLOCK_STRIDE
    LOCAL_STORAGE_SIZE = CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_STORAGE_SIZE


###############################################################################
# Error handling
###############################################################################

class cuTENSORMpError(Exception):

    def __init__(self, status):
        self.status = status
        s = Status(status)
        cdef str err = (
            f"{s.name} ({s.value}). You can set CUTENSORMP_LOG_LEVEL=5 and "
            f"CUTENSOR_LOG_LEVEL=5 environment variables to enable logging to learn more."
        )
        super(cuTENSORMpError, self).__init__(err)

    def __reduce__(self):
        return (type(self), (self.status,))


@cython.profile(False)
cpdef inline check_status(int status):
    if status != 0:
        raise cuTENSORMpError(status)


###############################################################################
# Wrapper functions
###############################################################################

cpdef intptr_t create(intptr_t comm, int local_device_id, intptr_t stream) except? 0:
    """See `cutensorMpCreate`."""
    cdef Handle handle
    with nogil:
        __status__ = cutensorMpCreate(&handle, <ncclComm>comm, local_device_id, <Stream>stream)
    check_status(__status__)
    return <intptr_t>handle


cpdef destroy(intptr_t handle):
    """See `cutensorMpDestroy`."""
    with nogil:
        __status__ = cutensorMpDestroy(<Handle>handle)
    check_status(__status__)


cpdef intptr_t create_tensor_descriptor(intptr_t handle, uint32_t num_modes, extent, element_stride, block_size, block_stride, nranks_per_mode, uint32_t nranks, ranks, int data_type) except? 0:
    """See `cutensorMpCreateTensorDescriptor`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _extent_
    _cyb_get_resource_ptr[int64_t](_extent_, extent, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _element_stride_
    _cyb_get_resource_ptr[int64_t](_element_stride_, element_stride, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _block_size_
    _cyb_get_resource_ptr[int64_t](_block_size_, block_size, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _block_stride_
    _cyb_get_resource_ptr[int64_t](_block_stride_, block_stride, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _nranks_per_mode_
    _cyb_get_resource_ptr[int64_t](_nranks_per_mode_, nranks_per_mode, <int64_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _ranks_
    _cyb_get_resource_ptr[int32_t](_ranks_, ranks, <int32_t*>NULL)
    cdef TensorDescriptor desc
    with nogil:
        __status__ = cutensorMpCreateTensorDescriptor(<const Handle>handle, &desc, <const uint32_t>num_modes, <const int64_t*>(_extent_.data()), <const int64_t*>(_element_stride_.data()), <const int64_t*>(_block_size_.data()), <const int64_t*>(_block_stride_.data()), <const int64_t*>(_nranks_per_mode_.data()), <const uint32_t>nranks, <const int32_t*>(_ranks_.data()), <const DataType>data_type)
    check_status(__status__)
    return <intptr_t>desc


cpdef destroy_tensor_descriptor(intptr_t desc):
    """See `cutensorMpDestroyTensorDescriptor`."""
    with nogil:
        __status__ = cutensorMpDestroyTensorDescriptor(<TensorDescriptor>desc)
    check_status(__status__)


cpdef intptr_t create_contraction(intptr_t handle, intptr_t desc_a, modes_a, int op_a, intptr_t desc_b, modes_b, int op_b, intptr_t desc_c, modes_c, int op_c, intptr_t desc_d, modes_d, intptr_t desc_compute) except? 0:
    """See `cutensorMpCreateContraction`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _modes_a_
    _cyb_get_resource_ptr[int32_t](_modes_a_, modes_a, <int32_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _modes_b_
    _cyb_get_resource_ptr[int32_t](_modes_b_, modes_b, <int32_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _modes_c_
    _cyb_get_resource_ptr[int32_t](_modes_c_, modes_c, <int32_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _modes_d_
    _cyb_get_resource_ptr[int32_t](_modes_d_, modes_d, <int32_t*>NULL)
    cdef OperationDescriptor desc
    with nogil:
        __status__ = cutensorMpCreateContraction(<const Handle>handle, &desc, <const TensorDescriptor>desc_a, <const int32_t*>(_modes_a_.data()), <cutensorOperator_t>op_a, <const TensorDescriptor>desc_b, <const int32_t*>(_modes_b_.data()), <cutensorOperator_t>op_b, <const TensorDescriptor>desc_c, <const int32_t*>(_modes_c_.data()), <cutensorOperator_t>op_c, <const TensorDescriptor>desc_d, <const int32_t*>(_modes_d_.data()), <const cutensorComputeDescriptor_t>desc_compute)
    check_status(__status__)
    return <intptr_t>desc


cpdef destroy_operation_descriptor(intptr_t desc):
    """See `cutensorMpDestroyOperationDescriptor`."""
    with nogil:
        __status__ = cutensorMpDestroyOperationDescriptor(<OperationDescriptor>desc)
    check_status(__status__)


cpdef intptr_t create_plan_preference(intptr_t handle, int cutensormp_algo, uint64_t cutensormp_workspace_size_device, uint64_t cutensormp_workspace_size_host) except? 0:
    """See `cutensorMpCreatePlanPreference`."""
    cdef PlanPreference pref
    with nogil:
        __status__ = cutensorMpCreatePlanPreference(<const Handle>handle, &pref, <const _Algo>cutensormp_algo, <const uint64_t>cutensormp_workspace_size_device, <const uint64_t>cutensormp_workspace_size_host)
    check_status(__status__)
    return <intptr_t>pref


cpdef destroy_plan_preference(intptr_t pref):
    """See `cutensorMpDestroyPlanPreference`."""
    with nogil:
        __status__ = cutensorMpDestroyPlanPreference(<PlanPreference>pref)
    check_status(__status__)


cpdef intptr_t create_plan(intptr_t handle, intptr_t desc, intptr_t pref) except? 0:
    """See `cutensorMpCreatePlan`."""
    cdef Plan plan
    with nogil:
        __status__ = cutensorMpCreatePlan(<const Handle>handle, &plan, <const OperationDescriptor>desc, <const PlanPreference>pref)
    check_status(__status__)
    return <intptr_t>plan


cpdef destroy_plan(intptr_t plan):
    """See `cutensorMpDestroyPlan`."""
    with nogil:
        __status__ = cutensorMpDestroyPlan(<Plan>plan)
    check_status(__status__)


######################### Python specific utility #########################

cdef dict plan_attribute_sizes = {
    CUTENSORMP_PLAN_REQUIRED_WORKSPACE_DEVICE: _numpy.uint64,
    CUTENSORMP_PLAN_REQUIRED_WORKSPACE_HOST: _numpy.uint64,
}

cpdef get_plan_attribute_dtype(int attr):
    """Get the Python data type of the corresponding :class:`PlanAttribute` attribute.

    Args:
        attr (:class:`PlanAttribute`): The attribute to query.

    Returns:
        The data type of the queried attribute.

    .. note:: This API has no C counterpart and is a convenient helper for
        allocating memory for :func:`plan_get_attribute`.
    """
    return plan_attribute_sizes[attr]

###########################################################################

cpdef plan_get_attribute(intptr_t handle, intptr_t plan, int attribute, intptr_t buf, size_t size_in_bytes):
    """See `cutensorMpPlanGetAttribute`."""
    with nogil:
        __status__ = cutensorMpPlanGetAttribute(<const Handle>handle, <const Plan>plan, <const _PlanAttribute>attribute, <void*>buf, <const size_t>size_in_bytes)
    check_status(__status__)


cpdef contract(intptr_t handle, intptr_t plan, intptr_t alpha, intptr_t a, intptr_t b, intptr_t beta, intptr_t c, intptr_t d, intptr_t device_workspace, intptr_t host_workspace):
    """See `cutensorMpContract`."""
    with nogil:
        __status__ = cutensorMpContract(<const Handle>handle, <const Plan>plan, <const void*>alpha, <const void*>a, <const void*>b, <const void*>beta, <const void*>c, <void*>d, <void*>device_workspace, <void*>host_workspace)
    check_status(__status__)


cpdef clear_operation_cache(intptr_t handle):
    """See `cutensorMpClearOperationCache`."""
    with nogil:
        __status__ = cutensorMpClearOperationCache(<Handle>handle)
    check_status(__status__)


######################### Python specific utility #########################

cdef dict tensor_descriptor_attribute_sizes = {
    CUTENSORMP_TENSOR_DESCRIPTOR_NUM_MODES: _numpy.uint32,
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_EXTENT: _numpy.int64,
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_ELEMENT_STRIDE: _numpy.int64,
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_BLOCK_SIZE: _numpy.int64,
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_BLOCK_STRIDE: _numpy.int64,
    CUTENSORMP_TENSOR_DESCRIPTOR_LOCAL_STORAGE_SIZE: _numpy.uint64,
}

cpdef get_tensor_descriptor_attribute_dtype(int attr):
    """Get the Python data type of the corresponding :class:`TensorDescriptorAttribute` attribute.

    Args:
        attr (:class:`TensorDescriptorAttribute`): The attribute to query.

    Returns:
        The data type of the queried attribute.

    .. note:: This API has no C counterpart and is a convenient helper for
        allocating memory for :func:`tensor_descriptor_get_attribute`.
    """
    return tensor_descriptor_attribute_sizes[attr]

###########################################################################

cpdef tensor_descriptor_get_attribute(intptr_t handle, intptr_t desc, int attribute, intptr_t buf, size_t size_in_bytes):
    """See `cutensorMpTensorDescriptorGetAttribute`."""
    with nogil:
        __status__ = cutensorMpTensorDescriptorGetAttribute(<Handle>handle, <TensorDescriptor>desc, <_TensorDescriptorAttribute>attribute, <void*>buf, size_in_bytes)
    check_status(__status__)


cpdef intptr_t create_redistribution(intptr_t handle, intptr_t desc_dst, modes_dst, intptr_t desc_src, modes_src) except? 0:
    """See `cutensorMpCreateRedistribution`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _modes_dst_
    _cyb_get_resource_ptr[int32_t](_modes_dst_, modes_dst, <int32_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _modes_src_
    _cyb_get_resource_ptr[int32_t](_modes_src_, modes_src, <int32_t*>NULL)
    cdef OperationDescriptor desc
    with nogil:
        __status__ = cutensorMpCreateRedistribution(<const Handle>handle, &desc, <const TensorDescriptor>desc_dst, <const int32_t*>(_modes_dst_.data()), <const TensorDescriptor>desc_src, <const int32_t*>(_modes_src_.data()))
    check_status(__status__)
    return <intptr_t>desc


cpdef intptr_t create_unfolding(intptr_t handle, intptr_t desc_src, uint32_t num_groups, group_mode_indices, group_size, intptr_t desc_dst) except? 0:
    """See `cutensorMpCreateUnfolding`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _group_mode_indices_
    _cyb_get_resource_ptr[int32_t](_group_mode_indices_, group_mode_indices, <int32_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _group_size_
    _cyb_get_resource_ptr[int64_t](_group_size_, group_size, <int64_t*>NULL)
    cdef OperationDescriptor desc
    with nogil:
        __status__ = cutensorMpCreateUnfolding(<const Handle>handle, &desc, <const TensorDescriptor>desc_src, <const uint32_t>num_groups, <const int32_t*>(_group_mode_indices_.data()), <const int64_t*>(_group_size_.data()), <const TensorDescriptor>desc_dst)
    check_status(__status__)
    return <intptr_t>desc


cpdef intptr_t create_folding(intptr_t handle, intptr_t desc_src, intptr_t desc_dst, uint32_t num_groups, group_mode_indices, group_size) except? 0:
    """See `cutensorMpCreateFolding`."""
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int32_t] ] _group_mode_indices_
    _cyb_get_resource_ptr[int32_t](_group_mode_indices_, group_mode_indices, <int32_t*>NULL)
    cdef _cyb_nullable_unique_ptr[ _cyb_vector[int64_t] ] _group_size_
    _cyb_get_resource_ptr[int64_t](_group_size_, group_size, <int64_t*>NULL)
    cdef OperationDescriptor desc
    with nogil:
        __status__ = cutensorMpCreateFolding(<const Handle>handle, &desc, <const TensorDescriptor>desc_src, <const TensorDescriptor>desc_dst, <const uint32_t>num_groups, <const int32_t*>(_group_mode_indices_.data()), <const int64_t*>(_group_size_.data()))
    check_status(__status__)
    return <intptr_t>desc


cpdef set_stream(intptr_t handle, intptr_t plan, intptr_t stream):
    """See `cutensorMpSetStream`."""
    with nogil:
        __status__ = cutensorMpSetStream(<const Handle>handle, <const Plan>plan, <const Stream>stream)
    check_status(__status__)


cpdef redistribute(intptr_t handle, intptr_t plan, intptr_t dst, intptr_t src, intptr_t device_workspace, intptr_t host_workspace):
    """See `cutensorMpRedistribute`."""
    with nogil:
        __status__ = cutensorMpRedistribute(<const Handle>handle, <const Plan>plan, <void*>dst, <const void*>src, <void*>device_workspace, <void*>host_workspace)
    check_status(__status__)


cpdef unfold(intptr_t handle, intptr_t plan, intptr_t src, intptr_t dst, intptr_t device_workspace, intptr_t host_workspace):
    """See `cutensorMpUnfold`."""
    with nogil:
        __status__ = cutensorMpUnfold(<const Handle>handle, <const Plan>plan, <const void*>src, <void*>dst, <void*>device_workspace, <void*>host_workspace)
    check_status(__status__)


cpdef fold(intptr_t handle, intptr_t plan, intptr_t src, intptr_t dst, intptr_t device_workspace, intptr_t host_workspace):
    """See `cutensorMpFold`."""
    with nogil:
        __status__ = cutensorMpFold(<const Handle>handle, <const Plan>plan, <const void*>src, <void*>dst, <void*>device_workspace, <void*>host_workspace)
    check_status(__status__)
del _cyb_IntEnum
