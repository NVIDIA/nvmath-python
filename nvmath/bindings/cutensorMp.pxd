# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated across versions from 2.5.0 to 2.9.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    intptr_t,
    uint32_t,
    uint64_t,
)


# <<<< END OF PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t

from .cycutensorMp cimport *
from nvmath.bindings.cycutensor cimport cutensorOperator_t, cutensorComputeDescriptor_t



###############################################################################
# Types
###############################################################################

ctypedef ncclComm_t NcclComm
ctypedef cutensorMpHandle_t Handle
ctypedef cutensorMpTensorDescriptor_t TensorDescriptor
ctypedef cutensorMpPlanPreference_t PlanPreference
ctypedef cutensorMpPlan_t Plan
ctypedef cutensorMpOperationDescriptor_t OperationDescriptor
ctypedef cutensorMpContractionDescriptor_t ContractionDescriptor
ctypedef cutensorMpContractionPlan_t ContractionPlan

# Backward-compatibility aliases for pre-UpperCamelCase opaque type names.
ctypedef NcclComm ncclComm

ctypedef cudaStream_t Stream
ctypedef cudaDataType DataType


###############################################################################
# Enum
###############################################################################

ctypedef cutensorMpAlgo_t _Algo
ctypedef cutensorMpPlanAttribute_t _PlanAttribute
ctypedef cutensorMpTensorDescriptorAttribute_t _TensorDescriptorAttribute


###############################################################################
# Functions
###############################################################################

cpdef intptr_t create(intptr_t comm, int local_device_id, intptr_t stream) except? 0
cpdef destroy(intptr_t handle)
cpdef intptr_t create_tensor_descriptor(intptr_t handle, uint32_t num_modes, extent, element_stride, block_size, block_stride, nranks_per_mode, uint32_t nranks, ranks, int data_type) except? 0
cpdef destroy_tensor_descriptor(intptr_t desc)
cpdef intptr_t create_contraction(intptr_t handle, intptr_t desc_a, modes_a, int op_a, intptr_t desc_b, modes_b, int op_b, intptr_t desc_c, modes_c, int op_c, intptr_t desc_d, modes_d, intptr_t desc_compute) except? 0
cpdef destroy_operation_descriptor(intptr_t desc)
cpdef intptr_t create_plan_preference(intptr_t handle, int cutensormp_algo, uint64_t cutensormp_workspace_size_device, uint64_t cutensormp_workspace_size_host) except? 0
cpdef destroy_plan_preference(intptr_t pref)
cpdef intptr_t create_plan(intptr_t handle, intptr_t desc, intptr_t pref) except? 0
cpdef destroy_plan(intptr_t plan)
cpdef get_plan_attribute_dtype(int attr)
cpdef plan_get_attribute(intptr_t handle, intptr_t plan, int attribute, intptr_t buf, size_t size_in_bytes)
cpdef contract(intptr_t handle, intptr_t plan, intptr_t alpha, intptr_t a, intptr_t b, intptr_t beta, intptr_t c, intptr_t d, intptr_t device_workspace, intptr_t host_workspace)
cpdef clear_operation_cache(intptr_t handle)
cpdef get_tensor_descriptor_attribute_dtype(int attr)
cpdef tensor_descriptor_get_attribute(intptr_t handle, intptr_t desc, int attribute, intptr_t buf, size_t size_in_bytes)
cpdef intptr_t create_redistribution(intptr_t handle, intptr_t desc_dst, modes_dst, intptr_t desc_src, modes_src) except? 0
cpdef intptr_t create_unfolding(intptr_t handle, intptr_t desc_src, uint32_t num_groups, group_mode_indices, group_size, intptr_t desc_dst) except? 0
cpdef intptr_t create_folding(intptr_t handle, intptr_t desc_src, intptr_t desc_dst, uint32_t num_groups, group_mode_indices, group_size) except? 0
cpdef set_stream(intptr_t handle, intptr_t plan, intptr_t stream)
cpdef redistribute(intptr_t handle, intptr_t plan, intptr_t dst, intptr_t src, intptr_t device_workspace, intptr_t host_workspace)
cpdef unfold(intptr_t handle, intptr_t plan, intptr_t src, intptr_t dst, intptr_t device_workspace, intptr_t host_workspace)
cpdef fold(intptr_t handle, intptr_t plan, intptr_t src, intptr_t dst, intptr_t device_workspace, intptr_t host_workspace)
