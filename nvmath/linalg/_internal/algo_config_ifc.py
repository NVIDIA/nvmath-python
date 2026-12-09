# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Interface class to encapsulate low-level calls to get and set algorithm configuration
attributes.
"""

__all__ = ["AlgoConfigInterface"]

from nvmath._internal.attribute_ifc_factory import make_cublas_attribute_interface
from nvmath.bindings import cublasLt as cublaslt

# Create a class, AlgoConfigInterface, such that each enum member in
# MatmulAlgoConfigAttribute is exposed as a lowercase property (getter + setter).
# For example, if the class instance is stored as ``config_ifc``,
# then the enum member ``CLUSTER_SHAPE_ID`` becomes the property
# ``config_ifc.cluster_shape_id``.
#
# The handle is a single ``MatmulHeuristicResult``. The bindings convert it with int() to
# the address of its ``algo``, and holding it keeps that memory alive.
AlgoConfigInterface = make_cublas_attribute_interface(
    class_module=__name__,
    class_name="AlgoConfigInterface",
    attribute_enum=cublaslt.MatmulAlgoConfigAttribute,
    get_attribute_dtype_fn=cublaslt.get_matmul_algo_config_attribute_dtype,
    get_attribute_fn=cublaslt.matmul_algo_config_get_attribute,
    set_attribute_fn=cublaslt.matmul_algo_config_set_attribute,
)
