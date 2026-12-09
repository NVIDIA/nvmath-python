# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# cython: auto_pickle=False

cdef class TensorStorage:
    cdef public object tensor

    def __init__(self, tensor):
        self.tensor = tensor
