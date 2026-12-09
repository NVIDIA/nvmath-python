# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import sys

from nvmath.internal.tensor_wrapper import wrap_operand


def synchronize_dense_tensor(wrapped_tensor, *, stream_ptr=None):
    """
    This utility synchronizes the provided wrapped tensor for operations performed
    on it in the stream specified by ``stream_ptr``.

    The returned object is also a wrapped tensor.
    """
    if stream_ptr is None or wrapped_tensor.device == "cpu":
        return wrapped_tensor

    package = sys.modules[wrapped_tensor.name]
    capsule = wrapped_tensor.tensor.__dlpack__(stream=stream_ptr)
    tensor = package.from_dlpack(capsule)

    wrapped_tensor = wrap_operand(tensor)
    return wrapped_tensor
