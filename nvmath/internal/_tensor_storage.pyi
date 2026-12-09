# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from typing import Generic, TypeVar

Tensor = TypeVar("Tensor")

class TensorStorage(Generic[Tensor]):
    tensor: Tensor
    def __init__(self, tensor: Tensor) -> None: ...
