# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from typing import Any

from .tensor_ifc import Tensor, TensorHolder

_TENSOR_TYPES: dict[str, type[TensorHolder]]
_SUPPORTED_PACKAGES: tuple[str, ...]

def infer_tensor_package(tensor: Any) -> str: ...
def maybe_register_package(package: str) -> None: ...
def wrap_operand(native_operand: Tensor) -> TensorHolder[Tensor]: ...
def wrap_operands(native_operands: Sequence[Tensor]) -> Sequence[TensorHolder[Tensor]]: ...
