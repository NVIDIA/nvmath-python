# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Entry point to using tensors from different libraries seamlessly.
"""

__all__ = [
    "infer_tensor_package",
    "maybe_register_package",
    "wrap_operand",
    "wrap_operands",
    "to",
    "copy_",
    "TensorHolder",
    "AnyTensor",
]

from collections.abc import Sequence

from . import _tensor_wrapping_impl

# Preserve the private registry _TENSOR_TYPES because it is used by other modules
from ._tensor_wrapping_impl import _TENSOR_TYPES as _TENSOR_TYPES
from ._tensor_wrapping_impl import infer_tensor_package, wrap_operand, wrap_operands
from ._tensor_wrapping_impl import maybe_register_package as maybe_register_package
from .tensor_ifc import AnyTensor, TensorHolder

# Declare the export for static tools without binding it at runtime.
_SUPPORTED_PACKAGES: tuple[str, ...]


def __getattr__(name: str) -> tuple[str, ...]:
    if name == "_SUPPORTED_PACKAGES":
        # Lazy registration inside _tensor_wrapping_impl replaces
        # _SUPPORTED_PACKAGES with a new tuple.
        # A direct import would retain the old tuple. Leave the name undefined in
        # this module so __getattr__ forwards each lookup to the registry owner.
        return _tensor_wrapping_impl._SUPPORTED_PACKAGES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def to(operands: Sequence[TensorHolder], device_id, stream_holder) -> Sequence[TensorHolder]:
    """
    Copy the wrapped operands to the specified device_id (None or int) and return the
    wrapped operands on the device.
    """
    assert isinstance(operands, Sequence) and isinstance(operands[0], TensorHolder)
    return tuple(o.to(device_id, stream_holder) for o in operands)


def copy_(src: Sequence[TensorHolder], dest: Sequence[TensorHolder], stream_holder):
    """
    Copy the wrapped operands in src to the corresponding wrapped operands in dest.
    """
    for s, d in zip(src, dest, strict=True):
        d.copy_(s, stream_holder=stream_holder)
