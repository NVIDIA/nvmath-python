# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = [
    "get_default_compute_type_from_dtype_names",
    "get_supported_compute_types",
    "get_compute_type_name",
    "BINARY_MIXED_DTYPE_COMBOS",
    "resolve_result_data_type",
]

import threading
from collections.abc import Sequence

from nvmath.bindings.cutensor import ComputeDesc  # type: ignore

DEFAULT_COMPUTE_TYPE: dict[str, int] = {}  # dtype_name -> default compute type
SUPPORTED_COMPUTE_TYPES: dict[str, set[int]] = {}  # dtype_name -> set of compute types supported
# Mixed-dtype counterparts, keyed by the ordered tuple of multiplicand dtypes.
DEFAULT_COMPUTE_TYPE_MIXED: dict[tuple[str, ...], int] = {}
SUPPORTED_COMPUTE_TYPES_MIXED: dict[tuple[str, ...], set[int]] = {}
COMPUTE_TYPE_TO_NAME: dict[int, str] = {}  # compute type -> compute type name
_typemap_lock = threading.Lock()

# Mixed operand dtype combinations supported by cuTENSOR's binary contraction
# (``cutensorCreateContraction``), keyed by the ordered tuple of multiplicand dtypes and
# mapping to the promoted result dtype. Only real-double x complex-double is natively
# supported (in either order); both require COMPUTE_64F.
# https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcreatecontraction
BINARY_MIXED_DTYPE_COMBOS: dict[tuple[str, ...], str] = {
    ("float64", "complex128"): "complex128",
    ("complex128", "float64"): "complex128",
}


def resolve_result_data_type(dtype_names: Sequence[str], supported_mixed_dtype_combos: dict[tuple[str, ...], str]) -> str:
    """
    Resolve the promoted result data type from the contraction operand data type names.

    Args:
        dtype_names: The data type names of the contraction operands (excluding any addend
            or output operand).

        supported_mixed_dtype_combos: The mixed data type combinations supported for this
            operation, mapping each ordered combination to the promoted result data type.
            May be empty, in which case only identical data types are supported.

    Returns:
        The promoted result data type name.

    Raises:
        ValueError: If the data type combination is not supported.
    """
    if len(set(dtype_names)) == 1:
        return dtype_names[0]
    combo = tuple(dtype_names)
    if combo not in supported_mixed_dtype_combos:
        supported = ", ".join(str(c) for c in supported_mixed_dtype_combos) or "none"
        raise ValueError(
            f"Unsupported mixed operand data type combination {combo}. Operands must share the same data "
            f"type, or use one of the supported mixed combinations: {supported}."
        )
    return supported_mixed_dtype_combos[combo]


def _maybe_initialize_compute_type_map():
    # https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcreatecontraction
    global DEFAULT_COMPUTE_TYPE, SUPPORTED_COMPUTE_TYPES, COMPUTE_TYPE_TO_NAME
    global DEFAULT_COMPUTE_TYPE_MIXED, SUPPORTED_COMPUTE_TYPES_MIXED
    if not DEFAULT_COMPUTE_TYPE:  # fast path if the map is already initialized
        with _typemap_lock:
            if not DEFAULT_COMPUTE_TYPE:  # double-check to avoid race condition
                DEFAULT_COMPUTE_TYPE = {
                    "float16": ComputeDesc.COMPUTE_32F(),
                    "bfloat16": ComputeDesc.COMPUTE_32F(),
                    "float32": ComputeDesc.COMPUTE_32F(),
                    "complex64": ComputeDesc.COMPUTE_32F(),
                    "complex128": ComputeDesc.COMPUTE_64F(),
                    "float64": ComputeDesc.COMPUTE_64F(),
                }
                SUPPORTED_COMPUTE_TYPES = {
                    "float16": {ComputeDesc.COMPUTE_32F()},
                    "bfloat16": {ComputeDesc.COMPUTE_32F()},
                    "float32": {
                        ComputeDesc.COMPUTE_32F(),
                        ComputeDesc.COMPUTE_TF32(),
                        ComputeDesc.COMPUTE_3XTF32(),
                        ComputeDesc.COMPUTE_16F(),
                        ComputeDesc.COMPUTE_16BF(),
                        ComputeDesc.COMPUTE_4X16F(),
                        ComputeDesc.COMPUTE_9X16BF(),
                    },
                    "complex64": {
                        ComputeDesc.COMPUTE_32F(),
                        ComputeDesc.COMPUTE_TF32(),
                        ComputeDesc.COMPUTE_3XTF32(),
                        ComputeDesc.COMPUTE_16F(),
                        ComputeDesc.COMPUTE_16BF(),
                        ComputeDesc.COMPUTE_4X16F(),
                        ComputeDesc.COMPUTE_9X16BF(),
                    },
                    "complex128": {
                        ComputeDesc.COMPUTE_32F(),
                        ComputeDesc.COMPUTE_64F(),
                        ComputeDesc.COMPUTE_8XINT8(),
                    },
                    "float64": {
                        ComputeDesc.COMPUTE_32F(),
                        ComputeDesc.COMPUTE_64F(),
                        ComputeDesc.COMPUTE_8XINT8(),
                    },
                }
                COMPUTE_TYPE_TO_NAME = {
                    ComputeDesc.COMPUTE_32F(): "COMPUTE_32F",
                    ComputeDesc.COMPUTE_64F(): "COMPUTE_64F",
                    ComputeDesc.COMPUTE_16F(): "COMPUTE_16F",
                    ComputeDesc.COMPUTE_4X16F(): "COMPUTE_4X16F",
                    ComputeDesc.COMPUTE_16BF(): "COMPUTE_16BF",
                    ComputeDesc.COMPUTE_TF32(): "COMPUTE_TF32",
                    ComputeDesc.COMPUTE_3XTF32(): "COMPUTE_3XTF32",
                    ComputeDesc.COMPUTE_9X16BF(): "COMPUTE_9X16BF",
                    ComputeDesc.COMPUTE_8XINT8(): "COMPUTE_8XINT8",
                }
                DEFAULT_COMPUTE_TYPE_MIXED = {
                    ("float64", "complex128"): ComputeDesc.COMPUTE_64F(),
                    ("complex128", "float64"): ComputeDesc.COMPUTE_64F(),
                }
                SUPPORTED_COMPUTE_TYPES_MIXED = {
                    ("float64", "complex128"): {ComputeDesc.COMPUTE_64F()},
                    ("complex128", "float64"): {ComputeDesc.COMPUTE_64F()},
                }
    return


def get_default_compute_type_from_dtype_names(dtype_names: Sequence[str]) -> int:
    _maybe_initialize_compute_type_map()
    if len(set(dtype_names)) == 1:
        dtype_name = dtype_names[0]
        if dtype_name not in DEFAULT_COMPUTE_TYPE:
            raise ValueError(f"Invalid data type: {dtype_name}")
        return DEFAULT_COMPUTE_TYPE[dtype_name]
    combo = tuple(dtype_names)
    if len(combo) == 2 and combo in DEFAULT_COMPUTE_TYPE_MIXED:
        return DEFAULT_COMPUTE_TYPE_MIXED[combo]
    raise ValueError(f"Invalid mixed data type combination: {combo}")


def get_supported_compute_types(dtype_names: Sequence[str]) -> set[int]:
    # https://docs.nvidia.com/cuda/cutensor/latest/api/cutensor.html#cutensorcreatecontraction
    _maybe_initialize_compute_type_map()
    if len(set(dtype_names)) == 1:
        dtype_name = dtype_names[0]
        if dtype_name not in SUPPORTED_COMPUTE_TYPES:
            raise ValueError(f"Invalid data type: {dtype_name}")
        return SUPPORTED_COMPUTE_TYPES[dtype_name]
    combo = tuple(dtype_names)
    if len(combo) == 2 and combo in SUPPORTED_COMPUTE_TYPES_MIXED:
        return SUPPORTED_COMPUTE_TYPES_MIXED[combo]
    raise ValueError(f"Invalid mixed data type combination: {combo}")


def get_compute_type_name(compute_type: int) -> str:
    _maybe_initialize_compute_type_map()
    if compute_type not in COMPUTE_TYPE_TO_NAME:
        raise ValueError(f"Invalid compute type: {compute_type}")
    return COMPUTE_TYPE_TO_NAME[compute_type]
