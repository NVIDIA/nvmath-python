# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Sequence

from nvmath._internal._strides_helpers import compute_strides

__all__ = [
    "compute_pointer_alignment",
    "get_optimized_strides",
]


def compute_pointer_alignment(ptr: int) -> int:
    """
    Compute the pointer alignment for the given pointer.

    Args:
        ptr: Pointer address as integer

    Returns:
        The alignment value (256, 128, 64, 32, 16, 8, 4, 2, or 1)
    """
    return 256 if ptr == 0 else min(ptr & -ptr, 256)


def get_optimized_strides(
    input_modes: Sequence[Sequence[str]],
    output_modes: Sequence[str],
    output_shape: Sequence[int],
) -> Sequence[int]:
    """
    Get the optimized strides for a **binary** contraction output.

    Output modes are split into three groups:
        - hypermodes in both operands,
        - un-contracted modes from operand A,
        - un-contracted modes from operand B.

    In the optimized/canonical output layout, the hyper modes are
    placed at the beginning, followed by the group of modes with larger
    combined size, then the other group of modes.

    For example, "Pijab,Pabcd->Picjd" labels hypermode "P", A-only modes "i,j",
    and B-only modes "c,d". The canonical mode order is either "Pijcd" or "Pcdij",
    depending on which group has the larger combined size.

    Args:
        input_modes: Two sequences of mode labels (typically characters), one per operand.
        output_modes: Output subscript aligned with ``output_shape``.
        output_shape: Extent along each output mode.

    Returns:
        Strides in elements matching the memory order implied by ``output_modes``.
    """
    if len(input_modes) != 2:
        raise ValueError("Only binary contraction is supported for optimized strides")
    a_modes, b_modes = input_modes

    size_dict = dict(zip(output_modes, output_shape, strict=True))

    output_set = set(output_modes)
    if len(output_set) != len(output_modes):
        raise ValueError("Internal Error: calculating optimized strides is currently not supported for repeated output modes.")
    b_set = set(b_modes)

    hyper_modes = [m for m in a_modes if m in output_set and m in b_set]
    a_remaining_modes = [m for m in a_modes if m in output_set and m not in b_set]
    b_remaining_modes = [m for m in b_modes if m in output_set and m not in hyper_modes]

    combined_size_a = math.prod(size_dict[mode] for mode in a_remaining_modes)
    combined_size_b = math.prod(size_dict[mode] for mode in b_remaining_modes)

    if combined_size_a >= combined_size_b:
        canonical_output_modes = hyper_modes + a_remaining_modes + b_remaining_modes
    else:
        canonical_output_modes = hyper_modes + b_remaining_modes + a_remaining_modes

    canonical_output_shape = [size_dict[mode] for mode in canonical_output_modes]
    canonical_strides = compute_strides(canonical_output_shape, "C")

    stride_map = dict(zip(canonical_output_modes, canonical_strides, strict=True))

    # Permute strides back to the caller's output mode order.
    optimized_strides = [stride_map[mode] for mode in output_modes]
    return optimized_strides
