# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# Definitions shared by nvmath.fft.fft and the nvmath.fft._fft_impl extension.
# fft.py imports the extension at module scope, so anything the extension needs at
# its own import time has to live outside fft.py to avoid a cycle.

import logging
from collections.abc import Sequence
from dataclasses import dataclass

# Key creation, initial planning, and operand reset pass this sentinel
# to the planner for in-place FFTs to indicate that
# FFTOptions.result_layout is ignored.
_RESULT_LAYOUT_IGNORED = None


class UnsupportedLayoutError(Exception):
    """
    Error type for layouts not supported by the library.

    Args:
        message: The error message.

        permutation: The permutation needed to convert the input layout to a supported
            layout to the FFT operation. The same permutation needs to be applied to the
            result to obtain the axis sequence corresponding to the non-permuted input.

        axes: The dimensions along which the FFT is performed corresponding to the permuted
            operand layout.
    """

    def __init__(self, message, permutation, axes):
        self.message = message
        self.permutation = permutation
        self.axes = axes

    def __str__(self):
        return self.message


def complex_to_real_equivalent(name):
    assert "complex" in name, f"Internal Error ({name=})"
    m = name.split("complex")
    assert len(m) in (1, 2)
    size = int(m[-1]) // 2
    if len(m) == 1:
        return f"float{size}"
    else:
        return f"{m[0]}float{size}"


def real_to_complex_equivalent(name):
    assert "float" in name, f"Internal Error ({name=})"
    m = name.split("float")
    assert len(m) in (1, 2)
    size = int(m[-1])
    if len(m) == 1:
        return f"complex{size * 2}"
    else:
        return f"{m[0]}complex{size * 2}"


def _get_fft_result_and_compute_types(dtype, fft_abstract_type):
    """
    Return result and compute data type given the input data type and the FFT type.
    """
    if fft_abstract_type == "C2C":
        return dtype, dtype
    elif fft_abstract_type == "C2R":
        return complex_to_real_equivalent(dtype), dtype
    elif fft_abstract_type == "R2C":
        return real_to_complex_equivalent(dtype), dtype
    else:
        raise ValueError(f"Unsupported FFT Type: '{fft_abstract_type}'")


@dataclass
class PlanTraits:
    """An internal data class for capturing FFT plan traits."""

    result_shape: Sequence[int]
    result_strides: Sequence[int]
    optimized_result_layout: bool
    is_sample_interleaved: bool
    ordered_axes: Sequence[int]
    ordered_fft_in_shape: Sequence[int]
    ordered_fft_in_embedding_shape: Sequence[int]
    ordered_fft_out_shape: Sequence[int]
    fft_batch_size: int
    istride: int
    idistance: int
    ostride: int
    odistance: int


def get_null_logger(name):
    logger = logging.getLogger(name)
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    logger.setLevel(logging.CRITICAL + 1)  # Skip building records that NullHandler discards.
    return logger


# The logger the plan-traits computation logs to when no caller logger is supplied.
# Configured here (not in fft.py) so its NullHandler + propagate=False survive the
# removal of fft.py's get_fft_plan_traits; the _fft_impl extension fetches the same
# named logger. Built once per process.
NULL_PLAN_TRAITS_LOGGER = get_null_logger("get_fft_plan_traits_null")
