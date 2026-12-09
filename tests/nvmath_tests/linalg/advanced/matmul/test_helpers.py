# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for helper functions.
"""

import pytest

from .fp4_utils import HAS_TORCH_2_9

if not HAS_TORCH_2_9:
    pytest.skip("Torch >= 2.9 required for float8_e4m3fn support", allow_module_level=True)

import torch

from nvmath.linalg.advanced.helpers import matmul as matmul_helpers
from nvmath.linalg.advanced.helpers.matmul import (
    BlockScalingFormat,
    to_block_scale,
)

from .fp8_utils import assert_fp8_equal


def _make_scale(shape, dtype=torch.uint8, device="cpu"):
    n = 1
    for s in shape:
        n *= s
    return torch.arange(n, dtype=dtype, device=device).reshape(shape)


@pytest.mark.parametrize(
    "operand, scale_shape, fmt, axis",
    [
        # 2D
        ((128, 64), (128, 4), BlockScalingFormat.NVFP4, -1),
        # single batch dim
        ((2, 128, 64), (2, 128, 4), BlockScalingFormat.NVFP4, -1),
        # two batch dims
        ((2, 3, 128, 64), (2, 3, 128, 4), BlockScalingFormat.NVFP4, -1),
        (torch.empty((128, 32), dtype=torch.float4_e2m1fn_x2), (128, 4), BlockScalingFormat.NVFP4, None),
        (torch.empty((128, 32), dtype=torch.float4_e2m1fn_x2), (128, 4), BlockScalingFormat.NVFP4, 1),
    ],
)
def test_to_block_scale_valid_shapes(operand, scale_shape, fmt, axis):
    """to_block_scale should succeed and return a 1D tensor for valid inputs."""
    scale = _make_scale(scale_shape)
    out = to_block_scale(scale, operand, fmt, axis=axis)
    assert out.ndim == 1
    assert out.numel() == scale.numel()
    assert out.dtype == scale.dtype


@pytest.mark.parametrize(
    "operand_shape, wrong_scale_shape, fmt, axis",
    [
        # wrong matrix dim
        ((128, 64), (128, 8), BlockScalingFormat.NVFP4, -1),
        # wrong batch dim size
        ((2, 128, 64), (3, 128, 4), BlockScalingFormat.NVFP4, -1),
        # missing batch dim
        ((2, 3, 128, 64), (2, 128, 4), BlockScalingFormat.NVFP4, -1),
        # two batch dims swapped
        ((2, 3, 128, 64), (3, 2, 128, 4), BlockScalingFormat.NVFP4, -1),
    ],
)
def test_to_block_scale_invalid_shapes_raise(operand_shape, wrong_scale_shape, fmt, axis):
    """to_block_scale must raise ValueError for any shape mismatch."""
    scale = _make_scale(wrong_scale_shape)
    with pytest.raises(ValueError, match="shape"):
        to_block_scale(scale, operand_shape, fmt, axis=axis)


@pytest.mark.parametrize(
    "out,match",
    [
        (torch.empty((128, 4), dtype=torch.uint8), "out must be a 1D tensor"),
        (torch.empty(511, dtype=torch.uint8), "same number of elements"),
        (torch.empty(512, dtype=torch.float32), "same dtype"),
    ],
    ids=["out-rank", "out-size", "out-dtype"],
)
def test_to_block_scale_rejects_incompatible_output(out, match):
    scales = _make_scale((128, 4))
    with pytest.raises(ValueError, match=match):
        to_block_scale(scales, (128, 64), BlockScalingFormat.NVFP4, axis=-1, out=out)


def test_to_block_scale_rejects_axis_inconsistent_with_operand_layout():
    operand = torch.empty((128, 32), dtype=torch.float4_e2m1fn_x2)
    scales = torch.ones((128, 4), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Incorrect axis.*expected -1"):
        to_block_scale(scales, operand, BlockScalingFormat.NVFP4, axis=-2)


@pytest.mark.parametrize(
    "operand,axis,match",
    [
        ((128, 64), None, "Axis must be specified"),
        ((128, 64), 2, "last two dimensions"),
        ((0, 64), -1, "positive extents"),
        (torch.ones((128, 128), dtype=torch.float8_e4m3fn), None, "requires block_scaling_format"),
        (object(), -1, "tuple or a torch.Tensor"),
    ],
)
def test_expand_block_scale_rejects_invalid_operand(operand, axis, match):
    scales = torch.ones(512, dtype=torch.uint8)
    with pytest.raises(ValueError, match=match):
        matmul_helpers.expand_block_scale(scales, operand, "NVFP4", axis=axis)


def test_expand_block_scale_rejects_noncontiguous_scales():
    scales = torch.ones(1024, dtype=torch.uint8)[::2]
    with pytest.raises(ValueError, match="non-unit stride"):
        matmul_helpers.expand_block_scale(scales, (128, 64), "NVFP4", axis=-1)


def test_expand_block_scale_rejects_invalid_output_dtype():
    scales = torch.ones(512, dtype=torch.uint8)
    with pytest.raises(TypeError, match="output_dtype must be"):
        matmul_helpers.expand_block_scale(scales, (128, 64), "NVFP4", axis=-1, output_dtype=torch.uint8)


def test_mxfp8_scale_round_trip():
    """
    Tests MXFP8 helpers.
    """
    x = torch.ones((1024, 3 * 1024), dtype=torch.float8_e4m3fn)
    scales = matmul_helpers.create_mxfp8_scale(x, 3)
    y = matmul_helpers.apply_mxfp8_scale(x, scales, output_dtype=torch.float32)
    assert_fp8_equal(y, x.type(torch.float32) * 8)
    z = matmul_helpers.apply_mxfp8_scale(y, matmul_helpers.invert_mxfp8_scale(scales), output_dtype=torch.float32)
    assert_fp8_equal(z, x.type(torch.float32))


def test_mxfp8_scale_helpers_reject_invalid_input():
    x = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match=r"\[-127, 128\]"):
        matmul_helpers.create_mxfp8_scale(x, 129)
    with pytest.raises(ValueError, match="Only torch.Tensor"):
        matmul_helpers.create_mxfp8_scale([1.0], 0)
    with pytest.raises(ValueError, match="requires.*uint8"):
        matmul_helpers.invert_mxfp8_scale(torch.ones(4, dtype=torch.float32))


def test_mxfp8_scale_helpers_handle_zero_input():
    x = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    result = matmul_helpers.apply_mxfp8_scale(x, matmul_helpers.create_mxfp8_scale(x, 0))
    assert result.dtype == torch.float16
    assert torch.equal(result, torch.zeros_like(result))
