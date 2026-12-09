# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This example illustrates one simple way to choose the global output normalization
``d``, often called the global scale, for a layer whose output is stored in NVFP4.
The layer and its data are synthetic, crafted to make the effect of ``d`` easy to see.

How NVFP4 output uses ``d``:

- cuBLAS multiplies the result by ``d`` (``quantization_scales.d``, default 1) and
  splits it into blocks of 16 values.
- Each block is stored as FP4 values, at most 6 in magnitude, with an E4M3 scale of
  about ``d / 6`` times the block's largest magnitude before normalization. The scales
  are returned in ``aux["d_out_scale"]``.
- To read the result back, multiply the FP4 values by their block scales and
  divide by ``d``. Keep ``d`` with the stored result.

The ideal block scale, before rounding to E4M3, keeps full precision in E4M3's normal
range, ``2**-6`` to 448. So a block fits when its largest magnitude before normalization
is between about ``0.09 / d`` and ``2688 / d``. Larger blocks would need scales above
448. Smaller blocks get subnormal scales, which have less precision. Choosing ``d``
shifts this range to match the data.

The layer in this example produces outputs of up to several thousand, more than the
2688 that ``d = 1`` allows. The example:

1. Measures the calibration maximum: the largest output magnitude on a few calibration
   batches.
2. Chooses ``d`` so that the next batch's largest output magnitude can be up to twice
   the calibration maximum before its block scales exceed 448.
3. Uses ``d`` to store the next batch in NVFP4, checks the returned block scales for
   overflow, decodes the result, and measures its error against an FP32 result.

NVFP4 requires cuBLAS 12.8+, torch >= 2.9, and compute capability >= 10.0.
"""

import torch

import nvmath
from nvmath.linalg.advanced.helpers.matmul import BlockScalingFormat, expand_block_scale, quantize_to_fp4, unpack_fp4

device = "cuda"
generator = torch.Generator(device="cpu").manual_seed(7)
batch_size, in_features, out_features = 128, 256, 128

# A synthetic linear layer y = x @ W.T. Both operands hold FP4 values with uniform
# block scales. An input block scale of 64 puts the largest outputs in the thousands.
weight_values = torch.randn((out_features, in_features), dtype=torch.float32, generator=generator).to(device)
# Pack W along in_features, so that weights.T is packed along K in the column-major
# layout that matmul requires for b.
weights = quantize_to_fp4(weight_values, axis=-1)
operand_scales = {
    "a": torch.full((batch_size * (in_features // 16),), 64.0, device=device).to(torch.float8_e4m3fn),
    "b": torch.ones(out_features * (in_features // 16), device=device).to(torch.float8_e4m3fn),
}


def input_batch():
    values = torch.randn((batch_size, in_features), dtype=torch.float32, generator=generator).to(device)
    return quantize_to_fp4(values, axis=-1)


def fp32_output(inputs):
    return nvmath.linalg.advanced.matmul(
        inputs,
        weights.T,
        quantization_scales=operand_scales,
        options={"block_scaling": True, "result_type": nvmath.CudaDataType.CUDA_R_32F},
    )


def decode(packed, block_scales, d):
    values = unpack_fp4(packed, axis=-1)
    scales = expand_block_scale(block_scales, packed, BlockScalingFormat.NVFP4, output_dtype=torch.float32)
    return values * scales / d


# Calibrate with FP32 results: the output before normalization and FP4 rounding.
max_output_magnitude = 0.0
for _ in range(4):
    calibration_output = fp32_output(input_batch())
    max_output_magnitude = max(max_output_magnitude, calibration_output.abs().max().item())

# The largest FP4 value is 6 and the largest E4M3 scale is 448.
max_normalized_magnitude = 6.0 * 448.0
print(f"Largest calibration output magnitude: {max_output_magnitude:.0f}.")
print(f"With d = 1, the largest block would need a scale of {max_output_magnitude / 6:.0f}, above the E4M3 limit of 448.")

# Map the calibration maximum to half the largest normalized magnitude, so the next
# batch's largest output magnitude can be up to twice the calibration maximum before
# its block scales exceed 448. In this example, every block scale stays in E4M3's
# normal range, so the headroom halves each scale exactly and costs no accuracy.
headroom = 2.0
d = max_normalized_magnitude / (headroom * max_output_magnitude)
print(f"Global output normalization: d = {d:.4f}.")

inputs = input_batch()
packed, aux = nvmath.linalg.advanced.matmul(
    inputs,
    weights.T,
    quantization_scales={**operand_scales, "d": d},
    options={"block_scaling": True, "result_type": nvmath.CudaDataType.CUDA_R_4F_E2M1},
)
block_scales = aux["d_out_scale"]

# Check the block scales before using the result. Overflowing blocks get a scale of
# 448 (saturated) or NaN, depending on the cuBLAS version and backend. A valid scale
# can also round to 448, but only near the limit, far beyond the headroom, so treat 448
# as out of range too.
scale_values = block_scales.float()
print(f"Largest block scale: {scale_values.max().item():.0f} (E4M3 limit: 448).")
if scale_values.isnan().any() or (scale_values >= 448).any():
    raise RuntimeError(
        "Some block scales are NaN or at the E4M3 limit of 448, so the batch exceeds the range "
        "that d allows. Recalibrate d or increase the headroom."
    )

# Store the FP4 values, the block scales, and d together: decoding needs all three.
reconstructed = decode(packed, block_scales, d)
assert torch.isfinite(reconstructed).all()

# For illustration, compare with an FP32 result for the same batch to measure the error.
reference = fp32_output(inputs)
relative_error = torch.linalg.vector_norm(reconstructed - reference) / torch.linalg.vector_norm(reference)
print(f"Relative error of the decoded result: {relative_error.item():.2%}.")
