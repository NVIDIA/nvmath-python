# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from .fp4_utils import NVFP4_SKIP_REASON, NVFP4_SUPPORTED

if not NVFP4_SUPPORTED:
    pytest.skip(NVFP4_SKIP_REASON, allow_module_level=True)

import torch

from nvmath.internal.typemaps import NAME_TO_DATA_TYPE
from nvmath.linalg.advanced import Matmul, matmul
from nvmath.linalg.advanced.helpers.matmul import create_mxfp8_scale, unpack_fp4

from .fp4_utils import create_fp4_matrix_a_cyclic, create_fp4_matrix_b_cyclic, create_uniform_fp4_scales


def _operands(device):
    a = create_fp4_matrix_a_cyclic(128, 64, device=device)
    b = create_fp4_matrix_b_cyclic(64, 128, device=device)
    a.view(torch.uint8).fill_(0x22)
    b.view(torch.uint8).fill_(0x22)
    scales = {
        "a": create_uniform_fp4_scales(a, 1.0, device=device),
        "b": create_uniform_fp4_scales(b, 1.0, device=device),
    }
    return a, b, scales


def _d_scale(value, form, device):
    if form == "scalar":
        return value
    shape = () if form == "tensor0d" else (1,)
    return torch.full(shape, value, dtype=torch.float32, device=device)


def _check(result, expected_block_scale, normalization, expected_result):
    d, aux = result
    block_scales = aux["d_out_scale"].float()
    assert torch.isfinite(block_scales).all()
    torch.testing.assert_close(block_scales, torch.full_like(block_scales, expected_block_scale), rtol=0, atol=0)
    values = unpack_fp4(d, axis=-1)
    reconstructed = values * block_scales[0] / normalization
    torch.testing.assert_close(reconstructed, torch.full_like(reconstructed, expected_result), rtol=0, atol=0)


@pytest.mark.parametrize("use_cuda", (True, False))
@pytest.mark.parametrize("form", ("scalar", "tensor0d", "tensor1d"))
@pytest.mark.parametrize("normalization", (0.25, 0.5, 1.0))
def test_nvfp4_d_scale(use_cuda, form, normalization):
    device = "cuda" if use_cuda else "cpu"
    a, b, scales = _operands(device)
    scales["d"] = _d_scale(normalization, form, device)
    # Normalization keeps the encoded scale at 256, including outputs above 2688.
    alpha = 24 / normalization
    result = matmul(a, b, alpha=alpha, quantization_scales=scales, options={"block_scaling": True})
    _check(result, 256, normalization, 64 * alpha)


@pytest.mark.parametrize("use_cuda", (True, False))
@pytest.mark.parametrize("form", ("scalar", "tensor0d", "tensor1d"))
@pytest.mark.parametrize("reset_kind", ("checked", "unchecked"))
@pytest.mark.parametrize("release_before_reset", (True, False))
def test_nvfp4_d_scale_reset(use_cuda, form, reset_kind, release_before_reset):
    device = "cuda" if use_cuda else "cpu"
    a, b, scales = _operands(device)
    scales["d"] = _d_scale(0.5, form, device)
    with Matmul(a, b, alpha=48, quantization_scales=scales, options={"block_scaling": True}) as mm:
        mm.plan()
        _check(mm.execute(), 256, 0.5, 3072)
        if release_before_reset:
            mm.release_operands()
        new_scales = {"d": _d_scale(0.25, form, device)}
        if release_before_reset:
            new_scales.update(a=scales["a"], b=scales["b"])
        reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
        reset(a=a if release_before_reset else None, b=b if release_before_reset else None, quantization_scales=new_scales)
        _check(mm.execute(), 128, 0.25, 3072)


@pytest.mark.parametrize("device", ("cuda", "cpu"))
@pytest.mark.parametrize("form", ("scalar", "tensor0d", "tensor1d"))
@pytest.mark.parametrize("reset_kind", ("checked", "unchecked"))
def test_nvfp4_d_scale_reset_requires_initial_d(device, form, reset_kind):
    a, b, scales = _operands(device)
    new_a = torch.zeros_like(a.view(torch.uint8)).view(a.dtype)
    with Matmul(a, b, alpha=24, quantization_scales=scales, options={"block_scaling": True}) as mm:
        mm.plan()

        with pytest.raises(ValueError, match="To reset the global scale for D.*during construction"):
            mm.reset_operands(a=new_a, alpha=1, quantization_scales={"d": _d_scale(0.5, form, device)})
        _check(mm.execute(), 256, 1.0, 1536)

        reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
        reset(a=a)
        _check(mm.execute(), 256, 1.0, 1536)


@pytest.mark.parametrize("use_cuda", (True, False))
@pytest.mark.parametrize("shape,dtype,error", [((2,), "float32", "must be of shape"), ((), "float16", "must be float32")])
def test_nvfp4_d_scale_invalid_tensor(use_cuda, shape, dtype, error):
    device = "cuda" if use_cuda else "cpu"
    a, b, scales = _operands(device)
    scales["d"] = torch.ones(shape, dtype=getattr(torch, dtype), device=device)
    with pytest.raises(ValueError, match=error):
        Matmul(a, b, quantization_scales=scales, options={"block_scaling": True})


@pytest.mark.parametrize("result_type", ("float16", "float32"))
def test_nvfp4_d_scale_requires_fp4_output(result_type):
    a, b, scales = _operands("cuda")
    scales["d"] = 0.5
    with pytest.raises(ValueError, match="global D normalization is supported only for NVFP4 output"):
        Matmul(
            a,
            b,
            quantization_scales=scales,
            options={"block_scaling": True, "result_type": NAME_TO_DATA_TYPE[result_type]},
        )


def test_mxfp8_d_scale_rejected():
    a = torch.ones((128, 128), device="cuda").to(torch.float8_e4m3fn)
    b = a.T
    scales = {"a": create_mxfp8_scale(a, 0), "b": create_mxfp8_scale(b, 0), "d": 0.5}
    with pytest.raises(ValueError, match="global D normalization is supported only for NVFP4 output"):
        Matmul(a, b, quantization_scales=scales, options={"block_scaling": True})


@pytest.mark.parametrize("device", ("cuda", "cpu"))
@pytest.mark.parametrize("form", (None, "scalar", "tensor0d", "tensor1d"), ids=("default", "scalar", "tensor0d", "tensor1d"))
@pytest.mark.parametrize("reset_kind", ("checked", "unchecked"))
def test_nvfp4_d_scale_reset_after_release(device, form, reset_kind):
    a, b, scales = _operands(device)
    normalization = 1.0
    if form is not None:
        normalization = 0.5
        scales["d"] = _d_scale(normalization, form, device)

    with Matmul(a, b, alpha=24, quantization_scales=scales, options={"block_scaling": True}) as mm:
        mm.plan()
        mm.release_operands()

        if form is not None:
            scales_without_d = {"a": scales["a"], "b": scales["b"]}
            with pytest.raises(ValueError, match="Scale for D is not specified"):
                mm.reset_operands(a=a, b=b, quantization_scales=scales_without_d)
        else:
            with pytest.raises(ValueError, match="To reset the global scale for D.*during construction"):
                mm.reset_operands(a=a, b=b, alpha=1, quantization_scales={**scales, "d": 0.5})

        assert mm.alpha[0] == 24
        assert all(operand.tensor is None for operand in mm.operands)

        with pytest.raises(RuntimeError, match="operands have been released"):
            mm.execute()

        reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
        reset(a=a, b=b, quantization_scales=scales)
        _check(mm.execute(), 256 * normalization, normalization, 1536)
