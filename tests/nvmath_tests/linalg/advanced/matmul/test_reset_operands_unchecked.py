# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for reset_operands_unchecked method.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

try:
    import torch
except ImportError:
    torch = None

try:
    import cupy as cp
except ImportError:
    cp = None

from nvmath.bindings import cublasLt as cublaslt
from nvmath.internal.typemaps import NAME_TO_DATA_TYPE
from nvmath.linalg.advanced import Matmul, MatmulEpilog

from ...utils import assert_tensors_equal, compare_tensors, sample_matrix, skip_if_fp8_gelu_aux_unsupported
from .fp8_utils import assert_fp8_equal, choose_scales, fp8_matmul_reference, generate_inputs


# Determine available frameworks for parametrization
def _get_available_frameworks():
    """Returns list of available frameworks for test parametrization.

    Tests parametrized with AVAILABLE_FRAMEWORKS will only run for installed
    frameworks. If neither torch nor cupy are available, the list will be empty
    and tests will not be collected.
    """
    frameworks = []
    if torch is not None:
        frameworks.append("torch")
    if cp is not None:
        frameworks.append("numpy/cupy")
    return frameworks


AVAILABLE_FRAMEWORKS = _get_available_frameworks()


# Check FP8 support (same checks as in test_fp8.py)
def _check_fp8_support():
    if torch is None:
        return False, "Torch is not available"
    try:
        cc = torch.cuda.get_device_properties(0)
        if (cc.major, cc.minor) < (8, 9):
            msg = f"Detected compute capability {cc.major}.{cc.minor} < 8.9"
            msg += "but CC>=8.9 is required for FP8 tests"
            return False, msg

    except Exception as e:
        return False, f"Could not get CUDA device properties: {e}"

    if cublaslt.get_version() < 120800:
        return False, f"cuBLASLt version {cublaslt.get_version()} < 120800"

    return True, "FP8 supported"


FP8_SUPPORTED, FP8_SKIP_REASON = _check_fp8_support()
skip_fp8_tests = pytest.mark.skipif(not FP8_SUPPORTED, reason=FP8_SKIP_REASON)


class TestResetOperandsUncheckedBasic:
    """Test resetting basic operands (a, b, c, alpha, beta)."""

    @pytest.mark.parametrize("framework", AVAILABLE_FRAMEWORKS)
    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    def test_reset_ab_operands(self, framework, use_cuda, m, n, k):
        """Test resetting A and B operands."""

        dtype_str = "float32"

        # Create initial operands
        a1 = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b1 = sample_matrix(framework, dtype_str, (k, n), use_cuda)

        # Create new operands
        a2 = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b2 = sample_matrix(framework, dtype_str, (k, n), use_cuda)

        # Test with reset_operands
        with Matmul(a1, b1) as mm:
            mm.plan()
            mm.reset_operands(a=a2, b=b2)
            result1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a1, b1) as mm:
            mm.plan()
            mm.reset_operands_unchecked(a=a2, b=b2)
            result2 = mm.execute()

        # no need to block here because inside the assertion,
        # tensors are moved to the CPU and compared there
        assert_tensors_equal(result1, result2)

    @pytest.mark.parametrize("framework", AVAILABLE_FRAMEWORKS)
    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    def test_reset_abc_operands(self, framework, use_cuda, m, n, k):
        """Test resetting A, B, and C operands."""

        dtype_str = "float32"
        # Create initial operands
        a1 = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b1 = sample_matrix(framework, dtype_str, (k, n), use_cuda)
        c1 = sample_matrix(framework, dtype_str, (m, n), use_cuda)

        # Create new operands
        a2 = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b2 = sample_matrix(framework, dtype_str, (k, n), use_cuda)
        c2 = sample_matrix(framework, dtype_str, (m, n), use_cuda)

        # Test with reset_operands
        with Matmul(a1, b1, c1, beta=1.0) as mm:
            mm.plan()
            mm.reset_operands(a=a2, b=b2, c=c2)
            result1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a1, b1, c1, beta=1.0) as mm:
            mm.plan()
            mm.reset_operands_unchecked(a=a2, b=b2, c=c2)
            result2 = mm.execute()

        # no need to block here because inside the assertion,
        # tensors are moved to the CPU and compared there
        assert_tensors_equal(result1, result2)

    @pytest.mark.parametrize("framework", AVAILABLE_FRAMEWORKS)
    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    @pytest.mark.parametrize("with_c", (True, False), ids=("with-c", "without-c"))
    def test_reset_alpha_beta(self, framework, use_cuda, m, n, k, with_c):
        """Test resetting alpha and beta with and without operand C."""
        dtype_str = "float32"
        # Create operands
        a = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b = sample_matrix(framework, dtype_str, (k, n), use_cuda)
        c = sample_matrix(framework, dtype_str, (m, n), use_cuda) if with_c else None

        alpha1, beta1 = 1.0, 0.5 if with_c else None
        alpha2, beta2 = 2.0, 0.25

        # Test with reset_operands
        with Matmul(a, b, c, alpha=alpha1, beta=beta1) as mm:
            mm.plan()
            mm.reset_operands(alpha=alpha2, beta=beta2)
            result1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a, b, c, alpha=alpha1, beta=beta1) as mm:
            mm.plan()
            mm.reset_operands_unchecked(alpha=alpha2, beta=beta2)
            result2 = mm.execute()

        # no need to block here because inside the assertion,
        # tensors are moved to the CPU and compared there
        assert_tensors_equal(result1, result2)

    @pytest.mark.parametrize("framework", AVAILABLE_FRAMEWORKS)
    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    def test_reset_abc_operands_inplace(self, framework, use_cuda, m, n, k):
        """Test resetting A, B, and C operands with inplace=True.

        When use_cuda=False, this test verifies that cpu_c_ref is correctly
        updated during reset_operands_unchecked, ensuring the result is copied
        back to the correct CPU tensor after reset.

        When use_cuda=True, this test verifies basic inplace identity behavior
        (result tensor is the same object as the c operand).
        """
        dtype_str = "float32"

        # Create initial operands
        a1 = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b1 = sample_matrix(framework, dtype_str, (k, n), use_cuda)
        c1 = sample_matrix(framework, dtype_str, (m, n), use_cuda)

        # Create new operands
        a2 = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b2 = sample_matrix(framework, dtype_str, (k, n), use_cuda)
        c2 = sample_matrix(framework, dtype_str, (m, n), use_cuda)

        # Test with reset_operands
        with Matmul(a1, b1, c1, beta=1.0, options={"inplace": True}) as mm:
            mm.plan()
            result1_initial = mm.execute()
            # Verify inplace behavior: result should be c1
            assert result1_initial is c1, "Initial result should be c1 for inplace=True"

            mm.reset_operands(a=a2, b=b2, c=c2)
            result1 = mm.execute()
            # After reset, result should now be c2
            assert result1 is c2, "Result after reset should be c2 for inplace=True"

        # Test with reset_operands_unchecked
        with Matmul(a1, b1, c1, beta=1.0, options={"inplace": True}) as mm:
            mm.plan()
            result2_initial = mm.execute()
            # Verify inplace behavior: result should be c1
            assert result2_initial is c1, "Initial result should be c1 for inplace=True"

            mm.reset_operands_unchecked(a=a2, b=b2, c=c2)
            result2 = mm.execute()
            # After reset, result should now be c2
            assert result2 is c2, "Result after reset should be c2 for inplace=True"

        # we cannot use assert_tensors_equal because result1 and result2 are the same object
        # and that function has a check for that. Also no need to block here because
        # inside the assertion, tensors are moved to the CPU and compared there.
        assert compare_tensors(result1, result2)


class TestResetOperandsUncheckedEpilogBias:
    """Test resetting epilog inputs: bias."""

    @pytest.mark.parametrize("framework", AVAILABLE_FRAMEWORKS)
    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    def test_reset_bias_epilog_input(self, framework, use_cuda, m, n, k):
        """Test resetting bias epilog input."""
        dtype_str = "float32"
        # Create operands
        a = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b = sample_matrix(framework, dtype_str, (k, n), use_cuda)

        # Create bias vectors
        bias1 = sample_matrix(framework, dtype_str, (m, 1), use_cuda)
        bias2 = sample_matrix(framework, dtype_str, (m, 1), use_cuda)

        # Test with reset_operands
        with Matmul(a, b) as mm:
            mm.plan(epilog=MatmulEpilog.BIAS, epilog_inputs={"bias": bias1})
            mm.reset_operands(epilog_inputs={"bias": bias2})
            result1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a, b) as mm:
            mm.plan(epilog=MatmulEpilog.BIAS, epilog_inputs={"bias": bias1})
            mm.reset_operands_unchecked(epilog_inputs={"bias": bias2})
            result2 = mm.execute()

        # no need to block here because inside the assertion,
        # tensors are moved to the CPU and compared there
        assert_tensors_equal(result1, result2)

    @pytest.mark.parametrize("framework", AVAILABLE_FRAMEWORKS)
    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    def test_reset_operands_and_bias(self, framework, use_cuda, m, n, k):
        """Test resetting both operands and bias simultaneously."""
        dtype_str = "float32"
        # Create initial operands
        a1 = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b1 = sample_matrix(framework, dtype_str, (k, n), use_cuda)
        bias1 = sample_matrix(framework, dtype_str, (m, 1), use_cuda)

        # Create new operands
        a2 = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b2 = sample_matrix(framework, dtype_str, (k, n), use_cuda)
        bias2 = sample_matrix(framework, dtype_str, (m, 1), use_cuda)

        # Test with reset_operands
        with Matmul(a1, b1) as mm:
            mm.plan(epilog=MatmulEpilog.BIAS, epilog_inputs={"bias": bias1})
            mm.reset_operands(a=a2, b=b2, epilog_inputs={"bias": bias2})
            result1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a1, b1) as mm:
            mm.plan(epilog=MatmulEpilog.BIAS, epilog_inputs={"bias": bias1})
            mm.reset_operands_unchecked(a=a2, b=b2, epilog_inputs={"bias": bias2})
            result2 = mm.execute()

        # no need to block here because inside the assertion,
        # tensors are moved to the CPU and compared there
        assert_tensors_equal(result1, result2)


class TestResetOperandsUncheckedEpilogRelAndGeluAux:
    """Test resetting epilog inputs: relu_aux and gelu_aux."""

    @pytest.mark.parametrize("framework", AVAILABLE_FRAMEWORKS)
    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    @pytest.mark.parametrize(
        "forward_epilog, backward_epilog, epilog_name",
        [(MatmulEpilog.GELU_AUX, MatmulEpilog.DGELU, "gelu_aux"), (MatmulEpilog.RELU_AUX, MatmulEpilog.DRELU, "relu_aux")],
    )
    def test_reset_gelu_aux_epilog_input(self, framework, use_cuda, m, n, k, forward_epilog, backward_epilog, epilog_name):
        """Test resetting epilog input for DGELU or DRELU."""
        dtype_str = "float32"
        # Create operands
        a = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b = sample_matrix(framework, dtype_str, (k, n), use_cuda)

        # Generate aux from forward pass
        with Matmul(a, b) as mm_forward:
            mm_forward.plan(epilog=forward_epilog)
            _, aux = mm_forward.execute()
            aux1 = aux[epilog_name]

        # Generate another aux
        a_new = sample_matrix(framework, dtype_str, (m, k), use_cuda)
        b_new = sample_matrix(framework, dtype_str, (k, n), use_cuda)
        with Matmul(a_new, b_new) as mm_forward:
            mm_forward.plan(epilog=forward_epilog)
            _, aux = mm_forward.execute()
            aux2 = aux[epilog_name]

        # Test with reset_operands for backward pass
        with Matmul(a, b) as mm:
            mm.plan(epilog=backward_epilog, epilog_inputs={epilog_name: aux1})
            mm.reset_operands(epilog_inputs={epilog_name: aux2})
            result1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a, b) as mm:
            mm.plan(epilog=backward_epilog, epilog_inputs={epilog_name: aux1})
            mm.reset_operands_unchecked(epilog_inputs={epilog_name: aux2})
            result2 = mm.execute()

        # no need to block here because inside the assertion,
        # tensors are moved to the CPU and compared there
        assert_tensors_equal(result1, result2)


class TestResetOperandsUncheckedCombined:
    """Test resetting multiple types of operands simultaneously."""

    @pytest.mark.parametrize("framework", AVAILABLE_FRAMEWORKS)
    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    def test_reset_everything(self, framework, use_cuda, m, n, k):
        """Test resetting operands, alpha, and epilog inputs together."""
        # Create initial state (without C operand to avoid BIAS epilog conflict)
        a1 = sample_matrix(framework, "float32", (m, k), use_cuda)
        b1 = sample_matrix(framework, "float32", (k, n), use_cuda)
        bias1 = sample_matrix(framework, "float32", (m, 1), use_cuda)
        alpha1 = 1.0

        # Create new state
        a2 = sample_matrix(framework, "float32", (m, k), use_cuda)
        b2 = sample_matrix(framework, "float32", (k, n), use_cuda)
        bias2 = sample_matrix(framework, "float32", (m, 1), use_cuda)
        alpha2 = 2.0

        # Test with reset_operands
        with Matmul(a1, b1, alpha=alpha1) as mm:
            mm.plan(epilog=MatmulEpilog.BIAS, epilog_inputs={"bias": bias1})
            mm.reset_operands(a=a2, b=b2, alpha=alpha2, epilog_inputs={"bias": bias2})
            result1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a1, b1, alpha=alpha1) as mm:
            mm.plan(epilog=MatmulEpilog.BIAS, epilog_inputs={"bias": bias1})
            mm.reset_operands_unchecked(a=a2, b=b2, alpha=alpha2, epilog_inputs={"bias": bias2})
            result2 = mm.execute()

        # no need to block here because inside the assertion,
        # tensors are moved to the CPU and compared there
        assert_tensors_equal(result1, result2)


@skip_fp8_tests
class TestResetOperandsUncheckedQuantization:
    """Test resetting quantization scales for FP8 operations."""

    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    def test_reset_scalar_quantization_scales(self, use_cuda, m, n, k):
        """Test resetting scalar quantization scales for FP8."""
        # Use same setup as test_fp8.py
        atype, btype, ctype, dtype = "float8_e4m3fn", "float8_e4m3fn", "float16", None
        a, b, c, alpha, beta = generate_inputs(m, n, k, atype, btype, ctype, use_cuda=use_cuda)

        # Initial scales
        scales1 = choose_scales(a, b, c, atype, btype, ctype, dtype, alpha=alpha, beta=beta)

        # New scales
        new_a, new_b, new_c, new_alpha, new_beta = generate_inputs(m, n, k, atype, btype, ctype, use_cuda=use_cuda)
        scales2 = choose_scales(new_a, new_b, new_c, atype, btype, ctype, dtype, alpha=new_alpha, beta=new_beta)

        options = {"result_type": NAME_TO_DATA_TYPE[dtype] if dtype else None}

        # Test with reset_operands (reset 'a' along with scales, like test_fp8.py)
        with Matmul(a, b, c, alpha=alpha, beta=beta, quantization_scales=scales1, options=options) as mm:
            mm.plan()
            mm.reset_operands(a=new_a, quantization_scales=scales2)
            result1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a, b, c, alpha=alpha, beta=beta, quantization_scales=scales1, options=options) as mm:
            mm.plan()
            mm.reset_operands_unchecked(a=new_a, quantization_scales=scales2)
            result2 = mm.execute()

        # Use FP8-aware comparison
        assert_fp8_equal(result1, result2)

    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("reset_kind", ("checked", "unchecked"))
    def test_reset_quantization_scales_before_plan(self, use_cuda, reset_kind):
        """Test resetting quantization scales before the first plan()."""
        m, n, k = 16, 32, 16
        atype, btype, ctype, dtype = "float8_e4m3fn", "float8_e4m3fn", "float16", None
        a, b, c, alpha, beta = generate_inputs(m, n, k, atype, btype, ctype, use_cuda=use_cuda)
        scales1 = choose_scales(a, b, c, atype, btype, ctype, dtype, alpha=alpha, beta=beta)
        scales2 = {**scales1, "a": scales1["a"] * 2}
        options = {"result_type": NAME_TO_DATA_TYPE[dtype] if dtype else None}

        with Matmul(a, b, c, alpha=alpha, beta=beta, quantization_scales=scales2, options=options) as mm:
            mm.plan()
            expected = mm.execute()

        with Matmul(a, b, c, alpha=alpha, beta=beta, quantization_scales=scales1, options=options) as mm:
            reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
            reset(quantization_scales=scales2)
            mm.plan()
            result = mm.execute()

        assert_fp8_equal(result, expected)

    @pytest.mark.parametrize("device", ("cuda", "cpu"))
    @pytest.mark.parametrize("reset_kind", ("checked", "unchecked"))
    def test_reset_partial_quantization_scales(self, device, reset_kind):
        """A partial scalar reset reuses the scale buffers and
        preserves the omitted scale."""
        a = torch.ones((16, 16), device=device).to(torch.float8_e4m3fn)
        scales = {"a": 1.0, "b": 2.0}
        options = {"result_type": NAME_TO_DATA_TYPE["float16"]}

        with Matmul(a, a.T, quantization_scales=scales, options=options) as mm:
            mm.plan()
            a_buffer = mm.quantization_scales_device["a"].tensor
            b_buffer = mm.quantization_scales_device["b"].tensor

            reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
            reset(quantization_scales={"a": 3.0})

            assert mm.quantization_scales_device["a"].tensor is a_buffer
            assert mm.quantization_scales_device["b"].tensor is b_buffer
            result = mm.execute()
            torch.testing.assert_close(result, torch.full_like(result, 16 * 3.0 * 2.0), rtol=0, atol=0)

    @pytest.mark.parametrize("reset_kind", ("checked", "unchecked"))
    def test_free_scalar_scales_waits_once_on_shared_stream(self, reset_kind):
        allocation_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.Stream()
        with torch.cuda.stream(allocation_stream):
            a = torch.ones((16, 16), device="cuda").to(torch.float8_e4m3fn)
            replacement_scale = torch.tensor(3.0, device="cuda", dtype=torch.float32)

        scales = {"a": 1.0, "b": 2.0}
        options = {"result_type": NAME_TO_DATA_TYPE["float16"]}
        waits = []
        with Matmul(a, a.T, quantization_scales=scales, options=options) as mm:
            mm.plan(stream=allocation_stream)
            compute_stream.wait_stream(allocation_stream)
            mm.execute(stream=compute_stream, release_workspace=True)
            compute_event = mm.last_compute_event
            assert compute_event is not None

            # Keep the buffers alive so a missing wait can be reported
            # without racing compute.
            old_buffers = {name: mm.quantization_scales_device[name].tensor for name in scales}
            real_wait = mm._scalar_scale_buffers["a"][1].obj.wait

            def record_wait(event):
                retained = all(mm._scalar_scale_buffers[name][0].tensor is buffer for name, buffer in old_buffers.items())
                waits.append((event, retained))
                real_wait(event)

            for name in scales:
                holder, stream = mm._scalar_scale_buffers[name]
                assert stream.ptr == allocation_stream.cuda_stream
                mm._scalar_scale_buffers[name] = (holder, replace(stream, obj=SimpleNamespace(wait=record_wait)))

            reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
            reset(quantization_scales={"a": replacement_scale}, stream=compute_stream)
            assert mm.quantization_scales_device["a"].tensor is replacement_scale
            mm.release_operands()
            assert not waits

        compute_stream.synchronize()
        assert waits == [(compute_event, True)]

    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    @pytest.mark.parametrize("release_before_reset", (False, True), ids=("live", "released"))
    @pytest.mark.parametrize(
        "initial_shape,reset_shape",
        (
            pytest.param((), (), id="tensor0d-to-tensor0d"),
            pytest.param((1,), (1,), id="tensor1d-to-tensor1d"),
            pytest.param(None, (), id="scalar-to-tensor0d"),
            pytest.param((1,), None, id="tensor1d-to-scalar"),
        ),
    )
    def test_reset_tensor_quantization_scales(self, use_cuda, m, n, k, initial_shape, reset_shape, release_before_reset):
        """Test resetting single-element tensor quantization scales for FP8.

        According to the documentation, scales can be provided as:
        - Scalars (int or float)
        - Single-element tensors of shape () or (1,)

        This test verifies the single-element tensor format works correctly.
        """

        # Use same setup as test_fp8.py
        atype, btype, ctype, dtype = "float8_e4m3fn", "float8_e4m3fn", "float16", None
        a, b, c, alpha, beta = generate_inputs(m, n, k, atype, btype, ctype, use_cuda=use_cuda)

        scalar_scales1 = choose_scales(a, b, c, atype, btype, ctype, dtype, alpha=alpha, beta=beta)
        new_a, new_b, new_c, new_alpha, new_beta = generate_inputs(m, n, k, atype, btype, ctype, use_cuda=use_cuda)
        scalar_scales2 = choose_scales(new_a, new_b, new_c, atype, btype, ctype, dtype, alpha=new_alpha, beta=new_beta)

        def scales_for_shape(scales, shape):
            if shape is None:
                return scales
            return {
                name: torch.tensor(value, dtype=torch.float32, device=a.device).reshape(shape) if value is not None else None
                for name, value in scales.items()
            }

        scales1 = scales_for_shape(scalar_scales1, initial_shape)
        scales2 = scales_for_shape(scalar_scales2, reset_shape)
        original_tensors = {name: scale.clone() for name, scale in scales1.items() if isinstance(scale, torch.Tensor)}
        options = {"result_type": NAME_TO_DATA_TYPE[dtype] if dtype else None}
        reset_kwargs = {"a": new_a, "quantization_scales": scales2}
        if release_before_reset:
            reset_kwargs.update(b=b, c=c)

        reference = fp8_matmul_reference(
            new_a, b, c, alpha=alpha, beta=beta, quantization_scales=scalar_scales2, options=options
        )
        for reset_kind in ("checked", "unchecked"):
            with Matmul(a, b, c, alpha=alpha, beta=beta, quantization_scales=scales1, options=options) as mm:
                mm.plan()
                if release_before_reset:
                    mm.release_operands()
                reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
                reset(**reset_kwargs)
                result = mm.execute()
            assert_fp8_equal(result, reference)
            for name, original in original_tensors.items():
                torch.testing.assert_close(scales1[name], original, rtol=0, atol=0)

    @pytest.mark.parametrize("reset_kind", ("checked", "unchecked"))
    @pytest.mark.parametrize("initial_shape,reset_shape", (((), (1,)), ((1,), ())), ids=("0d-to-1d", "1d-to-0d"))
    def test_reset_cpu_quantization_scale_shape(self, reset_kind, initial_shape, reset_shape):
        """Reuse a CPU scale's GPU mirror when switching single-element tensor shapes."""
        a = torch.ones((16, 16), device="cpu").to(torch.float8_e4m3fn)
        scales = {"a": torch.full(initial_shape, 1.0, dtype=torch.float32, device="cpu"), "b": 2.0}
        new_scale = torch.full(reset_shape, 3.0, dtype=torch.float32, device="cpu")
        options = {"result_type": NAME_TO_DATA_TYPE["float16"]}

        with Matmul(a, a.T, quantization_scales=scales, options=options) as mm:
            mm.plan()
            original_mirror = mm.quantization_scales_device["a"].tensor

            reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
            reset(quantization_scales={"a": new_scale})

            assert mm.quantization_scales_device["a"].data_ptr == original_mirror.data_ptr()
            result = mm.execute()

        torch.testing.assert_close(result, torch.full_like(result, 16 * 3.0 * 2.0), rtol=0, atol=0)


@skip_fp8_tests
class TestResetOperandsUncheckedEpilogAuxQuantizationScale:
    """Test resetting epilog inputs: aux_quantization_scale."""

    @pytest.fixture(autouse=True)
    def _skip_if_fp8_gelu_aux_unsupported(self):
        skip_if_fp8_gelu_aux_unsupported()

    @pytest.mark.parametrize("use_cuda", [True, False])
    @pytest.mark.parametrize("m,n,k", [(16, 32, 16)])
    def test_reset_aux_quantization_scale_scalar(self, use_cuda, m, n, k):
        """Test resetting aux_quantization_scale for FP8 with aux output."""
        # Use same setup as test_fp8_epilogs.py test_epilog_aux_scale_reset
        atype, btype, ctype, dtype = "float8_e4m3fn", "float8_e4m3fn", None, None
        epilog_aux_type = "float8_e4m3fn"
        epilog_chosen = MatmulEpilog.GELU_AUX

        a, b, c, alpha, beta = generate_inputs(m, n, k, atype, btype, ctype, use_cuda=use_cuda)

        scales = choose_scales(a, b, c, atype, btype, ctype, dtype, alpha=alpha, beta=beta)
        options = {"result_type": NAME_TO_DATA_TYPE[dtype] if dtype else None}
        preferences = {
            "epilog": {
                "aux_type": NAME_TO_DATA_TYPE[epilog_aux_type],
            }
        }

        plan_inputs = {"aux_quantization_scale": 10}
        reset_inputs = {"aux_quantization_scale": 0.5}

        # Test with reset_operands
        with Matmul(a, b, c, alpha=alpha, beta=beta, quantization_scales=scales, options=options) as mm:
            mm.plan(epilog=epilog_chosen, epilog_inputs=plan_inputs, preferences=preferences)
            mm.reset_operands(epilog_inputs=reset_inputs)
            result1, aux1 = mm.execute()

        # Test with reset_operands_unchecked
        with Matmul(a, b, c, alpha=alpha, beta=beta, quantization_scales=scales, options=options) as mm:
            mm.plan(epilog=epilog_chosen, epilog_inputs=plan_inputs, preferences=preferences)
            mm.reset_operands_unchecked(epilog_inputs=reset_inputs)
            result2, aux2 = mm.execute()

        # Compare results - they should match if both methods correctly update the scale
        assert_fp8_equal(result1, result2)
        assert_fp8_equal(aux1["gelu_aux"], aux2["gelu_aux"])

    @pytest.mark.parametrize("device", ("cuda", "cpu"))
    @pytest.mark.parametrize("reset_kind", ("checked", "unchecked"))
    @pytest.mark.parametrize(
        "initial_shape,reset_shape",
        (
            pytest.param((), (), id="tensor0d-to-tensor0d"),
            pytest.param((1,), (1,), id="tensor1d-to-tensor1d"),
            pytest.param(None, (), id="scalar-to-tensor0d"),
            pytest.param((1,), None, id="tensor1d-to-scalar"),
        ),
    )
    def test_reset_aux_quantization_scale_tensor(self, device, reset_kind, initial_shape, reset_shape):
        """Reset an FP8 auxiliary scale between Python scalars and
        single-element tensors."""
        a = torch.ones((16, 16), device=device).to(torch.float8_e4m3fn)
        scales = {"a": 1.0, "b": 1.0, "d": 1.0}
        preferences = {"epilog": {"aux_type": NAME_TO_DATA_TYPE["float8_e4m3fn"]}}

        initial_scale = 1.0
        if initial_shape is not None:
            initial_scale = torch.full(initial_shape, initial_scale, dtype=torch.float32, device=device)
        new_scale = 0.5
        if reset_shape is not None:
            new_scale = torch.full(reset_shape, new_scale, dtype=torch.float32, device=device)

        with Matmul(a, a.T, quantization_scales=scales) as mm:
            mm.plan(
                epilog=MatmulEpilog.GELU_AUX,
                epilog_inputs={"aux_quantization_scale": initial_scale},
                preferences=preferences,
            )
            reset = mm.reset_operands if reset_kind == "checked" else mm.reset_operands_unchecked
            reset(epilog_inputs={"aux_quantization_scale": new_scale})
            result, aux = mm.execute()

        result = result.float()
        torch.testing.assert_close(result, torch.full_like(result, 16.0), rtol=0, atol=0)
        gelu_aux = aux["gelu_aux"].float()
        torch.testing.assert_close(gelu_aux, torch.full_like(gelu_aux, 16.0 * 0.5), rtol=0, atol=0)
        if initial_shape is not None:
            torch.testing.assert_close(initial_scale, torch.ones_like(initial_scale), rtol=0, atol=0)
