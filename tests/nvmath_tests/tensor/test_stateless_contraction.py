# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import itertools
import logging

import numpy as np
import pytest
from cuda.core import system

try:
    import cupy as cp
except ImportError:
    cp = None
try:
    import torch
except ImportError:
    torch = None

from contextlib import nullcontext

from nvmath._internal._strides_helpers import compute_strides
from nvmath.bindings import cutensor
from nvmath.internal import tensor_wrapper
from nvmath.memory import _MEMORY_MANAGER
from nvmath.tensor import ExecutionCUDA, Operator, binary_contraction, tensor_qualifiers_dtype, ternary_contraction
from nvmath_tests.helpers import order_streams, use_stream

from .utils.axes_utils import is_complex
from .utils.base_testers import parse_operands, run_coefficients_test_impl, run_stateless_impl
from .utils.check_helpers import assert_all_close, get_contraction_tolerance
from .utils.common_axes import BlockingOption, ComputeType, DType, Framework, MemBackend
from .utils.data import (
    ContractionTestCase,
    binary_contraction_test_cases,
    contraction_test_cases,
    ternary_contraction_test_cases,
)
from .utils.input_fixtures import get_custom_stream, get_random_input_data
from .utils.support_matrix import compute_type_support, framework_backend_support, framework_type_support

num_devices = system.get_num_devices()


@pytest.mark.parametrize(
    (
        "test_case",
        "framework",
        "mem_backend",
        "dtype",
    ),
    [
        (
            test_case,
            framework,
            mem_backend,
            dtype,
        )
        for test_case in contraction_test_cases
        for framework in Framework.enabled()
        for mem_backend in framework_backend_support[framework]
        for dtype in framework_type_support[framework]
    ],
)
class TestStatelessContraction:
    @pytest.mark.parametrize("alpha", [False, 0, 0.3, 0.2 + 0.3j])
    @pytest.mark.parametrize("beta", [False, 0, 0.5, 0.4 + 0.5j])
    @pytest.mark.parametrize("use_offset", [False, True])
    def test_coefficients(self, seeder, alpha, beta, use_offset, test_case, framework, mem_backend, dtype):
        run_coefficients_test_impl(test_case, framework, mem_backend, dtype, "stateless", alpha, beta, use_offset)

    @pytest.mark.parametrize("offset_format", ["out", "new", False])
    def test_inplace_output(self, seeder, offset_format, test_case, framework, mem_backend, dtype):
        kwargs = {
            "alpha": 0.3,
            "beta": 0.5,
        }
        out = test_case.gen_random_output(framework, dtype, mem_backend)

        # Determine offset based on offset_format
        if offset_format == "out":
            # Offset is the same as output
            if test_case.num_inputs == 2:
                a, b, c, d, _ = parse_operands(test_case, framework, mem_backend, dtype, use_offset=False, c=out, out=out)
            else:  # num_inputs == 3
                a, b, c, d, _ = parse_operands(test_case, framework, mem_backend, dtype, use_offset=False, d=out, out=out)
        elif offset_format == "new":
            # Offset is a new tensor (different from output)
            offset = test_case.gen_random_output(framework, dtype, mem_backend)
            if test_case.num_inputs == 2:
                a, b, c, d, _ = parse_operands(test_case, framework, mem_backend, dtype, use_offset=False, c=offset, out=out)
            else:  # num_inputs == 3
                a, b, c, d, _ = parse_operands(test_case, framework, mem_backend, dtype, use_offset=False, d=offset, out=out)
        elif offset_format is False:
            # No offset
            a, b, c, d, _ = parse_operands(test_case, framework, mem_backend, dtype, use_offset=False, out=out)
            kwargs["beta"] = None
        else:
            raise ValueError(f"Invalid offset_format: {offset_format}")

        run_stateless_impl(test_case, framework, mem_backend, dtype, a, b, c=c, d=d, out=out, **kwargs)

    def test_qualifiers(self, seeder, test_case, framework, mem_backend, dtype):
        for ops in itertools.product([Operator.OP_IDENTITY, Operator.OP_CONJ], repeat=test_case.num_inputs + 1):
            qualifiers = np.asarray(ops, dtype=tensor_qualifiers_dtype)
            if (
                qualifiers[test_case.num_inputs] != Operator.OP_IDENTITY
                or not is_complex(dtype)
                and any(op == Operator.OP_CONJ for op in qualifiers[: test_case.num_inputs])
            ):
                context = pytest.raises(cutensor.cuTENSORError)
            else:
                context = nullcontext()

            a, b, c, d, out = parse_operands(test_case, framework, mem_backend, dtype, use_offset=False)
            run_stateless_impl(
                test_case, framework, mem_backend, dtype, a, b, c=c, d=d, out=out, context=context, qualifiers=qualifiers
            )

    def test_stream(self, seeder, test_case, framework, mem_backend, dtype):
        # for input operands generation
        s0 = get_custom_stream(framework, is_numpy_stream_oriented=True)
        # for execution on GPU (both reference and result)
        s1 = get_custom_stream(framework, is_numpy_stream_oriented=True)

        with use_stream(s0):
            a, b, c, d, out = parse_operands(test_case, framework, mem_backend, dtype, use_offset=True)

        order_streams(s0, s1)
        run_stateless_impl(test_case, framework, mem_backend, dtype, a, b, c=c, d=d, out=out, beta=0.6, stream=s1)

    @pytest.mark.parametrize("compute_type", ComputeType)
    def test_compute_type(self, seeder, compute_type, test_case, framework, mem_backend, dtype):
        if compute_type in compute_type_support[dtype]:
            context = nullcontext()
        else:
            context = pytest.raises(ValueError)
        compute_type = compute_type.value

        a, b, c, d, out = parse_operands(test_case, framework, mem_backend, dtype, use_offset=False)
        run_stateless_impl(
            test_case,
            framework,
            mem_backend,
            dtype,
            a,
            b,
            c=c,
            d=d,
            out=out,
            context=context,
            options={"compute_type": compute_type},
        )


@pytest.mark.parametrize(
    (
        "framework",
        "mem_backend",
    ),
    [
        (
            framework,
            mem_backend,
        )
        for framework in Framework.enabled()
        for mem_backend in framework_backend_support[framework]
    ],
)
class TestExecutionAndOptions:
    _test_dtype = DType.float64

    def _run_test(self, framework, mem_backend, *, execution=None, options=None):
        if isinstance(execution, ExecutionCUDA):
            device_id = execution.device_id
        else:
            device_id = execution.get("device_id", 0) if execution is not None else 0
        if framework == Framework.numpy:
            a = np.random.rand(4, 4, 4, 4)
            b = np.random.rand(4, 4, 6, 6)
        elif framework == Framework.cupy:
            with cp.cuda.Device(device_id):
                a = cp.random.rand(4, 4, 4, 4)
                b = cp.random.rand(4, 4, 6, 6)
        elif framework == Framework.torch:
            if mem_backend == MemBackend.cuda:
                a = torch.rand(4, 4, 4, 4, device=f"cuda:{device_id}")
                b = torch.rand(4, 4, 6, 6, device=f"cuda:{device_id}")
            else:
                a = torch.rand(4, 4, 4, 4, device="cpu")
                b = torch.rand(4, 4, 6, 6, device="cpu")
        result = binary_contraction("ijab,abcd->cjid", a, b, execution=execution, options=options)
        if framework == Framework.cupy:
            with cp.cuda.Device(device_id):  # Workaround for multi-GPU system + cupy-cuda12x 13.6.0:
                # reference will be on device 0 even if A is on device >= 1
                reference = cp.einsum("ijab,abcd->cjid", a, b)
        elif framework == Framework.torch:
            reference = torch.einsum("ijab,abcd->cjid", a, b)
        else:
            reference = np.einsum("ijab,abcd->cjid", a, b)
        tolerance = get_contraction_tolerance("float32", None)
        assert_all_close(result, reference, **tolerance)
        return result

    @pytest.mark.parametrize("device_id", range(num_devices))
    def test_execution_device_id(self, seeder, framework, mem_backend, device_id):
        self._run_test(framework, mem_backend, execution={"name": "cuda", "device_id": device_id})

    @pytest.mark.parametrize("memory_limit", [1024**2, "1GB", "60%"])
    def test_memory_limit(self, seeder, framework, mem_backend, memory_limit):
        self._run_test(framework, mem_backend, options={"memory_limit": memory_limit})

    def test_handle(self, seeder, framework, mem_backend):
        try:
            handle = cutensor.create()
            self._run_test(framework, mem_backend, options={"handle": handle})
        finally:
            cutensor.destroy(handle)

    @pytest.mark.parametrize("blocking", BlockingOption)
    def test_blocking(self, seeder, blocking, framework, mem_backend):
        self._run_test(framework, mem_backend, options={"blocking": blocking.value})

    def test_allocator(self, seeder, framework, mem_backend):
        framework_name = {
            Framework.cupy: "cupy",
            Framework.torch: "torch",
            Framework.numpy: "cuda",
        }[framework]
        tensor_wrapper.maybe_register_package(framework_name)
        BaseAllocatorClass = _MEMORY_MANAGER[framework_name]

        class MockAllocator(BaseAllocatorClass):
            def __init__(self, device_id, logger):
                super().__init__(device_id, logger)
                self.counter = 0

            def memalloc(self, size, *args, **kwargs):
                self.counter += 1
                return super().memalloc(size, *args, **kwargs)

        for cls in [BaseAllocatorClass, MockAllocator]:
            allocator = cls(0, logging.getLogger())
            self._run_test(framework, mem_backend, options={"allocator": allocator})

    @pytest.mark.parametrize("result_layout", ["C", "F"])
    @pytest.mark.parametrize("test_case", binary_contraction_test_cases)
    def test_binary_contraction_result_layout_order(self, seeder, test_case, framework, mem_backend, result_layout):
        a, b = test_case.gen_input_operands(framework, self._test_dtype, mem_backend)
        result = binary_contraction(test_case.equation, a, b, options={"result_layout": result_layout})
        assert tensor_wrapper.wrap_operand(result).strides == compute_strides(result.shape, result_layout)

    @pytest.mark.parametrize("result_layout", ["C", "F"])
    @pytest.mark.parametrize("test_case", ternary_contraction_test_cases)
    def test_ternary_contraction_result_layout_order(self, seeder, test_case, framework, mem_backend, result_layout):
        a, b, c = test_case.gen_input_operands(framework, self._test_dtype, mem_backend)
        result = ternary_contraction(test_case.equation, a, b, c, options={"result_layout": result_layout})
        assert tensor_wrapper.wrap_operand(result).strides == compute_strides(result.shape, result_layout)

    @pytest.mark.parametrize("test_case", binary_contraction_test_cases)
    def test_binary_contraction_optimized_result_layout(self, seeder, test_case, framework, mem_backend):
        a, b = test_case.gen_input_operands(framework, self._test_dtype, mem_backend)
        optimized = binary_contraction(test_case.equation, a, b, options={"result_layout": "optimized"})
        reference = binary_contraction(test_case.equation, a, b, options={"result_layout": "C"})
        assert_all_close(optimized, reference, **get_contraction_tolerance(self._test_dtype.name, None))

    def test_binary_contraction_optimized_result_layout_is_not_standard_order(self, seeder, framework, mem_backend):
        test_case = ContractionTestCase(equation="ijab,abcd->djic", shapes=[(2, 3, 4, 5), (4, 5, 6, 7)])
        a, b = test_case.gen_input_operands(framework, self._test_dtype, mem_backend)
        optimized = binary_contraction(test_case.equation, a, b, options={"result_layout": "optimized"})
        reference = binary_contraction(test_case.equation, a, b, options={"result_layout": "C"})
        optimized_wrapper = tensor_wrapper.wrap_operand(optimized)
        standard_strides = {compute_strides(optimized_wrapper.shape, result_layout) for result_layout in ("C", "F")}

        assert_all_close(optimized, reference, **get_contraction_tolerance(self._test_dtype.name, None))
        assert optimized_wrapper.strides not in standard_strides

    @pytest.mark.parametrize("test_case", binary_contraction_test_cases)
    def test_result_layout_ignored_when_output_provided(self, seeder, test_case, framework, mem_backend):
        a, b = test_case.gen_input_operands(framework, self._test_dtype, mem_backend)
        out = test_case.gen_random_output(framework, self._test_dtype, mem_backend)
        expected_strides = tensor_wrapper.wrap_operand(out).strides
        # Make sure the output operand is C-ordered by default
        if expected_strides:
            assert expected_strides[-1] == 1
        result = binary_contraction(test_case.equation, a, b, out=out, options={"result_layout": "F"})
        assert result is out
        assert tensor_wrapper.wrap_operand(result).strides == expected_strides


@pytest.mark.parametrize("mem_backend", framework_backend_support[Framework.torch])
class TestMixedDtypeContraction:
    """cuTENSOR's mixed operand dtype combinations.

    Binary contraction supports ``real-double x complex-double -> complex-double`` (in
    either order). The result (and any addend/output) is promoted to complex128.
    """

    equation = "ij,jk->ik"

    @pytest.mark.parametrize("swap", [False, True])
    @pytest.mark.parametrize("use_addend", [False, True])
    def test_binary_real_complex_double(self, seeder, mem_backend, swap, use_addend):
        torch = pytest.importorskip("torch")
        dtype_a, dtype_b = (DType.float64, DType.complex128)
        if swap:
            dtype_a, dtype_b = dtype_b, dtype_a
        a = get_random_input_data(Framework.torch, (4, 5), dtype_a, mem_backend)
        b = get_random_input_data(Framework.torch, (5, 6), dtype_b, mem_backend)

        kwargs = {}
        # torch.einsum requires matching dtypes so promote both operands here
        reference = torch.einsum(self.equation, a.to(torch.complex128), b.to(torch.complex128))
        if use_addend:
            c = get_random_input_data(Framework.torch, (4, 6), DType.complex128, mem_backend)
            kwargs = {"c": c, "beta": 1.0}
            reference = reference + c

        result = binary_contraction(self.equation, a, b, **kwargs)

        assert tensor_wrapper.wrap_operand(result).dtype == "complex128"
        assert_all_close(result, reference, **get_contraction_tolerance("complex128", None))


@pytest.mark.skipif(cp is None, reason="CuPy is not available")
def test_binary_contraction_with_repeated_output_modes(seeder):
    a = cp.random.rand(3, 4, 5)
    b = cp.random.rand(4, 5, 6)
    out = cp.random.rand(3, 3, 6)

    # reference is computed because it is overwritten by binary_contraction()
    result_ref = out.copy()
    result_ref[np.arange(3), np.arange(3), :] = cp.einsum("ijk,jkl->il", a, b)

    result = binary_contraction("ijk,jkl->iil", a, b, out=out)
    assert result is out
    assert cp.allclose(result, result_ref)


@pytest.mark.skipif(cp is None, reason="CuPy is not available")
def test_ternary_contraction_with_repeated_output_modes(seeder):
    a = cp.random.rand(3, 4)
    b = cp.random.rand(4, 5)
    c = cp.random.rand(5, 6)

    out = cp.random.rand(3, 3, 6, 3)

    # reference is computed because it is overwritten by ternary_contraction()
    result_ref = out.copy()
    idx_range = np.arange(3)
    result_ref[idx_range, idx_range, :, idx_range] += cp.einsum("ij,jk,kl->il", a, b, c)

    result = ternary_contraction("ij,jk,kl->iili", a, b, c, d=out, out=out, beta=1.0)
    assert result is out
    assert cp.allclose(result, result_ref)
