# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This set of tests checks reset_operands
"""

import pytest

import nvmath

from ....helpers import assert_reset_to_none_behavior
from ...utils import assert_tensors_equal, random_torch_complex, sample_matrix, skip_if_cublas_before
from . import CUBLAS_AVAILABLE, CUBLAS_GROUPED_BATCHED_AVAILABLE, NVPL_AVAILABLE

use_cuda_options = (
    *((True,) if CUBLAS_AVAILABLE else ()),
    *((False,) if NVPL_AVAILABLE else ()),
)


@pytest.mark.parametrize("dtype", ("float32", "complex64"))
@pytest.mark.parametrize("batched", (False, True), ids=("single", "strided"))
@pytest.mark.parametrize("inplace", (False, True))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
@pytest.mark.parametrize("reset_method", ("checked", "unchecked"))
def test_scalar_reset_after_plan(dtype, batched, inplace, use_cuda, reset_method):
    """A planned call must read updated scalars and newly supplied matrix buffers."""
    shape = (2, 4, 4) if batched else (4, 4)
    a = sample_matrix("numpy/cupy", dtype, shape, use_cuda)
    b = sample_matrix("numpy/cupy", dtype, shape, use_cuda)
    c = sample_matrix("numpy/cupy", dtype, shape, use_cuda)
    options = nvmath.linalg.MatmulOptions(inplace=inplace)
    complex_dtype = dtype.startswith("complex")
    alpha = 0.5 + 0.25j if complex_dtype else 0.5
    beta = -0.25 + 0.125j if complex_dtype else -0.25
    with nvmath.linalg.Matmul(a, b, c, alpha=alpha, beta=beta, options=options) as mm:
        mm.plan()
        execute = mm.execute if reset_method == "checked" else mm.execute_unchecked
        reset = mm.reset_operands if reset_method == "checked" else mm.reset_operands_unchecked
        expected = alpha * (a @ b) + beta * c
        assert_tensors_equal(execute(), expected)

        # Change only scalar contents without rebuilding the plan.
        alpha = -0.75 + 0.5j if complex_dtype else -0.75
        beta = 0.25 - 0.125j if complex_dtype else 0.25
        reset(alpha=alpha, beta=beta)
        expected = alpha * (a @ b) + beta * c
        assert_tensors_equal(execute(), expected)

        # Replace all matrix buffers too: their pointers cannot be frozen in the plan.
        a = sample_matrix("numpy/cupy", dtype, shape, use_cuda)
        b = sample_matrix("numpy/cupy", dtype, shape, use_cuda)
        c = sample_matrix("numpy/cupy", dtype, shape, use_cuda)
        reset(a=a, b=b, c=c, alpha=2 * alpha, beta=2 * beta)
        expected = 2 * alpha * (a @ b) + 2 * beta * c
        assert_tensors_equal(execute(), expected)


@pytest.mark.parametrize("framework", ("numpy/cupy", "torch"))
@pytest.mark.parametrize("dtype", ("float32",))
@pytest.mark.parametrize(
    "reset_a",
    (
        True,
        False,
    ),
)
@pytest.mark.parametrize(
    "reset_b",
    (
        True,
        False,
    ),
)
@pytest.mark.parametrize("with_alpha, reset_alpha", ((False, False), (True, False), (True, True)))
@pytest.mark.parametrize(
    "with_c, reset_c, reset_beta, with_epilog, reset_epilog",
    (
        # No c, no epilog
        (False, False, False, False, False),
        # With c, no epilog
        (True, False, False, False, False),
        (True, False, True, False, False),
        (True, True, False, False, False),
        (True, True, True, False, False),
        # No c, with epilog
        # (False, False, False, True, False),
        # (False, False, False, True, True),
    ),
)
@pytest.mark.parametrize("release_operands", (True, False))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
@pytest.mark.parametrize("use_execute_unchecked", (False, True), ids=("execute", "execute_unchecked"))
@pytest.mark.parametrize("reset_method", ("checked", "unchecked"))
def test_reset(
    framework,
    dtype,
    reset_a,
    reset_b,
    with_alpha,
    reset_alpha,
    with_c,
    reset_c,
    reset_beta,
    with_epilog,
    reset_epilog,
    release_operands,
    use_cuda,
    use_execute_unchecked,
    reset_method,
):
    """
    Tests resetting particular operands
    """
    if not any((reset_a, reset_b, reset_c, reset_alpha, reset_beta, reset_epilog)):
        pytest.skip("No operand will be reset in this test")

    # The branch below for "released + partial reset" calls mm.reset_operands(...)
    # inside pytest.raises -- it never calls reset_operands_unchecked. Reason: only
    # the checked path validates that all required operands are provided after
    # release_operands(); the unchecked path waives that check by design and would
    # not raise. So when (reset_method == "unchecked", release_operands, partial), the
    # test body would run identical code to (reset_method == "checked", ...).
    # Skipping keeps that combination from reporting as a separate, redundant variant.
    all_operands_reset = reset_a and reset_b and (reset_c or not with_c) and (reset_epilog or not with_epilog)
    if reset_method == "unchecked" and release_operands and not all_operands_reset:
        pytest.skip("Redundant: post-release partial-reset rejection is checked-path-only.")

    m, n, k = 12, 34, 56
    a = sample_matrix(framework, dtype, (m, k), use_cuda)
    b = sample_matrix(framework, dtype, (k, n), use_cuda)
    c = sample_matrix(framework, dtype, (m, n), use_cuda)
    alpha = 0.12
    beta = 0.34

    if with_epilog:
        skip_if_cublas_before(11501)  # Epilog inputs not fully supported

    matmul_kwargs = {}

    if with_alpha:
        matmul_kwargs["alpha"] = alpha

    if with_c:
        matmul_kwargs["c"] = c
        matmul_kwargs["beta"] = beta

    with nvmath.linalg.Matmul(a, b, **matmul_kwargs) as mm:
        mm.plan()
        do_execute = mm.execute_unchecked if use_execute_unchecked else mm.execute

        reference1 = a @ b * (alpha if with_alpha else 1)
        if with_c:
            reference1 += c * beta

        result1 = do_execute()
        assert_tensors_equal(result1, reference1)

        if release_operands:
            mm.release_operands()

        new_a = sample_matrix(framework, dtype, (m, k), use_cuda)
        new_b = sample_matrix(framework, dtype, (k, n), use_cuda)
        new_c = sample_matrix(framework, dtype, (m, n), use_cuda)
        new_alpha = 0.56
        new_beta = 0.78
        new_epilog_inputs = {"bias": sample_matrix(framework, dtype, (m, 1), use_cuda)}

        reset_kwargs = {}
        if reset_a:
            reset_kwargs["a"] = new_a
        if reset_b:
            reset_kwargs["b"] = new_b
        if reset_c:
            reset_kwargs["c"] = new_c
        if reset_alpha:
            reset_kwargs["alpha"] = new_alpha
        if reset_beta:
            reset_kwargs["beta"] = new_beta
        if reset_epilog:
            reset_kwargs["epilog_inputs"] = new_epilog_inputs

        if release_operands and not all_operands_reset:
            with pytest.raises(ValueError):
                mm.reset_operands(**reset_kwargs)
        else:
            if reset_method == "unchecked":
                mm.reset_operands_unchecked(**reset_kwargs)
            else:
                mm.reset_operands(**reset_kwargs)

            reference2 = (new_a if reset_a else a) @ (new_b if reset_b else b)
            reference2 *= new_alpha if reset_alpha else alpha if with_alpha else 1
            if with_c:
                reference2 += (new_c if reset_c else c) * (new_beta if reset_beta else beta)

            result2 = do_execute()
            assert_tensors_equal(result2, reference2)


@pytest.mark.parametrize("framework", ("numpy/cupy",))
@pytest.mark.parametrize("dtype", ("float64",))
@pytest.mark.parametrize("a_mismatch", (True, False))
@pytest.mark.parametrize("b_mismatch", (True, False))
@pytest.mark.parametrize(
    "with_c, c_mismatch, with_epilog, bias_mismatch",
    (
        (False, False, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (False, False, False, False),
        # (False, False, True, False),
        # (False, False, True, True),
    ),
)
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_shape_mismatch(
    framework,
    dtype,
    a_mismatch,
    b_mismatch,
    with_c,
    c_mismatch,
    with_epilog,
    bias_mismatch,
    use_cuda,
):
    """
    Checks if resetting operands to ones of different shapes results in appropriate error
    message
    """
    m, n, k = 54, 32, 10
    a = sample_matrix(framework, dtype, (m, k), use_cuda)
    b = sample_matrix(framework, dtype, (k, n), use_cuda)
    c = sample_matrix(framework, dtype, (m, n), use_cuda) if with_c else None

    if with_epilog:
        skip_if_cublas_before(11501)  # Epilog inputs not fully supported

    with nvmath.linalg.Matmul(a, b, c=c, beta=2 if with_c else None) as mm:
        mm.plan()
        mm.execute()

        new_a = sample_matrix(framework, dtype, (m, k + 1) if a_mismatch else (m, k), use_cuda)
        new_b = sample_matrix(framework, dtype, (k, n + 3) if b_mismatch else (k, n), use_cuda)
        new_c = sample_matrix(framework, dtype, (m + 9, n - 3) if c_mismatch else (m, n), use_cuda) if with_c else None

        if any((a_mismatch, b_mismatch, c_mismatch, bias_mismatch)):
            with pytest.raises(ValueError, match="The extents .* must match"):
                mm.reset_operands(a=new_a, b=new_b, c=new_c)
        else:
            pytest.skip("All shapes match")


@pytest.mark.parametrize("framework", ("numpy/cupy",))
@pytest.mark.parametrize("dtype, bad_dtype", (("float64", "float32"), ("float32", "float64")))
@pytest.mark.parametrize("a_mismatch", (True, False))
@pytest.mark.parametrize("b_mismatch", (True, False))
@pytest.mark.parametrize(
    "with_c, c_mismatch, with_epilog, bias_mismatch",
    (
        (False, False, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (False, False, False, False),
        # (False, False, True, False),
        # (False, False, True, True),
    ),
)
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_dtype_mismatch(
    framework,
    dtype,
    bad_dtype,
    a_mismatch,
    b_mismatch,
    with_c,
    c_mismatch,
    with_epilog,
    bias_mismatch,
    use_cuda,
):
    """
    Checks if resetting operands to ones with different dtypes results in appropriate error
    message
    """

    m, n, k = 19, 28, 37
    a = sample_matrix(framework, dtype, (m, k), use_cuda)
    b = sample_matrix(framework, dtype, (k, n), use_cuda)
    c = sample_matrix(framework, dtype, (m, n), use_cuda) if with_c else None

    if with_epilog:
        skip_if_cublas_before(11501)  # Epilog inputs not fully supported

    with nvmath.linalg.Matmul(a, b, c=c, beta=2 if with_c else None) as mm:
        mm.plan()
        mm.execute()

        new_a = sample_matrix(framework, bad_dtype if a_mismatch else dtype, (m, k), use_cuda)
        new_b = sample_matrix(framework, bad_dtype if b_mismatch else dtype, (k, n), use_cuda)
        new_c = sample_matrix(framework, bad_dtype if c_mismatch else dtype, (m, n), use_cuda) if with_c else None

        if any((a_mismatch, b_mismatch, c_mismatch, bias_mismatch)):
            with pytest.raises(
                ValueError,
                match="The data type of the new operand must match the data type of the original operand.",
            ):
                mm.reset_operands(a=new_a, b=new_b, c=new_c)
        else:
            # All shapes match, just check if nothing explodes here
            mm.reset_operands(a=new_a, b=new_b, c=new_c)
            mm.execute()


@pytest.mark.parametrize("framework, bad_framework", (("numpy/cupy", "torch"), ("torch", "numpy/cupy")))
@pytest.mark.parametrize("dtype", ("float64",))
@pytest.mark.parametrize("a_mismatch", (True, False))
@pytest.mark.parametrize("b_mismatch", (True, False))
@pytest.mark.parametrize(
    "with_c, c_mismatch, with_epilog, bias_mismatch",
    (
        (False, False, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (False, False, False, False),
        # (False, False, True, False),
        # (False, False, True, True),
    ),
)
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_framework_mismatch(
    framework,
    bad_framework,
    dtype,
    a_mismatch,
    b_mismatch,
    with_c,
    c_mismatch,
    with_epilog,
    bias_mismatch,
    use_cuda,
):
    """
    Checks if resetting operands to ones from different framework results in appropriate
    error message
    """

    m, n, k = 10, 11, 12
    a = sample_matrix(framework, dtype, (m, k), use_cuda)
    b = sample_matrix(framework, dtype, (k, n), use_cuda)
    c = sample_matrix(framework, dtype, (m, n), use_cuda) if with_c else None

    if with_epilog:
        skip_if_cublas_before(11501)  # Epilog inputs not fully supported

    with nvmath.linalg.Matmul(a, b, c=c, beta=2 if with_c else None) as mm:
        mm.plan()
        mm.execute()

        new_a = sample_matrix(bad_framework if a_mismatch else framework, dtype, (m, k), use_cuda)
        new_b = sample_matrix(bad_framework if b_mismatch else framework, dtype, (k, n), use_cuda)
        new_c = sample_matrix(bad_framework if c_mismatch else framework, dtype, (m, n), use_cuda) if with_c else None

        if any((a_mismatch, b_mismatch, c_mismatch, bias_mismatch)):
            with pytest.raises(TypeError, match="Library package mismatch"):
                mm.reset_operands(a=new_a, b=new_b, c=new_c)
        else:
            # All dtypes match, just check if nothing explodes here
            mm.reset_operands(a=new_a, b=new_b, c=new_c)
            mm.execute()


@pytest.mark.parametrize("framework", ("numpy/cupy",))
@pytest.mark.parametrize("dtype", ("float32",))
@pytest.mark.parametrize("ta", (True, False))
@pytest.mark.parametrize("tb", (True, False))
@pytest.mark.parametrize("tc", (True, False))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_layout_change(framework, dtype, ta, tb, tc, use_cuda):
    """
    Check if layout change of the input matrix is handled correctly
    """
    m = n = k = 5
    a = sample_matrix(framework, dtype, (m, k), use_cuda=use_cuda)
    b = sample_matrix(framework, dtype, (k, n), use_cuda=use_cuda)
    c = sample_matrix(framework, dtype, (m, n), use_cuda=use_cuda)

    with nvmath.linalg.Matmul(a, b, c=c, beta=1) as mm:
        mm.plan()
        result1 = mm.execute()
        assert_tensors_equal(result1, a @ b + c)

        a = a.T if ta else a
        b = b.T if tb else b
        c = c.T if tc else c

        if ta or tb or tc:
            with pytest.raises(ValueError, match="The strides .* must match"):
                mm.reset_operands(a=a, b=b, c=c)


@pytest.mark.parametrize(
    "execution, input_space",
    (
        pytest.param(
            "cuda",
            "cpu",
            id="cpu_input_cuda_exec",
            marks=pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="cuBLAS is required for GPU execution"),
        ),
        pytest.param(
            "cpu",
            "gpu",
            id="gpu_input_cpu_exec",
            marks=pytest.mark.skipif(not (CUBLAS_AVAILABLE and NVPL_AVAILABLE), reason="NVPL and a GPU are required"),
        ),
    ),
)
@pytest.mark.parametrize("explicit_batch", (False, True), ids=("single", "explicit_batch"))
@pytest.mark.parametrize("reset_when", ("before_plan", "planned", "after_release"))
@pytest.mark.parametrize("reset_method", ("reset_operands", "reset_operands_unchecked"))
def test_reset_cpu_strides(execution, input_space, explicit_batch, reset_when, reset_method):
    """The strides of the user's operands must be enforced when the execution and input
    memory spaces differ, since the mirrors used for execution can change them."""
    if explicit_batch and execution == "cuda" and not CUBLAS_GROUPED_BATCHED_AVAILABLE:
        pytest.skip("Explicit batching requires cuBLAS 12.4 or newer")

    torch = pytest.importorskip("torch")
    device = "cuda" if input_space == "gpu" else "cpu"

    def padded_matrix(values):
        matrix = torch.empty((2, 4), dtype=torch.float32, device=device)[:, ::2]
        matrix[:] = torch.tensor(values, dtype=torch.float32)
        return matrix

    def assert_equal(actual, expected):
        if explicit_batch:
            for actual_i, expected_i in zip(actual, expected, strict=True):
                torch.testing.assert_close(actual_i.cpu(), expected_i.cpu(), rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

    # The original A and replacement A have the same strides, and both compact in the
    # execution space.
    a = padded_matrix([[1, 2], [3, 4]])
    a_new = padded_matrix([[5, 6], [7, 8]])
    b = torch.eye(2, dtype=torch.float32, device=device)
    if explicit_batch:
        a, a_new, b, bad_b = [a, a], [a_new, a_new], [b, b], [b, b.T]
    else:
        bad_b = b.T

    checked = reset_method == "reset_operands"

    def assert_bad_reset_rejected(mm):
        # Only the checked reset validates the strides.
        if checked:
            with pytest.raises(ValueError, match="The strides .* must match"):
                mm.reset_operands(a=a_new, b=bad_b, alpha=2)

    with nvmath.linalg.Matmul(a, b, alpha=1, execution=execution) as mm:
        reset = getattr(mm, reset_method)
        match reset_when:
            case "before_plan":
                assert_bad_reset_rejected(mm)
                reset(a=a_new, b=b, alpha=1)
                mm.plan()
            case "planned":
                mm.plan()
                assert_bad_reset_rejected(mm)
                reset(a=a_new, b=b, alpha=1)
            case "after_release":
                mm.plan()
                reset(a=a, b=b)
                mm.release_operands()
                assert_bad_reset_rejected(mm)
                reset(a=a_new, b=b, alpha=1)
        assert_equal(mm.execute(), a_new)


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="cuBLAS is required for GPU execution")
@pytest.mark.parametrize("release_first", (False, True), ids=("reuse", "after_release"))
def test_torch_cpu_reset_finishes_gpu_copy(release_first):
    torch = pytest.importorskip("torch")
    n = 2048
    a = torch.ones((1, n), device="cpu")
    b = torch.empty_strided((n, n), stride=(1, n + 7), device="cpu").fill_(1)
    upload = torch.cuda.Stream()

    with nvmath.linalg.Matmul(a, b, execution="cuda", stream=upload) as mm:
        upload.synchronize()  # Isolate work submitted by reset from construction.
        if release_first:
            mm.release_operands()
        b.fill_(7)
        mm.reset_operands(a=a, b=b, stream=upload)
        # With CPU operands and CUDA execution, reset_operands() must finish
        # the upload before returning. query() checks without waiting and returns
        # True only if the upload stream is already idle.
        assert upload.query(), "CPU-to-CUDA reset returned with a copy still pending"


@pytest.mark.parametrize("b_conj_init, b_conj_reset", ((True, False), (False, True)))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_conjugate_flag(b_conj_init, b_conj_reset, use_cuda):
    """
    Tests if conjugate flag of torch tensors is inferred again on reset.

    Only checks GPU tensors, because conj flag is reset on H2D copy.

    Only checks B, because changing conj flag of A requires transposing it due to cublas
    requirements, which causes stride mismatch.
    """
    m, k, n = 3, 4, 5

    a = random_torch_complex((m, k), use_cuda, True)
    b = random_torch_complex((k, n), use_cuda, True)
    c = random_torch_complex((m, n), use_cuda, False)

    if b_conj_init:
        b = b.conj()

    with nvmath.linalg.Matmul(a, b, c=c, beta=1) as mm:
        mm.plan()
        result1 = mm.execute()
        assert_tensors_equal(result1, a @ b + c)

        b = random_torch_complex((k, n), use_cuda, True)
        if b_conj_reset:
            b = b.conj()

        with pytest.raises(ValueError):
            mm.reset_operands(b=b)


@pytest.mark.parametrize(
    "execution, input_space",
    (
        pytest.param(
            "cuda",
            "cpu",
            id="cpu_input_cuda_exec",
            marks=pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="cuBLAS is required for GPU execution"),
        ),
        pytest.param(
            "cpu",
            "gpu",
            id="gpu_input_cpu_exec",
            marks=pytest.mark.skipif(not (CUBLAS_AVAILABLE and NVPL_AVAILABLE), reason="NVPL and a GPU are required"),
        ),
    ),
)
@pytest.mark.parametrize("b_conj_init", (True, False))
@pytest.mark.parametrize("b_conj_reset", (True, False))
def test_conjugate_flag_cross_space(execution, input_space, b_conj_init, b_conj_reset):
    """
    Tests that the conjugate flag of torch tensors may change on reset when copied across
    memory spaces, since the copy into the execution-space mirror resolves conjugation.
    """
    pytest.importorskip("torch")
    m, k, n = 3, 4, 5
    use_cuda = input_space == "gpu"

    a = random_torch_complex((m, k), use_cuda, True)
    b = random_torch_complex((k, n), use_cuda, True)
    c = random_torch_complex((m, n), use_cuda, False)

    if b_conj_init:
        b = b.conj()

    b_reset = random_torch_complex((k, n), use_cuda, True)
    if b_conj_reset:
        b_reset = b_reset.conj()

    with nvmath.linalg.Matmul(a, b, c=c, beta=1, execution=execution) as mm:
        mm.plan()
        mm.reset_operands(b=b_reset)
        result = mm.execute()
        assert_tensors_equal(result, a @ b_reset + c)


@pytest.mark.parametrize(
    "execution, input_space",
    (
        pytest.param(
            "cuda",
            "cpu",
            id="cpu_input_cuda_exec",
            marks=pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="cuBLAS is required for GPU execution"),
        ),
        pytest.param(
            "cuda",
            "gpu",
            id="gpu_input_cuda_exec",
            marks=pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="cuBLAS is required for GPU execution"),
        ),
        pytest.param(
            "cpu",
            "gpu",
            id="gpu_input_cpu_exec",
            marks=pytest.mark.skipif(not (CUBLAS_AVAILABLE and NVPL_AVAILABLE), reason="NVPL and a GPU are required"),
        ),
    ),
)
def test_lazy_conjugation_c_rejected(execution, input_space):
    """
    Tests that a lazily conjugated operand C is rejected by the constructor and by
    reset_operands(), whether or not the operand is copied to the execution space.
    """
    pytest.importorskip("torch")
    m, k, n = 3, 4, 5
    use_cuda = input_space == "gpu"

    a = random_torch_complex((m, k), use_cuda, True)
    b = random_torch_complex((k, n), use_cuda, True)
    c = random_torch_complex((m, n), use_cuda)
    match = "PyTorch lazy conjugation of operand C"

    with pytest.raises(ValueError, match=match):
        nvmath.linalg.Matmul(a, b, c=c.conj(), beta=1, execution=execution)

    with nvmath.linalg.Matmul(a, b, c=c, beta=1, execution=execution) as mm:
        mm.plan()
        with pytest.raises(ValueError, match=match):
            mm.reset_operands(c=c.conj())
        mm.reset_operands(c=c.conj().resolve_conj())
        assert_tensors_equal(mm.execute(), a @ b + c.conj())


@pytest.mark.parametrize("with_release", [False, True])
def test_reset_operands_all_none(with_release):
    """reset_operands() with all-None always raises ValueError.
    See assert_reset_to_none_behavior."""
    m, n, k = 8, 8, 8
    a = sample_matrix("numpy/cupy", "float32", (m, k), use_cuda=True)
    b = sample_matrix("numpy/cupy", "float32", (k, n), use_cuda=True)

    with nvmath.linalg.Matmul(a, b) as mm:
        mm.plan()
        assert_reset_to_none_behavior(
            with_release=with_release,
            single_operand=False,
            obj=mm,
        )
