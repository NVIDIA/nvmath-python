# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This set of tests checks reset_operands
"""

import numpy as np
import pytest

import nvmath

from ....helpers import assert_reset_to_none_behavior
from ...utils import assert_tensors_equal, random_torch_complex, sample_matrix, skip_if_cublas_before


def _clone(a, framework):
    if framework == "numpy/cupy":
        a_clone = a.copy()
    elif framework == "torch":
        a_clone = a.clone()
    else:
        raise AssertionError("Internal error: unrecognized framework.")

    return a_clone


def skip_test_reset(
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
    reset_to_none,
    use_cuda,
    inplace,
    reset_method,
):
    # An inplace operation requires `c` to be specified.
    return inplace and not with_c


@pytest.mark.uncollect_if(func=skip_test_reset)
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
        (False, False, False, True, False),
        (False, False, False, True, True),
    ),
)
@pytest.mark.parametrize("reset_to_none", (True, False))
@pytest.mark.parametrize("use_cuda", (True, False))
@pytest.mark.parametrize("inplace", (True, False))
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
    reset_to_none,
    use_cuda,
    inplace,
    reset_method,
):
    """
    Tests resetting particular operands
    """
    if not any((reset_a, reset_b, reset_c, reset_alpha, reset_beta, reset_epilog)):
        pytest.skip("No operand will be reset in this test")

    m, n, k = 12, 34, 56
    a = sample_matrix(framework, dtype, (m, k), use_cuda)
    b = sample_matrix(framework, dtype, (k, n), use_cuda)
    c = sample_matrix(framework, dtype, (m, n), use_cuda)
    alpha = 0.12
    beta = 0.34

    if with_epilog:
        skip_if_cublas_before(11501)  # Epilog inputs not fully supported

    epilog = nvmath.linalg.advanced.MatmulEpilog.BIAS
    epilog_inputs = {"bias": sample_matrix(framework, dtype, (m, 1), use_cuda)}

    matmul_kwargs = {}

    if with_alpha:
        matmul_kwargs["alpha"] = alpha

    options = None
    c_copy = c
    if with_c:
        if inplace:
            options = {"inplace": True}
            c_copy = _clone(c, framework)
        matmul_kwargs["c"] = c_copy
        matmul_kwargs["beta"] = beta

    with nvmath.linalg.advanced.Matmul(a, b, **matmul_kwargs, options=options) as mm:
        if with_epilog:
            mm.plan(epilog=epilog, epilog_inputs=epilog_inputs)
        else:
            mm.plan()

        reference1 = a @ b * (alpha if with_alpha else 1)
        if with_c:
            reference1 += c * beta
        if with_epilog:
            reference1 += epilog_inputs["bias"]

        result1 = mm.execute()
        assert_tensors_equal(result1, reference1)

        if inplace:
            assert result1 is c_copy, "result1 != c for inplace=True"

        if reset_to_none:
            mm.release_operands()

        new_a = sample_matrix(framework, dtype, (m, k), use_cuda)
        new_b = sample_matrix(framework, dtype, (k, n), use_cuda)
        new_c = sample_matrix(framework, dtype, (m, n), use_cuda)
        new_alpha = 0.56
        new_beta = 0.78
        new_epilog_inputs = {"bias": sample_matrix(framework, dtype, (m, 1), use_cuda)}

        new_c_copy = new_c
        if inplace:
            new_c_copy = _clone(new_c, framework)

        reset_kwargs = {}
        if reset_a:
            reset_kwargs["a"] = new_a
        if reset_b:
            reset_kwargs["b"] = new_b
        if reset_c:
            reset_kwargs["c"] = new_c_copy
        if reset_alpha:
            reset_kwargs["alpha"] = new_alpha
        if reset_beta:
            reset_kwargs["beta"] = new_beta
        if reset_epilog:
            reset_kwargs["epilog_inputs"] = new_epilog_inputs

        all_operands_reset = reset_a and reset_b and (reset_c or not with_c) and (reset_epilog or not with_epilog)
        if reset_to_none and not all_operands_reset:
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
                if inplace:
                    # Note that `c` is overwritten if not reset.
                    reference2 += (new_c if reset_c else reference1) * (new_beta if reset_beta else beta)
                else:
                    reference2 += (new_c if reset_c else c) * (new_beta if reset_beta else beta)
            if with_epilog:
                reference2 += new_epilog_inputs["bias"] if reset_epilog else epilog_inputs["bias"]

            result2 = mm.execute()
            assert_tensors_equal(result2, reference2)

            if inplace:
                if reset_c:
                    assert result2 is new_c_copy, "result2 != c for inplace=True"
                else:
                    assert result2 is c_copy, "result2 != c for inplace=True"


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
        (False, False, True, False),
        (False, False, True, True),
    ),
)
@pytest.mark.parametrize("use_cuda", (True, False))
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

    epilog = nvmath.linalg.advanced.MatmulEpilog.BIAS
    epilog_inputs = {"bias": sample_matrix(framework, dtype, (m, 1), use_cuda)}

    with nvmath.linalg.advanced.Matmul(a, b, c=c, beta=2 if with_c else None) as mm:
        if with_epilog:
            mm.plan(epilog=epilog, epilog_inputs=epilog_inputs)
        else:
            mm.plan()
        mm.execute()

        new_a = sample_matrix(framework, dtype, (m, k + 1) if a_mismatch else (m, k), use_cuda)
        new_b = sample_matrix(framework, dtype, (k, n + 3) if b_mismatch else (k, n), use_cuda)
        new_c = sample_matrix(framework, dtype, (m + 9, n - 3) if c_mismatch else (m, n), use_cuda) if with_c else None
        new_epilog_inputs = (
            {"bias": sample_matrix(framework, dtype, (m - 1, 1) if bias_mismatch else (m, 1), use_cuda)}
            if with_epilog
            else None
        )

        if any((a_mismatch, b_mismatch, c_mismatch, bias_mismatch)):
            with pytest.raises(ValueError, match="The extents .* must match"):
                mm.reset_operands(a=new_a, b=new_b, c=new_c, epilog_inputs=new_epilog_inputs)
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
        (False, False, True, False),
        (False, False, True, True),
    ),
)
@pytest.mark.parametrize("use_cuda", (True, False))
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

    epilog = nvmath.linalg.advanced.MatmulEpilog.RELU_BIAS
    epilog_inputs = {"bias": sample_matrix(framework, dtype, (m, 1), use_cuda)}

    with nvmath.linalg.advanced.Matmul(a, b, c=c, beta=2 if with_c else None) as mm:
        if with_epilog:
            mm.plan(epilog=epilog, epilog_inputs=epilog_inputs)
        else:
            mm.plan()
        mm.execute()

        new_a = sample_matrix(framework, bad_dtype if a_mismatch else dtype, (m, k), use_cuda)
        new_b = sample_matrix(framework, bad_dtype if b_mismatch else dtype, (k, n), use_cuda)
        new_c = sample_matrix(framework, bad_dtype if c_mismatch else dtype, (m, n), use_cuda) if with_c else None
        new_epilog_inputs = (
            {"bias": sample_matrix(framework, bad_dtype if bias_mismatch else dtype, (m, 1), use_cuda)} if with_epilog else None
        )

        if any((a_mismatch, b_mismatch, c_mismatch, bias_mismatch)):
            with pytest.raises(
                ValueError,
                match="The data type of the new operand must match the data type of the original operand.",
            ):
                mm.reset_operands(a=new_a, b=new_b, c=new_c, epilog_inputs=new_epilog_inputs)
        else:
            # All shapes match, just check if nothing explodes here
            mm.reset_operands(a=new_a, b=new_b, c=new_c, epilog_inputs=new_epilog_inputs)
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
        (False, False, True, False),
        (False, False, True, True),
    ),
)
@pytest.mark.parametrize("use_cuda", (True, False))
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

    epilog = nvmath.linalg.advanced.MatmulEpilog.BIAS
    epilog_inputs = {"bias": sample_matrix(framework, dtype, (m, 1), use_cuda)}

    with nvmath.linalg.advanced.Matmul(a, b, c=c, beta=2 if with_c else None) as mm:
        if with_epilog:
            mm.plan(epilog=epilog, epilog_inputs=epilog_inputs)
        else:
            mm.plan()
        mm.execute()

        new_a = sample_matrix(bad_framework if a_mismatch else framework, dtype, (m, k), use_cuda)
        new_b = sample_matrix(bad_framework if b_mismatch else framework, dtype, (k, n), use_cuda)
        new_c = sample_matrix(bad_framework if c_mismatch else framework, dtype, (m, n), use_cuda) if with_c else None
        new_epilog_inputs = (
            {
                "bias": sample_matrix(
                    bad_framework if bias_mismatch else framework,
                    dtype,
                    (m, 1),
                    use_cuda,
                )
            }
            if with_epilog
            else None
        )

        if any((a_mismatch, b_mismatch, c_mismatch, bias_mismatch)):
            with pytest.raises(TypeError, match="Library package mismatch"):
                mm.reset_operands(a=new_a, b=new_b, c=new_c, epilog_inputs=new_epilog_inputs)
        else:
            # All dtypes match, just check if nothing explodes here
            mm.reset_operands(a=new_a, b=new_b, c=new_c, epilog_inputs=new_epilog_inputs)
            mm.execute()


@pytest.mark.parametrize("framework", ("numpy/cupy",))
@pytest.mark.parametrize("dtype", ("float32",))
@pytest.mark.parametrize("ta", (True, False))
@pytest.mark.parametrize("tb", (True, False))
@pytest.mark.parametrize("tc", (True, False))
def test_layout_change(framework, dtype, ta, tb, tc):
    """
    Check if layout change of the input matrix is handled correctly
    """
    m = n = k = 5
    a = sample_matrix(framework, dtype, (m, k), True)
    b = sample_matrix(framework, dtype, (k, n), True)
    c = sample_matrix(framework, dtype, (m, n), True)

    with nvmath.linalg.advanced.Matmul(a, b, c=c, beta=1) as mm:
        mm.plan()
        result1 = mm.execute()
        assert_tensors_equal(result1, a @ b + c)

        a = a.T if ta else a
        b = b.T if tb else b
        c = c.T if tc else c

        if ta or tb or tc:
            with pytest.raises(ValueError, match="The strides .* must match"):
                mm.reset_operands(a=a, b=b, c=c)


@pytest.mark.parametrize("b_conj_init, b_conj_reset", ((True, False), (False, True)))
def test_conjugate_flag(b_conj_init, b_conj_reset):
    """
    Tests if conjugate flag of torch tensors is inferred again on reset.

    Only checks GPU tensors, because conj flag is reset on H2D copy.

    Only checks B, because changing conj flag of A requires transposing it due to cublas
    requirements, which causes stride mismatch.
    """
    m, k, n = 3, 4, 5

    a = random_torch_complex((m, k), True, True)
    b = random_torch_complex((k, n), True, True)
    c = random_torch_complex((m, n), True, False)

    if b_conj_init:
        b = b.conj()

    with nvmath.linalg.advanced.Matmul(a, b, c=c, beta=1) as mm:
        mm.plan()
        result1 = mm.execute()
        assert_tensors_equal(result1, a @ b + c)

        b = random_torch_complex((k, n), True, True)
        if b_conj_reset:
            b = b.conj()

        with pytest.raises(ValueError):
            mm.reset_operands(b=b)


@pytest.mark.parametrize("b_conj_init", (True, False))
@pytest.mark.parametrize("b_conj_reset", (True, False))
def test_conjugate_flag_cpu(b_conj_init, b_conj_reset):
    """
    Tests that the conjugate flag of CPU torch tensors may change on reset, since the H2D
    copy into the internal device buffer resolves the conjugation.
    """
    pytest.importorskip("torch")
    m, k, n = 3, 4, 5

    a = random_torch_complex((m, k), False, True)
    b = random_torch_complex((k, n), False, True)
    c = random_torch_complex((m, n), False, False)

    if b_conj_init:
        b = b.conj()

    b_reset = random_torch_complex((k, n), False, True)
    if b_conj_reset:
        b_reset = b_reset.conj()

    with nvmath.linalg.advanced.Matmul(a, b, c=c, beta=1) as mm:
        mm.plan()
        mm.reset_operands(b=b_reset)
        result = mm.execute()
        assert_tensors_equal(result, a @ b_reset + c)


@pytest.mark.parametrize("use_cuda", (False, True))
def test_lazy_conjugation_c_rejected(use_cuda):
    """
    Tests that a lazily conjugated operand C is rejected by the constructor and by
    reset_operands(), for both CPU and GPU operands.
    """
    pytest.importorskip("torch")
    m, k, n = 3, 4, 5

    a = random_torch_complex((m, k), use_cuda, True)
    b = random_torch_complex((k, n), use_cuda, True)
    c = random_torch_complex((m, n), use_cuda)
    match = "PyTorch lazy conjugation of operand C"

    with pytest.raises(ValueError, match=match):
        nvmath.linalg.advanced.Matmul(a, b, c=c.conj(), beta=1)

    with nvmath.linalg.advanced.Matmul(a, b, c=c, beta=1) as mm:
        mm.plan()
        with pytest.raises(ValueError, match=match):
            mm.reset_operands(c=c.conj())
        mm.reset_operands(c=c.conj().resolve_conj())
        assert_tensors_equal(mm.execute(), a @ b + c.conj())


def test_device_mismatch():
    """
    Tests if resetting epilog inputs with device mismatching
    that of original operand (CPU vs GPU) results in error.
    """
    torch = pytest.importorskip("torch")

    m, n, k = 16, 32, 16

    # Create initial operands on CUDA
    a = torch.randn(m, k, dtype=torch.float32, device="cuda")
    b = torch.randn(k, n, dtype=torch.float32, device="cuda")
    bias_cuda = torch.randn(m, 1, dtype=torch.float32, device="cuda")

    # Create CPU bias for reset
    bias_cpu = torch.randn(m, 1, dtype=torch.float32, device="cpu")

    # Test with reset_operands
    with nvmath.linalg.advanced.Matmul(a, b) as mm:
        skip_if_cublas_before(11501)  # Epilog inputs not fully supported
        mm.plan(epilog=nvmath.linalg.advanced.MatmulEpilog.BIAS, epilog_inputs={"bias": bias_cuda})

        # Attempt to reset with bias on wrong device should raise ValueError
        with pytest.raises(ValueError, match="The operand bias is on device .*, but it should be on device .*"):
            mm.reset_operands(epilog_inputs={"bias": bias_cpu})


@pytest.mark.parametrize("with_release", [False, True])
def test_reset_operands_all_none(with_release):
    """reset_operands() with all-None always raises ValueError.
    See assert_reset_to_none_behavior."""
    m, n, k = 8, 8, 8
    a = sample_matrix("numpy/cupy", "float32", (m, k), use_cuda=True)
    b = sample_matrix("numpy/cupy", "float32", (k, n), use_cuda=True)

    with nvmath.linalg.advanced.Matmul(a, b) as mm:
        mm.plan()
        assert_reset_to_none_behavior(
            with_release=with_release,
            single_operand=False,
            obj=mm,
        )


def _offset_matrix(xp, shape, dtype, alignment):
    """
    A C-ordered matrix whose base pointer is aligned to exactly `alignment` bytes
    (256 bytes for alignment=256).
    """
    rows, cols = shape
    itemsize = xp.dtype(dtype).itemsize
    offset = 0 if alignment == 256 else alignment // itemsize
    flat = xp.zeros(rows * cols + 256, dtype=dtype)
    x = flat[offset : offset + rows * cols].reshape(rows, cols)
    x[...] = xp.asarray(np.random.rand(rows, cols) - 0.5).astype(dtype)
    if xp.__name__ == "cupy":
        assert x.data.ptr % (2 * alignment) == alignment or alignment == 256
    return x


def _abc(xp, dtype, alignment, m=256, n=256, k=256):
    return {name: _offset_matrix(xp, shape, dtype, alignment) for name, shape in (("a", (m, k)), ("b", (k, n)), ("c", (m, n)))}


@pytest.mark.parametrize("operand, planned", (("a", True), ("b", False), ("c", True)))
def test_alignment_reduction(operand, planned):
    """
    Resetting a GPU operand to a lower alignment than at construction must raise, whether
    or not the operation has been planned.
    """
    cp = pytest.importorskip("cupy")
    operands = _abc(cp, "float32", 256)
    with nvmath.linalg.advanced.Matmul(operands["a"], operands["b"], c=operands["c"], beta=1.0) as mm:
        if planned:
            mm.plan()
        new_operand = _offset_matrix(cp, operands[operand].shape, "float32", 8)
        with pytest.raises(ValueError, match="alignment cannot be reduced"):
            mm.reset_operands(**{operand: new_operand})


@pytest.mark.parametrize("reset_alignment", (16, 256))
def test_alignment_no_reduction(reset_alignment):
    """
    Resetting a GPU operand to the same or a higher alignment than at construction is
    allowed.
    """
    cp = pytest.importorskip("cupy")
    operands = _abc(cp, "float32", 16)
    with nvmath.linalg.advanced.Matmul(operands["a"], operands["b"], c=operands["c"], beta=1.0) as mm:
        mm.plan()
        operands = _abc(cp, "float32", reset_alignment)
        mm.reset_operands(**operands)
        expected = operands["a"] @ operands["b"] + operands["c"]
        assert_tensors_equal(mm.execute(), expected)


def test_alignment_inplace():
    """
    For an inplace operation, the result D is written to C, so it is planned for the
    alignment of C.
    """
    cp = pytest.importorskip("cupy")
    operands = _abc(cp, "float16", 256)
    operands["c"] = _offset_matrix(cp, operands["c"].shape, "float16", 8)
    expected = operands["a"] @ operands["b"] + operands["c"]
    options = {"inplace": True}
    with nvmath.linalg.advanced.Matmul(operands["a"], operands["b"], c=operands["c"], beta=1.0, options=options) as mm:
        mm.plan()
        assert mm.matmul_preference.min_alignment_d_bytes == 8
        mm.execute()
        assert_tensors_equal(operands["c"], expected)


def test_alignment_reduction_cpu_operands():
    """
    CPU operands are copied into internal device buffers, so their alignment is not checked.
    """
    a = _offset_matrix(np, (256, 256), "float32", 256)
    b = _offset_matrix(np, (256, 256), "float32", 256)
    with nvmath.linalg.advanced.Matmul(a, b) as mm:
        mm.plan()
        a = _offset_matrix(np, (256, 256), "float32", 4)
        mm.reset_operands(a=a)
        result = mm.execute()
        assert np.allclose(result, a.astype(np.float32) @ b.astype(np.float32), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("reset_stage", ("before_plan", "after_plan", "after_release"))
@pytest.mark.parametrize("reset_method", ("reset_operands", "reset_operands_unchecked"))
@pytest.mark.parametrize("framework", ("numpy", "torch"))
def test_reset_cpu_matrix_strides(framework, reset_method, reset_stage):
    m, n, k = 32, 16, 24

    def matrix(rows, cols):
        return sample_matrix(framework, "float32", (rows, cols), use_cuda=False)

    def operands():
        # A's CPU row stride includes padding that its GPU mirror omits.
        return {"a": matrix(m, 2 * k)[:, ::2], "b": matrix(n, k).T, "c": matrix(m, n)}

    original = operands()
    with nvmath.linalg.advanced.Matmul(original["a"], original["b"], c=original["c"], beta=1, options={"inplace": True}) as mm:
        reset = getattr(mm, reset_method)
        if reset_stage != "before_plan":
            mm.plan()
        if reset_stage == "after_release":
            reset(**operands())
            mm.release_operands()

        replacements = operands()
        if reset_method == "reset_operands":
            mismatches = {"a": matrix(m, k), "b": matrix(k, n), "c": matrix(n, m).T}
            for name, replacement in mismatches.items():
                with pytest.raises(ValueError, match="The strides .* must match"):
                    reset(**(replacements | {name: replacement}))

        c = replacements["c"]
        expected = replacements["a"] @ replacements["b"] + c
        reset(**replacements)
        if reset_stage == "before_plan":
            mm.plan()
        result = mm.execute()
        assert result is c
        assert_tensors_equal(result, expected)


@pytest.mark.parametrize("with_release", (False, True), ids=("without_release", "after_release"))
@pytest.mark.parametrize("reset_method", ("reset_operands", "reset_operands_unchecked"))
@pytest.mark.parametrize("framework", ("numpy", "torch"))
def test_reset_cpu_epilog_strides(framework, reset_method, with_release):
    skip_if_cublas_before(11703, message="Batched bias requires cuBLASLt 11.7.3 or newer.")
    batch, m, n, k = 3, 32, 16, 24

    def tensor(shape):
        return sample_matrix(framework, "float32", shape, use_cuda=False)

    a, b = tensor((batch, m, k)), tensor((batch, k, n))
    bias = tensor((batch, 2 * m, 1))[:, ::2, :]
    with nvmath.linalg.advanced.Matmul(a, b) as mm:
        mm.plan(epilog=nvmath.linalg.advanced.MatmulEpilog.BIAS, epilog_inputs={"bias": bias})
        reset = getattr(mm, reset_method)
        operands = {}
        if with_release:
            mm.release_operands()
            operands = {"a": a, "b": b}

        if reset_method == "reset_operands":
            different_strides = tensor((m, batch)).T[:, :, None]
            with pytest.raises(ValueError, match="The strides .* must match"):
                reset(**operands, epilog_inputs={"bias": different_strides})

        # The replacement keeps the original padded host layout.
        bias = tensor((batch, 2 * m, 1))[:, ::2, :]
        reset(**operands, epilog_inputs={"bias": bias})
        assert_tensors_equal(mm.execute(), a @ b + bias)
