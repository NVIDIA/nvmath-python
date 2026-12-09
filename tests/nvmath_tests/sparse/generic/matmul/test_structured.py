# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for SpMM with a structured 2:4 UST: binary (cuSPARSELt) and regular (codegen).
"""

import numpy as np
import pytest

from nvmath.sparse.generic import Matmul, MatmulBackend, matrix_qualifiers_dtype
from nvmath.sparse.generic.matmulmod import Api
from nvmath.sparse.ust import NamedFormats, Tensor
from nvmath_tests.helpers import requires_cusparselt

from ...utils.common_axes import (
    JIT_AVAILABLE,
    DType,
    Framework,
    OperandPlacement,
    copy_array,
    framework2dtype,
    framework2operand_placement,
)
from ...utils.utils import cusparselt_fp32_hangs, get_custom_stream
from .utils.data_helpers import (
    calculate_reference,
    compare_results,
    create_random_dense_matrix,
    create_random_structured_24_matrix,
    create_zero_dense_matrix,
)

STRUCTURED_24 = NamedFormats.Structured(2, 4)

# cuSPARSELt computes fp32 as TF32, which has 10 mantissa bits.
TF32_TOLERANCE = (2**-10) ** 0.5

# The frameworks and operand placements of the dense operands.
DENSE = [
    (framework, placement)
    for framework in (Framework.numpy, Framework.cupy, Framework.torch)
    if framework in Framework.enabled()
    for placement in framework2operand_placement[framework]
]
DEVICE = [(framework, placement) for framework, placement in DENSE if placement == OperandPlacement.device]
HOST = [(framework, placement) for framework, placement in DENSE if placement == OperandPlacement.host]

# A binary 2:4 UST is dispatched to cuSPARSELt (GPU only), a regular one to code generation.
CASES = [
    (framework, placement, binary)
    for framework, placement in DENSE
    for binary in (True, False)
    if placement == OperandPlacement.device or not binary
]

# The sizes are (m, k, n).
BINARY_DTYPES = [DType.float16, DType.bfloat16, DType.float32]
BINARY_SIZES = [(64, 64, 32), (128, 128, 64)]
# There are no cuSPARSELt restrictions (dtypes, extents) for the code generation.
REGULAR_DTYPES = [DType.float16, DType.float32, DType.float64, DType.complex64]
REGULAR_SIZES = [(4, 4, 1), (7, 12, 5), (64, 36, 9), (128, 128, 64)]


def _param(framework, operand_placement, binary, *extra):
    kind = "binary" if binary else "regular"
    suffix = "".join("-" + (x.name if isinstance(x, DType) else "x".join(map(str, x))) for x in extra)
    return pytest.param(
        framework,
        operand_placement,
        binary,
        *extra,
        id=f"{framework.name}-{operand_placement.name}-{kind}{suffix}",
        marks=requires_cusparselt if binary else (),
    )


CASE_PARAMS = [_param(*case) for case in CASES]
SPMM_PARAMS = [
    _param(framework, placement, binary, dtype, size)
    for framework, placement, binary in CASES
    for dtype in (BINARY_DTYPES if binary else REGULAR_DTYPES)
    if dtype in framework2dtype[framework]
    for size in (BINARY_SIZES if binary else REGULAR_SIZES)
]


def _defaults(binary):
    """The dtype and the size (m, k, n) for the tests that are not about those."""
    return (DType.float16, (128, 128, 64)) if binary else (DType.float32, (64, 64, 16))


def _operands(framework, operand_placement, dtype, size, binary, seed=0, zero_c=False, zero_fraction=0.0):
    """
    The dense A, B, and C, and the 2:4 UST for A. The binary conversion prunes A in place,
    so the zero fraction applies to the regular UST only.
    """
    m, k, n = size
    args = {"framework": framework, "operand_placement": operand_placement, "dtype": dtype}
    signed = {"lo": -1.0, "hi": 1.0}
    if binary:
        A = create_random_dense_matrix(rows=m, cols=k, seed=3 * seed, **args, **signed)
        A_u = Tensor.from_package(A).convert(tensor_format=STRUCTURED_24, binary=True)
    else:
        A = create_random_structured_24_matrix(rows=m, cols=k, seed=3 * seed, zero_fraction=zero_fraction, **args, **signed)
        A_u = Tensor.from_package(A).convert(tensor_format=STRUCTURED_24)
    B = create_random_dense_matrix(rows=k, cols=n, seed=3 * seed + 1, **args, **signed)
    if zero_c:
        C = create_zero_dense_matrix(rows=m, cols=n, **args)
    else:
        C = create_random_dense_matrix(rows=m, cols=n, seed=3 * seed + 2, **args, **signed)
    return A, B, C, A_u


def _matmul(A_u, B, C, **kwargs):
    return Matmul(A_u, Tensor.from_package(B), Tensor.from_package(C), **kwargs)


def _compare(result, reference, dtype, binary):
    tolerance = TF32_TOLERANCE if binary and dtype == DType.float32 else None
    compare_results(result, reference, dtype, rtol=tolerance, atol=tolerance)


# Binary and regular 2:4 UST.


@pytest.mark.parametrize("framework, operand_placement, binary, dtype, size", SPMM_PARAMS)
def test_spmm(framework, operand_placement, binary, dtype, size):
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, binary)
    assert A_u._is_binary_24 == binary

    if cusparselt_fp32_hangs(binary, dtype):
        with pytest.raises(NotImplementedError, match="hangs in plan initialization"):
            _matmul(A_u, B, C)
        return

    reference = calculate_reference(A, B, C, dtype)

    with _matmul(A_u, B, C) as mm:
        mm.plan()
        assert mm.backend == (MatmulBackend.CUSPARSELT if binary else MatmulBackend.CODEGEN)
        mm.execute()
    _compare(C, reference, dtype, binary)


@pytest.mark.parametrize("unchecked", [False, True])
@pytest.mark.parametrize("framework, operand_placement, binary", CASE_PARAMS)
def test_reset_operands(framework, operand_placement, binary, unchecked):
    dtype, size = _defaults(binary)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, binary, seed=0, zero_c=True)
    reference = calculate_reference(A, B, C, dtype)
    with _matmul(A_u, B, C) as mm:
        mm.plan()
        mm.execute()
        _compare(C, reference, dtype, binary)

        reset = mm.reset_operands_unchecked if unchecked else mm.reset_operands

        # New b and c.
        _, B2, C2, _ = _operands(framework, operand_placement, dtype, size, binary, seed=1, zero_c=True)
        reference = calculate_reference(A, B2, C2, dtype)
        reset(b=Tensor.from_package(B2), c=Tensor.from_package(C2))
        mm.execute()
        _compare(C2, reference, dtype, binary)

        # New a (another 2:4 UST of the same kind) and c.
        A3, _, C3, A3_u = _operands(framework, operand_placement, dtype, size, binary, seed=2, zero_c=True)
        reference = calculate_reference(A3, B2, C3, dtype)
        reset(a=A3_u, c=Tensor.from_package(C3))
        mm.execute()
        _compare(C3, reference, dtype, binary)


@pytest.mark.parametrize("unchecked", [False, True])
@pytest.mark.parametrize("framework, operand_placement, binary", CASE_PARAMS)
def test_reset_operands_individually(framework, operand_placement, binary, unchecked):
    dtype, size = _defaults(binary)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, binary, seed=0, zero_c=True)
    with _matmul(A_u, B, C) as mm:
        mm.plan()
        reset = mm.reset_operands_unchecked if unchecked else mm.reset_operands

        # Only a (for the regular UST, with groups that have fewer than two nonzeros).
        A2, _, _, A2_u = _operands(framework, operand_placement, dtype, size, binary, seed=1, zero_fraction=0.5)
        reference = calculate_reference(A2, B, C, dtype)
        reset(a=A2_u)
        mm.execute()
        _compare(C, reference, dtype, binary)

        # Only b (c accumulates, since beta defaults to one).
        _, B2, _, _ = _operands(framework, operand_placement, dtype, size, binary, seed=2)
        reference = calculate_reference(A2, B2, C, dtype)
        reset(b=Tensor.from_package(B2))
        mm.execute()
        _compare(C, reference, dtype, binary)

        # Only c.
        C2 = create_zero_dense_matrix(framework, operand_placement, size[0], size[2], dtype)
        reference = calculate_reference(A2, B2, C2, dtype)
        reset(c=Tensor.from_package(C2))
        mm.execute()
        _compare(C2, reference, dtype, binary)


@pytest.mark.parametrize("framework, operand_placement, binary", CASE_PARAMS)
def test_release_and_reset(framework, operand_placement, binary):
    dtype, size = _defaults(binary)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, binary, seed=0, zero_c=True)
    with _matmul(A_u, B, C) as mm:
        mm.plan()
        mm.execute()
        mm.release_operands()
        with pytest.raises(RuntimeError):
            mm.execute()

        A2, B2, C2, A2_u = _operands(framework, operand_placement, dtype, size, binary, seed=3, zero_c=True)
        reference = calculate_reference(A2, B2, C2, dtype)
        mm.reset_operands(a=A2_u, b=Tensor.from_package(B2), c=Tensor.from_package(C2))
        mm.execute()
    _compare(C2, reference, dtype, binary)


@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize("framework, operand_placement", DEVICE)
@requires_cusparselt
def test_reset_kind_mismatch(framework, operand_placement, binary):
    dtype, size = _defaults(binary)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, binary, zero_c=True)
    reference = calculate_reference(A, B, C, dtype)
    with _matmul(A_u, B, C) as mm:
        mm.plan()

        # The other kind of 2:4 UST.
        _, _, _, other_u = _operands(framework, operand_placement, dtype, size, not binary, seed=1)
        with pytest.raises(TypeError, match="binary"):
            mm.reset_operands(a=other_u)

        # The failed reset leaves the operands unchanged.
        mm.execute()
    _compare(C, reference, dtype, binary)


# Binary 2:4 (cuSPARSELt dispatch).


@pytest.mark.parametrize(
    "size", [(16, 16, 8), (16, 16, 16), (32, 16, 8), (32, 16, 16), (32, 32, 16), (32, 32, 32), (32, 32, 64), (64, 64, 8)]
)
@requires_cusparselt
def test_gemm24(size):
    torch = pytest.importorskip("torch")

    m, n, k = size
    A = torch.arange(m * n, dtype=torch.float16, device="cuda").view(m, n)
    B = torch.arange(n * k, dtype=torch.float16, device="cuda").view(n, k)
    C = torch.zeros((m, k), dtype=torch.float16).cuda()

    A_u = Tensor.from_package(A)
    A_u = A_u.convert(tensor_format=NamedFormats.Structured(2, 4), binary=True)
    B_u = Tensor.from_package(B)
    C_u = Tensor.from_package(C)

    with Matmul(A_u, B_u, C_u) as mm:
        mm.plan()
        mm.execute()

    # Note, compute expected result on in-place pruned A.
    E = torch.mm(A, B)

    compare_results(C, E, DType.float16)


@pytest.mark.parametrize("alpha, beta", [(1.0, 0.0), (1.0, 1.0), (2.0, 0.5)])
@pytest.mark.parametrize("framework, operand_placement", DEVICE)
@requires_cusparselt
def test_gemm24_alpha_beta(framework, operand_placement, alpha, beta):
    dtype, size = _defaults(True)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, True)
    reference = calculate_reference(A, B, C, dtype, alpha, beta)
    with _matmul(A_u, B, C, alpha=alpha, beta=beta) as mm:
        mm.plan()
        assert mm.api == Api.MM_24
        mm.execute()
    _compare(C, reference, dtype, True)


@pytest.mark.parametrize("framework, operand_placement", DEVICE)
@requires_cusparselt
def test_gemm24_replan(framework, operand_placement):
    dtype, size = _defaults(True)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, True, zero_c=True)
    reference = calculate_reference(A, B, C, dtype)
    with _matmul(A_u, B, C) as mm:
        mm.plan()
        mm.plan()  # the cuSPARSELt plan is reused
        mm.execute()
    _compare(C, reference, dtype, True)


@pytest.mark.parametrize("framework, operand_placement", DEVICE)
@requires_cusparselt
def test_gemm24_stream(framework, operand_placement):
    dtype, size = _defaults(True)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, True, zero_c=True)
    reference = calculate_reference(A, B, C, dtype)
    stream = get_custom_stream(framework)
    stream_arg = stream.cuda_stream if framework == Framework.torch else stream
    with _matmul(A_u, B, C) as mm:
        mm.plan(stream=stream_arg)
        mm.execute(stream=stream_arg)
    stream.synchronize()
    _compare(C, reference, dtype, True)


@requires_cusparselt
def test_gemm24_transposed_b():
    pytest.importorskip("torch")

    dtype, size = _defaults(True)
    A, B, C, A_u = _operands(Framework.torch, OperandPlacement.device, dtype, size, True, zero_c=True)
    reference = calculate_reference(A, B, C, dtype)
    Bt = B.t().contiguous()  # (n x k), used transposed
    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[1]["is_transpose"] = True
    with _matmul(A_u, Bt, C, qualifiers=qualifiers) as mm:
        mm.plan()
        mm.execute()
    _compare(C, reference, dtype, True)


@pytest.mark.parametrize("framework, operand_placement", DEVICE)
@requires_cusparselt
def test_gemm24_unsupported(framework, operand_placement):
    dtype, size = _defaults(True)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, True)

    # The binary data is for a non-transposed A.
    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = True
    with pytest.raises(NotImplementedError, match="transpose"):
        _matmul(A_u, B, C, qualifiers=qualifiers)

    # No codegen path for the binary data.
    with pytest.raises(NotImplementedError), _matmul(A_u, B, C, options={"codegen": True}) as mm:
        mm.plan()


@pytest.mark.parametrize("framework, operand_placement", DEVICE)
@requires_cusparselt
def test_gemm24_reset_alpha_beta(framework, operand_placement):
    dtype, size = _defaults(True)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, True)
    C0 = copy_array(C)
    first = calculate_reference(A, B, C, dtype, alpha=1.0, beta=0.0)
    second = calculate_reference(A, B, C, dtype, alpha=2.0, beta=0.5)
    with _matmul(A_u, B, C, alpha=1.0, beta=0.0) as mm:
        mm.plan()
        mm.execute()
        _compare(C, first, dtype, True)

        C[...] = C0
        mm.reset_operands(alpha=2.0, beta=0.5)
        mm.execute()
        _compare(C, second, dtype, True)


@requires_cusparselt
def test_gemm24_reset_old_operand_freed():
    torch = pytest.importorskip("torch")

    dtype, size = _defaults(True)
    device = OperandPlacement.device
    A, B, C, A_u = _operands(Framework.torch, device, dtype, size, True, seed=0, zero_c=True)
    A2, _, _, A2_u = _operands(Framework.torch, device, dtype, size, True, seed=1)
    reference = calculate_reference(A2, B, C, dtype)
    with _matmul(A_u, B, C) as mm:
        mm.plan()
        mm.reset_operands(a=A2_u)

        # Free the old a and overwrite its memory.
        del A_u, A
        torch.cuda.empty_cache()
        junk = [torch.full((8192,), 255, dtype=torch.uint8, device="cuda") for _ in range(256)]
        mm.execute()
        del junk
    _compare(C, reference, dtype, True)


@pytest.mark.parametrize("framework, operand_placement", DEVICE)
@requires_cusparselt
def test_gemm24_reset_shape_dtype_mismatch(framework, operand_placement):
    dtype, size = _defaults(True)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, True, zero_c=True)
    reference = calculate_reference(A, B, C, dtype)
    with _matmul(A_u, B, C) as mm:
        mm.plan()

        _, _, _, shape_u = _operands(framework, operand_placement, dtype, (64, size[1], size[2]), True, seed=1)
        with pytest.raises(TypeError, match="shape"):
            mm.reset_operands(a=shape_u)

        _, _, _, dtype_u = _operands(framework, operand_placement, DType.float32, size, True, seed=2)
        with pytest.raises(TypeError, match="dtype"):
            mm.reset_operands(a=dtype_u)

        # The failed resets leave the operands unchanged.
        mm.execute()
    _compare(C, reference, dtype, True)


@pytest.mark.parametrize("framework, operand_placement", HOST)
def test_gemm24_host_source_unsupported(framework, operand_placement):
    A = create_random_structured_24_matrix(framework, operand_placement, 64, 64, DType.float16, seed=0)

    # The binary data can only be created on the device.
    with pytest.raises(NotImplementedError, match="slow path"):
        Tensor.from_package(A).convert(tensor_format=STRUCTURED_24, binary=True)


@requires_cusparselt
def test_gemm24_mixed_devices_unsupported():
    pytest.importorskip("torch")

    dtype, size = _defaults(True)
    _, B, C, A_u = _operands(Framework.torch, OperandPlacement.device, dtype, size, True)
    with pytest.raises(ValueError, match="same device"):
        _matmul(A_u, B.cpu(), C.cpu())


# Regular 2:4 (codegen).


@pytest.mark.parametrize("framework, operand_placement", DENSE)
@pytest.mark.parametrize("zero_fraction", [0.5, 0.9, 1.0])
def test_structured_codegen_padded_strips(framework, operand_placement, zero_fraction):
    dtype, size = _defaults(False)

    # Groups with fewer than two nonzeros are padded with explicit zeros.
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, False, zero_fraction=zero_fraction)
    reference = calculate_reference(A, B, C, dtype)
    with _matmul(A_u, B, C) as mm:
        mm.plan()
        mm.execute()
    compare_results(C, reference, dtype)


@pytest.mark.skipif(not JIT_AVAILABLE, reason="numba-cuda-mlir is required for this test")
@pytest.mark.parametrize("alpha", [1.0, 2.0, -0.5])
@pytest.mark.parametrize("framework, operand_placement", DENSE)
def test_structured_codegen_alpha(framework, operand_placement, alpha):
    dtype, size = _defaults(False)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, False)
    reference = calculate_reference(A, B, C, dtype, alpha=alpha)
    with _matmul(A_u, B, C, alpha=alpha) as mm:
        mm.plan()
        mm.execute()
    compare_results(C, reference, dtype)


@pytest.mark.parametrize("framework, operand_placement", DENSE)
def test_structured_codegen_beta_unsupported(framework, operand_placement):
    dtype, size = _defaults(False)
    _, B, C, A_u = _operands(framework, operand_placement, dtype, size, False)
    with pytest.raises(NotImplementedError, match="beta"), _matmul(A_u, B, C, beta=0.5) as mm:
        mm.plan()


@pytest.mark.parametrize("framework, operand_placement", DENSE)
def test_structured_codegen_option(framework, operand_placement):
    dtype, size = _defaults(False)
    A, B, C, A_u = _operands(framework, operand_placement, dtype, size, False)
    reference = calculate_reference(A, B, C, dtype)
    with _matmul(A_u, B, C, options={"codegen": True}) as mm:
        mm.plan()
        assert mm.api == Api.CODEGEN
        mm.execute()
    compare_results(C, reference, dtype)


@requires_cusparselt
def test_structured_dispatch_codegen_parity():
    pytest.importorskip("torch")

    # The same 2:4 matrix through cuSPARSELt and codegen.
    dtype, size = DType.float16, (128, 128, 64)
    A, B, C, A_u = _operands(Framework.torch, OperandPlacement.device, dtype, size, False)
    reference = calculate_reference(A, B, C, dtype)
    C_dispatch = copy_array(C)
    A_binary = Tensor.from_package(copy_array(A)).convert(tensor_format=STRUCTURED_24, binary=True)
    with _matmul(A_binary, B, C_dispatch) as mm:
        mm.plan()
        assert mm.api == Api.MM_24
        mm.execute()
    with _matmul(A_u, B, C) as mm:
        mm.plan()
        assert mm.api == Api.CODEGEN
        mm.execute()

    compare_results(C_dispatch, reference, dtype)
    compare_results(C, reference, dtype)
    compare_results(C_dispatch, C, dtype)
