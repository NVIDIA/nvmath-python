# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This set of tests checks matmul's behavior for different kinds of inputs.
"""

import numpy as np
import pytest

from nvmath._utils import LibraryPropertyType
from nvmath.bindings import cublas
from nvmath.bindings import cublasLt as cublaslt
from nvmath.linalg.generic import (
    DiagonalMatrixQualifier,
    GeneralMatrixQualifier,
    HermitianMatrixQualifier,
    MatmulOptions,
    SymmetricMatrixQualifier,
    TriangularMatrixQualifier,
    matmul,
    matrix_qualifiers_dtype,
)

try:
    import cupy as cp
except ModuleNotFoundError:
    cp = None

from nvmath_tests.helpers import skip_if_insufficient_device_memory, skip_if_insufficient_host_memory

from ...utils import assert_tensors_equal, compare_tensors, get_framework, random_torch_complex, sample_matrix, to_numpy
from . import CUBLAS_AVAILABLE, NVPL_AVAILABLE

use_cuda_options = (
    *((True,) if CUBLAS_AVAILABLE else ()),
    *((False,) if NVPL_AVAILABLE else ()),
)


@pytest.mark.parametrize("framework", ("torch", "numpy/cupy"))
@pytest.mark.parametrize("dtype", ("float32", "float64", "complex64", "complex128"))
@pytest.mark.parametrize("with_c", (True, False))
@pytest.mark.parametrize(
    "n,m,k",
    (
        (1, 1, 1),
        (2, 3, 4),
        (3, 2, 1),
        (4, 3, 2),
    ),
)
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_types(framework, dtype, with_c, n, m, k, use_cuda):
    """
    Tests support for different input data types and frameworks.
    """
    try:
        a = sample_matrix(framework, dtype, (n, k), use_cuda)
        b = sample_matrix(framework, dtype, (k, m), use_cuda)
        c = sample_matrix(framework, dtype, (n, m), use_cuda)
    except NotImplementedError as e:
        pytest.skip(f"Unable to generate sample matrix: {str(e)}")

    if with_c:
        result = matmul(a, b, c, alpha=0.5, beta=0.3)
        reference = 0.5 * to_numpy(a) @ to_numpy(b) + 0.3 * to_numpy(c)
    else:
        result = matmul(a, b, alpha=0.6)
        reference = 0.6 * to_numpy(a) @ to_numpy(b)

    assert_tensors_equal(result, reference)


@pytest.mark.parametrize("with_c", (True, False))
@pytest.mark.parametrize("n", (1, 8, 64, 100, 200, 300))
@pytest.mark.parametrize("m", (1, 8, 64, 100, 200, 300))
@pytest.mark.parametrize("k", (1, 8, 64, 100, 200, 300))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_shapes(with_c, n, m, k, use_cuda):
    """
    Tests support for different input data shapes
    """
    try:
        a = sample_matrix("numpy/cupy", "float64", (n, k), use_cuda=use_cuda)
        b = sample_matrix("numpy/cupy", "float64", (k, m), use_cuda=use_cuda)
        c = sample_matrix("numpy/cupy", "float64", (n, m), use_cuda=use_cuda)
    except NotImplementedError as e:
        pytest.skip(f"Unable to generate sample matrix: {str(e)}")

    if with_c:
        result = matmul(a, b, c, alpha=0.5, beta=0.3)
        reference = 0.5 * to_numpy(a) @ to_numpy(b) + 0.3 * to_numpy(c)
    else:
        result = matmul(a, b, alpha=0.6)
        reference = 0.6 * to_numpy(a) @ to_numpy(b)

    assert_tensors_equal(result, reference)


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="This test requires cuBLAS")
def test_framework_mixing():
    """
    Tests error on inputs from different frameworks.
    """
    a = sample_matrix("torch", "float32", (7, 7), True)
    b = sample_matrix("cupy", "float32", (7, 7), True)
    with pytest.raises(TypeError, match="All tensors must be from the same library"):
        matmul(a, b)


@pytest.mark.skipif(not NVPL_AVAILABLE, reason="This test requires NVPL")
def test_default_alpha():
    """
    Tests if the value of alpha is correct.
    """
    a = sample_matrix("numpy", "float32", (3, 3), False)
    b = sample_matrix("numpy", "float32", (3, 3), False)
    assert compare_tensors(matmul(a, b, alpha=1.0), matmul(a, b))


@pytest.mark.skipif(not NVPL_AVAILABLE, reason="This test requires NVPL")
@pytest.mark.parametrize("a_layout", ("F", "C"))
@pytest.mark.parametrize("b_layout", ("F", "C"))
@pytest.mark.parametrize("c_layout", ("F", "C"))
def test_layouts(a_layout, b_layout, c_layout):
    """
    Tests if matmul works with different layouts.
    """
    a = sample_matrix("numpy", "float32", (3, 4), False)
    b = sample_matrix("numpy", "float32", (4, 5), False)
    c = sample_matrix("numpy", "float32", (3, 5), False)
    if a_layout == "F":
        a = np.asfortranarray(a)
    if b_layout == "F":
        b = np.asfortranarray(b)
    if c_layout == "F":
        c = np.asfortranarray(c)

    assert compare_tensors(matmul(a, b, c, beta=0.2), np.matmul(a, b) + c * 0.2)


@pytest.mark.parametrize(
    "a_batch,b_batch,c_batch,out_batch",
    (
        ((), (), (), ()),
        ((8,), (8,), (8,), (8,)),
        ((3,), (), (), (3,)),
        ((), (4,), (), (4,)),
        ((), (), (5,), (5,)),
        ((6,), (), (6,), (6,)),
        ((), (7,), (7,), (7,)),
        ((10, 20), (10, 20), (10, 20), (10, 20)),
        ((4, 3, 2), (4, 3, 2), (4, 3, 2), (4, 3, 2)),
    ),
)
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_batching_implicit(a_batch, b_batch, c_batch, out_batch, use_cuda):
    """
    Tests if matmul works with different batch sizes.
    """
    matrix_shape = (7, 7)

    def sample_batch(batch_shape):
        return sample_matrix("numpy/cupy", "float32", (*batch_shape, *matrix_shape), use_cuda=use_cuda)

    a = sample_batch(a_batch)
    b = sample_batch(b_batch)
    c = sample_batch(c_batch)

    result = matmul(a, b, c, beta=1)
    assert result.shape == (*out_batch, *matrix_shape)
    assert_tensors_equal(result, a @ b + c)


@pytest.mark.skip(
    reason="TODO: Generic and advanced shape promotion rules are different because advanced supports broadcasting C."
)
@pytest.mark.parametrize("c_desc", (None, "M1", "MN"))
@pytest.mark.parametrize("b_desc", ("K", "KN"))
@pytest.mark.parametrize("a_desc", ("K", "MK"))
@pytest.mark.parametrize("a_t", (True, False))
@pytest.mark.parametrize("b_t", (True, False))
@pytest.mark.parametrize("c_t", (True, False))
@pytest.mark.parametrize("framework", ("numpy/cupy", "torch"))
@pytest.mark.parametrize("M,N,K", ((2, 3, 5),))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_shape_promotion(a_desc, b_desc, c_desc, a_t, b_t, c_t, M, N, K, framework, use_cuda):
    """
    Test shape promotion rules for 1D inputs
    """

    if "M" not in a_desc:
        M = 1
    if "N" not in b_desc:
        N = 1

    def unpack_shape(shape_desc):
        if shape_desc is None:
            return None
        shape_map = {
            "N": N,
            "M": M,
            "K": K,
            "1": 1,
        }
        return tuple(shape_map[c] for c in shape_desc)

    a_shape, b_shape, c_shape = unpack_shape(a_desc), unpack_shape(b_desc), unpack_shape(c_desc)

    def make_matrix(shape, transposed):
        if transposed:
            return sample_matrix(framework, "float32", tuple(reversed(shape)), use_cuda=use_cuda).T
        else:
            return sample_matrix(framework, "float32", shape, use_cuda=use_cuda)

    a = make_matrix(a_shape, a_t)
    b = make_matrix(b_shape, b_t)
    if c_desc:
        c = make_matrix(c_shape, c_t)
        with_c = True
    else:
        c = None
        with_c = False

    a_promoted, b_promoted, c_promoted = a, b, c

    if len(a_shape) == 1:
        # If argument a is 1-D, it is promoted to a matrix by prefixing 1 to its dimensions.
        a_promoted = a_promoted.reshape(1, a_shape[0])

    if len(b_shape) == 1:
        # If argument b is 1-D, it is promoted to a matrix by appending 1 to its dimensions.
        b_promoted = b_promoted.reshape(b_shape[0], 1)

    if with_c and len(c_shape) == 1:
        c_promoted = c_promoted.reshape(c_shape[0], 1)

    if with_c and c_promoted.shape[-1] == 1:
        # If a vector is provided or N = 1, the columns of c are broadcast for the addition.
        c_promoted = get_framework(c_promoted).stack([c_promoted[..., 0]] * N, -1)

    alpha = 0.12
    beta = 0.34 if with_c else None
    result = matmul(a, b, c=c, alpha=alpha, beta=beta)
    reference = matmul(a_promoted, b_promoted, c=c_promoted, alpha=alpha, beta=beta)

    if len(a_shape) == 1:
        assert reference.shape[-2] == 1
        reference = reference.reshape((*reference.shape[:-2], reference.shape[-1]))

    if len(b_shape) == 1:
        assert reference.shape[-1] == 1
        reference = reference.reshape(reference.shape[:-1])

    assert_tensors_equal(result, reference)


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="This test requires cuBLAS")
@pytest.mark.parametrize(
    "slices",
    (
        ((1, 2), (1, 1), (1, 1)),
        ((1, 1), (1, 3), (1, 1)),
        ((1, 1), (1, 1), (1, 4)),
        ((1, 2), (1, 2), (1, 2)),
        ((2, 3), (4, 5), (6, 7)),
    ),
)
def test_sliced_unsupported(slices):
    """
    Tests if unsupported strided matrices are rejected with appropriate error message.
    (Unsupported strides are the ones with no stride equal to 1)
    """
    (a_step_x, a_step_y), (b_step_x, b_step_y), (c_step_x, c_step_y) = slices

    a = sample_matrix("numpy/cupy", "float32", (a_step_x * 3, a_step_y * 4), True)[::a_step_x, ::a_step_y]
    b = sample_matrix("numpy/cupy", "float32", (b_step_x * 4, b_step_y * 5), True)[::b_step_x, ::b_step_y]
    c = sample_matrix("numpy/cupy", "float32", (c_step_x * 3, c_step_y * 5), True)[::c_step_x, ::c_step_y]

    with pytest.raises(ValueError, match="Unsupported layout."):
        matmul(a, b, c, beta=0.2)


@pytest.mark.parametrize(
    "slices",
    (
        ((2, 1), (1, 1), (1, 1)),
        ((1, 1), (3, 1), (1, 1)),
        ((1, 1), (1, 1), (4, 1)),
        ((2, 1), (2, 1), (2, 1)),
    ),
)
@pytest.mark.parametrize("framework", ("torch", "numpy/cupy"))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_sliced(slices, framework, use_cuda):
    """
    Tests if strided tensors work correctly
    """
    (a_step_x, a_step_y), (b_step_x, b_step_y), (c_step_x, c_step_y) = slices

    a = sample_matrix(framework, "float32", (a_step_x * 3, a_step_y * 4), use_cuda)[::a_step_x, ::a_step_y]
    b = sample_matrix(framework, "float32", (b_step_x * 4, b_step_y * 5), use_cuda)[::b_step_x, ::b_step_y]
    c = sample_matrix(framework, "float32", (c_step_x * 3, c_step_y * 5), use_cuda)[::c_step_x, ::c_step_y]

    assert_tensors_equal(matmul(a, b, c, beta=0.2), a @ b + 0.2 * c)


@pytest.mark.parametrize(
    "slices",
    (
        ((2, 1), (1, 1), (1, 1)),
        ((1, 1), (3, 1), (1, 1)),
        ((1, 1), (1, 1), (4, 1)),
        ((2, 1), (2, 1), (2, 1)),
    ),
)
@pytest.mark.parametrize("framework", ("torch", "numpy/cupy"))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_sliced_batched(slices, framework, use_cuda):
    """
    Tests if strided tensors work correctly
    """
    (a_step_x, a_step_y), (b_step_x, b_step_y), (c_step_x, c_step_y) = slices
    batch = 8

    a = sample_matrix(framework, "float32", (batch, a_step_x * 3, a_step_y * 4), use_cuda)[1::2, ::a_step_x, ::a_step_y]
    b = sample_matrix(framework, "float32", (batch, b_step_x * 4, b_step_y * 5), use_cuda)[1::2, ::b_step_x, ::b_step_y]
    c = sample_matrix(framework, "float32", (batch, c_step_x * 3, c_step_y * 5), use_cuda)[1::2, ::c_step_x, ::c_step_y]

    assert_tensors_equal(matmul(a, b, c, beta=0.2), a @ b + 0.2 * c)


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="This test requires cuBLAS")
@pytest.mark.xfail(
    reason="Batch axis order check considers the arbitrary strides of singleton batch axes.", raises=ValueError, strict=True
)
def test_singleton_batch_axis_mismatched_strides():
    """
    Operands with the same batch layout but different strides on a singleton batch axis
    should be accepted.
    """
    batch, m, n, k = 4, 3, 5, 2
    a = sample_matrix("torch", "float32", (batch, m, k), True)
    b = sample_matrix("torch", "float32", (batch, k, n), True)

    # Singleton batch axis with stride 0 for A and the default stride (batch * k * n) for B.
    a_singleton = a.as_strided((1, batch, m, k), (0, *a.stride()))
    b_singleton = b.unsqueeze(0)
    assert a_singleton.stride()[0] != b_singleton.stride()[0]

    assert_tensors_equal(matmul(a_singleton, b_singleton), a_singleton @ b_singleton)


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="This test requires cuBLAS")
def test_sliced_m1_n1():
    """
    Tests M=1 and N=1, strides are not 1
    """
    a_m1 = sample_matrix("cupy", "float32", (10, 20), True)[2:3, ::2]  # A is [1, 10] with strides [20, 2].
    b_n1 = sample_matrix("cupy", "float32", (15, 20), True).T[::2, 2:3]  # B is [10, 1] with strides [2, 20]

    result = matmul(a_m1, b_n1)
    assert_tensors_equal(result, a_m1 @ b_n1)


@pytest.mark.parametrize("a_conj", (True, False))
@pytest.mark.parametrize("b_conj", (True, False))
@pytest.mark.parametrize("framework", ("torch", "numpy/cupy"))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_conjugate_qualifiers(a_conj, b_conj, framework, use_cuda):
    """
    Test if is_conjugate qualifiers work correctly
    """
    a = random_torch_complex((8, 7), use_cuda, a_conj)
    b = random_torch_complex((7, 11), use_cuda, b_conj)
    c = random_torch_complex((8, 11), use_cuda)

    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[:] = GeneralMatrixQualifier.create()
    qualifiers[0]["conjugate"] = a_conj
    qualifiers[1]["conjugate"] = b_conj

    r = matmul(a, b, c=c, beta=1.0, qualifiers=qualifiers)

    if a_conj:
        a = a.conj()
    if b_conj:
        b = b.conj()
    assert_tensors_equal(r, a @ b + c)


@pytest.mark.parametrize("a_conj", (True, False))
@pytest.mark.parametrize("b_conj", (True, False))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_conjugate_torch_auto(a_conj, b_conj, use_cuda):
    """
    Test if conjugate flag of torch tensors is interpreted correctly
    """

    a = random_torch_complex((8, 7), use_cuda, a_conj)
    b = random_torch_complex((7, 11), use_cuda, b_conj)
    c = random_torch_complex((8, 11), use_cuda)

    if a_conj:
        a = a.conj()
    if b_conj:
        b = b.conj()

    r = matmul(a, b, c=c, beta=1.0)
    assert_tensors_equal(r, a @ b + c)


@pytest.mark.parametrize(
    "a_cuda,b_cuda,c_cuda",
    (
        (True, True, False),
        (True, False, True),
        (False, True, True),
        (False, False, True),
        (False, True, False),
        (True, False, False),
    ),
)
def test_device_mismatch(a_cuda, b_cuda, c_cuda):
    """
    Tests if a proper error is reported when the devices differ.
    """
    assert not (a_cuda == b_cuda == c_cuda)
    a = sample_matrix("torch", "float32", (2, 2), a_cuda)
    b = sample_matrix("torch", "float32", (2, 2), b_cuda)
    c = sample_matrix("torch", "float32", (2, 2), c_cuda)
    with pytest.raises(ValueError, match=r"not on the same device"):
        matmul(a, b, c, beta=0.42)


@pytest.mark.parametrize("framework", ("torch", "numpy/cupy"))
@pytest.mark.parametrize(
    "a_dtype,b_dtype,c_dtype",
    (
        ("float64", "float32", "float64"),
        ("complex64", "complex128", "complex128"),
    ),
)
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_dtype_mismatch(framework, a_dtype, b_dtype, c_dtype, use_cuda):
    """
    Tests if a proper error is reported when the data types differ.
    """
    assert not (a_dtype == b_dtype == c_dtype)
    try:
        a = sample_matrix(framework, a_dtype, (2, 2), use_cuda=use_cuda)
        b = sample_matrix(framework, b_dtype, (2, 2), use_cuda=use_cuda)
        c = sample_matrix(framework, c_dtype, (2, 2), use_cuda=use_cuda)
    except NotImplementedError:
        pytest.skip("Unable to generate matrix of this dtype")
    with pytest.raises(ValueError, match=r"Unsupported combination of dtypes"):
        matmul(a, b, c, beta=1)


def test_shape_mismatch_ab():
    """
    Tests if a proper error is reported when the shapes of A and B do not match
    """
    a = np.zeros((3, 2))
    b = c = np.ones((2, 2))
    # TODO: Align error messages across advanced/generic
    with pytest.raises(ValueError, match=r"dimension|extent"):
        matmul(a, b, c, beta=1)


def test_shape_mismatch_abc():
    """
    Tests if a proper error is reported when the shapes of AB and C do not match
    """
    a = b = np.zeros((3, 3))
    c = np.zeros((4, 4))
    # TODO: Align error messages across advanced/generic
    with pytest.raises(ValueError, match=r"dimension|extent"):
        matmul(a, b, c, beta=1)


def test_missing_beta():
    """
    Tests if a proper error is reported C is provided, but beta is not.
    """
    a = b = c = np.ones((3, 3))
    with pytest.raises(ValueError, match=r"A value for beta must be provided if operand C is provided"):
        matmul(a, b, c)


def test_unsupported_type():
    """
    Tests if a proper error is reported for an unsupported data type.
    """
    a = b = c = np.zeros((2, 2), dtype=np.int64)
    with pytest.raises(ValueError, match=r"^The dtype of operand.*not supported"):
        matmul(a, b, c, beta=1)


@pytest.mark.skip(reason="The generic matmul API does not have a quantization argument.")
def test_unsupported_float8():
    """
    Tests if proper error is reported when FP8 is not supported.
    """
    try:
        import torch
    except:
        pytest.skip("Torch is required for FP8 support test.")

    if not hasattr(torch, "float8_e4m3fn"):
        # Old torch versions don't support float8_e4m3fn at all.
        pytest.skip("torch.float8_e4m3fn is required for FP8 support test.")

    a = torch.zeros((16, 16)).type(torch.float8_e4m3fn).cuda()
    b = torch.zeros((16, 16)).type(torch.float8_e4m3fn).cuda()

    if cublaslt.get_version() < 120800:
        with pytest.raises(ValueError, match=r"FP8 is not supported.*cuBLASLt version 12\.8 or higher is required"):
            matmul(a, b, quantization_scales={"a": 1, "b": 1, "d": 1})
    elif (torch.cuda.get_device_properties(0).major, torch.cuda.get_device_properties(0).minor) < (8, 9):
        with pytest.raises(cublaslt.cuBLASLtError):
            matmul(a, b, quantization_scales={"a": 1, "b": 1, "d": 1})


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="This test requires cuBLAS")
@pytest.mark.parametrize(
    "test_case,expected_error",
    [
        ("not_tileable_a", "batch layout for .* is not tileable"),
        ("not_tileable_b", "batch layout for .* is not tileable"),
        ("batch_shape_mismatch", "Batch dimensions .* and .* are not compatible"),
        ("batch_order_mismatch", "Batch order .* and .* are not compatible"),
        ("c_m_dimension_mismatch", "The 'M' extent must match .* operand A is not equal to .* in operand C."),
        ("c_n_dimension_mismatch", "The 'N' extent must match .* operand B is not equal to .* in operand C."),
        ("c_batch_shape_mismatch", "Batch dimensions .* and .* are not compatible"),
        ("c_batch_order_mismatch", "Batch order .* and .* are not compatible"),
        ("c_not_tileable", "batch layout for .* is not tileable"),
    ],
)
def test_batch_matrix_negative(test_case, expected_error):
    if cp is None:
        pytest.skip("Cupy is required for this test.")
    M, K, N = 3, 4, 5

    matrices = {
        "not_tileable_a": (
            sample_matrix("cupy", "float32", (2, 3, M, K), True)[:, :2, :, :],
            sample_matrix("cupy", "float32", (2, 2, K, N), True),
            None,
        ),
        "not_tileable_b": (
            sample_matrix("cupy", "float32", (2, 2, M, K), True),
            sample_matrix("cupy", "float32", (2, 3, K, N), True)[:, :2, :, :],
            None,
        ),
        "batch_shape_mismatch": (
            sample_matrix("cupy", "float32", (2, M, K), True),
            sample_matrix("cupy", "float32", (3, K, N), True),
            None,
        ),
        "batch_order_mismatch": (
            sample_matrix("cupy", "float32", (2, 3, M, K), True),
            cp.transpose(sample_matrix("cupy", "float32", (3, 2, K, N), True), (1, 0, 2, 3)),
            None,
        ),
        "c_m_dimension_mismatch": (
            sample_matrix("cupy", "float32", (M, K), True),
            sample_matrix("cupy", "float32", (K, N), True),
            sample_matrix("cupy", "float32", (M + 1, N), True),
        ),
        "c_n_dimension_mismatch": (
            sample_matrix("cupy", "float32", (M, K), True),
            sample_matrix("cupy", "float32", (K, N), True),
            sample_matrix("cupy", "float32", (M, N + 1), True),
        ),
        "c_batch_shape_mismatch": (
            sample_matrix("cupy", "float32", (2, 2, M, K), True),
            sample_matrix("cupy", "float32", (2, 2, K, N), True),
            sample_matrix("cupy", "float32", (3, 2, M, N), True),
        ),
        "c_batch_order_mismatch": (
            sample_matrix("cupy", "float32", (2, 3, M, K), True),
            sample_matrix("cupy", "float32", (2, 3, K, N), True),
            cp.transpose(sample_matrix("cupy", "float32", (3, 2, M, N), True), (1, 0, 2, 3)),
        ),
        "c_not_tileable": (
            sample_matrix("cupy", "float32", (2, 2, M, K), True),
            sample_matrix("cupy", "float32", (2, 2, K, N), True),
            sample_matrix("cupy", "float32", (2, 3, M, N), True)[:, :2, :, :],
        ),
    }

    a, b, c = matrices[test_case]

    with pytest.raises(ValueError, match=expected_error):
        if c is None:
            matmul(a, b)
        else:
            matmul(a, b, c, beta=1.0)


def make_matrix(shape, dtype, matrix_type=None, uplo=None, diag=None, use_cuda=False):
    """Create a matrix of specified type in COL order.

    Args:
        shape: Tuple for general matrix, or int for square special matrix.
        dtype: NumPy dtype.
        matrix_type: None/"general", "triangular", "symmetric", or "hermitian".
        uplo: Fill mode for triangular/symmetric/hermitian matrices.
        diag: Diagonal type for triangular matrices.
        use_cuda: If True, return cupy array; if False, return numpy array.
    """
    if isinstance(shape, int):
        shape = (shape, shape)

    a = np.random.rand(*shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * np.random.rand(*shape).astype(dtype)

    if matrix_type is None or matrix_type == "general":
        a = np.asfortranarray(a)
    else:
        # Special matrices require square shape
        assert shape[0] == shape[1], "Special matrices must be square"

        if matrix_type == "triangular":
            if uplo == cublas.FillMode.UPPER:
                a = np.triu(a)
            else:
                a = np.tril(a)
            if diag == cublas.DiagType.UNIT:
                np.fill_diagonal(a, 1.0)
        elif matrix_type == "symmetric":
            a = np.tril(a) + np.triu(a.T, 1)
        elif matrix_type == "hermitian":
            a = 0.5 * (a + np.conj(a.T))

        a = np.asfortranarray(a)

    if use_cuda:
        if cp is None:
            pytest.skip("cupy required for CUDA tests")
        return cp.asarray(a)
    return a


@pytest.mark.parametrize("n", (4, 8))
@pytest.mark.parametrize("m", (4, 8))
@pytest.mark.parametrize("dtype", ("float32", "float64", "complex64", "complex128"))
@pytest.mark.parametrize("uplo", (cublas.FillMode.LOWER, cublas.FillMode.UPPER))
@pytest.mark.parametrize("diag", (cublas.DiagType.NON_UNIT, cublas.DiagType.UNIT))
@pytest.mark.parametrize("is_left_side", (True, False))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_trmm(n, m, dtype, uplo, diag, is_left_side, use_cuda):
    """
    Test triangular matrix multiplication (trmm).
    """
    if not use_cuda:
        pytest.skip("trmm is not currently supported with NVPL.")

    dtype_np = getattr(np, dtype)

    if is_left_side:
        # A: (n, n) triangular, B: (n, m) general -> C: (n, m)
        a = make_matrix(n, dtype_np, "triangular", uplo, diag, use_cuda)
        b = make_matrix((n, m), dtype_np, use_cuda=use_cuda)
        c = make_matrix((n, m), dtype_np, use_cuda=use_cuda)
    else:
        # A: (m, n) general, B: (n, n) triangular -> C: (m, n)
        a = make_matrix((m, n), dtype_np, use_cuda=use_cuda)
        b = make_matrix(n, dtype_np, "triangular", uplo, diag, use_cuda)
        c = make_matrix((m, n), dtype_np, use_cuda=use_cuda)

    qualifiers = np.empty(3, dtype=matrix_qualifiers_dtype)
    if is_left_side:
        qualifiers[0] = TriangularMatrixQualifier.create(uplo=uplo, diag=diag)
        qualifiers[1] = GeneralMatrixQualifier.create()
    else:
        qualifiers[0] = GeneralMatrixQualifier.create()
        qualifiers[1] = TriangularMatrixQualifier.create(uplo=uplo, diag=diag)
    qualifiers[2] = GeneralMatrixQualifier.create()

    result = matmul(a, b, c=c, alpha=1.5, beta=0.0, qualifiers=qualifiers)
    assert_tensors_equal(result, 1.5 * (to_numpy(a) @ to_numpy(b)))


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="cuBLAS is unavailable")
def test_trmm_complex128_single_row():
    """Right-side complex128 TRMM with one row requires cuBLAS 13 or later."""
    a = np.ones((1, 256), dtype=np.complex128, order="F")
    b = np.eye(256, dtype=np.complex128, order="F")
    c = np.zeros((1, 256), dtype=np.complex128, order="F")
    qualifiers = np.empty(3, dtype=matrix_qualifiers_dtype)
    qualifiers[0] = GeneralMatrixQualifier.create()
    qualifiers[1] = TriangularMatrixQualifier.create()
    qualifiers[2] = GeneralMatrixQualifier.create()

    if cublas.get_property(LibraryPropertyType.MAJOR_VERSION) < 13:
        with pytest.raises(ValueError, match="This configuration is unsupported for cuBLAS from CTK <13"):
            matmul(a, b, c=c, beta=0.0, qualifiers=qualifiers, execution="cuda")
    else:
        result = matmul(a, b, c=c, beta=0.0, qualifiers=qualifiers, execution="cuda")
        assert_tensors_equal(result, a @ b)


@pytest.mark.skipif(not CUBLAS_AVAILABLE, reason="cuBLAS is unavailable")
def test_left_diagonal_matmul():
    """Test multiplying a diagonal vector on the left of a general matrix."""
    diagonal = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    general = make_matrix((4, 5), np.float32)
    qualifiers = np.empty(2, dtype=matrix_qualifiers_dtype)
    qualifiers[0] = DiagonalMatrixQualifier.create()
    qualifiers[1] = GeneralMatrixQualifier.create()

    result = matmul(diagonal, general, qualifiers=qualifiers, execution="cuda")

    assert_tensors_equal(result, diagonal[:, None] * general)


@pytest.mark.parametrize("n", (4, 8))
@pytest.mark.parametrize("m", (4, 8))
@pytest.mark.parametrize(
    "dtype,matrix_type",
    [
        ("float32", "symmetric"),
        ("float64", "symmetric"),
        ("complex64", "hermitian"),
        ("complex128", "hermitian"),
    ],
)
@pytest.mark.parametrize("uplo", (cublas.FillMode.LOWER, cublas.FillMode.UPPER))
@pytest.mark.parametrize("is_left_side", (True, False))
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_symm_hemm(n, m, dtype, matrix_type, uplo, is_left_side, use_cuda):
    """
    Test symmetric/Hermitian matrix multiplication (symm/hemm).
    """
    dtype_np = getattr(np, dtype)
    is_complex = np.issubdtype(dtype_np, np.complexfloating)

    if is_left_side:
        # Special matrix on left: (n, n) @ (n, m) -> (n, m)
        a = make_matrix(n, dtype_np, matrix_type, uplo, use_cuda=use_cuda)
        b = make_matrix((n, m), dtype_np, use_cuda=use_cuda)
        c = make_matrix((n, m), dtype_np, use_cuda=use_cuda)
    else:
        # Special matrix on right: (m, n) @ (n, n) -> (m, n)
        a = make_matrix((m, n), dtype_np, use_cuda=use_cuda)
        b = make_matrix(n, dtype_np, matrix_type, uplo, use_cuda=use_cuda)
        c = make_matrix((m, n), dtype_np, use_cuda=use_cuda)

    qualifiers = np.empty(3, dtype=matrix_qualifiers_dtype)
    QualifierClass = HermitianMatrixQualifier if matrix_type == "hermitian" else SymmetricMatrixQualifier
    if is_left_side:
        qualifiers[0] = QualifierClass.create(uplo=uplo)
        qualifiers[1] = GeneralMatrixQualifier.create()
    else:
        qualifiers[0] = GeneralMatrixQualifier.create()
        qualifiers[1] = QualifierClass.create(uplo=uplo)
    qualifiers[2] = GeneralMatrixQualifier.create()

    alpha = (0.5 + 0.1j) if is_complex else 0.5
    beta = (0.3 + 0.2j) if is_complex else 0.3

    result = matmul(a, b, c=c, alpha=alpha, beta=beta, qualifiers=qualifiers)
    assert_tensors_equal(result, alpha * (to_numpy(a) @ to_numpy(b)) + beta * to_numpy(c))


@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_hemm_transpose_not_supported(use_cuda):
    """
    Test that Hermitian matrix with ROW order (which triggers transpose) raises error.
    """
    n, m = 4, 6
    dtype = np.complex64

    # Create Hermitian matrix in COL order (numpy), then convert to ROW order
    # to trigger transpose
    a_col = make_matrix(n, dtype, "hermitian", cublas.FillMode.LOWER, use_cuda=False)
    a_row = np.ascontiguousarray(a_col)  # Convert to ROW order
    if use_cuda:
        if cp is None:
            pytest.skip("cupy required for CUDA tests")
        a = cp.asarray(a_row)
    else:
        a = a_row
    b = make_matrix((n, m), dtype, use_cuda=use_cuda)
    c = make_matrix((n, m), dtype, use_cuda=use_cuda)

    qualifiers = np.empty(3, dtype=matrix_qualifiers_dtype)
    qualifiers[0] = HermitianMatrixQualifier.create(uplo=cublas.FillMode.LOWER)
    qualifiers[1] = GeneralMatrixQualifier.create()
    qualifiers[2] = GeneralMatrixQualifier.create()

    with pytest.raises(ValueError, match="Transpose on operand A is not supported"):
        matmul(a, b, c=c, alpha=1.0, beta=0.0, qualifiers=qualifiers)


INT32_MAX = np.iinfo(np.int32).max
ILP64_EXTENT = INT32_MAX + 1

ILP64_STRIDE_ATTRIBUTES = ("lda", "ldb", "ldc", "batch_stride")
ILP64_EXTENT_ATTRIBUTES = ("m", "n", "k", "batch_count")


@pytest.mark.parametrize("attribute", ILP64_EXTENT_ATTRIBUTES + ILP64_STRIDE_ATTRIBUTES)
@pytest.mark.parametrize("use_cuda", use_cuda_options)
def test_ilp64_auto_switch(attribute, use_cuda):
    """
    Tests that matmul automatically switches to the ILP64 interface.
    """
    n = ILP64_EXTENT
    buffers = 1 if attribute in ILP64_STRIDE_ATTRIBUTES else 2
    # batch_count: the batched matmul can allocate workspace proportional to the
    # batch size in addition to the input and output buffers, so require extra headroom.
    if attribute == "batch_count":
        buffers += 1
    required_bytes = buffers * n * np.dtype(np.float32).itemsize

    if use_cuda:
        if cp is None:
            pytest.skip("cupy required for CUDA tests")
        skip_if_insufficient_device_memory(required_bytes)
        xp = cp
    else:
        if attribute == "batch_count":
            # MKL needs three pointer arrays in addition to the input and output.
            required_bytes = n * (2 * np.dtype(np.float32).itemsize + 3 * np.dtype(np.intp).itemsize)
        skip_if_insufficient_host_memory(required_bytes)
        xp = np

    if attribute in ("m", "n", "batch_count"):
        # 2.0 sits at the last element of the oversized operand, which only a 64-bit index
        # can reach; every other element is zero. batch_count is by far the slowest case,
        # since the work is proportional to the quantity being pushed past the limit.
        shape = {"m": (n, 1), "n": (1, n), "batch_count": (n, 1, 1)}[attribute]
        big = xp.zeros(shape, dtype=xp.float32)
        flat = big.reshape(-1)
        flat[0], flat[n - 1] = 1.0, 2.0
        small = xp.asarray([[3.0]], dtype=xp.float32)
        a, b = (small, big) if attribute == "n" else (big, small)

        result = matmul(a, b).reshape(-1)

        assert float(result[0]) == 3.0
        assert float(result[n - 1]) == 6.0
        assert int(xp.count_nonzero(result)) == 2
    elif attribute == "k":
        a = xp.zeros((1, n), dtype=xp.float32)
        b = xp.zeros((n, 1), dtype=xp.float32)
        a[0, 0], a[0, n - 1] = 1.0, 2.0
        b[0, 0], b[n - 1, 0] = 5.0, 7.0

        # 1 * 5 from the first term, plus 2 * 7 from the term past the 32-bit limit.
        assert float(matmul(a, b)[0, 0]) == 19.0
    else:
        # as_strided gives an operand a leading dimension or batch stride past the 32-bit
        # limit without allocating the rectangle a plain slice would need. Every offset the
        # view addresses lies inside base, so it is safe to read and write.
        batched = attribute == "batch_stride"
        shape = (2, 2, 2) if batched else (2, 2)
        element_strides = (n, 2, 1) if batched else (n, 1)
        base = xp.zeros(n + 4, dtype=xp.float32)
        strided = xp.lib.stride_tricks.as_strided(
            base, shape=shape, strides=tuple(stride * base.itemsize for stride in element_strides)
        )
        strided[...] = xp.arange(1, 1 + strided.size, dtype=xp.float32).reshape(shape)
        assert strided.strides[0] // strided.itemsize > INT32_MAX

        dense = xp.arange(9, 9 + strided.size, dtype=xp.float32).reshape(shape)
        a, b = (dense, strided) if attribute == "ldb" else (strided, dense)
        kwargs, addend = {}, 0.0
        if attribute == "ldc":
            # With the default inplace=False, C is copied into a freshly allocated
            # contiguous result buffer and its leading dimension never reaches BLAS.
            # inplace=True makes C the output, so ldc is the quantity under test.
            a, b = dense, dense
            kwargs = {"c": strided, "beta": 1.0, "options": MatmulOptions(inplace=True)}
            addend = to_numpy(strided)
        expected = to_numpy(a) @ to_numpy(b) + addend

        assert_tensors_equal(matmul(a, b, **kwargs), expected)
