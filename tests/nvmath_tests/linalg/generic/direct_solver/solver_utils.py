# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import importlib
import math
from collections.abc import Sequence

import numpy as np

import nvmath
from nvmath.internal import tensor_wrapper
from nvmath.internal.utils import infer_object_package

from ....helpers import sequence_aware
from ...utils import sample_matrix, to_numpy


@sequence_aware()
def check_rhs_solution_consistency(x, y):
    x_wrapped = tensor_wrapper.wrap_operand(x)
    y_wrapped = tensor_wrapper.wrap_operand(y)

    assert x_wrapped.name == y_wrapped.name, "The packages of the operands must be the same"
    assert x_wrapped.device_id == y_wrapped.device_id, "The device ids of the operands must be the same"
    assert x_wrapped.dtype == y_wrapped.dtype, "The dtypes of the operands must be the same"
    assert x_wrapped.shape == y_wrapped.shape, "The shapes of the operands must be the same"


#: Upper bound on the normwise backward error, in units of machine epsilon. This is the
#: criterion cuSOLVER and the LAPACK test suite use; it does not depend on the condition
#: number of A, only on the growth factor of the factorization.
BACKWARD_ERROR_THRESHOLD = 45


def assert_backward_stable(a, b, x, threshold=BACKWARD_ERROR_THRESHOLD):
    """Check ``||b - a @ x||_1 / (||a||_1 * ||x||_1 * eps) < threshold`` for each RHS.

    The residual is evaluated in double precision on the host so that rounding in the
    check itself does not count against the solver. Leading batch dimensions are allowed.
    """
    eps = np.finfo(to_numpy(x).dtype).eps
    wide = np.complex128 if np.iscomplexobj(to_numpy(a)) else np.float64
    a, b, x = (to_numpy(t).astype(wide) for t in (a, b, x))
    if b.ndim == a.ndim - 1:
        b, x = b[..., None], x[..., None]

    a_norm = np.linalg.norm(a, ord=1, axis=(-2, -1))[..., None]
    residual_norm = np.abs(b - a @ x).sum(axis=-2)
    x_norm = np.abs(x).sum(axis=-2)
    backward_error = residual_norm / (a_norm * x_norm * eps)

    worst = np.max(backward_error)
    assert worst < threshold, f"Normwise backward error {worst:.3g} eps exceeds {threshold} eps"


def verify_solution(A, B, x, threshold=BACKWARD_ERROR_THRESHOLD):
    # Make sure the solution x always has the same format as the RHS B
    check_rhs_solution_consistency(B, x)

    if isinstance(A, Sequence):
        # A is explicitly batched
        if isinstance(B, Sequence):
            assert isinstance(x, Sequence), "When B is explicitly batched, the result must be explicitly batched"
            for a, b, xi in zip(A, B, x, strict=True):
                assert_backward_stable(a, b, xi, threshold)
        else:
            # B is implicitly batched
            assert B.ndim >= 3, "When B is implicitly batched, it must be at least 3D"
            B = B.reshape(-1, B.shape[-2], B.shape[-1])
            x = x.reshape(-1, x.shape[-2], x.shape[-1])
            assert len(A) == len(B) == len(x), "The batch sizes must match"
            for a, b, xi in zip(A, B, x, strict=True):
                assert_backward_stable(a, b, xi, threshold)
    else:
        if A.ndim == 2:
            # Non-batched A
            assert_backward_stable(A, B, x, threshold)
        else:
            # Implicitly batched A
            if isinstance(B, Sequence):
                # B is explicitly batched
                A = A.reshape(-1, A.shape[-2], A.shape[-1])
                assert len(A) == len(B) == len(x), "The batch sizes must match"
                for a, b, xi in zip(A, B, x, strict=True):
                    assert_backward_stable(a, b, xi, threshold)
            else:
                # B is implicitly batched
                assert_backward_stable(A, B, x, threshold)


def _random_unitary(framework, dtype, n, use_cuda):
    """A random unitary matrix, along with the array package it belongs to."""
    a = sample_matrix(framework, dtype, (n, n), use_cuda)
    if "complex" in dtype:
        a += 1.0j * sample_matrix(framework, dtype, (n, n), use_cuda)
    xp = importlib.import_module(infer_object_package(a))
    q, _ = xp.linalg.qr(a)
    return q, xp


def _diag_spectrum(xp, framework, dtype, n, cond, like):
    """A diagonal matrix of singular values spanning the condition number ``cond``."""
    if framework == "torch":
        s = xp.linspace(1.0, 1.0 / cond, n, device=like.device, dtype=like.dtype)
    else:
        s = xp.linspace(1.0, 1.0 / cond, n, dtype=dtype)
    return xp.diag(s)


def make_well_conditioned_matrix(framework, dtype, n, use_cuda, cond=10):
    q0, xp = _random_unitary(framework, dtype, n, use_cuda)
    q1, _ = _random_unitary(framework, dtype, n, use_cuda)
    return q0 @ _diag_spectrum(xp, framework, dtype, n, cond, q0) @ q1.T.conj()


def make_spd_matrix(framework, dtype, n, use_cuda, cond=10):
    """Build a Hermitian positive definite matrix with condition number ``cond``.

    Unlike make_well_conditioned_matrix, which uses two independent unitary factors and
    is therefore general, this reuses one on both sides: ``q @ diag(s) @ q^H`` is
    Hermitian (symmetric for real dtypes) and positive definite for a positive ``s``.
    """
    q, xp = _random_unitary(framework, dtype, n, use_cuda)
    mat = q @ _diag_spectrum(xp, framework, dtype, n, cond, q) @ q.T.conj()
    # Symmetrize to remove the asymmetry left by floating point rounding.
    return (mat + mat.T.conj()) / 2


def make_symmetric_indefinite_matrix(framework, dtype, n, use_cuda, cond=10):
    """Build a symmetric matrix with mixed-sign eigenvalues and condition number ``cond``.

    ``q @ diag(s) @ q^T`` is symmetric for every dtype, because the transpose is plain
    rather than conjugate, and that is what SYTRF factorizes: unlike make_spd_matrix,
    which builds the Hermitian matrix POTRF wants, this stays symmetric for a complex
    dtype. Alternating the sign of ``s`` makes it indefinite, so Cholesky cannot apply.
    """
    q, xp = _random_unitary(framework, dtype, n, use_cuda)
    spectrum = _diag_spectrum(xp, framework, dtype, n, cond, q)
    indices = xp.arange(1, n, 2, device=q.device) if framework == "torch" else xp.arange(1, n, 2)
    spectrum[indices, indices] *= -1
    mat = q @ spectrum @ q.T
    # Symmetrize to remove the asymmetry left by floating point rounding.
    return (mat + mat.T) / 2


@sequence_aware()
def hide_unreferenced_triangle(a, uplo):
    """Return a copy of `a` whose triangle *not* named by `uplo` is filled with NaN.

    A routine that honors `uplo` never reads the opposite triangle. Poisoning it means a
    caller that checks the solution against a clean copy will notice if it does.
    """
    xp = importlib.import_module(infer_object_package(a))
    nan = complex(float("nan"), float("nan")) if "complex" in str(a.dtype) else float("nan")
    return xp.where(uplo.select(xp, a), a, xp.full_like(a, nan))


def create_lhs(framework, dtype, n, use_cuda, batch_shape=None, batch_format=None, make_matrix=make_well_conditioned_matrix):
    if batch_format == "explicit":
        batch_count = math.prod(batch_shape)
        return [make_matrix(framework, dtype, n, use_cuda) for _ in range(batch_count)]

    if batch_format is None:
        assert batch_shape is None, "If batch_format is None, batch_shape must be None"
        return make_matrix(framework, dtype, n, use_cuda)
    elif batch_format == "implicit":
        assert batch_shape is not None
        shape = (*batch_shape, n, n)
        n_batch = math.prod(batch_shape)
        a_empty = sample_matrix(framework, dtype, (n_batch, n, n), use_cuda)
        for i in range(n_batch):
            a_empty[i] = make_matrix(framework, dtype, n, use_cuda)
        return a_empty.reshape(shape)
    else:
        raise ValueError(f"Invalid batch format: {batch_format}")


def create_rhs(framework, dtype, n, nrhs, use_cuda, batch_shape=None, batch_format=None):
    if batch_format == "explicit":
        assert batch_shape is not None
        batch_count = math.prod(batch_shape)
        return [create_rhs(framework, dtype, n, nrhs, use_cuda) for _ in range(batch_count)]

    if batch_format is None:
        assert batch_shape is None, "If batch_format is None, batch_shape must be None"
        if nrhs is None:
            shape = (n,)
        else:
            shape = (n, nrhs)
    elif batch_format == "implicit":
        assert batch_shape is not None
        if nrhs is None:
            nrhs = 1
        shape = (*batch_shape, n, nrhs)
    else:
        raise ValueError(f"Invalid batch format: {batch_format}")
    b = sample_matrix(framework, dtype, shape, use_cuda)
    if "complex" in dtype:
        b += 1.0j * sample_matrix(framework, dtype, shape, use_cuda) * 0.1
    return b


def create_solver_operands(framework, dtype, n, nrhs, use_cuda, batch_shape=None, lhs_batch_format=None, rhs_batch_format=None):
    a = create_lhs(framework, dtype, n, use_cuda, batch_shape=batch_shape, batch_format=lhs_batch_format)
    b = create_rhs(framework, dtype, n, nrhs, use_cuda, batch_shape=batch_shape, batch_format=rhs_batch_format)
    return a, b


def create_solver_operand_pair(
    framework,
    dtype,
    n,
    nrhs,
    use_cuda,
    *,
    batch_shape=None,
    lhs_batch_format=None,
    rhs_batch_format=None,
):
    """Create two compatible operand sets for reset and stateful solver tests."""
    operands0 = create_solver_operands(
        framework,
        dtype,
        n,
        nrhs,
        use_cuda,
        batch_shape=batch_shape,
        lhs_batch_format=lhs_batch_format,
        rhs_batch_format=rhs_batch_format,
    )
    operands1 = create_solver_operands(
        framework,
        dtype,
        n,
        nrhs,
        use_cuda,
        batch_shape=batch_shape,
        lhs_batch_format=lhs_batch_format,
        rhs_batch_format=rhs_batch_format,
    )
    return operands0, operands1


def run_stateful_test(a, b, *, a1=None, b1=None, qualifiers=None):
    with nvmath.linalg.DirectSolver(a, b, qualifiers=qualifiers) as solver:
        solver.plan()
        info = solver.factorize()
        assert isinstance(info, nvmath.linalg.FactorizeInfo)
        x = solver.solve()
        verify_solution(a, b, x)

        if a1 is None:
            if b1 is not None:
                solver.reset_operands(b=b1)
                x1 = solver.solve()
                verify_solution(a, b1, x1)
        else:
            if b1 is not None:
                solver.reset_operands(a=a1, b=b1)
                solver.factorize()
                x1 = solver.solve()
                verify_solution(a1, b1, x1)
            else:
                solver.reset_operands(a=a1)
                solver.factorize()
                x1 = solver.solve()
                verify_solution(a1, b, x1)
