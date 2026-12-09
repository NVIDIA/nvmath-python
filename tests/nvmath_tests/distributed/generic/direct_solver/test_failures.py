# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Runtime failure reporting for distributed :class:`DirectSolver`.

``factorize()`` is always blocking and checks the cross-rank ``info`` before
returning, so a rank-deficient system surfaces as a ``RuntimeError`` at the
``factorize()`` call site (rather than silently producing garbage or deferring
to ``solve()``). A well-posed system returns ``None`` and lets ``solve()``
proceed.
"""

from __future__ import annotations

import pytest

import nvmath.distributed
from nvmath.distributed.distribution import Slab
from nvmath.distributed.linalg import DirectSolver

from .operand_factories import constant_b, nonsingular_a, singular_a
from .params import CHOLESKY_LOWER_SPEC, GLOBAL_N, HAS_CUPY, LU_SPEC, NRANKS

_NRHS = 4

# CPU always available; GPU only when cupy is installed.
_PLACEMENTS: list[tuple[str, str]] = [("numpy", "cpu")]
if HAS_CUPY:
    _PLACEMENTS.append(("cupy", "cuda"))

# One triangle is enough: which half potrf reads has no bearing on how a failure is
# detected or reported.
STRUCTURES = [
    pytest.param(LU_SPEC, id="lu"),
    pytest.param(CHOLESKY_LOWER_SPEC, id="cholesky-lower"),
]


def _make_operands(kind: str, package: str, memory_space: str, structure):
    """Build a row-partitioned (Slab.X) ``(a, b)`` pair. ``kind`` is
    ``"singular"`` (all-zeros A) or ``"nonsingular"`` (identity slab)."""
    ctx = nvmath.distributed.get_context()
    nranks = ctx.process_group.nranks
    rank = ctx.process_group.rank
    device_id = ctx.device_id if memory_space == "cuda" else None
    local = GLOBAL_N // nranks
    triangle = structure.stored_triangle
    factory = singular_a if kind == "singular" else nonsingular_a
    a = factory(local, GLOBAL_N, rank, triangle=triangle, package=package, memory_space=memory_space, device_id=device_id)
    b = constant_b(local, _NRHS, package=package, memory_space=memory_space, device_id=device_id)
    return a, b


@pytest.mark.parametrize("package,memory_space", _PLACEMENTS, ids=[m for _, m in _PLACEMENTS])
@pytest.mark.parametrize("structure", STRUCTURES)
def test_nonsingular_factorize_returns_none(package, memory_space, structure, nvmath_distributed):
    """A well-posed A factorizes successfully; factorize() returns None
    (no result handle) and a subsequent solve() runs."""
    a, b = _make_operands("nonsingular", package, memory_space, structure)
    with DirectSolver(a, b, distributions=[Slab.X, Slab.X], qualifiers=structure.qualifiers) as solver:
        solver.plan()
        assert solver.factorize() is None
        # The factorization is valid, so solve() proceeds without raising.
        solver.solve()


@pytest.mark.parametrize("package,memory_space", _PLACEMENTS, ids=[m for _, m in _PLACEMENTS])
@pytest.mark.parametrize("structure", STRUCTURES)
def test_singular_factorize_raises(package, memory_space, structure, nvmath_distributed):
    """An all-zeros A makes factorize() raise RuntimeError (it is always
    blocking and checks the cross-rank info before returning)."""
    # potrf reports a bad leading minor at any rank count, getrf does not.
    if NRANKS < 2 and not structure.is_cholesky:
        pytest.skip("getrf reports singularity only for nranks >= 2")
    a, b = _make_operands("singular", package, memory_space, structure)
    with DirectSolver(a, b, distributions=[Slab.X, Slab.X], qualifiers=structure.qualifiers) as solver:
        solver.plan()
        with pytest.raises(RuntimeError, match="not positive definite" if structure.is_cholesky else "singular"):
            solver.factorize()


@pytest.mark.parametrize("structure", STRUCTURES)
def test_factorize_after_reset_to_singular_raises(structure, nvmath_distributed):
    """After reset_operands(a=...) to an all-zeros A, the next factorize()
    raises -- the stale (valid) factorization is not reused."""
    # potrf reports a bad leading minor at any rank count, getrf does not.
    if NRANKS < 2 and not structure.is_cholesky:
        pytest.skip("getrf reports singularity only for nranks >= 2")
    a_nonsing, b = _make_operands("nonsingular", "numpy", "cpu", structure)
    with DirectSolver(a_nonsing, b, distributions=[Slab.X, Slab.X], qualifiers=structure.qualifiers) as solver:
        solver.plan()
        assert solver.factorize() is None

        # Switch to an all-zeros A (same shape/dtype/strides -> passes the
        # reset-operands invariant check). reset_operands invalidates the
        # cached factors so the next factorize() runs against the new A.
        a_sing, _ = _make_operands("singular", "numpy", "cpu", structure)
        solver.reset_operands(a=a_sing)

        with pytest.raises(RuntimeError, match="not positive definite" if structure.is_cholesky else "singular"):
            solver.factorize()


@pytest.mark.parametrize("package,memory_space", _PLACEMENTS, ids=[m for _, m in _PLACEMENTS])
def test_negative_definite_a_rejected_only_by_cholesky(package, memory_space, nvmath_distributed):
    """A is ``-I``, the negative identity: symmetric and nonsingular, so getrf factorizes
    it, but negative definite, so potrf rejects it.
    """
    ctx = nvmath.distributed.get_context()
    nranks = ctx.process_group.nranks
    rank = ctx.process_group.rank
    device_id = ctx.device_id if memory_space == "cuda" else None
    local = GLOBAL_N // nranks

    def operands(structure):
        # Fresh operands per solver: the first one binds them in place.
        a = nonsingular_a(
            local,
            GLOBAL_N,
            rank,
            scale=-1.0,
            triangle=structure.stored_triangle,
            package=package,
            memory_space=memory_space,
            device_id=device_id,
        )
        b = constant_b(local, _NRHS, package=package, memory_space=memory_space, device_id=device_id)
        return a, b

    with DirectSolver(*operands(LU_SPEC), distributions=[Slab.X, Slab.X], qualifiers=LU_SPEC.qualifiers) as solver:
        solver.plan()
        assert solver.factorize() is None

    with DirectSolver(
        *operands(CHOLESKY_LOWER_SPEC), distributions=[Slab.X, Slab.X], qualifiers=CHOLESKY_LOWER_SPEC.qualifiers
    ) as solver:
        solver.plan()
        with pytest.raises(RuntimeError, match="not positive definite"):
            solver.factorize()
