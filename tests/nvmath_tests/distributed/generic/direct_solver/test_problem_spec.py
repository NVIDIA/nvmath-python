# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for the leaf-only distribution helpers in ``_problem_spec``.

:class:`TestDistributionContract` covers the contract documented in
``_problem_spec``'s "Distribution contract" comment block: every
``(operand_shape_ndim, distribution_ndim)`` combination listed there
has a matching test below. Keep them aligned -- if the contract
changes, update the matching test here (and vice versa).

:class:`TestReducerWidens1dDistributions` covers the same contract, but through
``_op_spec_reducer`` rather than one helper at a time, since some rows only break
once the reduction that follows the leaf helpers runs.

The helpers are generic over an op's operand set, so the contract is written in
terms of the ``promotable`` trait rather than particular operands. These tests
instantiate it with :class:`DirectSolver`'s pair, where ``A`` is the
non-promotable operand (always 2-D) and ``b`` the promotable one (1-D as
single-RHS shorthand, otherwise 2-D).
"""

from __future__ import annotations

import pytest

import nvmath.distributed
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid, Slab
from nvmath.distributed.linalg.generic._problem_spec import (
    ReducibleProblemSpec,
    _leaf_check_distribution_ndim,
    _leaf_promote_1d_operands_and_widen_1d_distributions,
    _op_spec_reducer,
)

_GLOBAL_N = 16

# The operand names and traits ``DirectSolver`` declares on its ``OperandInput``s, in
# the order it declares them. The spec is positional, so ``_A`` / ``_B`` name the
# operands (that is what the helpers' messages quote) while ``_A_IDX`` / ``_B_IDX``
# are the positions every per-operand sequence below is built and read in.
_A, _B = "a", "b"
_A_IDX, _B_IDX = 0, 1
_NDIM_ALLOWED: list[tuple[int, ...]] = [(2,), (1, 2)]
_PROMOTABLE: list[bool] = [False, True]


def _make_spec(*, a_shape, b_shape, dist_a, dist_b, rank=0, nranks=1):
    """Construct a leaf ``ReducibleProblemSpec`` carrying just enough
    state for the two helpers under test. Other leaf checks
    (dtypes, layout, placement) read disjoint fields and aren't exercised
    here, so we fill them with valid placeholders. ``options`` is None, which
    the spec accepts to mean "skip the options cross-check" -- no helper below
    reads it.
    """
    return ReducibleProblemSpec(
        operand_names=(_A, _B),
        # Fresh per-operand lists on every call: the helpers under test rewrite
        # entries (and the inner shape lists) in place.
        ndim_allowed=list(_NDIM_ALLOWED),
        promotable=list(_PROMOTABLE),
        shapes=[list(a_shape), list(b_shape)],
        dtypes=["float64", "float64"],
        packages=["numpy", "numpy"],
        memory_spaces=["cpu", "cpu"],
        distributions=[dist_a, dist_b],
        options=None,
        nranks=nranks,
        is_leaf=True,
        is_F=[True, True],
        device_ids=["cpu", "cpu"],
        runtime_device_id=-1,
        rank=rank,
    )


def _blockcyclic2d(nprow, npcol, *, mb=4, nb=4, layout=ProcessGrid.Layout.COL_MAJOR, first_process=(0, 0)):
    pg = ProcessGrid(shape=(nprow, npcol), layout=layout)
    return BlockCyclic(pg, block_sizes=(mb, nb), first_process=first_process)


def _blockcyclic1d(nprow, *, mb=4, first_process=(0,)):
    pg = ProcessGrid(shape=(nprow,))
    return BlockCyclic(pg, block_sizes=(mb,), first_process=first_process)


def _convert(spec):
    """Stand in for the conversion the op's resolve step runs once the reduction has
    recovered the global shape. The contract table describes the converted form, so the
    tests below reproduce that step rather than stopping at the leaf helpers.
    """
    for i in range(len(spec.operand_names)):
        spec.distributions[i] = spec.distributions[i].to(BlockCyclic, ndim=2)


class TestDistributionContract:
    """
    Covers the contract documented in ``_problem_spec``'s
    "Distribution contract" comment block.
    """

    def test_a_2d_shape_2d_dist_converts(self, nvmath_distributed):
        """A 2-D shape + 2-D dist → converts to 2-D ``BlockCyclic``."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows, 4),
            dist_a=Slab.X,
            dist_b=Slab.X,
            nranks=nranks,
        )
        _leaf_check_distribution_ndim(spec)
        _leaf_promote_1d_operands_and_widen_1d_distributions(spec)
        _convert(spec)
        dist_a = spec.distributions[_A_IDX]
        assert isinstance(dist_a, BlockCyclic)
        assert dist_a.ndim == 2

    def test_a_2d_shape_1d_dist_promotes(self, nvmath_distributed):
        """A 2-D shape + 1-D dist → the 1-D dist is a row-only partition and
        is promoted to its 2-D ``(nprow, 1)`` analog (same as ``Slab.X``)."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows, 4),
            dist_a=_blockcyclic1d(nranks, mb=local_rows),
            dist_b=Slab.X,
            nranks=nranks,
        )
        _leaf_check_distribution_ndim(spec)
        _leaf_promote_1d_operands_and_widen_1d_distributions(spec)
        _convert(spec)
        assert spec.shapes[_A_IDX] == [local_rows, _GLOBAL_N]
        dist_a = spec.distributions[_A_IDX]
        assert isinstance(dist_a, BlockCyclic)
        assert dist_a.ndim == 2
        assert dist_a.process_grid.shape == (nranks, 1)
        assert dist_a.first_process == (0, 0)

    def test_a_2d_shape_slab_y_promotes(self, nvmath_distributed):
        """A 2-D shape + ``Slab.Y`` → promoted to its
        2-D ``(1, npcol)`` analog."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        n_part = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(_GLOBAL_N, n_part),
            b_shape=(n_part, 4),
            dist_a=Slab.Y,
            dist_b=Slab.X,
            nranks=nranks,
        )
        _leaf_check_distribution_ndim(spec)
        _leaf_promote_1d_operands_and_widen_1d_distributions(spec)
        _convert(spec)
        assert spec.shapes[_A_IDX] == [_GLOBAL_N, n_part]
        dist_a = spec.distributions[_A_IDX]
        assert isinstance(dist_a, BlockCyclic)
        assert dist_a.ndim == 2
        assert dist_a.process_grid.shape == (1, nranks)
        assert dist_a.first_process == (0, 0)

    def test_b_2d_shape_2d_dist_converts(self, nvmath_distributed):
        """b 2-D shape + 2-D dist → converts to 2-D ``BlockCyclic``; the finalizer
        has nothing to promote and leaves shape and dist untouched."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows, 4),
            dist_a=Slab.X,
            dist_b=Slab.X,
            nranks=nranks,
        )
        _leaf_check_distribution_ndim(spec)
        before_shape = list(spec.shapes[_B_IDX])
        before_dist = spec.distributions[_B_IDX]
        _leaf_promote_1d_operands_and_widen_1d_distributions(spec)
        assert spec.shapes[_B_IDX] == before_shape
        assert spec.distributions[_B_IDX] is before_dist
        _convert(spec)
        assert spec.distributions[_B_IDX].ndim == 2

    def test_b_1d_shape_1d_dist_promotes(self, nvmath_distributed):
        """b 1-D shape + 1-D dist → the finalizer promotes both the local shape
        (``[rows]`` → ``[rows, 1]``) and the distribution (1-D over ``(nprow,)``
        → 2-D ``BlockCyclic`` over ``(nprow, 1)``)."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows,),
            dist_a=_blockcyclic2d(nranks, 1, mb=local_rows, nb=_GLOBAL_N),
            dist_b=_blockcyclic1d(nranks, mb=local_rows),
            nranks=nranks,
        )
        # The guard accepts the 1-D pairing untouched; promotion is the finalizer's job.
        _leaf_check_distribution_ndim(spec)
        assert spec.distributions[_B_IDX].ndim == 1
        _leaf_promote_1d_operands_and_widen_1d_distributions(spec)
        assert spec.shapes[_B_IDX] == [local_rows, 1]
        dist_b = spec.distributions[_B_IDX]
        assert isinstance(dist_b, BlockCyclic)
        assert dist_b.ndim == 2
        assert dist_b.process_grid.shape == (nranks, 1)
        assert dist_b.block_sizes == (local_rows, 1)
        assert dist_b.first_process == (0, 0)

    def test_b_1d_shape_slab_converts_and_promotes(self, nvmath_distributed):
        """b 1-D shape + ``Slab.X`` (ndim=None) → the finalizer reshapes to
        ``[rows, 1]`` but leaves the Slab alone, since a Slab takes its ndim from
        the operand; conversion then yields the same 2-D ``(nprow, 1)``
        ``BlockCyclic`` as the explicit-1-D-dist case."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows,),
            dist_a=Slab.X,
            dist_b=Slab.X,
            nranks=nranks,
        )
        _leaf_check_distribution_ndim(spec)
        assert spec.distributions[_B_IDX].ndim is None
        before_dist = spec.distributions[_B_IDX]
        _leaf_promote_1d_operands_and_widen_1d_distributions(spec)
        assert spec.shapes[_B_IDX] == [local_rows, 1]
        assert spec.distributions[_B_IDX] is before_dist
        _convert(spec)
        dist_b = spec.distributions[_B_IDX]
        assert isinstance(dist_b, BlockCyclic)
        assert dist_b.ndim == 2
        assert dist_b.process_grid.shape == (nranks, 1)
        assert dist_b.first_process == (0, 0)

    def test_b_1d_shape_2d_dist_rejects(self, nvmath_distributed):
        """b 1-D shape + 2-D dist → DirectSolver-aware ndim mismatch
        pointing at the two valid forms (2-D b + 2-D dist, or 1-D b + 1-D dist)."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows,),
            dist_a=_blockcyclic2d(nranks, 1, mb=local_rows, nb=_GLOBAL_N),
            dist_b=_blockcyclic2d(nranks, 1, mb=local_rows, nb=1),
            nranks=nranks,
        )
        with pytest.raises(
            ValueError,
            match=r"Distribution for 'b'.*is 2-D, but 'b' is 1-D.*pass 'b' as a 2-D.*or use a 1-D distribution",
        ):
            _leaf_check_distribution_ndim(spec)

    def test_b_2d_shape_1d_dist_promotes(self, nvmath_distributed):
        """b 2-D (multi-RHS) shape + 1-D dist → the 1-D dist describes a
        row-only partition and is promoted to its 2-D ``(nprow, 1)`` analog.
        The operand is *not* reshaped (it is already 2-D)."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows, 4),
            dist_a=Slab.X,
            dist_b=_blockcyclic1d(nranks, mb=local_rows),
            nranks=nranks,
        )
        _leaf_check_distribution_ndim(spec)
        _leaf_promote_1d_operands_and_widen_1d_distributions(spec)
        _convert(spec)
        # Operand shape is untouched: a 1-D dist on a 2-D b is a pure
        # distribution promotion, not an operand reshape.
        assert spec.shapes[_B_IDX] == [local_rows, 4]
        dist_b = spec.distributions[_B_IDX]
        assert isinstance(dist_b, BlockCyclic)
        assert dist_b.ndim == 2
        assert dist_b.process_grid.shape == (nranks, 1)
        assert dist_b.first_process == (0, 0)

    def test_a_3d_dist_rejects(self, nvmath_distributed):
        """A with ``dist_ndim`` outside the supported set ``{1, 2}`` (here 3-D)
        is rejected by the supported-ndim guard, independent of A's shape."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        pg = ProcessGrid(shape=(nranks, 1, 1))
        bad_dist = BlockCyclic(pg, block_sizes=(local_rows, 1, 1))
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows, 4),
            dist_a=bad_dist,
            dist_b=Slab.X,
            nranks=nranks,
        )
        with pytest.raises(
            ValueError,
            match=r"Distribution for 'a' on rank \d+ is 3-D\. A 1-D or 2-D distribution is required",
        ):
            _leaf_check_distribution_ndim(spec)

    def test_b_3d_dist_rejects(self, nvmath_distributed):
        """b with ``dist_ndim`` outside the supported set ``{1, 2}`` (here 3-D)
        is rejected by the supported-ndim guard, independent of b's shape."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        pg = ProcessGrid(shape=(nranks, 1, 1))
        bad_dist = BlockCyclic(pg, block_sizes=(local_rows, 1, 1))
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows, 4),
            dist_a=Slab.X,
            dist_b=bad_dist,
            nranks=nranks,
        )
        with pytest.raises(
            ValueError,
            match=r"Distribution for 'b' on rank \d+ is 3-D\. A 1-D or 2-D distribution is required",
        ):
            _leaf_check_distribution_ndim(spec)


class TestReducerWidens1dDistributions:
    """The two contract rows that pair a 2-D operand with a 1-D (row-only)
    distribution, driven through the reducer instead of helper by helper.

    :class:`TestDistributionContract` ends each case with :func:`_convert`, which
    widens the distribution itself, so those tests pass whether or not the pipeline
    widens. :func:`_op_spec_reducer` is what ``collective_problem_spec`` actually
    runs, and it follows the promotion step with each distribution's global-shape
    reduction prologue. ``BlockCyclic``'s prologue handles 2-D only, so a row-only
    partition left 1-D by the promotion step raises ``NotImplementedError`` there --
    which is the regression these two pin.
    """

    @staticmethod
    def _reduce(spec):
        """Merge ``spec`` with itself, as ``collective_problem_spec`` does at nranks=1.

        The reducer *returns* exceptions rather than raising them (raising inside an
        allreduce can deadlock the peers), so unwrap the result here to fail the test
        with the underlying error.
        """
        merged = _op_spec_reducer(spec, spec)
        if isinstance(merged, Exception):
            raise merged
        return merged

    def test_a_2d_shape_1d_dist_widened_before_reduction(self, nvmath_distributed):
        """A 2-D 'a' on a 1-D ``BlockCyclic`` reaches the reduction as its 2-D
        ``(nprow, 1)`` analog, with 'a' itself left unreshaped."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows, 4),
            dist_a=_blockcyclic1d(nranks, mb=local_rows),
            # The reduction prologue writes to the distribution and ``Slab.X`` is a
            # shared singleton, so hand the spec a copy, as collective_problem_spec does.
            dist_b=Slab.X.copy(),
            nranks=nranks,
        )
        self._reduce(spec)
        assert spec.shapes[_A_IDX] == [local_rows, _GLOBAL_N]
        dist_a = spec.distributions[_A_IDX]
        assert dist_a.ndim == 2
        assert dist_a.process_grid.shape == (nranks, 1)
        assert dist_a.block_sizes == (local_rows, 1)
        assert dist_a.first_process == (0, 0)

    def test_b_2d_shape_1d_dist_widened_before_reduction(self, nvmath_distributed):
        """A 2-D (multi-RHS) 'b' on a 1-D ``BlockCyclic`` reaches the reduction as its
        2-D ``(nprow, 1)`` analog, with 'b' itself left unreshaped."""
        nranks = nvmath.distributed.get_context().process_group.nranks
        local_rows = _GLOBAL_N // nranks
        spec = _make_spec(
            a_shape=(local_rows, _GLOBAL_N),
            b_shape=(local_rows, 4),
            dist_a=Slab.X.copy(),  # a copy for the same reason as in the test above
            dist_b=_blockcyclic1d(nranks, mb=local_rows),
            nranks=nranks,
        )
        self._reduce(spec)
        assert spec.shapes[_B_IDX] == [local_rows, 4]
        dist_b = spec.distributions[_B_IDX]
        assert dist_b.ndim == 2
        assert dist_b.process_grid.shape == (nranks, 1)
        assert dist_b.block_sizes == (local_rows, 1)
        assert dist_b.first_process == (0, 0)
