# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import math
import random
from itertools import combinations_with_replacement, permutations
from typing import Literal

import pytest

from nvmath._internal._strides_helpers import compute_strides
from nvmath.distributed import ProcessGroup
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid
from nvmath.distributed.tensor._internal.collective_tensor_layout import CollectiveTensorLayout


class FakeProcessGroup(ProcessGroup):
    """
    Allow using ProcessGrid and BlockCyclic with arbitrary nranks > 1
    without having to launch multiple processes.
    """

    def __init__(self, nranks):
        self._nranks = nranks

    @property
    def rank(self) -> int:
        return 0

    @property
    def nranks(self) -> int:
        return self._nranks

    def broadcast_buffer(self, array, *, root=0) -> None:
        raise NotImplementedError

    def allreduce_buffer(self, array, *, op) -> None:
        raise NotImplementedError

    def allreduce_object(self, obj, *, op):
        raise NotImplementedError


@pytest.fixture
def init_fake_distributed_runtime(nranks, process_group):
    if process_group.nranks > 1:
        pytest.skip("This test can only run with one process")

    import nvmath.distributed

    device_id = 0
    nvmath.distributed.initialize(device_id, process_group, backends=["nccl"])
    object.__setattr__(nvmath.distributed._ctx, "process_group", FakeProcessGroup(nranks))

    yield

    nvmath.distributed.finalize()


def expected_success(shapes, local_orders, ndim):
    """Whether a global axis order exists that extends every non-empty rank's
    local order on its non-unit axes.

    Brute force over all ndim! permutations, so it is independent of the
    implementation's topological sort. Empty ranks (zero extent) own no data
    and contribute no ordering constraint, so they are ignored.
    """
    for perm in permutations(range(ndim)):
        for s, lo in zip(shapes, local_orders, strict=True):
            if math.prod(s) == 0:
                continue  # empty rank
            valid_axes = [i for i in range(ndim) if s[i] > 1]
            if [i for i in perm if i in valid_axes] != [i for i in lo if i in valid_axes]:
                break
        else:
            # Found a valid permutation (global axis order).
            return True
    return False


@pytest.mark.parametrize(
    "global_shape", [(4, 16), (5, 8), (4, 16, 8), (4, 4, 4, 4), (4, 1, 8), (1, 4, 4, 4), (5, 16, 8), (4, 5, 8)]
)
@pytest.mark.parametrize("nranks", [1, 2, 4, 8, 12, 16])
@pytest.mark.parametrize("block_size", [None, 1, 3])
def test_tensor_layout_reduction(global_shape, nranks, block_size, init_fake_distributed_runtime):
    ndim = len(global_shape)
    axis_order_options = ["C", "F"]
    if ndim > 2:
        axis_order_options.append("O")  # O means "other": neither C nor F (only for ndim > 2)
    # Generate all possible combinations of "which axis order each rank uses"
    axis_order_rank_combinations = list(combinations_with_replacement(axis_order_options, nranks))

    def generate_O_order(rng):
        assert ndim > 2
        permutation = list(f_order)
        while True:
            rng.shuffle(permutation)
            if permutation != f_order and permutation != c_order:
                return permutation

    f_order = list(range(ndim))
    c_order = f_order[::-1]

    def generate_axis_order(order: Literal["C", "F", "O"], same_O: bool, rng) -> list[int]:
        if order == "F":
            return f_order
        elif order == "C":
            return c_order
        elif same_O:
            return o_order_global
        else:
            return generate_O_order(rng)

    def generate_process_grid_shapes(nranks, ndim):
        shapes = []

        def find_factors(ranks_left, dims_left, current_shape):
            if dims_left == 1:
                shapes.append(tuple(current_shape + [ranks_left]))
                return

            for i in range(1, ranks_left + 1):
                if ranks_left % i == 0:  # i is a factor
                    find_factors(ranks_left // i, dims_left - 1, current_shape + [i])

        find_factors(nranks, ndim, [])
        return shapes

    def generate_distributions(ndim, block_size: int | None):
        distributions = []
        grid_shapes = generate_process_grid_shapes(nranks, ndim)
        for grid_shape in grid_shapes:
            grid = ProcessGrid(shape=grid_shape, layout=ProcessGrid.Layout.COL_MAJOR)
            if block_size is None:
                try:
                    dist = BlockCyclic(grid, block_size)
                    dist.shape(0, global_shape)
                except ValueError as e:
                    if "Inferring block sizes is currently only implemented for uniform partition sizes" in str(e):
                        bs = max(1, min(global_shape) // 2)
                        dist = BlockCyclic(grid, (bs,) * ndim)
                    else:
                        raise
                distributions.append(dist)
            else:
                distributions.append(BlockCyclic(grid, (block_size,) * ndim))

        return distributions

    distributions = generate_distributions(ndim, block_size=block_size)
    if len(distributions) == 0:
        pytest.skip("No valid distributions for this global shape and nranks")

    for dist in distributions:
        for axis_order_combination in axis_order_rank_combinations:
            axis_order_combination = list(axis_order_combination)
            # Per-case RNG (seeded from the case parameters) for reproducible local orders.
            rng = random.Random(f"{global_shape}|{nranks}|{block_size}|{dist}|{axis_order_combination}")
            rng.shuffle(axis_order_combination)
            test_same_O = [False]
            if ndim > 2 and axis_order_combination.count("O") >= 2:
                # same_O=True means that every rank with O order uses the same local order.
                test_same_O.append(True)
            for same_O in test_same_O:
                o_order_global = generate_O_order(rng) if (ndim > 2 and same_O) else None
                axis_orders = []  # local order of each rank
                rank_strides = []  # strides in each rank (if rank not empty)
                shapes = []  # local shape in each rank
                layouts = []  # CollectiveTensorLayout in each rank
                for rank in range(nranks):
                    shape = dist.shape(rank, global_shape)
                    axis_order = generate_axis_order(axis_order_combination[rank], same_O, rng)
                    strides = compute_strides(shape, axis_order)
                    if math.prod(shape) > 0:
                        rank_strides.append(strides)
                    layouts.append(CollectiveTensorLayout(shape, strides))
                    axis_orders.append(axis_order)
                    shapes.append(shape)

                expected_f = all(layout.is_f_contiguous for layout in layouts)
                try:
                    result = layouts[0]
                    for layout in layouts[1:]:
                        result.reduce(layout)
                    result.post_reduction()
                except ValueError as exc:
                    error_msg = "stride-based axis order doesn't match across processes"
                    assert error_msg in str(exc)
                    # An error is only legitimate if no global axis order extends every
                    # rank's local order (verified exhaustively by expected_success,
                    # independently of the implementation's topological sort). This
                    # covers all cases uniformly: same order (always extendable, so an
                    # error is a false negative), same/different O permutations, and
                    # mixed C/F/O letters (compatible or contradictory).
                    assert not expected_success(shapes, axis_orders, ndim), "False negative"
                    continue

                assert result.axis_order is not None
                assert sorted(result.axis_order) == list(range(ndim))
                for rank in range(nranks):
                    # Check that this order is valid for this rank. Skip extent 1 axes.
                    shape = shapes[rank]
                    if math.prod(shape) == 0:
                        continue
                    valid_axes = [i for i in range(ndim) if shape[i] > 1]
                    order1 = [i for i in result.axis_order if i in valid_axes]
                    order2 = [i for i in axis_orders[rank] if i in valid_axes]
                    assert order1 == order2

                assert result.is_f_contiguous == expected_f

                if len(set(rank_strides)) == 1:
                    assert result.strides == rank_strides[0]
                else:
                    assert result.strides is None


def test_unit_entry_strides_divergence():
    # Global (5, 1, 6) split 2/3 on axis 0; local buffers use the global ld (5).
    # The non-unit-axis strides agree on both ranks, but the unit axis 1
    # entries differ (2 vs 3), so no single strides tuple equals the local
    # strides of every rank (cuTENSORMp doesn't support this case because it
    # requires either compact F on every rank, or same local strides).
    a = CollectiveTensorLayout((2, 1, 6), (1, 2, 5))
    b = CollectiveTensorLayout((3, 1, 6), (1, 3, 5))
    result = a.reduce(b)
    result.post_reduction()
    assert tuple(result.axis_order) == (0, 1, 2)
    assert result.is_f_contiguous is False
    assert result.strides is None


def test_compatible_different_orders_via_unit_extents():
    # Different full per-rank orders ((0, 2, 1) vs. (1, 0, 2)), but each
    # rank has only two non-unit axes, and the resulting constraints
    # {(0, 2)} and {(1, 2)} are compatible. Both ranks are compact-F on
    # their non-unit axes, so the elementStride=null path is valid.
    a = CollectiveTensorLayout((4, 1, 4), compute_strides((4, 1, 4), (0, 2, 1)))
    b = CollectiveTensorLayout((1, 4, 4), compute_strides((1, 4, 4), (1, 0, 2)))
    result = a.reduce(b)
    result.post_reduction()
    assert result.axis_order == (0, 1, 2)
    assert result.is_f_contiguous is True
    assert result.strides is None


def test_axis_order_tie_break():
    # Both ranks constrain only axis 0 < axis 2 (axis 1 is unit everywhere).
    # The unconstrained axis 1 takes its Fortran-preferred (smallest-first)
    # position: (0, 1, 2), not (0, 2, 1).
    a = CollectiveTensorLayout((4, 1, 4), (1, 4, 4))
    b = CollectiveTensorLayout((2, 1, 4), (1, 2, 2))
    result = a.reduce(b)
    result.post_reduction()
    assert tuple(result.axis_order) == (0, 1, 2)


def test_error_branches():
    with pytest.raises(ValueError, match="strictly positive"):
        CollectiveTensorLayout((4, 5), (0, 4))  # non-empty rank with a zero stride
    with pytest.raises(ValueError, match="strictly positive"):
        CollectiveTensorLayout((4, 5), (1, -4))  # negative stride
    with pytest.raises(ValueError, match="same length"):
        CollectiveTensorLayout((4, 5), (1, 4, 20))
    a = CollectiveTensorLayout((4, 5), (1, 4))
    with pytest.raises(ValueError, match="ndim mismatch"):
        a.reduce(CollectiveTensorLayout((3, 7, 1), (1, 3, 21)))
    empty = CollectiveTensorLayout((0, 4), (0, 0))
    with pytest.raises(ValueError, match="no elements"):
        empty.reduce(empty).post_reduction()


def test_common_strides_non_f():
    # Identical padded-F layout on every rank: not compact F, so the
    # elementStride=null path is invalid, but the common strides select
    # the elementStrides path.
    a = CollectiveTensorLayout((2, 6), (1, 4))
    b = CollectiveTensorLayout((2, 6), (1, 4))
    result = a.reduce(b)
    result.post_reduction()
    assert result.axis_order == (0, 1)
    assert result.is_f_contiguous is False
    assert result.strides == (1, 4)
