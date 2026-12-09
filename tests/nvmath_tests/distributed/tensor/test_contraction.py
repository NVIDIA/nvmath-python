# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import itertools
import math
import os
import random
import sys
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from cuda.core import system

import nvmath.distributed
from nvmath.distributed._internal.tensor_wrapper import maybe_register_package
from nvmath.distributed.distribution import BlockCyclic, FullyReplicated, ProcessGrid, redistribute
from nvmath.distributed.process_group import ReductionOp
from nvmath.distributed.tensor import Operator, tensor_qualifiers_dtype
from nvmath.tensor._internal.cutensor_utils import compute_strides, get_optimized_strides
from nvmath.tensor._internal.einsum_parser import parse_einsum_str, parse_elementary_einsum
from nvmath.tensor._internal.typemaps import BINARY_MIXED_DTYPE_COMBOS, resolve_result_data_type
from nvmath_tests.helpers import check_freed_after
from nvmath_tests.helpers import get_random_input_data as _get_random_input_data
from nvmath_tests.tensor.utils.check_helpers import assert_norm_close, get_contraction_norm_tolerance

package_name_to_package = {"numpy": np}


# Beyond this rank count, test_binary_contraction samples its distribution sweep
# instead of running it exhaustively, and runs only the device-memory package variants.
_SWEEP_EXHAUSTIVE_MAX_NRANKS = 2

# Distribution combinations per parametrized case when sampling.
_SWEEP_SUBTEST_BUDGET_DEFAULT = 32


# Shared setup for some distributed binary contraction tests below: einsum expression,
# global operand shapes, distribution configuration, and scale factors.
_CONTRACTION_EXPR = "ij,jk->ik"
_CONTRACTION_A_SHAPE = (32, 32)
_CONTRACTION_B_SHAPE = (32, 64)
_CONTRACTION_OUT_SHAPE = (32, 64)


def _contraction_test_distributions(nranks):
    """
    Single distribution setup: one block-cyclic distribution per operand position,
    all on the same (nranks, 1) process grid with (4, 4) blocks.
    """
    grid = ProcessGrid(shape=(nranks, 1), layout=ProcessGrid.Layout.COL_MAJOR)
    block_sizes = (4, 4)
    return BlockCyclic(grid, block_sizes), BlockCyclic(grid, block_sizes), BlockCyclic(grid, block_sizes)


def _scale_factors_for_dtype(dtype):
    if dtype.startswith("complex"):
        return 1.25 + 0.5j, 0.75 - 0.25j
    return 1.25, 0.75


@pytest.fixture(scope="module")
def nvmath_distributed(process_group):
    """Pytest fixture that initializes nvmath.distributed and finalizes it on exit"""

    try:
        import cupy

        maybe_register_package("cupy")
        package_name_to_package["cupy"] = cupy
    except ImportError:
        pass

    try:
        import torch

        maybe_register_package("torch")
        package_name_to_package["torch"] = torch
    except ImportError:
        pass

    device_id = process_group.rank % system.get_num_devices()
    nvmath.distributed.initialize(device_id, process_group, backends=["nccl"])

    yield

    nvmath.distributed.finalize()


def get_binary_contraction_out_shape(expr, a_shape, b_shape, c_shape=None):
    """
    Check whether *expr* is a valid binary-contraction einsum expression for
    operands of the given shapes, optionally with an addend (``c``), and return
    the output shape.
    """
    # The einsum parser only reads `.shape` off each tensor holder, so lightweight
    # stand-ins for the wrapped tensors are enough.
    a_ = SimpleNamespace(shape=tuple(a_shape))
    b_ = SimpleNamespace(shape=tuple(b_shape))

    inputs, output = parse_einsum_str(expr)

    if len(inputs) != 2:
        # This is not a binary contraction
        raise ValueError

    inputs, output, _, size_dict, _, _, _ = parse_elementary_einsum(inputs, output, a_, b_, None)
    output_shape = tuple(size_dict[mode] for mode in output)

    # The addend is fused element-wise into the result: exact shape match.
    if c_shape is not None and tuple(c_shape) != output_shape:
        raise ValueError

    return inputs, output, output_shape


def skip_test_binary_contraction(
    einsum_expr,
    a_shape,
    b_shape,
    provide_c,
    a_dist_block_size,
    b_dist_block_size,
    out_dist_block_size,
    input_layout,
    output_layout,
    package,
    input_memory_space,
):
    if package == "numpy" and input_memory_space != "cpu":
        return True

    if package == "cupy" and input_memory_space != "cuda":
        return True

    # NOTE: "optimized" layout not allowed if c provided.
    if provide_c and input_layout != output_layout:
        return True

    try:
        _ = get_binary_contraction_out_shape(einsum_expr, a_shape, b_shape)
    except ValueError:
        # This einsum expression doesn't apply to these operand shapes
        return True


def _to_fortran_layout(x, package, device_id):
    if x.ndim <= 1:
        return x
    if package == "torch":
        import torch

        def reverse_dims(x):
            return x.permute(*torch.arange(x.ndim - 1, -1, -1))

        return reverse_dims(reverse_dims(x).contiguous())
    if package == "cupy":
        import cupy as cp

        with cp.cuda.Device(device_id):
            return cp.asfortranarray(x)
    return np.asfortranarray(x)


def get_random_input_data(rank, distribution, global_shape, dtype, package, memory_space, device_id, layout="C"):
    assert layout in ("C", "F")
    seed = None
    if distribution.replication_factor > 1:
        # Generate random seeds on ranks with replica_id=0 and broadcast to other ranks,
        # so that the replicas generate the same data.
        distributed_ctx = nvmath.distributed.get_context()
        process_group = distributed_ctx.process_group
        nranks = process_group.nranks
        my_grid_index = distribution.process_grid._get_process_index(rank)
        replica_id = my_grid_index[0]
        # Seeds for rng.
        seeds = np.zeros(nranks, dtype=np.int32)
        if replica_id == 0:
            seeds[rank] = random.randint(0, 2**31 - 1)
            original_rank = rank
        else:
            # Find the rank that holds the original chunk (i.e. the rank with
            # replica_id=0 that holds the same data as me).
            for r in range(nranks):
                other_grid_index = distribution.process_grid._get_process_index(r)
                if other_grid_index[0] == 0 and other_grid_index[1:] == my_grid_index[1:]:
                    original_rank = r
                    break
        process_group.allreduce_buffer(seeds, op=ReductionOp.SUM)
        seed = int(seeds[original_rank])

    def get_framework_dtype(framework_enum, dtype_enum):
        if framework_enum.name in ("numpy", "cupy"):
            return nvmath.internal.tensor_ifc_numpy.NumpyTensor.name_to_dtype[dtype_enum]
        elif framework_enum.name == "torch":
            return nvmath.internal.tensor_ifc_torch.TorchTensor.name_to_dtype[dtype_enum]

    local_shape = distribution.shape(rank, global_shape)
    data = _get_random_input_data(
        SimpleNamespace(name=package),
        local_shape,
        dtype,
        SimpleNamespace(name=memory_space),
        get_framework_dtype,
        device_id=device_id,
        seed=seed,
    )
    if layout == "F":
        return _to_fortran_layout(data, package, device_id)
    return data


def _shape_ids(shapes):
    return [str(s) for s in shapes]


def _sweep_subtest_budget():
    """Maximum number of distribution combinations per parametrized case, 0 for no limit.

    - ``DIST_CONTRACTION_FULL_SWEEP=1`` runs the complete sweep.
    - ``DIST_CONTRACTION_SUBTEST_BUDGET=<int>`` overrides the sample size, where 0
      means the same as ``DIST_CONTRACTION_FULL_SWEEP``.
    """
    if os.environ.get("DIST_CONTRACTION_FULL_SWEEP", "").strip().lower() in ("1", "true", "yes"):
        return 0
    raw = os.environ.get("DIST_CONTRACTION_SUBTEST_BUDGET", "").strip()
    if not raw:
        return _SWEEP_SUBTEST_BUDGET_DEFAULT
    try:
        return max(int(raw), 0)
    except ValueError:
        raise ValueError(f"DIST_CONTRACTION_SUBTEST_BUDGET must be an integer, got {raw!r}") from None


def _case_seed(request, run_seed):
    """Seed of a single parametrized case, derived from the shared seed of the run.

    Every case gets its own seed. The distribution lists depend only on the operand
    rank and block size, so many cases share one distribution space, and deriving
    the seed from the parameters keeps them from all sampling the same combinations.

    NOTE: zlib.crc32 rather than the builtin hash() to ensure ranks agree.
    """
    callspec = getattr(request.node, "callspec", None)
    params = () if callspec is None else callspec.params.items()
    key = "".join(f"{name}={value!r};" for name, value in sorted(params))
    return zlib.crc32(f"{run_seed}|{key}".encode())


def _round_robin_cycle(values, count, rng):
    """Indexes 0..values-1, shuffled repeatedly until there are ``count`` of them."""
    cycle = []
    while len(cycle) < count:
        block = list(range(values))
        rng.shuffle(block)
        cycle.extend(block)
    return cycle[:count]


def _sample_combination_indexes(lengths, budget, rng):
    """Sample indexes of the cross product of dimensions of the given ``lengths``.

    Returns every combination when the product fits under ``budget``, or when
    ``budget`` is 0 (no limit). Otherwise returns about ``budget`` combinations drawn at
    random but arranged so that every value of every dimension appears at least once:
    each dimension gets an independently shuffled round-robin of ``count`` indexes, and
    the round-robins are zipped, so a dimension runs through all of its values every
    ``count`` picks while which values end up combined stays random. ``count`` is
    ``max(budget, longest dimension)``, which is what makes that coverage possible.

    What varies from run to run is the joint combinations -- the part that
    per-dimension coverage cannot pin down, and the part that grows cubically.

    This is a pure function of (lengths, budget, rng), so that the ranks agree as long
    as they share a seed, and so that it is testable on its own.
    """
    total = math.prod(lengths)
    if not budget or budget >= total:
        return list(itertools.product(*(range(length) for length in lengths)))
    count = max(budget, *lengths)
    cycles = [_round_robin_cycle(length, count, rng) for length in lengths]
    # dict.fromkeys deduplicates while preserving order, since two independent
    # round-robins can zip to the same combination.
    return list(dict.fromkeys(zip(*cycles, strict=True)))


a_shapes = [(64, 32), (48, 32, 8), (24, 32, 48, 32), (32, 32), (32, 64)]
b_shapes = [(32, 32), (24, 8, 32, 48), (24, 8, 32), (24, 32, 8), (64,), (48, 8), (32, 64)]


@pytest.mark.uncollect_if(func=skip_test_binary_contraction)
@pytest.mark.parametrize("input_memory_space", ["cpu", "cuda"])
@pytest.mark.parametrize("package", ["numpy", "cupy", "torch"])
@pytest.mark.parametrize("output_layout", ["optimized", "C", "F"])
@pytest.mark.parametrize("input_layout", ["C", "F"])
@pytest.mark.parametrize("out_dist_block_size", [4])
@pytest.mark.parametrize("b_dist_block_size", [4])
@pytest.mark.parametrize("a_dist_block_size", [4])
@pytest.mark.parametrize("provide_c", [False, True], ids=["c=None", "c!=None"])
@pytest.mark.parametrize("b_shape", b_shapes, ids=_shape_ids(b_shapes))
@pytest.mark.parametrize("a_shape", a_shapes, ids=_shape_ids(a_shapes))
@pytest.mark.parametrize(
    "einsum_expr",
    [
        "ij,jk->ik",
        "ax,a->ax",
        "ax,a->x",
        "ac,bd->bcda",
        "abc,dcba->bd",
        "abc,dcb->bd",
        "abc,dbc->bd",
        "ax,x->a",
        "abc,dcb->ad",
        "abc,dcb->da",
        "bax,bx->ba",
        "eabc,edcb->ead",
    ],
)
def test_binary_contraction(
    einsum_expr,
    a_shape,
    b_shape,
    provide_c,
    a_dist_block_size,
    b_dist_block_size,
    out_dist_block_size,
    input_layout,
    output_layout,
    package,
    input_memory_space,
    request,
    dist_test_seed,
    nvmath_distributed,
    subtests,
):
    """
    Test nvmath.distributed.tensor.BinaryContraction across a broad
    parametrized matrix of einsum expressions, operand shapes, distributions
    and execution options.

    For each parametrized case (einsum expression, a/b shapes, optional
    addend c, block sizes, input/result memory layouts, array package and
    memory space), this test enumerates combinations of BlockCyclic
    distributions for operands a, b, the optional addend c and the result,
    covering all valid process-grid shapes for the available number of ranks
    as well as replication factors 1, 2 and 4. Each (dist_a, dist_b,
    dist_out[, dist_c]) combination runs as a pytest subtest via
    run_test_binary_contraction(), which:

    - Generates random local shards for each operand according to its
      distribution (replicas are seeded so they hold identical data),
      honoring the requested package (numpy/cupy/torch), memory space
      (cpu/cuda) and input layout (C/F).
    - Detects, via an allreduce, operands (or the result) whose local memory
      strides disagree across ranks; such cases are not supported by
      cuTENSORMp unless the layout is compact Fortran everywhere, and the
      test asserts the corresponding ValueError is raised.
    - Otherwise plans and executes the distributed contraction, tolerating
      cuTENSORMp "not supported" errors as skips, checks that the result
      strides match those implied by the requested result layout
      ("optimized", "C" or "F"), then redistributes the inputs and result to
      FullyReplicated and compares against the single-GPU
      nvmath.tensor.binary_contraction() reference with assert_norm_close().

    Invalid parametrizations (e.g. einsum expressions that don't apply to the
    given shapes, numpy with cuda memory, or a provided  combined with the
    "optimized" output layout) are filtered out at collection time by
    skip_test_binary_contraction.

    With more than ``_SWEEP_EXHAUSTIVE_MAX_NRANKS`` ranks the sweep is too large to run
    in full, so only the device-memory package variants run and each case runs a random
    sample of its combinations that still covers every distribution of every operand
    (see _sample_combination_indexes). The sample is redrawn on every run from a seed
    shared by all ranks (the dist_test_seed fixture); it is reported in the subtest
    labels and reproducible with ``DIST_TEST_SEED``, while
    ``DIST_CONTRACTION_FULL_SWEEP=1`` and ``DIST_CONTRACTION_SUBTEST_BUDGET`` select the
    policy. See _SWEEP_EXHAUSTIVE_MAX_NRANKS for why the sweep needs all of this.
    """
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    nranks = process_group.nranks

    if package not in package_name_to_package:
        pytest.skip(f"{package} is not installed")

    if nranks > _SWEEP_EXHAUSTIVE_MAX_NRANKS and input_memory_space == "cpu":
        pytest.skip(f"host-memory variants are not swept beyond {_SWEEP_EXHAUSTIVE_MAX_NRANKS} ranks")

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

    def generate_distributions(ndim, block_size):
        distributions = []
        for replication_factor in (1, 2, 4):
            if nranks > 1 and replication_factor == nranks:
                break

            if replication_factor > nranks:
                break

            if nranks % replication_factor != 0:
                continue

            grid_shapes = generate_process_grid_shapes(nranks // replication_factor, ndim)
            for grid_shape in grid_shapes:
                grid = ProcessGrid(shape=grid_shape, layout=ProcessGrid.Layout.COL_MAJOR, replication_factor=replication_factor)
                distributions.append(BlockCyclic(grid, (block_size,) * ndim))

        return distributions

    input_modes, output_modes, out_shape = get_binary_contraction_out_shape(einsum_expr, a_shape, b_shape)
    c_shape = out_shape if provide_c else None

    distributions_a = generate_distributions(len(a_shape), a_dist_block_size)
    distributions_b = generate_distributions(len(b_shape), b_dist_block_size)
    distributions_out = generate_distributions(len(out_shape), out_dist_block_size)

    lengths = [len(distributions_a), len(distributions_b), len(distributions_out)]
    total_combinations = math.prod(lengths)
    assert total_combinations > 0
    # Exhaustive up to _SWEEP_EXHAUSTIVE_MAX_NRANKS, a random sample beyond it.
    budget = 0 if nranks <= _SWEEP_EXHAUSTIVE_MAX_NRANKS else _sweep_subtest_budget()
    case_seed = _case_seed(request, dist_test_seed)
    combination_indexes = _sample_combination_indexes(lengths, budget, random.Random(case_seed))
    sampled = len(combination_indexes) < total_combinations
    if sampled and process_group.rank == 0:
        print(
            f"{request.node.name}: running {len(combination_indexes)} of {total_combinations} "
            f"distribution combinations (seed={case_seed}); "
            "set DIST_CONTRACTION_FULL_SWEEP=1 to run all of them."
        )
    # When sampling, the seed goes into every subtest label: that report is the only
    # place it reliably reaches whoever triages the run, since pytest-subtests does not
    # attach captured stdout to its reports.
    seed_label = f"seed={case_seed} " if sampled else ""

    for index_a, index_b, index_out in combination_indexes:
        dist_a = distributions_a[index_a]
        dist_b = distributions_b[index_b]
        dist_out = distributions_out[index_out]
        with subtests.test(
            msg=f"{seed_label}dist_a={dist_a} dist_b={dist_b} dist_out={dist_out}",
        ):
            dist_c = dist_out.copy() if provide_c else None
            run_test_binary_contraction(
                einsum_expr,
                a_shape,
                dist_a,
                b_shape,
                dist_b,
                c_shape,
                dist_c,
                out_shape,
                dist_out,
                package,
                input_memory_space,
                input_layout,
                output_layout,
            )


def run_test_binary_contraction(
    einsum_expr,
    a_shape,
    dist_a,
    b_shape,
    dist_b,
    c_shape,
    dist_c,
    out_shape,
    dist_out,
    package,
    input_memory_space,
    input_layout,
    output_layout,
):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    dtype = "float32"

    a = get_random_input_data(rank, dist_a, a_shape, dtype, package, input_memory_space, device_id, input_layout)
    b = get_random_input_data(rank, dist_b, b_shape, dtype, package, input_memory_space, device_id, input_layout)
    c = None
    beta = None
    if c_shape is not None:
        # NOTE: addend needs to have the same layout as result
        c = get_random_input_data(rank, dist_c, c_shape, dtype, package, input_memory_space, device_id, input_layout)
        beta = 0.4

    out = None

    distributions = [dist_a, dist_b]
    if c_shape is not None:
        distributions.append(dist_c)
    else:
        distributions.append(dist_out)

    # Check with an allreduce whether the strides of each operand (and of the
    # result) match across ranks. If they don't (and the layout is not compact
    # Fortran on all ranks), BinaryContraction will raise an error for that
    # specific operand or result; check for the error with pytest.raises.

    def element_strides(x):
        return x.stride() if package == "torch" else tuple(s // x.itemsize for s in x.strides)

    def strides_mismatch(shape, strides):
        # Allreduces (strides, is_f, is_empty); empty ranks are the identity, so
        # the allreduced `strides` is None iff the non-empty ranks disagree.
        # True (a layout error is expected) iff the strides don't match AND the
        # layout is not compact Fortran on all ranks: compact F passes
        # elementStride=null to cuTENSORMp, which accepts it on every rank.
        shape = tuple(shape)
        strides = tuple(strides)
        is_empty = any(x == 0 for x in shape)

        def reduce(l1, l2):
            (s1, f1, e1), (s2, f2, e2) = l1, l2
            # An empty rank adopts the other side's strides (an existing
            # disagreement is carried as None).
            s = s2 if e1 else (s1 if e2 else (s1 if s1 == s2 else None))
            return (s, f1 and f2, e1 and e2)

        is_f = True if is_empty else tuple(compute_strides(shape, "F")) == strides
        value = (strides, is_f, is_empty)
        if nranks > 1:
            value = process_group.allreduce_object(value, op=reduce)
        return value[0] is None and not value[1]

    def local_result_strides():
        # With out=None the library allocates the result; its local strides are
        # derived from the local output shape and the requested result layout.
        local_out_shape = dist_out.shape(rank, out_shape)
        if output_layout == "optimized":
            inputs, output = parse_einsum_str(einsum_expr)
            return get_optimized_strides(inputs, output, local_out_shape)
        return compute_strides(local_out_shape, order=output_layout)

    expected_result_strides = tuple(local_result_strides())

    operands = [("a", a), ("b", b)]
    if c is not None:
        operands.append(("c", c))
    error_operand = next(
        (name for name, operand in operands if strides_mismatch(operand.shape, element_strides(operand))), None
    )
    # The "F" result layout always passes elementStride=null and never errors;
    # C/optimized results error under the same rule as the operands.
    if (
        error_operand is None
        and out is None
        and output_layout in ("C", "optimized")
        and strides_mismatch(dist_out.shape(rank, out_shape), expected_result_strides)
    ):
        error_operand = "result"

    def run_contraction():
        with nvmath.distributed.tensor.BinaryContraction(
            einsum_expr,
            a,
            b,
            c=c,
            distributions=distributions,
            out=out,
            options={"result_layout": output_layout},
        ) as contract:
            contract.plan()
            return contract.execute(beta=beta)

    if error_operand is not None:
        # The first operand (or the result) whose strides don't match across
        # ranks triggers the corresponding cuTENSORMp layout error.
        if error_operand == "result":
            pattern = "For non-compact F layout, cuTENSORMp requires explicit strides that match"
        else:
            pattern = rf"Memory layout for {error_operand} must be either"
        with pytest.raises(ValueError, match=pattern):
            run_contraction()
        return

    try:
        result = run_contraction()
    except nvmath.bindings.cutensorMp.cuTENSORMpError as e:
        if "NOT_SUPPORTED" in str(e):
            # Library reports that it doesn't support this case (this is fine).
            pytest.skip("This case is not supported by cuTENSORMp")
        raise

    # Check that the result strides are the expected strides.
    if math.prod(result.shape) > 0:
        assert element_strides(result) == expected_result_strides, (
            f"Result strides {element_strides(result)} don't match the expected strides "
            f"{expected_result_strides} for output_layout={output_layout}."
        )

    a = redistribute(a, dist_a, FullyReplicated())
    b = redistribute(b, dist_b, FullyReplicated())
    if c is not None:
        c = redistribute(c, dist_c, FullyReplicated())
    result = redistribute(result, dist_out, FullyReplicated())
    single_gpu_result = nvmath.tensor.binary_contraction(
        einsum_expr,
        a,
        b,
        c=c,
        beta=beta,
        out=out,
    )
    tolerance = get_contraction_norm_tolerance(dtype, math.prod(result.shape))
    assert_norm_close(result, single_gpu_result, **tolerance)


# ======================================================================
# Binary contraction dtype combinations and out!=None
# ======================================================================
#
# These tests cover the dtype dimension with the single, module-level
# distribution setup:
#
# - test_binary_contraction_dtypes covers all the (a_dtype, b_dtype)
#   combinations supported by nvmath.tensor's binary contraction
#   (identical dtypes plus the supported mixed combinations), with and
#   without an addend (c!=None) and an explicit output (out!=None).
#   Combinations with a complex operand also run a "_conj" variant that
#   conjugates every complex operand with the OP_CONJ qualifier.
#
# - test_binary_contraction_unsupported_dtype_combos checks that
#   unsupported (a_dtype, b_dtype) combinations raise the expected
#   ValueError.
#
# - test_binary_contraction_addend_dtype_mismatch checks that an addend
#   whose dtype doesn't match the promoted result dtype raises the
#   expected ValueError.

SUPPORTED_DTYPES = ("float16", "bfloat16", "float32", "complex64", "float64", "complex128")
VALID_DTYPE_COMBOS = tuple((d, d) for d in SUPPORTED_DTYPES) + tuple(BINARY_MIXED_DTYPE_COMBOS)
INVALID_DTYPE_COMBOS = tuple((a, b) for a in SUPPORTED_DTYPES for b in SUPPORTED_DTYPES if (a, b) not in VALID_DTYPE_COMBOS)
# (a_dtype, b_dtype, c_dtype) combinations where the multiplicand combination is
# valid but the addend dtype doesn't match the promoted result dtype.
ADDEND_MISMATCH_COMBOS = tuple(
    (a, b, c)
    for a, b in VALID_DTYPE_COMBOS
    for c in SUPPORTED_DTYPES
    if c != resolve_result_data_type((a, b), BINARY_MIXED_DTYPE_COMBOS)
)


def _dtype_combo_ids(combos):
    return [f"{a}_x_{b}" for a, b in combos]


def _conj_qualifier_variants(a_dtype, b_dtype):
    """
    Qualifier variants to test for the given (a_dtype, b_dtype) combination: the
    all-identity baseline always, plus one variant that conjugates every complex
    operand.
    """
    identity = (Operator.OP_IDENTITY, Operator.OP_IDENTITY)
    conj = tuple(Operator.OP_CONJ if dtype.startswith("complex") else Operator.OP_IDENTITY for dtype in (a_dtype, b_dtype))
    return [identity] if conj == identity else [identity, conj]


# (a_dtype, b_dtype, operand qualifiers) cases: one per supported combination, plus
# a conjugating variant for each combination with a complex operand.
DTYPE_QUALIFIER_CASES = [
    pytest.param(
        a,
        b,
        ops,
        id=f"{a}_x_{b}" + ("_conj" if any(op == Operator.OP_CONJ for op in ops) else ""),
    )
    for a, b in VALID_DTYPE_COMBOS
    for ops in _conj_qualifier_variants(a, b)
]


def _pick_package_for_dtypes(*dtypes):
    """
    Return the first installed package (in the order cupy, torch, numpy)
    that can represent all the given dtypes, or None.
    """
    for package in ("cupy", "torch", "numpy"):
        if package not in package_name_to_package:
            continue
        if package == "numpy":
            dtype_map = nvmath.internal.tensor_ifc_numpy.NumpyTensor.name_to_dtype
        elif package == "cupy":
            from nvmath.internal import tensor_ifc_cupy

            dtype_map = tensor_ifc_cupy.CupyTensor.name_to_dtype
        else:
            from nvmath.internal import tensor_ifc_torch

            dtype_map = tensor_ifc_torch.TorchTensor.name_to_dtype
        if all(dtype in dtype_map for dtype in dtypes):
            return package
    return None


@pytest.mark.parametrize("out_provided", [False, True], ids=["out=None", "out!=None"])
@pytest.mark.parametrize("provide_c", [False, True], ids=["c=None", "c!=None"])
@pytest.mark.parametrize("package", ["numpy", "cupy", "torch"])
@pytest.mark.parametrize("a_dtype,b_dtype,conj_ops", DTYPE_QUALIFIER_CASES)
def test_binary_contraction_dtypes(a_dtype, b_dtype, conj_ops, package, provide_c, out_provided, nvmath_distributed):
    """
    Test all the (a_dtype, b_dtype) combinations supported by nvmath.tensor's
    binary contraction, with and without an addend (c!=None) and an explicit
    output (out!=None). Combinations with a complex operand are also run with
    those operands conjugated through the OP_CONJ qualifier.
    """
    if package not in package_name_to_package:
        pytest.skip(f"{package} is not installed")
    if package in ("numpy", "cupy") and "bfloat16" in (a_dtype, b_dtype):
        pytest.skip("NumPy/CuPy has no bfloat16")

    result_dtype = resolve_result_data_type((a_dtype, b_dtype), BINARY_MIXED_DTYPE_COMBOS)

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    dist_a, dist_b, dist_out = _contraction_test_distributions(nranks)

    memory_space = "cuda" if package in ("cupy", "torch") else "cpu"

    a = get_random_input_data(rank, dist_a, _CONTRACTION_A_SHAPE, a_dtype, package, memory_space, device_id)
    b = get_random_input_data(rank, dist_b, _CONTRACTION_B_SHAPE, b_dtype, package, memory_space, device_id)
    alpha, beta = _scale_factors_for_dtype(result_dtype)
    c = None
    if provide_c:
        # The addend must have the promoted result data type (e.g. complex128
        # for the mixed float64 x complex128 combinations).
        c = get_random_input_data(rank, dist_out, _CONTRACTION_OUT_SHAPE, result_dtype, package, memory_space, device_id, "F")
    else:
        beta = None
    out = (
        get_random_input_data(rank, dist_out, _CONTRACTION_OUT_SHAPE, result_dtype, package, memory_space, device_id, "F")
        if out_provided
        else None
    )

    distributions = [dist_a, dist_b, dist_out]

    # Slot 2 is the addend, for which cuTENSOR only accepts OP_IDENTITY.
    qualifiers = np.full(3, Operator.OP_IDENTITY, dtype=tensor_qualifiers_dtype)
    qualifiers[0], qualifiers[1] = conj_ops

    try:
        result = nvmath.distributed.tensor.binary_contraction(
            _CONTRACTION_EXPR,
            a,
            b,
            c=c,
            distributions=distributions,
            out=out,
            alpha=alpha,
            beta=beta,
            qualifiers=qualifiers,
            options={"result_layout": "F"},
        )
    except nvmath.bindings.cutensorMp.cuTENSORMpError as e:
        if "NOT_SUPPORTED" in str(e):
            # Library reports that it doesn't support this case (this is fine).
            pytest.skip("This case is not supported by cuTENSORMp")
        raise

    if out_provided:
        # The result must be the user-provided output tensor (same object).
        assert result is out

    # Compare against the single-GPU result computed on the full (replicated)
    # operands.
    a_full = redistribute(a, dist_a, FullyReplicated())
    b_full = redistribute(b, dist_b, FullyReplicated())
    c_full = redistribute(c, dist_out, FullyReplicated()) if provide_c else None
    result_full = redistribute(result, dist_out, FullyReplicated())
    reference = nvmath.tensor.binary_contraction(
        _CONTRACTION_EXPR, a_full, b_full, c=c_full, alpha=alpha, beta=beta, qualifiers=qualifiers
    )
    tolerance = get_contraction_norm_tolerance(result_dtype, math.prod(result_full.shape))
    assert_norm_close(result_full, reference, **tolerance)


@pytest.mark.parametrize("a_dtype,b_dtype", INVALID_DTYPE_COMBOS, ids=_dtype_combo_ids(INVALID_DTYPE_COMBOS))
def test_binary_contraction_unsupported_dtype_combos(a_dtype, b_dtype, nvmath_distributed):
    package = _pick_package_for_dtypes(a_dtype, b_dtype)
    if package is None:
        pytest.skip("No installed package can represent both dtypes")

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    dist_a, dist_b, dist_out = _contraction_test_distributions(nranks)

    memory_space = "cuda" if package in ("cupy", "torch") else "cpu"

    a = get_random_input_data(rank, dist_a, _CONTRACTION_A_SHAPE, a_dtype, package, memory_space, device_id)
    b = get_random_input_data(rank, dist_b, _CONTRACTION_B_SHAPE, b_dtype, package, memory_space, device_id)

    with pytest.raises(ValueError, match="Unsupported mixed operand data type combination"):
        nvmath.distributed.tensor.binary_contraction(_CONTRACTION_EXPR, a, b, distributions=[dist_a, dist_b, dist_out])


@pytest.mark.parametrize(
    "a_dtype,b_dtype,c_dtype",
    ADDEND_MISMATCH_COMBOS,
    ids=[f"{a}_x_{b}+{c}" for a, b, c in ADDEND_MISMATCH_COMBOS],
)
def test_binary_contraction_addend_dtype_mismatch(a_dtype, b_dtype, c_dtype, nvmath_distributed):
    package = _pick_package_for_dtypes(a_dtype, b_dtype, c_dtype)
    if package is None:
        pytest.skip("No installed package can represent all dtypes")

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    dist_a, dist_b, dist_out = _contraction_test_distributions(nranks)

    memory_space = "cuda" if package in ("cupy", "torch") else "cpu"

    a = get_random_input_data(rank, dist_a, _CONTRACTION_A_SHAPE, a_dtype, package, memory_space, device_id)
    b = get_random_input_data(rank, dist_b, _CONTRACTION_B_SHAPE, b_dtype, package, memory_space, device_id)
    c = get_random_input_data(rank, dist_out, _CONTRACTION_OUT_SHAPE, c_dtype, package, memory_space, device_id)

    with pytest.raises(ValueError, match="to match the result of the contraction"):
        nvmath.distributed.tensor.binary_contraction(
            _CONTRACTION_EXPR, a, b, c=c, beta=0.4, distributions=[dist_a, dist_b, dist_out.copy()]
        )


# ======================================================================
# Stateful operand management: reset_operands() and release_operands()
# ======================================================================
#
# test_reset_and_release_operands plans a contraction once, replaces subsets
# of its operands with reset_operands() (or with reset_operands_unchecked()
# via the `unchecked` parameter) and then goes through the release_operands()
# lifecycle.

# Global shape of each operand position of the tests below. The addend and
# the result are identically distributed, as cuTENSORMp requires.
_OPERAND_SHAPES = {
    "a": _CONTRACTION_A_SHAPE,
    "b": _CONTRACTION_B_SHAPE,
    "c": _CONTRACTION_OUT_SHAPE,
    "out": _CONTRACTION_OUT_SHAPE,
}

# Memory spaces each array package can hold a tensor in.
_PACKAGE_SPACES = {"numpy": ("cpu",), "cupy": ("cuda",), "torch": ("cpu", "cuda")}


def _make_operand_shards(names, dist_of, package, memory_space, device_id, rank, layout="C"):
    """
    Random local shards for the operand positions in *names*, distributed
    according to *dist_of*. Every call generates new data, so the same call
    builds the operands of the constructor and the operands handed over to
    reset_operands().
    """
    shards = {}
    for name in names:
        shards[name] = get_random_input_data(
            rank, dist_of[name], _OPERAND_SHAPES[name], "float32", package, memory_space, device_id, layout
        )
    return shards


def _make_binary_contraction(operands, dist_a, dist_b, dist_out):
    return nvmath.distributed.tensor.BinaryContraction(
        _CONTRACTION_EXPR,
        operands["a"],
        operands["b"],
        c=operands.get("c"),
        distributions=[dist_a, dist_b, dist_out],
        out=operands.get("out"),
    )


@pytest.mark.parametrize("package", ["numpy", "cupy", "torch"])
@pytest.mark.parametrize("provide_c", [False, True], ids=["c=None", "c!=None"])
@pytest.mark.parametrize("out_provided", [False, True], ids=["out=None", "out!=None"])
@pytest.mark.parametrize("unchecked", [False, True], ids=["reset_operands", "reset_operands_unchecked"])
def test_reset_and_release_operands(package, provide_c, out_provided, unchecked, nvmath_distributed, subtests):
    if package not in package_name_to_package:
        pytest.skip(f"{package} is not installed")

    distributed_ctx = nvmath.distributed.get_context()
    rank = distributed_ctx.process_group.rank
    device_id = distributed_ctx.device_id
    memory_space = "cuda" if package in ("cupy", "torch") else "cpu"
    alpha, beta = _scale_factors_for_dtype("float32")
    if not provide_c:
        beta = None

    dist_a, dist_b, dist_out = _contraction_test_distributions(distributed_ctx.process_group.nranks)
    dist_of = {"a": dist_a, "b": dist_b, "c": dist_out, "out": dist_out}
    names = ["a", "b"] + (["c"] if provide_c else []) + (["out"] if out_provided else [])

    def make_shards(names):
        return _make_operand_shards(names, dist_of, package, memory_space, device_id, rank, "F")

    operands = make_shards(names)
    # The two measurements below (this baseline and the one after release_operands())
    # both read sys.getrefcount(tensor) on the plain local that
    # `for ... in operands.items()` binds, so whatever a measurement adds to the
    # count is equal at the two sites and cancels out in the comparison on every
    # supported interpreter (3.11 to 3.14): the reference of the call argument, which
    # LOAD_FAST_BORROW drops from Python 3.14 on and earlier versions keep, and the
    # one held by the comprehension variable, whose frame up to 3.11 (inlined by
    # PEP 709 from 3.12 on) does not change what it contributes.  Measuring an
    # operand from another shape of site, a subscript with no loop variable, counts
    # one reference less: keep the two sites shaped alike. The tests that cannot do
    # so pre-assign their operands instead, see the note in
    # linalg/advanced/matmul/test_stateful.py.
    initial_refcounts = {name: sys.getrefcount(tensor) for name, tensor in operands.items()}

    # Fully replicated copies of the operands (to compute the single-process
    # reference after each execution). This is repopulated after every reset.
    full = {name: redistribute(operands[name], dist_of[name], FullyReplicated()) for name in names if name != "out"}

    def assert_matches_reference(result, dist_out, full, alpha, beta):
        reference = nvmath.tensor.binary_contraction(
            _CONTRACTION_EXPR, full["a"], full["b"], c=full.get("c"), alpha=alpha, beta=beta
        )
        result_full = redistribute(result, dist_out, FullyReplicated())
        tolerance = get_contraction_norm_tolerance("float32", math.prod(result_full.shape))
        assert_norm_close(result_full, reference, **tolerance)

    with _make_binary_contraction(operands, dist_a, dist_b, dist_out) as contraction:
        reset = contraction.reset_operands_unchecked if unchecked else contraction.reset_operands

        def run_after_reset(these):
            """Reset the operands in *these*, execute again, check the result."""
            new = make_shards(these)
            reset(**new)
            for name in these:
                if name != "out":
                    full[name] = redistribute(new[name], dist_of[name], FullyReplicated())
            result = contraction.execute(alpha=alpha, beta=beta)
            if "out" in new:
                # The result is the output tensor handed to the reset.
                assert result is new["out"]
            assert_matches_reference(result, dist_out, full, alpha, beta)
            if out_provided:
                del result
            else:
                with check_freed_after(result, "The caller should hold the only reference to the result buffer"):
                    del result

        contraction.plan()
        result = contraction.execute(alpha=alpha, beta=beta)
        if out_provided:
            # The result is the output tensor given to the constructor.
            assert result is operands["out"]
        assert_matches_reference(result, dist_out, full, alpha, beta)
        # execute() hands over the ownership of the result, which is already
        # counted through `operands` when an output tensor was given.
        if out_provided:
            del result
        else:
            with check_freed_after(result, "The caller should hold the only reference to the result buffer"):
                del result

        # Each subtest resets the operand positions of its own list.
        reset_cases = [["a"], ["b"], ["a", "b"]]
        if provide_c:
            reset_cases.append(["c"])
        if out_provided:
            reset_cases.append(["out"])
        if provide_c or out_provided:
            # Can be ["a", "b", "c"], ["a", "b", "out"], or ["a", "b", "c", "out"].
            reset_cases.append(names)
        for these in reset_cases:
            with subtests.test(msg="+".join(these)):
                run_after_reset(these)

        contraction.release_operands()

        # No holder keeps a tensor anymore: not the user operands of the
        # execution space, nor the device mirrors of operands elsewhere.
        holders = ["a", "b"] + (["c"] if provide_c else []) + (["out", "out_return"] if out_provided else [])
        for name in holders:
            assert getattr(contraction, name).tensor is None, f"{name} still holds a tensor after being released"
        # Same shape as the baseline, for the reason explained there.
        for name, tensor in operands.items():
            refcount = sys.getrefcount(tensor)
            assert refcount == initial_refcounts[name], f"{name} refcount: {refcount}, expected: {initial_refcounts[name]}"

        # Releasing already released operands is a no-op that only logs.
        contraction.release_operands()

        with (
            subtests.test(msg="execute_after_release"),
            pytest.raises(RuntimeError, match="cannot be performed after the operands have been released"),
        ):
            contraction.execute(alpha=alpha, beta=beta)

        # Only reset_operands() validates its operands, so the requirement of replacing
        # every operand is checked through it in both cases. Reject the call once for
        # every operand it omits, so that each requirement of the check is falsified on
        # its own: "a" and "b" are always required, "c" and "out" only when the
        # constructor got them.
        missing_cases = {"a": ["b"], "b": ["a"]}
        if provide_c:
            missing_cases["c"] = ["a", "b"]
        if out_provided:
            missing_cases["out"] = ["a", "b"]
        for missing, others in missing_cases.items():
            with subtests.test(msg=f"partial_reset_after_release_without_{missing}"):
                with pytest.raises(ValueError, match=r"After release_operands\(\), all operands must be provided"):
                    contraction.reset_operands(**make_shards(others))
                assert contraction._operands_released

        # A reset with all the operands makes the object usable again without
        # the need to plan again.
        run_after_reset(names)
        assert not contraction._operands_released

        contraction.free()
        assert not contraction.valid_state


def _lazy_conjugation_setup(memory_space):
    """
    Distributions, a factory of complex torch shards (optionally lazily conjugated), and a
    function returning the resolved fully replicated tensor of a shard.
    """
    pytest.importorskip("torch")

    distributed_ctx = nvmath.distributed.get_context()
    rank = distributed_ctx.process_group.rank
    device_id = distributed_ctx.device_id
    dist_a, dist_b, dist_out = _contraction_test_distributions(distributed_ctx.process_group.nranks)
    dist_of = {"a": dist_a, "b": dist_b, "c": dist_out, "out": dist_out}

    def make(name, conj):
        x = get_random_input_data(
            rank, dist_of[name], _OPERAND_SHAPES[name], "complex64", "torch", memory_space, device_id, "F"
        )
        return x.conj() if conj else x

    def full(name, x):
        return redistribute(x.resolve_conj(), dist_of[name], FullyReplicated())

    return (dist_a, dist_b, dist_out), make, full


def _assert_matches(result, dist_out, reference):
    result_full = redistribute(result.resolve_conj(), dist_out, FullyReplicated())
    tolerance = get_contraction_norm_tolerance("complex64", math.prod(result_full.shape))
    assert_norm_close(result_full, reference, **tolerance)


@pytest.mark.parametrize("memory_space", ["cpu", "cuda"])
@pytest.mark.parametrize("a_conj", [False, True])
@pytest.mark.parametrize("a_qualifier", [Operator.OP_IDENTITY, Operator.OP_CONJ], ids=["identity", "conj"])
def test_lazy_conjugation_inputs(memory_space, a_conj, a_qualifier, nvmath_distributed):
    """
    PyTorch lazy conjugation of the inputs is folded into the qualifiers when the operands
    are used in place (CUDA), and resolved by the copy otherwise (CPU).
    """
    (dist_a, dist_b, dist_out), make, full = _lazy_conjugation_setup(memory_space)

    qualifiers = np.full(3, Operator.OP_IDENTITY, dtype=tensor_qualifiers_dtype)
    qualifiers[0] = a_qualifier
    original_qualifiers = qualifiers.copy()

    def execute_and_check(contraction, a, b):
        result = contraction.execute()
        reference = nvmath.tensor.binary_contraction(
            _CONTRACTION_EXPR, full("a", a), full("b", b), qualifiers=original_qualifiers
        )
        _assert_matches(result, dist_out, reference)

    a, b = make("a", a_conj), make("b", False)
    with nvmath.distributed.tensor.BinaryContraction(
        _CONTRACTION_EXPR, a, b, distributions=[dist_a, dist_b, dist_out], qualifiers=qualifiers
    ) as contraction:
        contraction.plan()
        execute_and_check(contraction, a, b)
        np.testing.assert_array_equal(qualifiers, original_qualifiers)

        a_same = make("a", a_conj)
        contraction.reset_operands(a=a_same)
        execute_and_check(contraction, a_same, b)

        a_flipped = make("a", not a_conj)
        if memory_space == "cuda":
            with pytest.raises(ValueError, match="same conjugate flag"):
                contraction.reset_operands(a=a_flipped)
        else:
            contraction.reset_operands(a=a_flipped)
            execute_and_check(contraction, a_flipped, b)


@pytest.mark.parametrize("memory_space", ["cpu", "cuda"])
def test_lazy_conjugation_mismatch_across_ranks(memory_space, nvmath_distributed):
    """
    The lazy conjugation of CUDA operands is folded into the qualifiers, so a flag that
    differs across ranks is reported as an effective qualifier mismatch. CPU operands
    are resolved by the copy, so the flag doesn't matter.
    """
    (dist_a, dist_b, dist_out), make, full = _lazy_conjugation_setup(memory_space)
    process_group = nvmath.distributed.get_context().process_group
    if process_group.nranks < 2:
        pytest.skip("At least 2 processes are required.")

    operands = {"a": make("a", process_group.rank == 0), "b": make("b", False)}
    if memory_space == "cuda":
        with pytest.raises(ValueError, match="effective qualifiers .* don't match across processes"):
            _make_binary_contraction(operands, dist_a, dist_b, dist_out)
    else:
        _make_binary_contraction(operands, dist_a, dist_b, dist_out).free()


@pytest.mark.parametrize("memory_space", ["cpu", "cuda"])
@pytest.mark.parametrize("operand", ["c", "out"])
def test_lazy_conjugation_addend_and_out(memory_space, operand, nvmath_distributed):
    """
    cuTENSORMp cannot conjugate the addend or out, so their PyTorch lazy conjugation is
    rejected in the constructor and in reset_operands(), whether or not they are copied.
    """
    (dist_a, dist_b, dist_out), make, full = _lazy_conjugation_setup(memory_space)
    match = "PyTorch lazy conjugation of operand"

    operands = {"a": make("a", False), "b": make("b", False), operand: make(operand, True)}
    with pytest.raises(ValueError, match=match):
        _make_binary_contraction(operands, dist_a, dist_b, dist_out)

    operands[operand] = make(operand, False)
    with (
        _make_binary_contraction(operands, dist_a, dist_b, dist_out) as contraction,
        pytest.raises(ValueError, match=match),
    ):
        contraction.reset_operands(**{operand: make(operand, True)})
