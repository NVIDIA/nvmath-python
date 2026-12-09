# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Get/set tests for cuDSS config properties.

Each test sets a config property via the setter, then reads it back via the getter
and asserts the value matches. This catches bugs where the getter returns a value
from the wrong internal buffer.

Every test also asserts that the chosen test value differs from the default, so
a broken getter that always returns the default will be caught.
"""

import pytest

from nvmath.bindings import cudss
from nvmath.sparse._internal import cudss_config_ifc
from nvmath.sparse.advanced import DirectSolver, ExecutionHybrid
from nvmath.sparse.advanced.direct_solver import get_threading_lib

cp = pytest.importorskip("cupy")
sp = pytest.importorskip("cupyx.scipy.sparse")


PLAN_CONFIG_CASES = {
    "reordering_algorithm": (cudss.ReorderingAlg.COLAMD,),
    "matching_algorithm": (cudss.MatchingAlg.MAX_MIN_DIAG,),
    "pivot_type": (cudss.PivotType.PIVOT_GLOBAL_ROW,),
    "pivot_threshold": (0.5,),
    "max_nnz": (13,),
    "nd_min_levels": (3,),
    "use_superpanels": (0, 1),
    "force_nonsymmetric_matching": (1,),
}

FACTORIZATION_CONFIG_CASES = {
    "factorization_algorithm": (cudss.FactorizationAlg.GENERAL,),
    "pivot_eps_algorithm": (cudss.PivotEpsilonAlg.SCALED,),
    "pivot_eps": (0.25,),
    "emulation_mantissa_bit_count": (53,),
    "downcast_factors": (cudss.DowncastFactorsMode.KEEP_BLOCK_DIAGONAL, cudss.DowncastFactorsMode.KEEP_STRICT_DIAGONAL),
    "memory_optimization": (cudss.MemoryOptimizationFlags.SOLVE_ONLY,),
}

SOLUTION_CONFIG_CASES = {
    "solution_algorithm": (cudss.SolveAlg.GENERAL,),
    "ir_num_steps": (10,),
}

INTERNAL_CONFIG_CASES = {
    "hybrid_memory_mode": (1,),
    "hybrid_device_memory_limit": (3 * 2**20,),
    "use_cuda_register_memory": (0,),
    "hybrid_execute_mode": (1,),
}

# host_nthreads requires a multithreading library (CUDSS_THREADING_LIB).
# Test it only when available; otherwise exclude from the completeness check.
_SKIP_PROPS: set[str] = set()
if get_threading_lib() is not None:
    PLAN_CONFIG_CASES["host_nthreads"] = (2,)
    INTERNAL_CONFIG_CASES["host_nthreads"] = (2,)
else:
    _SKIP_PROPS.add("host_nthreads")


def _test_impl(cfg, cases):
    # Discover all public properties on the config class so the test fails
    # immediately if a new property is added without a corresponding test entry.
    props = {name for name in dir(cfg) if not name.startswith("_")} - _SKIP_PROPS
    assert props == set(cases.keys()), (
        f"Property mismatch on {type(cfg).__name__}: untested={props - set(cases.keys())}, stale={set(cases.keys()) - props}"
    )
    for name, values in cases.items():
        for v in values:
            assert getattr(cfg, name) != v, f"{name}: test value {v!r} unexpectedly matches default"
            setattr(cfg, name, v)
            assert getattr(cfg, name) == v, f"{name}: roundtrip failed for {v!r}"


@pytest.fixture(scope="module")
def sample_problem():
    """Create a small diagonally-dominant CSR system suitable for all config tests."""
    n = 16
    a = sp.random(n, n, density=0.5, format="csr", dtype="float64")
    a += sp.diags([2.0] * n, format="csr", dtype="float64")
    b = cp.ones((n, 1), order="F")
    return a, b


def test_plan_config_roundtrip(sample_problem):
    a, b = sample_problem
    with DirectSolver(a, b) as solver:
        _test_impl(solver.plan_config, PLAN_CONFIG_CASES)


def test_factorization_config_roundtrip(sample_problem):
    a, b = sample_problem
    with DirectSolver(a, b) as solver:
        _test_impl(solver.factorization_config, FACTORIZATION_CONFIG_CASES)


def test_solution_config_roundtrip(sample_problem):
    a, b = sample_problem
    with DirectSolver(a, b) as solver:
        _test_impl(solver.solution_config, SOLUTION_CONFIG_CASES)


def test_internal_config_roundtrip(sample_problem):
    """InternalConfig is not public API but its getters had bugs (bug 5942281)."""
    a, b = sample_problem
    with DirectSolver(a, b) as solver:
        _test_impl(solver._internal_config, INTERNAL_CONFIG_CASES)


def test_plan_config_host_nthreads_without_threading_and_after_free(sample_problem):
    a, _ = sample_problem
    b = cp.ones(a.shape[0], dtype=a.dtype)
    # An empty explicit path disables any CUDSS_THREADING_LIB inherited from
    # the test environment, making the public setter's rejection deterministic.
    with DirectSolver(a, b, options={"multithreading_lib": ""}) as solver:
        config = solver.plan_config
        initial_threads = config.host_nthreads
        assert isinstance(initial_threads, int)
        with pytest.raises(ValueError, match="cannot be set if a multithreading library"):
            config.host_nthreads = 2
        assert config.host_nthreads == initial_threads

    with pytest.raises(RuntimeError, match="cannot be used after its solver object is free'd"):
        _ = config.host_nthreads

    threading_lib = get_threading_lib()
    if threading_lib is not None:
        with DirectSolver(a, b, options={"multithreading_lib": threading_lib}) as solver:
            config = solver.plan_config
            config.host_nthreads = 2
            assert config.host_nthreads == 2


def test_plan_config_host_nthreads_setter_with_threading_enabled(sample_problem, monkeypatch):
    a, _ = sample_problem
    b = cp.ones(a.shape[0], dtype=a.dtype)
    set_calls = []

    def capture_set(config_ptr, name, attribute, value):
        set_calls.append((config_ptr, name, attribute, value))
        attribute[0] = value

    with DirectSolver(a, b, options={"multithreading_lib": ""}) as solver:
        config = solver.plan_config
        # Model a solver with threading enabled so this setter path is independent
        # of whether the test environment has a cuDSS threading library installed.
        monkeypatch.setattr(solver, "multithreading", True)
        monkeypatch.setattr(cudss_config_ifc, "_set_scalar_attribute", capture_set)

        config.host_nthreads = 3

        assert len(set_calls) == 1
        config_ptr, name, attribute, value = set_calls[0]
        assert config_ptr == solver.config_ptr
        assert name == cudss.ConfigParam.HOST_NTHREADS
        assert attribute is config._host_nthreads
        assert value == 3
        assert config._host_nthreads.item() == 3


def test_internal_config_host_nthreads_hybrid_execution(sample_problem):
    a, _ = sample_problem
    b = cp.ones(a.shape[0], dtype=a.dtype)
    with DirectSolver(a, b, execution=ExecutionHybrid(num_threads=1)) as solver:
        # Hybrid setup writes this value during construction; querying it checks
        # that the low-level internal config getter returns the configured value.
        assert solver._internal_config.host_nthreads == 1
