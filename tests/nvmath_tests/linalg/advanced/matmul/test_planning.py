# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This set of tests checks basic properties of separated planning.
"""

import ctypes
import logging
from collections import Counter

import numpy as np
import pytest

from nvmath.bindings import cublasLt as cublaslt
from nvmath.linalg._internal.algo_cap_ifc import AlgoCapInterface
from nvmath.linalg.advanced import Algorithm, Matmul, MatmulPlanPreferences
from nvmath.linalg.advanced import MatmulEpilog as Epilog

from ...utils import allow_cublas_unsupported, assert_tensors_equal, sample_matrix

try:
    import cupy
except ModuleNotFoundError:
    pytest.skip("cupy required for matmul tests", allow_module_level=True)


@pytest.mark.parametrize("framework", ("numpy/cupy", "torch"))
@pytest.mark.parametrize("dtype", ("float32", "complex64", "float64", "complex128"))
@pytest.mark.parametrize(
    "n,m,k",
    (
        (2, 3, 4),
        (50, 51, 52),
        (64, 32, 32),
        (200, 100, 50),
    ),
)
@pytest.mark.parametrize("max_waves_count", (0.99, 1.0))
@pytest.mark.parametrize("iterations", (1, 5))
@pytest.mark.parametrize("prune", (1, 5, 9))
@pytest.mark.parametrize("use_cuda", (True, False))
def test_autotuning(
    framework,
    dtype,
    n,
    m,
    k,
    max_waves_count,
    iterations,
    prune,
    use_cuda,
):
    a = sample_matrix(framework, dtype, (n, k), use_cuda)
    b = sample_matrix(framework, dtype, (k, m), use_cuda)
    c = sample_matrix(framework, dtype, (n, m), use_cuda)
    with Matmul(a, b, beta=0.7, c=c) as mm:
        with allow_cublas_unsupported(
            allow_invalid_value=False,
            message=(
                f"Unsupported configuration: {framework}-{dtype}-{n}-{m}-{k}-{max_waves_count}-{iterations}-{prune}-{use_cuda}."
            ),
        ):
            mm.plan(preferences=MatmulPlanPreferences(limit=9, max_waves_count=max_waves_count))
        num_algorithms = len(mm.algorithms)
        mm.autotune(iterations=iterations, prune=prune)
        assert len(mm.algorithms) == min(prune, num_algorithms)
        assert_tensors_equal(mm.execute(), a @ b + c * 0.7)


@pytest.mark.parametrize("framework", ("numpy/cupy", "torch"))
@pytest.mark.parametrize("dtype", ("float64", "complex128"))
@pytest.mark.parametrize(
    "n,m,k",
    (
        (1, 1, 1),
        (64, 32, 96),
    ),
)
@pytest.mark.parametrize("max_waves_count", (0.0, 1.0, 2.0))
@pytest.mark.parametrize("use_cuda", (True, False))
def test_plan(framework, dtype, n, m, k, max_waves_count, use_cuda):
    a = sample_matrix(framework, dtype, (n, k), use_cuda)
    b = sample_matrix(framework, dtype, (k, m), use_cuda)
    c = sample_matrix(framework, dtype, (n, m), use_cuda)
    with Matmul(a, b, beta=0.7, c=c) as mm:
        mm.plan(preferences=MatmulPlanPreferences(limit=6, max_waves_count=max_waves_count))
        assert_tensors_equal(mm.execute(), a @ b + c * 0.7)


def test_multiple_executions():
    """
    Tests if single Matmul object can be reused.
    """
    a = cupy.zeros((10, 10))
    b = cupy.zeros((10, 10))
    with Matmul(a, b) as mm:
        mm.plan()
        for _ in range(5):
            cupy.copyto(a, cupy.random.rand(*a.shape))
            cupy.copyto(b, cupy.random.rand(*b.shape))
            result = mm.execute()
            assert_tensors_equal(result, a @ b)


def test_limit():
    """
    Tests if limiting the number of algorithms works as expected
    """
    a = cupy.zeros((10, 10))
    b = cupy.zeros((10, 10))
    with Matmul(a, b) as mm:
        mm.plan(preferences=MatmulPlanPreferences(limit=3))
        assert len(mm.algorithms) <= 3


def test_reduction_scheme():
    """
    Tests if one can specify reduction scheme
    """
    a = cupy.zeros((1000, 1000))
    b = cupy.zeros((1000, 1000))
    with Matmul(a, b) as mm:
        algos = mm.plan(preferences=MatmulPlanPreferences(reduction_scheme_mask=cublaslt.ReductionScheme.NONE, limit=64))
    assert not any(a.reduction_scheme for a in algos)


def test_capabilities():
    """
    Tests if one can modify algorithm capabilities
    """
    a = cupy.random.rand(1000, 1000, dtype=np.float32)
    b = cupy.random.rand(1000, 1000, dtype=np.float32)
    with Matmul(a, b) as mm:
        mm.plan()
        best = mm.algorithms[0]
        best.tile = best.capabilities.tile_ids[-1]
        with allow_cublas_unsupported(message=f"Unsupported tile: {best.tile}"):
            # The chosen tile size might not be supported on some platforms
            result = mm.execute()
            assert_tensors_equal(result, a @ b)


@pytest.mark.parametrize("framework", ("numpy/cupy", "torch"))
@pytest.mark.parametrize("serialize", (True, False))
@pytest.mark.parametrize("use_cuda", (True, False))
def test_algorithms(framework, serialize, use_cuda):
    a = b = sample_matrix(framework, "float32", (20, 20), use_cuda)
    with Matmul(a, b) as mm:
        algos = mm.plan(preferences=MatmulPlanPreferences(limit=10))
    if serialize:
        import tempfile

        with tempfile.TemporaryFile() as f:
            np.save(f, [a.as_numpy() for a in algos], allow_pickle=False)
            f.seek(0)
            algos = [Algorithm.from_numpy(s) for s in np.load(f)]
    c = d = sample_matrix(framework, "float32", (20, 20), use_cuda)

    # Test providing multiple algorithms
    with Matmul(c, d) as mm2:
        mm2.plan(algorithms=algos)
        assert_tensors_equal(mm2.execute(), c @ d)

    # Test executing a specified algorithm
    with Matmul(c, d) as mm3:
        mm3.plan(algorithms=algos)
        assert_tensors_equal(mm3.execute(algorithm=algos[0]), c @ d)


@pytest.mark.parametrize("value", (None, 0, "algo"))
def test_algorithms_invalid(value):
    a = b = sample_matrix("torch", "float32", (20, 20), True)
    with Matmul(a, b) as mm, pytest.raises(AssertionError):
        mm.plan(algorithms=[value])


@pytest.mark.parametrize("framework", ("numpy/cupy", "torch"))
@pytest.mark.parametrize("use_cuda", (True, False))
def test_algorithm_not_planned(framework, use_cuda):
    a = b = sample_matrix(framework, "float32", (20, 20), use_cuda)
    with Matmul(a, b) as mm:
        algos = mm.plan(preferences=MatmulPlanPreferences(limit=10))

    with Matmul(a, b) as mm2:
        mm2.plan(algorithms=algos[1:])
        with pytest.raises(
            ValueError,
            match=r"Algorithm passed to execute\(\) has to be included in the plan\(\) algorithms",
        ):
            mm2.execute(algorithm=algos[0])


def test_algorithm_ids():
    a = cupy.zeros((10, 10))
    b = cupy.zeros((10, 10))
    with Matmul(a, b) as mm:
        assert len(mm.applicable_algorithm_ids(limit=4)) <= 4


def test_algo_attributes():
    """
    Test Algorithm class setter/property
    """
    m, n, k = 24, 24, 24
    a = cupy.random.rand(m, k)
    b = cupy.random.rand(k, n)

    with Matmul(a, b) as mm:
        algos = mm.plan()
        best = algos[0]

        # An attribute may not be supported in all cuBLASLt versions (INVALID_VALUE).

        message = "The attribute '{attr}' is not supported in this version."
        with allow_cublas_unsupported(allow_invalid_value=True, message=message.format(attr="stages")):
            if best.capabilities.stages_ids:
                best.stages = best.capabilities.stages_ids[-1]
                assert best.stages == best.capabilities.stages_ids[-1]

        with allow_cublas_unsupported(allow_invalid_value=True, message=message.format(attr="split_k")):
            best.split_k = 4
            assert best.split_k == 4

        with allow_cublas_unsupported(allow_invalid_value=True, message=message.format(attr="reduction_scheme")):
            best.reduction_scheme = best.capabilities.reduction_scheme_mask
            assert best.reduction_scheme == best.capabilities.reduction_scheme_mask

        with allow_cublas_unsupported(allow_invalid_value=True, message=message.format(attr="cta_swizzling")):
            best.cta_swizzling = True
            assert best.cta_swizzling

        with allow_cublas_unsupported(allow_invalid_value=True, message=message.format(attr="custom_option")):
            best.custom_option = 1
            assert best.custom_option == 1

        with allow_cublas_unsupported(allow_invalid_value=True, message=message.format(attr="inner_shape")):
            best.inner_shape = cublaslt.MatmulInnerShape.MMA884
            assert best.inner_shape == cublaslt.MatmulInnerShape.MMA884

        with allow_cublas_unsupported(allow_invalid_value=True, message=message.format(attr="cluster_shape")):
            best.cluster_shape = (1, 1, 1)
            assert best.cluster_shape == (1, 1, 1)


@pytest.mark.parametrize(
    "first_epilog,second_epilog",
    (
        (Epilog.RELU_BIAS, None),
        (Epilog.RELU_AUX, None),
        (Epilog.GELU_AUX, None),
        (Epilog.BGRADB, None),
        (Epilog.BGRADB, Epilog.RELU),
        (Epilog.RELU_AUX_BIAS, Epilog.RELU),
    ),
)
def test_replan_with_different_epilog(first_epilog, second_epilog):
    """
    Test that re-planning with a different epilog does not reuse any state from the
    previous plan (descriptor attributes or epilog output handlers).
    """
    m, n, k = 16, 12, 8
    a = cupy.random.uniform(-1, 1, (m, k)).astype(cupy.float32)
    b = cupy.random.uniform(-1, 1, (k, n)).astype(cupy.float32)
    bias = cupy.random.uniform(-1, 1, (m, 1)).astype(cupy.float32)

    with Matmul(a, b) as mm:
        first_inputs = {"bias": bias} if first_epilog & Epilog.BIAS else None
        mm.plan(epilog=first_epilog, epilog_inputs=first_inputs)
        mm.execute()

        mm.plan(epilog=second_epilog)
        result = mm.execute()

    assert not isinstance(result, tuple)
    expected = a @ b
    if second_epilog == Epilog.RELU:
        expected = cupy.maximum(expected, 0)
    assert_tensors_equal(result, expected)


def test_repeated_plan_does_not_leak_resources():
    """
    Test that across repeated ``Matmul.plan()`` calls on the same object,
    including ones that pass different epilogs (changing the epilog might change
    the result layout traits, so B and D must be rebuilt), every created
    cuBLASLt matmul descriptor, matrix layout and preference handle is eventually
    destroyed.
    """
    desc_created: list[int] = []
    desc_destroyed: list[int] = []
    layout_created: list[int] = []
    layout_destroyed: list[int] = []
    pref_created: list[int] = []
    pref_destroyed: list[int] = []

    orig_desc_create = cublaslt.matmul_desc_create
    orig_desc_destroy = cublaslt.matmul_desc_destroy
    orig_layout_create = cublaslt.matrix_layout_create
    orig_layout_destroy = cublaslt.matrix_layout_destroy
    orig_pref_create = cublaslt.matmul_preference_create
    orig_pref_destroy = cublaslt.matmul_preference_destroy

    def tracked_desc_create(*args, **kwargs):
        handle = orig_desc_create(*args, **kwargs)
        desc_created.append(handle)
        return handle

    def tracked_desc_destroy(handle, *args, **kwargs):
        desc_destroyed.append(handle)
        return orig_desc_destroy(handle, *args, **kwargs)

    def tracked_layout_create(*args, **kwargs):
        handle = orig_layout_create(*args, **kwargs)
        layout_created.append(handle)
        return handle

    def tracked_layout_destroy(handle, *args, **kwargs):
        layout_destroyed.append(handle)
        return orig_layout_destroy(handle, *args, **kwargs)

    def tracked_pref_create(*args, **kwargs):
        handle = orig_pref_create(*args, **kwargs)
        pref_created.append(handle)
        return handle

    def tracked_pref_destroy(handle, *args, **kwargs):
        pref_destroyed.append(handle)
        return orig_pref_destroy(handle, *args, **kwargs)

    cublaslt.matmul_desc_create = tracked_desc_create
    cublaslt.matmul_desc_destroy = tracked_desc_destroy
    cublaslt.matrix_layout_create = tracked_layout_create
    cublaslt.matrix_layout_destroy = tracked_layout_destroy
    cublaslt.matmul_preference_create = tracked_pref_create
    cublaslt.matmul_preference_destroy = tracked_pref_destroy
    try:
        a = cupy.zeros((40, 60), dtype=cupy.float32)
        b = cupy.zeros((60, 50), dtype=cupy.float32)
        # End on epilog=None so the final execute() yields plain a @ b.
        epilogs = (None, Epilog.RELU, Epilog.GELU, Epilog.RELU, None)
        with Matmul(a, b) as mm:
            for epilog in epilogs:
                mm.plan(epilog=epilog)
            assert_tensors_equal(mm.execute(), a @ b)
    finally:
        cublaslt.matmul_desc_create = orig_desc_create
        cublaslt.matmul_desc_destroy = orig_desc_destroy
        cublaslt.matrix_layout_create = orig_layout_create
        cublaslt.matrix_layout_destroy = orig_layout_destroy
        cublaslt.matmul_preference_create = orig_pref_create
        cublaslt.matmul_preference_destroy = orig_pref_destroy

    # By the time the Matmul context exits, every created handle must have
    # been destroyed exactly once. We compare multisets (Counter) rather
    # than just lengths so we also detect the masking case where a leak of
    # one handle and a double-free of another have matching counts
    # (e.g. created=[A,B,C], destroyed=[A,A,B]: totals match but the
    # invariant is violated).
    assert desc_created, "Internal error: the matmul descriptor creation was not tracked."
    assert Counter(desc_created) == Counter(desc_destroyed), (
        f"matmul descriptor leak across plan() calls: "
        f"leaked={Counter(desc_created) - Counter(desc_destroyed)}, "
        f"double-freed={Counter(desc_destroyed) - Counter(desc_created)}"
    )
    assert Counter(layout_created) == Counter(layout_destroyed), (
        f"cuBLASLt layout leak across plan() calls: "
        f"leaked={Counter(layout_created) - Counter(layout_destroyed)}, "
        f"double-freed={Counter(layout_destroyed) - Counter(layout_created)}"
    )
    assert Counter(pref_created) == Counter(pref_destroyed), (
        f"preference leak across plan() calls: "
        f"leaked={Counter(pref_created) - Counter(pref_destroyed)}, "
        f"double-freed={Counter(pref_destroyed) - Counter(pref_created)}"
    )


@pytest.mark.parametrize("with_c", (False, True))
def test_out_of_place_float16(with_c):
    # Older SM80 heuristics can rank an in-place-only FP16 algorithm first.
    a = cupy.ones((256, 256), dtype="float16")
    b = cupy.ones_like(a)
    c = cupy.ones_like(a) if with_c else None
    with Matmul(a, b, c=c, beta=1.0 if with_c else None) as mm:
        try:
            mm.plan(preferences=MatmulPlanPreferences(limit=8))
        except RuntimeError as error:
            message = str(error)
            if message == "Planning failed to find any suitable algorithm." or message.startswith(
                "No suitable algorithms found for this out-of-place problem specification:"
            ):
                pytest.skip(message)
            raise
        assert 0 < len(mm.algorithms) <= 8
        expected = cupy.full_like(a, 257 if with_c else 256)
        assert_tensors_equal(mm.execute(), expected)


@pytest.mark.parametrize(
    "limit, inplace, max_candidates, unsupported",
    (
        (1, False, None, 1),
        (3, False, None, 1),
        (3, False, None, 3),
        (1, True, None, 1),
        (3, False, 0, 0),
        (3, False, 1, 1),
    ),
)
def test_out_of_place_algorithm_filter(monkeypatch, caplog, limit, inplace, max_candidates, unsupported):
    queries = []
    num_candidates = 0
    capability_queries = 0
    get_heuristic = cublaslt.matmul_algo_get_heuristic

    def query(*args):
        nonlocal num_candidates
        queries.append(args[7])
        count = ctypes.c_int32.from_address(args[9])
        if max_candidates == 0:
            count.value = 0
        else:
            get_heuristic(*args)
            if max_candidates is not None:
                count.value = min(count.value, max_candidates)
        num_candidates = count.value

    def supports_out_of_place(self):
        nonlocal capability_queries
        capability_queries += 1
        return capability_queries > unsupported

    monkeypatch.setattr(cublaslt, "matmul_algo_get_heuristic", query)
    monkeypatch.setattr(AlgoCapInterface, "out_of_place_result_support", property(supports_out_of_place))
    caplog.set_level(logging.DEBUG)
    a = cupy.ones((256, 256), dtype="float16")
    b = cupy.ones_like(a)
    c = cupy.ones_like(a)
    with Matmul(a, b, c=c, beta=1.0, options={"inplace": inplace}) as mm:
        try:
            mm.plan(preferences=MatmulPlanPreferences(limit=limit))
        except RuntimeError as error:
            assert num_candidates == 0 or (not inplace and num_candidates <= unsupported)
            if num_candidates == 0:
                assert str(error) == "Planning failed to find any suitable algorithm."
            else:
                assert str(error) == (
                    "No suitable algorithms found for this out-of-place problem specification: "
                    f"{num_candidates} out of {num_candidates} discarded because they require in-place output. "
                    "Increasing MatmulPlanPreferences.limit may help; alternatively, use "
                    "MatmulOptions.inplace=True with a compatible C operand that can be overwritten."
                )
        else:
            expected_count = num_candidates if inplace else max(0, num_candidates - unsupported)
            assert len(mm.algorithms) == expected_count > 0
            assert_tensors_equal(mm.execute(), cupy.full_like(a, 257))
    assert queries == [limit]
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)
    filtered = [r for r in caplog.records if r.getMessage().startswith("Discarded ")]
    if inplace or num_candidates == 0:
        assert capability_queries == 0
    if inplace or num_candidates <= unsupported:
        assert not filtered
    else:
        assert len(filtered) == 1
        assert f"Discarded {unsupported} of {num_candidates} heuristic algorithms" in filtered[0].getMessage()
        assert filtered[0].levelno == logging.DEBUG
