# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import random
import re

import numpy as np
import pytest
from cuda.core import system
from numpy.lib.stride_tricks import as_strided

import nvmath.distributed
from nvmath._internal._strides_helpers import compute_strides
from nvmath.distributed import MPIProcessGroup, free_symmetric_memory
from nvmath.distributed._internal.tensor_wrapper import maybe_register_package
from nvmath.distributed._internal.tensor_wrapper import wrap_operand as dist_wrap_operand
from nvmath.distributed.distribution import BlockCyclic, Box, FullyReplicated, ProcessGrid, Slab
from nvmath.distributed.distribution.redistribute import _CUTENSORMP_SUPPORTED_DTYPES
from nvmath.internal.utils import device_ctx, get_or_create_stream

from ..helpers import assert_reset_to_none_behavior
from .helpers import assert_close, gather_array, generate_random_data, process_group_broadcast, to_host
from .helpers_fft import calc_slab_shape

package_name_to_package = {"numpy": np}


@pytest.fixture(scope="module")
def nvmath_distributed(process_group):
    """Pytest fixture that initializes nvmath.distributed and finalizes it on exit"""

    maybe_register_package("cupy")
    try:
        import torch

        maybe_register_package("torch")
        package_name_to_package["torch"] = torch
    except ImportError:
        pass

    comm_backends = ["nvshmem"]
    if process_group.nranks <= system.get_num_devices():
        # NCCL requires exactly one process per GPU.
        comm_backends.append("nccl")
    device_id = process_group.rank % system.get_num_devices()
    nvmath.distributed.initialize(device_id, process_group, backends=comm_backends)

    yield

    nvmath.distributed.finalize()


def _calculate_local_box(global_shape, partition_dim, rank, nranks) -> Box:
    """Given a global shape of data that is partitioned across ranks along the
    `partition_dim` dimension, return the local box of this rank (as a lower and
    upper coordinate in the global shape).
    """
    lower = [0 for _ in range(len(global_shape))]
    for i in range(rank):
        shape = calc_slab_shape(global_shape, partition_dim, i, nranks)
        lower[partition_dim] += shape[partition_dim]
    shape = calc_slab_shape(global_shape, partition_dim, rank, nranks)
    upper = list(shape)
    upper[partition_dim] += lower[partition_dim]
    return Box(lower, upper)


@pytest.mark.parametrize("dtype", [np.int8, np.int16])
def test_unsupported_itemsize_cufftmp(dtype, nvmath_distributed, check_symmetric_memory_leaks):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    global_shape = (16, 16)
    shape = calc_slab_shape(global_shape, 0, rank, nranks)
    box = _calculate_local_box(global_shape, 0, rank, nranks)

    itemsize = dtype().itemsize
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"Redistribute only supports element sizes in (4, 8, 16) bytes. The operand's element size is {itemsize}"
        ),
    ):
        data = np.ones(shape, dtype=dtype)
        nvmath.distributed.distribution.redistribute(data, input_distribution=box, output_distribution=box)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_unsupported_dtypes_cutensormp(dtype, nvmath_distributed, check_symmetric_memory_leaks):
    """Integer dtypes have element sizes in (4, 8, 16) bytes, and are therefore supported
    by the cuFFTMp path, but cuTENSORMp only supports a fixed set of data types
    (see _CUTENSORMP_SUPPORTED_DTYPES), so they must be rejected on the cuTENSORMp path."""
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank

    if distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    global_shape = (64, 16)
    slab = Slab.X
    shape = slab.shape(rank, global_shape)

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"Redistribute only supports the data types {', '.join(_CUTENSORMP_SUPPORTED_DTYPES)}. "
            f"The operand's data type is '{np.dtype(dtype).name}'."
        ),
    ):
        data = np.ones(shape, dtype=dtype)
        nvmath.distributed.distribution.redistribute(data, input_distribution=slab, output_distribution=Slab.Y)


@pytest.mark.parametrize("package", ["numpy", "torch"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "complex64", "complex128"])
def test_supported_dtypes_cutensormp(package, dtype, nvmath_distributed, check_symmetric_memory_leaks):
    """All data types supported by cuTENSORMp (see _CUTENSORMP_SUPPORTED_DTYPES) must be
    accepted on the cuTENSORMp path and produce correct results. In particular, float16
    and bfloat16 have an element size of 2 bytes, which is rejected by the cuFFTMp path's
    element-size restriction, but is supported by cuTENSORMp."""
    try:
        pkg = package_name_to_package[package]
    except KeyError:
        pytest.skip(f"{package} is not available")

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    try:
        pkg_dtype = np.dtype(dtype) if package == "numpy" else getattr(pkg, dtype)
    except (TypeError, AttributeError):
        pytest.skip(f"{package} does not support dtype '{dtype}'")

    global_shape = (64, 32)
    slab = Slab.X

    # This rank's chunk has all values set to `rank`
    x = pkg.full(slab.shape(rank, global_shape), rank, dtype=pkg_dtype)

    x_replicated = nvmath.distributed.distribution.redistribute(x, slab, FullyReplicated())

    assert x_replicated.dtype == pkg_dtype

    # The tensor is now replicated, so the shape on every rank is global_shape.
    assert x_replicated.shape == global_shape

    # Check that all chunks are present on all ranks.
    ndim = len(global_shape)
    lower = [0] * ndim
    for i in range(nranks):
        chunk_shape = slab.shape(i, global_shape)
        upper = [lower[i] + chunk_shape[i] for i in range(ndim)]
        chunk_slice = tuple(slice(lower_i, upper_i) for lower_i, upper_i in zip(lower, upper, strict=True))
        chunk = x_replicated[chunk_slice]
        lower[slab.partition_dim] += chunk_shape[slab.partition_dim]
        assert pkg.all(chunk == i)


def test_wrong_boxes1(nvmath_distributed, check_symmetric_memory_leaks):
    """In this test, the input and output box of one process overlaps with those
    of another process."""
    distributed_ctx = nvmath.distributed.get_context()
    nranks = distributed_ctx.process_group.nranks

    if nranks == 1:
        pytest.skip("This test requires nranks > 1")

    with pytest.raises(
        ValueError, match=re.escape("The global number of elements is incompatible with the inferred global shape (2, 2)")
    ):
        data = np.array([0, 1, 2, 3], dtype=np.int32).reshape((2, 2))
        nvmath.distributed.distribution.redistribute(
            data, input_distribution=Box((0, 0), (2, 2)), output_distribution=Box((0, 0), (2, 2))
        )


def test_wrong_boxes2(nvmath_distributed, check_symmetric_memory_leaks):
    """In this test each rank has 2x2=4 elements, but the box arguments
    used imply a global shape of (6,6), which has more elements than the
    actual number of global elements.
    """
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if nranks < 2 or nranks > 8:
        pytest.skip("This test requires nranks in [2,8]")

    dtype = np.int32
    with pytest.raises(
        ValueError, match=re.escape("The global number of elements is incompatible with the inferred global shape (6, 6)")
    ):
        if rank % 2 == 0:
            data = np.array([0, 1, 2, 3], dtype=dtype).reshape((2, 2))
            nvmath.distributed.distribution.redistribute(
                data, input_distribution=Box((0, 0), (2, 2)), output_distribution=Box((0, 0), (2, 2))
            )
        else:
            data = np.array([4, 5, 6, 7], dtype=dtype).reshape((2, 2))
            nvmath.distributed.distribution.redistribute(
                data, input_distribution=Box((4, 4), (6, 6)), output_distribution=Box((4, 4), (6, 6))
            )


def test_wrong_boxes3(nvmath_distributed, check_symmetric_memory_leaks):
    distributed_ctx = nvmath.distributed.get_context()
    nranks = distributed_ctx.process_group.nranks

    if nranks == 1:
        pytest.skip("This test requires nranks > 1")

    with pytest.raises(
        ValueError,
        match=re.escape("The upper coordinates must be larger than the lower coordinates, but got lower=(2, 2) upper=(0, 0)"),
    ):
        data = np.array([0, 1, 2, 3], dtype=np.int32).reshape((2, 2))
        nvmath.distributed.distribution.redistribute(
            data, input_distribution=Box((2, 2), (0, 0)), output_distribution=Box((2, 2), (0, 0))
        )


def test_inconsistent_layout(nvmath_distributed, check_symmetric_memory_leaks):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if nranks == 1:
        pytest.skip("This test requires nranks > 1")

    global_shape = (16, 16)
    shape = calc_slab_shape(global_shape, 0, rank, nranks)
    box = _calculate_local_box(global_shape, 0, rank, nranks)

    with pytest.raises(
        ValueError,
        match=re.escape("stride-based axis order doesn't match across processes"),
    ):
        data = np.ones(shape, dtype=np.float64)
        if rank % 2 == 1:
            data = np.asfortranarray(data)
        nvmath.distributed.distribution.redistribute(data, input_distribution=box, output_distribution=box)


@pytest.mark.parametrize("memory_order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_redistribute_matrix_2_processes(memory_order, dtype, nvmath_distributed, check_symmetric_memory_leaks):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if nranks != 2:
        pytest.skip("This test requires 2 ranks")

    # Redistribute matrix of global shape (2, 3) in this fashion:
    #
    # |0  1  |2 |           |0 |1  2 |
    # |3  4  |5 |     =>    |3 |4  5 |
    #
    #
    # The drawing shows the elements/values of the matrix, with each block
    # owned by one process.

    def F(a):
        if memory_order == "F":
            return np.asfortranarray(a)
        return a

    if rank == 0:
        data = F(np.array([0, 1, 3, 4], dtype=dtype).reshape((2, 2)))
        result = nvmath.distributed.distribution.redistribute(
            data, input_distribution=Box((0, 0), (2, 2)), output_distribution=Box((0, 0), (2, 1))
        )
        expected = np.array([0, 3], dtype=dtype).reshape((2, 1))
    else:
        data = F(np.array([2, 5], dtype=dtype).reshape((2, 1)))
        result = nvmath.distributed.distribution.redistribute(
            data, input_distribution=Box((0, 2), (2, 3)), output_distribution=Box((0, 1), (2, 3))
        )
        expected = np.array([1, 2, 4, 5], dtype=dtype).reshape((2, 2))
    np.testing.assert_equal(result, expected)


@pytest.mark.need_4_procs
@pytest.mark.parametrize("memory_order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_redistribute_matrix_4_processes(memory_order, dtype, nvmath_distributed, check_symmetric_memory_leaks):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if nranks != 4:
        pytest.skip("This test requires 4 ranks")

    # Redistribute matrix of global shape (4, 4) in this fashion:
    #
    # |0  1  |2  3 |          |0 |1 |2 |3 |
    # |4  5  |6  7 |          |4 |5 |6 |7 |
    # --------------    =>    |8 |9 |10|11|
    # |8  9  |10 11|          |12|13|14|15|
    # |12 13 |14 15|
    #
    # The drawing shows the elements/values of the matrix, with each block
    # owned by one process.

    def F(a):
        if memory_order == "F":
            return np.asfortranarray(a)
        return a

    if rank == 0:
        data = F(np.array([(0, 1), (4, 5)], dtype=dtype))
        result = nvmath.distributed.distribution.redistribute(
            data, input_distribution=Box((0, 0), (2, 2)), output_distribution=Box((0, 0), (4, 1))
        )
        expected = np.array([0, 4, 8, 12], dtype=dtype).reshape((4, 1))
    elif rank == 1:
        data = F(np.array([(2, 3), (6, 7)], dtype=dtype))
        result = nvmath.distributed.distribution.redistribute(
            data, input_distribution=Box((0, 2), (2, 4)), output_distribution=Box((0, 1), (4, 2))
        )
        expected = np.array([1, 5, 9, 13], dtype=dtype).reshape((4, 1))
    elif rank == 2:
        data = F(np.array([(8, 9), (12, 13)], dtype=dtype))
        result = nvmath.distributed.distribution.redistribute(
            data, input_distribution=Box((2, 0), (4, 2)), output_distribution=Box((0, 2), (4, 3))
        )
        expected = np.array([2, 6, 10, 14], dtype=dtype).reshape((4, 1))
    else:
        data = F(np.array([(10, 11), (14, 15)], dtype=dtype))
        result = nvmath.distributed.distribution.redistribute(
            data, input_distribution=Box((2, 2), (4, 4)), output_distribution=Box((0, 3), (4, 4))
        )
        expected = np.array([3, 7, 11, 15], dtype=dtype).reshape((4, 1))
    np.testing.assert_equal(result, expected)


@pytest.mark.parametrize("input_memory_space", ["cpu", "gpu"])
@pytest.mark.parametrize("use_unchecked_reset", [False, True])
def test_execute_raises_after_release_operand(
    input_memory_space, use_unchecked_reset, nvmath_distributed, check_symmetric_memory_leaks
):
    distributed_ctx = nvmath.distributed.get_context()
    device_id = distributed_ctx.device_id
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    global_shape = (16, 16)
    shape = calc_slab_shape(global_shape, 0, rank, nranks)
    box = _calculate_local_box(global_shape, 0, rank, nranks)
    dtype = np.complex64

    stream = None
    if input_memory_space == "gpu":
        stream = get_or_create_stream(device_id, stream=None, op_package="cupy")

    _, data_in = generate_random_data(np, input_memory_space, shape, dtype, stream)

    with nvmath.distributed.distribution.Redistribute(data_in.tensor, box, box) as redistribute:
        redistribute.plan()
        result1 = redistribute.execute()
        result2 = redistribute.execute()
        redistribute.release_operand()
        with pytest.raises(RuntimeError, match="Execution cannot be performed after the operand has been released"):
            redistribute.execute()
        if use_unchecked_reset:
            redistribute.reset_operand_unchecked(data_in.tensor)
        else:
            redistribute.reset_operand(data_in.tensor)
        result3 = redistribute.execute()

    if input_memory_space == "gpu":
        # NOTE: nvshmem_free can only be called after the computation has finished.
        # It's safe to do here because releasing the workspace synchronizes on the
        # compute stream.
        free_symmetric_memory(data_in.tensor, result1, result2, result3)


@pytest.mark.parametrize("input_memory_space", ["cpu", "gpu"])
@pytest.mark.parametrize("release_after", ["after_init", "after_plan", "after_execute"])
def test_release_operand_refcount(input_memory_space, release_after, nvmath_distributed, check_symmetric_memory_leaks):
    """
    Test that release_operand() can be called after __init__, after plan(),
    or after execute(), and that in each case the refcount of the user-provided
    operand returns to its initial value.
    """
    import sys

    distributed_ctx = nvmath.distributed.get_context()
    device_id = distributed_ctx.device_id
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    global_shape = (16, 16)
    shape = calc_slab_shape(global_shape, 0, rank, nranks)
    box = _calculate_local_box(global_shape, 0, rank, nranks)
    dtype = np.complex64

    stream = None
    if input_memory_space == "gpu":
        stream = get_or_create_stream(device_id, stream=None, op_package="cupy")

    _, data_in = generate_random_data(np, input_memory_space, shape, dtype, stream)
    a = data_in.tensor
    initial_refcount = sys.getrefcount(a)

    redistribute = nvmath.distributed.distribution.Redistribute(a, box, box)

    if release_after == "after_init":
        redistribute.release_operand()
    elif release_after == "after_plan":
        redistribute.plan()
        redistribute.release_operand()
    elif release_after == "after_execute":
        redistribute.plan()
        result = redistribute.execute()
        if input_memory_space == "gpu":
            # NOTE: nvshmem_free can only be called after the computation has finished.
            stream.obj.sync()
            free_symmetric_memory(result)
        del result
        redistribute.release_operand()

    assert sys.getrefcount(a) == initial_refcount, (
        f"release_operand did not restore refcount for input_memory_space={input_memory_space}, "
        f"release_after={release_after}. "
        f"Refcount after release: {sys.getrefcount(a)}, expected: {initial_refcount}"
    )

    redistribute.free()

    if input_memory_space == "gpu":
        free_symmetric_memory(a)


def skip_test_redistribute(
    package,
    global_shape,
    input_memory_space,
    input_memory_order,
    output_memory_order,
    redistribute_impl,
    reset_inplace,
    blocking,
    use_unchecked_reset,
):
    if input_memory_space == "cpu" and blocking == "auto":
        # CPU is always blocking, already captured by blocking=True.
        return True

    if input_memory_space == "cpu" and reset_inplace:
        # reset_inplace tests resetting operand's data without calling reset_operand, and is
        # only for GPU operands.
        return True

    if use_unchecked_reset and reset_inplace:
        # reset_inplace skips the reset_operand call, so use_unchecked_reset
        # has no effect.
        return True

    if redistribute_impl == "cuFFTMp":
        if input_memory_order == "other" or output_memory_order == "other":
            # cuFFTMp impl only supports C and F-order
            return True
        if output_memory_order != "auto" and input_memory_order != output_memory_order:
            # Not supported for cuFFTMp (see note in `_plan_cufftmp`)
            return True

    if input_memory_order == "other" and len(global_shape) <= 2:
        return True
    if output_memory_order == "other" and len(global_shape) <= 2:
        return True

    # Cut down on tests: these cases are tested in cuFFTMp path.
    if redistribute_impl == "cuTENSORMp" and (
        reset_inplace or (input_memory_space != "cpu" and blocking is True) or use_unchecked_reset
    ):
        return True


@pytest.mark.uncollect_if(func=skip_test_redistribute)
@pytest.mark.parametrize("package", ["numpy", "torch"])  # numpy uses cupy for GPU
@pytest.mark.parametrize("global_shape", [(128, 32), (128, 32, 64), (32, 32, 32)])
@pytest.mark.parametrize("input_memory_space", ["cpu", "gpu"])
@pytest.mark.parametrize("input_memory_order", ["C", "F", "other"])
@pytest.mark.parametrize("output_memory_order", ["auto", "C", "F", "other"])
@pytest.mark.parametrize("redistribute_impl", ["cuFFTMp", "cuTENSORMp"])
# @pytest.mark.parametrize("provide_out", [False])
@pytest.mark.parametrize("reset_inplace", [True, False])
# For blocking we just test that it runs without error.
@pytest.mark.parametrize("blocking", [True, "auto"])
@pytest.mark.parametrize("use_unchecked_reset", [False, True])
def test_redistribute(
    package,
    global_shape,
    input_memory_space,
    input_memory_order,
    output_memory_order,
    redistribute_impl,
    # provide_out,
    reset_inplace,
    blocking,
    use_unchecked_reset,
    nvmath_distributed,
    check_symmetric_memory_leaks,
):
    """This test generates random data of the given global shape, partitioned across
    ranks according to the X-slab distribution, and redistributes it to Y-slab distribution
    using the Redistribute operation. To verify correctness, at the end of the test:
      - The original input is gathered on the X dimension
      - The result is gathered on the Y-dimension
      - The gathered arrays must be equal

    The operands are of the type given by the specified package:
      - numpy if package is "numpy" and input_memory_space == "cpu"
      - cupy if package is "numpy" and input_memory_space == "gpu"
      - torch if package is "torch"
    """

    try:
        pkg = package_name_to_package[package]
    except KeyError:
        pytest.skip(f"{package} is not available")

    package = pkg

    distributed_ctx = nvmath.distributed.get_context()
    device_id = distributed_ctx.device_id
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if redistribute_impl == "cuTENSORMp" and distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    stream = None
    if input_memory_space == "gpu":
        stream_package = "cupy" if package is np else package.__name__
        stream = get_or_create_stream(device_id, stream=None, op_package=stream_package)

    # With the generic NVSHMEM allocation helpers used in this test, we can only support
    # X and Y dimensions exactly divisible by # ranks.
    assert global_shape[0] % nranks == 0
    assert global_shape[1] % nranks == 0

    ndim = len(global_shape)

    # Get X-slab shape for this rank.
    shape = calc_slab_shape(global_shape, 0, rank, nranks)
    dtype = np.complex64
    input_axis_order = None
    if input_memory_order == "C":
        input_axis_order = tuple(reversed(range(ndim)))
    elif input_memory_order == "F":
        input_axis_order = tuple(range(ndim))
    else:
        assert input_memory_order == "other" and ndim == 3
        input_axis_order = (1, 0, 2)
    data_in_cpu, data_in = generate_random_data(
        package,
        input_memory_space,
        shape,
        dtype,
        stream,
        memory_layout=input_axis_order,
    )

    # Redistribute from X-slab to Y-slab distribution.
    if redistribute_impl == "cuFFTMp":
        input_distribution = _calculate_local_box(global_shape, 0, rank, nranks)
        output_distribution = _calculate_local_box(global_shape, 1, rank, nranks)
    else:
        input_distribution = Slab.X.to(BlockCyclic, ndim=ndim)
        output_distribution = Slab.Y.to(BlockCyclic, ndim=ndim)

    if output_memory_order == "auto":
        result_axis_order = input_axis_order
    elif output_memory_order == "C":
        result_axis_order = tuple(reversed(range(ndim)))
    elif output_memory_order == "F":
        result_axis_order = tuple(range(ndim))
    else:
        assert output_memory_order == "other" and ndim == 3
        result_axis_order = (2, 0, 1)

    # out = None
    # if provide_out:
    #     out_shape = calc_slab_shape(global_shape, 1, rank, nranks)
    #     strides = compute_strides(out_shape, axis_order)
    #     out = data_in.__class__.empty(
    #         out_shape, data_in.device_id, dtype=data_in.dtype, strides=strides,
    #         symmetric_memory=(input_memory_space == "gpu")
    #     )

    options = {
        "blocking": blocking,
        "result_layout": output_memory_order if output_memory_order != "other" else result_axis_order,
    }
    with nvmath.distributed.distribution.Redistribute(
        data_in.tensor, input_distribution, output_distribution, options=options
    ) as redistribute:
        if redistribute_impl == "cuFFTMp":
            assert redistribute._use_cuFFTMp
        else:
            assert redistribute._use_cuTENSORMp
        redistribute.plan()
        # We'll do two redistributes per test case (to test reset_operand).
        redistribute_count = 0
        while True:
            # Copy input data just to check that the operation doesn't change the input in
            # any way.
            original_data_in = data_in.__class__.empty(
                data_in.shape,
                data_in.device_id,
                dtype=data_in.dtype,
                strides=data_in.strides,
                symmetric_memory="nvshmem" if input_memory_space == "gpu" else None,
            )
            with device_ctx(device_id):
                original_data_in.copy_(data_in, stream)

            # Run redistribute.
            result = redistribute.execute()
            result = dist_wrap_operand(result)
            assert result.is_symmetric_memory == data_in.is_symmetric_memory
            # Check that the result has the expected memory layout.
            assert result.strides == compute_strides(result.shape, result_axis_order)
            redistribute_count += 1
            assert data_in.module is result.module

            # Assert that the operation didn't change the input data.
            assert_close(original_data_in, data_in)
            if nranks > 1:
                # assert original_data_in and result are not close
                try:
                    assert_close(original_data_in, result)
                    raise AssertionError("result is not different from original data")
                except AssertionError:
                    pass

            if original_data_in.device == "cuda":
                free_symmetric_memory(original_data_in.tensor)

            # if provide_out:
            #     assert result.tensor is out.tensor

            if input_memory_space == "gpu":
                assert result.device == "cuda"
                result_cpu = to_host(result, device_id, stream)
            else:
                assert result.device == "cpu"
                result_cpu = result

            # # If reset_inplace and provide_out, we can't free the result memory
            # # yet, since it's going to be reused.
            # if not (reset_inplace and provide_out) and input_memory_space == "gpu":
            if input_memory_space == "gpu":
                free_symmetric_memory(result.tensor)

            # Check that the result has the expected shape.
            assert result_cpu.shape == output_distribution.shape(rank, global_shape)

            # Gathering the input and output on their respective partition dimension, the
            # gathered arrays must be equal.
            data_in_cpu_global = gather_array(data_in_cpu, 0, process_group, rank)
            del data_in_cpu

            result_cpu_global = gather_array(result_cpu, 1, process_group, rank)
            del result_cpu

            if rank == 0:
                try:
                    assert_close(result_cpu_global, data_in_cpu_global)
                    process_group_broadcast(process_group, None)
                except Exception as e:
                    # Broadcast the exception to avoid deadlock.
                    process_group_broadcast(process_group, e)
                    raise
            else:
                # If rank 0 raises an exception, every process has to do the same to avoid
                # deadlock.
                e = process_group_broadcast(process_group, None)
                if e is not None:
                    raise e
            del data_in_cpu_global, result_cpu_global

            if redistribute_count < 2:
                data_in_cpu, data_in_new = generate_random_data(
                    package,
                    input_memory_space,
                    shape,
                    dtype,
                    stream,
                    memory_layout=input_axis_order,
                )
                if input_memory_space == "gpu" and reset_inplace:
                    with device_ctx(device_id):
                        data_in.copy_(data_in_new, stream)
                    free_symmetric_memory(data_in_new.tensor)
                else:
                    if input_memory_space == "gpu":
                        free_symmetric_memory(data_in.tensor)
                    data_in = data_in_new
                    # if provide_out:
                    #     out = out.__class__.empty(
                    #         out_shape,
                    #         out.device_id,
                    #         dtype=out.dtype,
                    #         strides=out.strides,
                    #         symmetric_memory=(input_memory_space == "gpu"),
                    #     )
                    #     redistribute.reset_operand(data_in.tensor, out=out.tensor)
                    # else:
                    #     # assert redistribute.out is None
                    if use_unchecked_reset:
                        redistribute.reset_operand_unchecked(data_in.tensor)
                    else:
                        redistribute.reset_operand(data_in.tensor)
            else:
                if input_memory_space == "gpu":
                    free_symmetric_memory(data_in.tensor)
                    # if reset_inplace and provide_out and input_memory_space == "gpu":
                    #     free_symmetric_memory(result.tensor)
                break


# This test only uses CPU operand.
@pytest.mark.parametrize("package", ["numpy", "torch"])
def test_redistribute_1D(package, nvmath_distributed, check_symmetric_memory_leaks):
    """This test redistributes a 1D array that is evenly partitioned across ranks
    to one where the first 80 elements are on rank 0 and the remaining elements
    are evenly divided across the other ranks."""

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if not isinstance(process_group, MPIProcessGroup):
        pytest.skip("This test requires MPI")
    comm = process_group._mpi_comm

    if nranks not in (2, 4):
        pytest.skip("This test needs to be run with 2 or 4 processes")

    try:
        pkg = package_name_to_package[package]
    except KeyError:
        pytest.skip(f"{package} is not available")

    package = pkg

    stream = None
    global_shape = (128,)
    shape = calc_slab_shape(global_shape, 0, rank, nranks)
    dtype = np.complex64
    data_in, _ = generate_random_data(package, "cpu", shape, dtype, stream)

    # Input box.
    input_box = _calculate_local_box(global_shape, 0, rank, nranks)
    # Calculate output box.
    nelems_per_other_rank = (global_shape[0] - 80) // (nranks - 1)
    if rank == 0:
        output_box = Box([0], [80])
    else:
        lower = 80
        for _i in range(1, rank):
            lower += nelems_per_other_rank
        output_box = Box([lower], [lower + nelems_per_other_rank])

    # Run redistribute.
    result = nvmath.distributed.distribution.redistribute(data_in.tensor, input_box, output_box)
    result = dist_wrap_operand(result)

    assert data_in.module is result.module

    if rank == 0:
        assert result.shape == (80,)
    else:
        assert result.shape == (nelems_per_other_rank,)

    data_in_global = gather_array(data_in, 0, process_group, rank)

    if rank == 0:
        result_global = result.__class__.empty(global_shape, result.device_id, dtype=result.dtype, symmetric_memory=None)
        sendcounts = [80] + [nelems_per_other_rank for i in range(nranks - 1)]
        comm.Gatherv(sendbuf=result.tensor, recvbuf=(result_global.tensor, sendcounts))
        try:
            assert_close(result_global, data_in_global)
            process_group_broadcast(process_group, None)
        except Exception as e:
            # Broadcast the exception to avoid deadlock.
            process_group_broadcast(process_group, e)
            raise
    else:
        comm.Gatherv(result.tensor, [])
        # If rank 0 raises an exception, every process has to do the same to avoid deadlock.
        e = process_group_broadcast(process_group, None)
        if e is not None:
            raise e


@pytest.mark.parametrize("global_shape", [(64, 64), (128, 256), (512, 64), (63, 48), (32, 61), (31, 31)])
@pytest.mark.parametrize("from_to", [(Slab.X, Slab.Y), (Slab.Y, Slab.X), (Slab.X, Slab.X), (Slab.Y, Slab.Y)])
def test_redistribute_slab(global_shape, from_to, nvmath_distributed, check_symmetric_memory_leaks):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    device_id = distributed_ctx.device_id

    input_distribution, output_distribution = from_to

    import cupy as cp

    # x is distributed according to input_distribution
    shape = input_distribution.shape(rank, global_shape)
    x = nvmath.distributed.allocate_symmetric_memory(shape, cp, dtype=cp.float64, make_symmetric=True)
    with cp.cuda.Device(device_id):
        x[:] = cp.random.rand(*shape, dtype=cp.float64)

    # re-distribute to output_distribution
    y = nvmath.distributed.distribution.redistribute(x, input_distribution, output_distribution)

    assert y is not x
    assert dist_wrap_operand(y).is_symmetric_memory

    stream = get_or_create_stream(device_id, stream=None, op_package="cupy")
    x_cpu = to_host(dist_wrap_operand(x), device_id, stream)
    y_cpu = to_host(dist_wrap_operand(y), device_id, stream)
    # Gather x on its partition axis.
    x_global = gather_array(x_cpu, input_distribution.partition_dim, process_group, rank)
    # Gather y on its partition axis.
    y_global = gather_array(y_cpu, output_distribution.partition_dim, process_group, rank)

    if rank == 0:
        try:
            assert x_global.shape == y_global.shape == global_shape
            assert_close(x_global, y_global, rtol=0)
            process_group_broadcast(process_group, None)
        except Exception as e:
            # Broadcast the exception to avoid deadlock.
            process_group_broadcast(process_group, e)
            raise
    else:
        # If rank 0 raises an exception, every process has to do the same to avoid
        # deadlock.
        e = process_group_broadcast(process_group, None)
        if e is not None:
            raise e

    free_symmetric_memory(x, y)


@pytest.mark.parametrize("global_shape", [(64, 64), (128, 256), (512, 64)])
@pytest.mark.parametrize(
    "from_to",
    [
        (Slab, Box),
        (Box, Slab),
        (Slab, BlockCyclic),
        (BlockCyclic, Box),
        (Box, BlockCyclic),
        (BlockCyclic, Slab),
        (FullyReplicated, Slab),
        (Slab, FullyReplicated),
    ],
)
def test_redistribute_mixed_distribution_types(global_shape, from_to, nvmath_distributed, check_symmetric_memory_leaks):
    """Test that redistribute works with mixed distribution types"""
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank

    input_distribution_type, output_distribution_type = from_to

    if (
        input_distribution_type is FullyReplicated or output_distribution_type is FullyReplicated
    ) and distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    # NOTE: Currently this test only exercises 1D partitioning, even with BlockCyclic.

    if input_distribution_type is Slab:
        input_distribution = Slab.X
    elif input_distribution_type is BlockCyclic:
        input_distribution = Slab.X.to(BlockCyclic, ndim=len(global_shape))
        assert type(input_distribution) is BlockCyclic
    elif input_distribution_type is Box:
        input_distribution = Slab.X.copy()._bind(global_shape).to(Box)
        assert type(input_distribution) is Box
    elif input_distribution_type is FullyReplicated:
        input_distribution = FullyReplicated()
    input_partition_dim = 0 if input_distribution_type is not FullyReplicated else None

    if output_distribution_type is Slab:
        output_distribution = Slab.Y
    elif output_distribution_type is BlockCyclic:
        output_distribution = Slab.Y.to(BlockCyclic, ndim=len(global_shape))
        assert type(output_distribution) is BlockCyclic
    elif output_distribution_type is Box:
        output_distribution = Slab.Y.copy()._bind(global_shape).to(Box)
        assert type(output_distribution) is Box
    elif output_distribution_type is FullyReplicated:
        output_distribution = FullyReplicated()
    output_partition_dim = 1 if output_distribution_type is not FullyReplicated else None

    # Hack since there are no public APIs that return bound distributions, and so
    # currently distributed ops expect unbound distributions.
    input_distribution._bound = False
    output_distribution._bound = False

    # x is distributed according to input_distribution
    if input_distribution_type is FullyReplicated:
        assert input_distribution.shape(rank, global_shape) == global_shape
        # Have all ranks generate the same data.
        x = np.full(global_shape, 33.0)
    else:
        x = np.random.rand(*input_distribution.shape(rank, global_shape))

    # re-distribute to output_distribution
    y = nvmath.distributed.distribution.redistribute(x, input_distribution, output_distribution)

    assert y is not x

    if input_distribution_type is FullyReplicated:
        x_global = dist_wrap_operand(x)
    else:
        # Gather x on its partition axis.
        x_global = gather_array(dist_wrap_operand(x), input_partition_dim, process_group, rank)

    if output_distribution_type is FullyReplicated:
        y_global = dist_wrap_operand(y)
    else:
        # Gather y on its partition axis.
        y_global = gather_array(dist_wrap_operand(y), output_partition_dim, process_group, rank)

    if rank == 0:
        try:
            assert x_global.shape == y_global.shape == global_shape
            assert_close(x_global, y_global, rtol=0)
            process_group_broadcast(process_group, None)
        except Exception as e:
            # Broadcast the exception to avoid deadlock.
            process_group_broadcast(process_group, e)
            raise
    else:
        # If rank 0 raises an exception, every process has to do the same to avoid
        # deadlock.
        e = process_group_broadcast(process_group, None)
        if e is not None:
            raise e


def skip_test_slab_to_fully_replicated(global_shape, slab):
    if slab.partition_dim >= len(global_shape):
        return True


@pytest.mark.uncollect_if(func=skip_test_slab_to_fully_replicated)
@pytest.mark.parametrize("global_shape", [(64, 32), (128, 32, 32, 64)])
@pytest.mark.parametrize("slab", [Slab.X, Slab.Y, Slab(partition_dim=3)])
def test_slab_to_fully_replicated(global_shape, slab, nvmath_distributed, check_symmetric_memory_leaks):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    # This rank's chunk has all values set to `rank`
    x = np.full(slab.shape(rank, global_shape), rank, dtype=np.float32)

    x_replicated = nvmath.distributed.distribution.redistribute(x, slab, FullyReplicated())

    # The tensor is now replicated, so the shape on every rank is global_shape.
    assert x_replicated.shape == global_shape

    # Check that all chunks are present on all ranks.
    ndim = len(global_shape)
    lower = [0] * ndim
    for i in range(nranks):
        chunk_shape = slab.shape(i, global_shape)
        upper = [lower[i] + chunk_shape[i] for i in range(ndim)]
        chunk_slice = tuple(slice(lower_i, upper_i) for lower_i, upper_i in zip(lower, upper, strict=True))
        chunk = x_replicated[chunk_slice]
        lower[slab.partition_dim] += chunk_shape[slab.partition_dim]
        assert np.all(chunk == i)


def skip_test_block_cyclic_to_fully_replicated(global_shape, layout, block_size):
    ndim = len(global_shape)

    # only consider block sizes that can uniformly partition.
    for i in range(ndim):
        if global_shape[i] >= block_size and global_shape[i] % block_size != 0:
            return True

    # block size must be able to partition the global tensor.
    if not any(global_shape[i] // block_size > 1 for i in range(ndim)):
        return True


# Test redistribution of distributed tensors from BlockCyclic to FullyReplicated:
# - Tests 2D, 3D and 4D tensors.
# - Tests process grids using ROW_MAJOR, COL_MAJOR and custom process layout (with random
#   layouts).
# - Tests multiple block sizes, such that a rank may receive multiple non-contiguous blocks
#   according to the cyclic distribution, and in other cases may receive a single block of
#   contiguous elements depending on block size and number of ranks that partition a given
#   dimension.
# - Tests replication, where each unique chunk (set of blocks) of the global input tensor is
#   on replication_factor ranks. The tested replication factors are generated dynamically as
#   subtests inside the main test, testing multiple replication factors R < nranks.
# - The test generates all possible process grid shapes for the number of dimensions, number
#   of ranks and replication factor (these are generated dynamically as subtests inside the
#   main test), and so tests all possible ways to partition the tensor for the given test
#   parameters.
@pytest.mark.uncollect_if(func=skip_test_block_cyclic_to_fully_replicated)
# block size for dimensions that are partitioned.
@pytest.mark.parametrize("block_size", [4, 8, 16, 32, 64, 128, 256])
@pytest.mark.parametrize("layout", [ProcessGrid.Layout.COL_MAJOR, ProcessGrid.Layout.ROW_MAJOR, "random"])
@pytest.mark.parametrize("global_shape", [(512, 512), (128, 128, 128), (32, 256, 64, 128)])
def test_block_cyclic_to_fully_replicated(global_shape, layout, block_size, nvmath_distributed, subtests):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    nranks = process_group.nranks

    if distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    if nranks not in (4, 8):
        pytest.skip("test_block_cyclic_to_fully_replicated requires nranks in (4, 8)")

    ndim = len(global_shape)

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

    for replication_factor in (1, 2, 4):
        if replication_factor == nranks:
            continue

        assert nranks % replication_factor == 0

        grid_shapes = generate_process_grid_shapes(nranks // replication_factor, ndim)
        for shape in grid_shapes:
            if any(global_shape[i] // min(global_shape[i], block_size) < shape[i] for i in range(ndim)):
                # not enough blocks for all the processes on this axis.
                continue
            with subtests.test(
                msg=(
                    f"global_shape={global_shape} replication_factor={replication_factor} "
                    f"process grid shape={shape} block_size={block_size}"
                ),
            ):
                extended_shape = (replication_factor,) + shape
                run_test_block_cyclic_to_fully_replicated(global_shape, layout, block_size, extended_shape, process_group)


def run_test_block_cyclic_to_fully_replicated(global_shape, layout, block_size, process_grid_extended_shape, process_group):
    rank = process_group.rank
    nranks = process_group.nranks
    ndim = len(global_shape)
    replication_factor = process_grid_extended_shape[0]
    block_sizes = [min(global_shape[i], block_size) for i in range(ndim)]

    # ------- Generate block-cyclic distribution -------
    if layout == "random":
        # Generate random layout on rank 0 and broadcast to other ranks.
        if rank == 0:
            custom_layout = np.array(random.sample(range(nranks), nranks), dtype=np.int32)
            process_group.broadcast_buffer(custom_layout)
        else:
            custom_layout = np.empty(nranks, dtype=np.int32)
            process_group.broadcast_buffer(custom_layout)
        if replication_factor == 1:
            process_array = custom_layout.reshape(process_grid_extended_shape[1:])
        else:
            process_array = custom_layout.reshape(process_grid_extended_shape)
        process_grid = ProcessGrid(
            shape=process_grid_extended_shape[1:], process_array=process_array, replication_factor=replication_factor
        )
    else:
        process_grid = ProcessGrid(shape=process_grid_extended_shape[1:], layout=layout, replication_factor=replication_factor)
    distribution = BlockCyclic(process_grid, block_sizes)

    # ------- Get explicit process array for this process grid -------
    process_array = process_grid.process_array
    if process_array is None:
        if layout == ProcessGrid.Layout.COL_MAJOR:
            process_array = np.empty(process_grid_extended_shape)
            next_rank = 0
            for r in range(replication_factor):
                for idx in np.ndindex(process_grid_extended_shape[1:][::-1]):
                    col_major_idx = idx[::-1]
                    process_array[(r,) + col_major_idx] = next_rank
                    next_rank += 1
        else:
            assert layout == ProcessGrid.Layout.ROW_MAJOR
            process_array = np.arange(nranks).reshape(process_grid_extended_shape)
        if replication_factor == 1:
            process_array = process_array.squeeze(axis=0)

    # ------- If I'm a replica, determine of which rank -------
    my_grid_index = distribution.process_grid._get_process_index(rank)
    assert process_array[my_grid_index if replication_factor > 1 else my_grid_index[1:]] == rank
    replica_id = my_grid_index[0]
    if replica_id > 0:
        # This rank is a replica.
        for index in np.ndindex(process_array.shape):
            other_rank = int(process_array[index])
            if index[1:] == my_grid_index[1:]:
                original_rank = other_rank
                assert index[0] == 0  # original_rank must have replica_id == 0
                break
        assert original_rank is not None and original_rank != rank
        assert distribution.shape(rank, global_shape) == distribution.shape(original_rank, global_shape)
    else:
        assert replica_id == 0
        original_rank = rank

    # ------- Generate this rank's chunk -------
    # This rank's chunk has all values set to `original_rank`.
    x = np.full(distribution.shape(rank, global_shape), original_rank, dtype=np.float32)

    # ------- Redistribute tensor to fully replicated -------
    with nvmath.distributed.distribution.Redistribute(x, distribution, FullyReplicated()) as r:
        # Check that inferred global shape (based on distribution and by doing a reduction)
        # matches the actual global shape.
        assert r.input_block_cyclic._data_global_shape == global_shape
        r.plan()
        result = r.execute()

    # ------- Check correctness -------
    assert result.shape == global_shape

    # Cycle through blocks (based on process_array and block_size) and check that
    # they have the expected value.

    def block_view(arr, block_shape):
        block_shape = np.array(block_shape)
        arr_shape = np.array(arr.shape)
        new_shape = tuple(arr_shape // block_shape) + tuple(block_shape)
        new_strides = tuple(arr.strides * block_shape) + arr.strides
        return as_strided(arr, shape=new_shape, strides=new_strides)

    blocks = block_view(result, block_sizes)
    process_grid_index = [0] * ndim
    last_block_view_index = (0,) * ndim
    # Iterate through blocks of the result.
    for index in np.ndindex(tuple(result.shape[i] // block_sizes[i] for i in range(ndim))):
        block = blocks[index]
        # Attribute each block to the expected rank according to block-cyclic mapping.
        dims_changed = [i for i in range(ndim) if last_block_view_index[i] != index[i]]
        for dim in dims_changed:
            process_grid_index[dim] = (process_grid_index[dim] + 1) % process_grid.shape[dim]
        if replication_factor > 1:
            expected_rank = process_array[(0,) + tuple(process_grid_index)]
        else:
            expected_rank = process_array[tuple(process_grid_index)]
        assert np.all(block == expected_rank)
        last_block_view_index = index


@pytest.mark.parametrize("with_release", [False, True], ids=["without_release", "after_release"])
def test_reset_operand_none(with_release, nvmath_distributed, check_symmetric_memory_leaks):
    """reset_operand(None) always raises ValueError. See assert_reset_to_none_behavior."""
    distributed_ctx = nvmath.distributed.get_context()
    device_id = distributed_ctx.device_id
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    global_shape = (16, 16)
    shape = calc_slab_shape(global_shape, 0, rank, nranks)
    box = _calculate_local_box(global_shape, 0, rank, nranks)
    dtype = np.float64

    stream = get_or_create_stream(device_id, stream=None, op_package="cupy")
    _, data_in = generate_random_data(np, "gpu", shape, dtype, stream)

    with nvmath.distributed.distribution.Redistribute(data_in.tensor, box, box) as redistribute:
        redistribute.plan()
        assert_reset_to_none_behavior(
            with_release=with_release,
            single_operand=True,
            obj=redistribute,
        )

    free_symmetric_memory(data_in.tensor)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_lazy_conjugation(device, nvmath_distributed, check_symmetric_memory_leaks):
    """
    Redistribute cannot fuse PyTorch's lazy conjugation, so a lazily conjugated torch
    operand is rejected in the constructor and in reset_operand(), whether or not it is
    copied to the execution device (CPU operand).
    """
    torch = pytest.importorskip("torch")

    distributed_ctx = nvmath.distributed.get_context()
    if distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    rank = distributed_ctx.process_group.rank
    global_shape = (8, 4)
    slab, replicated = Slab.X, FullyReplicated()
    shape = slab.shape(rank, global_shape)
    torch_device = "cpu" if device == "cpu" else f"cuda:{distributed_ctx.device_id}"
    match = "PyTorch lazy conjugation of the operand"

    torch.manual_seed(rank)
    x = torch.rand(shape, dtype=torch.complex64, device=torch_device)
    x_conj = torch.rand(shape, dtype=torch.complex64, device=torch_device).conj()

    with pytest.raises(ValueError, match=match):
        nvmath.distributed.distribution.Redistribute(x_conj, slab, replicated)
    with (
        nvmath.distributed.distribution.Redistribute(x, slab, replicated) as redistribute,
        pytest.raises(ValueError, match=match),
    ):
        redistribute.plan()
        redistribute.reset_operand(x_conj)


@pytest.mark.parametrize("memory_order", ["C", "F"])
def test_empty_ranks(memory_order, nvmath_distributed):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    if nranks != 4:
        pytest.skip("This test requires 4 ranks")

    global_shape = (16, 32)

    # Distribution 1 (ranks 0 and 1 non-empty, ranks 2 and 3 empty)
    dist1 = BlockCyclic(ProcessGrid(shape=(nranks, 1)), block_sizes=(8, 32))
    shape = dist1.shape(rank, global_shape)
    if rank < 2:
        assert shape == (8, 32)
    else:
        assert shape == (0, 32)

    # This rank's chunk has all values set to `rank`.
    x = np.full(shape, rank, dtype=np.float32)
    if memory_order == "F":
        x = np.asfortranarray(x)

    # Distribution 2 (ranks 0 and 1 empty, ranks 2 and 3 non-empty)
    grid = np.array([2, 3, 0, 1]).reshape((4, 1))
    dist2 = BlockCyclic(ProcessGrid(shape=(nranks, 1), process_array=grid), block_sizes=(8, 32))

    # Redistribute from distribution 1 to 2
    y = nvmath.distributed.distribution.redistribute(x, dist1, dist2)

    if rank < 2:
        assert y.shape == (0, 32)
    else:
        assert y.shape == (8, 32)
        if memory_order == "C":
            assert y.flags.c_contiguous
        else:
            assert y.flags.f_contiguous
        if rank == 2:
            np.testing.assert_array_equal(y, 0)
        else:
            np.testing.assert_array_equal(y, 1)

    # Now redistribute to fully replicated on all ranks.
    z = nvmath.distributed.distribution.redistribute(y, dist2, FullyReplicated())
    assert z.shape == global_shape
    if memory_order == "C":
        assert z.flags.c_contiguous
    else:
        assert z.flags.f_contiguous
    np.testing.assert_array_equal(z[:8, :], 0)
    np.testing.assert_array_equal(z[8:, :], 1)


@pytest.mark.parametrize("memory_order", ["C", "F"])
def test_block_cyclic_non_uniform_partitions(memory_order, nvmath_distributed):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    if distributed_ctx.nccl_comm is None:
        pytest.skip("This test requires NCCL backend (for cuTENSORMp redistribution)")

    if nranks != 4:
        pytest.skip("This test requires 4 ranks")

    global_shape = (8, 31, 4)

    # Distribution 1 (second axis extent is smaller on rank 3 than the other ranks)
    dist = BlockCyclic(ProcessGrid(shape=(1, nranks, 1)), block_sizes=(8, 8, 4))
    shape = dist.shape(rank, global_shape)
    if rank < 3:
        assert shape == (8, 8, 4)
    else:
        assert shape == (8, 7, 4)

    # This rank's chunk has all values set to `rank`.
    x = np.full(shape, rank, dtype=np.float32)
    if memory_order == "F":
        x = np.asfortranarray(x)

    # Redistribute to fully replicated on all ranks.
    if memory_order == "C":
        expected = "For non-compact F layout, cuTENSORMp requires explicit strides that match across processes."
        with pytest.raises(ValueError, match=expected):
            nvmath.distributed.distribution.redistribute(x, dist, FullyReplicated())
        return

    y = nvmath.distributed.distribution.redistribute(x, dist, FullyReplicated())

    assert y.shape == global_shape
    if memory_order == "C":
        assert y.flags.c_contiguous
    else:
        assert y.flags.f_contiguous
    np.testing.assert_array_equal(y[:, :8, :], 0)
    np.testing.assert_array_equal(y[:, 8:16, :], 1)
    np.testing.assert_array_equal(y[:, 16:24, :], 2)
    np.testing.assert_array_equal(y[:, 24:, :], 3)
