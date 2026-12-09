# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import math
import os
import random
import re
import sys
import tempfile
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from cuda.core import Device, system

import nvmath.distributed
from nvmath.bindings import cublasLt, cublasMp
from nvmath.distributed import free_symmetric_memory
from nvmath.distributed._internal.tensor_wrapper import maybe_register_package
from nvmath.distributed._internal.tensor_wrapper import wrap_operand as dist_wrap_operand
from nvmath.distributed.distribution import BlockCyclic, Box, FullyReplicated, ProcessGrid, Slab, redistribute
from nvmath.distributed.linalg._internal.epilog_protocol import gelu_aux_mm_shape, relu_aux_mm_shape
from nvmath.distributed.linalg.advanced import MatmulComputeType, MatmulEpilog, matrix_qualifiers_dtype
from nvmath.distributed.process_group import MPIProcessGroup, ReductionOp
from nvmath.internal.tensor_wrapper import wrap_operand
from nvmath.internal.typemaps import NAME_TO_DATA_TYPE, NAME_TO_DATA_WIDTH
from nvmath.internal.utils import device_ctx, get_or_create_stream
from nvmath.linalg.advanced.helpers.matmul import (
    BlockScalingFormat,
    apply_mxfp8_scale,
    create_mxfp8_scale,
    expand_block_scale,
    quantize_to_fp4,
    unpack_fp4,
)

from ..helpers import assert_reset_to_none_behavior, check_freed_after
from ..linalg.advanced.matmul.fp4_utils import create_uniform_fp4_scales
from .helpers import assert_close, gather_array, generate_random_data, process_group_broadcast, to_host

package_name_to_package = {"numpy": np}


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
    # nvshmem is needed for redistribute operation (used by some tests).
    backends = ["nvshmem", "nccl"] if process_group.nranks > 1 else ["nccl"]
    nvmath.distributed.initialize(device_id, process_group, backends=backends)

    yield

    assert len(nvmath.distributed.linalg.advanced.matmulmod._grid_cache.buf_registrations) == 0

    nvmath.distributed.finalize()


@pytest.fixture(scope="module", autouse=True)
def cublasmp_logfile():
    # We're not using the cuBLASMp logging runtime APIs for now, which are considered
    # experimental. When setting the log file through env vars, the log file gets fixed
    # when the library is initialized and there is no way to change it per matmul
    # operation. So we need to select the file at the module scope.

    if "TORCHELASTIC_RUN_ID" in os.environ:
        rank = int(os.environ["RANK"])
    else:
        from mpi4py import MPI

        rank = MPI.COMM_WORLD.Get_rank()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file_path = Path(temp_dir) / f"cublasmp_{rank}.log"
        prev_log_level = os.environ.get("CUBLASMP_LOG_LEVEL", "")
        prev_log_file = os.environ.get("CUBLASMP_LOG_FILE", "")
        os.environ["CUBLASMP_LOG_LEVEL"] = "5"
        os.environ["CUBLASMP_LOG_FILE"] = str(temp_file_path)

        yield temp_file_path

        os.environ["CUBLASMP_LOG_LEVEL"] = prev_log_level
        os.environ["CUBLASMP_LOG_FILE"] = prev_log_file


@pytest.fixture(scope="function")
def cublasmp_logfile_with_cleanup(cublasmp_logfile):
    """Clear the log file after every test."""

    def truncate_log():
        try:
            # Can't delete the file because libcublasmp won't reopen without restarting
            # the application, so we truncate it instead to clear its contents and reuse
            # it in the same session.
            os.truncate(cublasmp_logfile, 0)
        except FileNotFoundError:
            pass

    truncate_log()  # in case the previous test hasn't used this fixture

    yield cublasmp_logfile

    truncate_log()


def test_wrong_distribution(nvmath_distributed):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    valid_nranks = (2, 4, 8)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    process_grid = ProcessGrid(shape=(1, nranks), layout=ProcessGrid.Layout.ROW_MAJOR)

    global_shape = (64, 64)
    assert global_shape[1] % nranks == 0

    # ERROR: all ranks must have the same dim 0 length
    nrows = 60 if rank == 0 else global_shape[0]
    ncols = global_shape[1] // nranks  # partition on dim 1
    a = np.zeros((nrows, ncols), dtype=np.float32)
    a = np.asfortranarray(a)

    distributions = [BlockCyclic(process_grid, block_sizes=None)] * 3
    with pytest.raises(ValueError, match="The problem size is inconsistent across processes"):
        _ = nvmath.distributed.linalg.advanced.Matmul(a, a, distributions=distributions)


@pytest.mark.parametrize("symmetric_memory", [False, True])
def test_symmetric_memory(symmetric_memory, nvmath_distributed, check_symmetric_memory_leaks):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    if not nvmath.distributed._internal.nvshmem.is_initialized():
        pytest.skip("NVSHMEM is not initialized")

    m, n, k = 64, 32, 48
    a_shape = (k // nranks, m)
    b_shape = (k // nranks, n)

    import cupy as cp

    if symmetric_memory:
        # allocate a and b on symmetric memory
        a = nvmath.distributed.allocate_symmetric_memory(a_shape, cp, dtype=cp.float32, axis_order="F")
        b = nvmath.distributed.allocate_symmetric_memory(b_shape, cp, dtype=cp.float32, axis_order="F")
    else:
        with device_ctx(device_id):
            a = cp.asfortranarray(cp.zeros(a_shape))
            b = cp.asfortranarray(cp.zeros(b_shape))

    with device_ctx(device_id):
        a[:] = cp.random.rand(*a_shape)
        b[:] = cp.random.rand(*b_shape)
        stream = cp.cuda.Stream()

    distributions = [Slab.X, Slab.X, Slab.Y]
    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = True
    d = nvmath.distributed.linalg.advanced.matmul(a, b, distributions=distributions, qualifiers=qualifiers, stream=stream)

    stream.synchronize()

    d = dist_wrap_operand(d)
    assert d.device_id == device_id
    assert d.is_symmetric_memory == symmetric_memory

    if symmetric_memory:
        nvmath.distributed.free_symmetric_memory(a, b, d.tensor)


@pytest.mark.parametrize("global_size", [32, 64, 48, 1024])
def test_matmul_execute_sequence(global_size, nvmath_distributed, check_symmetric_memory_leaks):
    """Calculate A^4 where A is a square matrix, by creating and planning three separate
    matmuls, which then execute in sequence."""

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    valid_nranks = (1, 2, 4, 8)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    assert global_size % nranks == 0
    matrix_shape = (global_size // nranks, global_size)

    import cupy as cp
    import nccl.core as nccl

    stream = get_or_create_stream(device_id, stream=None, op_package="cupy")
    with device_ctx(device_id):
        a = nccl.cupy.empty(matrix_shape, dtype=cp.float32, order="F")
        a_ = nccl.cupy.empty(matrix_shape, dtype=cp.float32, order="F")
        a[:] = cp.random.rand(*matrix_shape, dtype=cp.float32)
        a_[:] = a[:]

    distributions = [Slab.X] * 3
    mm1 = nvmath.distributed.linalg.advanced.Matmul(a, a_, distributions=distributions)
    mm2 = nvmath.distributed.linalg.advanced.Matmul(a, a_, distributions=distributions)
    mm3 = nvmath.distributed.linalg.advanced.Matmul(a, a_, distributions=distributions)

    grids_cpp = set(mm1.lib_process_grids)
    b_ptr = a_.data.ptr

    mm1.plan()
    mm2.plan()
    mm3.plan()

    with device_ctx(device_id):
        a[:] = mm1.execute()
        a[:] = mm2.execute()
        d = mm3.execute()

    buf_registrations = nvmath.distributed.linalg.advanced.matmulmod._grid_cache.buf_registrations

    for i, mm in enumerate((mm1, mm2, mm3)):
        for grid in grids_cpp:
            assert buf_registrations[(b_ptr, grid)] == 3 - i
        mm.free()
    # Since all Matmul objects share the same B operand, check that B's buffer is only
    # deregistered when no longer referenced by any Matmul.
    assert len(buf_registrations) == 0

    a_global = gather_array(to_host(dist_wrap_operand(a_), device_id, stream), 0, process_group, rank)
    result_global = gather_array(to_host(dist_wrap_operand(d), device_id, stream), 0, process_group, rank)
    if rank == 0:
        a = a_global.tensor
        expected = a @ a @ a @ a
        assert_close(result_global, wrap_operand(expected), rtol=1e-5, atol=1e-5)


def generate_process_grids(only_2d=False):
    """Generate all possible process grids for the current number of MPI processes."""

    if "TORCHELASTIC_RUN_ID" in os.environ:
        nranks = int(os.environ["WORLD_SIZE"])
    else:
        from mpi4py import MPI

        nranks = MPI.COMM_WORLD.Get_size()

    # Return process grids as tuples of process grid shape and layout. We can't create
    # ProcessGrid objects here because nvmath.distributed has not been initialized yet.
    process_grids = []
    for i in range(1, nranks + 1):
        for j in range(1, nranks + 1):
            if only_2d and (i == 1 or j == 1):
                continue
            if i * j == nranks:
                process_grids.append(((i, j), ProcessGrid.Layout.COL_MAJOR))
                process_grids.append(((i, j), ProcessGrid.Layout.ROW_MAJOR))
    return process_grids


algo_str_to_enum = {
    "fallback Matmul": 0,
    "generic Matmul": 1,  # SUMMA algo
    "Matmul + ReduceScatter": 2,
    "AllGather + Matmul": 3,
    "Matmul + AllReduce": 4,
    "local Matmul": 5,
}


def read_algo_from_log(logfile_path, cublasMp_version) -> int | None:
    with open(logfile_path) as logfile:
        # NOTE: need to call mm.execute() to see this printed to the logfile.
        if cublasMp_version >= 700:
            regexAlgo = re.compile(r"\[cublasMpMatmul\] Using (.*)$")
        else:
            regexAlgo = re.compile(r"\[cublasMpMatmul\] using matmul algo (\d+)$")
        for line in logfile:
            m = regexAlgo.search(line)
            if m:
                if cublasMp_version >= 700:
                    algo = m.group(1)
                    if algo not in algo_str_to_enum:
                        # The regex pattern for cuBLASMp 0.7+ is very generic, so
                        # continue searching just in case.
                        continue
                    return algo_str_to_enum[algo]
                else:
                    return int(m.group(1))
    return None


def skip_test_uniform_1d_distributions(
    package,
    input_memory_space,
    M_N_K,
    transA,
    transB,
    A_distribution,
    B_distribution,
    C_distribution,
    input_C,
    inplace,
    epilog_AR,
    reset_method,
    register_B_with_nccl_symmetric_memory,
):
    if input_memory_space == "cpu" and register_B_with_nccl_symmetric_memory:
        # register_B_with_nccl_symmetric_memory doesn't apply with CPU operands
        # because B is always registered in this case.
        return True

    if inplace and not input_C:
        return True

    if epilog_AR:
        if not (transA and not transB):
            # GEMM+AR algo only supported for TN
            return True
        if not (A_distribution == "R" and B_distribution == "R" and C_distribution == "C"):
            # GEMM+AR algo requires A and B row-wise and C col-wise
            return True

    if package == "numpy" and input_memory_space != "cpu":
        return True  # numpy only supports CPU memory space
    if package == "cupy" and input_memory_space != "gpu":
        return True  # cupy only supports GPU memory space

    # Pin the unchecked path to a single size to keep the test matrix manageable.
    if reset_method == "unchecked" and M_N_K != (64, 64, 64):
        return True


@pytest.mark.uncollect_if(func=skip_test_uniform_1d_distributions)
@pytest.mark.parametrize("package", ["numpy", "cupy", "torch"])
@pytest.mark.parametrize("input_memory_space", ["cpu", "gpu"])
@pytest.mark.parametrize("M_N_K", [(64, 64, 64), (128, 96, 64), (64, 128, 64)])
@pytest.mark.parametrize("transA", [True, False])
@pytest.mark.parametrize("transB", [True, False])
@pytest.mark.parametrize("A_distribution", ["R", "C"])
@pytest.mark.parametrize("B_distribution", ["R", "C"])
@pytest.mark.parametrize("C_distribution", ["R", "C"])  # same distribution applies to D
@pytest.mark.parametrize("input_C", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("epilog_AR", [False, True])
@pytest.mark.parametrize("reset_method", ["checked", "unchecked"])
@pytest.mark.parametrize("register_B_with_nccl_symmetric_memory", [False, True])
def test_uniform_1d_distributions(
    package,
    input_memory_space,
    M_N_K,
    transA,
    transB,
    A_distribution,
    B_distribution,
    C_distribution,
    input_C,
    inplace,
    epilog_AR,
    reset_method,
    register_B_with_nccl_symmetric_memory,
    nvmath_distributed,
    cublasmp_logfile_with_cleanup,
    check_symmetric_memory_leaks,
):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    valid_nranks = (1, 2, 4, 8)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    try:
        pkg = package_name_to_package[package]
    except KeyError:
        pytest.skip(f"{package} is not available")

    M, N, K = M_N_K
    assert M % nranks == 0
    assert N % nranks == 0
    assert K % nranks == 0

    assert all(d in ("C", "R") for d in (A_distribution, B_distribution, C_distribution))

    cublasMp_version = cublasMp.get_version()

    if nranks == 1:
        # With nranks=1 cuBLASMp always does a local GEMM.
        expected_algo = 5  # local GEMM
    else:
        if cublasMp_version >= 1100:
            expected_algo = 1  # SUMMA if none of the others apply.
        else:
            expected_algo = -1  # unknown: could be naive (aka fallback) or SUMMA (aka generic)
        if epilog_AR:
            expected_algo = 4  # GEMM+AR
        elif (
            C_distribution == "R" and A_distribution == ("C" if transA else "R") and B_distribution == ("R" if transB else "C")
        ):
            expected_algo = 3  # AG+GEMM
        elif (
            C_distribution == "C" and A_distribution == ("R" if transA else "C") and B_distribution == ("C" if transB else "R")
        ):
            expected_algo = 2  # GEMM+RS

    # Generate some random numbers and broadcast them because every process
    # must use the same.
    r = np.random.rand(3)
    r[2] = random.randint(0, nranks - 1)
    process_group.broadcast_buffer(r)
    if r[0] < 0.5:
        RowWiseDist = BlockCyclic(ProcessGrid(shape=(nranks, 1)), block_sizes=None)
        assert RowWiseDist._is_row_wise()
    else:
        RowWiseDist = Slab.X

    if r[1] < 0.5:
        ColWiseDist = BlockCyclic(ProcessGrid(shape=(1, nranks)), block_sizes=None)
        assert ColWiseDist._is_col_wise()
    else:
        ColWiseDist = Slab.Y

    if A_distribution == "R":
        if expected_algo == 1:
            # With cuBLASMp >= 0.11 (rsrc, csrc) != (0, 0) is covered by SUMMA.
            first_process = (int(r[2]), 0)
            distribution_A = BlockCyclic(ProcessGrid(shape=(nranks, 1)), block_sizes=None, first_process=first_process)
        else:
            distribution_A = RowWiseDist
        A_shape = (K // nranks, M) if transA else (M // nranks, K)
    else:
        distribution_A = ColWiseDist
        A_shape = (K, M // nranks) if transA else (M, K // nranks)

    if B_distribution == "R":
        distribution_B = RowWiseDist
        B_shape = (N // nranks, K) if transB else (K // nranks, N)
    else:
        distribution_B = ColWiseDist
        B_shape = (N, K // nranks) if transB else (K, N // nranks)

    if C_distribution == "R":
        distribution_C = RowWiseDist
        C_shape = (M // nranks, N) if not epilog_AR else (M, N)
    else:
        distribution_C = ColWiseDist
        C_shape = (M, N // nranks) if not epilog_AR else (M, N)

    stream = None
    if input_memory_space == "gpu":
        stream = get_or_create_stream(device_id, stream=None, op_package=package)

    dtype = np.float32

    def generate_random_matrix(shape, dtype, symmetric_memory=None):
        return generate_random_data(
            np if package != "torch" else pkg,
            input_memory_space,
            shape,
            dtype,
            stream,
            memory_layout="F",
            symmetric_memory=symmetric_memory,
        )

    a_cpu, a = generate_random_matrix(A_shape, dtype)
    b_cpu, b = generate_random_matrix(
        B_shape, dtype, symmetric_memory="nccl" if register_B_with_nccl_symmetric_memory else None
    )
    if input_C:
        beta = 0.8
        c_cpu, c = generate_random_matrix(C_shape, dtype)
        if epilog_AR:
            # For epilog_AR cuBLASMp has each process contribute its C to the result.
            # To get the same result as single-GPU MM, we have to set the values
            # to zero on every rank except one.
            c_cpu.tensor[:] = 7.0 if rank == 0 else 0.0
            with device_ctx(device_id):
                c.tensor[:] = 7.0 if rank == 0 else 0.0
    else:
        beta = c_cpu = c = None

    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = transA
    qualifiers[1]["is_transpose"] = transB
    distributions = [distribution_A, distribution_B, distribution_C]
    # For 1D uniform distribution we don't have to pass blocking sizes and can
    # let Matmul infer them.
    options = {"inplace": inplace}
    with nvmath.distributed.linalg.advanced.Matmul(
        a.tensor,
        b.tensor,
        c=c.tensor if input_C else None,
        beta=beta,
        distributions=distributions,
        qualifiers=qualifiers,
        options=options,
    ) as mm:
        assert M == mm.mm_traits.M
        assert N == mm.mm_traits.N
        assert K == mm.mm_traits.K
        mm.plan(epilog=MatmulEpilog.ALLREDUCE if epilog_AR else None)
        assert expected_algo == mm._expected_algo

        mm_count = 0
        MM_LIMIT = 2
        while True:
            if input_memory_space == "cpu":
                assert len(nvmath.distributed.linalg.advanced.matmulmod._grid_cache.buf_registrations) == len(
                    set(mm.lib_process_grids)
                )
            d = mm.execute()
            if inplace:
                assert d is c.tensor
            elif c is not None:
                assert d is not c.tensor
            mm_count += 1
            d = dist_wrap_operand(d)

            assert d.module is a.module
            assert d.dtype == "float32"
            if input_memory_space == "gpu":
                assert d.device == "cuda"
                d_cpu = to_host(d, device_id, stream)
                # matmul was called with some operands on symmetric memory and others not,
                # so the result won't be on symmetric memory.
                assert not d.is_symmetric_memory
            else:
                assert d.device == "cpu"
                d_cpu = d

            if b.is_symmetric_memory:
                free_symmetric_memory(b.tensor)

            if isinstance(distributions[0], BlockCyclic) and distributions[0].first_process != (0, 0):
                # Redistribute A to a BlockCyclic distribution with first_process=(0,0)
                # before gathering.
                assert distributions[0].process_grid.shape == (nranks, 1)
                assert distributions[0].first_process[0] > 0
                rank_adjusted = (rank - distributions[0].first_process[0]) % nranks
                mb, nb = A_shape

                lower = (mb * rank_adjusted, 0)
                upper = (mb * rank_adjusted + mb, nb)
                input_box = Box(lower, upper)

                lower = (mb * rank, 0)
                upper = (mb * rank + mb, nb)
                output_box = Box(lower, upper)

                a_cpu = nvmath.distributed.distribution.redistribute(a_cpu.tensor, input_box, output_box)
                a_cpu = dist_wrap_operand(a_cpu)

            a_global = gather_array(a_cpu, 0 if A_distribution == "R" else 1, process_group, rank)
            b_global = gather_array(b_cpu, 0 if B_distribution == "R" else 1, process_group, rank)
            if epilog_AR:
                # C/D is not actually distributed (it's replicated on all processes).
                if input_C:
                    c_global = c_cpu
                d_global = d_cpu
            else:
                if input_C:
                    c_global = gather_array(c_cpu, 0 if C_distribution == "R" else 1, process_group, rank)
                d_global = gather_array(d_cpu, 0 if C_distribution == "R" else 1, process_group, rank)
            if rank == 0:
                if input_C:
                    assert c_global.shape == (M, N)
                assert d_global.shape == (M, N)
                single_gpu_result = nvmath.linalg.advanced.matmul(
                    a_global.tensor.T if transA else a_global.tensor,
                    b_global.tensor.T if transB else b_global.tensor,
                    c=c_global.tensor if input_C else None,
                    beta=beta,
                    options=options,
                )
                single_gpu_result = wrap_operand(single_gpu_result)
                try:
                    if inplace:
                        assert single_gpu_result.tensor is c_global.tensor

                    assert_close(d_global, single_gpu_result, rtol=1e-5, atol=1e-5)

                    if os.environ.get("CUBLASMP_ALGO_CHECK") == "1":
                        algo = read_algo_from_log(cublasmp_logfile_with_cleanup, cublasMp_version)
                        assert algo is not None, "Couldn't determine the distributed matmul algorithm used"
                        if expected_algo == -1:
                            assert algo in (0, 1), (
                                f"cuBLASMp didn't run the expected distributed algorithm: algo is {algo}, "
                                f"expected algo is one of (0, 1)"
                            )
                        else:
                            assert algo == expected_algo, (
                                f"cuBLASMp didn't run the expected distributed algorithm: algo is {algo}, "
                                f"expected algo is {expected_algo}"
                            )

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

            if mm_count == MM_LIMIT:
                break

            # Reset operands.
            a_cpu, a = generate_random_matrix(A_shape, dtype)
            b_cpu, b = generate_random_matrix(
                B_shape, dtype, symmetric_memory="nccl" if register_B_with_nccl_symmetric_memory else None
            )
            if input_C:
                beta = 0.5
                c_cpu, c = generate_random_matrix(C_shape, dtype)
                if epilog_AR:
                    # For epilog_AR cuBLASMp has each process contribute its C to
                    # the result. To get the same result as single-GPU MM, we have
                    # to set the values to zero on every rank except one.
                    c_cpu.tensor[:] = 10.0 if rank == 0 else 0.0
                    with device_ctx(device_id):
                        c.tensor[:] = 10.0 if rank == 0 else 0.0
            else:
                beta = c_cpu = c = None
            reset_kwargs = {"a": a.tensor, "b": b.tensor, "c": c.tensor if c is not None else None, "beta": beta}
            if reset_method == "unchecked":
                mm.reset_operands_unchecked(**reset_kwargs)
            else:
                mm.reset_operands(**reset_kwargs)


@pytest.mark.parametrize("M_N_K", [(64, 64, 64), (128, 96, 64), (64, 128, 64)])
@pytest.mark.parametrize("transA", [True, False])
@pytest.mark.parametrize("transB", [True, False])
@pytest.mark.parametrize("input_C", [False, True])
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("process_grid", generate_process_grids(only_2d=True))
def test_2d_block(
    M_N_K,
    transA,
    transB,
    input_C,
    cyclic,
    process_grid,
    nvmath_distributed,
    cublasmp_logfile_with_cleanup,
    check_symmetric_memory_leaks,
):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks

    valid_nranks = (1, 2, 4)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    M, N, K = M_N_K
    assert M % nranks == 0
    assert N % nranks == 0
    assert K % nranks == 0

    cublasMp_version = cublasMp.get_version()

    if cublasMp_version < 1100:
        # Note: cuBLASMp 0.11 dropped the fallback algorithm.
        pytest.skip("cuBLASMp fallback algorithm has issues")

    # Use the same process grid for A, B and C/D.
    process_grid = ProcessGrid(shape=process_grid[0], layout=process_grid[1])
    distribution = BlockCyclic(process_grid, block_sizes=(4, 4) if cyclic else None)

    A_shape = distribution.shape(rank, (K, M) if transA else (M, K))
    B_shape = distribution.shape(rank, (N, K) if transB else (K, N))
    C_shape = distribution.shape(rank, (M, N))

    a = np.asfortranarray(np.random.rand(*A_shape).astype(np.float32))
    b = np.asfortranarray(np.random.rand(*B_shape).astype(np.float32))
    if input_C:
        beta = 0.8
        c = np.asfortranarray(np.random.rand(*C_shape).astype(np.float32))
    else:
        beta = c = None

    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = transA
    qualifiers[1]["is_transpose"] = transB
    with nvmath.distributed.linalg.advanced.Matmul(
        a,
        b,
        c=c,
        beta=beta,
        distributions=[distribution] * 3,
        qualifiers=qualifiers,
        options={"inplace": False},
    ) as mm:
        # Check that the global matrix sizes were inferred correctly.
        assert M == mm.mm_traits.M
        assert N == mm.mm_traits.N
        assert K == mm.mm_traits.K
        mm.plan()
        assert mm._expected_algo in (-1, 0, 5)  # unknown or naive or local
        d = mm.execute()

    nprow, npcol = process_grid.shape
    myprow = rank % nprow if process_grid.layout == ProcessGrid.Layout.COL_MAJOR else rank // npcol
    mypcol = rank // nprow if process_grid.layout == ProcessGrid.Layout.COL_MAJOR else rank % npcol

    def gather_matrix(matrix, mb, nb, global_shape):
        # Redistribute matrix to 1D column-wise (partitioning on Y) to be able to gather it.
        lower = (myprow * mb, mypcol * nb)
        upper = (lower[0] + mb, lower[1] + nb)
        input_box = Box(lower, upper)
        output_box = Box((0, global_shape[1] // nranks * rank), (global_shape[0], global_shape[1] // nranks * (rank + 1)))
        matrix = nvmath.distributed.distribution.redistribute(matrix, input_box, output_box)
        # Gather matrix
        return gather_array(dist_wrap_operand(matrix), 1, process_group, rank)

    # For gather we ignore the cyclic property, it doesn't affect correctness testing
    # since cyclic determines a global permutation of values but the values themselves
    # don't change.
    a_global = gather_matrix(a, A_shape[0], A_shape[1], (K, M) if transA else (M, K))
    b_global = gather_matrix(b, B_shape[0], B_shape[1], (N, K) if transB else (K, N))
    if input_C:
        c_global = gather_matrix(c, C_shape[0], C_shape[1], (M, N))
    d_global = gather_matrix(d, C_shape[0], C_shape[1], (M, N))

    if rank == 0:
        single_gpu_result = nvmath.linalg.advanced.matmul(
            a_global.tensor.T if transA else a_global.tensor,
            b_global.tensor.T if transB else b_global.tensor,
            c=c_global.tensor if input_C else None,
            beta=beta,
        )
        single_gpu_result = wrap_operand(single_gpu_result)
        try:
            assert_close(d_global, single_gpu_result, rtol=1e-5, atol=1e-5)

            if cublasMp_version >= 1100 and os.environ.get("CUBLASMP_ALGO_CHECK") == "1":
                algo = read_algo_from_log(cublasmp_logfile_with_cleanup, cublasMp_version)
                assert algo is not None, "Couldn't determine the distributed matmul algorithm used"
                expected_algo = 1  # SUMMA
                assert algo == expected_algo, (
                    f"cuBLASMp didn't run the expected distributed algorithm: algo is {algo}, expected algo is {expected_algo}"
                )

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


def skip_test_global_shape_inference(global_shape, process_grid, blocking_sizes):
    nprow, npcol = process_grid[0]
    if blocking_sizes != "non-cyclic":
        mb, nb = blocking_sizes
        if nprow != 1 and npcol != 1 and (mb == "all" or nb == "all"):
            return True  # 'all' block size not used for 2D block distributions
        if mb == "all" and nprow != 1:
            return True  # "mb='all' row block size requires (1, N) process grid
        if nb == "all" and npcol != 1:
            return True  # nb='all' col block size requires (N, 1) process grid
    return False


@pytest.mark.uncollect_if(func=skip_test_global_shape_inference)
# This test only uses square matrices.
@pytest.mark.parametrize("global_shape", [64])
@pytest.mark.parametrize("process_grid", generate_process_grids())
@pytest.mark.parametrize(
    "blocking_sizes",
    [
        (1, "all"),
        (2, "all"),
        (3, "all"),
        ("all", 1),
        ("all", 4),
        ("all", 7),
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (4, 3),
        (4, 4),
        (5, 3),
        "non-cyclic",
    ],
)
def test_global_shape_inference(global_shape, process_grid, blocking_sizes, nvmath_distributed):
    """This tests that global shape inference works under a wide range of BlockCyclic
    distributions, generated from all possible 1D and 2D process grids (given the
    number of processes running the test) and various block sizes (cyclic and non-cyclic).
    It doesn't run matmul end-to-end because the block sizes don't match across
    A, B, C/D for matching dimensions."""

    # test parameter with blocking size "all" means that the block size in that dimension
    # is the full length of the global matrix in that dimension. Only used with 1D
    # distributions for the dimension that is not partitioned.

    # Note that for 1D distributions, for the dimension that is not partitioned, a
    # blocking size < 'all' is also valid (it simply means that the process has a number of
    # contiguous blocks), and is in fact used to specify some algorithms in cuBLASMp.

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank

    process_grid = ProcessGrid(shape=process_grid[0], layout=process_grid[1])
    nprow, npcol = process_grid.shape

    if blocking_sizes == "non-cyclic":
        mb = math.ceil(global_shape / nprow)
        nb = math.ceil(global_shape / npcol)
    else:
        mb, nb = blocking_sizes
        if mb == "all":
            mb = global_shape
        if nb == "all":
            nb = global_shape

    myprow = rank % nprow if process_grid.layout == ProcessGrid.Layout.COL_MAJOR else rank // npcol
    mypcol = rank // nprow if process_grid.layout == ProcessGrid.Layout.COL_MAJOR else rank % npcol

    local_nrows = cublasMp.numroc(global_shape, mb, myprow, 0, nprow)
    local_ncols = cublasMp.numroc(global_shape, nb, mypcol, 0, npcol)

    total_elements = np.array([local_nrows * local_ncols], dtype=np.int64)
    process_group.allreduce_buffer(total_elements, op=ReductionOp.SUM)
    assert total_elements == global_shape * global_shape

    a = np.zeros((local_nrows, local_ncols))
    a = np.asfortranarray(a)

    distributions = [BlockCyclic(process_grid, (mb, nb))] * 3
    mm = nvmath.distributed.linalg.advanced.Matmul(a, a, distributions=distributions)
    # Check that the global matrix sizes were inferred correctly.
    assert mm.mm_traits.M == mm.mm_traits.N == mm.mm_traits.K == global_shape
    mm.free()


def valid_matrix_dtypes():
    SUPPORTED_TYPES = nvmath.linalg._internal.typemaps.SUPPORTED_TYPES
    # cupy doesn't support complex32
    return [dt for dt in SUPPORTED_TYPES if dt != "complex32"]


def is_invalid_compute_and_dtype_combination(
    compute_type, a_dtype, b_dtype, c_dtype, d_dtype, M_N_K, algo, inplace, block_scaling
):
    assert all(dtype is not None for dtype in (a_dtype, b_dtype, d_dtype))

    if block_scaling == "mxfp8" and NAME_TO_DATA_WIDTH[a_dtype] != 8:
        return True

    if (block_scaling == "nvfp4") ^ (NAME_TO_DATA_WIDTH[a_dtype] == 4):
        return True

    if block_scaling and all(x < 512 for x in M_N_K):
        # NVFP4/MXFP8 requires matrix sizes for local GEMMs that are divisible by 128.
        # Given the matrix sizes that test_dtypes tests for, the simplest way to
        # guarantee this is is to only test NVFP4/MXFP8 with the larger sizes.
        return True

    d_dtype_bitwidth = NAME_TO_DATA_WIDTH[d_dtype]

    if c_dtype is not None:
        if d_dtype_bitwidth <= 8:
            # if d_dtype is FP4/FP8 c_dtype must be FP16
            if NAME_TO_DATA_WIDTH[c_dtype] != 16:
                return True
        elif c_dtype != d_dtype:
            return True

    if inplace and (c_dtype is None or c_dtype != d_dtype):
        return True

    if "complex" in a_dtype or "complex" in d_dtype:
        if not (a_dtype == b_dtype == d_dtype):
            return True
        if a_dtype == "complex64" and not compute_type.startswith("COMPUTE_32F"):
            return True
        if a_dtype == "complex128" and not compute_type.startswith("COMPUTE_64F"):
            return True

    if compute_type in ("COMPUTE_16F", "COMPUTE_16F_PEDANTIC") and a_dtype != "float16":
        return True

    if (compute_type in ("COMPUTE_64F", "COMPUTE_64F_PEDANTIC", "COMPUTE_64F_EMULATED_FIXEDPOINT")) ^ (
        a_dtype in ("float64", "complex128")
    ):
        return True

    if compute_type in (
        "COMPUTE_32F_FAST_16F",
        "COMPUTE_32F_FAST_16BF",
        "COMPUTE_32F_FAST_TF32",
        "COMPUTE_32F_EMULATED_16BFX9",
    ):
        if a_dtype not in ("float32", "complex64"):
            return True
        if not (a_dtype == b_dtype == d_dtype):
            # NOTE: cuBLASLt and cuBLASMp don't throw an error for this case
            # (e.g. a_dtype=float32, b_dtype=float32, d_dtype=float64)
            # but according to docs cuBLASMp doesn't support this, and the result doesn't
            # match cuBLASLt.
            return True

    if compute_type in ("COMPUTE_32F", "COMPUTE_32F_PEDANTIC") and d_dtype_bitwidth == 16 and a_dtype == "float32":
        return True

    if compute_type in ("COMPUTE_32F", "COMPUTE_32F_PEDANTIC") and d_dtype_bitwidth == 64 and a_dtype == "float32":
        return True

    if NAME_TO_DATA_WIDTH[a_dtype] > 8 and NAME_TO_DATA_WIDTH[b_dtype] > 8:
        if a_dtype != b_dtype:
            return True
    else:
        # FP4/FP8
        if d_dtype == "float64" or d_dtype.startswith("complex"):
            return True
        if d_dtype == "float4_e2m1fn_x2" and a_dtype != "float4_e2m1fn_x2" and b_dtype != "float4_e2m1fn_x2":
            return True
        if d_dtype == "float8_e5m2" and a_dtype != "float8_e5m2" and b_dtype != "float8_e5m2":
            return True
        if compute_type != "COMPUTE_32F":
            return True
        if NAME_TO_DATA_WIDTH[a_dtype] != NAME_TO_DATA_WIDTH[b_dtype]:
            return True
        if a_dtype == "float8_e5m2" and b_dtype == "float8_e5m2":
            return True

    if d_dtype_bitwidth <= 8 and NAME_TO_DATA_WIDTH[a_dtype] != d_dtype_bitwidth:
        return True

    if NAME_TO_DATA_WIDTH[a_dtype] == 64 and (NAME_TO_DATA_WIDTH[b_dtype] != 64 or d_dtype_bitwidth != 64):
        return True

    if a_dtype == b_dtype and NAME_TO_DATA_WIDTH[a_dtype] == 16 and d_dtype != a_dtype:
        if compute_type in ("COMPUTE_16F", "COMPUTE_16F_PEDANTIC"):
            return True
        if d_dtype != "float32":
            return True

    if (a_dtype == b_dtype == "bfloat16") and (d_dtype not in ("bfloat16", "float32")):
        return True


# Use the compute_type name instead of the enum value in order to see the name
# in the pytest output instead of an integer code.
@pytest.mark.parametrize(
    "compute_type", [compute_type.name for compute_type in MatmulComputeType if not compute_type.name.startswith("COMPUTE_32I")]
)
@pytest.mark.parametrize("d_dtype", valid_matrix_dtypes())
@pytest.mark.parametrize("M_N_K", [(64, 64, 64), (128, 96, 64), (64, 128, 64), (512, 512, 512)])
@pytest.mark.parametrize("algo", ["AG+GEMM", "GEMM+RS"])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("block_scaling", [None, "mxfp8", "nvfp4"])
def test_dtypes(
    compute_type,
    d_dtype,
    M_N_K,
    algo,
    inplace,
    block_scaling,
    nvmath_distributed,
    subtests,
):
    """Test various combinations of compute_type and matrix dtypes (including mixed and
    narrow-precision) and check that the result matches single-GPU matmul."""

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    if nranks > 1 and block_scaling and algo == "GEMM+RS" and cublasMp.get_version() == 800:
        pytest.xfail("NVFP4/MXFP8 and GEMM+RS expected to fail with cuBLASMp 0.8 (fixed in >=0.8.1)")

    version = nvmath.bindings.cublasLt.get_version()
    if version < 120900 and compute_type == "COMPUTE_32F_EMULATED_16BFX9":
        pytest.skip("COMPUTE_32F_EMULATED_16BFX9 requires CTK >= 12.9.0 (cuBLASLt >= 12.9.0).")
    if cublasMp.get_version() < 700 and compute_type == "COMPUTE_32F_EMULATED_16BFX9":
        pytest.skip("COMPUTE_32F_EMULATED_16BFX9 requires cuBLASMp >= 0.7.")

    if version < 130200 and compute_type == "COMPUTE_64F_EMULATED_FIXEDPOINT":
        pytest.skip("COMPUTE_64F_EMULATED_FIXEDPOINT requires CTK >= 13.1.0 (cuBLASLt >= 13.2.0).")
    if cublasMp.get_version() < 900 and compute_type == "COMPUTE_64F_EMULATED_FIXEDPOINT":
        pytest.skip("COMPUTE_64F_EMULATED_FIXEDPOINT is not supported in this version of cuBLASMp.")

    torch_required = d_dtype in {"float4_e2m1fn_x2", "float8_e4m3fn", "float8_e5m2", "bfloat16"}
    if torch_required and "torch" not in package_name_to_package:
        pytest.skip(f"torch is required for {d_dtype} but is not installed")

    cc = Device(device_id).compute_capability
    if NAME_TO_DATA_WIDTH[d_dtype] <= 8 and cc < (8, 9):
        pytest.skip("FP8 requires compute capability >= 8.9")
    if block_scaling and cc < (10, 0):
        pytest.skip("MXFP8/NVFP4 requires compute capability >= 10.0")

    if block_scaling:
        m, n, k = M_N_K
        if algo == "AG+GEMM" and m // nranks % 128 != 0:
            pytest.skip(
                f"{block_scaling} requires local M ({m // nranks}) to be a multiple of 128 for AG+GEMM (nranks={nranks})"
            )
        elif algo == "GEMM+RS":
            b = 128 if block_scaling == "mxfp8" else 64
            if k // nranks % b != 0:
                pytest.skip(
                    f"{block_scaling} requires local K ({k // nranks}) to be a multiple of {b} for GEMM+RS (nranks={nranks})"
                )

    for a_dtype in valid_matrix_dtypes():
        for b_dtype in valid_matrix_dtypes():
            for c_dtype in [None] + valid_matrix_dtypes():
                if is_invalid_compute_and_dtype_combination(
                    compute_type, a_dtype, b_dtype, c_dtype, d_dtype, M_N_K, algo, inplace, block_scaling
                ):
                    continue

                with subtests.test(
                    msg=f"a_dtype={a_dtype} b_dtype={b_dtype} c_dtype={c_dtype} d_dtype={d_dtype}",
                    i=(a_dtype, b_dtype, c_dtype),
                ):
                    run_test_dtypes(compute_type, a_dtype, b_dtype, c_dtype, d_dtype, M_N_K, algo, inplace, block_scaling)


def run_test_dtypes(
    compute_type,
    a_dtype,
    b_dtype,
    c_dtype,
    d_dtype,
    M_N_K,
    algo,
    inplace,
    block_scaling,
):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    compute_type = MatmulComputeType[compute_type]
    dtypes = (a_dtype, b_dtype, c_dtype, d_dtype)

    torch_required = set(dtypes) & {"float4_e2m1fn_x2", "float8_e4m3fn", "float8_e5m2", "bfloat16"}
    if torch_required and "torch" not in package_name_to_package:
        pytest.skip(f"torch is required for one of {torch_required} but is not installed")

    cc = Device(device_id).compute_capability
    if any(NAME_TO_DATA_WIDTH[dt] <= 8 for dt in dtypes if dt is not None) and cc < (8, 9):
        pytest.skip("FP8 requires compute capability >= 8.9")

    m, n, k = M_N_K
    assert k % nranks == 0

    # Create distributions that we're going to pass to distributed matmul.
    if algo == "AG+GEMM":
        distributions = [Slab.Y, Slab.Y, Slab.X]  # For TN
    elif algo == "GEMM+RS":
        distributions = [Slab.X, Slab.X, Slab.Y]  # For TN
    else:
        raise ValueError(f"test_dtypes doesn't support algo {algo}")

    def transpose_slab(slab):
        if slab.partition_dim == 0:
            return Slab.Y
        return Slab.X

    # Use TN: (k, m) * (k, n) = (m, n)
    # (note that we use x.T on the created matrices so that cuBLASMp sees
    # Fortran memory order)
    # We need to transpose the distribution to get the desired distribution after
    # transposing the matrices.
    a_shape = transpose_slab(distributions[0]).shape(rank, (m, k))
    b_shape = transpose_slab(distributions[1]).shape(rank, (n, k))

    beta = None if c_dtype is None else 1.0 if inplace else 0.6
    if c_dtype is not None:
        c_shape = transpose_slab(distributions[2]).shape(rank, (n, m))

    scales = None
    if torch_required:
        # Allocate all operands with PyTorch.
        import torch

        stream = get_or_create_stream(device_id, stream=None, op_package="torch")
        name_to_dtype = nvmath.internal.tensor_ifc_torch.TorchTensor.name_to_dtype
        if NAME_TO_DATA_WIDTH[a_dtype] >= 8:
            # Transpose to get Fortran order.
            a = (torch.rand(*a_shape, device=f"cuda:{device_id}") * 10).type(name_to_dtype[a_dtype]).T
            b = (torch.rand(*b_shape, device=f"cuda:{device_id}") * 10).type(name_to_dtype[b_dtype]).T
        else:
            a = torch.rand(*a_shape, device=f"cuda:{device_id}", dtype=torch.float32) * 5
            b = torch.rand(*b_shape, device=f"cuda:{device_id}", dtype=torch.float32) * 5
            a = quantize_to_fp4(a, axis=-1).T
            b = quantize_to_fp4(b, axis=-1).T

        if NAME_TO_DATA_WIDTH[a_dtype] <= 8:
            if block_scaling == "mxfp8":
                scales = {
                    "a": nvmath.linalg.advanced.helpers.matmul.create_mxfp8_scale(a, -1),  # 2^-1 = 0.5
                    "b": nvmath.linalg.advanced.helpers.matmul.create_mxfp8_scale(b, -1),  # 2^-1 = 0.5
                }
            elif block_scaling == "nvfp4":
                scales = {
                    "a": create_uniform_fp4_scales(a, 1.0, device=f"cuda:{device_id}"),
                    "b": create_uniform_fp4_scales(b, 0.5, device=f"cuda:{device_id}"),
                }
            else:
                scales = {"a": 0.8, "b": 0.9}
                if NAME_TO_DATA_WIDTH[d_dtype] == 8:
                    scales["d"] = 0.1

        c = None
        if c_dtype is not None:
            c = (torch.rand(*c_shape, device=f"cuda:{device_id}") * 10).type(name_to_dtype[c_dtype]).T
        c_orig = c
        if inplace:
            # Need to make a copy to compare with cuBLASLt.
            c_orig = c.clone()
    else:
        # Allocate all operands with CuPy.
        import cupy as cp

        stream = get_or_create_stream(device_id, stream=None, op_package="cupy")
        name_to_dtype = nvmath.internal.tensor_ifc_numpy.NumpyTensor.name_to_dtype
        with device_ctx(device_id):
            # transpose to get Fortran order
            c = None
            if "complex" in a_dtype:
                assert a_dtype != "complex32"
                float_dtype = cp.float32 if a_dtype == "complex64" else cp.float64
                a = (cp.random.rand(*a_shape, dtype=float_dtype) + 1j * cp.random.rand(*a_shape, dtype=float_dtype)).T
                b = (cp.random.rand(*b_shape, dtype=float_dtype) + 1j * cp.random.rand(*b_shape, dtype=float_dtype)).T
                if c_dtype is not None:
                    c = (cp.random.rand(*c_shape, dtype=float_dtype) + 1j * cp.random.rand(*c_shape, dtype=float_dtype)).T
            else:
                a = (cp.random.rand(*a_shape) * 10).astype(name_to_dtype[a_dtype]).T
                b = (cp.random.rand(*b_shape) * 10).astype(name_to_dtype[b_dtype]).T
                if c_dtype is not None:
                    c = (cp.random.rand(*c_shape) * 10).astype(name_to_dtype[c_dtype]).T
        c_orig = c
        if inplace:
            # Need to make a copy to compare with cuBLASLt.
            c_orig = c.copy()

    options = {
        "compute_type": compute_type,
        "result_type": NAME_TO_DATA_TYPE[d_dtype],
        "inplace": inplace,
        "block_scaling": block_scaling is not None,
    }
    if NAME_TO_DATA_WIDTH[d_dtype] <= 8 and block_scaling is None:
        options["result_amax"] = True
    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    if "complex" in a_dtype:
        qualifiers[0]["is_conjugate"] = qualifiers[0]["is_transpose"] = True
    else:
        qualifiers[0]["is_transpose"] = True
    d = nvmath.distributed.linalg.advanced.matmul(
        a,
        b,
        c=c,
        distributions=distributions,
        beta=beta,
        qualifiers=qualifiers,
        quantization_scales=scales,
        options=options,
    )
    if isinstance(d, Sequence) and len(d) == 2:
        d, aux = d
        aux_global = {}
        if "result_amax" in aux:
            result_amax = np.array([aux["result_amax"].item()])
            process_group.allreduce_buffer(result_amax, op=ReductionOp.MAX)
            aux_global["result_amax"] = float(result_amax[0])

    if block_scaling == "mxfp8" and NAME_TO_DATA_WIDTH[d_dtype] == 8:
        # Apply the d_out scales.
        d = apply_mxfp8_scale(d, aux["d_out_scale"], output_dtype=torch.float32)

    if block_scaling == "nvfp4" and NAME_TO_DATA_WIDTH[d_dtype] == 4:
        # Apply the d_out scales.
        d = unpack_fp4(d, axis=-2)
        expanded_scales = expand_block_scale(
            aux["d_out_scale"], d, BlockScalingFormat.NVFP4, axis=-2, output_dtype=torch.float64
        )
        d = (d.type(torch.float64) * expanded_scales).type(torch.float32)

    if inplace:
        assert d is c
    else:
        assert d is not c
    a = dist_wrap_operand(a)
    b = dist_wrap_operand(b)
    d = dist_wrap_operand(d)
    assert d.shape == distributions[2].shape(rank, (m, n))
    if block_scaling and NAME_TO_DATA_WIDTH[d_dtype] <= 8:
        assert d.dtype == "float32"  # scales were applied above to convert to FP32
    else:
        assert d.dtype == d_dtype
    assert d.module is a.module
    assert d.device == "cuda" and d.device_id == device_id

    c_global = None
    if "complex" in a_dtype:
        a_global = gather_array(
            to_host(dist_wrap_operand(a.tensor), device_id, stream), distributions[0].partition_dim, process_group, rank
        )
        if c is not None:
            c_global = gather_array(
                to_host(dist_wrap_operand(c_orig), device_id, stream), distributions[2].partition_dim, process_group, rank
            )
    else:
        # Unpack prior to gathering, to avoid issues with unsupported dtype operations
        # in gather (e.g. for example torch doesn't implement copy_)
        a_unpacked = unpack_fp4(a.tensor, axis=-2) if NAME_TO_DATA_WIDTH[a_dtype] == 4 else a.tensor
        a_global = gather_array(
            to_host(dist_wrap_operand(a_unpacked.T), device_id, stream), 1 - distributions[0].partition_dim, process_group, rank
        )
        if NAME_TO_DATA_WIDTH[a_dtype] == 4 and rank == 0:
            a_global = wrap_operand(quantize_to_fp4(a_global.tensor, axis=-1))
        if c is not None:
            c_global = gather_array(
                to_host(dist_wrap_operand(c_orig.T), device_id, stream), 1 - distributions[2].partition_dim, process_group, rank
            )
    b_unpacked = unpack_fp4(b.tensor, axis=-2) if NAME_TO_DATA_WIDTH[b_dtype] == 4 else b.tensor
    b_global = gather_array(
        to_host(dist_wrap_operand(b_unpacked.T), device_id, stream), 1 - distributions[1].partition_dim, process_group, rank
    )
    if NAME_TO_DATA_WIDTH[b_dtype] == 4 and rank == 0:
        b_global = wrap_operand(quantize_to_fp4(b_global.tensor, axis=-1))
    d_global = gather_array(to_host(d, device_id, stream), distributions[2].partition_dim, process_group, rank)
    if rank == 0:
        if block_scaling == "mxfp8":
            scales_global = {
                "a": nvmath.linalg.advanced.helpers.matmul.create_mxfp8_scale(a_global.tensor, -1),  # 2^-1 = 0.5
                "b": nvmath.linalg.advanced.helpers.matmul.create_mxfp8_scale(b_global.tensor, -1),  # 2^-1 = 0.5
            }
        elif block_scaling == "nvfp4":
            scales_global = {
                "a": create_uniform_fp4_scales(a_global.tensor, 1.0, device="cpu"),
                "b": create_uniform_fp4_scales(b_global.tensor.T, 0.5, device="cpu"),
            }
        else:
            scales_global = scales
        qualifiers = None
        c = None
        if c_global is not None:
            c = c_global.tensor.T if "complex" not in a_dtype else c_global.tensor
        if "complex" in a_dtype:
            qualifiers = np.zeros((3,), dtype=nvmath.linalg.advanced.matrix_qualifiers_dtype)
            qualifiers[0]["is_conjugate"] = True
            if c_global is None:
                # cuBLASLt fails to query heuristics for conjugate transpose unless
                # C is provided.
                beta = 1.0
                c = np.zeros((m, n), dtype=name_to_dtype[d_dtype])
        if d_dtype == "float4_e2m1fn_x2":
            # If d_dtype is FP4, we have to compare with the FP32 reference instead of
            # cuBLASLt FP4 output. The FP4 output of cuBLASMp and cuBLASLt won't match,
            # even after applying the d_out scales, because cuBLASMp outputs in
            # column-major while nvmath-python cuBLASLt API outputs in row-major, so
            # the d_out scales are generated in a different dimension. This, combined
            # with the limited range of FP4 means that the error of the cuBLASMp and
            # cuBLASLt outputs wrt FP32 reference are different.
            options = options | {"result_type": NAME_TO_DATA_TYPE["float32"]}
            if c is not None:
                c = c.type(torch.float32)
        single_gpu_result = nvmath.linalg.advanced.matmul(
            a_global.tensor if "complex" not in a_dtype else a_global.tensor.T,
            b_global.tensor.T,
            c=c,
            beta=beta,
            qualifiers=qualifiers,
            quantization_scales=scales_global,
            options=options,
        )
        single_gpu_aux = {}
        if isinstance(single_gpu_result, Sequence) and len(single_gpu_result) == 2:
            single_gpu_result, single_gpu_aux = single_gpu_result

        if block_scaling == "mxfp8" and NAME_TO_DATA_WIDTH[d_dtype] == 8:
            # Apply the d_out scales.
            single_gpu_result = apply_mxfp8_scale(single_gpu_result, single_gpu_aux["d_out_scale"], output_dtype=torch.float32)

        if inplace:
            assert single_gpu_result is c
        else:
            assert single_gpu_result is not c

        single_gpu_result = wrap_operand(single_gpu_result)
        try:
            if "result_amax" in single_gpu_aux:
                assert math.isclose(
                    aux_global["result_amax"], single_gpu_aux["result_amax"].item(), rel_tol=1e-3, abs_tol=1e-3
                ), "amax doesn't match cuBLASLt"
            if NAME_TO_DATA_WIDTH[a_global.dtype] <= 4:
                rtol, atol = 2e-1, 1
            elif NAME_TO_DATA_WIDTH[a_global.dtype] <= 16:
                rtol, atol = 1e-1, 1
                if algo == "GEMM+RS" and nranks > 1:
                    # We compare distributed results with single-GPU cuBLASLt results, and
                    # for GEMM+RS a large portion of the computation is done in cuBLASMp
                    # (not delegated to cuBLASLt), and so for FP8 the output difference wrt
                    # cuBLASLt (and thus the rtol) ends up varying depending on kernels,
                    # algorithms and hardware used. This is a conservative rtol to allow
                    # tests to pass on different hardware.
                    rtol = 0.25
            elif compute_type in (
                MatmulComputeType.COMPUTE_32F_FAST_TF32,
                MatmulComputeType.COMPUTE_32F_FAST_16F,
                MatmulComputeType.COMPUTE_32F_FAST_16BF,
            ):
                rtol, atol = 1e-2, 1e-1
            else:
                rtol, atol = 1e-5, 1e-5
            assert_close(d_global, single_gpu_result, rtol, atol)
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


def left_shift_buffer(buf, shift_amount):
    assert shift_amount > 0 and shift_amount < 8
    carry = 0
    # Iterate from the end for left shift
    for i in range(len(buf) - 1, -1, -1):
        next_carry = buf[i] << (8 - shift_amount)  # Bits that will carry to the preceding byte
        buf[i] = buf[i] >> shift_amount  # shift this byte by the required amount of bits
        buf[i] |= carry  # Add the carry from the following byte
        carry = next_carry


def gather_relu_mask(mask, m, n, comm, rank, nranks):
    # Gather the bitmask in such a way that it matches the one returned by cuBLASLt
    # if doing matmul with the global matrices on a single process.
    # This function assumes that the output matrix is partitioned on m
    assert m % nranks == 0  # m must divide evenly for the cases we're considering
    global_relu_aux_shape = relu_aux_mm_shape(m, n)
    my_starting_index = (m // nranks) * rank
    pad_up = math.ceil(my_starting_index / 8)
    pad_down = global_relu_aux_shape[0] - pad_up - mask.shape[0]
    if pad_down < 0:
        mask = np.pad(mask, ((pad_up, 0), (0, 0)), mode="constant", constant_values=0)
        mask = mask[:pad_down, :].copy(order="K")
    else:
        mask = np.pad(mask, ((pad_up, pad_down), (0, 0)), mode="constant", constant_values=0)
    if my_starting_index % 8 != 0:
        for i in range(n):
            left_shift_buffer(mask[:, i], 8 - (my_starting_index % 8))
    assert mask.flags["F_CONTIGUOUS"]
    # Now do a bitwise OR reduce
    from mpi4py import MPI

    if rank == 0:
        comm.Reduce(MPI.IN_PLACE, mask, op=MPI.BOR)
    else:
        comm.Reduce(mask, None, op=MPI.BOR)
    return mask


def remove_mask_padding(mask, m):
    mask = mask[: math.ceil(m / 8), :]
    if m % 8 != 0:
        bit_filter = 255 >> (8 - (m % 8))
        # Set unused bits in the last byte of each column to 0.
        for i in range(mask.shape[1]):
            mask[-1, i] &= bit_filter
    return mask


def skip_test_epilogues(M_N_K, transA, transB, algo, epilogue, fp8):
    if fp8 and M_N_K == (64, 32, 48):
        return True
    if fp8 and any(x % 16 != 0 for x in M_N_K):
        return True
    if fp8 and (transA, transB) != (True, False):
        # FP8 matrix multiplications only support TN
        return True
    # Skip DGELU for now because cuBLAS doesn't support if the inferred ctype is float16
    if epilogue in ("GELU", "GELU_BIAS", "DGELU") and fp8:
        # Not supported by cuBLAS
        return True
    if "BGRAD" in epilogue and fp8:
        # Not supported by cuBLAS
        return True
    if "DRELU" in epilogue and fp8:
        # Not supported by cuBLAS
        return True
    if epilogue == "DEFAULT":
        return True
    if epilogue == "ALLREDUCE":
        return True  # ALLREDUCE is tested in test_uniform_1d_distributions
    if "BGRADA" in epilogue and transA:
        # CUBLASLT_EPILOGUE_BGRADA only works with non-transposed A.
        return True
    # CUBLASLT_EPILOGUE_BGRADB only works with transposed B
    return "BGRADB" in epilogue and not transB


@pytest.mark.uncollect_if(func=skip_test_epilogues)
@pytest.mark.parametrize("M_N_K", [(64, 32, 48), (128, 96, 64), (64, 128, 64), (84, 32, 48)])
@pytest.mark.parametrize("transA", [False, True])
@pytest.mark.parametrize("transB", [False, True])
@pytest.mark.parametrize("algo", ["AG+GEMM", "GEMM+RS"])
# We use the compute_type name instead of the enum value in order to see the name
# in the pytest output instead of an integer code.
@pytest.mark.parametrize("epilogue", [e.name for e in cublasMp.MatmulEpilogue])
@pytest.mark.parametrize("fp8", [False, True])
def test_epilogues(
    M_N_K,
    transA,
    transB,
    algo,
    epilogue,
    fp8,
    nvmath_distributed,
    check_symmetric_memory_leaks,
):
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    epilogue = cublasMp.MatmulEpilogue[epilogue]

    if nranks > 1 and fp8 and algo == "GEMM+RS" and cublasMp.get_version() == 800:
        pytest.xfail("Most epilogues with FP8 and GEMM+RS expected to fail with cuBLASMp 0.8 (fixed in >=0.8.1)")

    if "RELU_AUX" in epilogue.name and not isinstance(process_group, MPIProcessGroup):
        pytest.skip("RELU_AUX tests require MPI")

    m, n, k = M_N_K
    if m % nranks != 0 or n % nranks != 0 or k % nranks != 0:
        pytest.skip(f"M_N_K={M_N_K} dimensions not divisible by nranks={nranks}")

    if fp8 and "torch" not in package_name_to_package:
        pytest.skip("torch is required for FP8 but is not installed")

    if fp8 and Device(device_id).compute_capability < (8, 9):
        pytest.skip("FP8 requires compute capability >= 8.9")

    if algo == "AG+GEMM":
        distributions = [
            Slab.Y if transA else Slab.X,
            Slab.X if transB else Slab.Y,
            Slab.X,
        ]
    elif algo == "GEMM+RS":
        distributions = [
            Slab.X if transA else Slab.Y,
            Slab.Y if transB else Slab.X,
            Slab.Y,
        ]
    else:
        raise ValueError(f"test_epilogues doesn't support algo {algo}")

    a_shape = distributions[0].shape(rank, (m, k) if not transA else (k, m))
    b_shape = distributions[1].shape(rank, (k, n) if not transB else (n, k))

    import cupy as cp

    if fp8:
        # Allocate all operands with PyTorch.
        import torch

        dtype = torch.float8_e4m3fn
        stream = get_or_create_stream(device_id, stream=None, op_package="torch")
        a = (torch.randn(*a_shape[::-1], device=f"cuda:{device_id}") * 10).type(dtype).T
        b = (torch.randn(*b_shape[::-1], device=f"cuda:{device_id}") * 10).type(dtype).T
        scales = {"a": 0.8, "b": 0.9, "d": 0.1}
    else:
        # Allocate all operands with CuPy.
        dtype = cp.float32
        stream = get_or_create_stream(device_id, stream=None, op_package="cupy")
        with device_ctx(device_id):
            a = cp.random.randn(*a_shape).astype(cp.float32)
            b = cp.random.randn(*b_shape).astype(cp.float32)
            a = cp.asfortranarray(a)
            b = cp.asfortranarray(b)
        scales = None

    epilog_inputs = None
    if "BIAS" in epilogue.name:
        # Bias is a vector of length M that is applied to D.
        if distributions[2].partition_dim == 0:
            # D is partitioned on M, so bias input is partitioned too.
            with device_ctx(device_id):
                bias = cp.random.rand(m // nranks, 1).astype(cp.float32)
        else:
            # Bias vector is not partitioned, therefore it's replicated. Generate it
            # on one rank and broadcast to others.
            bias = np.random.rand(m, 1).astype(cp.float32)
            process_group.broadcast_buffer(bias)
            with device_ctx(device_id):
                bias = cp.asarray(bias)
        if fp8:
            # cuBLAS requires FP16 bias with FP8 d_dtype (and doesn't return
            # an error if it isn't)
            bias = torch.as_tensor(bias, dtype=torch.float16)
        epilog_inputs = {"bias": bias}
    elif "DGELU" in epilogue.name:
        # GELU gradient has same shape as D and follows its distribution.
        dummy_dgelu_input_shape = gelu_aux_mm_shape(*distributions[2].shape(rank, (m, n)))
        with device_ctx(device_id):
            dummy_dgelu_input = cp.random.randn(*dummy_dgelu_input_shape).astype(cp.float32)
            dummy_dgelu_input = cp.asfortranarray(dummy_dgelu_input)
        if fp8:
            dummy_dgelu_input = (torch.as_tensor(dummy_dgelu_input) * 10).type(dtype)
        epilog_inputs = {"gelu_aux": dummy_dgelu_input}
    elif "DRELU" in epilogue.name:
        local_m = distributions[2].shape(rank, (m, n))[0]
        if local_m % 8 != 0:
            pytest.skip(f"This test doesn't support local m ({local_m}) not divisible by 8 for DRELU epilogue.")
        relu_local_shape = relu_aux_mm_shape(*distributions[2].shape(rank, (m, n)))
        with device_ctx(device_id):
            dummy_drelu_input_bitmask = cp.random.randint(0, 256, size=math.prod(relu_local_shape), dtype=cp.uint8).reshape(
                relu_local_shape
            )
            dummy_drelu_input_bitmask = cp.asfortranarray(dummy_drelu_input_bitmask)
        epilog_inputs = {"relu_aux": dummy_drelu_input_bitmask}

    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = transA
    qualifiers[1]["is_transpose"] = transB
    with nvmath.distributed.linalg.advanced.Matmul(
        a,
        b,
        distributions=distributions,
        qualifiers=qualifiers,
        quantization_scales=scales,
    ) as mm:
        mm.plan(
            epilog=None if epilogue.name == "DEFAULT" else epilogue,
            epilog_inputs=epilog_inputs,
        )
        # Simple check that re-planning (which is meant to clear any previous
        # epilogue state and cuBLASMp matmul descriptor attributes) works.
        mm.plan(
            epilog=None if epilogue.name == "DEFAULT" else epilogue,
            epilog_inputs=epilog_inputs,
        )
        d = mm.execute()

    aux_out = {}
    if isinstance(d, Sequence) and len(d) == 2:
        d, aux_out = d

    a = dist_wrap_operand(a)
    b = dist_wrap_operand(b)
    d = dist_wrap_operand(d)
    assert d.shape == distributions[2].shape(rank, (m, n))
    assert d.module is a.module
    assert d.device == "cuda" and d.device_id == device_id

    # Gather distributed inputs and outputs for comparison with cuBLASLt.

    a_global = gather_array(to_host(a, device_id, stream), distributions[0].partition_dim, process_group, rank)
    b_global = gather_array(to_host(b, device_id, stream), distributions[1].partition_dim, process_group, rank)
    d_global = gather_array(to_host(d, device_id, stream), distributions[2].partition_dim, process_group, rank)

    if "BIAS" in epilogue.name:
        bias = to_host(wrap_operand(epilog_inputs["bias"]), device_id, stream)
        if distributions[2].partition_dim == 0:
            bias_global = gather_array(dist_wrap_operand(bias.tensor), 0, process_group, rank)
        else:
            bias_global = bias
        if rank == 0:
            epilog_inputs["bias"] = bias_global.tensor

    if "DGELU" in epilogue.name:
        dgelu_input = to_host(wrap_operand(epilog_inputs["gelu_aux"]), device_id, stream)
        # remove padding from dgelu_input if any
        local_m = distributions[2].shape(rank, (m, n))[0]
        dgelu_input = dgelu_input.tensor[:local_m, :]
        dgelu_input_global = gather_array(dist_wrap_operand(dgelu_input), distributions[2].partition_dim, process_group, rank)
        if rank == 0:
            epilog_inputs["gelu_aux"] = np.asfortranarray(dgelu_input_global.tensor)
            epilog_inputs["gelu_aux"] = np.pad(
                epilog_inputs["gelu_aux"], ((0, gelu_aux_mm_shape(m, n)[0] - m), (0, 0)), mode="constant", constant_values=0
            )

    if "DRELU" in epilogue.name:
        drelu_input = to_host(wrap_operand(epilog_inputs["relu_aux"]), device_id, stream)
        # remove padding from drelu_input if any
        local_m = distributions[2].shape(rank, (m, n))[0] // 8
        drelu_input = drelu_input.tensor[:local_m, :]
        drelu_input_global = gather_array(dist_wrap_operand(drelu_input), distributions[2].partition_dim, process_group, rank)
        if rank == 0:
            epilog_inputs["relu_aux"] = np.asfortranarray(drelu_input_global.tensor)
            epilog_inputs["relu_aux"] = np.pad(
                epilog_inputs["relu_aux"],
                ((0, relu_aux_mm_shape(m, n)[0] - (m // 8)), (0, 0)),
                mode="constant",
                constant_values=0,
            )

    if "RELU_AUX" in epilogue.name:
        local_bitmask = dist_wrap_operand(aux_out["relu_aux"])
        local_bitmask = to_host(local_bitmask, device_id, stream)
        if distributions[2].partition_dim == 1:
            # If partitioned on N, we can directly gather the result.
            aux_out["relu_aux"] = gather_array(local_bitmask, 1, process_group, rank)
        else:
            # When D is partitioned on M we can't do a simple gather because
            # depending on the size of M and number of ranks, there could be
            # bytes in the global bitmask that refer to elements in multiple ranks.
            global_bitmask = gather_relu_mask(local_bitmask.tensor, m, n, process_group._mpi_comm, rank, nranks)
            if rank == 0:
                aux_out["relu_aux"] = wrap_operand(global_bitmask)
        if rank == 0:
            # remove the extra padding (it doesn't contain useful data and may
            # remain uninitialized)
            aux_out["relu_aux"] = wrap_operand(remove_mask_padding(aux_out["relu_aux"].tensor, m))
            if fp8:
                # gather_relu_mask converts to numpy, so convert back to torch
                aux_out["relu_aux"] = wrap_operand(torch.as_tensor(aux_out["relu_aux"].tensor))

    if "GELU_AUX" in epilogue.name:
        gelu_aux = dist_wrap_operand(aux_out["gelu_aux"])
        gelu_aux = to_host(gelu_aux, device_id, stream)
        # remove padding from gelu_aux if any
        local_m = distributions[2].shape(rank, (m, n))[0]
        gelu_aux = gelu_aux.tensor[:local_m, :]
        gelu_aux_global = gather_array(dist_wrap_operand(gelu_aux), distributions[2].partition_dim, process_group, rank)
        aux_out["gelu_aux"] = gelu_aux_global

    if "BGRAD" in epilogue.name:
        bgrad_out = dist_wrap_operand(aux_out[epilogue.name.lower()])
        bgrad_out = to_host(bgrad_out, device_id, stream)
        # For BGRAD and BGRADA, epilogue output distribution follows distribution
        # of inputs (M dimension is always partitioned with AG+GEMM and never
        # partitioned with GEMM+RS).
        # For BGRADB, epilogue output is always replicated.
        do_gather = algo == "AG+GEMM" and "BGRADB" not in epilogue.name
        if do_gather:
            bgrad_out_global = gather_array(bgrad_out, distributions[2].partition_dim, process_group, rank)
        else:
            bgrad_out_global = bgrad_out
        aux_out[epilogue.name.lower()] = bgrad_out_global

    if rank == 0:
        if "BGRAD" in epilogue.name:
            # Some epilogues require matrices in column-order (and the gather helpers always
            # return row-major order).
            a_global = wrap_operand(np.asfortranarray(a_global.tensor))
            b_global = wrap_operand(np.asfortranarray(b_global.tensor))
        if fp8:

            def to_col_major(t):
                new_t = torch.empty(t.shape[::-1], dtype=t.dtype, device=t.device)
                new_t.T[:] = t
                return new_t.T

            a_global = wrap_operand(to_col_major(a_global.tensor))
            b_global = wrap_operand(to_col_major(b_global.tensor))

        single_gpu_result = nvmath.linalg.advanced.matmul(
            a_global.tensor.T if transA else a_global.tensor,
            b_global.tensor.T if transB else b_global.tensor,
            quantization_scales=scales,
            epilog=None if epilogue.name == "DEFAULT" else cublasLt.Epilogue[epilogue.name],
            epilog_inputs=epilog_inputs,
        )
        single_gpu_aux_out = {}
        if isinstance(single_gpu_result, Sequence) and len(single_gpu_result) == 2:
            single_gpu_result, single_gpu_aux_out = single_gpu_result
            if epilogue.name.startswith("RELU"):
                # remove the extra padding (it doesn't contain useful data and may
                # remain uninitialized)
                single_gpu_aux_out["relu_aux"] = remove_mask_padding(single_gpu_aux_out["relu_aux"], m)
            elif epilogue.name.startswith("GELU"):
                single_gpu_aux_out["gelu_aux"] = single_gpu_aux_out["gelu_aux"][:m, :]  # remove padding if any
        single_gpu_result = wrap_operand(single_gpu_result)
        try:
            if fp8:
                rtol, atol = 1e-1, 1
                if algo == "GEMM+RS":
                    rtol = 0.15
            else:
                rtol, atol = 1e-5, 1e-5
            assert_close(d_global, single_gpu_result, rtol=rtol, atol=atol)
            for out_name in aux_out:
                arr1 = aux_out[out_name]
                arr2 = wrap_operand(single_gpu_aux_out[out_name])
                if "RELU_AUX" in epilogue.name:
                    # RELU_AUX output is a bitmask. Check that the number of differing bits
                    # between cuBLASMp and cuBLASLt bitmasks is below a threshold.
                    if fp8:
                        diff_bits = arr1.tensor.numpy() ^ arr2.tensor.numpy()
                    else:
                        diff_bits = arr1.tensor ^ arr2.tensor
                    error = np.sum(np.bitwise_count(diff_bits)) / (arr1.tensor.nbytes * 8)
                    assert error < 1e-3, f"Fraction of different bits is {error}"
                else:
                    if fp8:
                        rtol, atol = 1e-1, 1
                    elif "BGRAD" in epilogue.name:
                        rtol, atol = 1e-3, 1e-3
                    else:
                        rtol, atol = 1e-5, 1e-5
                    assert_close(arr1, arr2, rtol=rtol, atol=atol)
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


def test_replan_bias_epilog_then_no_epilog(nvmath_distributed, check_symmetric_memory_leaks):
    """
    Plan a distributed matmul with the BIAS epilog, then re-plan the same Matmul instance
    without any epilog and execute it again.
    """
    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    import cupy as cp

    m, n, k = 128, 64, 64
    if m % nranks != 0 or n % nranks != 0 or k % nranks != 0:
        pytest.skip(f"M_N_K=({m}, {n}, {k}) dimensions not divisible by nranks={nranks}")

    # A (m, k) is partitioned on M, B (k, n) on N, and D (m, n) on M.
    dist_a, dist_b, dist_d = Slab.X, Slab.Y, Slab.X

    a_shape = dist_a.shape(rank, (m, k))
    b_shape = dist_b.shape(rank, (k, n))
    with device_ctx(device_id):
        stream = cp.cuda.Stream()
        with stream:
            a = cp.asfortranarray((cp.random.randn(*a_shape) * 0.1).astype(cp.float32))
            b = cp.asfortranarray((cp.random.randn(*b_shape) * 0.1).astype(cp.float32))
            bias = cp.asfortranarray((cp.random.randn(m // nranks) * 0.1).astype(cp.float32))

    with nvmath.distributed.linalg.advanced.Matmul(
        a,
        b,
        distributions=[dist_a, dist_b, dist_d],
        stream=stream,
    ) as mm:
        # Plan with the BIAS epilog and execute.
        mm.plan(epilog=nvmath.distributed.linalg.advanced.MatmulEpilog.BIAS, epilog_inputs={"bias": bias}, stream=stream)
        d_bias = mm.execute(stream=stream)

        # Re-plan the same instance without any epilog and execute again.
        mm.plan(stream=stream)
        d_plain = mm.execute(stream=stream)

    # Redistribute the distributed inputs and outputs to FullyReplicated so that
    # every rank has the full matrices.
    fully_replicated = FullyReplicated()
    a_full = redistribute(a, dist_a, fully_replicated, stream=stream)
    b_full = redistribute(b, dist_b, fully_replicated, stream=stream)
    bias_full = redistribute(bias, dist_a, fully_replicated, stream=stream)
    d_bias_full = redistribute(d_bias, dist_d, fully_replicated, stream=stream)
    d_plain_full = redistribute(d_plain, dist_d, fully_replicated, stream=stream)

    # Compare against single-GPU matmuls on every rank.
    with device_ctx(device_id), stream:
        ref_bias = nvmath.linalg.advanced.matmul(
            a_full,
            b_full,
            epilog=nvmath.linalg.advanced.MatmulEpilog.BIAS,
            epilog_inputs={"bias": bias_full},
        )
        ref_plain = nvmath.linalg.advanced.matmul(a_full, b_full)

        assert cp.allclose(d_bias_full, ref_bias, rtol=1e-3, atol=1e-3)
        assert cp.allclose(d_plain_full, ref_plain, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("input_memory_space", ["cpu", "gpu"])
@pytest.mark.parametrize("with_c", [False, True], ids=["no_c", "with_c"])
def test_release_operands_refcount(input_memory_space, with_c, nvmath_distributed):
    """
    Test that after release_operands(), the refcounts of user-provided
    main operands (a, b, c) return to their initial values.
    """
    if input_memory_space == "gpu":
        cp = pytest.importorskip("cupy")

    distributed_ctx = nvmath.distributed.get_context()
    nranks = distributed_ctx.process_group.nranks
    device_id = distributed_ctx.device_id

    valid_nranks = (1, 4)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    n = 128
    local_shape = (n // nranks, n)

    # Starting from Python 3.14, sys.getrefcount() behavior changes due to
    # LOAD_FAST_BORROW, a bytecode optimization that skips the refcount
    # increment when the compiler's lifetime analysis can prove the local
    # variable outlives the stack reference.  Whether the optimization
    # applies can vary between load sites depending on code structure.
    # Pre-assigning a, b, c here ensures consistent behavior across all
    # sys.getrefcount() calls.
    # See https://github.com/python/cpython/issues/130704 for example.
    a = None
    b = None
    c = None

    if input_memory_space == "gpu":
        with device_ctx(device_id):
            a = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
            b = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
            c = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32) if with_c else None
    else:
        a = np.asfortranarray(np.random.rand(*local_shape), dtype=np.float32)
        b = np.asfortranarray(np.random.rand(*local_shape), dtype=np.float32)
        c = np.asfortranarray(np.random.rand(*local_shape), dtype=np.float32) if with_c else None

    initial_refs = {"a": sys.getrefcount(a), "b": sys.getrefcount(b)}
    if c is not None:
        initial_refs["c"] = sys.getrefcount(c)

    mm = nvmath.distributed.linalg.advanced.Matmul(
        a,
        b,
        c=c,
        beta=1.0 if with_c else None,
        distributions=[Slab.X] * 3,
        options={"inplace": False},
    )
    mm.plan()
    result = mm.execute()
    with check_freed_after(result, "The caller should hold the only reference to the result buffer"):
        del result

    mm.release_operands()

    assert sys.getrefcount(a) == initial_refs["a"]
    assert sys.getrefcount(b) == initial_refs["b"]
    if c is not None:
        assert sys.getrefcount(c) == initial_refs["c"]

    mm.free()


def test_release_operands_preserves_scale_container(nvmath_distributed):
    torch = pytest.importorskip("torch")
    ctx = nvmath.distributed.get_context()
    if Device(ctx.device_id).compute_capability < (8, 9):
        pytest.skip("FP8 requires compute capability >= 8.9")

    device = f"cuda:{ctx.device_id}"
    n = 16 * ctx.process_group.nranks
    a = torch.ones((16, n), device=device).to(torch.float8_e4m3fn).T
    scale_a = torch.ones(1, dtype=torch.float32, device=device)
    scales = nvmath.distributed.linalg.advanced.MatmulQuantizationScales(a=scale_a, b=2.0, d=1.0)
    qualifiers = np.zeros(3, dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = True

    with nvmath.distributed.linalg.advanced.Matmul(
        a, a, distributions=[Slab.Y, Slab.Y, Slab.X], qualifiers=qualifiers, quantization_scales=scales
    ) as mm:
        assert mm.quantization_scales is not scales
        assert mm.quantization_scales.a is scale_a
        mm.release_operands()

    assert scales.a is scale_a
    assert (scales.b, scales.d) == (2.0, 1.0)


def test_release_operands_cpu_inplace(nvmath_distributed):
    """
    Test that release_operands() releases cpu_c_ref for CPU inplace case.
    """
    nranks = nvmath.distributed.get_context().process_group.nranks

    valid_nranks = (1, 4)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    n = 128
    local_shape = (n // nranks, n)

    a = np.asfortranarray(np.random.rand(*local_shape), dtype=np.float32)
    b = np.asfortranarray(np.random.rand(*local_shape), dtype=np.float32)
    c = np.asfortranarray(np.random.rand(*local_shape), dtype=np.float32)

    initial_refcount_c = sys.getrefcount(c)
    mm = nvmath.distributed.linalg.advanced.Matmul(
        a,
        b,
        c=c,
        beta=1.0,
        distributions=[Slab.X] * 3,
        options={"inplace": True},
    )
    mm.plan()
    result = mm.execute()
    assert sys.getrefcount(c) > initial_refcount_c, (
        f"c refcount after execute: {sys.getrefcount(c)}, expected > {initial_refcount_c}. "
        f"cpu_c_ref should hold a reference to c for inplace."
    )
    del result
    mm.release_operands()

    assert sys.getrefcount(c) == initial_refcount_c
    mm.free()


def test_release_operands_then_execute_fails(nvmath_distributed):
    """
    Test that execute() raises after release_operands().
    """
    cp = pytest.importorskip("cupy")

    distributed_ctx = nvmath.distributed.get_context()
    nranks = distributed_ctx.process_group.nranks
    device_id = distributed_ctx.device_id

    valid_nranks = (1, 4)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    n = 128
    local_shape = (n // nranks, n)

    with device_ctx(device_id):
        a = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
        b = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)

    mm = nvmath.distributed.linalg.advanced.Matmul(a, b, distributions=[Slab.X] * 3)
    mm.plan()
    _ = mm.execute()
    mm.release_operands()
    with pytest.raises(RuntimeError, match="cannot be performed after the operands have been released"):
        mm.execute()

    mm.free()


@pytest.mark.parametrize("reset_method", ["checked", "unchecked"])
@pytest.mark.parametrize("package", ["cupy", "numpy"])
@pytest.mark.parametrize("release_first", [True, False], ids=["after_release", "without_release"])
def test_reset_operands(nvmath_distributed, reset_method, package, release_first):
    """
    Test that reset_operands() / reset_operands_unchecked() works for both
    CPU and GPU operands, with and without a prior release_operands() call.

    The without_release + numpy + unchecked combination specifically exercises
    the code path where the CPU branch in reset_operands_unchecked_impl must
    preserve DistributedTensor wrappers (via copy_) so that
    _set_result_sheap_flag can access is_symmetric_memory.
    """
    distributed_ctx = nvmath.distributed.get_context()
    nranks = distributed_ctx.process_group.nranks
    device_id = distributed_ctx.device_id

    valid_nranks = (1, 4)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    n = 128
    local_shape = (n // nranks, n)

    if package == "cupy":
        cp = pytest.importorskip("cupy")
        with device_ctx(device_id):
            a = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
            b = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
            a_new = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
            b_new = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
    else:
        a = np.asfortranarray(np.random.rand(*local_shape).astype(np.float32))
        b = np.asfortranarray(np.random.rand(*local_shape).astype(np.float32))
        a_new = np.asfortranarray(np.random.rand(*local_shape).astype(np.float32))
        b_new = np.asfortranarray(np.random.rand(*local_shape).astype(np.float32))

    mm = nvmath.distributed.linalg.advanced.Matmul(a, b, distributions=[Slab.X] * 3)
    mm.plan()
    _ = mm.execute()
    if release_first:
        mm.release_operands()
    if reset_method == "unchecked":
        mm.reset_operands_unchecked(a=a_new, b=b_new)
    else:
        mm.reset_operands(a=a_new, b=b_new)
    result = mm.execute()
    assert result is not None

    mm.free()


@pytest.mark.parametrize("with_release", [False, True], ids=["without_release", "after_release"])
def test_reset_operands_all_none(nvmath_distributed, with_release):
    """reset_operands() with all-None always raises ValueError.
    See assert_reset_to_none_behavior."""
    cp = pytest.importorskip("cupy")
    distributed_ctx = nvmath.distributed.get_context()
    nranks = distributed_ctx.process_group.nranks
    device_id = distributed_ctx.device_id

    valid_nranks = (1, 4)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    n = 128
    local_shape = (n // nranks, n)
    with device_ctx(device_id):
        a = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
        b = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)

    with nvmath.distributed.linalg.advanced.Matmul(a, b, distributions=[Slab.X] * 3) as mm:
        mm.plan()
        assert_reset_to_none_behavior(
            with_release=with_release,
            single_operand=False,
            obj=mm,
        )


@pytest.mark.parametrize("scale_kind", ["scalar", "tensor", "mxfp8", "nvfp4"])
@pytest.mark.parametrize("use_cuda", [True, False])
@pytest.mark.parametrize("algo", ["AG+GEMM", "GEMM+RS"])
def test_reset_quantization_scales_after_release(nvmath_distributed, scale_kind, use_cuda, algo):
    torch = pytest.importorskip("torch")
    ctx = nvmath.distributed.get_context()
    rank, nranks = ctx.process_group.rank, ctx.process_group.nranks
    if nranks not in (1, 2, 4, 8):
        pytest.skip("This test needs 1, 2, 4 or 8 ranks")
    block_scaling = scale_kind in ("mxfp8", "nvfp4")
    if Device(ctx.device_id).compute_capability < ((10, 0) if block_scaling else (8, 9)):
        pytest.skip("Block scaling requires CC>=10.0; tensor-wide FP8 requires CC>=8.9")
    if nranks > 1 and block_scaling and algo == "GEMM+RS" and cublasMp.get_version() == 800:
        pytest.xfail("NVFP4/MXFP8 and GEMM+RS require cuBLASMp >=0.8.1")

    device = f"cuda:{ctx.device_id}" if use_cuda else "cpu"
    distributions = [Slab.Y, Slab.Y, Slab.X] if algo == "AG+GEMM" else [Slab.X, Slab.X, Slab.Y]
    n = 128 * nranks
    a_shape = distributions[0].shape(rank, (n, n))
    b_shape = distributions[1].shape(rank, (n, n))
    a = torch.ones(a_shape[::-1], dtype=torch.float32, device=device)
    b = torch.ones(b_shape[::-1], dtype=torch.float32, device=device)
    if scale_kind == "nvfp4":
        a = quantize_to_fp4(a, axis=-1).T
        b = quantize_to_fp4(b, axis=-1).T
        scales = {
            "a": create_uniform_fp4_scales(a, 1.0, device=device),
            "b": create_uniform_fp4_scales(b, 1.0, device=device),
        }
        update_name, update_scale = "a", create_uniform_fp4_scales(a, 0.5, device=device)
    else:
        a, b = a.to(torch.float8_e4m3fn).T, b.to(torch.float8_e4m3fn).T
        if scale_kind == "mxfp8":
            scales = {"a": create_mxfp8_scale(a, 0), "b": create_mxfp8_scale(b, 0)}
            update_name, update_scale = "a", create_mxfp8_scale(a, -1)
        else:
            scales = {"a": 1.0, "b": 1.0, "d": 1 / 128}
            update_name, update_scale = "d", 1 / 256
            if scale_kind == "tensor":
                scales = {name: torch.tensor([value], dtype=torch.float32, device=device) for name, value in scales.items()}
                update_scale = torch.tensor([update_scale], dtype=torch.float32, device=device)

    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = True
    result_type = NAME_TO_DATA_TYPE["float32" if block_scaling else "float8_e4m3fn"]
    with nvmath.distributed.linalg.advanced.Matmul(
        a,
        b,
        distributions=distributions,
        qualifiers=qualifiers,
        quantization_scales=scales,
        options={"block_scaling": block_scaling, "result_type": result_type},
    ) as mm:
        mm.plan()
        initial = mm.execute().float()
        expected = n if block_scaling else n / 128
        torch.testing.assert_close(initial, torch.full_like(initial, expected), rtol=0, atol=0)

        mm.reset_operands(quantization_scales={update_name: update_scale})
        scales[update_name] = update_scale
        partial = mm.execute().float()
        torch.testing.assert_close(partial, torch.full_like(partial, expected / 2), rtol=0, atol=0)

        mm.release_operands()

        # Exclude the complete set, which is valid after release.
        for subset_size in range(len(scales)):
            for names in combinations(scales, subset_size):
                partial_scales = {name: scales[name] for name in names}
                with pytest.raises(ValueError, match="Scale for (A|B|D) is not specified"):
                    mm.reset_operands(a=a, b=b, quantization_scales=partial_scales)

        with pytest.raises(RuntimeError, match="operands have been released"):
            mm.execute()

        mm.reset_operands(a=a, b=b, quantization_scales=scales)
        restored = mm.execute().float()
        torch.testing.assert_close(restored, torch.full_like(restored, expected / 2), rtol=0, atol=0)


@pytest.mark.parametrize(
    "bad_qualifiers",
    [
        [False, False, False],
        np.zeros((3,), dtype=np.int32),
        np.zeros((2,), dtype=matrix_qualifiers_dtype),
        np.zeros((4,), dtype=matrix_qualifiers_dtype),
        np.zeros((3, 1), dtype=matrix_qualifiers_dtype),
    ],
    ids=["list", "wrong_dtype", "short", "long", "multidimensional"],
)
def test_qualifiers_invalid_type_and_shape(nvmath_distributed, bad_qualifiers):
    distributed_ctx = nvmath.distributed.get_context()
    nranks = distributed_ctx.process_group.nranks
    device_id = distributed_ctx.device_id

    import cupy as cp

    local_shape = (64 // nranks, 64)
    with device_ctx(device_id):
        a = cp.asfortranarray(cp.ones(local_shape, dtype=cp.float32))
        b = cp.asfortranarray(cp.ones(local_shape, dtype=cp.float32))

    with pytest.raises(ValueError, match="qualifiers must be specified as a NumPy array of length 3"):
        nvmath.distributed.linalg.advanced.Matmul(
            a,
            b,
            distributions=[Slab.X] * 3,
            qualifiers=bad_qualifiers,
        )


@pytest.mark.parametrize("b_conj_init", [True, False])
@pytest.mark.parametrize("b_conj_reset", [True, False])
def test_reset_conjugate_flag_cpu(nvmath_distributed, b_conj_init, b_conj_reset):
    """
    The conjugate flag of CPU torch operands may change on reset, since the copy into the
    internal device buffer resolves the conjugation.
    """
    torch = pytest.importorskip("torch")

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    nranks = process_group.nranks

    n = 64
    if n % nranks != 0:
        pytest.skip(f"n={n} must be divisible by nranks={nranks}")

    torch.manual_seed(42 + process_group.rank)

    def random_operand(conj):
        t = torch.rand(n, n // nranks, dtype=torch.complex64).T
        return t.conj() if conj else t

    a = random_operand(False)
    b = random_operand(b_conj_init)
    b_reset = random_operand(b_conj_reset)
    distributions = [Slab.X] * 3

    with nvmath.distributed.linalg.advanced.Matmul(a, b, distributions=distributions) as mm:
        mm.plan()
        mm.reset_operands(b=b_reset)
        result = mm.execute()

    with nvmath.distributed.linalg.advanced.Matmul(a, b_reset.resolve_conj(), distributions=distributions) as mm:
        mm.plan()
        expected = mm.execute()

    torch.testing.assert_close(result, expected)


def test_lazy_conjugation_c_rejected(nvmath_distributed):
    """
    A lazily conjugated CPU operand C is rejected by the constructor and by
    reset_operands(), even though the copy to the device would resolve it.
    """
    torch = pytest.importorskip("torch")

    process_group = nvmath.distributed.get_context().process_group
    nranks = process_group.nranks

    n = 64
    if n % nranks != 0:
        pytest.skip(f"n={n} must be divisible by nranks={nranks}")

    torch.manual_seed(42 + process_group.rank)

    def random_operand():
        return torch.rand(n, n // nranks, dtype=torch.complex64).T

    a, b, c = random_operand(), random_operand(), random_operand()
    distributions = [Slab.X] * 3
    match = "PyTorch lazy conjugation of operand C"

    with pytest.raises(ValueError, match=match):
        nvmath.distributed.linalg.advanced.Matmul(a, b, c=c.conj(), beta=1, distributions=distributions)

    with nvmath.distributed.linalg.advanced.Matmul(a, b, c=c, beta=1, distributions=distributions) as mm:
        mm.plan()
        with pytest.raises(ValueError, match=match):
            mm.reset_operands(c=c.conj())


@pytest.mark.parametrize("a_conj", [False, True])
@pytest.mark.parametrize("read_only", [False, True])
def test_qualifiers_preserved_with_lazy_conjugation(nvmath_distributed, a_conj, read_only):
    torch = pytest.importorskip("torch")

    distributed_ctx = nvmath.distributed.get_context()
    process_group = distributed_ctx.process_group
    rank = process_group.rank
    nranks = process_group.nranks
    device_id = distributed_ctx.device_id

    m, n, k = 64, 64, 64
    if k % nranks != 0 or n % nranks != 0:
        pytest.skip(f"Matrix dimensions ({m}, {n}, {k}) must be divisible by nranks={nranks}")

    torch.manual_seed(42 + rank)
    a_real = torch.rand(m, k // nranks, device=f"cuda:{device_id}", dtype=torch.float32)
    a_imag = torch.rand(m, k // nranks, device=f"cuda:{device_id}", dtype=torch.float32)
    b_real = torch.rand(n, k // nranks, device=f"cuda:{device_id}", dtype=torch.float32)
    b_imag = torch.rand(n, k // nranks, device=f"cuda:{device_id}", dtype=torch.float32)

    a = torch.complex(a_real, a_imag).T.conj()
    b = torch.complex(b_real, b_imag).T

    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = True
    qualifiers[0]["is_conjugate"] = a_conj
    original_qualifiers = qualifiers.copy()
    qualifiers.flags.writeable = not read_only

    distributions = [Slab.X, Slab.X, Slab.Y]
    expected_conj = not a_conj

    for _ in range(2):
        with nvmath.distributed.linalg.advanced.Matmul(
            a,
            b,
            distributions=distributions,
            qualifiers=qualifiers,
        ) as mm:
            mm.plan()
            assert bool(mm.qualifiers[0]["is_conjugate"]) == expected_conj
            assert mm.mm_traits.a_layout.is_conjugate == expected_conj
        np.testing.assert_array_equal(qualifiers, original_qualifiers)


@pytest.mark.parametrize("reset_method", ["checked", "unchecked"])
@pytest.mark.parametrize("use_cuda", [True, False])
@pytest.mark.parametrize("release", [False, True], ids=["live", "released"])
@pytest.mark.parametrize(
    "initial_kind,reset_kind",
    [("scalar", "scalar"), ("scalar", "tensor"), ("tensor", "scalar"), ("tensor", "tensor")],
)
def test_reset_quantization_scale_kind(nvmath_distributed, reset_method, use_cuda, release, initial_kind, reset_kind):
    torch = pytest.importorskip("torch")
    ctx = nvmath.distributed.get_context()
    rank, nranks = ctx.process_group.rank, ctx.process_group.nranks
    if nranks not in (1, 2, 4, 8):
        pytest.skip("This test needs 1, 2, 4 or 8 ranks")
    if Device(ctx.device_id).compute_capability < (8, 9):
        pytest.skip("Tensor-wide FP8 requires CC>=8.9")

    device = f"cuda:{ctx.device_id}" if use_cuda else "cpu"
    distributions = [Slab.Y, Slab.Y, Slab.X]
    n = 128 * nranks
    a_shape = distributions[0].shape(rank, (n, n))
    b_shape = distributions[1].shape(rank, (n, n))
    a = torch.ones(a_shape[::-1], dtype=torch.float32, device=device).to(torch.float8_e4m3fn).T
    b = torch.ones(b_shape[::-1], dtype=torch.float32, device=device).to(torch.float8_e4m3fn).T

    def make_scale(value, kind):
        return value if kind == "scalar" else torch.tensor([value], dtype=torch.float32, device=device)

    scales = {"a": make_scale(1.0, initial_kind), "b": 1.0, "d": 1 / 128}
    new_scales = {"a": make_scale(0.5, reset_kind)}
    reset_kwargs = {}
    if release:
        new_scales.update(b=1.0, d=1 / 128)
        reset_kwargs.update(a=a, b=b)

    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = True
    options = {"result_type": NAME_TO_DATA_TYPE["float8_e4m3fn"]}
    with nvmath.distributed.linalg.advanced.Matmul(
        a, b, distributions=distributions, qualifiers=qualifiers, quantization_scales=scales, options=options
    ) as mm:
        mm.plan()
        mm.execute()
        if release:
            mm.release_operands()
        reset = mm.reset_operands_unchecked if reset_method == "unchecked" else mm.reset_operands
        reset(quantization_scales=new_scales, **reset_kwargs)
        result = mm.execute().float()

    torch.testing.assert_close(result, torch.full_like(result, n * 0.5 / 128), rtol=0, atol=0)
    if initial_kind == "tensor":
        # A scalar reset must not write into the caller's tensor.
        torch.testing.assert_close(scales["a"], torch.ones_like(scales["a"]), rtol=0, atol=0)


@pytest.mark.parametrize("epilog", [MatmulEpilog.GELU_AUX, MatmulEpilog.GELU_AUX_BIAS], ids=["aux", "aux_bias"])
@pytest.mark.parametrize("reset_method", ["checked", "unchecked"])
def test_reset_aux_quantization_scale_after_release(nvmath_distributed, epilog, reset_method):
    torch = pytest.importorskip("torch")
    ctx = nvmath.distributed.get_context()
    rank, nranks = ctx.process_group.rank, ctx.process_group.nranks
    if Device(ctx.device_id).compute_capability < (8, 9):
        pytest.skip("Tensor-wide FP8 requires CC>=8.9")

    device = f"cuda:{ctx.device_id}"
    distributions = [Slab.Y, Slab.Y, Slab.X]
    n = 128 * nranks
    a_shape = distributions[0].shape(rank, (n, n))
    b_shape = distributions[1].shape(rank, (n, n))
    a = torch.ones(a_shape[::-1], dtype=torch.float32, device=device).to(torch.float8_e4m3fn).T
    b = torch.ones(b_shape[::-1], dtype=torch.float32, device=device).to(torch.float8_e4m3fn).T
    scales = {"a": 1.0, "b": 1.0, "d": 1 / n}
    fp8_type = NAME_TO_DATA_TYPE["float8_e4m3fn"]
    qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
    qualifiers[0]["is_transpose"] = True

    has_bias = epilog == MatmulEpilog.GELU_AUX_BIAS
    epilog_inputs = {}
    if has_bias:
        local_m = distributions[2].shape(rank, (n, n))[0]
        epilog_inputs["bias"] = torch.zeros((local_m, 1), dtype=torch.float16, device=device)

    with nvmath.distributed.linalg.advanced.Matmul(
        a, b, distributions=distributions, qualifiers=qualifiers, quantization_scales=scales, options={"result_type": fp8_type}
    ) as mm:
        mm.plan(
            epilog=epilog,
            epilog_inputs={**epilog_inputs, "aux_quantization_scale": 2 / n},
            preferences={"epilog": {"aux_type": fp8_type}},
        )
        mm.release_operands()

        if has_bias:
            epilog_inputs["bias"] = torch.full_like(epilog_inputs["bias"], n)
        for incomplete_inputs in (epilog_inputs, {**epilog_inputs, "aux_quantization_scale": None}):
            with pytest.raises(ValueError, match="aux_quantization_scale.*required after release_operands"):
                mm.reset_operands(a=a, b=b, quantization_scales=scales, epilog_inputs=incomplete_inputs)

        reset = mm.reset_operands_unchecked if reset_method == "unchecked" else mm.reset_operands
        epilog_inputs["aux_quantization_scale"] = torch.tensor([0.5 / n], dtype=torch.float32, device=device)
        reset(a=a, b=b, quantization_scales=scales, epilog_inputs=epilog_inputs)
        _, aux_outputs = mm.execute()
        aux = aux_outputs["gelu_aux"].float()
        torch.testing.assert_close(aux, torch.full_like(aux, 1.0 if has_bias else 0.5), rtol=0, atol=0)

        mm.plan()
        mm.release_operands()
        mm.reset_operands(a=a, b=b, quantization_scales=scales)


@pytest.mark.parametrize("reset_method", ["checked", "unchecked"])
@pytest.mark.parametrize("package", ["cupy", "numpy"])
def test_reset_beta_without_c_is_ignored(nvmath_distributed, reset_method, package):
    distributed_ctx = nvmath.distributed.get_context()
    nranks = distributed_ctx.process_group.nranks
    device_id = distributed_ctx.device_id

    valid_nranks = (1, 4)
    if nranks not in valid_nranks:
        pytest.skip(f"This test needs nranks in {valid_nranks}")

    n = 128
    local_shape = (n // nranks, n)
    if package == "cupy":
        cp = pytest.importorskip("cupy")
        with device_ctx(device_id):
            a = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
            b = cp.asfortranarray(cp.random.rand(*local_shape), dtype=cp.float32)
        to_host = cp.asnumpy
    else:
        a = np.asfortranarray(np.random.rand(*local_shape).astype(np.float32))
        b = np.asfortranarray(np.random.rand(*local_shape).astype(np.float32))
        to_host = np.array

    with nvmath.distributed.linalg.advanced.Matmul(a, b, distributions=[Slab.X] * 3) as mm:
        mm.plan()
        expected = to_host(mm.execute())
        if reset_method == "unchecked":
            mm.reset_operands_unchecked(beta=1.0)
        else:
            mm.reset_operands(beta=1.0)
        result = to_host(mm.execute())

    np.testing.assert_array_equal(result, expected)
