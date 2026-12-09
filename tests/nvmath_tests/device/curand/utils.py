# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from functools import cache

import numpy as np
import pytest

import nvmath.device.random as R

from ..utils.common_axes import Compiler
from . import generators

NP_DTYPES = {
    "float": np.float32,
    "double": np.float64,
    "uint32": np.uint32,
}


# ==========================
# Kernels
# ==========================


@cache
def _make_random_kernel(compiler: Compiler, curand_distribution, group_size, nargs):
    """
    Returns cuda kernel generating random numbers from the specified distribution.
    """
    cuda = compiler.runtime
    compiled_apis = R.Compile(cc=None)

    @cuda.jit(link=compiled_apis.files, extensions=compiled_apis.extension)
    def random_kernel(states, nsamples, result, curand_distribution_args):
        """
        CUDA kernel generating random numbers from the specified distribution.
        """

        i = cuda.grid(1)

        for sample_idx in range(nsamples // group_size):
            # TODO: Explicit arguments: numba-cuda-mlir cannot inline overloads
            # called with *args.
            if nargs == 0:
                gen = curand_distribution(states[i])
            elif nargs == 1:
                gen = curand_distribution(states[i], curand_distribution_args[0])
            else:
                gen = curand_distribution(states[i], curand_distribution_args[0], curand_distribution_args[1])

            if group_size == 1:
                result[i][sample_idx] = gen
            elif group_size == 2:
                result[i][2 * sample_idx] = gen.x
                result[i][2 * sample_idx + 1] = gen.y
            elif group_size == 4:
                result[i][4 * sample_idx] = gen.x
                result[i][4 * sample_idx + 1] = gen.y
                result[i][4 * sample_idx + 2] = gen.z
                result[i][4 * sample_idx + 3] = gen.w

    return random_kernel


@cache
def _make_skipahead_kernel(compiler: Compiler):
    cuda = compiler.runtime
    compiled_apis = R.Compile(cc=None)

    @cuda.jit(link=compiled_apis.files, extensions=compiled_apis.extension)
    def skipahead_kernel(states, ns):
        """
        Skips ns[i] values in i-th thread.
        """
        i = cuda.grid(1)
        R.skipahead(ns[i], states[i])

    return skipahead_kernel


@cache
def _make_skipahead_sequence_kernel(compiler: Compiler, skipahead_function):
    cuda = compiler.runtime
    compiled_apis = R.Compile(cc=None)

    @cuda.jit(link=compiled_apis.files, extensions=compiled_apis.extension)
    def skipahead_sequence_kernel(states, ns):
        """
        Skips ns[i] sequences in i-th thread.
        """
        i = cuda.grid(1)
        skipahead_function(ns[i], states[i])

    return skipahead_sequence_kernel


# ==========================
# Helpers
# ==========================


def prepare_states(
    *,
    compiler: Compiler,
    generator: generators.Generator,
    seed,
    threads,
    blocks,
    offset=0,
):
    """
    Initializes states an returns them.
    """
    nthreads = blocks * threads
    states = generator.curand_states(nthreads)

    generator.curand_setup(compiler=compiler, blocks=blocks, threads=threads, seed=seed, states=states, offset=offset)
    return states


def generate_random_numbers(
    *,
    compiler: Compiler,
    states,
    distribution,
    dtype_name,
    nsamples,
    threads,
    blocks,
    group_size=1,
):
    """
    Runs numba kernel generating random numbers from the specified distribution and states.
    Each thread generates `nsample` values. The result is a numpy array of shape
    (threads*blocks, nsamples).
    """
    assert nsamples % group_size == 0
    nthreads = blocks * threads
    curand_distribution, curand_distribution_args = distribution.curand(dtype_name, group_size)
    results = compiler.runtime.to_device(np.zeros((nthreads, nsamples), dtype=NP_DTYPES[dtype_name]))
    kernel = _make_random_kernel(compiler, curand_distribution, group_size, len(curand_distribution_args))
    kernel[blocks, threads](states, nsamples, results, curand_distribution_args)
    return results.copy_to_host()


def per_thread_skipahead(
    *,
    compiler: Compiler,
    blocks,
    threads,
    states,
    ns,
):
    """
    Runs numba kernel skipping ns[i] values in i-th thread. ns should be a numpy array.
    """
    _make_skipahead_kernel(compiler)[blocks, threads](states, compiler.runtime.to_device(ns))


def per_thread_skipahead_sequence(
    *,
    compiler: Compiler,
    generator,
    blocks,
    threads,
    states,
    ns,
):
    """
    Runs numba kernel skipping ns[i] sequences in i-th thread. ns should be a numpy array.
    """
    kernel = _make_skipahead_sequence_kernel(compiler, generator.get_skipahead_subsequence_function())
    kernel[blocks, threads](states, compiler.runtime.to_device(ns))


def prepare_states_and_generate(
    *,
    compiler: Compiler,
    generator: generators.Generator,
    seed,
    threads,
    blocks,
    offset=0,
    distribution,
    dtype_name,
    nsamples,
    group_size=1,
):
    """
    A wrapper for prepare_states and generate_random_numbers.

    Creates states and runs numba kernel generating random numbers from the specified
    distribution. Each thread generates `nsample` values. The result is a numpy array of
    shape (threads*blocks, nsamples).
    """
    states = prepare_states(compiler=compiler, generator=generator, seed=seed, threads=threads, blocks=blocks, offset=offset)
    return generate_random_numbers(
        compiler=compiler,
        states=states,
        distribution=distribution,
        dtype_name=dtype_name,
        nsamples=nsamples,
        threads=threads,
        blocks=blocks,
        group_size=group_size,
    )


# ==========================
# Test configs
# ==========================


def all_supported_configs(*distributions):
    """
    Returns pytest params representing all configs supported by the distributions.
    Each config is (distribution, dtype, group size, generator).
    """
    configs = []
    for d in distributions:
        for dtype_name, group_size, generator in d.curand_variants():
            configs.append(
                pytest.param(
                    d,
                    dtype_name,
                    group_size,
                    generator,
                    id=f"{d.pretty()}-{dtype_name}-{group_size}-{generator.name()}",
                )
            )
    return configs
