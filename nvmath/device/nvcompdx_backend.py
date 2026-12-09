# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Sequence
from functools import cache, lru_cache
from typing import Protocol

import numpy as np

from nvmath._utils import get_nvrtc_version
from nvmath.bindings import mathdx
from nvmath.device.common_backend import DescriptorWrapper
from nvmath.device.common_cuda import ComputeCapability

from .common import check_in, check_positive_integer_sequence, check_sm
from .common_backend import (
    EXECUTION_STR_TO_MATHDX,
    NP_TYPES_TO_MATHDX_TYPES,
    NVARG_GEN_OPT_LTO,
    build_get_int_traits,
    build_get_str_trait,
    set_code_target_sm,
)

#: Minimum compute capability supported by nvCOMPDx.
NVCOMPDX_MIN_SUPPORTED_CC = ComputeCapability(7, 5)

#: Minimum libmathdx version providing nvCOMPDx.
NVCOMPDX_MIN_LIBMATHDX_VERSION = (0, 4, 2)

#: Minimum CUDA Toolkit major version supported by nvCOMPDx.
NVCOMPDX_MIN_CTK_MAJOR = 13

#: Maximum uncompressed chunk size (in bytes) supported by nvCOMPDx.
NVCOMPDX_MAX_UNCOMP_CHUNK_SIZE = 1 << 24

# Explicit mapping: algorithms newly added to the bindings are not exposed until they are
# supported here (together with their data types in ALGORITHM_DATA_TYPES).
_ALGORITHM_TO_MATHDX = {
    "lz4": mathdx.NvcompdxAlgorithm.LZ4,
    "ans": mathdx.NvcompdxAlgorithm.ANS,
}

_DIRECTION_TO_MATHDX = {d.name.lower(): d for d in mathdx.NvcompdxDirection}

#: Execution methods supported by nvCOMPDx.
SUPPORTED_EXECUTIONS = ("Warp", "Block")

#: Data types supported by each algorithm (as exposed by libmathdx).
ALGORITHM_DATA_TYPES = {
    "lz4": (np.uint8, np.uint16, np.uint32),
    "ans": (np.uint8, np.float16),
}

WARP_SIZE = 32

#: Arguments defining a :class:`~nvmath.device.Compressor`.
_COMPRESSOR_DEFINITION_ARGS = [
    "algorithm",
    "data_type",
    "direction",
    "execution",
    "max_uncomp_chunk_size",
    "sm",
    "block_dim",
    "block_warp",
]

#: Traits of a :class:`~nvmath.device.Compressor` that are available inside kernels.
_COMPRESSOR_TRAITS = [
    "shmem_size_group",
    "tmp_size_group",
    "max_comp_chunk_size",
    "shmem_alignment",
    "tmp_alignment",
    "input_alignment",
    "output_alignment",
]


class CallableGetIntTraits(Protocol):
    def __call__(self, handle: int, trait_type: mathdx.NvcompdxTraitType, size: int) -> tuple: ...


class CallableGetStrTrait(Protocol):
    def __call__(self, handle: int, trait_type: mathdx.NvcompdxTraitType) -> str: ...


get_int_traits: CallableGetIntTraits = build_get_int_traits(mathdx.nvcompdx_get_trait_int64s)

get_str_trait: CallableGetStrTrait = build_get_str_trait(mathdx.nvcompdx_get_trait_str_size, mathdx.nvcompdx_get_trait_str)


def get_int_trait(handle: int, trait_type: mathdx.NvcompdxTraitType) -> int:
    return int(mathdx.nvcompdx_get_trait_int64(handle, trait_type))


def get_libmathdx_version() -> tuple[int, int, int]:
    return tuple(mathdx.get_version_ex())


@cache
def check_nvcompdx_support():
    """
    Raise if nvCOMPDx is not available: it is supported only with CUDA 13 and
    libmathdx >= 0.4.2.
    """
    libmathdx_version = get_libmathdx_version()
    ctk_version = get_nvrtc_version()
    if libmathdx_version < NVCOMPDX_MIN_LIBMATHDX_VERSION or ctk_version[0] < NVCOMPDX_MIN_CTK_MAJOR:
        min_libmathdx = ".".join(map(str, NVCOMPDX_MIN_LIBMATHDX_VERSION))
        raise RuntimeError(
            f"nvCOMPDx device APIs are supported only with CUDA {NVCOMPDX_MIN_CTK_MAJOR} and libmathdx "
            f">= {min_libmathdx} (install nvmath-python with the cu13 device extras, which provide "
            f"nvidia-libmathdx-cu13). Found libmathdx {'.'.join(map(str, libmathdx_version))} and "
            f"CUDA Toolkit {ctk_version[0]}.{ctk_version[1]}."
        )


def _is_positive_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and bool(value > 0)


def validate(
    algorithm,
    data_type,
    direction,
    execution,
    max_uncomp_chunk_size,
    sm,
    block_dim,
    block_warp,
):
    # Accepts anything np.dtype understands (numpy types, dtypes, strings), so that the
    # arguments are validated first and only then parsed by the caller.
    try:
        data_type = np.dtype(data_type).type
    except TypeError:
        pass  # reported below as an unsupported data type

    check_in("algorithm", algorithm, list(_ALGORITHM_TO_MATHDX))
    check_in("direction", direction, list(_DIRECTION_TO_MATHDX))
    check_in(f"data_type (for algorithm '{algorithm}')", data_type, ALGORITHM_DATA_TYPES[algorithm])
    check_in("execution", execution, SUPPORTED_EXECUTIONS)

    if max_uncomp_chunk_size is None:
        if direction == "compress":
            raise ValueError("max_uncomp_chunk_size is required for compression")
    else:
        min_chunk_size = np.dtype(data_type).itemsize
        if not _is_positive_int(max_uncomp_chunk_size) or not (
            min_chunk_size <= max_uncomp_chunk_size <= NVCOMPDX_MAX_UNCOMP_CHUNK_SIZE
        ):
            raise ValueError(
                f"max_uncomp_chunk_size must be an integer in range [{min_chunk_size}, {NVCOMPDX_MAX_UNCOMP_CHUNK_SIZE}] "
                f"for data_type {data_type.__name__} ; got max_uncomp_chunk_size = {max_uncomp_chunk_size}"
            )

    if execution == "Warp":
        if block_dim is not None:
            raise ValueError(f"block_dim may be set only for 'Block' execution ; got block_dim = {block_dim}")
        if block_warp is not None:
            raise ValueError(f"block_warp may be set only for 'Block' execution ; got block_warp = {block_warp}")
    else:
        if block_dim is not None and block_warp is not None:
            raise ValueError("block_dim and block_warp are mutually exclusive ; only one of them may be set")
        if block_dim is None and block_warp is None:
            raise ValueError("Either block_dim or block_warp must be set for 'Block' execution")
        if block_dim is not None:
            check_positive_integer_sequence(block_dim, "block_dim", 1, 3)
            nthreads = math.prod(block_dim)
            if nthreads < WARP_SIZE:
                raise ValueError(
                    f"block_dim must contain at least one warp ({WARP_SIZE} threads) ; "
                    f"got block_dim = {tuple(block_dim)} ({nthreads} threads)"
                )
        if block_warp is not None:
            if not isinstance(block_warp, Sequence) or len(block_warp) != 2:
                raise ValueError(f"block_warp must be a (num_warps, complete) pair ; got block_warp = {block_warp}")
            num_warps, complete = block_warp
            if not _is_positive_int(num_warps):
                raise ValueError(f"block_warp[0] (num_warps) must be a positive integer ; got {num_warps}")
            if not isinstance(complete, (bool, np.bool_)):
                raise ValueError(f"block_warp[1] (complete) must be a bool ; got {complete}")

    check_sm(sm, "nvCOMPDx")
    if sm < NVCOMPDX_MIN_SUPPORTED_CC:
        raise RuntimeError(f"Minimum compute capability {NVCOMPDX_MIN_SUPPORTED_CC} is required by nvCOMPDx, got {sm}")


@lru_cache
def generate_compressor(
    algorithm,
    data_type,
    direction,
    execution,
    max_uncomp_chunk_size,
    sm,
    block_dim,
    block_warp,
) -> DescriptorWrapper:
    """
    Create an nvCOMPDx descriptor. ``block_dim`` is a 3-tuple or ``None`` and
    ``block_warp`` is a ``(num_warps, complete)`` tuple or ``None``.
    """
    h = mathdx.nvcompdx_create_descriptor()
    wrapper = DescriptorWrapper(h, mathdx.nvcompdx_destroy_descriptor)

    mathdx.nvcompdx_set_operator_int64(h, mathdx.NvcompdxOperatorType.ALGORITHM, _ALGORITHM_TO_MATHDX[algorithm])
    mathdx.nvcompdx_set_operator_int64(h, mathdx.NvcompdxOperatorType.DIRECTION, _DIRECTION_TO_MATHDX[direction])
    mathdx.nvcompdx_set_operator_int64(h, mathdx.NvcompdxOperatorType.DATATYPE, NP_TYPES_TO_MATHDX_TYPES[data_type])
    if max_uncomp_chunk_size is not None:
        mathdx.nvcompdx_set_operator_int64(h, mathdx.NvcompdxOperatorType.MAX_UNCOMP_CHUNK_SIZE, max_uncomp_chunk_size)
    mathdx.nvcompdx_set_operator_int64(h, mathdx.NvcompdxOperatorType.SM, sm.integer)
    mathdx.nvcompdx_set_operator_int64(h, mathdx.NvcompdxOperatorType.EXECUTION, EXECUTION_STR_TO_MATHDX[execution])

    if block_dim is not None:
        mathdx.nvcompdx_set_operator_int64s(h, mathdx.NvcompdxOperatorType.BLOCK_DIM, 3, list(block_dim))
    if block_warp is not None:
        num_warps, complete = block_warp
        completeness = (
            mathdx.NvcompdxBlockWarpCompleteness.COMPLETE if complete else mathdx.NvcompdxBlockWarpCompleteness.INCOMPLETE
        )
        mathdx.nvcompdx_set_operator_int64s(h, mathdx.NvcompdxOperatorType.BLOCK_WARP, 2, [num_warps, completeness])

    return wrapper


@lru_cache
def generate_code(handle, version: ComputeCapability):
    code = mathdx.commondx_create_code()
    wrapper = DescriptorWrapper(code, mathdx.commondx_destroy_code)

    set_code_target_sm(code, version)
    mathdx.commondx_set_code_option_str(code, mathdx.CommondxOption.EXTRA_NVRTC_ARGS, NVARG_GEN_OPT_LTO)
    mathdx.nvcompdx_finalize_code(code, handle)

    return wrapper


# =======================================================
# get_universal_fatbin()
# =======================================================


@cache
def get_universal_fatbin() -> bytes:
    """
    Return the universal nvCOMPDx fatbin. The LTO-IR generated for a descriptor only calls
    into the pre-compiled algorithm implementations (LZ4, ANS, ...), which libmathdx ships
    in this fatbin, so it must be linked together with the LTO-IR returned by
    :func:`~nvmath.device.compile_compressor_execute`. The fatbin is the same for every
    descriptor.
    """
    h = mathdx.nvcompdx_create_descriptor()
    try:
        fatbin_size = mathdx.nvcompdx_get_universal_fatbin_size(h)
        fatbin = bytearray(fatbin_size)
        mathdx.nvcompdx_get_universal_fatbin(h, fatbin_size, fatbin)
    finally:
        mathdx.nvcompdx_destroy_descriptor(h)
    return bytes(fatbin)
