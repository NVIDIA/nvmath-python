# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import functools

import numpy as np
import pytest

from nvmath.device import (
    Code,
    Compressor,
    ComputeCapability,
    Dim3,
    compile_compressor_execute,
    get_compressor_universal_fatbin,
)

from .helpers import (
    NVCOMPDX_EXECUTIONS,
    NVCOMPDX_SUPPORTED_CONFIGS,
    SM70,
    SM72,
    SM75,
    SM80,
    SM86,
    SM89,
    SM90,
    SM100,
    SM101,
    SM103,
    SM120,
    SM121,
    has_nvcompdx_support,
    skip_unsupported_sm,
)

pytestmark = pytest.mark.skipif(not has_nvcompdx_support(), reason="nvCOMPDx requires CUDA 13 and libmathdx >= 0.4.2")

CHUNK_SIZE = 1 << 16


def make(algorithm="lz4", data_type=np.uint8, direction="compress", execution="Warp", **kwargs):
    kwargs.setdefault("sm", SM80.cc)
    if direction == "compress":
        kwargs.setdefault("max_uncomp_chunk_size", CHUNK_SIZE)
    return Compressor(algorithm, data_type, direction, execution, **kwargs)


@pytest.mark.parametrize("algorithm, data_type", NVCOMPDX_SUPPORTED_CONFIGS)
@pytest.mark.parametrize("direction", ["compress", "decompress"])
@pytest.mark.parametrize("execution_kwargs", NVCOMPDX_EXECUTIONS)
def test_traits(algorithm, data_type, direction, execution_kwargs):
    comp = make(algorithm, data_type, direction, **execution_kwargs)

    assert comp.algorithm == algorithm
    assert comp.data_type == data_type
    assert comp.direction == direction
    assert comp.execution == execution_kwargs["execution"]
    assert comp.sm == SM80.cc

    assert comp.shmem_size_group >= 0
    assert comp.tmp_size_group >= 0
    for alignment in (comp.shmem_alignment, comp.tmp_alignment, comp.input_alignment, comp.output_alignment):
        assert alignment >= 1
        assert alignment & (alignment - 1) == 0, "alignment must be a power of 2"

    if direction == "compress":
        assert comp.max_uncomp_chunk_size == CHUNK_SIZE
        assert comp.max_comp_chunk_size >= CHUNK_SIZE
    else:
        assert comp.max_uncomp_chunk_size is None
        with pytest.raises(ValueError, match="max_comp_chunk_size"):
            _ = comp.max_comp_chunk_size


def test_warp_layout():
    comp = make(execution="Warp")
    assert comp.block_dim is None
    assert comp.block_warp is None


@pytest.mark.parametrize(
    "block_dim, expected_dim, expected_warp",
    [
        ((128,), Dim3(128, 1, 1), (4, True)),
        ((64, 2), Dim3(64, 2, 1), (4, True)),
        ((32, 2, 2), Dim3(32, 2, 2), (4, True)),
        ((100,), Dim3(100, 1, 1), (3, False)),
    ],
)
def test_block_dim(block_dim, expected_dim, expected_warp):
    comp = make(execution="Block", block_dim=block_dim)
    assert comp.block_dim == expected_dim
    assert comp.block_warp == expected_warp


@pytest.mark.parametrize("block_warp", [(1, True), (4, True), (4, False), (8, False)])
def test_block_warp(block_warp):
    comp = make(execution="Block", block_warp=block_warp)
    assert comp.block_dim is None
    assert comp.block_warp == block_warp


def test_block_dim_and_block_warp_equivalent():
    by_dim = make("ans", np.uint8, execution="Block", block_dim=(128, 1, 1))
    by_warp = make("ans", np.uint8, execution="Block", block_warp=(4, True))
    assert by_dim.shmem_size_group == by_warp.shmem_size_group
    assert by_dim.tmp_size_group == by_warp.tmp_size_group


def test_max_comp_chunk_size_grows_with_chunk_size():
    sizes = [make(max_uncomp_chunk_size=s).max_comp_chunk_size for s in (1 << 12, 1 << 16, 1 << 20)]
    assert sizes == sorted(sizes)
    assert sizes[0] < sizes[-1]


@pytest.mark.parametrize("data_type", [np.uint8, "uint8", np.dtype(np.uint8)])
def test_data_type_formats(data_type):
    comp = make(data_type=data_type)
    assert comp.data_type is np.uint8


def test_sm_int():
    comp = make(sm=90)
    assert comp.sm == ComputeCapability(9, 0)


def test_decompress_with_chunk_size():
    comp = make(direction="decompress", max_uncomp_chunk_size=CHUNK_SIZE)
    assert comp.max_uncomp_chunk_size == CHUNK_SIZE
    assert comp.shmem_size_group >= 0


def test_functools_partial():
    LZ4 = functools.partial(Compressor, algorithm="lz4", data_type=np.uint8, sm=SM80.cc)
    comp = LZ4(direction="compress", execution="Warp", max_uncomp_chunk_size=CHUNK_SIZE)
    decomp = LZ4(direction="decompress", execution="Warp")
    assert isinstance(comp, Compressor)
    assert isinstance(decomp, Compressor)


def test_execute_outside_kernel():
    with pytest.raises(RuntimeError):
        make().execute(None, None, 0, None, None, None)


@pytest.mark.parametrize("algorithm, data_type", NVCOMPDX_SUPPORTED_CONFIGS)
@pytest.mark.parametrize("direction", ["compress", "decompress"])
@pytest.mark.parametrize("execution_kwargs", NVCOMPDX_EXECUTIONS)
def test_third_party_symbol(algorithm, data_type, direction, execution_kwargs):
    comp = make(algorithm, data_type, direction, **execution_kwargs)
    code, symbol = compile_compressor_execute(comp, code_type=SM80)

    assert len(symbol) > 0
    assert isinstance(code.data, bytes)
    assert len(code.data) > 0


def test_third_party_code():
    comp = make(sm=SM80.cc)
    code, _ = compile_compressor_execute(comp, code_type=SM80)

    assert isinstance(code, Code)
    assert code.code_type.kind == "lto"
    assert code.isa_version.major >= 12
    assert code.isa_version.minor >= 0
    assert code.code_type.cc.major == 8
    assert code.code_type.cc.minor == 0
    assert isinstance(code.data, bytes)
    assert len(code.data) > 0


def test_universal_fatbin():
    fatbin = get_compressor_universal_fatbin()
    assert isinstance(fatbin, bytes)
    # A fatbin starts with the magic number 0xBA55ED50 (little-endian).
    assert fatbin[:4] == bytes.fromhex("50ed55ba")
    # The fatbin is the same for every compressor and is built once.
    assert get_compressor_universal_fatbin() is fatbin


def test_symbols_differ():
    _, compress_symbol = compile_compressor_execute(make(direction="compress"), code_type=SM80)
    _, decompress_symbol = compile_compressor_execute(make(direction="decompress"), code_type=SM80)
    assert compress_symbol != decompress_symbol


@pytest.mark.parametrize("code_type", [SM75, SM80, SM86, SM89, SM90, SM100, SM101, SM103, SM120, SM121])
def test_sm(code_type):
    skip_unsupported_sm(code_type)
    comp = make(sm=code_type.cc)
    code, symbol = compile_compressor_execute(comp, code_type=code_type)

    assert isinstance(code.data, bytes)
    assert len(code.data) > 0
    assert len(symbol) > 0


@pytest.mark.parametrize("code_type", [("lto", (7, 5)), ("lto", (8, 0))])
def test_sm_tuple(code_type):
    comp = make(sm=SM75.cc)
    code, symbol = compile_compressor_execute(comp, code_type=code_type)
    assert len(code.data) > 0
    assert len(symbol) > 0
    assert code.code_type.kind == code_type[0]
    assert code.code_type.cc.major == code_type[1][0]
    assert code.code_type.cc.minor == code_type[1][1]


@pytest.mark.parametrize(
    "opt, value, error",
    [
        ("algorithm", "zstd", ValueError),
        ("algorithm", None, ValueError),
        ("data_type", np.int8, ValueError),
        ("data_type", np.float32, ValueError),
        ("data_type", "not-a-type", ValueError),
        ("direction", "forward", ValueError),
        ("execution", "Thread", ValueError),
        ("max_uncomp_chunk_size", 0, ValueError),
        ("max_uncomp_chunk_size", -1, ValueError),
        ("max_uncomp_chunk_size", 1.5, ValueError),
        ("max_uncomp_chunk_size", (1 << 24) + 1, ValueError),
        ("max_uncomp_chunk_size", None, ValueError),  # required for compression
        ("sm", ComputeCapability(7, 0), RuntimeError),
        ("sm", ComputeCapability(7, 2), RuntimeError),
        ("sm", ComputeCapability(1000, 0), RuntimeError),
        ("sm", "sm80", ValueError),
        ("block_dim", (128, 1, 1), ValueError),  # Warp execution
        ("block_warp", (4, True), ValueError),  # Warp execution
    ],
)
def test_negative(opt, value, error):
    kwargs = {"algorithm": "lz4", "data_type": np.uint8, "direction": "compress", "execution": "Warp"}
    kwargs[opt] = value
    with pytest.raises(error):
        make(**kwargs)


@pytest.mark.parametrize(
    "algorithm, data_type",
    [
        ("lz4", np.float16),
        ("ans", np.uint16),
        ("ans", np.uint32),
    ],
)
def test_unsupported_algorithm_data_type(algorithm, data_type):
    with pytest.raises(ValueError, match="data_type"):
        make(algorithm, data_type)


@pytest.mark.parametrize(
    "data_type, chunk_size, valid",
    [
        (np.uint8, 1, True),
        (np.uint16, 1, False),
        (np.uint16, 2, True),
        (np.uint32, 3, False),
        (np.uint32, 4, True),
        (np.uint8, 1 << 24, True),
    ],
)
def test_chunk_size_bounds(data_type, chunk_size, valid):
    if valid:
        comp = make("lz4", data_type, max_uncomp_chunk_size=chunk_size)
        assert comp.max_comp_chunk_size >= chunk_size
    else:
        with pytest.raises(ValueError, match="max_uncomp_chunk_size"):
            make("lz4", data_type, max_uncomp_chunk_size=chunk_size)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},  # neither block_dim nor block_warp
        {"block_dim": (128, 1, 1), "block_warp": (4, True)},  # mutually exclusive
        {"block_dim": (16, 1, 1)},  # less than one warp
        {"block_dim": (0, 1, 1)},
        {"block_dim": (32, 1, 1, 1)},
        {"block_dim": 128},
        {"block_warp": (0, True)},
        {"block_warp": (4,)},
        {"block_warp": (4, 1)},
        {"block_warp": 4},
    ],
)
def test_negative_block(kwargs):
    with pytest.raises(ValueError):
        make(execution="Block", **kwargs)


@pytest.mark.parametrize(
    "code_type, error",
    [
        (SM70, RuntimeError),
        (SM72, RuntimeError),
        (("lto", (7, 0)), RuntimeError),
        (("sass", (8, 0)), ValueError),
        (("lto", (1000, 0)), RuntimeError),
        ("lto", ValueError),
        (None, ValueError),
    ],
)
def test_negative_compile(code_type, error):
    with pytest.raises(error):
        compile_compressor_execute(make(), code_type=code_type)
