# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import functools
import logging
import math
import os
import random
import sys
from ast import literal_eval

import pytest

try:
    import cupy as cp
except ImportError:
    cp = None
try:
    import torch
except ImportError:
    torch = None

import numpy as np

import nvmath
from nvmath._internal._strides_helpers import compute_axis_order, compute_strides
from nvmath.fft import ExecutionCPU, ExecutionCUDA, _fft_impl
from nvmath.fft._common import NULL_PLAN_TRAITS_LOGGER
from nvmath.internal._layout import StridedLayout
from nvmath.memory import _MEMORY_MANAGER

from ..helpers import assert_reset_to_none_behavior, check_freed_after
from .utils.axes_utils import (
    get_fft_dtype,
    get_ifft_dtype,
    is_complex,
    is_half,
    size_of,
)
from .utils.check_helpers import (
    add_in_place,
    as_strided,
    assert_array_equal,
    assert_array_type,
    assert_eq,
    assert_norm_close,
    copy_array,
    get_array_device_id,
    get_array_element_strides,
    get_array_strides,
    get_device_ctx,
    get_fft_ref,
    get_ifft_ref,
    get_raw_ptr,
    get_scaled,
    get_transposed,
    intercept_default_allocations,
    is_decreasing,
    is_pow_2,
    record_event,
    should_skip_3d_unsupported,
    unfold,
    use_stream,
    wait_event,
)
from .utils.common_axes import (
    Direction,
    DType,
    ExecBackend,
    Framework,
    MemBackend,
    OptFftBlocking,
    OptFftLayout,
    OptFftType,
    ShapeKind,
)
from .utils.input_fixtures import (
    align_up,
    free_framework_pools,
    get_custom_stream,
    get_overaligned_view,
    get_random_input_data,
    init_assert_exec_backend_specified,
)
from .utils.support_matrix import (
    framework_exec_type_support,
    multi_gpu_only,
    opt_fft_type_direction_support,
    opt_fft_type_input_type_support,
    supported_backends,
    type_shape_support,
)

rng = random.Random(42)


# DO NOT REMOVE, this call creates a fixture that enforces
# specifying execution option to the FFT calls in tests
# defined in this file
assert_exec_backend_specified = init_assert_exec_backend_specified()


def get_default_num_threads():
    if os.name == "posix":
        num_threads = len(os.sched_getaffinity(0))
    else:
        num_threads = os.cpu_count() or 1
    return max(1, num_threads // 2)


@pytest.mark.parametrize("bad_value", [True, False])
def test_execution_cpu_rejects_bool_num_threads(bad_value):
    with pytest.raises(ValueError):
        ExecutionCPU(num_threads=bad_value)


def test_execution_cpu_accepts_valid_num_threads():
    assert ExecutionCPU(num_threads=4).num_threads == 4
    assert ExecutionCPU().num_threads is None


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "fft_dim",
        "batched",
        "dtype",
        "result_layout",
    ),
    [
        (
            framework,
            exec_backend,
            exec_backend.mem,
            fft_dim,
            batched,
            dtype,
            rng.choice(list(OptFftLayout)),
        )
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
        for fft_dim in [1, 2, 3]
        for batched in ["no", "left", "right"]
        for dtype in framework_exec_type_support[framework][exec_backend]
    ],
)
def test_stateful_nd_default_allocator(
    seeder,
    monkeypatch,
    framework,
    exec_backend,
    mem_backend,
    fft_dim,
    batched,
    dtype,
    result_layout,
):
    fft_dim_shape = {
        1: (1024,),
        2: (512, 512),
        3: (128, 128, 128),
    }
    shape = fft_dim_shape[fft_dim]

    if batched == "left":
        shape = (4,) + shape
        axes = tuple(i + 1 for i in range(fft_dim))
    elif batched == "right":
        shape = shape + (4,)
        axes = tuple(i for i in range(fft_dim))
    else:
        assert batched == "no"
        axes = None

    signal_0 = get_random_input_data(framework, shape, dtype, mem_backend)
    signal_1 = get_random_input_data(framework, shape, dtype, mem_backend)

    allocations = intercept_default_allocations(monkeypatch)
    expected_key = "torch" if framework == Framework.torch else "cupy"

    if dtype == DType.float16 and batched == "right":
        with pytest.raises(ValueError, match="is currently not supported for strided inputs"):
            nvmath.fft.FFT(
                signal_0,
                axes=axes,
                execution=exec_backend.nvname,
                options={"result_layout": result_layout.value},
            )
        return

    if should_skip_3d_unsupported(exec_backend, shape, axes):
        with pytest.raises(ValueError, match="The 3D batched FFT is not supported"):
            nvmath.fft.FFT(
                signal_0,
                axes=axes,
                execution=exec_backend.nvname,
                options={"result_layout": result_layout.value},
            )
        return

    with nvmath.fft.FFT(
        signal_0,
        axes=axes,
        execution=exec_backend.nvname,
        options={"result_layout": result_layout.value},
    ) as f:
        f.plan()
        # The Workspace fast-path bypasses the allocator entirely for 0-byte plans.
        expected_allocations = 1 if exec_backend == ExecBackend.cufft and f.workspace.size > 0 else 0
        fft_0 = f.execute()

        assert allocations[expected_key] == expected_allocations, f"{allocations}, {expected_key}"
        assert all(allocations[key] == 0 for key in allocations if key != expected_key), f"{allocations}, {expected_key}"

        f.reset_operand(signal_1)
        fft_1 = f.execute()

        assert allocations[expected_key] == expected_allocations, f"{allocations}, {expected_key}"
        assert all(allocations[key] == 0 for key in allocations if key != expected_key), f"{allocations}, {expected_key}"

        assert_array_type(fft_0, framework, mem_backend, get_fft_dtype(dtype))
        assert_array_type(fft_1, framework, mem_backend, get_fft_dtype(dtype))
        if result_layout == OptFftLayout.natural:
            fft_0_strides = get_array_strides(fft_0)
            assert is_decreasing(fft_0_strides), f"{fft_0_strides}"
            fft_1_strides = get_array_strides(fft_1)
            assert is_decreasing(fft_1_strides), f"{fft_1_strides}"

        assert_norm_close(fft_0, get_fft_ref(signal_0, axes=axes), exec_backend=exec_backend)
        assert_norm_close(fft_1, get_fft_ref(signal_1, axes=axes), exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "fft_dim",
        "dtype",
    ),
    [
        (
            framework,
            exec_backend,
            exec_backend.mem,
            fft_dim,
            dtype,
        )
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
        for fft_dim in [1, 2, 3]
        for dtype in framework_exec_type_support[framework][exec_backend]
        if is_complex(dtype) and (not is_half(dtype) or fft_dim == 1)
    ],
)
def test_stateful_nd_custom_allocator(seeder, monkeypatch, framework, exec_backend, mem_backend, fft_dim, dtype):
    fft_dim_shape = {
        1: (512,),
        2: (256, 512),
        3: (64, 128, 32),
    }
    shape = fft_dim_shape[fft_dim]

    signal = get_random_input_data(framework, shape, dtype, mem_backend)

    allocations = intercept_default_allocations(monkeypatch)
    logger = logging.getLogger("dummy_logger")
    allocator = _MEMORY_MANAGER["_raw"](device_id=0, logger=logger)
    expected_key = "raw"

    with nvmath.fft.FFT(signal, execution=exec_backend.nvname, options={"allocator": allocator}) as f:
        f.plan()
        # The Workspace fast-path bypasses the allocator entirely for 0-byte plans.
        expected_allocations = 1 if exec_backend == ExecBackend.cufft and f.workspace.size > 0 else 0
        fft = f.execute(direction=Direction.forward.value)

        assert allocations[expected_key] == expected_allocations, f"{allocations}, {expected_key}"

        f.reset_operand(fft)
        ifft = f.execute(direction=Direction.inverse.value)

        assert allocations[expected_key] == expected_allocations, f"{allocations}, {expected_key}"
        assert all(allocations[key] == 0 for key in allocations if key != expected_key), f"{allocations}, {expected_key}"

        assert_array_type(fft, framework, mem_backend, dtype)
        assert_array_type(ifft, framework, mem_backend, dtype)

        assert_norm_close(fft, get_fft_ref(signal), exec_backend=exec_backend)
        assert_norm_close(ifft, get_scaled(signal, math.prod(shape)), exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "release_workspace",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            release_workspace,
        )
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for release_workspace in [False, True]
    ],
)
def test_stateful_release_workspace(seeder, monkeypatch, framework, exec_backend, mem_backend, release_workspace):
    shape = (2048, 128)
    dtype = DType.float32

    signal_0 = get_random_input_data(framework, shape, dtype, mem_backend)
    signal_1 = get_random_input_data(framework, shape, dtype, mem_backend)

    allocations = intercept_default_allocations(monkeypatch)
    if framework == Framework.torch:
        expected_key = "torch"
    elif framework == Framework.cupy:
        expected_key = "cupy"
    elif framework == Framework.numpy:
        expected_key = "raw"
    else:
        raise ValueError(f"Unknown framework: {framework}")

    with nvmath.fft.FFT(signal_0, execution=exec_backend.nvname) as f:
        f.plan()
        # The Workspace fast-path bypasses the allocator entirely for 0-byte plans;
        # if the plan needs a workspace, the first execute allocates once and the
        # second reuses it (or re-allocates after a release_workspace=True).
        if exec_backend == ExecBackend.cufft and f.workspace.size > 0:
            num_allocs_1, num_allocs_2 = 1, 2
        else:
            num_allocs_1, num_allocs_2 = 0, 0
        fft_0 = f.execute(direction=Direction.forward.value, release_workspace=release_workspace)

        assert allocations[expected_key] == num_allocs_1, f"{allocations}, {expected_key}"

        f.reset_operand(signal_1)
        fft_1 = f.execute(direction=Direction.forward.value, release_workspace=release_workspace)

        assert allocations[expected_key] == (num_allocs_2 if release_workspace else num_allocs_1), (
            f"{allocations}, {expected_key}"
        )
        assert all(allocations[key] == 0 for key in allocations if key != expected_key), f"{allocations}, {expected_key}"

        assert_array_type(fft_0, framework, mem_backend, get_fft_dtype(dtype))
        assert_array_type(fft_1, framework, mem_backend, get_fft_dtype(dtype))

        assert_norm_close(fft_0, get_fft_ref(signal_0), exec_backend=exec_backend)
        assert_norm_close(fft_1, get_fft_ref(signal_1), exec_backend=exec_backend)


@pytest.mark.parametrize(
    ("exec_backend", "mem_backend"),
    [
        (exec_backend, mem_backend)
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[Framework.torch]
    ],
)
@pytest.mark.parametrize("fft_type", ["C2C", "C2R"])
def test_stateful_lazy_conjugation(exec_backend, mem_backend, fft_type):
    """
    The FFT libraries cannot fuse PyTorch's lazy conjugation (e.g. set by `x.conj()`), so
    a lazily conjugated operand is rejected in the constructor and in reset_operand(),
    whether or not it is copied internally (across memory spaces, or for C2R).
    """
    torch = pytest.importorskip("torch")
    device = "cpu" if mem_backend == MemBackend.cpu else "cuda"
    # C2R takes the half-spectrum of a length-32 signal.
    shape = (17,) if fft_type == "C2R" else (32,)
    plain = torch.randn(shape, dtype=torch.complex64, device=device)
    lazy = torch.randn(shape, dtype=torch.complex64, device=device).conj()
    resolved = lazy.resolve_conj()
    assert lazy.is_conj()
    options = {"fft_type": fft_type}
    match = "PyTorch lazy conjugation of an FFT operand"

    with pytest.raises(ValueError, match=match):
        nvmath.fft.FFT(lazy, execution=exec_backend.nvname, options=options)
    with (
        nvmath.fft.FFT(plain, execution=exec_backend.nvname, options=options) as f,
        pytest.raises(ValueError, match=match),
    ):
        f.reset_operand(lazy)
    with nvmath.fft.FFT(plain, execution=exec_backend.nvname, options=options) as f:
        f.reset_operand(resolved)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "shape_kind",
        "shape",
        "axes",
        "dtype",
        "blocking",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            shape_kind,
            repr(shape),
            repr(axes),
            dtype,
            blocking,
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.cufft]
        if exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for shape_kind, shape, axes in [
            (ShapeKind.pow2, (641, 16, 16, 16), (1, 2, 3)),
            (ShapeKind.pow2, (4, 32, 32, 32), (1, 2, 3)),
            (ShapeKind.pow2, (32, 32, 32, 4), (0, 1, 2)),
            (ShapeKind.pow2, (4, 64, 64, 64), (1, 2, 3)),
            (ShapeKind.pow2, (64, 64, 64, 4), (0, 1, 2)),
            (ShapeKind.pow2, (1, 256, 256, 256), (1, 2, 3)),
            (ShapeKind.pow2, (128, 512, 17), (0, 1)),
            (ShapeKind.pow2, (17, 128, 512), (0, 1)),
            (ShapeKind.pow2, (64, 64, 641), (0, 1)),
            (ShapeKind.pow2, (4, 256), (1,)),
            (ShapeKind.pow2357, (2 * 3 * 5 * 7, 9, 7**2), (0, 1, 2)),
            (ShapeKind.pow2357, (4 * 49, 9 * 25, 13), (0, 1)),
            (ShapeKind.pow2357, (13, 4 * 49, 9 * 25), (1, 2)),
            (ShapeKind.prime, (31, 9973), (1,)),
            (ShapeKind.prime, (9973, 31), (0,)),
        ]
        for dtype in framework_exec_type_support[framework][exec_backend]
        if is_complex(dtype)
        and shape_kind in type_shape_support[exec_backend][dtype]
        and (not is_half(dtype) or math.prod(shape[a] for a in axes if a in axes) <= 1024)
        for blocking in OptFftBlocking
    ],
)
def test_custom_stream(seeder, framework, exec_backend, mem_backend, shape_kind, shape, axes, dtype, blocking):
    shape = literal_eval(shape)
    axes = literal_eval(axes)

    s0 = get_custom_stream(framework, is_numpy_stream_oriented=True)
    s1 = get_custom_stream(framework, is_numpy_stream_oriented=True)
    s2 = get_custom_stream(framework, is_numpy_stream_oriented=True)

    free_framework_pools(framework)

    with use_stream(s0):
        signal = get_random_input_data(framework, shape, dtype, mem_backend)
        scale = math.prod(shape[a] for a in axes)
        signal_scaled = get_scaled(signal, scale)

    e0 = record_event(s0)
    wait_event(s1, e0)

    if should_skip_3d_unsupported(exec_backend, shape, axes):
        with pytest.raises(ValueError, match="The 3D batched FFT is not supported"):
            nvmath.fft.FFT(
                signal,
                axes=axes,
                stream=s1,
                execution=exec_backend.nvname,
                options={"result_layout": "natural"},
            )
        return

    with nvmath.fft.FFT(
        signal,
        axes=axes,
        options={"blocking": blocking.value, "result_layout": "natural"},
        execution=exec_backend.nvname,
        stream=s1,
    ) as f:
        f.plan(stream=s1)
        fft = f.execute(direction=Direction.forward.value, stream=s1)
        f.reset_operand(fft, stream=s1)
        # While blocking = True makes the execute synchronous,
        # the cpu -> gpu in reset_operand is always async
        if mem_backend == MemBackend.cpu or blocking == OptFftBlocking.auto:
            e1 = record_event(s1)
            wait_event(s2, e1)
        ifft = f.execute(direction=Direction.inverse.value, stream=s2)

        with use_stream(s2):
            assert_array_type(ifft, framework, mem_backend, dtype)
            assert_norm_close(ifft, signal_scaled, shape_kind=shape_kind, exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "shape_kind",
        "shape",
        "axes",
        "dtype",
        "blocking",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            shape_kind,
            repr(shape),
            repr(axes),
            dtype,
            blocking,
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.cufft]
        if exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for shape_kind, shape, axes in [
            (ShapeKind.pow2, (641, 16, 16, 16), (1, 2, 3)),
            (ShapeKind.pow2, (4, 32, 32, 32), (1, 2, 3)),
            (ShapeKind.pow2, (32, 32, 32, 4), (0, 1, 2)),
            (ShapeKind.pow2, (4, 64, 64, 64), (1, 2, 3)),
            (ShapeKind.pow2, (64, 64, 64, 4), (0, 1, 2)),
            (ShapeKind.pow2, (128, 512, 17), (0, 1)),
            (ShapeKind.pow2, (17, 128, 512), (0, 1)),
            (ShapeKind.pow2, (64, 64, 641), (0, 1)),
            (ShapeKind.pow2, (4, 256), (1,)),
            (ShapeKind.pow2357, (2 * 3 * 5 * 7, 9, 7**2), (0, 1, 2)),
            (ShapeKind.pow2357, (4 * 49, 9 * 25, 13), (0, 1)),
            (ShapeKind.pow2357, (13, 4 * 49, 9 * 25), (1, 2)),
            (ShapeKind.prime, (31, 9973), (1,)),
            (ShapeKind.prime, (9973, 31), (0,)),
        ]
        for dtype in framework_exec_type_support[framework][exec_backend]
        if is_complex(dtype)
        and shape_kind in type_shape_support[exec_backend][dtype]
        and (not is_half(dtype) or math.prod(shape[a] for a in axes if a in axes) <= 1024)
        for blocking in OptFftBlocking
    ],
)
def test_custom_stream_inplace(seeder, framework, exec_backend, mem_backend, shape_kind, shape, axes, dtype, blocking):
    shape = literal_eval(shape)
    axes = literal_eval(axes)
    s0 = get_custom_stream(framework, is_numpy_stream_oriented=True)
    s1 = get_custom_stream(framework, is_numpy_stream_oriented=True)

    free_framework_pools(framework)

    with use_stream(s0):
        signal = get_random_input_data(framework, shape, dtype, mem_backend)
        scale = math.prod(shape[a] for a in axes)
        signal_scaled = get_scaled(signal, scale * 2)

    if should_skip_3d_unsupported(exec_backend, shape, axes):
        with pytest.raises(ValueError, match="The 3D batched FFT is not supported"):
            nvmath.fft.FFT(
                signal,
                axes=axes,
                stream=s0,
                options={"blocking": blocking.value, "inplace": True},
                execution=exec_backend.nvname,
            )
        return

    with nvmath.fft.FFT(
        signal,
        axes=axes,
        options={"blocking": blocking.value, "inplace": True},
        stream=s0,
        execution=exec_backend.nvname,
    ) as f:
        f.plan(stream=s0)
        f.execute(direction=Direction.forward.value, stream=s0)
        if blocking == OptFftBlocking.auto:
            e = record_event(s0)
            wait_event(s1, e)
        with use_stream(s1):
            add_in_place(signal, signal)
        # Even though we're running in place, for CPU, the internal GPU
        # copy is not affected by the add_in_place
        if mem_backend == MemBackend.cpu:
            f.reset_operand(signal, stream=s1)
        f.execute(direction=Direction.inverse.value, stream=s1)

        with use_stream(s1):
            assert_array_type(signal, framework, mem_backend, dtype)
            assert_norm_close(signal, signal_scaled, shape_kind=shape_kind, exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "shape_kind",
        "shape",
        "axes",
        "dtype",
        "blocking",
        "result_layout",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            shape_kind,
            repr(shape),
            repr(axes),
            dtype,
            blocking,
            result_layout,
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.cufft]
        if exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for shape_kind, shape, axes in [
            (ShapeKind.pow2, (641, 16, 16, 16), (1, 2, 3)),
            (ShapeKind.pow2, (4, 32, 32, 32), (1, 2, 3)),
            (ShapeKind.pow2, (32, 32, 32, 4), (0, 1, 2)),
            (ShapeKind.pow2, (4, 64, 64, 64), (1, 2, 3)),
            (ShapeKind.pow2, (64, 64, 64, 4), (0, 1, 2)),
            (ShapeKind.pow2, (128, 512, 17), (0, 1)),
            (ShapeKind.pow2, (17, 128, 512), (0, 1)),
            (ShapeKind.pow2, (64, 64, 641), (0, 1)),
            (ShapeKind.pow2, (4, 256), (1,)),
            (ShapeKind.pow2357, (2 * 3 * 5 * 7, 9, 7**2), (0, 1, 2)),
            (ShapeKind.pow2357, (4 * 49, 9 * 25, 13), (0, 1)),
            (ShapeKind.pow2357, (13, 4 * 49, 9 * 25), (1, 2)),
            (ShapeKind.prime, (31, 9973), (1,)),
            (ShapeKind.prime, (9973, 31), (0,)),
        ]
        for dtype in framework_exec_type_support[framework][exec_backend]
        if shape_kind in type_shape_support[exec_backend][dtype]
        and (not is_half(dtype) or math.prod(shape[a] for a in axes if a in axes) <= 1024)
        for blocking in OptFftBlocking
        for result_layout in OptFftLayout
    ],
)
def test_custom_stream_busy_input(
    seeder,
    framework,
    exec_backend,
    mem_backend,
    shape_kind,
    shape,
    axes,
    dtype,
    blocking,
    result_layout,
):
    shape = literal_eval(shape)
    axes = literal_eval(axes)
    s0 = get_custom_stream(framework)

    free_framework_pools(framework)

    with use_stream(s0):
        signal = get_random_input_data(framework, shape, dtype, mem_backend)
        ref = get_scaled(get_fft_ref(signal, axes=axes), 4)

    if should_skip_3d_unsupported(exec_backend, shape, axes):
        with pytest.raises(ValueError, match="The 3D batched FFT is not supported"):
            nvmath.fft.FFT(
                signal,
                axes=axes,
                stream=s0,
                execution=exec_backend.nvname,
                options={
                    "blocking": blocking.value,
                    "result_layout": result_layout.value,
                },
            )
        return

    with nvmath.fft.FFT(
        signal,
        axes=axes,
        options={"blocking": blocking.value, "result_layout": result_layout.value},
        stream=s0,
        execution=exec_backend.nvname,
    ) as f:
        f.plan(stream=s0)
        with use_stream(s0):
            add_in_place(signal, signal)
            add_in_place(signal, signal)
            if mem_backend == MemBackend.cpu:
                f.reset_operand(signal, stream=s0)

        fft = f.execute(direction=Direction.forward.value, stream=s0)

        with use_stream(s0):
            assert_array_type(fft, framework, mem_backend, get_fft_dtype(dtype))
            assert_norm_close(fft, ref, shape_kind=shape_kind, exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "dtype",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            dtype,
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.cufft]
        if exec_backend in supported_backends.exec
        for mem_backend in [MemBackend.cuda]
        if mem_backend in supported_backends.framework_mem[framework]
        for dtype in framework_exec_type_support[framework][exec_backend]
    ],
)
@multi_gpu_only
def test_arrays_different_devices(seeder, framework, exec_backend, mem_backend, dtype):
    shape = (512, 512)
    signal_0 = get_random_input_data(framework, shape, dtype, mem_backend, device_id=0)
    signal_1 = get_random_input_data(framework, shape, dtype, mem_backend, device_id=1)

    fft_0, fft_1 = None, None
    try:
        fft_0 = nvmath.fft.FFT(
            signal_0,
            options={"blocking": "auto"},
            execution=exec_backend.nvname,
        )
        fft_1 = nvmath.fft.FFT(
            signal_1,
            options={"blocking": "auto"},
            execution=exec_backend.nvname,
        )
        fft_0.plan()
        fft_1.plan()
        fft_0_out = fft_0.execute(direction=Direction.forward.value)
        fft_1_out = fft_1.execute(direction=Direction.forward.value)

    finally:
        if fft_1 is not None:
            fft_1.free()
        if fft_0 is not None:
            fft_0.free()

    assert_eq(get_array_device_id(fft_0_out), 0)
    assert_eq(get_array_device_id(fft_1_out), 1)
    assert_array_type(fft_0_out, framework, mem_backend, get_fft_dtype(dtype))
    assert_array_type(fft_1_out, framework, mem_backend, get_fft_dtype(dtype))

    assert_norm_close(fft_0_out, get_fft_ref(signal_0), exec_backend=exec_backend)
    with get_device_ctx(1, framework):
        assert_norm_close(fft_1_out, get_fft_ref(signal_1), exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.cufft]
        if exec_backend in supported_backends.exec
        for mem_backend in [MemBackend.cuda]
        if mem_backend in supported_backends.framework_mem[framework]
    ],
)
@multi_gpu_only
def test_multi_device_wrong_device(framework, exec_backend, mem_backend):
    shape = (32, 128)
    dtype = DType.complex64

    signal_0 = get_random_input_data(framework, shape, dtype, mem_backend, device_id=0)
    signal_1 = get_random_input_data(framework, shape, dtype, mem_backend, device_id=1)

    with nvmath.fft.FFT(
        signal_0,
        axes=[0, 1],
        options={"blocking": "auto", "result_layout": "natural"},
        execution=exec_backend.nvname,
    ) as f:
        f.plan()
        f.execute()
        with pytest.raises(ValueError, match="The new operand must be on the same device"):
            f.reset_operand(signal_1)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
    ),
    [
        (framework, exec_backend, mem_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
    ],
)
def test_unsupported_shape_change(framework, exec_backend, mem_backend):
    shape_0 = (512, 128)
    shape_1 = (256, 1024)
    dtype = DType.float64

    signal_0 = get_random_input_data(framework, shape_0, dtype, mem_backend)
    signal_1 = get_random_input_data(framework, shape_1, dtype, mem_backend)

    with nvmath.fft.FFT(signal_0, execution=exec_backend.nvname) as f:
        f.plan()
        f.execute(direction=Direction.forward.value)
        with pytest.raises(ValueError, match="The new operand's traits"):
            f.reset_operand(signal_1)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "direction",
        "fft_kind",
        "dtype",
    ),
    [
        (
            framework,
            exec_backend,
            exec_backend.mem,
            direction,
            fft_kind,
            dtype,
        )
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
        for direction, fft_kind in [
            (Direction.forward, OptFftType.c2r),
            (Direction.inverse, OptFftType.r2c),
            (-1, OptFftType.c2r),
            (1, OptFftType.r2c),
        ]
        for dtype in opt_fft_type_input_type_support[fft_kind]
        if dtype in framework_exec_type_support[framework][exec_backend]
        if not is_half(dtype)
    ],
)
def test_incorrect_fft_kind_direction(framework, exec_backend, mem_backend, direction, fft_kind, dtype):
    shape = (16,)
    signal = get_random_input_data(framework, shape, dtype, mem_backend)

    with nvmath.fft.FFT(
        signal,
        options={"blocking": "auto", "fft_type": fft_kind.value},
        execution=exec_backend.nvname,
    ) as fft:
        fft.plan()
        if isinstance(direction, int):
            direction_name = "FORWARD" if direction == -1 else "INVERSE"
            direction_value = direction
        else:
            direction_name = direction_value = direction.value
        with pytest.raises(
            ValueError,
            match=f"{direction_name} is not compatible with the FFT type '{fft_kind.value}'",
        ):
            fft.execute(direction=direction_value)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "dtype",
        "inplace",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            dtype,
            inplace,
        )
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for dtype in framework_exec_type_support[framework][exec_backend]
        if is_complex(dtype) and not is_half(dtype)
        for inplace in [False, True]
    ],
)
def test_reset_operand_forward_inverse(seeder, framework, exec_backend, mem_backend, dtype, inplace):
    shape = (128, 256, 3)
    axes = (0, 1)
    signal = get_random_input_data(framework, shape, dtype, mem_backend)
    fft_ref = get_fft_ref(signal, axes=axes)
    scale = math.prod(shape[a] for a in axes)
    ifft_ref = get_scaled(signal, scale)

    with nvmath.fft.FFT(
        signal,
        axes=axes,
        options={"blocking": "auto", "result_layout": "natural", "inplace": inplace},
        execution=exec_backend.nvname,
    ) as fft:
        fft.plan()

        out = fft.execute(direction=-1)
        assert_array_type(out, framework, mem_backend, dtype)
        assert_norm_close(out, fft_ref, exec_backend=exec_backend)

        if not inplace:
            fft.reset_operand(out)

        out2 = fft.execute(direction="inverse")
        assert_array_type(out2, framework, mem_backend, dtype)
        assert_norm_close(out2, ifft_ref, exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "direction",
        "dtype",
    ),
    [
        (
            framework,
            exec_backend,
            exec_backend.mem,
            direction,
            dtype,
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.fftw]
        if exec_backend in supported_backends.exec and exec_backend.mem in supported_backends.framework_mem[framework]
        for direction in [Direction.forward, -1, Direction.inverse, 1]
        for dtype in framework_exec_type_support[framework][exec_backend]
        if is_complex(dtype) and not is_half(dtype)
    ],
)
def test_reset_operand_unsupported_direction(framework, exec_backend, mem_backend, direction, dtype):
    shape = (3, 16, 3)
    axes = (1, 2)
    signal = get_random_input_data(framework, shape, dtype, mem_backend)

    if isinstance(direction, int):
        direction_value = direction
        other_direction = -direction
    else:
        direction_value = direction.value
        other_direction = (Direction.forward if direction == Direction.inverse else Direction.inverse).value

    with nvmath.fft.FFT(
        signal,
        axes=axes,
        execution=exec_backend.nvname,
    ) as fft:
        fft.plan(direction=direction_value)
        fft.execute(direction=direction_value)

        with pytest.raises(nvmath.bindings.nvpl.fft.FFTWError, match="Invalid plan handle"):
            fft.execute(direction=other_direction)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "dtype",
        "case",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            rng.choice([dt for dt in framework_exec_type_support[framework][exec_backend] if not is_half(dt)]),
            case,
        )
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for case in ["implicit_dict", "explicit_dict", "cls", "cls_default"]
        # execution can be inferred from memory backend or is passed explicitly
        if exec_backend.mem == mem_backend or case in ("explicit_dict", "cls")
    ],
)
def test_execution_options(seeder, framework, exec_backend, mem_backend, dtype, case):
    shape = (3, 5, 7)
    axes = (0, 1, 2)
    signal = get_random_input_data(framework, shape, dtype, mem_backend)
    fft_ref = get_fft_ref(signal, axes=axes)

    if exec_backend not in supported_backends.exec:
        pytest.skip("Backend unsupported on this machine")

    if exec_backend == ExecBackend.cufft:
        options = {"device_id": 0}
        cls = ExecutionCUDA
    else:
        options = {"num_threads": 16}
        cls = ExecutionCPU

    if case == "explicit_dict":
        expected_options = dict(**options)
        options["name"] = exec_backend.nvname.upper()
        expected_options["name"] = exec_backend.nvname.lower()
        assert len(options) == 2
    elif case == "cls":
        expected_options = dict(name=exec_backend.nvname.lower(), **options)
        assert len(options) == 1
        options = cls(**options)
    elif case == "cls_default":
        expected_options = {"name": exec_backend.nvname.lower()}
        if exec_backend == ExecBackend.cufft:
            expected_options["device_id"] = 0
        else:
            expected_options["num_threads"] = get_default_num_threads()
        options = cls()
    else:
        assert case == "implicit_dict"
        expected_options = dict(name=exec_backend.nvname.lower(), **options)
        assert len(options) == 1

    with nvmath.fft.FFT(signal, axes=axes, execution=options, options={"result_layout": "natural"}) as fft:
        assert len(expected_options) == 2
        for k, v in expected_options.items():
            assert getattr(fft.execution_options, k) == v

        fft.plan()
        out = fft.execute()
        assert_array_type(out, framework, mem_backend, get_fft_dtype(dtype))
        assert_norm_close(out, fft_ref, exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "dtype",
    ),
    [
        (
            framework,
            exec_backend,
            exec_backend.mem,
            dtype,
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.fftw]
        if exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
        for dtype in framework_exec_type_support[framework][exec_backend]
    ],
)
def test_num_threads_option(seeder, framework, exec_backend, mem_backend, dtype):
    if get_default_num_threads() < 8:
        pytest.skip("Not enough cores to run the test")

    shape = (127, 256, 128)
    axes = (1, 2)
    signal = get_random_input_data(framework, shape, dtype, mem_backend)
    ref = get_fft_ref(signal, axes)

    with nvmath.fft.FFT(signal, axes=axes, execution={"name": "cpu", "num_threads": 16}) as fft:
        fft.plan()
        fft_out_mt = fft.execute()

    with nvmath.fft.FFT(signal, axes=axes, execution={"name": "cpu", "num_threads": 1}) as fft:
        fft.plan()
        fft_out_1 = fft.execute()

    assert_array_type(fft_out_mt, framework, mem_backend, get_fft_dtype(dtype))
    assert_array_type(fft_out_1, framework, mem_backend, get_fft_dtype(dtype))
    assert_norm_close(fft_out_mt, ref, exec_backend=exec_backend)
    assert_norm_close(fft_out_1, ref, exec_backend=exec_backend)


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "dtype",
        "inplace",
        "shape",
        "axes",
    ),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            dtype,
            inplace,
            repr(shape),
            repr(axes),
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.fftw]
        if exec_backend in supported_backends.exec
        for mem_backend in ({MemBackend.cuda: MemBackend.cpu, MemBackend.cpu: MemBackend.cuda}[exec_backend.mem],)
        if mem_backend in supported_backends.framework_mem[framework]
        for dtype in framework_exec_type_support[framework][exec_backend]
        for inplace in [False, True]
        if not inplace or is_complex(dtype)
        for shape, axes in [
            ((16,), (0,)),
            ((64, 256, 512), (1, 2)),
            ((65, 31, 127, 17), (0, 1, 2)),
        ]
    ],
)
def test_cpu_gpu_copy_sync(seeder, framework, exec_backend, mem_backend, dtype, inplace, shape, axes):
    if get_default_num_threads() < 8:
        pytest.skip("Not enough cores to run the test")
    free_framework_pools(framework)

    s_1 = get_custom_stream(framework)
    s_2 = get_custom_stream(framework)
    shape = literal_eval(shape)
    axes = literal_eval(axes)

    with use_stream(s_1):
        signal = get_random_input_data(framework, shape, dtype, mem_backend)
        noise = get_random_input_data(framework, shape, dtype, mem_backend)
        ref = get_fft_ref(get_scaled(signal, 4), axes)
        # There is a bug in cupy's fft cache - the same plan
        # will be used for different streams, without any synchronization.
        # https://github.com/cupy/cupy/issues/8079
        s_1.synchronize()
        add_in_place(signal, signal)

    with use_stream(s_2):
        signal_2 = get_random_input_data(framework, shape, dtype, mem_backend)
        ref_2 = get_fft_ref(get_scaled(signal_2, 4), axes)

    with nvmath.fft.FFT(
        signal,
        axes=axes,
        execution={"name": "cpu", "num_threads": 8},
        options={"inplace": inplace},
        stream=s_1,
    ) as fft:
        fft.plan(stream=s_1)
        with use_stream(s_1):
            # this should have no effect on the output result
            add_in_place(signal, noise)
        out = fft.execute(stream=s_1)
        with use_stream(s_1):
            add_in_place(out, out)

        with use_stream(s_2):
            add_in_place(signal_2, signal_2)
        fft.reset_operand(signal_2, stream=s_2)
        out_2 = fft.execute(stream=s_2)
        with use_stream(s_2):
            add_in_place(out_2, out_2)

    with use_stream(s_1):
        assert_array_type(out, framework, mem_backend, get_fft_dtype(dtype))
        assert_norm_close(out, ref, exec_backend=exec_backend)

    with use_stream(s_2):
        assert_array_type(out_2, framework, mem_backend, get_fft_dtype(dtype))
        assert_norm_close(out_2, ref_2, exec_backend=exec_backend)

    if inplace:
        assert out is signal
        assert out_2 is signal_2


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "dtype",
    ),
    [
        (
            framework,
            exec_backend,
            exec_backend.mem,
            dtype,
        )
        for framework in Framework.enabled()
        for exec_backend in [ExecBackend.fftw]
        if exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
        for dtype in framework_exec_type_support[framework][exec_backend]
    ],
)
def test_direction_planning_stateful_vs_statless(seeder, monkeypatch, framework, exec_backend, mem_backend, dtype):
    rets = []

    def wrap_call(fn):
        def wrapper(*args, **kwargs):
            ret = fn(*args, **kwargs)
            rets.append(ret.__reduce__()[1][:2])
            return ret

        return wrapper

    from nvmath.bindings.nvpl import fft as fftw

    monkeypatch.setattr(fftw, "plan_many", wrap_call(fftw.plan_many))

    if is_complex(dtype):
        fft_fn = nvmath.fft.fft
        ifft_fn = nvmath.fft.ifft
    else:
        fft_fn = nvmath.fft.rfft
        ifft_fn = nvmath.fft.irfft

    signal = get_random_input_data(framework, (15, 16), dtype, mem_backend)
    assert len(rets) == 0

    out = fft_fn(signal, execution=exec_backend.nvname)
    assert len(rets) == 1
    plan_forward, plan_backward = rets[-1]
    assert plan_forward != 0
    assert plan_backward == 0

    ifft_fn(out, execution=exec_backend.nvname)
    assert len(rets) == 2
    plan_forward, plan_backward = rets[-1]
    assert plan_forward == 0
    assert plan_backward != 0

    with nvmath.fft.FFT(signal, execution=exec_backend.nvname) as fft:
        fft.plan()
        assert len(rets) == 3
        plan_forward, plan_backward = rets[-1]
        if is_complex(dtype):
            assert plan_forward != 0
            assert plan_backward != 0
        else:
            assert plan_forward != 0
            assert plan_backward == 0

    if is_complex(dtype):
        with nvmath.fft.FFT(signal, options={"fft_type": "C2R"}, execution=exec_backend.nvname) as fft:
            fft.plan()
            assert len(rets) == 4
            plan_forward, plan_backward = rets[-1]
            assert plan_forward == 0
            assert plan_backward != 0


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "fft_type",
        "direction",
        "dtype",
        "shape",
        "axes",
        "inplace",
        "layout",
        "required_alignment",
    ),
    [
        (
            framework,
            exec_backend,
            exec_backend.mem,
            fft_type,
            direction,
            dtype,
            repr(shape),
            repr(axes),
            inplace,
            OptFftLayout.natural if not inplace else rng.choice(list(OptFftLayout)),
            size_of(get_fft_dtype(dtype)),
        )
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
        for fft_type in OptFftType
        for direction in opt_fft_type_direction_support[fft_type]
        for dtype in opt_fft_type_input_type_support[fft_type]
        if dtype in framework_exec_type_support[framework][exec_backend]
        for shape, axes in [
            ((1,), (0,)),
            ((5413, 13), (0,)),
            ((17, 1024), (1,)),
            ((13, 99), (0, 1)),
            ((32, 32, 11), (0, 1)),
            ((11, 32, 32), (1, 2)),
            ((2999, 6, 7), (0, 1, 2)),
            ((8, 16, 8, 31), (0, 1, 2)),
            ((31, 16, 16, 8), (1, 2, 3)),
        ]
        for inplace in [False, True]
        if not inplace or fft_type == OptFftType.c2c
    ],
)
def test_reset_operand_decreasing_alignment(
    seeder,
    framework,
    exec_backend,
    mem_backend,
    fft_type,
    direction,
    dtype,
    inplace,
    shape,
    axes,
    required_alignment,
    layout,
):
    """
    The test checks if the plan does not depend on the initial data alignment,
    especially host execution libs, which take the pointers to data
    during the planning.
    """
    free_framework_pools(framework)
    shape = literal_eval(shape)
    axes = literal_eval(axes)
    fft_dim = len(shape)
    if fft_type != OptFftType.c2r:
        problem_shape = shape
    else:
        # assume last_axis_parity = odd
        problem_shape = tuple(e if axes[-1] != i else 2 * (e - 1) + 1 for i, e in enumerate(shape))

    if should_skip_3d_unsupported(exec_backend, problem_shape, axes):
        pytest.skip("Older CTK does not support 3D FFT")

    # we will create the plan with the tensor starting at
    # the address aligned to exactly 512 bytes and then reset_operand
    # to tensors starting at the 256, 128, 64...-byte alignments,
    # stopping at the minimal required alignment, i.e. size_of(complex_dtype)
    # to make sure we are aligned to 512 and no more, we start with
    # tensor aligned to 1024 and set the 512 offset
    overalignment_lg2 = 10
    overalignment_bytes = 2**overalignment_lg2
    dtype_size = size_of(dtype)
    overalignment_elements = overalignment_bytes // dtype_size
    complex_dtype = get_fft_dtype(dtype)
    assert required_alignment == size_of(complex_dtype)
    assert overalignment_bytes % required_alignment == 0

    max_offset = overalignment_elements - 1
    last_extent = shape[-1]
    last_extent_sample_stride = dtype_size * (last_extent + max_offset)
    last_extent_sample_stride = align_up(last_extent_sample_stride, overalignment_bytes) // dtype_size
    assert last_extent_sample_stride >= last_extent + max_offset
    assert (dtype_size * last_extent_sample_stride) % overalignment_bytes == 0

    alignment_cases = tuple(
        (
            i,
            alignment,
            # Move to a new sample - to preserve input chracterictis for inplace cases.
            # Move by overaligned offset to preserve the overlignment.
            # Then shift from overaligned position to get exactly pointer
            # aligned to the ``alignment``
            offset := i * last_extent_sample_stride + (alignment // dtype_size),
            offset + last_extent,
        )
        for i, a_lg2 in enumerate(range(overalignment_lg2 - 1, -1, -1))
        if (alignment := 2**a_lg2) >= required_alignment
    )
    assert alignment_cases[0][1] == overalignment_bytes // 2
    assert alignment_cases[-1][1] == required_alignment

    all_samples_last_extent = len(alignment_cases) * last_extent_sample_stride
    all_view_shape = list(shape)
    all_view_shape[-1] = all_samples_last_extent
    all_view_shape = tuple(all_view_shape)
    signal_base, signal_overaligned = get_overaligned_view(overalignment_bytes, framework, all_view_shape, dtype, mem_backend)
    base_ptr = get_raw_ptr(signal_base)
    overaligned_ptr = get_raw_ptr(signal_overaligned)
    assert overaligned_ptr % overalignment_bytes == 0, f"{base_ptr}, {overaligned_ptr}"
    assert signal_overaligned.shape == all_view_shape
    assert 0 <= overaligned_ptr - base_ptr <= max_offset * dtype_size
    assert_array_type(signal_overaligned, framework, mem_backend, dtype)
    overaligned_copy = signal_overaligned if not inplace else copy_array(signal_overaligned)
    assert_array_equal(signal_overaligned, overaligned_copy)

    def decreasingly_aligned_signals():
        prev_end = 0
        for i, alignment, offset_start, offset_end in alignment_cases:
            assert offset_start < offset_end
            assert prev_end <= offset_start
            prev_end = offset_end
            slices = (slice(None),) * (fft_dim - 1) + (slice(offset_start, offset_end),)
            sample = signal_overaligned[slices]
            sample_copy = overaligned_copy[slices]
            assert sample.shape == shape
            assert sample_copy.shape == shape

            if fft_type == OptFftType.c2r:
                real_dtype = get_ifft_dtype(dtype, fft_type=fft_type)
                real_sample = get_random_input_data(framework, problem_shape, real_dtype, mem_backend)
                complex_sample = get_fft_ref(real_sample, axes=axes)
                assert complex_sample.shape == shape
                sample[:] = complex_sample[:]

            sample_ptr = get_raw_ptr(sample)
            assert sample_ptr % alignment == 0, f"{i}, {alignment}, {sample_ptr}, {overaligned_ptr}, {base_ptr}"
            assert sample_ptr % (2 * alignment) == alignment, f"{i}, {alignment}, {sample_ptr}, {overaligned_ptr}, {base_ptr}"
            assert_array_type(sample, framework, mem_backend, dtype)
            try:
                assert_array_equal(sample, sample_copy)
            except AssertionError as e:
                raise AssertionError(f"The copied sample is not equal for {alignment} (i={i})") from e

            yield i, alignment, sample, sample_copy

    samples = decreasingly_aligned_signals()
    i, alignment, sample, sample_copy = next(samples)
    assert i == 0
    assert 2 * alignment == overalignment_bytes

    if direction == Direction.forward:
        ref_fn = functools.partial(get_fft_ref, axes=axes)
    else:
        ref_fn = functools.partial(
            get_ifft_ref,
            axes=axes,
            is_c2c=fft_type == OptFftType.c2c,
            last_axis_parity="odd",
        )

    try:
        with nvmath.fft.FFT(
            sample,
            execution=exec_backend.nvname,
            options={
                "fft_type": fft_type.value,
                "inplace": inplace,
                "result_layout": layout.value,
                "last_axis_parity": "odd",
            },
            axes=axes,
        ) as fft:
            fft.plan()
            res = fft.execute(direction=direction.value.lower())
            ref = ref_fn(sample_copy)
            assert_norm_close(res, ref, exec_backend=exec_backend, axes=axes)
            for i, alignment, sample, sample_copy in samples:
                assert i > 0 and 2 * alignment < overalignment_bytes
                fft.reset_operand(sample)
                res = fft.execute(direction=direction.value.lower())
                ref = ref_fn(sample_copy)
                try:
                    assert_norm_close(res, ref, exec_backend=exec_backend, axes=axes)
                except AssertionError as e:
                    raise AssertionError(
                        f"The output and reference are not close for tesnor aligned to {alignment} (i={i})"
                    ) from e
    except ValueError as e:
        if (
            is_half(dtype)
            and exec_backend == ExecBackend.cufft
            and max(axes) < len(shape) - 1
            and (
                ("The R2C FFT of half-precision tensor" in str(e) and not is_complex(dtype) and fft_type == OptFftType.r2c)
                or ("The C2R FFT of half-precision tensor" in str(e) and is_complex(dtype) and fft_type == OptFftType.c2r)
            )
        ) or (
            "are incompatible with the existing FFT plan" in str(e)
            and fft_type == OptFftType.c2r
            and direction == Direction.inverse
            and len(shape) > 1
        ):
            # reset_operand will reject the operand as non-compatible
            # because the operand layout is non-contiguous
            # so the internal copy changes it
            pass
        else:
            raise
    except nvmath.bindings.cufft.cuFFTError as e:
        if (
            ("CUFFT_NOT_SUPPORTED" in str(e) or "CUFFT_SETUP_FAILED" in str(e))
            and is_half(dtype)
            and exec_backend == ExecBackend.cufft
            and any(not is_pow_2(problem_shape[a]) for a in axes)
        ):
            pass
        else:
            raise


@pytest.mark.skipif(cp is None, reason="CuPy is not available")
@pytest.mark.parametrize("use_plan_execute", [False, True], ids=["no_plan", "with_plan"])
def test_reference_count(use_plan_execute):
    """
    Test reference counts consistency before/after context manager.
    Only need a single scenario with CuPy to test scenario when tensors reside on GPU.
    """
    shape = 512, 512, 512
    axes = 0, 1
    a = cp.ones(shape, dtype=cp.complex64)

    initial_refcount_a = sys.getrefcount(a)

    # Create and optionally execute
    f = nvmath.fft.FFT(a, axes=axes, execution="cuda")
    with f:
        if use_plan_execute:
            f.plan()
            result = f.execute()
            cp.cuda.get_current_stream().synchronize()
        else:
            pass

    assert sys.getrefcount(a) == initial_refcount_a, "post op: a refcount changed"
    if use_plan_execute:
        with check_freed_after(result, "post op: result should have sole ownership"):
            del result


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
def test_c2r_same_space_no_operand_ref(framework, exec_backend):
    """
    For C2R when execution and memory spaces are the same, after __init__
    completes, the FFT object does not hold a reference to the user-provided
    operand because it's copied into an internal buffer.
    The user operand's refcount should be the same as before __init__.
    This test verifies this assumption.
    """
    shape = (15, 16)
    dtype = DType.complex64
    mem_backend = exec_backend.mem

    a = get_random_input_data(framework, shape, dtype, mem_backend)
    initial_refcount = sys.getrefcount(a)

    fft = nvmath.fft.FFT(a, options={"fft_type": "C2R"}, execution=exec_backend.nvname)

    assert sys.getrefcount(a) == initial_refcount, (
        f"C2R same-space: FFT.__init__ should not hold a reference to the user operand. "
        f"Refcount after init: {sys.getrefcount(a)}, expected: {initial_refcount}"
    )

    fft.free()


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "fft_type", "use_plan"),
    [
        (framework, exec_backend, mem_backend, fft_type, use_plan)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for fft_type in ["C2C", "C2R", "R2C"]
        for use_plan in [False, True]
    ],
)
def test_release_operand(framework, exec_backend, mem_backend, fft_type, use_plan):
    """
    Test that after release_operand(), the refcount of the user-provided
    operand returns to its initial value, both with and without planning/executing.
    """
    shape = (15, 16)
    dtype = DType.float32 if fft_type == "R2C" else DType.complex64
    a = get_random_input_data(framework, shape, dtype, mem_backend)
    initial_refcount = sys.getrefcount(a)

    fft = nvmath.fft.FFT(a, options={"fft_type": fft_type}, execution=exec_backend.nvname)
    if use_plan:
        fft.plan()
        result = fft.execute()
        with check_freed_after(result, "The caller should hold the only reference to the result buffer"):
            del result

    fft.release_operand()

    assert sys.getrefcount(a) == initial_refcount, (
        f"release_operand did not restore refcount for fft_type={fft_type}, use_plan={use_plan}. "
        f"Refcount after release: {sys.getrefcount(a)}, expected: {initial_refcount}"
    )

    fft.free()


@pytest.mark.parametrize(
    ("framework", "mem_backend", "fft_type"),
    [
        (framework, mem_backend, fft_type)
        for framework in Framework.enabled()
        for mem_backend in [MemBackend.cpu, MemBackend.cuda]
        if mem_backend in supported_backends.framework_mem[framework]
        for fft_type in ["C2C", "C2R", "R2C"]
    ],
)
def test_execute_after_release_operand_raises(framework, mem_backend, fft_type):
    """
    Test that calling execute() after release_operand() raises a RuntimeError.
    """
    if ExecBackend.cufft not in supported_backends.exec:
        pytest.skip("cufft not available")

    shape = (15, 16)
    dtype = DType.float32 if fft_type == "R2C" else DType.complex64
    a = get_random_input_data(framework, shape, dtype, mem_backend)

    fft = nvmath.fft.FFT(a, options={"fft_type": fft_type}, execution="cuda")
    fft.plan()
    fft.execute()

    fft.release_operand()
    with pytest.raises(RuntimeError, match="cannot be performed after the operand has been released"):
        fft.execute()

    # Verify the plan is still usable after release_operand.
    a_new = get_random_input_data(framework, shape, dtype, mem_backend)
    fft.reset_operand(a_new)
    result = fft.execute()
    if fft_type == "C2R":
        # last axis is even, so we need to use the even parity
        ref = get_ifft_ref(a_new, axes=list(range(len(shape))), is_c2c=False, last_axis_parity="even")
    else:
        ref = get_fft_ref(a_new)
    assert_norm_close(result, ref)

    fft.free()


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("gpu_operand_gpu_exec", id="gpu_operand_gpu_exec"),
        pytest.param("gpu_operand_gpu_exec_c2r", id="gpu_operand_gpu_exec_c2r"),
        pytest.param("cpu_operand_gpu_exec", id="cpu_operand_gpu_exec"),
        pytest.param("gpu_operand_cpu_exec", id="gpu_operand_cpu_exec"),
    ],
)
def test_release_then_reset_unchecked(case):
    """
    Test that reset_operand_unchecked works after release_operand for all three cases.
    """
    cp = pytest.importorskip("cupy")
    shape = (64,)

    if case == "gpu_operand_gpu_exec":
        a = cp.random.rand(*shape).astype(cp.complex64)
        a_new = cp.random.rand(*shape).astype(cp.complex64)
        fft_type = "C2C"
        execution = "cuda"
    elif case == "gpu_operand_gpu_exec_c2r":
        c2r_shape = (shape[0] // 2 + 1,)
        a = cp.random.rand(*c2r_shape).astype(cp.complex64)
        a_new = cp.random.rand(*c2r_shape).astype(cp.complex64)
        fft_type = "C2R"
        execution = "cuda"
    elif case == "cpu_operand_gpu_exec":
        a = np.random.rand(*shape).astype(np.complex64)
        a_new = np.random.rand(*shape).astype(np.complex64)
        fft_type = "C2C"
        execution = "cuda"
    else:
        a = cp.random.rand(*shape).astype(cp.complex64)
        a_new = cp.random.rand(*shape).astype(cp.complex64)
        fft_type = "C2C"
        execution = "cpu"

    if fft_type == "C2R":
        ref = get_ifft_ref(a_new, axes=list(range(len(shape))), is_c2c=False, last_axis_parity="even")
    else:
        ref = get_fft_ref(a_new)

    try:
        fft = nvmath.fft.FFT(a, options={"fft_type": fft_type}, execution=execution)
    except RuntimeError as e:
        if "CPU execution is not available" in str(e):
            pytest.skip("FFTW not available")
        raise

    fft.plan()
    fft.execute()
    fft.release_operand()
    fft.reset_operand_unchecked(a_new)
    result = fft.execute()
    assert_norm_close(result, ref)

    fft.free()


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
def test_c2r_stale_operand_raises_on_second_execute(framework, exec_backend):
    """
    For C2R, calling execute() a second time without reset_operand() must raise
    a RuntimeError because cuFFT/FFTW destroys the internal operand copy during
    the first execute.
    """
    shape = (15, 16)
    dtype = DType.complex64
    mem_backend = exec_backend.mem

    a = get_random_input_data(framework, shape, dtype, mem_backend)

    with nvmath.fft.FFT(a, options={"fft_type": "C2R"}, execution=exec_backend.nvname) as f:
        f.plan()
        f.execute()

        with pytest.raises(RuntimeError, match="C2R FFTs.*execute.*cannot be called"):
            f.execute()


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
def test_c2r_reset_operand_between_executes(framework, exec_backend):
    """
    For C2R, calling reset_operand() or reset_operand_unchecked() between
    execute() calls must produce correct results each time.
    """
    shape = (64, 128)
    dtype = DType.complex64
    mem_backend = exec_backend.mem

    a = get_random_input_data(framework, shape, dtype, mem_backend)
    ref = get_ifft_ref(a, axes=[0, 1], is_c2c=False, last_axis_parity="even")

    with nvmath.fft.FFT(a, options={"fft_type": "C2R"}, execution=exec_backend.nvname) as f:
        f.plan()

        r1 = f.execute()
        assert_norm_close(r1, ref)

        f.reset_operand(a)
        r2 = f.execute()
        assert_norm_close(r2, ref)

        f.reset_operand_unchecked(a)
        r3 = f.execute()
        assert_norm_close(r3, ref)


def _reset_operand_different_shape_strides_impl(
    operand1, operand2, axes, exec_backend, reset_fn, result_layout="optimized", expect_optimized_layout=None
):
    """Shared logic for reset-operand tests: plan with operand1, execute,
    reset to operand2, verify class invariants and execution correctness.
    """
    ref1 = get_fft_ref(operand1, axes=list(axes))
    ref2 = get_fft_ref(operand2, axes=list(axes))

    options = nvmath.fft.FFTOptions(result_layout=result_layout)

    fft = nvmath.fft.FFT(operand1, axes=axes, execution=exec_backend.nvname, options=options)
    with fft:
        fft.plan()

        in_shape, in_strides = fft.get_input_layout()
        assert_eq(in_shape, operand1.shape)
        assert_eq(in_strides, get_array_element_strides(operand1))

        result1 = fft.execute()
        assert_norm_close(result1, ref1, exec_backend=exec_backend)

        if reset_fn == "checked":
            fft.reset_operand(operand2)
        else:
            fft.reset_operand_unchecked(operand2)

        # Class invariant: internal_operand_layout reflects the internal buffer.
        assert_eq(fft.internal_operand_layout.shape, tuple(fft.operand.shape))
        assert_eq(tuple(fft.internal_operand_layout.strides), tuple(fft.operand.strides))

        # get_input_layout() must be consistent with internal_operand_layout.
        in_shape2, in_strides2 = fft.get_input_layout()
        assert_eq(in_shape2, fft.internal_operand_layout.shape)
        assert_eq(in_strides2, fft.internal_operand_layout.strides)

        # After reset, plan_traits.result_shape/strides must match what a fresh
        # _fft_impl.compute_plan_traits (the single source of the plan-traits logic)
        # would produce for the internal buffer.
        fresh_traits = _fft_impl.compute_plan_traits(
            fft.operand.shape,
            fft.operand.strides,
            fft.axes,
            fft.operand.itemsize,
            fft.operand.dtype,
            fft.execution_options.name,
            fft.fft_abstract_type,
            fft.options.last_axis_parity,
            fft.options.result_layout,
            NULL_PLAN_TRAITS_LOGGER,
        )
        assert_eq(tuple(fft.plan_traits.result_shape), tuple(fresh_traits.result_shape))
        assert_eq(tuple(fft.plan_traits.result_strides), tuple(fresh_traits.result_strides))

        # Verify the optimized branch was actually exercised:
        # for interleaved cases, the post-reset result_strides must differ from
        # what the natural formula (compute_axis_order) would produce.
        if expect_optimized_layout:
            natural_order = compute_axis_order(fft.operand.strides, shape=fft.operand.shape)
            natural_strides = compute_strides(list(fft.plan_traits.result_shape), natural_order)
            assert tuple(fft.plan_traits.result_strides) != natural_strides, (
                f"Expected optimized result_strides to differ from natural, but both are {natural_strides}"
            )

        result2 = fft.execute()
        assert_norm_close(result2, ref2, exec_backend=exec_backend)


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "shape1", "shape2", "axes", "result_layout", "expect_optimized", "reset_fn"),
    [
        (framework, exec_backend, mem_backend, *case, reset_fn)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for case in [
            # Same shape — basic contract test (non-interleaved)
            ((64, 64), (64, 64), (0, 1), "optimized", False),
            # 1D FFT with rearranged batch dims (non-interleaved)
            ((2, 3, 64), (3, 2, 64), (2,), "optimized", False),
            ((4, 2, 32), (2, 4, 32), (2,), "optimized", False),
            # 2D FFT with rearranged batch dims (non-interleaved)
            ((2, 3, 16, 32), (3, 2, 16, 32), (2, 3), "optimized", False),
            # Interleaved samples (FFT on leading axis, batch on trailing axes).
            # These trigger optimized_result_layout=True with result_layout="optimized"
            # and natural layout with result_layout="natural".
            ((64, 2, 3), (64, 3, 2), (0,), "optimized", True),
            ((64, 2, 3), (64, 3, 2), (0,), "natural", False),
            ((16, 32, 2, 3), (16, 32, 3, 2), (0, 1), "optimized", True),
            ((16, 32, 2, 3), (16, 32, 3, 2), (0, 1), "natural", False),
        ]
        for reset_fn in ["checked", "unchecked"]
    ],
)
def test_reset_operand_with_rearranged_batch_dims(
    framework, exec_backend, mem_backend, shape1, shape2, axes, result_layout, expect_optimized, reset_fn
):
    """
    Reset the operand to one with rearranged batch dimensions but the
    same FFT key and verify that layout queries and execution
    produce correct results.
    """
    dtype = DType.complex64
    operand1 = get_random_input_data(framework, shape1, dtype, mem_backend)
    operand2 = get_random_input_data(framework, shape2, dtype, mem_backend)
    _reset_operand_different_shape_strides_impl(
        operand1, operand2, axes, exec_backend, reset_fn, result_layout, expect_optimized
    )


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "source_shape",
        "transpose_axes",
        "fft_axes",
        "result_layout",
        "expect_optimized",
        "reset_fn",
    ),
    [
        (framework, exec_backend, mem_backend, *case, reset_fn)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for case in [
            # 1D FFT: transpose batch dims (non-interleaved)
            ((3, 2, 64), (1, 0, 2), (2,), "optimized", False),
            # 2D FFT: transpose batch dims (non-interleaved)
            ((3, 2, 16, 32), (1, 0, 2, 3), (2, 3), "optimized", False),
            # Interleaved samples: FFT on leading axis, transpose trailing
            # batch dims. Exercises optimized_result_layout branch.
            ((64, 3, 2), (0, 2, 1), (0,), "optimized", True),
            ((64, 3, 2), (0, 2, 1), (0,), "natural", False),
        ]
        for reset_fn in ["checked", "unchecked"]
    ],
)
def test_reset_operand_with_transposed_strides(
    framework,
    exec_backend,
    mem_backend,
    source_shape,
    transpose_axes,
    fft_axes,
    result_layout,
    expect_optimized,
    reset_fn,
):
    """
    Reset the operand to one with the same shape but different strides
    (transposed batch dimensions) but the same FFT key and verify that
    layout queries and execution produce correct results.
    See test_transposed_strides_produce_same_key for why the keys match.
    """
    dtype = DType.complex64
    target_shape = tuple(source_shape[a] for a in transpose_axes)

    operand1 = get_random_input_data(framework, target_shape, dtype, mem_backend)
    source = get_random_input_data(framework, source_shape, dtype, mem_backend)
    operand2 = source.permute(transpose_axes) if framework == Framework.torch else source.transpose(transpose_axes)

    assert operand1.shape == operand2.shape
    assert get_array_element_strides(operand1) != get_array_element_strides(operand2)

    _reset_operand_different_shape_strides_impl(
        operand1, operand2, fft_axes, exec_backend, reset_fn, result_layout, expect_optimized
    )


@pytest.mark.parametrize(
    (
        "framework",
        "exec_backend",
        "mem_backend",
        "sample_shape",
        "sample_strides",
        "axes",
        "batch_stride",
    ),
    [
        (framework, exec_backend, mem_backend, repr(sample_shape), repr(sample_strides), repr(axes), batch_stride)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        if mem_backend.exec == exec_backend
        for sample_shape, sample_strides, axes, batch_stride in [
            # all sample strides equal, any axis should work
            # both with batch right and interleaved
            ((4, 4, 4), (3, 3, 3), (2, 3, 4), 5),
            ((4, 4, 4), (3, 3, 3), (2, 4, 3), 5),
            ((4, 4, 4), (3, 3, 3), (3, 4, 2), 5),
            ((4, 4, 4), (3, 3, 3), (2, 3, 4), 2),
            ((4, 4, 4), (3, 3, 3), (2, 4, 3), 2),
            ((4, 4, 4), (3, 3, 3), (3, 4, 2), 2),
            # default order will be (batch_axis, 2, batch_axis, 3, 4)
            # we can move 3, 4 before 2 since they are unit extents
            # getting another valid order (batch_axis, 3, 4, 2, batch_axis)
            # note however that moving 2 after 3, 4
            # i.e. (batch_axis, batch_axis, 3, 4, 2) is not valid
            ((5, 1, 1), (5, 1, 1), (3, 4, 2), 2),
            # converesly, we need to move the last axis (3) after the remaining
            # one (4)
            ((5, 1, 5), (3, 7, 1), (2, 4, 3), 2),
        ]
    ],
)
def test_reset_operand_with_non_unique_stride_order(
    framework, exec_backend, mem_backend, sample_shape, sample_strides, axes, batch_stride
):
    sample_shape = literal_eval(sample_shape)
    sample_strides = literal_eval(sample_strides)
    axes = literal_eval(axes)
    sample_layout = StridedLayout(shape=sample_shape, strides=sample_strides, itemsize=4)
    batch_layout = StridedLayout(shape=6, strides=batch_stride, itemsize=4)
    # Enforce updating the plan traits when resetting the operand
    # by changing the batch shape to a different but compatible one.
    sample_0 = batch_layout.reshaped((2, 3)) + sample_layout
    sample_1 = batch_layout.reshaped((3, 2)) + sample_layout
    assert sample_0.memory_range_size == sample_1.memory_range_size
    base_size = sample_0.memory_range_size
    base = get_random_input_data(framework, (base_size,), DType.float32, mem_backend)
    sample_0 = as_strided(base, sample_0.shape, sample_0.strides)
    sample_1 = as_strided(base, sample_1.shape, sample_1.strides)
    fft = nvmath.fft.FFT(sample_0, execution=exec_backend.nvname, axes=axes)
    fft.plan()
    out = fft.execute()
    ref = get_fft_ref(sample_0, axes=axes)
    assert_norm_close(out, ref, exec_backend=exec_backend)
    fft.reset_operand(sample_1)
    out = fft.execute()
    ref = get_fft_ref(sample_1, axes=axes)
    assert_norm_close(out, ref, exec_backend=exec_backend)


@pytest.mark.parametrize("with_release", [False, True])
def test_reset_operand_none(with_release):
    """reset_operand(None) always raises ValueError. See assert_reset_to_none_behavior."""
    cp = pytest.importorskip("cupy")

    a = cp.random.rand(16).astype(cp.complex64)
    with nvmath.fft.FFT(a, execution="cuda") as fft:
        fft.plan()
        assert_reset_to_none_behavior(
            with_release=with_release,
            single_operand=True,
            obj=fft,
        )


def _count_plans(monkeypatch):
    """Record every cuFFT or CPU FFT plan created from now on."""
    plans = []

    def counting(fn):
        def wrapper(*args, **kwargs):
            plans.append(fn)
            return fn(*args, **kwargs)

        return wrapper

    from nvmath.bindings import cufft

    monkeypatch.setattr(cufft, "xt_make_plan_many", counting(cufft.xt_make_plan_many))
    try:
        from nvmath.bindings.nvpl import fft as fftw
    except ImportError:
        pass
    else:
        monkeypatch.setattr(fftw, "plan_many", counting(fftw.plan_many))
    return plans


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
@pytest.mark.parametrize("checked", [True, False])
def test_reset_operand_transposed_operand(monkeypatch, framework, exec_backend, checked):
    """
    `a` along axis 1 and `a.T` along axis 0 are the same FFT (same key), so a reset can
    switch between them by changing the axes, reusing the plan.
    """
    plans = _count_plans(monkeypatch)
    a = get_random_input_data(framework, (4, 8), DType.complex64, exec_backend.mem)
    a_t = get_transposed(a, 0, 1)  # (8, 4) view of a: its axis 0 is a's axis 1
    with nvmath.fft.FFT(a, axes=(1,), execution=exec_backend.nvname) as fft:
        fft.plan()
        assert len(plans) == 1
        reset = fft.reset_operand if checked else fft.reset_operand_unchecked
        reset(a_t, axes=(0,))
        assert_norm_close(fft.execute(), get_fft_ref(a_t, axes=[0]), exec_backend=exec_backend)
        reset(a, axes=(1,))
        assert_norm_close(fft.execute(), get_fft_ref(a, axes=[1]), exec_backend=exec_backend)
    assert len(plans) == 1  # the resets reused the plan


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
@pytest.mark.parametrize("checked", [True, False])
def test_reset_operand_changes_rank(monkeypatch, framework, exec_backend, checked):
    """
    A (4, 8) operand along axis 1 and a (2, 2, 8) one along axis 2 are the same FFT (four
    length-8 rows), so a reset can change the rank by changing the axes. The result
    should take the new operand's shape.
    """
    plans = _count_plans(monkeypatch)
    a = get_random_input_data(framework, (4, 8), DType.complex64, exec_backend.mem)
    b = get_random_input_data(framework, (2, 2, 8), DType.complex64, exec_backend.mem)
    with nvmath.fft.FFT(a, axes=(1,), execution=exec_backend.nvname) as fft:
        fft.plan()
        assert len(plans) == 1
        reset = fft.reset_operand if checked else fft.reset_operand_unchecked
        reset(b, axes=(2,))
        result = fft.execute()
        assert tuple(result.shape) == (2, 2, 8)
        assert_norm_close(result, get_fft_ref(b, axes=[2]), exec_backend=exec_backend)
    assert len(plans) == 1  # the reset reused the plan


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
def test_reset_operand_rejects_axes_with_other_key(framework, exec_backend):
    """
    The checked reset rejects axes that give the new operand a different key, and the
    object keeps its operand and axes.
    """
    mem_backend = exec_backend.mem
    a = get_random_input_data(framework, (4, 8), DType.complex64, mem_backend)
    a_t = get_transposed(a, 0, 1)  # (8, 4) view of a
    with nvmath.fft.FFT(a, axes=(1,), execution=exec_backend.nvname) as fft:
        fft.plan()
        with pytest.raises(ValueError, match="The new operand's traits"):
            fft.reset_operand(a_t, axes=(1,))  # (8, 4) along axis 1: length-4 FFTs
        assert fft.axes == (1,)
        assert_norm_close(fft.execute(), get_fft_ref(a, axes=[1]), exec_backend=exec_backend)


def _one_framework_per_space(*, same_space=True, cross_space=True, every_framework=False):
    """
    (framework, exec_backend, mem_backend) with the first enabled framework for each pair
    of execution and memory backends, or with every framework. The keys and layouts under
    test depend on the memory spaces, not on the framework, so the metadata checks use one
    framework to keep the product of parameters small; the tests that allocate internal
    copies or reset operands use every framework, as the allocation is framework-specific.
    """
    cases = {}
    for framework in Framework.enabled():
        for exec_backend in supported_backends.exec:
            for mem_backend in supported_backends.framework_mem[framework]:
                is_cross_space = mem_backend != exec_backend.mem
                space_key = (framework, exec_backend, mem_backend) if every_framework else (exec_backend, mem_backend)
                if (cross_space if is_cross_space else same_space) and space_key not in cases:
                    cases[space_key] = (framework, exec_backend, mem_backend)
    return list(cases.values())


def _other_frameworks_per_space(*, same_space=True, cross_space=True):
    """
    The cases of _one_framework_per_space(every_framework=True) that aren't in
    _one_framework_per_space(): they cover the framework-specific allocation of internal
    copies, with fewer parameters.
    """
    one = _one_framework_per_space(same_space=same_space, cross_space=cross_space)
    every = _one_framework_per_space(same_space=same_space, cross_space=cross_space, every_framework=True)
    return [case for case in every if case not in one]


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "fft_type", "sliced", "checked"),
    [
        (framework, exec_backend, mem_backend, fft_type, sliced, checked)
        for cases, slicings, checks in (
            (_one_framework_per_space(), (False, True), (True, False)),
            (_other_frameworks_per_space(), (True,), (True,)),
        )
        for framework, exec_backend, mem_backend in cases
        for fft_type in ("C2C", "C2R")
        # cases where the FFT runs on an internal copy: across memory spaces, or C2R
        if mem_backend != exec_backend.mem or fft_type == "C2R"
        for sliced in slicings
        for checked in checks
    ],
)
def test_reset_operand_axes_change_for_copies(framework, exec_backend, mem_backend, fft_type, checked, sliced):
    """
    Both resets can change the axes when the FFT runs on an internal copy (across memory
    spaces, or C2R). The operand is square, so the new operand has the same shape and the
    previous buffer could be reused; it must not be, because its layout no longer matches
    the plan for the new axes. A sliced (non-dense) operand checks that the internal copy
    is dense with the layout that the key describes: here, the FFT axis innermost.
    """

    def ref(x, axis):
        if fft_type == "C2R":
            return get_ifft_ref(x, axes=[axis], is_c2c=False, last_axis_parity="even")
        return get_fft_ref(x, axes=[axis])

    options = {"fft_type": fft_type}
    execution = exec_backend.nvname
    a = get_random_input_data(framework, (8, 10 if sliced else 8), DType.complex64, mem_backend)[:, :8]
    a_t = get_transposed(a, 0, 1)  # (8, 8) view of a, same shape
    # a along axis 1 and a.T along axis 0 are the same transform in memory.
    assert nvmath.fft.FFT.create_key(a, axes=(1,), options=options, execution=execution) == nvmath.fft.FFT.create_key(
        a_t, axes=(0,), options=options, execution=execution
    )
    with nvmath.fft.FFT(a, axes=(1,), options=options, execution=execution) as fft:
        fft.plan()
        assert fft.get_input_layout() == ((8, 8), (8, 1))
        reset = fft.reset_operand if checked else fft.reset_operand_unchecked
        # New axes: the internal copy takes a.T's layout, which the plan expects.
        reset(a_t, axes=(0,))
        assert fft.axes == (0,)
        assert fft.get_input_layout() == ((8, 8), (1, 8))
        assert_norm_close(fft.execute(), ref(a_t, 0), exec_backend=exec_backend)
        # And back to the original operand and axes.
        reset(a, axes=(1,))
        assert fft.axes == (1,)
        assert fft.get_input_layout() == ((8, 8), (8, 1))
        assert_norm_close(fft.execute(), ref(a, 1), exec_backend=exec_backend)


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
@pytest.mark.parametrize("checked", [True, False])
def test_reset_operand_new_layout_before_first_execute(framework, exec_backend, checked):
    """
    A reset that changes the layout before the first execute() gets its result in the new
    layout (CPU execution preallocates the result in plan()).
    """
    a = get_random_input_data(framework, (8, 4), DType.complex64, exec_backend.mem)
    b = get_random_input_data(framework, (8, 2, 2), DType.complex64, exec_backend.mem)  # same key along axis 0
    with nvmath.fft.FFT(a, axes=(0,), execution=exec_backend.nvname) as fft:
        fft.plan()
        (fft.reset_operand if checked else fft.reset_operand_unchecked)(b)
        assert_norm_close(fft.execute(), get_fft_ref(b, axes=[0]), exec_backend=exec_backend)


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
@pytest.mark.parametrize("checked", [True, False])
def test_reset_operand_overlapping_operand_new_axes(monkeypatch, framework, exec_backend, checked):
    """
    Sliding windows of length 4 with hop 1 (h[i, j] = s[i + j], strides (1, 1)) read the
    same memory along axis 1 and along axis 0, so both have the same key and plan, but
    their results are transposed views of the plan's output. A reset that changes only
    the axes, with the same operand and layout, must update the result layout.
    """
    plans = _count_plans(monkeypatch)
    s = get_random_input_data(framework, (7,), DType.complex64, exec_backend.mem)
    h = unfold(s, 0, 4, 1)  # windows of length 4, hop 1: shape (4, 4), strides (1, 1)
    with nvmath.fft.FFT(h, axes=(1,), execution=exec_backend.nvname) as fft:
        fft.plan()
        assert_norm_close(fft.execute(), get_fft_ref(h, axes=[1]), exec_backend=exec_backend)
        reset = fft.reset_operand if checked else fft.reset_operand_unchecked
        reset(h, axes=(0,))
        assert_norm_close(fft.execute(), get_fft_ref(h, axes=[0]), exec_backend=exec_backend)
        reset(h, axes=(1,))
        assert_norm_close(fft.execute(), get_fft_ref(h, axes=[1]), exec_backend=exec_backend)
    assert len(plans) == 1  # the resets reused the plan


@pytest.mark.parametrize(("framework", "exec_backend"), [(f, e) for f, e, _ in _one_framework_per_space(cross_space=False)])
@pytest.mark.parametrize("result_layout", ["natural", "optimized"])
def test_c2r_reset_overlapping_operand_new_axes(monkeypatch, framework, exec_backend, result_layout):
    """
    A C2R FFT runs on a dense copy of the operand, and its key describes that copy, not
    the operand's strides. Sliding windows (h[i, j] = s[i + j], strides (1, 1)) along
    axis 1 and along axis 0 read the same memory, but the FFT runs on the same dense copy
    for both (strides (4, 1)), which needs different plans. The keys differ, so a reset
    to the new axes is rejected and leaves the FFT usable.
    """

    def ref(x, axis):
        return get_ifft_ref(x, axes=[axis], is_c2c=False, last_axis_parity="even")

    plans = _count_plans(monkeypatch)
    options = {"fft_type": "C2R", "result_layout": result_layout}
    execution = exec_backend.nvname
    s = get_random_input_data(framework, (7,), DType.complex64, exec_backend.mem)
    h = unfold(s, 0, 4, 1)  # windows of length 4, hop 1: shape (4, 4), strides (1, 1)
    key_1 = nvmath.fft.FFT.create_key(h, axes=(1,), options=options, execution=execution)
    key_0 = nvmath.fft.FFT.create_key(h, axes=(0,), options=options, execution=execution)
    assert key_1 != key_0
    with nvmath.fft.FFT(h, axes=(1,), options=options, execution=execution) as fft:
        fft.plan()
        assert fft.get_key() == key_1
        assert fft.get_input_layout() == ((4, 4), (4, 1))
        assert_norm_close(fft.execute(), ref(h, 1), exec_backend=exec_backend)
        with pytest.raises(ValueError, match="The new operand's traits"):
            fft.reset_operand(h, axes=(0,))
        assert fft.axes == (1,)
        fft.reset_operand(h)
        assert_norm_close(fft.execute(), ref(h, 1), exec_backend=exec_backend)
    assert len(plans) == 1


@pytest.mark.parametrize(("framework", "exec_backend"), [(f, e) for f, e, _ in _one_framework_per_space(cross_space=False)])
@pytest.mark.parametrize("result_layout", ["natural", "optimized"])
def test_c2r_copy_layout_not_plannable(framework, exec_backend, result_layout):
    """
    The batch of an operand with strides (4, 2, 3) along axis 2 starts at offsets
    0, 2, 4, 6, a constant distance, but its dense copy in the operand's stride order
    starts at 0, 1, 4, 5, which can't be planned, so the operand is rejected, by
    create_key as by the constructor, whatever the result layout.
    """
    base = get_random_input_data(framework, (10,), DType.complex64, exec_backend.mem)
    a = as_strided(base, (2, 2, 2), (4, 2, 3))
    options = {"fft_type": "C2R", "result_layout": result_layout}
    execution = exec_backend.nvname
    with pytest.raises(nvmath.fft.UnsupportedLayoutError):
        nvmath.fft.FFT.create_key(a, axes=(2,), options=options, execution=execution)
    with pytest.raises(nvmath.fft.UnsupportedLayoutError):
        nvmath.fft.FFT(a, axes=(2,), options=options, execution=execution)


@pytest.mark.skipif(
    Framework.torch not in Framework.enabled() or ExecBackend.cufft not in supported_backends.exec,
    reason="requires torch and cuFFT",
)
def test_half_precision_copy_across_spaces_is_dense():
    """
    cuFFT needs a unit input stride for a half-precision R2C FFT. Across memory spaces,
    the FFT runs on a dense copy, so a strided operand works like a contiguous one.
    """
    import torch

    a = torch.arange(16, dtype=torch.float16, device="cpu")[::2]
    b = a.contiguous()
    assert nvmath.fft.FFT.create_key(a, execution="cuda") == nvmath.fft.FFT.create_key(b, execution="cuda")
    result, expected = (torch.view_as_real(nvmath.fft.rfft(x, execution="cuda")) for x in (a, b))
    assert torch.equal(result, expected)


@pytest.mark.parametrize(("framework", "exec_backend", "mem_backend"), _one_framework_per_space())
def test_copy_keys_ignore_result_layout(framework, exec_backend, mem_backend):
    """
    The copy a C2R FFT runs on doesn't depend on the result layout, so for samples that
    aren't interleaved, the 'natural' and 'optimized' result layouts give the same key.
    """
    a = get_random_input_data(framework, (4, 4), DType.complex64, mem_backend)
    execution = exec_backend.nvname
    natural = nvmath.fft.FFT.create_key(
        a, axes=(0, 1), options={"fft_type": "C2R", "result_layout": "natural"}, execution=execution
    )
    optimized = nvmath.fft.FFT.create_key(
        a, axes=(0, 1), options={"fft_type": "C2R", "result_layout": "optimized"}, execution=execution
    )
    assert natural == optimized


@pytest.mark.parametrize(("framework", "exec_backend", "mem_backend"), _one_framework_per_space())
def test_copy_keys_interleaved_keep_result_layout(framework, exec_backend, mem_backend):
    """
    The C2R copy of an operand transformed along axis 0 keeps the batch innermost, so its
    samples are interleaved and the key records the result layout, as without a copy.
    """
    a = get_random_input_data(framework, (8, 4), DType.complex64, mem_backend)
    execution = exec_backend.nvname
    natural = nvmath.fft.FFT.create_key(
        a, axes=(0,), options={"fft_type": "C2R", "result_layout": "natural"}, execution=execution
    )
    optimized = nvmath.fft.FFT.create_key(
        a, axes=(0,), options={"fft_type": "C2R", "result_layout": "optimized"}, execution=execution
    )
    assert natural[-1][-1] == "natural"
    assert optimized[-1][-1] == "optimized"


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [(f, e) for f, e, _ in _one_framework_per_space(cross_space=False, every_framework=True)],
)
@pytest.mark.parametrize(("checked", "released"), [(True, False), (False, True)])
def test_c2r_reset_natural_layout_matches_fresh_plan(framework, exec_backend, checked, released):
    """
    With the 'natural' result layout, a C2R reset to an operand with swapped batch axes
    (same shape, FFT axes, and key) gives the result layout of a fresh plan for that
    operand, whichever reset method is used and whether the operand was released first.
    """
    a = get_random_input_data(framework, (2, 2, 4), DType.complex64, exec_backend.mem)[..., :3]
    b = get_transposed(a, 0, 1)
    options = {"fft_type": "C2R", "result_layout": "natural"}
    execution = exec_backend.nvname
    with nvmath.fft.FFT(b, axes=(2,), options=options, execution=execution) as fft:
        fft.plan()
        expected_strides = get_array_element_strides(fft.execute())
    with nvmath.fft.FFT(a, axes=(2,), options=options, execution=execution) as fft:
        fft.plan()
        if released:
            fft.release_operand()
        (fft.reset_operand if checked else fft.reset_operand_unchecked)(b)
        result = fft.execute()
        assert get_array_element_strides(result) == expected_strides
        ref = get_ifft_ref(b, axes=[2], is_c2c=False, last_axis_parity="even")
        assert_norm_close(result, ref, exec_backend=exec_backend)


_CROSS_SPACE_CASES = [
    (framework, exec_backend, mem_backend, fft_type)
    for framework, exec_backend, mem_backend in _one_framework_per_space(same_space=False)
    for fft_type in ("C2C", "R2C", "C2R")
]

# For the tests that allocate internal copies or reset operands: the other frameworks
# without R2C, whose copy only differs from C2C in the dtype.
_OTHER_FRAMEWORK_CROSS_SPACE_CASES = [
    (framework, exec_backend, mem_backend, fft_type)
    for framework, exec_backend, mem_backend in _other_frameworks_per_space(same_space=False)
    for fft_type in ("C2C", "C2R")
]

# Both memory spaces, for checks that don't depend on the copy.
_ANY_SPACE_CASES = [
    (framework, exec_backend, mem_backend, fft_type)
    for framework, exec_backend, mem_backend in _one_framework_per_space()
    for fft_type in ("C2C", "R2C", "C2R")
]


def _cross_space_dtype(fft_type):
    return DType.float32 if fft_type == "R2C" else DType.complex64


def _cross_space_options(fft_type, **options):
    return {"fft_type": "C2R", **options} if fft_type == "C2R" else options


def _cross_space_ref(fft_type, a, axes):
    if fft_type == "C2R":
        return get_ifft_ref(a, axes=axes, is_c2c=False, last_axis_parity="even")
    return get_fft_ref(a, axes=axes)


@pytest.mark.parametrize(("framework", "exec_backend", "mem_backend", "fft_type"), _CROSS_SPACE_CASES)
@pytest.mark.parametrize("result_layout", ["natural", "optimized"])
def test_copy_across_spaces_unsupported_copy_layout(framework, exec_backend, mem_backend, fft_type, result_layout):
    """
    Across memory spaces, the FFT runs on a dense copy of the operand in its stride order.
    The batch of an operand with strides (4, 2, 3) along axis 2 starts at offsets 0, 2, 4,
    6, but in such a copy at 0, 1, 4, 5, which can't be planned, so the operand is
    rejected, whatever the result layout.
    """
    base = get_random_input_data(framework, (10,), _cross_space_dtype(fft_type), mem_backend)
    a = as_strided(base, (2, 2, 2), (4, 2, 3))
    options = _cross_space_options(fft_type, result_layout=result_layout)
    execution = exec_backend.nvname
    with pytest.raises(nvmath.fft.UnsupportedLayoutError):
        nvmath.fft.FFT.create_key(a, axes=(2,), options=options, execution=execution)
    with pytest.raises(nvmath.fft.UnsupportedLayoutError):
        nvmath.fft.FFT(a, axes=(2,), options=options, execution=execution)


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "fft_type"), [case for case in _ANY_SPACE_CASES if case[3] != "C2C"]
)
def test_copy_breaks_stride_ties_like_the_plan(framework, exec_backend, mem_backend, fft_type):
    """
    FFT axes 1 and 3 of an operand with strides (1, 8, 2, 8) have the same stride. For R2C
    and C2R, the plan puts the last FFT axis (3) innermost of the two, and so must a dense
    copy in the operand's stride order: otherwise, that copy can't be planned with the
    'natural' result layout, which the operand itself supports.
    """
    base = get_random_input_data(framework, (64,), _cross_space_dtype(fft_type), mem_backend)
    a = as_strided(base, (4, 2, 1, 3), (1, 8, 2, 8))
    options = _cross_space_options(fft_type, result_layout="natural")
    execution = exec_backend.nvname
    key = nvmath.fft.FFT.create_key(a, axes=(1, 3), options=options, execution=execution)
    with nvmath.fft.FFT(a, axes=(1, 3), options=options, execution=execution) as fft:
        fft.plan()
        assert fft.get_key() == key
        if fft_type == "C2R" or mem_backend != exec_backend.mem:
            assert fft.get_input_layout() == ((4, 2, 1, 3), (1, 12, 4, 4))
        result = fft.execute()
        assert get_array_element_strides(result) == fft.get_output_layout()[1]
        assert_norm_close(result, _cross_space_ref(fft_type, a, [1, 3]), exec_backend=exec_backend)


@pytest.mark.parametrize(("framework", "exec_backend", "mem_backend", "fft_type"), _CROSS_SPACE_CASES)
def test_copy_across_spaces_interleaved_operand_keeps_layout(framework, exec_backend, mem_backend, fft_type):
    """
    A dense operand whose batch axis is innermost (FFT along axis 0 of a C-ordered array)
    can be planned in its own layout, so the copy across memory spaces keeps that layout,
    without reordering.
    """
    a = get_random_input_data(framework, (8, 16), _cross_space_dtype(fft_type), mem_backend)
    execution = exec_backend.nvname
    with nvmath.fft.FFT(a, axes=(0,), options=_cross_space_options(fft_type), execution=execution) as fft:
        fft.plan()
        assert fft.get_input_layout() == ((8, 16), (16, 1))
        assert_norm_close(fft.execute(), _cross_space_ref(fft_type, a, [0]), exec_backend=exec_backend)


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "fft_type"), [case for case in _ANY_SPACE_CASES if case[3] != "C2C"]
)
@pytest.mark.parametrize("result_layout", ["natural", "optimized"])
def test_last_axis_not_innermost(framework, exec_backend, mem_backend, fft_type, result_layout):
    """
    R2C and C2R need the last FFT axis to have the smallest stride of the FFT axes, which
    a C-ordered operand with axes=(1, 0) doesn't have, and neither does a dense copy in its
    stride order. It's rejected with or without a copy, whatever the result layout.
    """
    a = get_random_input_data(framework, (8, 6), _cross_space_dtype(fft_type), mem_backend)
    options = _cross_space_options(fft_type, result_layout=result_layout)
    execution = exec_backend.nvname
    with pytest.raises(nvmath.fft.UnsupportedLayoutError):
        nvmath.fft.FFT.create_key(a, axes=(1, 0), options=options, execution=execution)
    with pytest.raises(nvmath.fft.UnsupportedLayoutError):
        nvmath.fft.FFT(a, axes=(1, 0), options=options, execution=execution)


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "fft_type"), [case for case in _ANY_SPACE_CASES if case[3] == "C2R"]
)
@pytest.mark.parametrize("layout", ["reversed", "broadcast"])
def test_zero_or_negative_strides_on_non_singleton_axes_rejected(framework, exec_backend, mem_backend, fft_type, layout):
    """
    Operands with zero or negative strides on an axis of extent greater than one are
    rejected even when the FFT runs on a dense copy (C2R, in either memory space), which
    would have positive strides.
    """
    if layout == "reversed":
        if framework == Framework.torch:
            pytest.skip("torch tensors can't have negative strides")
        a = get_random_input_data(framework, (4, 8), _cross_space_dtype(fft_type), mem_backend)[:, ::-1]
    else:
        base = get_random_input_data(framework, (8,), _cross_space_dtype(fft_type), mem_backend)
        a = as_strided(base, (4, 8), (0, 1))
    options = _cross_space_options(fft_type)
    execution = exec_backend.nvname
    with pytest.raises(ValueError, match="zero or negative strides"):
        nvmath.fft.FFT.create_key(a, axes=(1,), options=options, execution=execution)
    with pytest.raises(ValueError, match="zero or negative strides"):
        nvmath.fft.FFT(a, axes=(1,), options=options, execution=execution)


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "fft_type"), [case for case in _ANY_SPACE_CASES if case[3] == "C2R"]
)
def test_zero_stride_on_singleton_axis_accepted(framework, exec_backend, mem_backend, fft_type):
    """
    The stride of an axis of extent one is ignored, so it may be zero.
    """
    base = get_random_input_data(framework, (8,), _cross_space_dtype(fft_type), mem_backend)
    a = as_strided(base, (1, 8), (0, 1))
    options = _cross_space_options(fft_type)
    execution = exec_backend.nvname
    key = nvmath.fft.FFT.create_key(a, axes=(1,), options=options, execution=execution)
    with nvmath.fft.FFT(a, axes=(1,), options=options, execution=execution) as fft:
        fft.plan()
        assert fft.get_key() == key


@pytest.mark.parametrize(("framework", "exec_backend", "mem_backend", "fft_type"), _CROSS_SPACE_CASES)
def test_reset_across_spaces_overlapping_operand_new_axes(monkeypatch, framework, exec_backend, mem_backend, fft_type):
    """
    Sliding windows (h[i, j] = s[i + j], strides (1, 1)) along axis 1 and along axis 0
    read the same memory, but across memory spaces the FFT runs on the same dense copy
    for both (strides (4, 1)), which needs different plans. The keys differ, so a reset
    to the new axes is rejected and leaves the FFT usable.
    """
    plans = _count_plans(monkeypatch)
    options = _cross_space_options(fft_type)
    execution = exec_backend.nvname
    s = get_random_input_data(framework, (7,), _cross_space_dtype(fft_type), mem_backend)
    h = unfold(s, 0, 4, 1)  # windows of length 4, hop 1: shape (4, 4), strides (1, 1)
    key_1 = nvmath.fft.FFT.create_key(h, axes=(1,), options=options, execution=execution)
    assert key_1 != nvmath.fft.FFT.create_key(h, axes=(0,), options=options, execution=execution)
    with nvmath.fft.FFT(h, axes=(1,), options=options, execution=execution) as fft:
        fft.plan()
        assert fft.get_key() == key_1
        assert fft.get_input_layout() == ((4, 4), (4, 1))
        assert_norm_close(fft.execute(), _cross_space_ref(fft_type, h, [1]), exec_backend=exec_backend)
        with pytest.raises(ValueError, match="The new operand's traits"):
            fft.reset_operand(h, axes=(0,))
        assert fft.axes == (1,)
        if fft_type == "C2R":
            fft.reset_operand(h)
        assert_norm_close(fft.execute(), _cross_space_ref(fft_type, h, [1]), exec_backend=exec_backend)
    assert len(plans) == 1


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "fft_type"), _CROSS_SPACE_CASES + _OTHER_FRAMEWORK_CROSS_SPACE_CASES
)
@pytest.mark.parametrize("layout", ["sliced", "permuted", "overlapping"])
def test_key_across_spaces_non_dense_operand(framework, exec_backend, mem_backend, fft_type, layout):
    """
    For a non-dense operand copied across memory spaces, get_key(), create_key() and
    create_key_from_metadata() agree, and they describe the copy the FFT runs on: an
    operand that already has the copy's layout has the same key.
    """
    dtype = _cross_space_dtype(fft_type)
    if layout == "sliced":
        a = get_random_input_data(framework, (4, 6, 10), dtype, mem_backend)[:, :, :8]
        axes = (1, 2)
        if fft_type == "C2R":
            # A multi-axis C2R of non-Hermitian data differs between libraries.
            a[...] = get_fft_ref(get_random_input_data(framework, (4, 6, 14), DType.float32, mem_backend), axes=list(axes))
    elif layout == "permuted":
        a = get_transposed(get_random_input_data(framework, (6, 4, 10), dtype, mem_backend)[..., :8], 0, 1)
        axes = (2,)
    else:
        a = unfold(get_random_input_data(framework, (11,), dtype, mem_backend), 0, 8, 1)
        axes = (0,)
    options = _cross_space_options(fft_type)
    execution = exec_backend.nvname

    def metadata_key(strides):
        return nvmath.fft.FFT.create_key_from_metadata(
            framework.name,
            tuple(a.shape),
            dtype.name,
            mem_backend.name,
            strides=strides,
            axes=axes,
            options=options,
            execution=execution,
        )

    key = nvmath.fft.FFT.create_key(a, axes=axes, options=options, execution=execution)
    assert key == metadata_key(get_array_element_strides(a))
    with nvmath.fft.FFT(a, axes=axes, options=options, execution=execution) as fft:
        fft.plan()
        assert fft.get_key() == key
        assert key == metadata_key(fft.get_input_layout()[1])
        assert_norm_close(fft.execute(), _cross_space_ref(fft_type, a, list(axes)), exec_backend=exec_backend)


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "fft_type", "result_layout"),
    [case + (result_layout,) for case in _CROSS_SPACE_CASES for result_layout in ("natural", "optimized")]
    + [case + ("optimized",) for case in _OTHER_FRAMEWORK_CROSS_SPACE_CASES],
)
@pytest.mark.parametrize(("checked", "released"), [(True, False), (False, True)])
def test_reset_across_spaces_new_copy_layout_matches_fresh_plan(
    framework, exec_backend, mem_backend, fft_type, checked, released, result_layout
):
    """
    Across memory spaces, a reset to an operand with swapped batch axes (same shape, FFT
    axes, and key) copies it in its own stride order: the input layout and the result
    layout are those of a fresh plan for that operand, whichever reset method is used and
    whether the operand was released first.
    """
    a = get_random_input_data(framework, (2, 2, 4), _cross_space_dtype(fft_type), mem_backend)[..., :3]
    b = get_transposed(a, 0, 1)
    options = _cross_space_options(fft_type, result_layout=result_layout)
    execution = exec_backend.nvname
    with nvmath.fft.FFT(b, axes=(2,), options=options, execution=execution) as fft:
        fft.plan()
        expected_input_layout = fft.get_input_layout()
        expected_strides = get_array_element_strides(fft.execute())
    with nvmath.fft.FFT(a, axes=(2,), options=options, execution=execution) as fft:
        fft.plan()
        assert fft.get_input_layout() != expected_input_layout
        if released:
            fft.release_operand()
        (fft.reset_operand if checked else fft.reset_operand_unchecked)(b)
        assert fft.get_input_layout() == expected_input_layout
        result = fft.execute()
        assert get_array_element_strides(result) == expected_strides
        assert_norm_close(result, _cross_space_ref(fft_type, b, [2]), exec_backend=exec_backend)


@pytest.mark.parametrize(
    ("framework", "exec_backend"),
    [
        (framework, exec_backend)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        if exec_backend.mem in supported_backends.framework_mem[framework]
    ],
)
@pytest.mark.parametrize("checked", [True, False])
def test_reset_operand_axes_values(framework, exec_backend, checked):
    """
    Reset ``axes``: ``None`` (the default) keeps the current axes, unlike in the
    constructor where it means all axes; a sequence of ints sets the axes.
    """
    a = get_random_input_data(framework, (4, 8), DType.complex64, exec_backend.mem)
    # A C2C FFT over axes (1, 0) has the same key as over all axes (0, 1).
    with nvmath.fft.FFT(a, axes=(1, 0), execution=exec_backend.nvname) as fft:
        fft.plan()
        reset = fft.reset_operand if checked else fft.reset_operand_unchecked
        # None keeps the axes the object has now: it does not mean all axes (0, 1).
        reset(a, axes=None)
        assert fft.axes == (1, 0)
        # Omitting axes is the same as None.
        reset(a)
        assert fft.axes == (1, 0)
        assert_norm_close(fft.execute(), get_fft_ref(a, axes=[1, 0]), exec_backend=exec_backend)
        # All axes of the new operand must be passed explicitly.
        reset(a, axes=range(len(a.shape)))
        assert fft.axes == (0, 1)
        assert_norm_close(fft.execute(), get_fft_ref(a, axes=[0, 1]), exec_backend=exec_backend)
        # None keeps the new axes too.
        reset(a, axes=None)
        assert fft.axes == (0, 1)
        # Invalid axes raise, and the axes are unchanged.
        with pytest.raises(ValueError, match="Invalid axis"):
            reset(a, axes=(2,))
        assert fft.axes == (0, 1)
