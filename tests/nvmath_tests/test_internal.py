# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import gc
import importlib
import subprocess
import sys
import threading
import typing
import weakref

import pytest
from cuda.core import system
from hypothesis import given
from hypothesis import strategies as st

from nvmath._internal.stream._impl import RESOLVERS, cached_get_or_create_stream
from nvmath.internal import package_wrapper, tensor_wrapper, utils
from nvmath.internal._device_utils import get_device
from nvmath.memory import _MEMORY_MANAGER


def _clear_stream_holder_caches() -> None:
    """Drop every lru_cache that can keep a :class:`StreamHolder` alive.

    Reaches into module-internals on purpose: this test exercises holder
    eviction (see the ``stream_holder_keeps_external_stream_alive`` family)
    and needs to simulate the caches dropping a holder. Two layers keep a
    holder reachable, so both are cleared:

    - the process-global cache behind :func:`get_or_create_stream`, and
    - each resolver's own holder-cache triple, reached by walking the
      resolver registry.
    """
    cached_get_or_create_stream.cache_clear()
    for per_device in RESOLVERS.values():
        for resolver in per_device.values():
            resolver._get_holder_from_external.cache_clear()
            resolver._get_holder_from_wrapper.cache_clear()
            resolver._get_holder_from_current.cache_clear()


_device_count = system.get_num_devices()

_cupy_available = False
try:
    import cupy as cp
    from cupy.cuda.runtime import getDevice, setDevice

    _cupy_available = True
except ModuleNotFoundError:
    pass

try:
    import torch
except ModuleNotFoundError:
    pass


class TestDeviceCtx:
    @pytest.mark.skipif(_device_count < 2, reason="2+ GPUs required for this test.")
    @pytest.mark.skipif(not _cupy_available, reason="CuPy required for this test.")
    def test_device_ctx(self):
        assert getDevice() == 0
        with utils.device_ctx(0):
            assert getDevice() == 0
            with utils.device_ctx(1):
                assert getDevice() == 1
                with utils.device_ctx(0):
                    assert getDevice() == 0
                assert getDevice() == 1
            assert getDevice() == 0
        assert getDevice() == 0

        with utils.device_ctx(1):
            assert getDevice() == 1
            setDevice(0)
            with utils.device_ctx(1):
                assert getDevice() == 1
            assert getDevice() == 0
        assert getDevice() == 0

    @pytest.mark.skipif(_device_count < 2, reason="2+ GPUs required for this test.")
    @pytest.mark.skipif(not _cupy_available, reason="CuPy required for this test.")
    def test_thread_safe(self):
        # adopted from https://github.com/cupy/cupy/blob/master/tests/cupy_tests/cuda_tests/test_device.py
        # recall that the CUDA context is maintained per-thread, so when each thread
        # starts it is on the default device (=device 0).
        t0_setup = threading.Event()
        t1_setup = threading.Event()
        t0_first_exit = threading.Event()

        t0_exit_device = []
        t1_exit_device = []

        def t0_seq():
            with utils.device_ctx(0):
                with utils.device_ctx(1):
                    t0_setup.set()
                    t1_setup.wait()
                    t0_exit_device.append(getDevice())
                t0_exit_device.append(getDevice())
                t0_first_exit.set()
            assert getDevice() == 0

        def t1_seq():
            t0_setup.wait()
            with utils.device_ctx(1):
                with utils.device_ctx(0):
                    t1_setup.set()
                    t0_first_exit.wait()
                    t1_exit_device.append(getDevice())
                t1_exit_device.append(getDevice())
            assert getDevice() == 0

        try:
            cp.cuda.runtime.setDevice(1)
            t0 = threading.Thread(target=t0_seq)
            t1 = threading.Thread(target=t1_seq)
            t1.start()
            t0.start()
            t0.join()
            t1.join()
            assert t0_exit_device == [1, 0]
            assert t1_exit_device == [0, 1]
        finally:
            cp.cuda.runtime.setDevice(0)

    def test_one_shot(self):
        dev = utils.device_ctx(0)
        with dev:
            pass
        # CPython raises AttributeError, but we should not care here
        with pytest.raises(Exception):  # noqa: B017, SIM117
            with dev:
                pass


@given(package_name=st.sampled_from(["cupy", "torch", "numpy"]), id0=st.sampled_from(["cpu", 0]))
def test_tensor_empty_device_ctx(package_name: str, id0: int | typing.Literal["cpu"]) -> None:
    try:
        tensor_wrapper.maybe_register_package(package_name)
    except ModuleNotFoundError:
        return
    tensor_type = tensor_wrapper._TENSOR_TYPES[package_name]
    if package_name == "cupy" and isinstance(id0, str):
        return
    if package_name == "numpy" and isinstance(id0, int):
        return
    id1 = _device_count - 1
    stream_holder = (
        None if isinstance(id0, str) else utils.get_or_create_stream(device_id=id0, stream=None, op_package=package_name)
    )
    with utils.device_ctx(id1):
        _ = utils.create_empty_tensor(
            tensor_type,
            device_id=id0,
            extents=(64, 64, 64),
            dtype="float32",
            stream_holder=stream_holder,
            verify_strides=False,
        )


@given(package_name=st.sampled_from(["cupy", "torch"]))
def test_stream_ifc(package_name: str):
    # make sure the package is registered
    try:
        tensor_wrapper.maybe_register_package(package_name)
    except ModuleNotFoundError:
        return
    package = package_wrapper.PACKAGE[package_name]
    core = package_wrapper.PACKAGE["cuda"]

    # test pointers are the same for current stream
    stream = package.get_current_stream(device_id=0)
    ptr = package.to_stream_pointer(stream)
    obj = package.create_stream(stream, 0)
    core_ptr = core.to_stream_pointer(obj)
    assert core_ptr == ptr, f"cuda.core stream pointer ({core_ptr}) not equal to package stream pointer ({ptr})!"

    # test pointers are the same for new stream
    module = importlib.import_module(package_name)
    stream = module.cuda.Stream()
    ptr = package.to_stream_pointer(stream)
    obj = package.create_stream(stream, 0)
    core_ptr = core.to_stream_pointer(obj)
    assert core_ptr == ptr, f"cuda.core stream pointer ({core_ptr}) not equal to package stream pointer ({ptr})!"


@pytest.mark.skipif(sys.platform == "win32", reason="user-stream wrapper collected before alloc.free()")
@given(package_name=st.sampled_from(["cuda", "cupy", "torch"]))
def test_default_allocator_user_stream_lifetime(package_name: str):
    # make sure the package is registered
    try:
        tensor_wrapper.maybe_register_package(package_name)
    except ModuleNotFoundError:
        return

    memory_manager = _MEMORY_MANAGER["cuda"](device_id=0, logger=None)

    if package_name == "cuda":
        external_stream = get_device(0).create_stream()
    elif package_name == "cupy":
        external_stream = cp.cuda.Stream(non_blocking=True)
    elif package_name == "torch":
        external_stream = torch.cuda.Stream(device="cuda:0")
    stream_holder = utils.get_or_create_stream(device_id=0, stream=external_stream, op_package=package_name)
    alloc = memory_manager.memalloc_async(size=1024, stream=stream_holder.obj)

    external_ref = None if package_name == "cuda" else weakref.ref(external_stream)
    holder_ref = weakref.ref(stream_holder)

    # Get rid of any references to the original stream object
    del stream_holder
    del external_stream
    # simulate stream_holder being evicted from the cache
    _clear_stream_holder_caches()
    gc.collect()

    if package_name != "cuda":
        assert external_ref() is not None
    assert holder_ref() is None

    # The cuda.core memory resource remembers the allocation stream
    # to deallocate on it. Here we check if StreamHolder managed to
    # extend that dependency to the foreign stream object, such that:
    # alloc -> stream_holder.obj : cuda.core.Stream -> stream : cupy | torch Stream
    # If not, the following may end up with a dangling pointer.

    alloc.free()


def test_import_with_OO_flag(tmp_path):
    # Launch the subprocess from the neutral directory to ensure the in-tree
    # ``nvmath/`` source package does not shadow the installed one.
    proc = subprocess.run(
        [sys.executable, "-OO", "-c", "import nvmath"],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr


def test_tensor_wrapper_import_does_not_cycle(tmp_path):
    # Importing tensor_wrapper first must not hit the stream-resolution cycle.
    # On main this fails with ImportError: cannot import name maybe_register_package
    # because _impl imported it from tensor_wrapper while that module was still
    # loading. The subprocess is a fresh interpreter so eager nvmath import
    # order cannot hide it.
    # Launch from a neutral directory so the in-tree nvmath/ source (no compiled
    # bindings) does not shadow the installed package, matching CI.
    proc = subprocess.run(
        [sys.executable, "-c", "import nvmath.internal.tensor_wrapper"],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
