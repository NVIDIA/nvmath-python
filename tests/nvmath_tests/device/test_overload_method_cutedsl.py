# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from .helpers_cutedsl import skip_if_cutedsl_unsupported

skip_if_cutedsl_unsupported()

import cupy as cp  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass.cute.runtime import from_dlpack  # noqa: E402

from nvmath.device.common_cutedsl import overload_method  # noqa: E402


def _make_class():
    """A fresh device API stand-in, so each test registers its own overload."""

    class Op:
        def __init__(self, value):
            self.value = value

        def apply(self, tensor):
            """Fill ``tensor`` with ``value``."""
            raise RuntimeError("apply should not be called directly outside of a jitted kernel.")

    return Op


def test_original_method_outside_kernel():
    Op = _make_class()

    @overload_method(Op, "apply")
    def _apply(op, tensor):
        tensor[0] = cutlass.Float32(op.value)

    with pytest.raises(RuntimeError, match="should not be called directly"):
        Op(1.0).apply(None)


def test_dispatcher_keeps_metadata():
    Op = _make_class()
    original = Op.apply

    @overload_method(Op, "apply")
    def _apply(op, tensor):
        pass

    assert Op.apply is not original
    assert Op.apply.__doc__ == original.__doc__
    assert Op.apply.__wrapped__ is original


def test_duplicate_registration():
    Op = _make_class()

    @overload_method(Op, "apply")
    def _apply(op, tensor):
        pass

    with pytest.raises(RuntimeError, match="already registered"):

        @overload_method(Op, "apply")
        def _apply_again(op, tensor):
            pass


def test_dispatch_in_kernel():
    Op = _make_class()

    @overload_method(Op, "apply")
    def _apply(op, tensor):
        for i in cutlass.range_constexpr(4):
            tensor[i] = cutlass.Float32(op.value)

    op = Op(42.0)

    @cute.kernel
    def kernel(out: cute.Tensor):
        op.apply(out)

    @cute.jit
    def host(out: cute.Tensor):
        kernel(out).launch(grid=(1, 1, 1), block=(1, 1, 1))

    out = cp.zeros(4, dtype=np.float32)
    host(from_dlpack(out))
    cp.cuda.Device().synchronize()
    assert cp.asnumpy(out).tolist() == [42.0] * 4


def test_host_code_raises():
    Op = _make_class()

    @overload_method(Op, "apply")
    def _apply(op, tensor):
        pass

    op = Op(1.0)

    @cute.jit
    def host():
        op.apply(None)

    with pytest.raises(RuntimeError, match="must be called from a @cute.kernel"):
        cute.compile(host)
