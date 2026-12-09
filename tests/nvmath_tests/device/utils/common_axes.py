# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from enum import StrEnum

import pytest


class Compiler(StrEnum):
    numba_cuda = "numba-cuda"
    numba_cuda_mlir = "numba-cuda-mlir"

    @property
    def is_available(self) -> bool:
        if self == Compiler.numba_cuda:
            # Probe numba-cuda itself: plain numba ships a ``numba.cuda`` stub, and the
            # probe would raise ModuleNotFoundError if numba is not installed at all.
            return importlib.util.find_spec("numba_cuda") is not None
        if self == Compiler.numba_cuda_mlir:
            return importlib.util.find_spec("numba_cuda_mlir") is not None
        return False

    @classmethod
    def available(cls) -> list["Compiler"]:
        return [c for c in cls if c.is_available]

    @property
    def runtime(self):
        if self == Compiler.numba_cuda:
            from numba import cuda

            return cuda
        if self == Compiler.numba_cuda_mlir:
            from numba_cuda_mlir import cuda

            return cuda
        raise ValueError(f"Unknown compiler: {self}")

    @property
    def typing_error(self) -> type[Exception]:
        if self == Compiler.numba_cuda:
            from numba.core.errors import TypingError

            return TypingError
        if self == Compiler.numba_cuda_mlir:
            from numba_cuda_mlir.errors import TypingError

            return TypingError
        raise ValueError(f"Unknown compiler: {self}")

    @property
    def pipeline_extensions(self) -> list:
        if self == Compiler.numba_cuda:
            from nvmath.device.cublasdx_numba import pipeline_extensions

            return pipeline_extensions
        if self == Compiler.numba_cuda_mlir:
            from nvmath.device.cublasdx_numba_cuda_mlir import pipeline_extensions

            return pipeline_extensions
        raise ValueError(f"Unknown compiler: {self}")


def skip_if_compiler_unavailable(compiler: Compiler) -> None:
    if not compiler.is_available:
        pytest.skip(f"{compiler.name} compiler not available")


def compiler_param(compiler: Compiler, xfail_reason: str | None = None):
    marks: tuple = ()
    if not compiler.is_available:
        marks = (pytest.mark.skip(reason=f"{compiler.name} compiler not available"),)
    elif xfail_reason is not None:
        marks = (pytest.mark.xfail(reason=xfail_reason, strict=False),)
    return pytest.param(compiler, id=compiler.name, marks=marks)


def all_compiler_params(xfail_reasons: dict[Compiler, str] | None = None) -> list:
    xfail_reasons = xfail_reasons or {}
    return [compiler_param(c, xfail_reason=xfail_reasons.get(c)) for c in Compiler]
