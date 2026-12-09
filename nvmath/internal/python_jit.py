# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["PythonJit", "get_python_jit"]

import functools
import importlib
import importlib.util
from enum import StrEnum

from cuda.core import Device


def _is_importable(name: str) -> bool:
    try:
        importlib.import_module(name)
    except Exception:
        return False

    return True


class PythonJit(StrEnum):
    # Member order is the default preference: the first available compiler is used.
    numba_cuda = "numba-cuda"
    numba_cuda_mlir = "numba-cuda-mlir"

    @property
    def is_available(self) -> bool:
        if self == PythonJit.numba_cuda_mlir:
            return _is_importable("numba_cuda_mlir.cuda")

        if self == PythonJit.numba_cuda:
            return importlib.util.find_spec("numba_cuda") is not None

        raise NotImplementedError(f"Unknown Python JIT: {self}")

    @property
    def runtime(self):
        if self == PythonJit.numba_cuda_mlir:
            from numba_cuda_mlir import cuda

            return cuda

        if self == PythonJit.numba_cuda:
            from numba import cuda

            return cuda

        raise NotImplementedError(f"Unknown Python JIT: {self}")

    @property
    def signature(self):
        if self == PythonJit.numba_cuda_mlir:
            from numba_cuda_mlir.typing import signature

            return signature

        if self == PythonJit.numba_cuda:
            from numba.core.typing import signature

            return signature

        raise NotImplementedError(f"Unknown Python JIT: {self}")

    def compile(
        self,
        function,
        function_name: str,
        signature,
        *,
        representation: str = "ltoir",
        compute_capability: str | None = None,
    ):
        if compute_capability is None:
            cc = Device().compute_capability
            cc = (cc.major, cc.minor)
        elif isinstance(compute_capability, str):
            cc_number = int(compute_capability)
            cc = (cc_number // 10, cc_number % 10)
        else:
            raise ValueError(
                f"The compute capability must be specified as a string ('80', '89', ...). "
                f"The provided value {compute_capability} is invalid."
            )

        return self.runtime.compile(
            function,
            signature,
            debug=None,
            lineinfo=False,
            device=True,
            fastmath=False,
            cc=cc,
            opt=True,
            abi="c",
            abi_info={"abi_name": function_name},
            output=representation,
            forceinline=False,
            launch_bounds=None,
        )[0]


@functools.cache
def get_python_jit(compiler: str | None = None) -> PythonJit:
    if compiler is None:
        for jit in PythonJit:
            if jit.is_available:
                return jit

        raise RuntimeError("Compiling Python functions requires numba-cuda or numba-cuda-mlir.")

    try:
        jit = PythonJit(compiler)
    except ValueError:
        raise ValueError(
            f"The compiler '{compiler}' is not supported. It must be one of {[str(jit) for jit in PythonJit]} or None."
        ) from None

    if not jit.is_available:
        raise RuntimeError(f"The compiler '{jit}' was requested but is not available.")

    return jit
