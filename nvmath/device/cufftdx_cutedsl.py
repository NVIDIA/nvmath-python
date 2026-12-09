# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
CuTe DSL support for :class:`nvmath.device.FFT`.

Importing this module makes ``fft.execute(...)`` callable inside ``@cute.kernel``
functions, mirroring the Numba integration. The cuFFTDx device function is generated
as LTO-IR by libmathdx, declared as a C-ABI external symbol through ``cute.ffi`` and
linked by the CuTe DSL compiler (nvJitLink) when the kernel is compiled.
"""

import cutlass
import cutlass.cute as cute
import numpy as np
from cutlass._mlir.dialects import llvm

from nvmath.device.common_cuda import get_default_code_type
from nvmath.device.common_cutedsl import check_storage, generic_llvm_ptr, ltoir_link_source, overload_method
from nvmath.device.cufftdx import FFT, compile_fft_execute
from nvmath.device.cufftdx_backend import select_execute_api
from nvmath.device.types import Vector

_PRECISION_TO_CUTE = {
    np.float16: cutlass.Float16,
    np.float32: cutlass.Float32,
    np.float64: cutlass.Float64,
}


def _check_tensor(name: str, tensor: cute.Tensor, fft: FFT) -> None:
    if not isinstance(tensor, cute.Tensor):
        raise TypeError(f"{name} must be a cute.Tensor; got {type(tensor).__name__}")
    expected = _PRECISION_TO_CUTE[fft.precision]
    if tensor.element_type is not expected:
        raise TypeError(
            f"{name} element type must be {expected.__name__} (interleaved complex values for "
            f"precision {fft.precision.__name__}); got {tensor.element_type.__name__}"
        )


def _check_smem(name: str, tensor: cute.Tensor) -> None:
    if tensor.memspace != cutlass.AddressSpace.smem:
        raise ValueError(f"{name} must be a shared memory tensor; got memory space {tensor.memspace}")


def _value_elements(fft: FFT) -> int:
    """Number of real scalars in one ``fft.value_type`` value."""
    value_type = fft.value_type
    return value_type.size if isinstance(value_type, Vector) else 2


def _workspace_elements(fft: FFT) -> int:
    """Number of real scalars in the shared memory required by ``Block`` execution."""
    smem_size = fft.shared_memory_size
    assert smem_size is not None, "Block execution always has a shared memory size"
    return smem_size // np.dtype(fft.precision).itemsize


@overload_method(FFT, "execute")
def execute(fft: FFT, thread_data: cute.Tensor, smem: cute.Tensor | None = None) -> None:
    """
    Execute the FFT inside a ``@cute.kernel``.

    Supported forms:

    - ``fft.execute(thread_data)``: ``Thread`` execution with the data in registers, or
      ``Block`` execution with the data in shared memory (``thread_data`` must then be a
      shared memory tensor).
    - ``fft.execute(thread_data, smem)``: ``Block`` execution with the data in registers
      and ``smem`` as the shared memory workspace.

    CuTe DSL has no complex element type, so tensors hold interleaved ``(real, imag)``
    values using the real scalar type matching ``fft.precision`` (e.g.
    ``cutlass.Float32`` for ``numpy.float32``).

    Args:
        fft (FFT): The FFT to execute.
        thread_data (cute.Tensor): The FFT data, in registers or (for ``Block``
            execution without ``smem``) in shared memory.
        smem (cute.Tensor): The shared memory workspace for ``Block`` execution with the
            data in registers, optional.

    Raises:
        TypeError: If a tensor's element type does not match ``fft.precision``.
        ValueError: If ``smem`` is passed for ``Thread`` execution, a tensor that must
            be in shared memory is not, or a tensor with a static layout is not contiguous
            or is too small for the FFT.
    """
    _check_tensor("thread_data", thread_data, fft)
    if smem is not None:
        if fft.execution != "Block":
            raise ValueError(f"smem may be passed only for 'Block' execution; got execution = {fft.execution}")
        _check_tensor("smem", smem, fft)
        _check_smem("smem", smem)
        check_storage("smem", smem, _workspace_elements(fft))
    if fft.execution == "Block" and smem is None:
        _check_smem("thread_data (Block execution without smem operates on shared memory)", thread_data)
        check_storage("thread_data", thread_data, _workspace_elements(fft))
    else:
        check_storage("thread_data", thread_data, fft.storage_size * _value_elements(fft))

    execute_api = select_execute_api(fft.execution, has_workspace=smem is not None)
    code, symbol = compile_fft_execute(fft, code_type=get_default_code_type(), execute_api=execute_api)

    args = [generic_llvm_ptr(t) for t in (thread_data, smem) if t is not None]
    device_func = cute.ffi(
        name=symbol,
        params_types=[llvm.PointerType.get()] * len(args),
        source=ltoir_link_source(symbol, code.data),
    )
    device_func(*args)
