# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Internal helpers for the CuTe DSL integration of the device APIs.

CuTe DSL traces Python code, so calling a method of a device API object inside
a ``@cute.kernel`` runs the Python method itself. CuTe DSL has no extension
registry comparable to Numba's ``overload_method``, so :func:`overload_method`
provides one: it installs a dispatcher on the class that runs the registered
implementation while tracing device code and the original method otherwise.
"""

__all__ = [
    "overload_method",
    "check_storage",
    "generic_llvm_ptr",
    "null_llvm_ptr",
    "ltoir_link_source",
    "add_link_library",
]

import functools
import hashlib
import os
import tempfile
from collections.abc import Callable

import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm

_OVERLOADS: set[tuple[type, str]] = set()


def _is_tracing() -> bool:
    # CuTe DSL has no public "am I tracing" query; an active insertion point in
    # CuTe's MLIR bindings is the closest available signal.
    try:
        ir.InsertionPoint.current  # noqa: B018
    except ValueError:
        return False
    return True


def _enclosing_gpu_module() -> ir.Operation | None:
    """Return the ``gpu.module`` enclosing the current insertion point, if any."""
    op = ir.InsertionPoint.current.block.owner
    while op is not None and op.name != "gpu.module":
        op = op.parent
    return op


def _is_device_context() -> bool:
    """Whether the current insertion point is inside device code (a ``gpu.module``)."""
    return _enclosing_gpu_module() is not None


def overload_method(cls: type, name: str) -> Callable[[Callable], Callable]:
    """
    Register the implementation of ``cls.<name>`` used inside ``@cute.kernel``.

    The decorated function receives the same arguments as the method and emits
    IR for it. Outside CuTe DSL tracing the original method is called unchanged,
    so other frontends (e.g. Numba, which resolves methods through its own
    typing registry) are not affected. Calling the method from ``@cute.jit``
    host code raises a ``RuntimeError``.

    Example::

        @overload_method(FFT, "execute")
        def _fft_execute(fft, thread_data, smem=None): ...
    """
    key = (cls, name)

    def decorator(impl: Callable) -> Callable:
        if key in _OVERLOADS:
            raise RuntimeError(f"A CuTe DSL implementation of {cls.__name__}.{name} is already registered.")
        original = getattr(cls, name)

        @functools.wraps(original)
        def dispatcher(self, *args, **kwargs):
            if not _is_tracing():
                return original(self, *args, **kwargs)
            if not _is_device_context():
                raise RuntimeError(
                    f"{cls.__name__}.{name} must be called from a @cute.kernel function, not from host (@cute.jit) code."
                )
            return impl(self, *args, **kwargs)

        _OVERLOADS.add(key)
        setattr(cls, name, dispatcher)
        return impl

    return decorator


def check_storage(name: str, tensor: cute.Tensor, min_elements: int) -> None:
    """
    Check that ``tensor`` is contiguous and holds at least ``min_elements`` elements.

    Device functions receive only the data pointer, so they rely on both. Layouts that
    are not static (e.g. dynamic global memory tensors) cannot be checked while tracing
    and are accepted as they are.

    Raises:
        ValueError: If the layout is static and not contiguous or too small.
    """
    layout = tensor.layout
    if not cute.is_static(layout):
        return
    if cute.size(layout) > 1 and cute.coalesce(layout).stride != 1:
        raise ValueError(f"{name} must have a contiguous layout; got {layout}")
    if cute.size(layout) < min_elements:
        raise ValueError(f"{name} must hold at least {min_elements} elements; got layout {layout}")


def generic_llvm_ptr(value: cute.Tensor | cute.Pointer) -> ir.Value:
    """
    Return the data pointer of a tensor (or a pointer itself) as a generic
    ``!llvm.ptr``, ready to be passed to a C-ABI function declared with ``cute.ffi``.

    This works around a ``cute.ffi`` bug (CuTe DSL 4.9): its implicit
    ``!cute.ptr`` -> ``!llvm.ptr`` conversion rebuilds the pointer with
    ``inttoptr`` in the CuTe address space. CuTe lowers register memory
    pointers to *generic* LLVM pointers, so for ``rmem`` tensors this yields an
    ``addrspace(5)`` pointer holding a generic address, and the callee reads and
    writes the wrong memory (wrong results or ``cudaErrorIllegalAddress``).

    TODO: once ``cute.ffi`` converts ``rmem`` pointers correctly, drop this
    helper and pass ``tensor.iterator`` to ``cute.ffi`` functions directly.
    """
    iterator = value if isinstance(value, cute.Pointer) else value.iterator
    if not isinstance(iterator, cute.Pointer):
        raise TypeError(f"Expected a tensor backed by memory; got a tensor with iterator {iterator!r}")
    ptr = iterator.to_llvm_ptr()
    if llvm.PointerType(ptr.type).address_space != 0:
        ptr = llvm.addrspacecast(llvm.PointerType.get(), ptr)
    return ptr


def null_llvm_ptr() -> ir.Value:
    """Return a generic null ``!llvm.ptr`` for optional ``cute.ffi`` pointer arguments."""
    return llvm.mlir_zero(llvm.PointerType.get())


@functools.cache
def _link_dir() -> tempfile.TemporaryDirectory:
    # Created on first use. Link files must outlive tracing: the CuTe DSL compiler
    # reads them when the kernel is compiled. The directory is removed at interpreter exit.
    return tempfile.TemporaryDirectory(prefix="nvmath_device_cutedsl_")


@functools.cache
def _link_file_path(name: str, data: bytes, extension: str) -> str:
    digest = hashlib.sha256(data).hexdigest()[:16]
    path = os.path.join(_link_dir().name, f"{name}_{digest}.{extension}")
    with open(path, "wb") as f:
        f.write(data)
    return path


def ltoir_link_source(symbol: str, data: bytes) -> cute.BitCode:
    """
    Return a ``cute.ffi`` link source for LTO-IR ``data`` defining ``symbol``.

    ``cute.BitCode`` only accepts file paths, so the LTO-IR is written to a
    content-addressed temporary file. Despite its name, ``cute.BitCode`` links
    LTO-IR through nvJitLink.
    """
    return cute.BitCode(_link_file_path(symbol, data, "ltoir"))


def add_link_library(name: str, data: bytes, extension: str) -> None:
    """
    Link ``data`` (e.g. a fatbin) into the device code currently being traced.

    ``cute.ffi`` accepts a single link source per function, so libraries that a
    device function needs in addition to its own LTO-IR are added here. Like
    ``cute.ffi``, this records the content-addressed file in the
    ``link-libraries`` attribute of the enclosing ``gpu.module``; the attribute
    is de-duplicated, so a library added several times is linked once. Must be
    called from device code (a ``@cute.kernel`` function).
    """
    op = _enclosing_gpu_module()
    if op is None:
        raise RuntimeError("add_link_library must be called from a @cute.kernel function.")
    libraries = set()
    if "link-libraries" in op.attributes:
        libraries = {x.value for x in op.attributes["link-libraries"]}
    libraries.add(_link_file_path(name, data, extension))
    op.attributes["link-libraries"] = ir.ArrayAttr.get([ir.StringAttr.get(x) for x in sorted(libraries)])
