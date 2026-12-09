# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import warnings
from collections.abc import Sequence

import numpy as np

from cpython.ref cimport Py_INCREF
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM

from . import formatters
from .ndbuffer import NDBuffer
from .tensor_ifc import Tensor, TensorHolder
from .tensor_ifc_numpy import CudaTensor, NumpyTensor

# Package-to-holder registry, with lazy CuPy and Torch registration.
# The cdef globals enable direct dispatch for exact native types and are set
# after registration succeeds. Concurrent registrations publish the same
# classes; wrapping uses the general path when a holder is unavailable.
_TENSOR_TYPES = {"numpy": NumpyTensor, "cuda": CudaTensor}
_SUPPORTED_PACKAGES = tuple(_TENSOR_TYPES.keys())

cdef object _numpy_type = np.ndarray
cdef object _cupy_type = None
cdef object _torch_type = None
cdef object _numpy_holder = NumpyTensor
cdef object _cupy_holder = None
cdef object _torch_holder = None

def maybe_register_package(package):
    global _SUPPORTED_PACKAGES, _cupy_type, _torch_type
    global _cupy_holder, _torch_holder
    if package not in _SUPPORTED_PACKAGES:
        from .. import memory
        from . import package_wrapper

        if package == "torch":
            from .package_ifc_torch import TorchPackage
            from .tensor_ifc_torch import TorchTensor

            _TENSOR_TYPES[package] = TorchTensor
            package_wrapper.PACKAGE[package] = TorchPackage
            memory.lazy_load_torch()
        elif package == "cupy":
            from .package_ifc_cupy import CupyPackage
            from .tensor_ifc_cupy import CupyTensor, HostTensor

            _TENSOR_TYPES[package] = CupyTensor
            _TENSOR_TYPES["cupy_host"] = HostTensor
            package_wrapper.PACKAGE[package] = CupyPackage
            package_wrapper.PACKAGE["cupy_host"] = CupyPackage
            memory.lazy_load_cupy()
        else:
            message = f"""{package} not supported yet. Currently must be one of ['numpy', 'cupy', 'torch']"""
            raise ValueError(message)
        _SUPPORTED_PACKAGES = tuple(_TENSOR_TYPES.keys())

        # Publish the exact-type fast path only after registration succeeds.
        if package == "torch":
            _torch_holder = TorchTensor
            _torch_type = TorchTensor.module.Tensor
        elif package == "cupy":
            _cupy_holder = CupyTensor
            _cupy_type = CupyTensor.module.ndarray


cdef object _infer_uncached(object tensor):
    # Preserve __class__-based inference for subclasses and proxy objects.
    if issubclass(tensor.__class__, np.ndarray):
        return "numpy"
    if type(tensor) is NDBuffer:
        return "cuda" if tensor.device == "cuda" else "cupy_host"
    module = tensor.__class__.__module__
    package = module.split(".")[0]
    maybe_register_package(package)
    return package


def infer_tensor_package(tensor):
    """
    Infer the package that defines this tensor.
    """
    cdef object tensor_type = type(tensor)
    # Favor the common exact NumPy/CuPy/Torch types;
    # subclasses and proxies retain the general inference path below.
    if tensor_type is _numpy_type:
        return "numpy"
    if tensor_type is _cupy_type:
        return "cupy"
    if tensor_type is _torch_type:
        return "torch"
    return _infer_uncached(tensor)


cdef object _wrap_slow(object native_operand):
    if isinstance(native_operand, TensorHolder):
        msg = (
            "wrap_operand() is being called unnecessarily because the input is already a TensorHolder. "
            "Only public facing APIs should call wrap_operand(). "
            "Internal APIs should assume the operands are TensorHolder already."
            "Trying to wrap a TensorHolder will become an error in the future."
        )
        warnings.warn(msg, DeprecationWarning)
        return native_operand
    wrapped_operand = _TENSOR_TYPES[infer_tensor_package(native_operand)](native_operand)
    return wrapped_operand


cdef inline object _get_native_holder_type(object native_operand):
    # Return None when the operand requires the general wrapping path.
    cdef object tensor_type = type(native_operand)
    if tensor_type is _numpy_type:
        return _numpy_holder
    if tensor_type is _cupy_type:
        return _cupy_holder
    if tensor_type is _torch_type:
        return _torch_holder
    return None


def wrap_operand(native_operand: Tensor) -> TensorHolder[Tensor]:
    """
    Wrap one "native" operand so that package-agnostic API can be used.
    """
    cdef object holder = _get_native_holder_type(native_operand)
    if holder is not None:
        return holder(native_operand)
    return _wrap_slow(native_operand)


cdef object _wrapper_helper(object operand, object package):
    if isinstance(operand, TensorHolder):
        msg = (
            "wrap_operands() is being called unnecessarily because at least one input is already a TensorHolder. "
            "Only public facing APIs should call wrap_operands(). "
            "Internal APIs should assume the operands are TensorHolder already."
            "Trying to wrap a TensorHolder will become an error in the future."
        )
        warnings.warn(msg, DeprecationWarning)
        return operand
    return _TENSOR_TYPES[package](operand)


cdef void _check_valid_package(list unknown) except *:
    if unknown:
        unknown_text = formatters.array2string(unknown)
        message = (
            "The operands should be ndarray-like objects from one of "
            f"{_SUPPORTED_PACKAGES} packages.\n"
            'The unsupported operands as a sequence of "position: package" is: \n'
            f"{unknown_text}"
        )
        raise ValueError(message)


cdef void _check_valid_operand_type(list invalid_types) except *:
    if invalid_types:
        unknown = [f"{index}: {operand_type}" for index, operand_type in sorted(invalid_types)]
        unknown_text = formatters.array2string(unknown)
        message = (
            "The operands should be ndarray-like objects from one of "
            f"{_SUPPORTED_PACKAGES} packages.\n"
            'The unsupported operands as a sequence of "position: type" is: \n'
            f"{unknown_text}"
        )
        raise ValueError(message)


def wrap_operands(native_operands: Sequence[Tensor]) -> Sequence[TensorHolder[Tensor]]:
    """
    Wrap the "native" operands so that package-agnostic API can be used.
    """
    # Reuse tuple inputs; snapshot other iterables so indexed access stays stable.
    cdef tuple operands = tuple(native_operands)
    # Keep the new tuple private until every slot is filled. SET_ITEM steals
    # a reference, so each stored holder needs its own INCREF.
    cdef tuple wrapped_operands = PyTuple_New(len(operands))
    cdef list invalid_types = None
    cdef list pending = None
    cdef object operand, holder, wrapped_operand, package

    for index in range(len(wrapped_operands)):
        operand = operands[index]
        holder = _get_native_holder_type(operand)
        if holder is not None:
            # The exact native type check also establishes that this is a tensor.
            wrapped_operand = holder(operand)
            Py_INCREF(wrapped_operand)
            PyTuple_SET_ITEM(wrapped_operands, index, wrapped_operand)
            continue

        package = infer_tensor_package(operand)
        if package not in _SUPPORTED_PACKAGES:
            # A later CuPy operand can register the holder for a host NDBuffer.
            if pending is None:
                pending = []
            pending.append((index, operand, package))
            continue
        wrapped_operand = _wrapper_helper(operand, package)
        if not wrapped_operand.istensor():
            if invalid_types is None:
                invalid_types = []
            invalid_types.append((index, type(wrapped_operand.tensor)))
        Py_INCREF(wrapped_operand)
        PyTuple_SET_ITEM(wrapped_operands, index, wrapped_operand)

    if pending is not None:
        _check_valid_package([
            f"{pending_index}: {package}"
            for pending_index, operand, package in pending
            if package not in _SUPPORTED_PACKAGES
        ])
        for pending_index, operand, package in pending:
            wrapped_operand = _wrapper_helper(operand, package)
            if not wrapped_operand.istensor():
                if invalid_types is None:
                    invalid_types = []
                invalid_types.append((pending_index, type(wrapped_operand.tensor)))
            Py_INCREF(wrapped_operand)
            PyTuple_SET_ITEM(wrapped_operands, pending_index, wrapped_operand)

    if invalid_types is not None:
        _check_valid_operand_type(invalid_types)
    return wrapped_operands
