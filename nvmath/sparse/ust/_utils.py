# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This module has internal utilities used in implementing the UST and related APIs.
"""

__all__ = []

import sys
import threading
from contextlib import nullcontext

import numpy as np

from nvmath.internal import utils
from nvmath.internal.ndbuffer import NDBuffer
from nvmath.internal.package_ifc import StreamHolder
from nvmath.internal.tensor_ifc import TensorHolder
from nvmath.internal.tensor_wrapper import wrap_operand

from .tensor_format import LevelFormat

###################
# Utility Classes #
###################


class Cache(dict):
    """
    Cache for sharing kernels and matmuls.
    """

    def free(self):
        """
        Free all cached objects (accounting for dict, tuple, and freeable objects).
        """

        def free_all(entry):
            if isinstance(entry, dict):
                entry = tuple(entry.values())
            if isinstance(entry, tuple):
                for obj in entry:
                    free_all(obj)
            elif hasattr(entry, "free"):
                entry.free()

        free_all(self)
        self.clear()

    def __del__(self):
        if not sys.is_finalizing():  # no interpreter shutdown
            self.free()

    def __enter__(self):
        return self

    def __exit__(self, *args, **kwargs):
        self.free()


class ThreadLocalCache(threading.local):
    """
    A separate Cache for each thread, for entries that cannot be shared between threads.
    """

    def __init__(self):  # called once per thread
        self.cache = Cache()


class LevelMap(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    # TODO: for "subarray" like pos() and crd(), need to allocate one chunk and offset.
    # Also need to keep track of the offsets, or recompute? Add pos.base, crd.base?
    def to(self, device_id, stream_holder):
        """
        Transfer all tensors in the level map to a specified device.

        Args:
            device_id: Target device identifier (e.g., 'cpu', 0, 1, etc.)
            stream_holder: Stream context for device operations

        Returns:
            A new LevelMap with all tensors transferred to the target device
        """
        level_map = LevelMap(self)
        for k in level_map:
            level_map[k] = self[k].to(device_id, stream_holder)
        return level_map

    def empty_like(self, stream_holder):
        """
        Create a new LevelMap with empty tensors matching the shape and dtype of this map.

        Args:
            stream_holder: Stream context for tensor creation

        Returns:
            A new LevelMap with empty tensors having the same shape, dtype, and device
            as the tensors in this map
        """
        level_map = LevelMap(self)
        for k in level_map:
            level_map[k] = utils.create_empty_tensor(
                self[k].__class__, self[k].shape, self[k].dtype, self[k].device_id, stream_holder, verify_strides=False
            )
        return level_map

    def copy_(self, src, stream_holder):
        """
        Copy data from another LevelMap into this one.

        Args:
            src: Source LevelMap to copy from
            stream_holder: Stream context for copy operations
        """
        for k in self:
            self[k].copy_(src[k], stream_holder)


###################
# Level Utilities #
###################


def level_uses_pos(fmt):
    """Whether a level format requires a pos array."""
    f = fmt[0] if isinstance(fmt, tuple) else fmt
    if f == LevelFormat.RANGE:
        return not fmt[1]  # unpadded RANGE stores a base offset for each (trimmed) diagonal
    return f in (
        LevelFormat.COMPRESSED,
        LevelFormat.DELTA,
        LevelFormat.CONST_OFFSET,
        LevelFormat.VAR_OFFSET,
    )


def level_uses_crd(fmt):
    """Whether a level format requires a crd array."""
    f = fmt[0] if isinstance(fmt, tuple) else fmt
    return f in (
        LevelFormat.COMPRESSED,
        LevelFormat.SINGLETON,
        LevelFormat.DELTA,
        LevelFormat.STRUCTURED,
        LevelFormat.VAR_OFFSET,
    )


##################
# Type Utilities #
##################

_CTPS = {
    "complex64": "cuda::std::complex<float>",
    "complex128": "cuda::std::complex<double>",
    "float8_e4m3fn": "__nv_fp8_e4m3",
    "float8_e5m2": "__nv_fp8_e5m2",
    "bfloat16": "__nv_bfloat16",
    "float16": "__half",
    "float32": "float",
    "float64": "double",
    "int64": "long long",
    "int32": "int",
    "int16": "int",
    "int8": "int",
}

_BITS = {
    "bfloat16": 16,
    "float16": 16,
    "float32": 32,
    "float64": 64,
    "int64": 64,
    "int32": 32,
    "int16": 16,
    "int8": 8,
}

_NP_ENVELOPE = {
    "complex32": np.complex64,
    "complex64": np.complex64,
    "complex128": np.complex128,
    "float8_e4m3fn": np.float16,
    "float8_e5m2": np.float16,
    "bfloat16": np.float32,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "int64": np.int64,
    "int32": np.int32,
    "int16": np.int16,
    "int8": np.int8,
}


def type_str(tp):
    """
    Get the C++ type string representation for a given data type.

    Args:
        tp: Data type string (e.g., 'float32', 'complex64', 'bfloat16')

    Returns:
        The corresponding C++ type string (e.g., 'float', 'cuda::std::complex<float>')
    """
    return _CTPS[tp]


def type_bits(tp):
    """
    Get the number of bits for a given data type.

    Args:
        tp: Data type string (e.g., 'float32', 'int64', 'bfloat16')

    Returns:
        The number of bits used by the data type (e.g., 32, 64, 16)
    """
    return _BITS[tp]


def np_enveloping_type(tp):
    """
    Get the NumPy type that can hold values of the given data type.

    For certain types like bfloat16 or float8, this returns a larger NumPy type
    that can represent the same range of values.

    Args:
        tp: Data type string (e.g., 'bfloat16', 'float8_e4m3fn', 'float32')

    Returns:
        The NumPy dtype that envelops the given type (e.g., np.float32 for 'bfloat16')
    """
    return _NP_ENVELOPE[tp]


##################
# Data Utilities #
##################


def resolve_stream(stream, tensor, target_device_id=None):
    """
    Get a default package stream (based on the dense tensor package)
    or wrap user-provided stream.

    Similar logic is implemented inside statefull instances for matmul,
    ffts etc, but ust.Tensor is a standalone public API, so we need
    to implement the logic separately.
    For internal usages from stateful objects, we don't interfere
    and just use the provided StreamHolder.
    """
    # For internal use, we accept StreamHolder so that UST `to` has a
    # consistent interface with `TensorHolder.to`.
    if isinstance(stream, StreamHolder):
        return stream
    device_id = tensor.device_id
    if device_id == "cpu":
        if target_device_id is None or target_device_id == "cpu":
            return None
        device_id = target_device_id
    package = tensor._dense_tensorholder_type.device_tensor_class.name
    return utils.get_or_create_stream(device_id, stream, package)


def stream_context(stream_holder):
    """
    Get the stream context for the given stream holder.

    Args:
        stream_holder: StreamHolder object or None

    Returns:
        The stream context from the holder, or a null context if holder is None
    """
    if stream_holder is None:
        return nullcontext()
    return stream_holder.ctx


def as_external_tensor(tensor, stream_holder):
    """
    Return unchanged external package tensor (numpy, torch, etc.)
    or convert a NDBuffer to a host tensor if necessary.
    Ensures the tensor can be subsequently used with
    ufuncs, reductions, etc. (which are not available with NDBuffer).
    """
    if type(tensor) is not NDBuffer:
        return tensor
    if tensor.device_id == "cpu":
        return tensor.as_numpy()
    tensor_host = NDBuffer.empty_like(tensor, device_id="cpu")
    tensor_host.copy_(tensor, stream=stream_holder)
    return tensor_host.as_numpy()


# Types for which NumPy has no (native) representation.
_NOT_IN_NUMPY = ("bfloat16", "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")


def _wrap_tensor_perhaps(data):
    """Wrap a package tensor in its TensorHolder (holders are passed through)."""
    return data if isinstance(data, TensorHolder) else wrap_operand(data)


def _create_stream_holder_perhaps(wrapped, stream_holder):
    """The given stream holder, or the package's current stream for device data."""
    if wrapped.device_id == "cpu" or stream_holder is not None:
        return stream_holder
    return utils.get_or_create_stream(wrapped.device_id, None, wrapped.name)


def get_data_on_host(data, stream_holder=None):
    """
    Transfer a tensor to a NumPy array on the host (package-agnostic, through our
    internal tensor abstraction).

    For data that already resides on the host, the returned array is a view of it.

    Args:
        data: tensor from any supported package, or a TensorHolder
        stream_holder: stream for the device-to-host copy (defaults to the current
            stream of the tensor's package)

    Returns:
        NumPy array containing the data on the host
    """
    wrapped = _wrap_tensor_perhaps(data)
    if wrapped.dtype in _NOT_IN_NUMPY:
        raise NotImplementedError(f"cannot represent {wrapped.dtype} in NumPy")

    stream_holder = _create_stream_holder_perhaps(wrapped, stream_holder)
    host = wrapped.to("cpu", stream_holder)  # d2h copies are blocking.

    tensor = host.tensor
    if isinstance(tensor, NDBuffer):  # CuPy <> NumPy asymmetry.
        tensor = tensor.as_numpy()
    return np.asarray(tensor)


def put_data_back(data, data_np, stream_holder=None):
    """
    Transfer processed NumPy data back into a tensor (package-agnostic, through our
    internal tensor abstraction) and invalidate (set to -1) any remaining elements
    beyond the data size.

    Args:
        data: tensor from any supported package (dense and contiguous), or a TensorHolder
        data_np: NumPy array containing processed data to write back
        stream_holder: stream for the host-to-device copy (defaults to the current
            stream of the tensor's package)
    """
    wrapped = _wrap_tensor_perhaps(data)
    n = data_np.size
    size = wrapped.size
    assert n <= size, f"Internal error: {n} elements do not fit in a tensor of size {size}"
    if size == 0:  # binary formats
        return
    if wrapped.dtype in _NOT_IN_NUMPY:
        raise NotImplementedError(f"cannot represent {wrapped.dtype} in NumPy")
    assert wrapped.shape == (size,) or len(wrapped.shape) == 1, "Internal error: expected a 1-D tensor"
    assert wrapped.strides[0] == 1, "Internal error: expected a contiguous tensor"

    # The data fills the tensor, or must be staged with the extra invalidated (-1).
    dtype = np.dtype(wrapped.dtype)
    assert data_np.dtype == dtype, f"Internal error: data type {data_np.dtype} does not match the tensor data type {dtype}"
    if n == size:
        staged = data_np
    else:
        staged = np.full(size, -1, dtype=dtype)
        staged[:n] = data_np

    if wrapped.name == "torch":
        import torch

        staged = torch.from_numpy(staged)
    wrapped.copy_(wrap_operand(staged), _create_stream_holder_perhaps(wrapped, stream_holder))


def compress_metadata(data, *, data_bits=32, encoded_bits=4, stream_holder=None):
    """
    Constructs the compact metadata. Optimized for speed on host.

    Args:
        data: array with data
        data_bits: number of bits per data element
        encoded_bits: number of bits per encoded data element
        stream_holder: stream for host/device transfers (default: current package stream)

    Returns:
        length of compressed data (in bytes)
    """
    assert 0 < encoded_bits < data_bits and data_bits % encoded_bits == 0

    num_data = len(data)
    num_encoded = data_bits // encoded_bits
    num_output = (num_data + num_encoded - 1) // num_encoded
    num_padded = num_output * num_encoded

    data_np = get_data_on_host(data, stream_holder)
    data_padded = np.zeros(num_padded, dtype=data_np.dtype)
    data_padded[:num_data] = data_np

    mask = np.uint64((1 << encoded_bits) - 1)
    shifts = np.arange(num_encoded, dtype=np.uint64) * encoded_bits
    data_grouped = data_padded.reshape(num_output, num_encoded)
    data_masked = data_grouped.astype(np.uint64) & mask
    data_shifted = data_masked << shifts
    data_out = np.bitwise_or.reduce(data_shifted, axis=1)
    metadata = data_out.astype(data_np.dtype)

    put_data_back(data, metadata, stream_holder)

    return (num_padded * encoded_bits) // 8


def uncompress_metadata(data, *, data_bits=32, encoded_bits=4, stream_holder=None):
    """
    Reconstructs the original data from compact metadata. Inverse of compress_metadata.

    Args:
        data: array with compressed data (sufficient length for uncompressed output)
        data_bits: number of bits per data element
        encoded_bits: number of bits per encoded data element

    Returns:
    """
    assert 0 < encoded_bits < data_bits and data_bits % encoded_bits == 0

    num_data = len(data)
    num_encoded = data_bits // encoded_bits
    num_compressed = (num_data + num_encoded - 1) // num_encoded

    data_np = get_data_on_host(data, stream_holder)
    packed = data_np[:num_compressed].astype(np.uint64)

    mask = np.uint64((1 << encoded_bits) - 1)
    shifts = np.arange(num_encoded, dtype=np.uint64) * encoded_bits
    data_out = ((packed[:, np.newaxis] >> shifts) & mask).reshape(-1)[:num_data]
    data_np_out = data_out.astype(data_np.dtype)

    put_data_back(data, data_np_out, stream_holder)


def print_metadata(data, *, data_bits=32, encoded_bits=4, use_hex=True):
    """
    Prints the compact metadata. For debugging only, not performance critical.

    data: array with data
    data_bits: number of bits per data element
    encoded_bits: number of bits per encoded data element
    use_hex: True for hexadecimal output, False for decimal output (default: True)
    """
    assert 0 < encoded_bits <= data_bits and data_bits % encoded_bits == 0

    num_encoded = data_bits // encoded_bits
    mask = (1 << encoded_bits) - 1
    width = encoded_bits // 4 if use_hex else len(str(mask))

    count = 0
    print(f"[{count:4}] =>", end="")
    for d in data:
        for i in range(num_encoded):
            shift = i * encoded_bits
            value = (d >> shift) & mask
            print(f" 0x{value:0{width}x}" if use_hex else f" {value:{width}d}", end="")
            count += 1
            if count % 16 == 0:
                print(f" <=\n[{count:4}] =>", end="")
    print(f" <= {encoded_bits}:{data_bits}")
