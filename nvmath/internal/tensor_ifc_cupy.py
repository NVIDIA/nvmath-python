# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Interface to seamlessly use Cupy ndarray objects.
"""

__all__ = ["CupyTensor", "HostTensor"]

from collections.abc import Sequence

import cupy
import numpy as np
from cuda.core import Buffer

from nvmath._internal._strides_helpers import to_byte_strides, to_element_strides

from . import utils
from ._layout import StridedLayout
from .ndbuffer import NDBuffer
from .package_ifc import StreamHolder
from .tensor_ifc import TensorHolder, _check_dense, _numpy_dtype_name
from .tensor_ifc_ndbuffer import NDBufferTensor


class HostTensor(NDBufferTensor):
    """
    Wraps ndbuffer with data residing on the host.
    It serves as a host counterpart for CupyTensor.
    """

    __slots__ = ()

    name = "cupy_host"
    host_tensor_class: type["HostTensor"]  # set at the end of the file
    device_tensor_class: type["CupyTensor"]  # set at the end of the file

    @classmethod
    def create_host_from(cls, tensor: TensorHolder, stream_holder: StreamHolder):
        src_nd = tensor.asndbuffer()
        # empty_like (and not empty_numpy_like) is used as we don't need
        # full-fledged numpy array (with proper layout)
        dst_nd = NDBuffer.empty_like(src_nd, device_id="cpu")
        dst_nd.copy_(src_nd, stream=stream_holder)
        return cls(dst_nd)

    def to(self, device_id, stream_holder):
        if device_id == "cpu":
            return self
        elif isinstance(device_id, int):
            return self.device_tensor_class.create_from_host(self, device_id, stream_holder)
        else:
            raise ValueError(f"The device must be specified as an integer or 'cpu', not '{device_id}'.")


class _CupyAllocatorAdapter:
    def allocate(self, size, stream):
        # we accept the stream, because the ndbuffer.empty_like
        # passes it to the allocator, but we don't use it:
        # cupy.cuda.alloc does not accept the stream, we make sure to set
        # the correct current stream when calling ndbuffer.empty_like
        alloc = cupy.cuda.alloc(size)
        return Buffer.from_handle(alloc.ptr, size, owner=alloc)


_cupy_allocator = _CupyAllocatorAdapter()


def _get_empty_layout(shape: tuple[int, ...], itemsize: int, strides: tuple[int, ...] | None = None):
    # Valid element strides; skip StridedLayout construction for common C/F layouts.
    ndim = len(shape)
    if strides is None or ndim == 0:
        return None, 0, "C"
    if ndim == 1 and strides[0] == 1:
        return None, 0, "C"
    if ndim == 2:
        if strides[0] == 1 and strides[1] == shape[0]:
            return None, 0, "F"
        if strides[0] == shape[1] and strides[1] == 1:
            return None, 0, "C"
    layout = StridedLayout(shape, strides, itemsize)
    # None is a sentinel for no specific order; explicit strides define the layout.
    return layout.strides_in_bytes, layout.memory_range_size_in_bytes, None


class CupyTensor(TensorHolder[cupy.ndarray]):
    """
    TensorHolder for cupy ndarrays.
    """

    __slots__ = ()

    name = "cupy"
    module = cupy
    name_to_dtype = TensorHolder.create_name_dtype_map(
        conversion_function=lambda name: np.dtype(name), exception_type=TypeError
    )
    host_tensor_class: type["HostTensor"]  # set at the end of the file
    device_tensor_class: type["CupyTensor"]  # set at the end of the file

    @property
    def data_ptr(self):
        return self.tensor.data.ptr

    @property
    def device(self):
        return "cuda"

    @property
    def device_id(self):
        return self.tensor.device.id

    @property
    def dtype(self):
        """Name of the data type"""
        return _numpy_dtype_name(self.tensor.dtype)

    @property
    def itemsize(self):
        return self.tensor.itemsize

    @property
    def shape(self):
        return tuple(self.tensor.shape)

    @property
    def size(self):
        return self.tensor.size

    @property
    def strides(self):
        return to_element_strides(self.tensor.strides, self.tensor.itemsize)

    @classmethod
    def empty(
        cls, shape, device_id="cpu", *, dtype="float32", strides=None, stream_holder: StreamHolder | None = None, **context
    ):
        """
        Create an empty tensor of the specified shape and data type.

        Note, that the strides, if specified, MUST correspond to a dense (possibly permuted)
        tensor, otherwise the created tensor may be corrupted.
        """
        assert isinstance(device_id, int), "Internal Error: Cupy tensors must be allocated with an integer device_id."
        assert isinstance(stream_holder, StreamHolder), "Internal Error: CupyTensors must be allocated on a stream."
        with utils.device_ctx(device_id), stream_holder.ctx:
            return cls._empty_assuming_contexts_set(shape, dtype, strides)

    @classmethod
    def _empty_assuming_contexts_set(cls, shape, dtype: str, strides, /):
        """Allocate storage without entering or restoring device or stream contexts."""
        native_dtype = cls.name_to_dtype[dtype]
        byte_strides, nbytes, order = _get_empty_layout(shape, native_dtype.itemsize, strides)
        if byte_strides is not None:
            # Explicit allocation supports CuPy versions affected by cupy/cupy#7818.
            tensor = cupy.ndarray(shape, native_dtype, cupy.cuda.alloc(nbytes), byte_strides)
        elif order == "C":
            tensor = cupy.ndarray(shape, native_dtype)
        else:
            tensor = cupy.ndarray(shape, native_dtype, None, None, order)
        return cls(tensor)

    @classmethod
    def create_from_host(cls, tensor: TensorHolder, device_id: int, stream_holder: StreamHolder):
        with utils.device_ctx(device_id), stream_holder.ctx:
            src_nd = tensor.asndbuffer()
            dst_nd = NDBuffer.empty_like(src_nd, device_id=device_id, stream=stream_holder, memory_resource=_cupy_allocator)
            dst_nd.copy_(src_nd, stream=stream_holder)
            dst = cupy.ndarray(dst_nd.shape, dtype=dst_nd.dtype_name, strides=dst_nd.strides_in_bytes, memptr=dst_nd.data.owner)
            return cls(dst)

    def asndbuffer(self):
        return NDBuffer.from_cupy(self.tensor)

    def to(self, device_id, stream_holder):
        if device_id == "cpu":
            with utils.device_ctx(self.device_id):
                return self.host_tensor_class.create_host_from(self, stream_holder)
        elif device_id == self.device_id:
            return self
        elif isinstance(device_id, int):
            raise ValueError(f"Unsupported copy between different devices {self.device_id} and {device_id}.")
        raise ValueError(f"The device must be specified as an integer or 'cpu', not '{device_id}'.")

    def copy_(self, src, stream_holder):
        """
        Inplace copy of src (copy the data from src into self).
        """
        with utils.device_ctx(self.device_id):
            self.asndbuffer().copy_(src.asndbuffer(), stream=stream_holder)

    def _dense_copy_assuming_contexts_set(self):
        src = self.tensor
        flags = src.flags
        if not (flags.c_contiguous or flags.f_contiguous):
            _check_dense(src.shape, self.strides)
        # A dense layout spans exactly nbytes starting at src.data, so a single memcpy
        # copies it into an allocation with the same strides.
        dst = cupy.ndarray(src.shape, dtype=src.dtype, strides=src.strides, memptr=cupy.cuda.alloc(src.nbytes))
        dst.data.copy_from_device_async(src.data, src.nbytes)
        return self.__class__(dst)

    def istensor(self):
        """
        Check if the object is ndarray-like.
        """
        return isinstance(self.tensor, cupy.ndarray)

    def reshape(self, shape: Sequence[int], *, copy: bool | None = None):
        if copy:
            raise NotImplementedError("reshape with copy=True not implemented")
        if copy is False:
            try:
                reshaped_tensor = self.tensor.view()
                reshaped_tensor.shape = shape
            except AttributeError as e:
                raise ValueError(
                    f"Could not reshape cupy array without copy: current shape={self.shape}, new shape={shape}"
                ) from e
        else:
            reshaped_tensor = self.tensor.reshape(shape)
        return self.__class__(reshaped_tensor)

    def memory_buffer(self):
        """Creates a view of the memory buffer as a 1D tensor."""
        m = cupy.cuda.UnownedMemory(self.data_ptr, self.size * self.itemsize, owner=self.tensor, device_id=self.device_id)
        p = cupy.cuda.MemoryPointer(m, 0)
        # TODO: ensure tensor is dense for now, and later support linear
        # memory with constant stride.
        t = cupy.ndarray(shape=(self.size,), dtype=self.dtype, memptr=p)
        return self.__class__(t)

    def memory_buffer_to_tensor(self, shape, strides):
        """
        Creates a N-D tensor view of the memory buffer according to the specified
        shape and strides.
        """
        assert len(self.shape) == 1, "Internal error."
        m = cupy.cuda.UnownedMemory(self.data_ptr, self.size * self.itemsize, owner=self.tensor)
        p = cupy.cuda.MemoryPointer(m, 0)
        strides = to_byte_strides(tuple(strides), self.itemsize)
        t = cupy.ndarray(shape=shape, dtype=self.dtype, memptr=p, strides=strides)
        return self.__class__(t)


CupyTensor.host_tensor_class = HostTensor
HostTensor.host_tensor_class = HostTensor
CupyTensor.device_tensor_class = CupyTensor
HostTensor.device_tensor_class = CupyTensor
