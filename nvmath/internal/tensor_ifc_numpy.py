# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Interface to seamlessly use Numpy ndarray objects.
"""

__all__ = ["NumpyTensor", "CudaTensor"]

from collections.abc import Sequence

import numpy
import numpy.typing as npt

from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal._strides_helpers import to_byte_strides, to_element_strides
from nvmath.internal.tensor_ifc_ndbuffer import NDBufferTensor

from . import utils
from .ndbuffer import NDBuffer
from .package_ifc import StreamHolder
from .tensor_ifc import TensorHolder, _check_dense, _numpy_dtype_name


class CudaTensor(NDBufferTensor):
    """
    Wraps ndbuffer with data residing on the GPU.
    It serves as a CUDA counterpart for NumpyTensor.
    """

    __slots__ = ()

    name = "cuda"
    host_tensor_class: type["NumpyTensor"]  # set once NumpyTensor is defined
    device_tensor_class: type["CudaTensor"]  # set once CudaTensor is defined

    @classmethod
    def create_from_host(cls, tensor: TensorHolder, device_id: int, stream_holder: StreamHolder):
        with utils.device_ctx(device_id):
            src_ndbuffer = tensor.asndbuffer()
            dst_ndbuffer = NDBuffer.empty_like(src_ndbuffer, device_id=device_id, stream=stream_holder)
            dst_ndbuffer.copy_(src_ndbuffer, stream=stream_holder)
            return cls(dst_ndbuffer)

    def to(self, device_id, stream_holder):
        if device_id == "cpu":
            with utils.device_ctx(self.device_id):
                dst = self.host_tensor_class.create_host_from(self, stream_holder)
                return dst
        elif device_id == self.device_id:
            return self
        elif isinstance(device_id, int):
            raise ValueError(f"Unsupported copy between different devices {self.device_id} and {device_id}.")
        else:
            raise ValueError(f"The device must be specified as an integer or 'cpu', not '{device_id}'.")


class NumpyTensor(TensorHolder[npt.NDArray]):
    """
    TensorHolder for numpy ndarrays.
    """

    __slots__ = ()

    name = "numpy"
    module = numpy
    name_to_dtype = TensorHolder.create_name_dtype_map(
        conversion_function=lambda name: numpy.dtype(name), exception_type=TypeError
    )

    host_tensor_class: type["NumpyTensor"]  # set once NumpyTensor is defined
    device_tensor_class: type["CudaTensor"]  # set once CudaTensor is defined

    @property
    def data_ptr(self):
        return get_numpy_ndarray_ptr(self.tensor)

    @property
    def device(self):
        return "cpu"

    @property
    def device_id(self):
        return "cpu"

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
    def empty(cls, shape, device_id="cpu", *, dtype="float32", strides=None, **context):
        """
        Create an empty tensor of the specified shape and data type.
        """
        assert device_id == "cpu", "Internal Error: Numpy tensors must be allocated with device_id='cpu'"
        dtype = NumpyTensor.name_to_dtype[dtype]
        # when strides is not None, it should be of unit counts not bytes
        return cls(
            cls.module.ndarray(
                shape, dtype=dtype, strides=(to_byte_strides(tuple(strides), dtype.itemsize) if strides else None)
            )
        )

    @classmethod
    def create_host_from(cls, tensor: TensorHolder, stream_holder: StreamHolder):
        src_nd = tensor.asndbuffer()
        dst_nd = NDBuffer.empty_like(src_nd, device_id="cpu", stream=stream_holder)
        dst_nd.copy_(src_nd, stream=stream_holder)
        return cls(dst_nd.as_numpy())

    def asndbuffer(self):
        return NDBuffer.from_numpy(self.tensor)

    def to(self, device_id, stream_holder):
        if device_id == "cpu":
            return self
        elif isinstance(device_id, int):
            dst = self.device_tensor_class.create_from_host(self, device_id, stream_holder)
            return dst
        else:
            raise ValueError(f"The device must be specified as an integer or 'cpu', not '{device_id}'.")

    def copy_(self, src, stream_holder):
        match src.name:
            case "numpy":
                numpy.copyto(self.tensor, src.tensor)
            case _:
                with utils.device_ctx(src.device_id):
                    self.asndbuffer().copy_(src.asndbuffer(), stream=stream_holder)

    def _dense_copy_assuming_contexts_set(self):
        src = self.tensor
        flags = src.flags
        if not (flags.c_contiguous or flags.f_contiguous):
            _check_dense(src.shape, self.strides)
        # copy(order="K") may change the strides of axes of extent 1.
        buffer = numpy.empty(src.nbytes, dtype=numpy.uint8)
        dst = numpy.ndarray(src.shape, dtype=src.dtype, buffer=buffer, strides=src.strides)
        numpy.copyto(dst, src)
        return self.__class__(dst)

    def istensor(self):
        """
        Check if the object is ndarray-like.
        """
        return isinstance(self.tensor, numpy.ndarray)

    def reshape(self, shape: Sequence[int], *, copy: bool | None = None):
        if int(numpy.__version__.split(".")[0]) < 2:
            return self.__class__(numpy.reshape(self.tensor, shape))
        else:
            return self.__class__(numpy.reshape(self.tensor, shape, copy=copy))

    def memory_buffer(self):
        """Creates a view of the memory buffer as a 1D tensor."""
        t = self.tensor
        # TODO: ensure tensor is dense for now, and later support linear
        # memory with constant stride.
        v = self.__class__(t.ravel(order="K"))
        assert v.data_ptr == self.data_ptr, "Internal error."
        return v

    def memory_buffer_to_tensor(self, shape, strides):
        """
        Creates a N-D tensor view of the memory buffer according to the specified
        shape and strides.
        """
        assert len(self.shape) == 1, "Internal error."
        t = self.tensor
        strides = to_byte_strides(tuple(strides), self.itemsize)
        v = self.__class__(numpy.lib.stride_tricks.as_strided(t, shape=shape, strides=strides))
        assert v.data_ptr == self.data_ptr, "Internal error."
        return v


NumpyTensor.host_tensor_class = NumpyTensor
CudaTensor.host_tensor_class = NumpyTensor
NumpyTensor.device_tensor_class = CudaTensor
CudaTensor.device_tensor_class = CudaTensor
