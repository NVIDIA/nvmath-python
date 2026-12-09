# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Interface to seamlessly use tensors (or ndarray-like objects) from different libraries.
"""

from __future__ import annotations  # allows typehint of class methods to return the self class

import functools
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar

from . import typemaps
from ._tensor_storage import TensorStorage
from .ndbuffer import NDBuffer, StridedLayout
from .package_ifc import StreamHolder

if TYPE_CHECKING:
    import numpy as np


@functools.lru_cache(maxsize=32)
def _numpy_dtype_name(dtype: np.dtype) -> str:
    """Cached ``dtype.name``, which NumPy otherwise computes in Python on every access."""
    return dtype.name


def _check_dense(shape: Sequence[int], strides: Sequence[int]) -> None:
    """Raise unless the layout (strides in elements) is contiguous in some axis order."""
    if not StridedLayout(shape, strides, 1).is_contiguous_any:
        raise ValueError(f"Expected a dense tensor, not shape {tuple(shape)} with strides {tuple(strides)}.")


class AnyTensor(Protocol):
    """Any supported external tensor object such as NumPy, CuPy, and PyTorch arrays."""

    # This empty protocol class is just a placeholder to make type checking more helpful.
    # Since the class is empty, it doesn't assume anything is true about the implementation
    # classes. Used to type hint any object that TensorHolder knows how to wrap.
    pass


"""
A generic type for the third-party Tensor which a given TensorHolder implementation wraps
around.
"""
Tensor = TypeVar("Tensor")


class TensorHolder(TensorStorage, ABC, Generic[Tensor]):
    """
    A simple wrapper type for tensors to make the API package-agnostic.

    Methods of a TensorHolder should always return a TensorHolder instead of a Tensor (one
    of the wrapped classes) in order to prevent implementation details from the various
    Tensor implementations from leaking into nvmath-python.

    Tensors from the user should be immediately wrapped with a TensorHolder and should
    remain wrapped until just before returning to the user.
    """

    __slots__ = ()

    name: str
    module: ModuleType
    name_to_dtype: dict[str, Any]
    # The holder classes of the same package for host and for device tensors.
    host_tensor_class: type[TensorHolder]
    device_tensor_class: type[TensorHolder]

    @property
    @abstractmethod
    def data_ptr(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def device(self) -> Literal["cuda"] | Literal["cpu"]:
        """The type of the device which stores the tensor."""
        raise NotImplementedError

    @property
    @abstractmethod
    def device_id(self) -> int | Literal["cpu"]:
        """The device ordinal of the device storing the tensor."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dtype(self) -> str:
        """Name of the data type"""
        raise NotImplementedError

    @property
    @abstractmethod
    def itemsize(self) -> int:
        """The size of the data type in bytes."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def empty(cls, shape: Sequence[int], device_id: int | Literal["cpu"], **context: Any) -> TensorHolder[Tensor]:
        """Create an empty TensorHolder of the specified shape and data type."""
        raise NotImplementedError

    @property
    @abstractmethod
    def shape(self) -> Sequence[int]:
        """The extent of each dimension in number of elements."""
        raise NotImplementedError

    @property
    @abstractmethod
    def size(self) -> int:
        """The total number of elements in the tensor."""
        raise NotImplementedError

    @property
    @abstractmethod
    def strides(self) -> Sequence[int]:
        """The stride of each dimension in number of elements."""
        raise NotImplementedError

    @abstractmethod
    def to(self, device_id: int | Literal["cpu"], stream_holder: StreamHolder | None) -> TensorHolder:
        """Copy the TensorHolder to a different device.

        No copy is performed if the TensorHolder is already on the requested device.
        """
        raise NotImplementedError

    @abstractmethod
    def asndbuffer(self) -> NDBuffer:
        """Wraps the package tensor as a NDBuffer object."""
        raise NotImplementedError

    @abstractmethod
    def copy_(self, src: TensorHolder, stream_holder: StreamHolder | None) -> None:
        """Overwrite self.tensor (in-place) with a copy of src."""
        raise NotImplementedError

    def _dense_copy_assuming_contexts_set(self) -> TensorHolder[Tensor]:
        """
        Return a copy of self as a new tensor of the same class, device, shape and strides.

        self must be dense, i.e. with no gaps or overlaps in any axis order (the strides of
        axes of extent 1 are ignored); otherwise, ValueError is raised. For a GPU tensor,
        the caller must make the device of self current and enter the stream context; the
        copy is ordered on the current stream of the framework.
        """
        raise NotImplementedError

    @staticmethod
    def create_name_dtype_map(conversion_function: Callable[[str], Any], exception_type: type[Exception]) -> dict[str, Any]:
        """
        Create a map between CUDA data type names and the corresponding package dtypes for
        supported data types.
        """
        names = typemaps.NAME_TO_DATA_TYPE.keys()
        name_to_dtype = {}
        for name in names:
            try:
                name_to_dtype[name] = conversion_function(name)
            except exception_type:
                pass
        return name_to_dtype

    @abstractmethod
    def istensor(self) -> bool:
        """Return whether self.tensor is the expected type."""
        raise NotImplementedError

    @abstractmethod
    def reshape(self, shape: Sequence[int], *, copy: bool | None = None) -> TensorHolder[Tensor]:
        """Reshapes tensor without changing its data.

        Args:
            shape: a new shape compatible with the original shape.

            copy (Optional[bool]): whether or not to copy the input tensor. If True, the
                function must always copy. If False, the function must never copy. If None,
                the function must avoid copying, if possible, and may copy otherwise.
        """
        raise NotImplementedError

    @abstractmethod
    def memory_buffer(self) -> TensorHolder[Tensor]:
        """Creates a view of the memory buffer as a 1D tensor."""
        raise NotImplementedError

    @abstractmethod
    def memory_buffer_to_tensor(self, shape, strides) -> TensorHolder[Tensor]:
        """
        Creates a N-D tensor view of the memory buffer according to the specified
        shape and strides.
        """
        raise NotImplementedError

    @property
    def is_conjugate(self) -> bool:
        """Return True when self.tensor has a no-op conjugation flag enabled.

        The default implementation always returns False.
        """
        return False
