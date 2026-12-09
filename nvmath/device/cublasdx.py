# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = [
    "TransposeMode",
    "Matmul",
    "SharedStorageCalc",
    "Accumulator",
    "DevicePipeline",
    "TilePipeline",
    "compile_blas_execute",
    "compile_blas_copy",
    "compile_blas_clear",
    "compile_blas_axpby",
]

import itertools
import re
import weakref
from abc import abstractmethod
from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import Any, Literal, overload
from warnings import warn

import numpy
from cuda.core import (
    Buffer,
    Device,
    LaunchConfig,
    launch,
)
from cuda.core.utils import StridedMemoryView

from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal._strides_helpers import compute_strides
from nvmath._utils import get_nvrtc_version
from nvmath.bindings import mathdx
from nvmath.internal.utils import docstring_decorator

from ._deprecated import deprecated
from .common import (
    _LIBMATHDX_RUNTIME,
    SHARED_DEVICE_DOCSTRINGS,
    Layout,
    OpaqueLayout,
    OpaqueTensor,
    check_code_type,
    check_in,
    pad_or_truncate,
    parse_code_type,
    parse_sm,
)
from .common_backend import MATHDX_TYPES_TO_NP, NP_TYPES_TO_MATHDX_TYPES, DescriptorWrapper, get_isa_version, get_lto
from .common_cuda import (
    Code,
    CodeType,
    ComputeCapability,
    Dim3,
    get_current_device_cc,
    get_default_code_type,
)
from .cublasdx_backend import (
    _PARTITIONER_TAKES_ACCUMULATOR,
    MAX_ALIGNMENT,  # noqa: F401
    Alignment,
    Arrangement,
    LeadingDimension,
    Precision,
    TransposeMode,
    _compile_blas_device_pipeline_destroy_kernel,
    _compile_blas_device_pipeline_init_kernel,
    generate_code,
    generate_device_pipeline,
    generate_function_code,
    generate_function_with_pipelines_code,
    generate_MM,
    generate_tensor,
    generate_tensor_like,
    generate_tensors,
    generate_tile_pipeline,
    get_function_code,
    get_int_traits,
    get_str_trait,
    get_tensor_traits,
    validate,
    validate_execute_api,
    validate_tensor_types,
)
from .types import Complex, Vector

CUBLASDX_DOCSTRING = SHARED_DEVICE_DOCSTRINGS.copy()
CUBLASDX_DOCSTRING.update(
    {
        "size": """\
A sequence of integers denoting the three dimensions ``(m, n, k)`` for the matrix multiplication
problem.""".replace("\n", " "),
        #
        "precision": """\
The computation precision, either a single numpy dtype or a 3-sequence of numpy dtypes ``(a, b, c)``
for the A, B, and C matrices. Supported dtypes are ``numpy.float16``, ``numpy.float32``, ``numpy.float64``
and the signed and unsigned integer dtypes of 8, 16, 32 or 64 bits.""".replace("\n", " "),
        #
        "data_type": """\
The data type of the input matrices, can be either ``'real'`` or ``'complex'``.""".replace("\n", " "),
        #
        "block_size": """\
The total block size, optional. If not provided or set to ``'suggested'``, will be set to a suggested value for 1D block
dim. """.replace("\n", " "),
        #
        "block_dim": """\
The block dimension for launching the CUDA kernel, optional. If not provided or set to ``'suggested'``, will be set to a
suggested value. Cannot be used when ``block_size`` is explicitly specified.""".replace("\n", " "),
        #
        "leading_dimension": """\
The leading dimensions for the input matrices, optional. If not provided, will be set to match the matrix row/column
dimension. Alternatively, if provided as ``'suggested'``, will be set to a suggested value for optimal performance.
""".replace("\n", " "),
        #
        "transpose_mode": """\
The transpose mode of the A and B matrices. Deprecated, use ``arrangement``
instead. Exactly one of ``transpose_mode`` and ``arrangement`` must be given.""".replace("\n", " "),
        #
        "arrangement": """\
The arrangement of the A, B and C matrices. Exactly one of ``transpose_mode``
and ``arrangement`` must be given.""".replace("\n", " "),
        #
        "alignment": f"""\
The alignment for the input matrices in shared memory.
Defines the alignments (in bytes) of the input matrices A, B, and C
(either arrays or wrapped in opaque tensors) that are passed to the
``execute(...)`` method. The default alignment is equal to the element size of the
matrix. When a suggested layout is used, the alignment is greater than or equal
to the element size. Each alignment must be a power of two, a multiple of the element size
and at most {max(MAX_ALIGNMENT)} bytes.""".replace("\n", " "),
        #
        "function": """\
A string specifying the name of the function. Currently supports ``'MM'`` (default) for matrix
multiplication.""".replace("\n", " "),
        #
        "execution": "A string specifying the execution method, ``'Block'``.",
        #
        "static_block_dim": """\
If set to ``True``, cuBLASDx assumes the kernel is launched with a block dimension exactly equal to
``block_dim``, which enables additional optimizations. The default is ``False``.""".replace("\n", " "),
        #
        "with_pipeline": """\
If set to ``True``, the device function is generated for pipelined execution and must be used only
through :py:class:`nvmath.device.DevicePipeline` or :py:class:`nvmath.device.TilePipeline`
(see :py:meth:`nvmath.device.Matmul.suggest_device_pipeline`). Executing such a matmul with the
regular ``execute(...)`` interface is incorrect. The default is ``False``.""".replace("\n", " "),
        #
        "enable_input_streaming": """\
If set to ``True``, informs the library that no per-element load transforms are applied to the
inputs, which allows input data to be streamed from shared memory directly to the MMA units
without passing through registers. This may improve performance. The default is
``False``.""".replace("\n", " "),
    }
)

#
# A set of knobs, passed to the Matmul constructor
#


class SharedStorageCalc:
    """
    Helper class to calculate shared storage size.

    For further details, please refer to :cublasdx_doc:`cuBLASDx documentation
    <index.html>`.
    """

    _memory: int = 0

    @overload
    def add(self, alignment: int, matrix_size_bytes: int) -> None: ...
    @overload
    def add(self, alignment: int, elem_size: int, num_elements: int) -> None: ...
    @overload
    def add(self, alignment: int, elem_size: int, layout: Layout) -> None: ...
    def add(self, *args):
        """
        Adds a matrix after padding the current size to a multiple of ``alignment``
        bytes. The arguments are positional.
        """
        assert len(args) in {2, 3}

        if len(args) == 2:
            [alignment, matrix_size_bytes] = args

            assert matrix_size_bytes > 0
        else:
            [alignment, elem_size, num_elements] = args

            if isinstance(num_elements, Layout):
                num_elements = num_elements.cosize

            assert elem_size > 0
            assert num_elements > 0

            matrix_size_bytes = elem_size * num_elements

        assert alignment > 0

        self._memory = ((self._memory + alignment - 1) // alignment) * alignment + matrix_size_bytes

    def get(self) -> int:
        """Returns the shared memory size in bytes of the matrices added so far."""
        return self._memory


class Partitioner:
    """
    Partitioner is an abstraction for partitioning a global memory tensor into a
    partitioned tensor.

    .. note:: Do not create directly, use ``suggest_accumulator()`` or
        ``get_accumulator()`` on a :py:class:`nvmath.device.Matmul` object
        inside a kernel.

    Refer to the cuBLASDx documentation for more details on how to use this class:
    :cublasdx_doc:`api/other_tensors.html#partitioner-register-tensor-other-label`
    """

    def __init__(self, *args):
        raise RuntimeError("Partitioner should not be called directly")

    def partition_like_C(self, gmem_c: OpaqueTensor) -> OpaqueTensor:
        """
        Partitions the given global memory tensor ``gmem_c`` into a partitioned tensor.
        The partitioned tensor is used for accessing the C matrix when working
        with register fragment.

        .. note:: Not yet implemented, use :py:meth:`map_fragment_index` instead.
        """
        raise RuntimeError("partition_like_C is a device function")

    def map_fragment_index(self, fragment_index: int) -> tuple[int, int]:
        """
        Maps the given fragment index to the (row, column) coordinate of the
        corresponding C matrix element.
        This is used to access the correct element in the partitioned tensor.
        """
        raise RuntimeError("map_fragment_index is a device function")

    def is_thread_active(self) -> bool:
        """
        Checks if the current thread takes part in GEMM.
        """
        raise RuntimeError("is_thread_active is a device function")

    def is_predicated(self) -> bool:
        """
        Checks if the current thread is predicated.
        This is used to determine if the thread should execute the kernel.
        """
        raise RuntimeError("is_predicated is a device function")

    def is_index_in_bounds(self, index: int) -> bool:
        """
        Checks if the given index is within the bounds of the partitioned tensor.
        This is used to prevent out-of-bounds access in the kernel.
        """
        raise RuntimeError("is_index_in_bounds is a device function")

    def get_alignment(self) -> int:
        """
        .. note:: Not yet implemented.
        """
        raise NotImplementedError("not implemented")

    def make_empty_fragment(self) -> OpaqueTensor:
        """Creates an empty fragment tensor in register memory. The fragment layout
        is the same as the accumulator layout."""
        raise RuntimeError("make_empty_fragment is a device function")

    def partition_and_copy(self, src: OpaqueTensor, dst: OpaqueTensor) -> None:
        """Partition gmem tensor and copy to rmem fragment."""
        raise RuntimeError("partition_and_copy is a device function")

    def make_partition_and_copy(self, src: OpaqueTensor) -> OpaqueTensor:
        """Same as partition_and_copy but returns the partitioned rmem tensor."""
        raise RuntimeError("make_partition_and_copy is a device function")


class Accumulator(Partitioner):
    """Accumulator is an abstraction that provides the link between the
    global memory and register layouts. It offers operations like partitioning,
    copying data, and mapping register indices to matrix coordinates.

    Refer to the cuBLASDx documentation for more details on how to use this class:
    :cublasdx_doc:`api/other_tensors.html#accumulator-and-register-fragment-tensors`
    """

    def get_results(self, out: OpaqueTensor | None = None) -> OpaqueTensor:
        """
        Returns a new register fragment with a copy of the accumulated results, for
        example to pass to :py:func:`nvmath.device.axpby`. Can be called only inside a
        kernel.
        """
        raise RuntimeError("get_results is a device function")

    def finish_accumulation(self) -> None:
        """Finalizes the accumulator after pipelined execution.

        Must be called once after the last :py:meth:`TilePipeline.execute` into this
        accumulator and before its results are read (e.g. with :py:meth:`get_results`
        or :py:meth:`make_partition_and_copy`). Call it with the same threads as
        ``execute``; do not guard it with :py:meth:`is_thread_active`, since
        warp-specialized pipelines need all threads to take part.
        """
        raise RuntimeError("finish_accumulation is a device function")

    def partition_and_store(self, tensor: OpaqueTensor) -> None:
        """
        .. note:: Not yet implemented.
        """
        raise NotImplementedError("not implemented")

    def clear(self) -> None:
        """Zeros the accumulated results. Can be called only inside a kernel."""
        raise NotImplementedError("not implemented")

    def size(self) -> int:
        """
        .. note:: Not yet implemented.
        """
        raise NotImplementedError("not implemented")

    def axpby(self) -> None:
        """
        .. note:: Not yet implemented, use :py:func:`nvmath.device.axpby` on the
            fragment returned by :py:meth:`get_results` instead.
        """
        raise NotImplementedError("not implemented")


class DevicePipeline:
    """DevicePipeline allows users to optimally configure kernel calls for pipelined
    matrix multiplication. It also provides an access point for getting a
    :class:`TilePipeline` object within a kernel. Create it with
    :meth:`Matmul.suggest_device_pipeline`. A kernel that takes it as an argument needs
    the pipeline extensions of the compiler, see :ref:`device-api-numba`.

    Refer to the cuBLASDx documentation for more details on how to use this class:
    :cublasdx_doc:`using_pipelines.html`
    """

    def __init__(self, mm: "Matmul", pipeline_depth: int, a: Any, b: Any):
        self.mm = mm
        self.pipeline_depth = pipeline_depth

        self._a_view = StridedMemoryView.from_any_interface(a, stream_ptr=-1)
        self._b_view = StridedMemoryView.from_any_interface(b, stream_ptr=-1)

        if self._a_view.device_id != self._b_view.device_id:
            raise ValueError(
                f"Arrays 'a' and 'b' must be on the same device. "
                f"Got a on {self._a_view.device_id} and b on {self._b_view.device_id}"
            )
        if self._a_view.device_id == -1:
            raise ValueError("Arrays 'a' and 'b' must be on a CUDA device, not CPU.")

        device = Device(None)  # get the current device
        if self._a_view.device_id != device.device_id:
            raise ValueError(f"Arrays 'a' and 'b' are not on the current CUDA device {device.device_id}")
        device.set_current()

        h = _blas_device_pipeline_handle(self)

        self._storage_bytes = int(mathdx.cublasdx_get_pipeline_trait_int64(h, mathdx.CublasdxPipelineTrait.STORAGE_BYTES))
        self._storage_alignment_bytes = int(
            mathdx.cublasdx_get_pipeline_trait_int64(h, mathdx.CublasdxPipelineTrait.STORAGE_ALIGNMENT_BYTES)
        )
        self._buffer_size = int(mathdx.cublasdx_get_pipeline_trait_int64(h, mathdx.CublasdxPipelineTrait.BUFFER_SIZE))
        self._buffer_alignment_bytes = int(
            mathdx.cublasdx_get_pipeline_trait_int64(h, mathdx.CublasdxPipelineTrait.BUFFER_ALIGNMENT_BYTES)
        )
        block_dim = numpy.zeros(3, dtype=numpy.int64)
        mathdx.cublasdx_get_pipeline_trait_int64s(
            h, mathdx.CublasdxPipelineTrait.BLOCK_DIM, len(block_dim), get_numpy_ndarray_ptr(block_dim)
        )
        self._block_dim = Dim3(*block_dim.tolist())

        # We do not need _storage_alignment_bytes here as device allocated
        # memory is maximum aligned.
        self._storage: Buffer = device.allocate(self._storage_bytes, stream=device.default_stream)

        self._init_kernel_launch(a, b, device)

        mm_descriptor = _blas_tensors_handle(self.mm)
        pipeline_descriptor = _blas_device_pipeline_handle(self)
        self._finalizer = weakref.finalize(
            self, DevicePipeline._destruct_kernel_execute, mm_descriptor, pipeline_descriptor, self._storage, device
        )

    @property
    def buffer_alignment(self) -> int:
        """The alignment in bytes of the shared memory pipeline buffer."""
        return self._buffer_alignment_bytes

    @property
    def buffer_size(self) -> int:
        """
        The size in bytes of the shared memory pipeline buffer, the minimum dynamic shared
        memory size to launch the kernel with.
        """
        return self._buffer_size

    @property
    def storage_bytes(self) -> int:
        """The size in bytes of the device pipeline state in global memory."""
        return self._storage_bytes

    @property
    def storage_alignment(self) -> int:
        """The alignment in bytes of the device pipeline state."""
        return self._storage_alignment_bytes

    @property
    def block_dim(self) -> Dim3:
        """The block dimension to launch the kernel with."""
        return self._block_dim

    def get_tile(
        self, smem: numpy.ndarray, blockIdx_x: int | tuple[int, int], blockIdx_y: int | tuple[int, int]
    ) -> "TilePipeline":
        """
        Returns the :class:`TilePipeline` of the tile at ``(blockIdx_x, blockIdx_y)``,
        with ``smem`` as its shared memory buffer of :attr:`buffer_size` bytes, aligned
        to :attr:`buffer_alignment`. Both indices are integers or, for 3D ``a`` and
        ``b``, both are 2-tuples whose second entry indexes the third dimension. Can be
        called only inside a kernel.
        """
        raise RuntimeError("get_tile is a device function")

    def reset_tile(self, tile_pipeline: "TilePipeline", idx: int | tuple[int, int], idy: int | tuple[int, int]) -> None:
        """
        Moves ``tile_pipeline`` to the tile at ``(idx, idy)``, with the indices of
        :meth:`get_tile`, without creating a new tile pipeline. Can be called only
        inside a kernel.
        """
        raise RuntimeError("reset_tile is a device function")

    @cached_property
    def a_strides(self) -> tuple[int, ...]:
        """The strides of ``a`` in elements."""
        if self._a_view.strides is not None:
            return self._a_view.strides

        return compute_strides(self._a_view.shape)

    @cached_property
    def b_strides(self) -> tuple[int, ...]:
        """The strides of ``b`` in elements."""
        if self._b_view.strides is not None:
            return self._b_view.strides

        return compute_strides(self._b_view.shape)

    def _debug_print(self):
        import cupy

        vhex = numpy.vectorize(hex)
        tma_cp = cupy.from_dlpack(self._storage).view(dtype=numpy.uint8)

        print(f"A_ptr: 0x{int(self._a_view.ptr):x}")
        print(f"B_ptr: 0x{int(self._b_view.ptr):x}")
        print("Device pipeline buffer:", vhex(cupy.asnumpy(tma_cp)))

    def _init_kernel_launch(self, a, b, device: Device):
        mm_descriptor = _blas_tensors_handle(self.mm)
        pipeline_descriptor = _blas_device_pipeline_handle(self)
        kernel = _compile_blas_device_pipeline_init_kernel(
            mm_descriptor, pipeline_descriptor, code_type=get_default_code_type()
        )

        # Create the launch configuration
        config = LaunchConfig(grid=(1,), block=(1,))
        ker_args = (int(self._storage.handle), int(self._a_view.ptr), int(self._b_view.ptr))

        # Launch the kernel
        launch(device.default_stream, config, kernel, *ker_args)
        device.default_stream.sync()

    @staticmethod
    def _destruct_kernel_execute(mm_descriptor: int, pipeline_descriptor: int, storage: Buffer, device: Device):
        kernel = _compile_blas_device_pipeline_destroy_kernel(
            mm_descriptor, pipeline_descriptor, code_type=get_default_code_type()
        )

        # Create the launch configuration
        config = LaunchConfig(grid=(1,), block=(1,))
        ker_args = (int(storage.handle),)

        # Launch the kernel
        device.set_current()
        launch(device.default_stream, config, kernel, *ker_args)
        device.default_stream.sync()


class TilePipeline:
    """TilePipeline allows users to execute a pipelined matrix multiplication
    with partial tile results accumulated into an accumulator.

    Get it inside a kernel with :meth:`DevicePipeline.get_tile`, do not create it
    directly.

    Refer to the cuBLASDx documentation for more details on how to use this class:
    :cublasdx_doc:`using_pipelines.html`
    """

    def __init__(self, device_pipeline: DevicePipeline):
        self.device_pipeline = device_pipeline

        MM_descriptor = _blas_tensors_handle(device_pipeline.mm)
        device_pipeline_descriptor = _blas_device_pipeline_handle(device_pipeline)
        h = generate_tile_pipeline(
            MM_descriptor,
            device_pipeline_descriptor,
        )
        self._storage_bytes = int(
            mathdx.cublasdx_get_pipeline_trait_int64(h.descriptor, mathdx.CublasdxPipelineTrait.STORAGE_BYTES)
        )
        self._storage_alignment_bytes = int(
            mathdx.cublasdx_get_pipeline_trait_int64(h.descriptor, mathdx.CublasdxPipelineTrait.STORAGE_ALIGNMENT_BYTES)
        )

    def _init(self, device_pipeline: DevicePipeline, smem, idx: int, idy: int):
        raise RuntimeError("_init is a device function")

    def _del(self):
        raise RuntimeError("_del is a device function")

    @property
    def storage_bytes(self) -> int:
        """The size in bytes of the tile pipeline state."""
        return self._storage_bytes

    @property
    def storage_alignment(self) -> int:
        """The alignment in bytes of the tile pipeline state."""
        return self._storage_alignment_bytes

    def get_accumulator(self) -> Accumulator:
        """Creates an accumulator for pipelined execution.

        Pipelined :py:class:`Matmul` objects (``with_pipeline=True``) must source their
        accumulator from the tile pipeline instead of
        :py:meth:`Matmul.suggest_accumulator`.
        """
        raise RuntimeError("get_accumulator is a device function")

    def execute(self, accumulator: Accumulator) -> None:
        """
        Executes the matmul of the current tile and accumulates the result into
        ``accumulator``, which comes from :meth:`get_accumulator`. It maps to the
        :cublasdx_doc:`cuBLASDx C++ execute method <using_pipelines.html>` of the tile
        pipeline and can be called only inside a kernel. Call
        :meth:`Accumulator.finish_accumulation` after the last ``execute``.
        """
        raise RuntimeError("execute is a device function")


@docstring_decorator(CUBLASDX_DOCSTRING, skip_missing=False)
class Matmul:
    """
    A class that encapsulates a Matmul device function. Optional knobs (such as
    ``leading_dimension`` or ``block_dim``) can be set to ``'suggested'`` to use the
    values suggested by cuBLASDx for performance.

    .. versionchanged:: 0.7.0
        ``Matmul`` has replaced ``BlasOptions`` and ``BlasOptionsComplete``.

    Args:
        size (Sequence[int]): {size}

        precision (type | Sequence[type]): {precision}

        data_type (str): {data_type}

        sm (ComputeCapability): {sm}

        block_size (int | Literal["suggested"]): {block_size}

        block_dim (Dim3 | Literal["suggested"]): {block_dim}

        leading_dimension (LeadingDimension | Literal["suggested"]): {leading_dimension}

        transpose_mode (TransposeMode): {transpose_mode}

        arrangement (Arrangement): {arrangement}

        alignment (Alignment): {alignment}

        function (str): {function}

        static_block_dim (bool): {static_block_dim}

        execution (str): {execution}

        with_pipeline (bool): {with_pipeline}

        enable_input_streaming (bool): {enable_input_streaming}

    .. seealso::
        The attributes of this class provide a 1:1 mapping with the CUDA C++ cuBLASDx APIs.
        For further details, please refer to :cublasdx_doc:`cuBLASDx documentation
        <index.html>`.
    """

    # Sections of the attributes in the API reference, following the cuBLASDx traits
    # (https://docs.nvidia.com/cuda/cublasdx/api/traits.html); see
    # docs/sphinx/_ext/attribute_groups.py. The "Other traits" of cuBLASDx (hardware
    # support and suggestions) have no attributes here.
    _doc_attribute_groups = (
        (
            "Description traits",
            (
                "size",
                "data_type",
                "precision",
                "function",
                "arrangement",
                "transpose_mode",
                "alignment",
                "leading_dimension",
                "sm",
                "static_block_dim",
                "with_pipeline",
                "enable_input_streaming",
            ),
        ),
        (
            "Execution traits",
            (
                "execution",
                "a_value_type",
                "b_value_type",
                "c_value_type",
                "a_size",
                "b_size",
                "c_size",
                "a_dim",
                "b_dim",
                "c_dim",
                "block_dim",
                "block_size",
                "max_threads_per_block",
            ),
        ),
    )

    def __init__(
        self,
        size,
        precision,
        data_type: str,
        *,
        sm: ComputeCapability | int | None = None,
        block_size: int | Literal["suggested"] | None = None,
        block_dim=None,
        leading_dimension=None,
        transpose_mode: Sequence[str] | None = None,
        arrangement: Sequence[str] | None = None,
        alignment: Sequence[int] | None = None,
        function: str = "MM",
        static_block_dim: bool = False,
        execution: str = "Block",
        with_pipeline: bool = False,
        enable_input_streaming: bool = False,
    ):
        sm = parse_sm(sm)
        if sm.integer not in {900, 1000, 1030, 1100}:
            # remove arch modifier
            sm = ComputeCapability(sm.major, sm.minor)

        if transpose_mode is not None:
            warn(
                "transpose_mode is deprecated and may be removed in future versions. Use arrangement instead",
                category=DeprecationWarning,
            )
            if not isinstance(transpose_mode, Sequence) or len(transpose_mode) != 2:
                raise ValueError(
                    "transpose_mode should be an instance of TransposeMode or a 2-tuple ; "
                    f"got transpose_mode = {transpose_mode}"
                )
            transpose_mode = TransposeMode(*transpose_mode)
        if arrangement is not None:
            if not isinstance(arrangement, Sequence) or len(arrangement) != 3:
                raise ValueError(
                    f"arrangement should be an instance of Arrangement or a 3-tuple ; got arrangement = {arrangement}"
                )
            arrangement = Arrangement(*arrangement)

        if alignment is not None:
            if not isinstance(alignment, Sequence) or len(alignment) != 3:
                raise ValueError(f"alignment should be an instance of Alignment or a 3-tuple ; got alignment = {alignment}")
            alignment = Alignment(*alignment)

        if leading_dimension is not None and leading_dimension != "suggested":
            if not isinstance(leading_dimension, Sequence) or len(leading_dimension) != 3:
                raise ValueError(
                    "leading_dimension should be a 3-tuple, an instance of LeadingDimension, 'suggested' or None ; "
                    f"got leading_dimension = {leading_dimension}"
                )
            else:
                leading_dimension = LeadingDimension(*leading_dimension)

        if isinstance(precision, Sequence):
            if len(precision) != 3:
                raise ValueError(
                    "precision should be a 3-len sequence, an instance of Precision, or a single value; "
                    f"got precision = {precision}"
                )
        else:
            precision = (precision, precision, precision)
        precision = Precision(*precision)

        #
        # Check that the knobs are, individually, valid
        #

        if block_size is not None and block_dim is not None:
            raise ValueError(f"Both block_size ({block_size}) and block_dim ({block_dim}) cannot be specified.")
        if block_size is not None:
            check_in("block_dim", block_dim, [None])
            if block_size == "suggested":
                block_dim = "suggested"
            else:
                block_dim = Dim3(block_size, 1, 1)
        if block_dim is not None and isinstance(block_dim, Sequence) and block_dim != "suggested":
            if len(block_dim) != 3:
                raise ValueError(
                    f"block_dim should be a 3-tuple, an instance of Dim3, 'suggested' or None ; got block_dim = {block_dim}"
                )
            else:
                block_dim = Dim3(*block_dim)

        validate(
            size=size,
            precision=precision,
            data_type=data_type,
            transpose_mode=transpose_mode,
            arrangement=arrangement,
            alignment=alignment,
            sm=sm,
            leading_dimension=leading_dimension,
            block_dim=block_dim,
            function=function,
            execution=execution,
            static_block_dim=static_block_dim,
            with_pipeline=with_pipeline,
            enable_input_streaming=enable_input_streaming,
        )

        #
        # Traits set by input
        #

        self._size = size
        self._precision = precision
        self._data_type = data_type
        self._transpose_mode = transpose_mode
        self._arrangement = arrangement
        self._alignment = alignment
        self._sm = sm
        self._block_dim = block_dim
        self._function = function
        self._execution = execution
        self._leading_dimension = leading_dimension
        self._static_block_dim = static_block_dim
        self._with_pipeline = with_pipeline
        self._enable_input_streaming = enable_input_streaming

        #
        # Update suggested traits
        #

        if leading_dimension == "suggested":
            self._leading_dimension = self._suggested_leading_dimension

        if block_dim == "suggested":
            self._block_dim = self._suggested_block_dim

    @cached_property
    def _traits(self):
        return _MatmulTraits(self)

    @property
    def precision(self) -> Precision:
        """The computation precision of the A, B and C matrices."""
        return self._precision

    @property
    def data_type(self) -> str:
        """The data type of the input matrices, ``'real'`` or ``'complex'``."""
        return self._data_type

    @property
    def size(self) -> tuple[int, int, int]:
        """The ``(m, n, k)`` dimensions of the matrix multiplication problem."""
        return self._size

    @property
    def execution(self) -> str:
        """The execution method, ``'Block'``."""
        return self._execution

    @property
    @deprecated("transpose_mode trait is deprecated and may be removed in future versions. Use arrangement instead")
    def transpose_mode(self) -> TransposeMode | None:
        """
        The transpose mode of the A and B matrices. Deprecated, use :attr:`arrangement`
        instead.
        """
        return self._transpose_mode

    @property
    def arrangement(self) -> Arrangement | None:
        """The arrangement of the A, B and C matrices."""
        return self._arrangement

    @property
    def alignment(self) -> Alignment:
        """
        The alignment in bytes of the A, B and C matrices in shared memory. See the
        ``alignment`` argument of :class:`Matmul`.
        """
        if self._alignment is None:
            return self._traits.alignment
        return self._alignment

    @property
    def sm(self) -> ComputeCapability:
        """The target compute capability."""
        return self._sm

    @property
    def function(self) -> str:
        """The name of the function, currently ``'MM'`` for matrix multiplication."""
        return self._function

    @property
    def block_size(self) -> int:
        """The total number of threads in the block, the product of :attr:`block_dim`."""
        return self.block_dim[0] * self.block_dim[1] * self.block_dim[2]

    @property
    def block_dim(self) -> Dim3:
        """
        The block dimensions for launching the CUDA kernel. Selected by cuBLASDx if not
        provided; see the ``block_dim`` argument of :class:`Matmul`.
        """
        if self._block_dim is None:
            return self._traits.block_dim
        return self._block_dim

    @property
    def static_block_dim(self) -> bool:
        """
        Whether cuBLASDx assumes the kernel is launched with a block dimension exactly
        equal to :attr:`block_dim`.
        """
        return self._static_block_dim

    @property
    def leading_dimension(self) -> LeadingDimension:
        """
        The leading dimensions of the A, B and C matrices. Selected by cuBLASDx if not
        provided; see the ``leading_dimension`` argument of :class:`Matmul`.
        """
        if self._leading_dimension is None:
            return self._traits.leading_dimension
        return self._leading_dimension

    @property
    def with_pipeline(self) -> bool:
        """
        Whether the device function is generated for pipelined execution, in which case it
        must be used only through :py:class:`nvmath.device.DevicePipeline` or
        :py:class:`nvmath.device.TilePipeline`.
        """
        return self._with_pipeline

    @property
    def enable_input_streaming(self) -> bool:
        """
        Whether no per-element load transforms are applied to the inputs, which allows
        input data to be streamed from shared memory directly to the MMA units. See the
        ``enable_input_streaming`` argument of :class:`Matmul`.
        """
        return self._enable_input_streaming

    #
    # Extensions
    #

    def valid(self, *knobs: str) -> Iterator[tuple[Any, ...]]:
        """
        Returns an iterator over the valid combinations of the given knobs, as tuples.
        Only ``'block_dim'`` is supported, it yields the suggested block dimension.
        """
        return itertools.product(*[self._valid(knob) for knob in knobs])

    #
    # Private implementations
    #

    def _valid(self, knob):
        if knob == "block_dim":
            return [self._suggested_block_dim]
        else:
            raise ValueError("Unsupported knob")

    @cached_property
    def _suggested_leading_dimension(self):
        # Generate special PTX for suggested_leading_dimension_of
        descriptor = generate_MM(
            size=self.size,
            function=self.function,
            precision=self.precision,
            data_type=self.data_type,
            sm=self.sm,
            transpose_mode=self._transpose_mode,
            arrangement=self._arrangement,
            alignment=self._alignment,
            block_dim=None,
            static_block_dim=self._static_block_dim,
            leading_dimension=None,
            execution=self.execution,
            with_pipeline=self._with_pipeline,
            enable_input_streaming=self._enable_input_streaming,
        )

        return LeadingDimension(*get_int_traits(descriptor.descriptor, mathdx.CublasdxTraitType.SUGGESTED_LEADING_DIMENSION, 3))

    @cached_property
    def _suggested_block_dim(self):
        # Generate full PTX
        descriptor = generate_MM(
            size=self.size,
            function=self.function,
            precision=self.precision,
            data_type=self.data_type,
            sm=self.sm,
            transpose_mode=self._transpose_mode,
            arrangement=self._arrangement,
            alignment=self._alignment,
            block_dim=None,
            static_block_dim=self._static_block_dim,
            leading_dimension=None,
            execution=self.execution,
            with_pipeline=self._with_pipeline,
            enable_input_streaming=self._enable_input_streaming,
        )

        return Dim3(*get_int_traits(descriptor.descriptor, mathdx.CublasdxTraitType.SUGGESTED_BLOCK_DIM, 3))

    @property
    def a_value_type(self) -> type[numpy.number] | Complex | Vector:
        """The type of the A values."""
        return self._traits.value_types[0]

    @property
    def b_value_type(self) -> type[numpy.number] | Complex | Vector:
        """The type of the B values."""
        return self._traits.value_types[1]

    @property
    def c_value_type(self) -> type[numpy.number] | Complex | Vector:
        """The type of the C values."""
        return self._traits.value_types[2]

    @cached_property
    def a_dim(self) -> tuple[int, int]:
        """The ``(rows, columns)`` shape of the A matrix."""
        (m, _, k) = self.size

        dim = (m, k)
        if self._transpose_mode is not None and self._transpose_mode.a in {"transposed", "conj_transposed"}:
            dim = dim[::-1]

        return dim

    @cached_property
    def b_dim(self) -> tuple[int, int]:
        """The ``(rows, columns)`` shape of the B matrix."""
        (_, n, k) = self.size

        dim = (k, n)
        if self._transpose_mode is not None and self._transpose_mode.b in {"transposed", "conj_transposed"}:
            dim = dim[::-1]

        return dim

    @cached_property
    def c_dim(self) -> tuple[int, int]:
        """The ``(rows, columns)`` shape of the C matrix."""
        (m, n, _) = self.size
        return (m, n)

    def _calculate_abc_sizes(self, ld: LeadingDimension) -> tuple[int, int, int]:
        if self._transpose_mode:
            non_ld = (self.a_dim[1], self.b_dim[1], self.c_dim[1])
        elif self._arrangement:
            non_ld = (
                self.a_dim[1 if self._arrangement.a == "col_major" else 0],
                self.b_dim[1 if self._arrangement.b == "col_major" else 0],
                self.c_dim[1 if self._arrangement.c == "col_major" else 0],
            )

        return tuple(x * y for x, y in zip(ld, non_ld, strict=True))

    @cached_property
    def _abc_sizes(self) -> tuple[int, int, int]:
        return self._calculate_abc_sizes(self.leading_dimension)

    @property
    def a_size(self) -> int:
        """
        The number of elements of the A matrix, including the padding of its leading
        dimension.
        """
        return self._abc_sizes[0]

    @property
    def b_size(self) -> int:
        """
        The number of elements of the B matrix, including the padding of its leading
        dimension.
        """
        return self._abc_sizes[1]

    @property
    def c_size(self) -> int:
        """
        The number of elements of the C matrix, including the padding of its leading
        dimension.
        """
        return self._abc_sizes[2]

    @property
    def max_threads_per_block(self) -> int:
        """The number of threads in :attr:`block_dim`."""
        return self.block_dim.x * self.block_dim.y * self.block_dim.z

    def _get_shared_storage_size(self, *args, ab=False) -> int | None:  # type: ignore
        # Complex will be over-aligned (eg: f32x2 complex is aligned on 8B) with
        # this logic (which is what we want - for performance and vectorization)
        item_sizes = tuple(numpy.dtype(vt).itemsize for vt in self._traits.value_types)

        alignment = self.alignment
        sizes = None

        if len(args) == 0:
            sizes = (self.a_size, self.b_size, self.c_size)
        elif all(isinstance(arg, int) for arg in args):
            sizes = self._calculate_abc_sizes(LeadingDimension(*pad_or_truncate(list(args), 3)))
        elif all(isinstance(arg, Layout) for arg in args):
            sizes = tuple(arg.cosize for arg in args)

        if sizes is None:
            return None

        smem_calc = SharedStorageCalc()
        smem_calc.add(alignment[0], item_sizes[0], sizes[0])
        smem_calc.add(alignment[1], item_sizes[1], sizes[1])
        if not ab:
            smem_calc.add(alignment[2], item_sizes[2], sizes[2])
        return smem_calc.get()

    @overload
    def get_shared_storage_size(self) -> int: ...
    @overload
    def get_shared_storage_size(self, lda: int, ldb: int, ldc: int) -> int: ...
    @overload
    def get_shared_storage_size(self, matrix_a_layout: Layout, matrix_b_layout: Layout, matrix_c_layout: Layout) -> int: ...
    def get_shared_storage_size(self, *args) -> int:  # type: ignore
        """
        Returns the shared memory size in bytes of the A, B and C matrices
        (``cublasdx::get_shared_storage_size<BLAS>()`` in C++). The arguments are
        positional.

        It has three forms:

        - ``get_shared_storage_size()``: uses :attr:`leading_dimension`.
        - ``get_shared_storage_size(lda, ldb, ldc)``: uses the leading dimensions of the
          A, B and C matrices.
        - ``get_shared_storage_size(matrix_a_layout, matrix_b_layout, matrix_c_layout)``:
          uses the :class:`Layout` of the A, B and C matrices.
        """
        value_error = ValueError(
            "get_shared_storage_size() takes either 0 or 3 arguments. If 3 "
            "arguments are provided, they must be either all integers or "
            "all Layout objects."
        )
        if len(args) not in {0, 3}:
            raise value_error
        if any(not isinstance(arg, Layout) for arg in args) and any(not isinstance(arg, int) for arg in args):
            raise value_error
        size = self._get_shared_storage_size(*args, ab=False)
        if size is None:
            raise value_error
        return size

    @overload
    def get_shared_storage_size_ab(self) -> int: ...
    @overload
    def get_shared_storage_size_ab(self, lda: int, ldb: int) -> int: ...
    @overload
    def get_shared_storage_size_ab(self, matrix_a_layout: Layout, matrix_b_layout: Layout) -> int: ...
    def get_shared_storage_size_ab(self, *args) -> int:  # type: ignore
        """
        Returns the shared memory size in bytes of the A and B matrices
        (``cublasdx::get_shared_storage_size_ab<BLAS>()`` in C++). The arguments are
        positional.
        """
        value_error = ValueError(
            "get_shared_storage_size_ab() takes either 0 or 2 arguments. "
            "If 2 arguments are provided, they must be either all integers "
            "or all Layout objects."
        )
        if len(args) not in {0, 2}:
            raise value_error
        if any(not isinstance(arg, Layout) for arg in args) and any(not isinstance(arg, int) for arg in args):
            raise value_error
        size = self._get_shared_storage_size(*args, ab=True)
        if size is None:
            raise value_error
        return size

    def get_layout_gmem_a(self, leading_dimension: int | None = None) -> Layout:
        """
        Returns the :class:`Layout` of the A matrix in global memory
        (``BLAS::get_layout_gmem_a(lda)`` in C++). The layout has a runtime leading
        dimension, unlike ``BLAS::get_layout_gmem_a()`` in C++, whose leading dimension
        is static.

        Args:
            leading_dimension (int, optional): The leading dimension of the matrix in
                global memory, a constant or, inside a kernel, a runtime value. If
                ``None``, ``leading_dimension.a`` of :class:`Matmul` is used.
        """
        return _BlasMatmulLayout(self, "get_layout_gmem_a", leading_dimension)

    def get_layout_gmem_b(self, leading_dimension: int | None = None) -> Layout:
        """
        Returns the :class:`Layout` of the B matrix in global memory
        (``BLAS::get_layout_gmem_b(ldb)`` in C++). The layout has a runtime leading
        dimension, unlike ``BLAS::get_layout_gmem_b()`` in C++, whose leading dimension
        is static.

        Args:
            leading_dimension (int, optional): The leading dimension of the matrix in
                global memory, a constant or, inside a kernel, a runtime value. If
                ``None``, ``leading_dimension.b`` of :class:`Matmul` is used.
        """
        return _BlasMatmulLayout(self, "get_layout_gmem_b", leading_dimension)

    def get_layout_gmem_c(self, leading_dimension: int | None = None) -> Layout:
        """
        Returns the :class:`Layout` of the C matrix in global memory
        (``BLAS::get_layout_gmem_c(ldc)`` in C++). The layout has a runtime leading
        dimension, unlike ``BLAS::get_layout_gmem_c()`` in C++, whose leading dimension
        is static.

        Args:
            leading_dimension (int, optional): The leading dimension of the matrix in
                global memory, a constant or, inside a kernel, a runtime value. If
                ``None``, ``leading_dimension.c`` of :class:`Matmul` is used.
        """
        return _BlasMatmulLayout(self, "get_layout_gmem_c", leading_dimension)

    def get_layout_smem_a(self) -> Layout:
        """
        Returns the :class:`Layout` of the A matrix in shared memory
        (``BLAS::get_layout_smem_a()`` in C++).
        """
        return _BlasMatmulLayout(self, "get_layout_smem_a")

    def get_layout_smem_b(self) -> Layout:
        """
        Returns the :class:`Layout` of the B matrix in shared memory
        (``BLAS::get_layout_smem_b()`` in C++).
        """
        return _BlasMatmulLayout(self, "get_layout_smem_b")

    def get_layout_smem_c(self) -> Layout:
        """
        Returns the :class:`Layout` of the C matrix in shared memory
        (``BLAS::get_layout_smem_c()`` in C++).
        """
        return _BlasMatmulLayout(self, "get_layout_smem_c")

    def suggest_layout_smem_a(self) -> Layout:
        """
        Returns a suggestion for the best-performing :class:`Layout` of the A matrix for
        shared memory (``BLAS::suggest_layout_smem_a()`` in C++).
        """
        return _BlasMatmulLayout(self, "suggest_layout_smem_a")

    def suggest_layout_smem_b(self) -> Layout:
        """
        Returns a suggestion for the best-performing :class:`Layout` of the B matrix for
        shared memory (``BLAS::suggest_layout_smem_b()`` in C++).
        """
        return _BlasMatmulLayout(self, "suggest_layout_smem_b")

    def suggest_layout_smem_c(self) -> Layout:
        """
        Returns a suggestion for the best-performing :class:`Layout` of the C matrix for
        shared memory (``BLAS::suggest_layout_smem_c()`` in C++).
        """
        return _BlasMatmulLayout(self, "suggest_layout_smem_c")

    def suggest_layout_rmem_c(self) -> Layout:
        """
        Returns the :class:`Layout` of the C register fragment that matches the suggested
        shared memory layouts (the layout of
        ``BLAS::suggest_accumulator().make_empty_fragment()`` in C++).
        """
        return _BlasMatmulLayout(self, "suggest_layout_rmem_c")

    def get_layout_rmem_c(self) -> Layout:
        """
        Returns the :class:`Layout` of the C register fragment that matches the default
        shared memory layouts (the layout of
        ``BLAS::get_accumulator().make_empty_fragment()`` in C++).
        """
        return _BlasMatmulLayout(self, "get_layout_rmem_c")

    def _suggest_accumulator_c(self) -> Layout:
        return _BlasMatmulLayout(self, "suggest_accumulator_c")

    def _get_accumulator_c(self) -> Layout:
        return _BlasMatmulLayout(self, "get_accumulator_c")

    def get_accumulator(self) -> Accumulator:
        """
        Creates the :class:`Accumulator` of this matmul for the default layouts
        (``BLAS::get_accumulator()`` in C++). Can be called only inside a kernel. A
        pipelined matmul gets its accumulator from :meth:`TilePipeline.get_accumulator`.
        """
        raise RuntimeError("get_accumulator is a device function")

    def suggest_accumulator(self) -> Accumulator:
        """
        Creates the :class:`Accumulator` of this matmul for the suggested layouts
        (``BLAS::suggest_accumulator()`` in C++). Can be called only inside a kernel. A
        pipelined matmul gets its accumulator from :meth:`TilePipeline.get_accumulator`.
        """
        raise RuntimeError("suggest_accumulator is a device function")

    def suggest_device_pipeline(self, pipeline_depth: int, a: numpy.ndarray, b: numpy.ndarray) -> DevicePipeline:
        """
        Creates the :class:`DevicePipeline` that streams tiles of ``a`` and ``b`` through
        a pipelined matmul (``with_pipeline=True``).

        Args:
            pipeline_depth (int): The number of pipeline stages.

            a: The A matrix in global memory, on the current CUDA device.

            b: The B matrix in global memory, on the current CUDA device.
        """
        cc = get_current_device_cc()
        ctk_version = get_nvrtc_version()
        if ctk_version < (13, 0, 0):
            raise RuntimeError("DevicePipeline requires CUDA Toolkit 13.0 or higher.")
        if cc.major >= 10 and ctk_version < (13, 1, 0):
            raise RuntimeError("DevicePipeline on compute capability 10.0 and higher requires CUDA Toolkit 13.1 or higher.")

        return DevicePipeline(self, pipeline_depth, a, b)

    def execute(self, *args) -> None:
        """
        Executes the matmul. It maps to the :cublasdx_doc:`cuBLASDx C++ execute method
        <api/gemm_methods.html>` and can be called only inside a kernel.

        It has three forms:

        - ``execute(alpha, a, b, beta, c)``: computes ``c = alpha * a @ b + beta * c``,
          with ``a``, ``b`` and ``c`` arrays or opaque tensors in shared memory.
        - ``execute(alpha, a, lda, b, ldb, beta, c, ldc)``: the same for arrays in
          shared memory with runtime leading dimensions.
        - ``execute(a, b, c)``: accumulates ``a @ b`` into ``c``, a register tensor or an
          :class:`Accumulator`, with ``a`` and ``b`` opaque tensors in shared memory.
        """
        raise RuntimeError("execute should not be called directly outside of a jitted kernel.")


class _MatmulTraits:
    def __init__(self, mm: Matmul):
        h = generate_MM(
            size=mm._size,
            function=mm._function,
            precision=mm._precision,
            data_type=mm._data_type,
            sm=mm._sm,
            transpose_mode=mm._transpose_mode,
            arrangement=mm._arrangement,
            alignment=mm._alignment,
            block_dim=mm._block_dim,
            static_block_dim=mm._static_block_dim,
            leading_dimension=mm._leading_dimension,
            execution=mm._execution,
            with_pipeline=mm._with_pipeline,
            enable_input_streaming=mm._enable_input_streaming,
        ).descriptor

        self.value_types = tuple(MATHDX_TYPES_TO_NP[vt] for vt in get_int_traits(h, mathdx.CublasdxTraitType.VALUE_TYPE, 3))
        self.leading_dimension = LeadingDimension(*get_int_traits(h, mathdx.CublasdxTraitType.LEADING_DIMENSION, 3))
        self.block_dim = Dim3(*get_int_traits(h, mathdx.CublasdxTraitType.BLOCK_DIM, 3))
        self.alignment = Alignment(*get_int_traits(h, mathdx.CublasdxTraitType.ALIGNMENT, 3))


#
# A compiled BLAS device function, with knobs and device function
#


def compile_blas_execute(
    blas: Matmul, code_type: Any, execute_api: str, tensor_types: Sequence[str] | None = None
) -> tuple[Code, str]:
    """
    Compiles the device function that executes the matrix multiplication to LTO-IR for the
    given code type.

    The device function wraps the :cublasdx_doc:`cuBLASDx C++ execute method
    <api/gemm_methods.html>` for the chosen ``execute_api``. ``A``, ``B`` and ``C`` are
    the C++ types of :attr:`Matmul.a_value_type`, :attr:`Matmul.b_value_type` and
    :attr:`Matmul.c_value_type`:

    - ``void symbol(C* alpha, A* a, B* b, C* beta, C* c)``:
      ``execute_api='static_leading_dimensions'``, with ``a``, ``b`` and ``c`` in shared
      memory.
    - ``void symbol(C* alpha, A* a, unsigned int* lda, B* b, unsigned int* ldb, C* beta,
      C* c, unsigned int* ldc)``: ``execute_api='dynamic_leading_dimensions'``, the same
      with runtime leading dimensions.
    - ``void symbol(C* alpha, TA a, TB b, C* beta, TC c)``: ``execute_api='tensors'``
      with ``c`` in shared memory.
    - ``void symbol(TA a, TB b, TC c)``: ``execute_api='tensors'`` with ``c`` a register
      tensor or an accumulator, into which ``a @ b`` is accumulated.

    ``TA``, ``TB`` and ``TC`` are the opaque tensor types of ``tensor_types``, all
    ``struct libmathdx_tensor_0s_0s``, passed by value; see
    :ref:`device-api-opaque-tensors` for its definition and the rules for declaring the
    device function.

    The allowed ``tensor_types`` are:

    - A: ``'suggested_smem_a'`` or ``'smem_a'``.
    - B: ``'suggested_smem_b'`` or ``'smem_b'``.
    - C: ``'suggested_smem_c'``, ``'smem_c'``, ``'suggested_rmem_c'``, ``'rmem_c'``,
      ``'suggested_accumulator_c'`` or ``'accumulator_c'``.

    Args:
        blas (Matmul): The matmul device function to compile.

        code_type (CodeType): The target code type, an instance of
            :py:class:`nvmath.device.CodeType` or a compatible 2-tuple.

        execute_api (str): The execute API, ``'static_leading_dimensions'``,
            ``'dynamic_leading_dimensions'`` or ``'tensors'``.

        tensor_types (Sequence[str], optional): The types of the A, B and C tensors, a
            sequence of 3 elements such as
            ``('suggested_smem_a', 'suggested_smem_b', 'suggested_rmem_c')``. Required
            and supported only with ``execute_api='tensors'``.

    Returns:
        A tuple of the compiled :py:class:`nvmath.device.Code` and the ``extern "C"``
        symbol name of the device function.
    """
    code_type = parse_code_type(code_type)
    check_code_type(code_type, "cuBLASDx")
    validate_execute_api(execute_api)
    tensors_api = execute_api == "tensors"
    if tensors_api:
        validate_tensor_types(tensor_types)
    elif tensor_types is not None:
        raise ValueError(f'tensor_types is only supported with execute_api = "tensors"; got execute_api = {execute_api}')

    handle = generate_MM(
        size=blas.size,
        function=blas.function,
        precision=blas.precision,
        data_type=blas.data_type,
        sm=blas.sm,
        # Use the private field: the public `transpose_mode` property is deprecated and
        # reading it here would emit an unexpected DeprecationWarning to users.
        transpose_mode=blas._transpose_mode,
        arrangement=blas.arrangement,
        alignment=blas.alignment,
        block_dim=blas.block_dim,
        static_block_dim=blas._static_block_dim,
        # TODO: find better way to exclude ld operator for dynamic_leading_dimensions
        leading_dimension=blas._leading_dimension if execute_api == "static_leading_dimensions" else None,
        execution=blas._execution,
        execute_api=execute_api,
        tensor_types=tensor_types,
        with_pipeline=blas.with_pipeline,
        enable_input_streaming=blas.enable_input_streaming,
    )

    # Now compile the LTO device function
    h = handle.descriptor

    if tensors_api:
        resp = generate_tensors(h, tensor_types)
        target_tensors = resp.target
        code, symbol = generate_function_code(h, mathdx.CublasdxDeviceFunctionType.EXECUTE, target_tensors, code_type.cc)
    else:
        code = generate_code(h, code_type.cc)
        symbol = get_str_trait(h, mathdx.CublasdxTraitType.SYMBOL_NAME)

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def _blas_handle(
    MM: Matmul,
    execute_api: str | None = None,
):
    handle = generate_MM(
        size=MM.size,
        function=MM.function,
        precision=MM.precision,
        data_type=MM.data_type,
        sm=MM.sm,
        # Use the private field: the public `transpose_mode` property is deprecated and
        # reading it here would emit an unexpected DeprecationWarning to users.
        transpose_mode=MM._transpose_mode,
        arrangement=MM.arrangement,
        alignment=MM.alignment,
        block_dim=MM.block_dim,
        static_block_dim=MM._static_block_dim,
        execution=MM._execution,
        execute_api=execute_api,
        with_pipeline=MM._with_pipeline,
        enable_input_streaming=MM._enable_input_streaming,
    )
    return handle.descriptor


def _blas_tensors_handle(MM: Matmul):
    return _blas_handle(MM, execute_api="tensors")


def _blas_device_pipeline_handle(pipeline: DevicePipeline):
    MM_descriptor = _blas_tensors_handle(pipeline.mm)
    return generate_device_pipeline(
        MM_descriptor,
        pipeline.pipeline_depth,
        NP_TYPES_TO_MATHDX_TYPES[pipeline.mm.a_value_type],
        NP_TYPES_TO_MATHDX_TYPES[pipeline.mm.b_value_type],
        pipeline._a_view.shape,
        pipeline._b_view.shape,
        pipeline.a_strides,
        pipeline.b_strides,
    ).descriptor


def _blas_tile_pipeline_handle(pipeline: TilePipeline):
    MM_descriptor = _blas_tensors_handle(pipeline.device_pipeline.mm)
    device_pipeline_descriptor = _blas_device_pipeline_handle(pipeline.device_pipeline)
    h = generate_tile_pipeline(MM_descriptor, device_pipeline_descriptor)
    return h.descriptor


def _parse_layout(layout: str) -> tuple[bool, bool, str, str]:
    """Parse layout string to extract tensor type and memory type.

    Returns: tuple of (suggest, accumulator, memory, tensor)
        suggest: bool, True if the layout is a suggested layout
        accumulator: bool, True if the layout is an accumulator
        memory: str, memory type ('s' for shared, 'g' for global,
            'r' for register, '' for accumulator)
        tensor: str, tensor type ('a', 'b', 'c')
    """
    # extracting tensor type from layout
    pattern = re.compile(r"^(?:(suggest|get)_)?(layout|accumulator)_(?:([srg])mem_)?([abc])$")

    match = pattern.match(layout)

    assert match is not None

    suggest, layout_type, memory, tensor = match.group(1, 2, 3, 4)

    return suggest == "suggest", layout_type == "accumulator", memory, tensor


class _BaseBlasLayout(OpaqueLayout):
    _uid: int
    _logical_size: int
    _storage_bytes: int
    _alignment_bytes: int

    _MM: Matmul

    def __init__(self, MM: Matmul, shape: tuple[int, ...], strides: tuple[int, ...], dtype: numpy.number):
        super().__init__(shape, strides, dtype)
        self._MM = MM

    @abstractmethod
    def _get_descriptor(self) -> DescriptorWrapper:
        pass

    def _init_traits(self):
        d = self._get_descriptor()
        self._uid, self._logical_size, self._storage_bytes, self._alignment_bytes = get_tensor_traits(d.descriptor)

    @property
    def MM(self) -> Matmul:
        return self._MM

    @property
    def uid(self) -> int:
        return self._uid

    @property
    def size(self) -> int:
        return self._logical_size

    @property
    def storage_bytes(self) -> int:
        return self._storage_bytes

    @cached_property
    def cosize(self) -> int:
        assert self._storage_bytes % numpy.dtype(self._dtype).itemsize == 0
        return self._storage_bytes // numpy.dtype(self._dtype).itemsize

    @property
    def alignment(self) -> int:
        return self._alignment_bytes


class _BlasMatmulLayout(_BaseBlasLayout):
    """BlasLayout for the OpaqueTensor"""

    _layout: str
    _tensor_type: str
    _tensor_index: int
    _accumulator: bool
    _memory_space: str
    _tensor: str

    _default_ld: int | None

    def _get_descriptor(self) -> DescriptorWrapper:
        return generate_tensor(_blas_tensors_handle(self._MM), self._tensor_type)

    def __init__(self, MM: Matmul, layout: str, leading_dimension: int | None = None):
        if not isinstance(MM, Matmul):
            raise ValueError("MM should be an instance of Matmul")

        self._default_ld = leading_dimension
        self._suggested, self._accumulator, memory, tensor = _parse_layout(layout)
        self._tensor_index = ["a", "b", "c"].index(tensor)

        if self._accumulator:
            tensor_type = f"accumulator_{tensor}"
        else:
            tensor_type = f"{memory}mem_{tensor}"

        if self._suggested:
            tensor_type = "suggested_" + tensor_type

        self._tensor_type = tensor_type

        # Inheritance support
        if hasattr(self, "_dtype") and self._dtype is not None:
            dtype = self._dtype
        else:
            dtype = MM._traits.value_types[self._tensor_index]
        itemsize = numpy.dtype(dtype).itemsize

        self._MM = MM

        if memory == "g":
            self._uid = -1
            self._logical_size = MM._abc_sizes[self._tensor_index]
            self._storage_bytes = self._logical_size * itemsize
            # TODO: should we take it as an argument?
            self._alignment_bytes = itemsize

            shape: tuple[int, ...] = tuple((MM.a_dim, MM.b_dim, MM.c_dim)[self._tensor_index])
            strides: tuple[int, ...] = (_LIBMATHDX_RUNTIME, 1)
        else:
            self._init_traits()
            shape, strides = (self.size,), (1,)
        assert self._storage_bytes % itemsize == 0

        self._memory_space = memory
        self._layout = layout
        self._tensor_type = tensor_type

        super().__init__(MM, dtype=dtype, shape=shape, strides=strides)

    @property
    def suggested(self) -> bool:
        return self._suggested

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def accumulator(self) -> bool:
        return self._accumulator

    @property
    def tensor_type(self) -> str:
        return self._tensor_type

    @property
    def tensor_index(self) -> int:
        """Tensor index is 0 for A, 1 for B and 2 for C."""
        return self._tensor_index

    @property
    def memory_space(self) -> str:
        """Memory space is 's' for shared, 'g' for global, 'r' for register,
        '' for accumulator."""
        return self._memory_space

    @property
    def default_ld(self) -> int | None:
        """Default leading dimension if provided during layout creation.
        Only available for gmem layouts created on the host side.
        Strides will be set to (_LIBMATHDX_RUNTIME,1).
        """
        return self._default_ld


class _BlasMatmulLikeLayout(_BlasMatmulLayout):
    """BlasLayout for the OpaqueTensor created with make_fragment_like"""

    _dtype_orig: numpy.number

    def __init__(self, MM: Matmul, layout: str, dtype: numpy.number, leading_dimension: int | None = None):
        self._dtype = dtype
        super().__init__(MM, layout, leading_dimension)
        self._dtype_orig = MM._traits.value_types[self._tensor_index]

    def _get_descriptor(self) -> DescriptorWrapper:
        mm_handle = _blas_tensors_handle(self._MM)
        src_tensor = generate_tensor(mm_handle, self._tensor_type)
        dst_tensor = generate_tensor_like(mm_handle, src_tensor.descriptor, self._dtype)

        return dst_tensor

    @property
    def dtype_orig(self) -> numpy.number:
        """Original dtype of the tensor in the Matmul object."""
        return self._dtype_orig


def compile_blas_copy(
    src_tensor: _BlasMatmulLayout,
    dst_tensor: _BlasMatmulLayout,
    code_type: CodeType,
    alignment: int | None = None,
):
    """
    Compiles the device function that copies data between two tensors to LTO-IR for the
    given code type.

    The device function wraps the cuBLASDx C++ ``copy`` function (see
    :cublasdx_doc:`api/other_tensors.html#cooperative-global-shared-copying`) when both
    tensors are in global or shared memory, and ``copy_fragment`` (see
    :cublasdx_doc:`api/other_tensors.html#copying-registers-tensors`) when one of them is
    a register fragment. It has the signature ``void symbol(T src, T dst)``. A copy
    between global and shared memory is cooperative: all threads of the block must call
    it, and the threads must be synchronized before ``dst`` is read, as done by
    :py:func:`nvmath.device.copy_wait`.

    ``T`` is the opaque tensor struct of the corresponding layout, passed by value; see
    :ref:`device-api-opaque-tensors` for its definition and the rules for declaring the
    device function.

    This is the device function behind :py:func:`nvmath.device.copy` and
    :py:func:`nvmath.device.copy_fragment`.

    Args:
        src_tensor (Layout): The layout of the source tensor, returned by one of the
            ``get_layout_*`` or ``suggest_layout_*`` methods of :py:class:`Matmul`.

        dst_tensor (Layout): The layout of the destination tensor, returned by one of the
            ``get_layout_*`` or ``suggest_layout_*`` methods of :py:class:`Matmul`.

        code_type (CodeType): The target code type, an instance of
            :py:class:`nvmath.device.CodeType`.

        alignment (int, optional): Currently has no effect on the generated code.

    Returns:
        A tuple of the compiled :py:class:`nvmath.device.Code` and the ``extern "C"``
        symbol name of the device function.
    """
    check_code_type(code_type, "cuBLASDx")
    assert src_tensor._MM is not None
    assert dst_tensor._MM is not None

    src_MM_descriptor = _blas_tensors_handle(src_tensor._MM)
    src_tensor_descriptor = src_tensor._get_descriptor()
    dst_tensor_descriptor = dst_tensor._get_descriptor()

    return get_function_code(
        src_MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.COPY,
        [src_tensor_descriptor.descriptor, dst_tensor_descriptor.descriptor],
        code_type,
    )


def compile_blas_clear(
    tensor: _BlasMatmulLayout,
    code_type: CodeType,
):
    """
    Compiles the device function that zeros a tensor to LTO-IR for the given code type.

    The device function wraps the cuBLASDx C++ ``clear`` function (see
    :cublasdx_doc:`api/other_tensors.html#imported-tensor-utilities`) and has the
    signature ``void symbol(T tensor)``.

    ``T`` is the opaque tensor struct of the corresponding layout, passed by value; see
    :ref:`device-api-opaque-tensors` for its definition and the rules for declaring the
    device function.

    This is the device function behind :py:func:`nvmath.device.clear`.

    Args:
        tensor (Layout): The layout of the tensor, returned by one of the ``get_layout_*``
            or ``suggest_layout_*`` methods of :py:class:`Matmul`.

        code_type (CodeType): The target code type, an instance of
            :py:class:`nvmath.device.CodeType`.

    Returns:
        A tuple of the compiled :py:class:`nvmath.device.Code` and the ``extern "C"``
        symbol name of the device function.
    """
    check_code_type(code_type, "cuBLASDx")
    assert tensor._MM is not None

    MM = tensor._MM

    handle = _blas_tensors_handle(MM)
    tensor_handler = tensor._get_descriptor()

    return get_function_code(handle, mathdx.CublasdxDeviceFunctionType.CLEAR, [tensor_handler.descriptor], code_type)


def compile_blas_axpby(
    x_tensor: _BlasMatmulLayout,
    y_tensor: _BlasMatmulLayout,
    code_type: CodeType,
):
    """
    Compiles the device function that computes ``y = alpha * x + beta * y`` to LTO-IR for
    the given code type.

    The device function wraps the cuBLASDx C++ ``axpby`` function (see
    :cublasdx_doc:`api/other_tensors.html#imported-tensor-utilities`) and has the
    signature ``void symbol(X* alpha, T x, Y* beta, T y)``, where ``X`` and ``Y`` are the
    C++ value types of ``x`` and ``y``, and ``alpha`` and ``beta`` point to the scalars.
    ``x`` and ``y`` must be register fragments of the same :py:class:`Matmul`.

    ``T`` is the opaque tensor struct of the corresponding layout, passed by value; see
    :ref:`device-api-opaque-tensors` for its definition and the rules for declaring the
    device function.

    This is the device function behind :py:func:`nvmath.device.axpby`.

    Args:
        x_tensor (Layout): The layout of the ``x`` register fragment, such as
            :py:meth:`Matmul.suggest_layout_rmem_c` or :py:meth:`Matmul.get_layout_rmem_c`.

        y_tensor (Layout): The layout of the ``y`` register fragment, from the same
            :py:class:`Matmul` as ``x_tensor``.

        code_type (CodeType): The target code type, an instance of
            :py:class:`nvmath.device.CodeType`.

    Returns:
        A tuple of the compiled :py:class:`nvmath.device.Code` and the ``extern "C"``
        symbol name of the device function.
    """
    check_code_type(code_type, "cuBLASDx")
    assert x_tensor._MM == y_tensor._MM
    assert x_tensor._MM is not None

    MM = x_tensor._MM

    handle = _blas_tensors_handle(MM)
    x_handler = x_tensor._get_descriptor()
    y_handler = y_tensor._get_descriptor()

    return get_function_code(
        handle, mathdx.CublasdxDeviceFunctionType.AXPBY, [x_handler.descriptor, y_handler.descriptor], code_type
    )


def _compile_blas_partitioner_function(
    MM: Matmul,
    code_type: CodeType,
    function: mathdx.CublasdxDeviceFunctionType,
    accumulator: Layout | None,
):
    """With libmathdx >= 0.4.2 the method is called on the accumulator instance passed as
    the first argument. Older libmathdx only accepts an rmem tensor and builds a fresh
    accumulator of the same kind, so the generated function takes no accumulator
    argument.

    Without ``accumulator`` (deprecated) the function is built from the suggested rmem C
    tensor and takes no accumulator argument on any libmathdx version, as in
    nvmath-python 1.0."""
    check_code_type(code_type, "cuBLASDx")

    if accumulator is None:
        warn(
            "Compiling cuBLASDx partitioner functions without an accumulator layout is "
            "deprecated and may be removed in future versions. Pass the layout of the "
            "accumulator the function is called on.",
            category=DeprecationWarning,
            stacklevel=3,
        )
        accumulator = _BlasMatmulLayout(MM, "suggest_layout_rmem_c")
    else:
        assert isinstance(accumulator, _BlasMatmulLayout)
        assert accumulator.accumulator
        if not _PARTITIONER_TAKES_ACCUMULATOR:
            accumulator = _BlasMatmulLayout(MM, "suggest_layout_rmem_c" if accumulator.suggested else "get_layout_rmem_c")

    handle = _blas_tensors_handle(MM)
    tensor_descriptor = accumulator._get_descriptor().descriptor

    return get_function_code(handle, function, [tensor_descriptor], code_type)


def compile_blas_map_idx2crd_partitioner(
    MM: Matmul,
    code_type: CodeType,
    accumulator: Layout | None = None,
):
    return _compile_blas_partitioner_function(
        MM,
        code_type,
        mathdx.CublasdxDeviceFunctionType.MAP_IDX2CRD_PARTITIONER,
        accumulator,
    )


def compile_blas_is_thread_active(
    MM: Matmul,
    code_type: CodeType,
    accumulator: Layout | None = None,
):
    return _compile_blas_partitioner_function(
        MM,
        code_type,
        mathdx.CublasdxDeviceFunctionType.IS_THREAD_ACTIVE,
        accumulator,
    )


def compile_blas_is_predicated(
    MM: Matmul,
    code_type: CodeType,
    accumulator: Layout | None = None,
):
    return _compile_blas_partitioner_function(
        MM,
        code_type,
        mathdx.CublasdxDeviceFunctionType.IS_PREDICATED,
        accumulator,
    )


def compile_blas_is_index_in_bounds(
    MM: Matmul,
    code_type: CodeType,
    accumulator: Layout | None = None,
):
    return _compile_blas_partitioner_function(
        MM,
        code_type,
        mathdx.CublasdxDeviceFunctionType.IS_INDEX_IN_BOUNDS,
        accumulator,
    )


def compile_blas_device_pipeline_destroy(
    pipeline: DevicePipeline,
    code_type: CodeType,
) -> tuple[Code, str]:
    assert isinstance(pipeline, DevicePipeline)

    MM_descriptor = _blas_tensors_handle(pipeline.mm)
    pipeline_descriptor = _blas_device_pipeline_handle(pipeline)

    code, symbol = generate_function_with_pipelines_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.DESTROY,
        (),
        (pipeline_descriptor,),
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def compile_blas_tile_pipeline_init(
    pipeline: TilePipeline,
    code_type: CodeType,
):
    assert isinstance(pipeline, TilePipeline)
    assert isinstance(code_type, CodeType)

    MM_descriptor = _blas_tensors_handle(pipeline.device_pipeline.mm)
    pipeline_descriptor = _blas_tile_pipeline_handle(pipeline)

    code, symbol = generate_function_with_pipelines_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.CREATE,
        (),
        (pipeline_descriptor,),
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def compile_blas_device_pipeline_reset_tile(
    device_pipeline: DevicePipeline,
    tile_pipeline: TilePipeline,
    code_type: CodeType,
):
    assert isinstance(device_pipeline, DevicePipeline)
    assert isinstance(tile_pipeline, TilePipeline)
    assert isinstance(code_type, CodeType)

    MM_descriptor = _blas_tensors_handle(tile_pipeline.device_pipeline.mm)
    tile_pipeline_descriptor = _blas_tile_pipeline_handle(tile_pipeline)
    device_pipeline_descriptor = _blas_device_pipeline_handle(device_pipeline)

    code, symbol = generate_function_with_pipelines_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.RESET,
        (),
        (device_pipeline_descriptor, tile_pipeline_descriptor),
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def compile_blas_tile_pipeline_destroy(
    pipeline: TilePipeline,
    code_type: CodeType,
):
    assert isinstance(pipeline, TilePipeline)
    assert isinstance(code_type, CodeType)

    MM_descriptor = _blas_tensors_handle(pipeline.device_pipeline.mm)
    pipeline_descriptor = _blas_tile_pipeline_handle(pipeline)

    code, symbol = generate_function_with_pipelines_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.DESTROY,
        (),
        (pipeline_descriptor,),
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def compile_blas_accumulator_init(
    layout: Layout,
    code_type: CodeType,
):
    assert isinstance(layout, _BlasMatmulLayout)
    assert layout.accumulator
    assert isinstance(code_type, CodeType)

    MM_descriptor = _blas_tensors_handle(layout._MM)
    opaque_tensor_descriptor = layout._get_descriptor()

    code, symbol = generate_function_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.CREATE,
        [opaque_tensor_descriptor.descriptor],
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def compile_blas_tile_pipeline_accumulator_init(
    pipeline: TilePipeline,
    accumulator: Layout,
    code_type: CodeType,
):
    assert isinstance(accumulator, _BlasMatmulLayout)
    assert accumulator.accumulator
    assert isinstance(code_type, CodeType)

    MM_descriptor = _blas_tensors_handle(pipeline.device_pipeline.mm)
    tile_pipeline_descriptor = _blas_tile_pipeline_handle(pipeline)
    tensor_descriptor = accumulator._get_descriptor().descriptor

    code, symbol = generate_function_with_pipelines_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.CREATE,
        (tensor_descriptor,),
        (tile_pipeline_descriptor,),
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def compile_blas_tile_pipeline_copy(
    pipeline: TilePipeline,
    src_tensor: Layout,
    dst_tensor: Layout,
    code_type: CodeType,
):
    """Compiles an rmem <-> gmem/smem fragment copy partitioned by the tile pipeline's
    accumulator, which pipelined Matmul requires instead of the BLAS partitioner."""
    assert isinstance(src_tensor, _BlasMatmulLayout)
    assert isinstance(dst_tensor, _BlasMatmulLayout)
    assert isinstance(code_type, CodeType)

    MM_descriptor = _blas_tensors_handle(pipeline.device_pipeline.mm)
    tile_pipeline_descriptor = _blas_tile_pipeline_handle(pipeline)

    code, symbol = generate_function_with_pipelines_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.COPY,
        (src_tensor._get_descriptor().descriptor, dst_tensor._get_descriptor().descriptor),
        (tile_pipeline_descriptor,),
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def compile_blas_accumulator_finish_accumulation(
    layout: Layout,
    code_type: CodeType,
):
    assert isinstance(layout, _BlasMatmulLayout)
    assert layout.accumulator
    assert isinstance(code_type, CodeType)

    MM_descriptor = _blas_tensors_handle(layout._MM)
    opaque_tensor_descriptor = layout._get_descriptor()

    code, symbol = generate_function_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.FINISH_ACCUMULATION,
        [opaque_tensor_descriptor.descriptor],
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol


def compile_blas_tile_pipeline_execute(
    pipeline: TilePipeline,
    accumulator: Layout,
    code_type: CodeType,
):
    assert isinstance(accumulator, _BlasMatmulLayout)
    assert accumulator.accumulator
    assert isinstance(code_type, CodeType)

    MM_descriptor = _blas_tensors_handle(pipeline.device_pipeline.mm)
    tile_pipeline_descriptor = _blas_tile_pipeline_handle(pipeline)
    tensor_descriptor = accumulator._get_descriptor().descriptor

    code, symbol = generate_function_with_pipelines_code(
        MM_descriptor,
        mathdx.CublasdxDeviceFunctionType.EXECUTE,
        (tensor_descriptor,),
        (tile_pipeline_descriptor,),
        code_type.cc,
    )

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    lto = Code(code_type, isa_version, lto_fn)

    return lto, symbol
