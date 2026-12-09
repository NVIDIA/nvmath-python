# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["MatmulComputeType", "Matmul", "matmul"]

import copy
import logging
import math
import os
import typing
from collections import defaultdict, namedtuple
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
from cuda.core import Device

import nvmath.distributed
from nvmath import memory
from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal._strides_helpers import compute_strides
from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes
from nvmath._internal.layout import is_contiguous_and_dense
from nvmath._internal.stream.resolution import StatefulCudaStreamResolver, create_stream_resolver_for_stateful_api
from nvmath._internal.utils import check_no_lazy_conjugation, lazy_conjugation_error
from nvmath._internal.workspace import Workspace, get_pinned_memory_resource
from nvmath._utils import CudaDataType
from nvmath.bindings import (
    cublas,
    cublasMp,  # type: ignore
)
from nvmath.distributed._internal import tensor_wrapper
from nvmath.distributed._internal.tensor_ifc import DistributedTensor
from nvmath.distributed.distribution import BlockCyclic, ConvertDistributionError, Distribution, ProcessGrid
from nvmath.distributed.linalg._internal import matmul_desc_ifc
from nvmath.distributed.linalg._internal.epilog_protocol import (
    EPILOG_INPUT_HANDLERS_MAP,
    EPILOG_MINIMUM_VERSIONS_MAP,
    EPILOG_OUTPUT_HANDLERS_MAP,
    EpilogOutputHandler,
)
from nvmath.distributed.linalg.advanced import MatmulEpilog, _configuration
from nvmath.internal import typemaps, utils
from nvmath.linalg._internal.typemaps import (
    COMPUTE_TYPE_TO_DEFAULT_SCALE_TYPE,
    NAMES_TO_DEFAULT_COMPUTE_TYPE,
    NAMES_TO_DEFAULT_SCALE_TYPE,
    SCALE_TYPE_TO_DEFAULT_COMPUTE_TYPE,
    SUPPORTED_TYPES,
)

from ._configuration import MatmulOptions, matrix_qualifiers_dtype

MatmulComputeType = cublas.ComputeType

EpilogInputTraits = namedtuple("EpilogInputTraits", ["dtype", "extents", "strides"])


@dataclass
class MatrixLayout:
    """An internal data class for capturing the local tensor layout."""

    shape: Sequence[int]
    strides: Sequence[int]
    is_transpose: bool = False
    is_conjugate: bool = False  # Used to support is_conjugate via conjugate_transpose.


@dataclass
class MMTraits:
    """An internal data class for capturing the matrix multiplication traits. The
    result traits are captured separately, because we need to wait for the
    epilog to be provided.

    Note: For FP4, these are logical sizes (packed dimension is unpacked).
    """

    M: int  # global matrix size M
    N: int  # global matrix size N
    K: int  # global matrix size K
    a_layout: MatrixLayout  # local
    b_layout: MatrixLayout  # local
    c_layout: MatrixLayout | None  # local
    d_layout: MatrixLayout | None  # local
    # NOTE: cuBLASMp doesn't support batched matmul so batch size is currently always 0.
    batch_count: int = 0
    batch_shape: Sequence[int] = field(default_factory=list)
    batch_axis_order: Sequence[int] = field(default_factory=list)


@dataclass
class _ProblemSpec:
    """This is used in a custom reduction to check that the Matmul problem specification
    is consistent across processes, and to infer global information (e.g. global shape
    of distributed matrices)."""

    @dataclass
    class Options:
        """
        This is used for _ProblemSpec instead of MatmulOptions because it's going
        to be serialized as part of the custom reduction of the _ProblemSpec, and
        we want to control which fields are included (for example we don't need
        the logger).
        """

        def __init__(self, options: MatmulOptions):
            self.inplace = options.inplace
            self.compute_type = options.compute_type
            self.scale_type = options.scale_type
            self.result_type = options.result_type
            self.result_amax = options.result_amax
            self.block_scaling = options.block_scaling
            self.blocking = options.blocking

        inplace: bool = False
        compute_type: int | None = None
        scale_type: int | None = None
        result_type: int | None = None
        result_amax: bool = False
        block_scaling: bool = False
        blocking: Literal[True, "auto"] = "auto"

    shapes: list[list[int]]  # shape of each operand
    is_F: list[bool]  # Is F memory layout (of each operand)
    operand_dtypes: list[str]  # dtype of each operand
    packages: list[Literal["numpy", "cupy", "torch"]]  # package of each operand
    memory_spaces: list[Literal["cuda", "cpu"]]  # memory space of each operand
    distributions: list[Distribution]  # distribution of A, B and C/D
    options: Options  # Matmul options
    device_ids: list[int | Literal["cpu"]]  # device_id of each operand
    compute_capability: tuple[int, ...]  # compute capability of the execution space device
    alpha: float
    beta: float
    qualifiers: np.ndarray
    nranks: int
    rank: int  # only valid if is_leaf=True
    lib_version: int
    b_min_size: int  # minimum number of local elements in B
    b_max_size: int  # maximum number of local elements in B

    # is_leaf=True means that this is the _ProblemSpec of a process before reducing
    # with that of another process.
    is_leaf: bool = True


def _problem_spec_reducer(p1: _ProblemSpec | Exception, p2: _ProblemSpec | Exception):
    # NOTE: This is a reduction function used as part of ProcessGroup.allreduce_object()
    # and *must NOT* raise exceptions. The mpi4py `allreduce` implementation doesn't
    # propagate exceptions to all processes and can deadlock. Instead, exceptions are
    # propagated explicitly inside this function by *returning* them, and the
    # `allreduce_object` caller on each process must check if the result is an
    # Exception and then raise it.
    try:
        if isinstance(p1, Exception):
            return p1  # propagate exception

        if isinstance(p2, Exception):
            return p2  # propagate exception

        if not (p1.lib_version == p2.lib_version >= 800):
            return ValueError("cublasMp >= 0.8.0 required")

        num_operands = len(p1.operand_dtypes)
        if num_operands != len(p2.operand_dtypes):
            return ValueError("The number of operands doesn't match across processes")

        if num_operands not in (2, 3):
            return ValueError("The number of operands must be 2 or 3")

        def check_dtype(dtype, operand_name: str):
            if dtype not in SUPPORTED_TYPES:
                raise ValueError(f"The dtype of operand {operand_name} ({dtype}) is not supported.")

        operand_name = "ABC"

        for i in range(num_operands):
            if p1.operand_dtypes[i] != p2.operand_dtypes[i]:
                return ValueError(
                    f"Operand {operand_name[i]} dtype does not match across processes: "
                    f"{p1.operand_dtypes[i]} != {p2.operand_dtypes[i]}"
                )
            check_dtype(p1.operand_dtypes[i], operand_name[i])

        def _check_extents(shape: list[int], name: str):
            if len(shape) > 2:
                raise ValueError("Batched matmul is not supported")
            if name == "C" and len(shape) != 2:
                raise ValueError(
                    "In order to avoid broadcasting behavior ambiguity, `c` must be 2-D. "
                    "Use a singleton dimension to convert your input array to 2-D."
                )
            # TODO: allow broadcasting A and B if 1D.
            if len(shape) != 2:
                raise ValueError("Operands must be two-dimensional")
            if any(e <= 0 for e in shape):
                message = (
                    f"The specified extents {shape} for operand {name} are not valid. The extents must be strictly positive. "
                )
                raise ValueError(message)

        for p in (p1, p2):
            if p.is_leaf:
                for i in range(num_operands):
                    _check_extents(p.shapes[i], operand_name[i])

                if len(set(p.packages)) != 1:
                    return ValueError(
                        f"The operands on process {p.rank} don't belong to the same package: got operand packages {p.packages}"
                    )

                if len(set(p.memory_spaces)) != 1:
                    return ValueError(
                        f"The operands on process {p.rank} are not in the same memory space: got "
                        f"operand memory spaces {p.memory_spaces}"
                    )

                if len(set(p.device_ids)) != 1:
                    return ValueError(
                        f"The operands on process {p.rank} are not on the same device: got operand device IDs {p.device_ids}"
                    )

                input_type_width = typemaps.NAME_TO_DATA_WIDTH[p.operand_dtypes[0]]
                if input_type_width <= 8 and p.options.block_scaling and p.compute_capability < (10, 0):
                    microscaling_format = "MXFP8" if input_type_width == 8 else "NVFP4"
                    return RuntimeError(
                        f"{microscaling_format} requires a device with compute capability 10.0 or higher "
                        "(Blackwell or newer architecture). The compute capability of "
                        f"process {p.rank}'s device is {p.compute_capability}"
                    )
                if input_type_width == 8 and p.compute_capability < (8, 9):
                    return RuntimeError(
                        "FP8 requires a device with compute capability 8.9 or higher "
                        "(Ada, Hopper, Blackwell or newer architecture). The compute "
                        f"capability of process {p.rank}'s device is {p.compute_capability}"
                    )

                p.qualifiers = p.qualifiers if p.qualifiers is not None else np.zeros((3,), dtype=matrix_qualifiers_dtype)
                if (
                    not isinstance(p.qualifiers, np.ndarray)
                    or p.qualifiers.dtype != matrix_qualifiers_dtype
                    or p.qualifiers.shape != (3,)
                ):
                    return ValueError(
                        "The qualifiers must be specified as a NumPy array of length 3 "
                        "corresponding to the operands A, B, and C of type "
                        "'matrix_qualifiers_dtype'."
                    )

        if p1.options != p2.options:
            return ValueError(f"options are inconsistent across processes: {p1.options} != {p2.options}")

        a_is_fp4 = p1.operand_dtypes[0] == "float4_e2m1fn_x2"
        b_is_fp4 = p1.operand_dtypes[1] == "float4_e2m1fn_x2"
        if a_is_fp4 != b_is_fp4:
            return ValueError(
                f"Mixed FP4/non-FP4 A/B operands are not supported. "
                f"Got A dtype={p1.operand_dtypes[0]}, B dtype={p1.operand_dtypes[1]}. "
                f"Both A and B operands must be float4_e2m1fn_x2 or neither."
            )

        if a_is_fp4 and not p1.options.block_scaling:
            return ValueError(
                f"When using FP4 (float4_e2m1fn_x2) A, B operands, block_scaling=True is required. "
                f"Got block_scaling={p1.options.block_scaling}."
            )

        for i in range(num_operands):
            if len(p1.shapes[i]) != len(p2.shapes[i]):
                return ValueError(f"The number of dimensions of the operand {operand_name[i]} is inconsistent across processes")

        if p1.packages[0] != p2.packages[0]:
            return ValueError("operands don't belong to the same package on all processes")

        if p1.memory_spaces[0] != p2.memory_spaces[0]:
            return ValueError('operands are not in the same memory space ("cpu", "cuda") on all processes')

        if p1.alpha != p2.alpha:
            return ValueError(f"alpha does not match across processes: {p1.alpha} != {p2.alpha}")

        if p1.beta != p2.beta:
            return ValueError(f"beta does not match across processes: {p1.beta} != {p2.beta}")

        if not np.array_equal(p1.qualifiers, p2.qualifiers):
            return ValueError("The qualifiers don't match across processes")

        if len(p1.distributions) != 3 or len(p2.distributions) != 3:
            return ValueError("Must provide distributions for A, B and C/D")

        p1.b_min_size = min(p1.b_min_size, p2.b_min_size)
        p1.b_max_size = max(p1.b_max_size, p2.b_max_size)

        for p in (p1, p2):
            if p.is_leaf:
                for i in range(num_operands):
                    p.distributions[i]._global_shape_reduction_prologue(p.rank, p.shapes[i])

                for i, distribution in enumerate(p.distributions):
                    if distribution.replication_factor > 1:
                        operand = operand_name[i] if i < 2 else "output"
                        return ValueError(
                            f"Operand distribution with replication_factor > 1 is not "
                            f"supported for distributed matrix multiplication, but operand "
                            f"{operand} distribution has replication factor "
                            f"{p.distributions[i].replication_factor}."
                        )

        # Determine the memory layout shared by all processes.
        for i in range(num_operands):
            p1.is_F[i] &= p2.is_F[i]
            if not p1.is_F[i]:
                return ValueError(f"Operand {operand_name[i]} doesn't have column-major (Fortran) memory layout")

        # Calculate global shape based on process grid.
        for i in range(num_operands):
            p1.distributions[i]._global_shape_reduction(p2.distributions[i])

    except Exception as e:
        return e
    p1.is_leaf = False
    return p1


SHARED_MM_DOCUMENTATION = utils.COMMON_SHARED_DOC_MAP.copy()
SHARED_MM_DOCUMENTATION.update(
    {
        "a": """\
A distributed tensor representing the first operand to the matrix multiplication (see `Semantics`_).
The currently supported types are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and
:class:`torch.Tensor`.""".replace("\n", " "),
        #
        "b": """\
A distributed tensor representing the second operand to the matrix multiplication (see `Semantics`_).
The currently supported types are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and
:class:`torch.Tensor`.""".replace("\n", " "),
        #
        "c": """\
(Optional) A distributed tensor representing the operand to add to the matrix multiplication
result (see `Semantics`_). The currently supported types are :class:`numpy.ndarray`,
:class:`cupy.ndarray`, and :class:`torch.Tensor`.""".replace("\n", " "),
        #
        "distributions": """\
Sequence specifying the distribution across processes of matrices `a`, `b` and `c`/`d`. The distribution needs to
be BlockCyclic or compatible.""".replace("\n", " "),
        #
        "alpha": """\
The scale factor for the matrix multiplication term as a real or complex number. The default is
:math:`1.0`.""".replace("\n", " "),
        #
        "beta": """\
The scale factor for the matrix addition term as a real or complex number. A value for `beta` must be provided if
operand `c` is specified.""".replace("\n", " "),
        #
        "quantization_scales": """\
Specify scale factors for the matrix multiplication as a :class:`~nvmath.distributed.linalg.advanced.MatmulQuantizationScales`
object. Alternatively, a `dict` containing the parameters for the
:class:`~nvmath.distributed.linalg.advanced.MatmulQuantizationScales`
constructor can also be provided. The scale factors can be provided as scalars or tensors.
If a scale factor is provided as a tensor, it must be from the same package and on the same
memory space (CPU or GPU device) as the operands of the matmul.
If a scale factor is provided as a scalar, and the execution space is GPU,
a CPU->GPU copy is inevitable. To avoid this copy, provide
the quantization scale as one-element array on the GPU.
Allowed and required only for narrow-precision (FP8 and lower) operations.""".replace("\n", " "),
        #
        "epilog": """\
Specify an epilog :math:`\\mathcal{F}` as an object of type :class:`MatmulEpilog` to apply to the result of the matrix
multiplication: :math:`\\mathcal{F}(\\alpha a @ b + \\beta c)`. The default is no epilog. See `cuBLASMp documentation
<https://docs.nvidia.com/cuda/cublasmp/usage/types.html#cublasmpmatmulepilogue-t>`_ for the list of
available epilogs.""".replace("\n", " "),
        #
        "epilog_inputs": """\
Specify the additional inputs as a dictionary keyed by epilog input name. Pass epilog
inputs as tensors from the same package and memory space as the operands. For a
narrow-precision auxiliary output with ``block_scaling=False``, ``aux_quantization_scale``
also accepts a Python ``int`` or ``float``. An exception lists any missing required epilog
inputs. Some epilogs use inputs generated by other epilogs. For example, the input for
:class:`MatmulEpilog.DRELU` can be generated by matrix multiplication with the same
operands using :class:`MatmulEpilog.RELU_AUX`. """.replace("\n", " "),
        #
        "qualifiers": """\
Specify the matrix qualifiers as a :class:`numpy.ndarray` of
:class:`~nvmath.distributed.linalg.advanced.matrix_qualifiers_dtype` objects of length 3
corresponding to the operands `a`, `b`, and `c`. See
:ref:`matrix-tensor-qualifiers` for the motivation behind qualifiers.""".replace("\n", " "),
        #
        "options": """\
Specify options for the matrix multiplication as a
:class:`~nvmath.distributed.linalg.advanced.MatmulOptions` object. Alternatively, a `dict` containing
the parameters for the ``MatmulOptions`` constructor can also be provided. If not specified, the
value will be set to the default-constructed ``MatmulOptions`` object.""".replace("\n", " "),
        #
        "preferences": """\
This parameter specifies the preferences for planning as a :class:`MatmulPlanPreferences` object. Alternatively, a
dictionary containing the parameters for the :class:`MatmulPlanPreferences` constructor can also be provided. If not
specified, the value will be set to the default-constructed :class:`MatmulPlanPreferences` object.
""".replace("\n", " "),
        #
        "result": """\
The result of the specified matrix multiplication (epilog applied), which remains on the same device and belongs to the
same package as the input operands. If an epilog (like :attr:`nvmath.distributed.linalg.advanced.MatmulEpilog.RELU_AUX`) that
results in extra output is used, or an extra output is requested (for example by setting
:attr:`~nvmath.distributed.linalg.advanced.MatmulOptions.result_amax` option in ``options`` argument),
a tuple is returned with the first element being the matrix multiplication result (epilog applied) and the second element
being the auxiliary output provided as a `dict`. """.replace("\n", " "),
        #
        "narrow_precision": """\

        .. _narrow_precision:

        Matrix multiplication with narrow-precision operands is supported, in FP8, MXFP8, and NVFP4 formats.

        **FP8 and MXFP8**

        FP8 and MXFP8 use ``float8_e4m3fn`` or ``float8_e5m2`` data types. The difference is the scaling mode:
        FP8 (``block_scaling=False``) uses per-tensor scaling where a single scalar scale is applied to each operand;
        MXFP8 (``block_scaling=True``) uses microscaling with 32-element blocks arranged in 128x128 tiles.

        .. note::

            **FP8 requires a device with compute capability 8.9 or higher** (Ada, Hopper, Blackwell or newer architecture).
            **MXFP8 requires a device with compute capability 10.0 or higher** (Blackwell or newer architecture).
            Please refer to the `compute capability table <https://developer.nvidia.com/cuda-gpus>`_
            to check the compute capability of your device.

        For FP8 operations:

        * For each operand a scaling factor needs to be specified via ``quantization_scales`` argument.
        * Maximum absolute value of the result (amax) can be requested via
          :attr:`~nvmath.distributed.linalg.advanced.MatmulOptions.result_amax` option in ``options`` argument.
        * Custom result type (both FP8 and non-FP8) can be requested via
          :attr:`~nvmath.distributed.linalg.advanced.MatmulOptions.result_type` option in ``options`` argument.

        For MXFP8 operations:

        * :attr:`~nvmath.distributed.linalg.advanced.MatmulOptions.block_scaling` option must be set to ``True`` and
          block scaling factors need to be specified via ``quantization_scales`` argument.
          Utilities in :mod:`nvmath.linalg.advanced.helpers.matmul` can be used to create and modify
          block scaling factors, see e.g. :func:`~nvmath.linalg.advanced.helpers.matmul.create_mxfp8_scale`.
        * When the result type is a narrow-precision data type, the auxiliary output ``"d_out_scale"``
          will be returned containing the scales used for result quantization.

        *Layout Requirements*

        Due to the requirements of narrow-precision GEMM kernels, the contracting dimension
        K must be contiguous (stride-1) for both operands. The following layout constraints
        apply to both FP8 and MXFP8:

        * Operand ``a`` must be ``(K, M)`` with column-major layout.

        * Operand ``b`` must be ``(K, N)`` with column-major layout.

        .. attention::

            Epilog support for MXFP8 is still evolving in the underlying cuBLASLt library,
            so not every combination of epilog, data type, and layout is guaranteed to work.
            If running into unsupported combinations, a cuBLASLt error will be raised
            either at planning time or at execution time that will reveal the
            root cause. These gaps are expected to be filled in future cuBLASLt releases.

        For more details on the FP8 and MXFP8 formats in cuBLAS,
        see the `cublasLtMatmul documentation <https://docs.nvidia.com/cuda/cublas/#cublasltmatmul>`_.

        **NVFP4**

        .. versionadded:: 1.0
            NVFP4 support.

        NVFP4 uses ``float4_e2m1fn_x2`` data type with block scaling (16-element blocks arranged in 128x64 tiles).

        .. note::

            NVFP4 matrix multiplication requires **a device with compute capability 10.0 or higher**
            (Blackwell or newer architecture), and **PyTorch 2.9 or newer** for ``float4_e2m1fn_x2``
            dtype support.
            Please refer to the `compute capability table <https://developer.nvidia.com/cuda-gpus>`_
            to check the compute capability of your device.

        For NVFP4 operations:

        * :attr:`~nvmath.distributed.linalg.advanced.MatmulOptions.block_scaling` option must be set to ``True`` and
          block scaling factors need to be specified via ``quantization_scales`` argument.
        * When the result type is a narrow-precision data type, the auxiliary output ``"d_out_scale"``
          will be returned containing the scales used for result quantization.

        *Layout and Packing Requirements*

        FP4 data is per-byte packed: ``float4_e2m1fn_x2`` stores 2 FP4 values per byte.
        The block scaling (VEC16_UE4M3) assigns one scale factor per 16 consecutive elements
        along the innermost (stride-1) dimension of each operand. The layout requirements
        below ensure that this innermost dimension corresponds to the contracting dimension K
        for both operands.

        * Operand ``a`` must be ``(K//2, M)`` with ``stride[-2] == 1`` and
          ``stride[-1] >= K//2``, i.e., column-wise packed along K. Note that ``stride[-1]``
          can be larger than ``K//2`` to support sliced views, as long as the stride remains
          16-byte aligned.

        * Operand ``b`` must be ``(K//2, N)`` with ``stride[-2] == 1`` and
          ``stride[-1] >= K//2``, i.e., column-wise packed along K. Note that ``stride[-1]``
          can be larger than ``K//2`` to support sliced views, as long as the stride remains
          16-byte aligned.

        If your data has the stride-1 axis along a dimension other than K,
        you must repack it before calling :func:`matmul`.

        When the result type is also FP4, the output is column-major packed along the M dimension:
        ``(M//2, N)``, strides ``(1, M//2)``.

        .. attention::

            Epilog support for NVFP4 is still evolving in the underlying cuBLASLt library,
            so not every combination of epilog, data type, and layout is guaranteed to work.
            If running into unsupported combinations, a cuBLASLt error will be raised
            either at planning time or at execution time that will reveal the
            root cause. These gaps are expected to be filled in future cuBLASLt releases.

        *Helper Functions*

        The :mod:`nvmath.linalg.advanced.helpers.matmul` module provides helpers for working with
        FP4 encoding/decoding and NVFP4 block scales, see e.g.
        :func:`~nvmath.linalg.advanced.helpers.matmul.quantize_to_fp4`,
        :func:`~nvmath.linalg.advanced.helpers.matmul.unpack_fp4`,
        :func:`~nvmath.linalg.advanced.helpers.matmul.get_block_scale_offset`,
        :func:`~nvmath.linalg.advanced.helpers.matmul.to_block_scale`,
        :func:`~nvmath.linalg.advanced.helpers.matmul.expand_block_scale`.

        .. note::
            These helpers operate on the local data (i.e. local tensor and local block scales)
            on each process.

        For more details on the NVFP4 format in cuBLAS,
        see the `cublasLtMatmul documentation <https://docs.nvidia.com/cuda/cublas/#cublasltmatmul>`_.
        For usage examples, see the relevant files in the
        `examples/distributed/linalg/advanced/matmul
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/advanced/matmul>`_
        directory.
""".strip(),
        #
        "semantics": """\
        .. _semantics:

        The semantics of the matrix multiplication follows :external:py:data:`numpy.matmul` semantics, with some restrictions on
        broadcasting. In addition, the semantics for the fused matrix addition are described below:

        * For in-place matrix multiplication (where the result is written into `c`) the result has the same shape as `c`.
""".strip(),
        #
        "reset_operands_unchecked": utils._reset_operand_unchecked_docstring(True, sheap_invariant=True),
    }
)


class InvalidMatmulState(Exception):
    pass


def _create_d_out_scale(result_class, num_output_elements, d_dtype_width, device_id, stream_holder):
    """
    Create the d_out_scale tensor for block-scaled output.
    Block-scaled narrow-precision output (FP4 or FP8) requires a scale tensor where each
    scale covers a group of output elements:

    - FP4 (VEC16_UE4M3): each scale covers 16 elements, stored as ``float8_e4m3fn``
    - FP8 (VEC32_UE8M0): each scale covers 32 elements, stored as ``uint8``.

    Args:
        result_class: The tensor class used to create the output tensor.
        num_output_elements: Total number of output elements.
        d_dtype_width: Result dtype width.
        device_id: The CUDA device id.
        stream_holder: The stream holder for tensor allocation.

    Returns:
        d_out_scale_tensor — the allocated scale tensor.
    """
    if d_dtype_width == 4:
        scale_group_size = 16
        scale_dtype = "float8_e4m3fn"  # UE4M3 format, consistent with input A/B scales
    else:
        assert d_dtype_width == 8, "Internal error."
        scale_group_size = 32
        scale_dtype = "uint8"  # UE8M0 format

    num_scales = num_output_elements // scale_group_size
    d_out_scale = utils.create_empty_tensor(
        result_class,
        (num_scales,),
        scale_dtype,
        device_id,
        stream_holder,
        verify_strides=False,
    )
    return d_out_scale


def _realloc_if_needed_and_copy_to_mirror(src_holder, dest_holder, destination_device_id, stream_holder, symmetric_memory=None):
    """
    Copy a CPU source operand into its device-side mirror (``dest_holder``).

    Two cases:

    * **Buffer exists** (``dest_holder.tensor is not None``): copy the
      source data into the existing device buffer in-place via ``copy_()``.
    * **Buffer released** (``dest_holder.tensor is None``, e.g. after
      ``release_operands()``): call ``src_holder.to()`` to allocate a new
      device buffer and copy the data into it, then assign the underlying
      raw tensor to ``dest_holder.tensor``. The ``dest_holder`` wrapper
      object itself is never replaced, so its concrete type is preserved.

    Args:
        src_holder: Wrapped CPU source operand.
        dest_holder: Device-side tensor wrapper whose ``.tensor`` may be None.
            Note: ``dest_holder.device_id`` is not usable when ``.tensor`` is
            None, hence the explicit ``destination_device_id`` parameter.
        destination_device_id: CUDA device ordinal (int, never ``"cpu"``)
            since this function is only used for CPU-to-GPU mirroring.
        stream_holder: Stream wrapper for the copy / allocation.
        symmetric_memory: Whether to copy to buffer intended for symmetric
            memory usage ("nvshmem" or "nccl"), or None if not.

    Returns:
        True if a new buffer was allocated (data pointer changed),
        False if the existing buffer was reused via in-place copy.
    """
    if dest_holder.tensor is not None:
        dest_holder.copy_(src_holder, stream_holder=stream_holder)
        return False
    dest_holder.tensor = src_holder.to(destination_device_id, stream_holder, symmetric_memory=symmetric_memory).tensor
    return True


@utils.docstring_decorator(SHARED_MM_DOCUMENTATION, skip_missing=False)
class Matmul:
    """
    Create a stateful object encapsulating the specified distributed matrix multiplication
    computation :math:`\\alpha a @ b + \\beta c` and the required resources to perform the
    operation.  A stateful object can be used to amortize the cost of preparation (planning
    in the case of matrix multiplication) across multiple executions (also see the
    :ref:`Stateful APIs <host api types>` section).

    The function-form API :func:`matmul` is a convenient alternative to using stateful
    objects for *single* use (the user needs to perform just one matrix multiplication, for
    example), in which case there is no possibility of amortizing preparatory costs. The
    function-form APIs are just convenience wrappers around the stateful object APIs.

    Using the stateful object typically involves the following steps:

    1. **Problem Specification**: Initialize the object with a defined operation and
       options.
    2. **Preparation**: Use :meth:`plan` to determine the best algorithmic implementation
       for this specific matrix multiplication operation.
    3. **Execution**: Perform the matrix multiplication computation with :meth:`execute`.
    4. **Resource Management**: Ensure all resources are released either by explicitly
       calling :meth:`free` or by managing the stateful object within a context manager.

    Detailed information on what's happening in the various phases described above can be
    obtained by passing in a :class:`logging.Logger` object to :class:`MatmulOptions` or by
    setting the appropriate options in the root logger object, which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    A user can select the desired logging level and, in general, take advantage of all of
    the functionality offered by the Python `logging` module.

    Args:
        a: {a}

        b: {b}

        c: {c}

        distributions: {distributions}

        alpha: {alpha}

        beta: {beta}

        qualifiers: {qualifiers}

        quantization_scales: {quantization_scales}

        options: {options}

        stream: {stream}

    Semantics:
        {semantics}

    Thread Safety:
        A :class:`Matmul` instance should only be used by its creating thread; it is not
        safe to use concurrently from multiple threads.

    Narrow-precision support:
        {narrow_precision}

    .. note::
        PyTorch lazy conjugation (e.g., ``a.conj()``) is supported for operands `a` and
        `b`, but not for `c`. For an operand on the GPU, it requires the
        ``is_transpose`` qualifier of that operand to be set, like any conjugate
        qualifier; CPU operands have no such restriction. Other lazy flags must be
        resolved by the caller (see :ref:`pytorch-lazy-flags`).

    .. seealso::
        :meth:`plan`, :meth:`reset_operands`,
        :meth:`reset_operands_unchecked`, :meth:`execute`

        :ref:`NCCL communicator splits <distributed-nccl-communicator-splits>`

    Examples:

        >>> import numpy as np
        >>> import nvmath.distributed
        >>> from nvmath.distributed.distribution import Slab
        >>> from nvmath.distributed.linalg.advanced import matrix_qualifiers_dtype

        Get process group used to initialize nvmath.distributed (for information on
        initializing ``nvmath.distributed``, you can refer to the documentation or to the
        Matmul examples in `nvmath/examples/distributed/linalg/advanced
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/advanced/matmul>`_):

        >>> process_group = nvmath.distributed.get_context().process_group

        Get my process rank:

        >>> rank = process_group.rank

        Create two 2-D float64 ndarrays on the CPU (using Slab distributions to distribute
        the matrices across processes):

        >>> M, N, K = 1024, 1024, 1024
        >>> a_shape = Slab.X.shape(rank, (K, M))
        >>> b_shape = Slab.X.shape(rank, (K, N))
        >>> a = np.asfortranarray(np.random.rand(*a_shape))
        >>> b = np.asfortranarray(np.random.rand(*b_shape))

        We will define a matrix multiplication operation followed by an AllReduce epilog
        using the specialized matrix multiplication interface.

        Create a Matmul object encapsulating the problem specification above:

        >>> qualifiers = np.zeros((3,), dtype=matrix_qualifiers_dtype)
        >>> qualifiers[0]["is_transpose"] = True  # a is transposed
        >>> distributions = [Slab.X, Slab.X, Slab.Y]
        >>> mm = nvmath.distributed.linalg.advanced.Matmul(
        ...     a, b, distributions=distributions, qualifiers=qualifiers
        ... )

        Options can be provided above to control the behavior of the operation using the
        `options` argument (see :class:`MatmulOptions`).

        Next, plan the operation. The epilog is specified, and optionally, preferences can
        be specified for planning:

        >>> epilog = nvmath.distributed.linalg.advanced.MatmulEpilog.ALLREDUCE
        >>> mm.plan(epilog=epilog)

        Now execute the matrix multiplication, and obtain the result `r1` as a NumPy
        ndarray.

        >>> r1 = mm.execute()

        Finally, free the object's resources. To avoid having to explicitly make this
        call, it's recommended to use the Matmul object as a context manager as shown below,
        if possible.

        >>> mm.free()

        Note that all :class:`Matmul` methods execute on the current stream by default.
        Alternatively, the `stream` argument can be used to run a method on a specified
        stream.

        Let's now look at the same problem with CuPy ndarrays on the GPU.

        >>> device_id = nvmath.distributed.get_context().device_id
        >>> import cupy as cp
        >>> with cp.cuda.Device(device_id):
        ...     a = cp.asfortranarray(cp.random.rand(*a_shape))
        ...     b = cp.asfortranarray(cp.random.rand(*b_shape))

        Create a Matmul object encapsulating the problem specification described earlier
        and use it as a context manager.

        >>> with nvmath.distributed.linalg.advanced.Matmul(
        ...     a, b, distributions=distributions, qualifiers=qualifiers
        ... ) as mm:
        ...     mm.plan(epilog=epilog)
        ...
        ...     # Execute the operation to get the first result.
        ...     r1 = mm.execute()
        ...
        ...     # Update operands 'a' and 'b' in-place (see reset_operands() for an
        ...     # alternative).
        ...     with cp.cuda.Device(device_id):
        ...         a[:] = cp.random.rand(*a_shape)
        ...         b[:] = cp.random.rand(*b_shape)
        ...
        ...     # Execute the operation to get the new result.
        ...     r2 = mm.execute()

        All the resources used by the object are released at the end of the block.

        Further examples can be found in the
        `nvmath/examples/distributed/linalg/advanced/matmul
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/advanced/matmul>`_
        directory.
    """

    def __init__(
        self,
        a,
        b,
        /,
        c=None,
        *,
        distributions: Sequence[Distribution],
        alpha=None,
        beta=None,
        qualifiers=None,
        quantization_scales=None,
        options: MatmulOptions | dict[str, typing.Any] | None = None,
        stream: utils.AnyStream | int | None = None,
    ):
        distributed_ctx = nvmath.distributed.get_context()
        if distributed_ctx is None:
            raise RuntimeError(
                "nvmath.distributed has not been initialized. Refer to "
                "https://docs.nvidia.com/cuda/nvmath-python/latest/distributed-apis/runtime.html"
                " for more information."
            )
        if distributed_ctx.nccl_comm is None:
            raise RuntimeError("nvmath.distributed wasn't initialized with NCCL backend")
        self.process_group = process_group = distributed_ctx.process_group
        self.rank = rank = process_group.rank
        self.nranks = nranks = process_group.nranks

        self.options = options = cast(
            MatmulOptions, utils.check_or_create_options(MatmulOptions, options, "Distributed matrix multiplication options")
        )
        self.logger = options.logger if options.logger is not None else logging.getLogger()
        log_info = self.logger.isEnabledFor(logging.INFO)

        # The matrix multiplication has two required operands 'a' and 'b', and one optional
        # operand 'c'.
        a = tensor_wrapper.wrap_operand(a)
        b = tensor_wrapper.wrap_operand(b)
        if c is not None:
            c = tensor_wrapper.wrap_operand(c)

        operands = [a, b, c] if c is not None else [a, b]

        version = cublasMp.get_version()

        # The lazy conjugation check of operand C is local, so its error (if any) is
        # contributed to the problem spec reduction below instead of being raised here,
        # which makes all processes fail together.
        conjugation_error = lazy_conjugation_error(c, name="operand C") if c is not None else None

        problem_spec = conjugation_error or _ProblemSpec(
            # Copying the distributions is needed to ensure they're all separate objects
            # (i.e. there aren't multiple references to the same object), because each
            # needs to be reduced separately as it applies to its own operand.
            distributions=[d.copy() for d in distributions],
            shapes=[list(o.shape) for o in operands],  # local shapes
            operand_dtypes=[o.dtype for o in operands],
            options=_ProblemSpec.Options(options),
            packages=[o.name for o in operands],
            memory_spaces=[o.device for o in operands],
            device_ids=[o.device_id for o in operands],
            compute_capability=tuple(Device(distributed_ctx.device_id).compute_capability),
            alpha=alpha,
            beta=beta,
            qualifiers=qualifiers,
            is_F=[sorted(o.strides) == list(o.strides) and is_contiguous_and_dense(o.shape, o.strides) for o in operands],
            lib_version=version,
            nranks=nranks,
            rank=rank,
            b_min_size=operands[1].size,
            b_max_size=operands[1].size,
        )

        if nranks > 1:
            problem_spec = process_group.allreduce_object(problem_spec, op=_problem_spec_reducer)
        else:
            # Ensure we error-check with one rank.
            problem_spec = _problem_spec_reducer(problem_spec, problem_spec)
        if isinstance(problem_spec, Exception):
            # There is an error or inconsistency in the problem spec across processes.
            # Note that since this comes from an allreduce, all processes will have
            # received the same exception.
            raise problem_spec

        # Note that the problem spec reducer above already checks that
        # for FP4 both A and B are using float4_e2m1fn_x2.
        self.using_fp4_ab = operands[0].dtype == "float4_e2m1fn_x2"

        self.num_operands = len(operands)

        if (
            options.inplace
            and options.result_type is not None
            and self.num_operands == 3
            and options.result_type != typemaps.NAME_TO_DATA_TYPE[c.dtype]
        ):
            raise ValueError(
                f"When specifying a result type ({typemaps.DATA_TYPE_TO_NAME[options.result_type]}) "
                f"different from the c data type ({c.dtype}), inplace must be set to False."
            )
        self.inplace = False if self.num_operands == 2 else options.inplace

        if log_info:
            self.logger.info("= SPECIFICATION PHASE =")
            if self.inplace:
                self.logger.info("The MM operation will be performed in-place (the result will be written into operand C).")
            self.logger.info("For performance and debugging hints, use CUBLASMP_LOG_LEVEL=5 and CUBLASLT_LOG_LEVEL=5")
            self.logger.info(f"The data type of operand A is '{a.dtype}', and that of operand B is '{b.dtype}'.")

        if c is not None:
            if log_info:
                self.logger.info(f"The data type of operand C is {c.dtype}.")
            if beta is None:
                raise ValueError("A value for beta must be provided if operand C is provided.")

        if (a.dtype, b.dtype) not in NAMES_TO_DEFAULT_SCALE_TYPE:
            raise ValueError(f"Unsupported combination of dtypes for operands A {a.dtype} and B {b.dtype}.")

        operand_name = "ABC"
        for i in range(self.num_operands):
            global_shape = problem_spec.distributions[i]._global_shape_reduction_epilogue()
            problem_spec.shapes[i] = list(global_shape)
            if log_info:
                self.logger.info(f"The global shape of operand {operand_name[i]} is {global_shape}.")

        for i in range(3):
            try:
                problem_spec.distributions[i] = problem_spec.distributions[i].to(BlockCyclic, ndim=2)
            except ConvertDistributionError as e:
                raise TypeError("Distributed matrix multiplicaton requires distributions compatible with BlockCyclic") from e

        self.distributions = distributions = cast(Sequence[BlockCyclic], problem_spec.distributions)

        for i, distribution in enumerate(distributions):
            if distribution.process_grid.layout not in (
                ProcessGrid.Layout.ROW_MAJOR,
                ProcessGrid.Layout.COL_MAJOR,
            ):
                raise TypeError(
                    f"BlockCyclic distribution must have ROW_MAJOR or COL_MAJOR process grid layout, "
                    f"but distribution for operand {operand_name[i]} is {distribution}."
                )

        if log_info:
            self.logger.info(f"The distribution of operand A is {self.distributions[0]}")
            self.logger.info(f"The distribution of operand B is {self.distributions[1]}")
            self.logger.info(f"The distribution of operand C/D is {self.distributions[2]}")

        # Currently, a.dtype != b.dtype is only supported for FP8 (different FP8 kinds are
        # allowed), so we assume that A and B have equal width.
        self.input_type_width = typemaps.NAME_TO_DATA_WIDTH[a.dtype]

        assert self.num_operands == 2 or self.num_operands == 3, "Internal Error."

        # Infer the library package & device ID the operands belong to.
        # Note that wrappers are kept even after release_operands();
        # see that method's docstring for details.
        self.operands: list[DistributedTensor] = operands

        self.package = utils.get_operands_package(operands)
        self.memory_space = "cuda"
        self.device_id = utils.get_operands_device_id(operands)
        if self.device_id == "cpu":
            self.memory_space = "cpu"
            self.device_id = distributed_ctx.device_id
        elif self.device_id != distributed_ctx.device_id:
            raise RuntimeError(
                "The operands are not on the same device as the one assigned to the distributed "
                f"runtime on this process: operands' device ID is {self.device_id} and the runtime "
                f"device ID is {distributed_ctx.device_id}"
            )

        # Set blocking or non-blocking behavior.
        self.blocking = self.options.blocking is True or self.memory_space == "cpu"
        if self.blocking:
            self.call_prologue = "This call is blocking and will return only after the operation is complete."
        else:
            self.call_prologue = (
                "This call is non-blocking and will return immediately after the operation is launched on the device."
            )

        # As long as we restrict a stateful Matmul object to be used only by its
        # creating thread (see Thread Safety section in the docstring),
        # we can cache `ThreadLocalCudaScopes(...).local` here once on the
        # constructing thread, so that it always resolves to the same
        # per-thread `_Scopes`.
        self._cuda_scopes = ThreadLocalCudaScopes(self.device_id, self.blocking).local

        with self._cuda_scopes.device_scope:
            # Distributed Matmul only supports CUDA execution for now, so the factory always
            # returns a StatefulCudaStreamResolver, whose __call__ returns a StreamHolder
            # rather than the protocol's StreamHolder | None. Casting once here lets mypy
            # treat every resolver call as non-optional, so we can avoid having to use
            # `type: ignore` or a None check. Relax if/when CPU execution is added.
            self._stream_resolver = cast(
                StatefulCudaStreamResolver,
                create_stream_resolver_for_stateful_api(
                    operand_package=self.package,
                    operand_device_id=self.device_id,
                    execution_space="cuda",
                    execution_device_id=distributed_ctx.device_id,
                    logger=self.logger,
                ),
            )
            if log_info:
                self.logger.info(
                    f"The input operands' memory space is {self.memory_space}, and the execution space is on "
                    f"device {self.device_id}."
                )

            nccl_comm = distributed_ctx.nccl_comm

            # Allocate device memory (in stream context) if needed.
            stream_holder = self._stream_resolver(stream)
            if log_info:
                self.logger.info(f"The specified stream for the Matmul ctor is {stream_holder}.")

            # Copy operands to device (and store reference to CPU operand), if needed.
            self.cpu_c_ref = None
            if self.memory_space == "cpu":
                if self.inplace:
                    self.cpu_c_ref = self.operands[2]  # Hold reference, needed for inplace operations.
                # Currently, AG+GEMM in cuBLASMp performs better when B is on symmetric
                # memory, so the buffer for B is allocated in preparation for NCCL symmetric
                # memory registration.
                self.operands = [
                    o.to(self.device_id, stream_holder, symmetric_memory="nccl" if i == 1 else None)
                    for i, o in enumerate(self.operands)
                ]

            self._set_result_sheap_flag()

            # Memory type (NVSHMEM symmetric heap or not) of the operands provided at
            # construction. reset_operand() requires the new operands to match it, and
            # reset_operand_unchecked() does not check this.
            self._operands_on_symmetric_heap: tuple[bool, ...] = tuple(o.is_symmetric_memory for o in self.operands)

            # Set qualifiers.
            self.qualifiers = problem_spec.qualifiers.copy()
            # Combine user qualifiers with torch lazy conjugation flags on a private copy.
            self.qualifiers[0]["is_conjugate"] = self.qualifiers[0]["is_conjugate"] ^ self.operands[0].is_conjugate
            self.qualifiers[1]["is_conjugate"] = self.qualifiers[1]["is_conjugate"] ^ self.operands[1].is_conjugate
            self.lazy_conjugation = (self.operands[0].is_conjugate, self.operands[1].is_conjugate)
            if self.num_operands == 3:
                if self.qualifiers[2]["is_conjugate"]:
                    raise ValueError("The conjugate flag is currently not supported for operand C.")
                if self.qualifiers[2]["is_transpose"]:
                    raise ValueError("The transpose flag is currently not supported for operand C.")
            for i in range(2):
                if self.qualifiers[i]["is_conjugate"] and not self.qualifiers[i]["is_transpose"]:
                    raise ValueError("Conjugate is not supported without transpose")

            # The result class is that of the first wrapped device operand.
            self.result_class = self.operands[0].__class__

            # Create cuBLASMp handle.
            self.handle: int = cublasMp.create(stream_holder.ptr)

            # Determine the data types for a and b.
            self.a_dtype = typemaps.NAME_TO_DATA_TYPE[a.dtype]
            self.b_dtype = typemaps.NAME_TO_DATA_TYPE[b.dtype]
            self.a_dtype_name = a.dtype
            self.b_dtype_name = b.dtype

            self.is_complex = "complex" in self.a_dtype_name or "complex" in self.b_dtype_name

            for i, dtype_name in enumerate((a.dtype, b.dtype)):
                if self.qualifiers[i]["is_conjugate"] and "complex" not in dtype_name:
                    raise ValueError("The conjugate flag only applies to complex operands")

            # Determine the data types for c and d.
            self.d_dtype = None if self.inplace else options.result_type
            if self.num_operands == 3:
                self.c_dtype = typemaps.NAME_TO_DATA_TYPE[c.dtype]
                if self.d_dtype is None:
                    self.d_dtype = self.c_dtype

            elif self.num_operands == 2:
                if self.d_dtype is None:
                    self.d_dtype = self.a_dtype

                # c_dtype matches d_dtype, except if output is FP4/FP8, then C uses float16
                if self.d_dtype in (CudaDataType.CUDA_R_4F_E2M1, CudaDataType.CUDA_R_8F_E5M2, CudaDataType.CUDA_R_8F_E4M3):
                    self.c_dtype = CudaDataType.CUDA_R_16F
                else:
                    self.c_dtype = self.d_dtype

            self.c_dtype_name = typemaps.DATA_TYPE_TO_NAME[self.c_dtype]
            self.d_dtype_name = typemaps.DATA_TYPE_TO_NAME[self.d_dtype]
            self.c_dtype_width = typemaps.NAME_TO_DATA_WIDTH[self.c_dtype_name]
            self.d_dtype_width = typemaps.NAME_TO_DATA_WIDTH[self.d_dtype_name]

            if log_info:
                self.logger.info(f"The data type for the result D is '{self.d_dtype_name}'.")

            def assert_valid_compute_type(compute_type):
                if compute_type not in COMPUTE_TYPE_TO_DEFAULT_SCALE_TYPE["real"]:
                    message = f"Unsupported compute type. The compute type '{repr(compute_type)}' is currently not supported."
                    raise ValueError(message)

            # Determine the scale type.
            if options.scale_type is None:
                if options.compute_type is not None:
                    assert_valid_compute_type(options.compute_type)
                    if self.is_complex:
                        scale_type_map = COMPUTE_TYPE_TO_DEFAULT_SCALE_TYPE["complex"]
                    else:
                        scale_type_map = COMPUTE_TYPE_TO_DEFAULT_SCALE_TYPE["real"]
                    self.scale_type = scale_type_map[options.compute_type]
                else:
                    self.scale_type = NAMES_TO_DEFAULT_SCALE_TYPE[(self.a_dtype_name, self.b_dtype_name)]
                self.scale_type_name = typemaps.DATA_TYPE_TO_NAME[self.scale_type]
            else:
                self.scale_type = options.scale_type
                if self.scale_type not in SCALE_TYPE_TO_DEFAULT_COMPUTE_TYPE:
                    message = f"Unsupported scale type. The data type '{repr(self.scale_type)}' is currently not supported."
                    raise ValueError(message)
                self.scale_type_name = typemaps.DATA_TYPE_TO_NAME[self.scale_type]
            if log_info:
                self.logger.info(f"The scale type is '{self.scale_type_name}'.")

            # Determine the compute type.
            if options.compute_type is None:
                if options.scale_type is not None:
                    self.compute_type = SCALE_TYPE_TO_DEFAULT_COMPUTE_TYPE[options.scale_type]
                else:
                    self.compute_type = NAMES_TO_DEFAULT_COMPUTE_TYPE[(self.a_dtype_name, self.b_dtype_name)]
            else:
                self.compute_type = options.compute_type
            assert_valid_compute_type(self.compute_type)
            if log_info:
                self.logger.info(f"The compute type is {self.compute_type.name}.")

            def is_supported(atype, btype, compute_type, scale_type):
                ct = cublas.ComputeType
                st = CudaDataType
                abtype = atype if atype == btype else (atype, btype)
                if compute_type in (ct.COMPUTE_16F, ct.COMPUTE_16F_PEDANTIC):
                    return scale_type == st.CUDA_R_16F and abtype == "float16"
                elif compute_type == ct.COMPUTE_32F_PEDANTIC:
                    if scale_type == st.CUDA_R_32F:
                        return abtype in ("float32", "bfloat16", "float16", "float8_e4m3fn", "float8_e5m2")
                    elif scale_type == st.CUDA_C_32F:
                        return abtype == "complex64"
                elif compute_type == ct.COMPUTE_32F:
                    if scale_type == st.CUDA_R_32F:
                        return abtype in (
                            "float32",
                            "bfloat16",
                            "float16",
                            "float8_e4m3fn",
                            "float8_e5m2",
                            ("float8_e4m3fn", "float8_e5m2"),
                            ("float8_e5m2", "float8_e4m3fn"),
                        )
                    elif scale_type == st.CUDA_C_32F:
                        return abtype == "complex64"
                elif compute_type in (
                    ct.COMPUTE_32F_FAST_16F,
                    ct.COMPUTE_32F_FAST_16BF,
                    ct.COMPUTE_32F_FAST_TF32,
                    ct.COMPUTE_32F_EMULATED_16BFX9,
                ):
                    if scale_type == st.CUDA_R_32F:
                        return abtype == "float32"
                    if scale_type == st.CUDA_C_32F:
                        return abtype == "complex64"
                elif compute_type in (ct.COMPUTE_64F, ct.COMPUTE_64F_PEDANTIC, ct.COMPUTE_64F_EMULATED_FIXEDPOINT):
                    if scale_type == st.CUDA_R_64F:
                        return abtype == "float64"
                    if scale_type == st.CUDA_C_64F:
                        return abtype == "complex128"
                return False

            def is_supported_nvfp4(ctype, dtype, compute_type, scale_type):
                """
                Validate type combinations based on cuBLAS documentation.
                https://docs.nvidia.com/cuda/cublas/index.html#id105,
                see Table 4 and related text.
                """
                ct = cublas.ComputeType
                st = CudaDataType

                # Check compute/scale types
                if not (compute_type == ct.COMPUTE_32F and scale_type == st.CUDA_R_32F):
                    raise ValueError(
                        f"Selected scale_type={repr(self.scale_type)} compute_type={repr(self.compute_type)} "
                        f"are not supported. Only the following combination is supported: "
                        f"A and B must both be float4_e2m1fn_x2, compute_type=COMPUTE_32F, scale_type=CUDA_R_32F."
                    )

                # Check valid C/D type combinations (Table 4)
                valid_cd_combos = {
                    ("bfloat16", "bfloat16"),
                    ("bfloat16", "float4_e2m1fn_x2"),
                    ("float16", "float16"),
                    ("float16", "float4_e2m1fn_x2"),
                    ("float32", "float32"),
                }
                if (ctype, dtype) not in valid_cd_combos:
                    raise ValueError(
                        f"Invalid C/D type combination for FP4: ctype={self.c_dtype_name}, dtype={self.d_dtype_name}. "
                        f"Valid combinations are: (bfloat16, bfloat16), (bfloat16, float4_e2m1fn_x2), "
                        f"(float16, float16), (float16, float4_e2m1fn_x2), (float32, float32). "
                        f"See cuBLAS documentation Table 4."
                    )

            if self.using_fp4_ab:
                # Validate remaining type combinations (A and B are already
                # known to be float4_e2m1fn_x2)
                is_supported_nvfp4(self.c_dtype_name, self.d_dtype_name, self.compute_type, self.scale_type)
            elif not is_supported(self.a_dtype_name, self.b_dtype_name, self.compute_type, self.scale_type):
                raise ValueError(
                    f"Selected scale_type={repr(self.scale_type)} compute_type={repr(self.compute_type)} "
                    + f"are not supported for data types {self.a_dtype_name} (A) and {self.b_dtype_name} (B)."
                )

            # Set alpha and beta.
            self.alpha = np.zeros((1,), dtype=self.scale_type_name)
            try:
                self.alpha[0] = alpha if alpha is not None else 1
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"The value provided for alpha {alpha} is not convertible to dtype '{self.alpha.dtype}'."
                ) from e

            self.beta = np.zeros((1,), dtype=self.scale_type_name)
            if beta is not None and self.num_operands == 2:
                self.logger.warning(f"Matmul: The provided beta value {beta} is ignored since operand C is not specified.")
            try:
                self.beta[0] = beta if beta is not None and self.num_operands == 3 else 0
            except (ValueError, TypeError) as e:
                raise ValueError(f"The value provided for beta {beta} is not convertible to dtype '{self.beta.dtype}'.") from e

            # Capture physical operand extents and strides for consistency check when
            # resetting operands. In the case of FP4, these must be the packed (physical)
            # values, not the logical ones , because reset() receives packed FP4
            # tensors and must compare against the same physical format.
            # Hence, these two do not need special handling for FP4.
            self.operand_extents = tuple(o.shape for o in self.operands)
            self.operand_strides = tuple(o.strides for o in self.operands)

            # Set narrow-precision (FP8 and lower) quantization_scales.
            if self.input_type_width <= 8:
                self.quantization_scales = self._validate_operand_scales(quantization_scales, all_required=True)
                # Validation creates a private MatmulQuantizationScales container
                # from a dict. Take a shallow copy of a supplied MatmulQuantizationScales
                # so release_operands() can clear the fields Matmul owns and
                # preserve the user-supplied instance.
                if self.quantization_scales is quantization_scales:
                    self.quantization_scales = copy.copy(self.quantization_scales)
            elif quantization_scales is not None:
                self.logger.warning(
                    "Matmul: The provided scales are ignored, since they are only "
                    "applicable to narrow-precision (FP8 and lower) operations."
                )

            if self.options.result_amax and self.d_dtype_width > 8:
                raise ValueError("result_amax=True is allowed only for narrow-precision (FP8 and lower) results")

            # Check operands alignment if needed
            if self.input_type_width <= 8:
                for operand, operand_name in zip(self.operands, "ABC", strict=False):
                    if operand.data_ptr % 16 != 0:
                        raise ValueError(
                            f"For narrow-precision (FP8 and lower) multiplication, operand {operand_name} "
                            "should be aligned to 16 bytes."
                        )

            # Create local operand layouts.
            a_layout = MatrixLayout(
                shape=self.operands[0].shape,
                strides=self.operands[0].strides,
                is_transpose=bool(self.qualifiers[0]["is_transpose"]),
                is_conjugate=bool(self.qualifiers[0]["is_conjugate"]),
            )
            b_layout = MatrixLayout(
                shape=self.operands[1].shape,
                strides=self.operands[1].strides,
                is_transpose=bool(self.qualifiers[1]["is_transpose"]),
                is_conjugate=bool(self.qualifiers[1]["is_conjugate"]),
            )
            c_layout = (
                MatrixLayout(shape=self.operands[2].shape, strides=self.operands[2].strides) if self.num_operands == 3 else None
            )

            input_layout = ("T" if a_layout.is_transpose else "N") + ("T" if b_layout.is_transpose else "N")
            if self.input_type_width <= 8 and input_layout != "TN":
                raise ValueError(f"FP4/FP8 matrix multiplications support only TN input layout. Got {input_layout}")

            # Get the operation traits.
            A_shape = problem_spec.shapes[0]  # this is global
            B_shape = problem_spec.shapes[1]  # this is global
            M0, K0 = (A_shape[0], A_shape[1]) if not a_layout.is_transpose else (A_shape[1], A_shape[0])
            K1, N0 = (B_shape[0], B_shape[1]) if not b_layout.is_transpose else (B_shape[1], B_shape[0])
            if K0 != K1:
                raise ValueError(
                    f"The 'K' extent must match for the operands: K={K0} in operand A is not equal to K={K1} in operand B."
                )

            if self.using_fp4_ab:
                # Adjust K, and A and B layouts for FP4.
                # C is never FP4, so no packed-to-logical conversion is needed.

                K0 *= 2  # Unpack: K//2 -> K

                # Note that narrow precision requires TN (checked above) and both
                # operands are column-major, so K is the first dimension.
                a_layout.shape = (a_layout.shape[0] * 2, a_layout.shape[1])
                a_layout.strides = (a_layout.strides[0], a_layout.strides[1] * 2)
                b_layout.shape = (b_layout.shape[0] * 2, b_layout.shape[1])
                b_layout.strides = (b_layout.strides[0], b_layout.strides[1] * 2)

                if log_info:
                    self.logger.info(f"A: packed shape {self.operands[0].shape} -> logical shape {a_layout.shape}")
                    self.logger.info(f"B: packed shape {self.operands[1].shape} -> logical shape {b_layout.shape}")
            else:
                if log_info:
                    self.logger.info(f"A: shape {self.operands[0].shape}, strides {self.operands[0].strides}")
                    self.logger.info(f"B: shape {self.operands[1].shape}, strides {self.operands[1].strides}")

            self.mm_traits = MMTraits(
                M=M0,
                N=N0,
                K=K0,
                a_layout=a_layout,
                b_layout=b_layout,
                c_layout=c_layout,
                d_layout=None,  # this is determined in plan
            )
            self.result_layout: None | MatrixLayout = None  # Wait till planning to determine this based on the epilog.
            if log_info:
                self.logger.info(
                    f"The matrix multiplication attributes are M={self.mm_traits.M}, N={self.mm_traits.N}, "
                    f"K={self.mm_traits.K}, transA={a_layout.is_transpose} and transB={b_layout.is_transpose}."
                )

            def use_alt_cache():
                if distributions[0].process_grid == distributions[1].process_grid == distributions[2].process_grid:
                    # cuBLASMp uses SUMMA if all the process grids are equal, but there are
                    # cases that are problematic with SUMMA, so avoid SUMMA for now for
                    # those cases by using alternate cache for one of the process grids.
                    for d in distributions:
                        if d.block_sizes_inferred or d._is_1d_distribution():
                            return True
                    nprow, npcol = distributions[0].process_grid.shape
                    if (distributions[2].block_sizes[0] == M0 // nprow) or (distributions[2].block_sizes[1] == N0 // npcol):
                        return True
                return False

            # Create process grids.
            alt_cache = use_alt_cache()
            self.lib_process_grids = []
            for i, d in enumerate(distributions):
                grid = d.process_grid
                assert grid.layout is not None
                from_alt_cache = alt_cache and i == 2
                lib_grid = _grid_cache.get_library_process_grid(grid, self.device_id, nccl_comm, from_alt=from_alt_cache)
                self.lib_process_grids.append(lib_grid)
            if log_info:
                self.logger.info("Created cuBLASMp process grids")

            # Set memory allocator.
            # cuBLASMp requires the workspace on NCCL symmetric heap.
            self.allocator = CublasMpMemoryManager(self.device_id, list(set(self.lib_process_grids)), self.logger)

            # Create and set the operation descriptor.
            self.mm_desc = cublasMp.matmul_descriptor_create(self.compute_type)
            self.mm_desc_ifc = matmul_desc_ifc.MatmulDescInterface(self.mm_desc)
            self.mm_desc_ifc.transa = (
                cublas.Operation.C
                if (a_layout.is_conjugate and a_layout.is_transpose)
                else cublas.Operation.T
                if a_layout.is_transpose
                else cublas.Operation.N
            )
            self.mm_desc_ifc.transb = (
                cublas.Operation.C
                if (b_layout.is_conjugate and b_layout.is_transpose)
                else cublas.Operation.T
                if b_layout.is_transpose
                else cublas.Operation.N
            )
            if self.options.sm_count_communication:
                self.mm_desc_ifc.communication_sm_count = self.options.sm_count_communication
            if self.options.algo_type:
                self.mm_desc_ifc.algo_type = self.options.algo_type

            if version == 800 and self.d_dtype_width <= 16 and self.compute_type.name.startswith("COMPUTE_32F"):
                # This is only needed for cuBLASMp 0.8 (versions >= 0.8.1 do this
                # by default).
                self.mm_desc_ifc.communication_type = CudaDataType.CUDA_R_32F

            # This ensures cuBLASMp always returns full (reduced) bias gradient
            # output. This is independent of whether the output is partitioned
            # or replicated.
            self.mm_desc_ifc.bias_result_scheme = cublasMp.ResultScheme.FULL

            self.problem_spec = problem_spec

            # Whether to register operand buffers (currently only B) with NCCL symmetric
            # memory or not. This is a hidden option and the environment variable is
            # expected to hold "0" or "1".
            self._register_buffers_option = bool(int(os.getenv("NVMATH_DIST_MATMUL_REGISTER_BUFFERS", default="1")))

            # Register operand buffers with NCCL symmetric memory for performance.
            self._register_buffers()

            # Planning preferences
            self.preferences = None

            # Epilog attributes.
            self.epilog = None
            self._epilog_aux_scale_required = False

            # Epilog attributes: name-to-operand.
            self.epilog_operands: dict[str, typing.Any] = {}

            # Epilog attributes: epilog input name-to-handler.
            self.epilog_input_name_to_handler: dict[str, typing.Any] = {}

            # Epilog attributes: name-to-output tensor.
            self.epilog_outputs: dict[str, typing.Any] = {}

            # Keep track of epilog input traits for resetting operands.
            self.epilog_inputs_traits: dict[str, typing.Any] = {}

            # Keep track of epilog output handlers to allocate output in execute().
            self.epilog_output_handlers: list[EpilogOutputHandler] = []

            # Non-epilog aux outputs. Currently, only used for quantization
            # outputs (amax etc.)
            self.aux_outputs: dict[str, typing.Any] | None = None

            # Plan attributes.
            self.matrix_descriptors: list[int] = []
            self.mm_planned = False

            # Workspace.
            self._device_workspace = Workspace(self.allocator, self.logger, label="cuBLASMp device workspace")
            self._host_workspace = Workspace(
                get_pinned_memory_resource(self.device_id),
                self.logger,
                device_id=self.device_id,
                label="cuBLASMp host workspace",
            )

            # Attributes to establish stream ordering.
            self.last_compute_event = None

            # Track whether the user has called release_operands().
            self._operands_released = False
            # Device-side array with the quantization_scales
            self.quantization_scales_device: dict[str, utils.TensorHolder] = {}
            # Track Python scalar values already copied into private GPU buffers.
            self._scalar_scale_values: dict[str, int | float] = {}
            # Keep private scalar buffers and their original allocation
            # streams until free().
            self._scalar_scale_buffers: dict[str, tuple[utils.TensorHolder, utils.StreamHolder]] = {}

            self.valid_state = True
            if log_info:
                self.logger.info("The distributed Matmul operation has been created.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.free()

    def _register_buffers(self):
        """Register input buffers with NCCL symmetric memory for best performance."""
        # Currently only registration of B is relevant.
        self._register_operand_buffer_perhaps(operand_index=1)

    def _deregister_buffers(self):
        if self._operands_released:
            return
        # Currently only registration of B is relevant.
        self._deregister_operand_buffer_perhaps(operand_index=1)

    def _register_operand_buffer_perhaps(self, operand_index, *, enable_logging: bool = True):
        """Attempt to register the operand buffer with cuBLASMp (for NCCL symmetric
        memory). Note that cuBLASMp does nothing if the buffer is already registered."""
        # With CPU operands, the GPU execution buffers are internal and we can
        # always register them.
        if self._register_buffers_option is False and self.memory_space == "cuda":
            return

        # Currently only registration of B is relevant.
        assert operand_index == 1, "Internal error."

        # Buffer size must be the same on every process for symmetric buffer registration.
        # For CPU operands, the GPU execution buffers are managed internally and always
        # allocated with the same buffer size on every process (copy from CPU to GPU
        # with symmetric_memory="nccl" option guarantees this).
        if self.memory_space == "cuda" and self.problem_spec.b_min_size != self.problem_spec.b_max_size:
            if enable_logging and self.logger.isEnabledFor(logging.INFO):
                self.logger.info(
                    "Skipping registration of B buffer with NCCL symmetric memory because it is not the same size on every "
                    "process."
                )
            return

        grid_ptrs = set(self.lib_process_grids)
        _grid_cache.register_buffer_with_nccl(
            self.operands[operand_index],
            "B",
            grid_ptrs,
            self.logger if enable_logging else None,
            # For CPU operands, GPU mirrors are allocated with nccl4py so we expect
            # registration to succeed.
            ignore_errors=self.memory_space != "cpu",
        )

    def _deregister_operand_buffer_perhaps(self, operand_index):
        """Signal that this stateful object no longer requires this buffer to be
        registered with cuBLASMp (for NCCL symmetric memory). When the number of objects
        that have it registered becomes zero, then the buffer will actually be deregister
        with cuBLASMp."""
        if self._register_buffers_option is False and self.memory_space == "cuda":
            return

        assert not self._operands_released, "Internal error."

        # Currently only registration of B is relevant.
        assert operand_index == 1, "Internal error."

        grid_ptrs = set(self.lib_process_grids)
        _grid_cache.deregister_buffer_with_nccl(self.operands[operand_index], grid_ptrs)

    def _check_valid_matmul(self, *args, **kwargs):
        """
        Check if the Matmul object is alive and well.
        """
        if not self.valid_state:
            raise InvalidMatmulState("The Matmul object cannot be used after resources are free'd")

    def _check_valid_operands(self, *args, **kwargs):
        """
        Check if the operands are available for the operation.
        """
        what = kwargs["what"]
        if self._operands_released:
            raise RuntimeError(
                f"{what} cannot be performed after the operands have been released. "
                f"Use reset_operands() to provide new operands before performing the {what.lower()}."
            )

    def _free_plan_resources(self) -> bool:
        """
        Free resources allocated in planning. The device scope must already be active.
        """

        # Destroy matrix descriptors.
        for descriptor in self.matrix_descriptors:
            if descriptor is not None:
                cublasMp.matrix_descriptor_destroy(descriptor)
        self.matrix_descriptors = []

        # Reset the epilogue descriptor attributes set during a previous plan(), so that
        # re-planning with a different (or no) epilog doesn't use stale values.
        self.mm_desc_ifc.epilogue = MatmulEpilog.DEFAULT
        for handler in self.epilog_input_name_to_handler.values():
            handler.reset(self.mm_desc_ifc)
        for handler in self.epilog_output_handlers:
            handler.reset(self.mm_desc_ifc)
        self.mm_desc_ifc.epilogue_aux_amax_pointer = 0
        self.mm_desc_ifc.epilogue_aux_scale_pointer = 0
        self._epilog_aux_scale_required = False

        self.mm_planned = False
        return True

    def _rollback_plan_resources(self, exception: Exception | None = None) -> bool:
        # atomic invokes rollback after plan's device scope has exited.
        with self._cuda_scopes.device_scope:
            return self._free_plan_resources()

    def _check_planned(self, *args, **kwargs):
        what = kwargs["what"]
        if not self.mm_planned:
            raise RuntimeError(f"{what} cannot be performed before plan() has been called.")

    def _augment_cublasmp_error(self, exception: Exception | None = None) -> bool:
        """
        Add a doc-link addendum to cuBLASMp dtype-support errors raised from execute().
        Used as an @atomic hook so it fires on any exception, regardless of where
        workspace release itself is handled.
        """
        if isinstance(exception, cublasMp.cuBLASMpError) and (
            "NOT_SUPPORTED" in str(exception) or "INVALID_VALUE" in str(exception)
        ):
            addendum = (
                " It is also recommended to check the dtype support table at "
                "https://docs.nvidia.com/cuda/cublasmp/usage/functions.html#cublasmpmatmul"
            )
            # For cuBLASMpError we know that args attribute is (str,)
            exception.args = (exception.args[0] + addendum,)
        return True

    @utils.precondition(_check_valid_matmul)
    def _infer_blocking_sizes(self, problem_spec, m, k, n, epilog_AR):
        # Infer block sizes for the case of BlockCyclic with inferred block sizes and 1D
        # distribution with uniform partition sizes. Even though the block sizes were
        # inferred and set individually for each distribution when BlockCyclic._bind() was
        # called, the block sizes might need to be tweaked because they have to match
        # across matrices A, B and C/D for m, n, k and so must be inferred jointly.
        if not all(d.block_sizes_inferred and d._is_1d_distribution() for d in self.distributions):
            return

        assert all(d._bound for d in self.distributions), "Internal error"

        nranks = self.nranks

        transA = self.mm_traits.a_layout.is_transpose
        transB = self.mm_traits.b_layout.is_transpose

        # This function only infers for uniform partition sizes.
        if self.distributions[0]._is_row_wise():
            if transA and k % nranks != 0:
                return
            if not transA and m % nranks != 0:
                return
        else:
            if transA and m % nranks != 0:
                return
            if not transA and k % nranks != 0:
                return

        if self.distributions[1]._is_row_wise():
            if transB and n % nranks != 0:
                return
            if not transB and k % nranks != 0:
                return
        else:
            if transB and k % nranks != 0:
                return
            if not transB and n % nranks != 0:
                return

        A = self.operands[0]
        B = self.operands[1]
        mbA, nbA = A.shape  # local
        mbB, nbB = B.shape  # local

        if self.using_fp4_ab:
            # Unpack the packed dimension to get the logical size.
            if transA:
                mbA *= 2
            else:
                nbA *= 2

            if transB:
                nbB *= 2
            else:
                mbB *= 2

        if epilog_AR:
            mbD, nbD = m, n
        else:
            mbD, nbD = (m // nranks, n) if self.distributions[2]._is_row_wise() else (m, n // nranks)

        # Note that for a dimension of length L that isn't partitioned, L//N is also
        # a valid block size (a single block in that dimension is equivalent to N
        # contiguous blocks in that dimension).
        if not transA:
            # A is (m, k)
            mbA = mbD = min(mbA, mbD)
            if not transB:
                # B is (k, n)
                nbA = mbB = min(nbA, mbB)
            else:
                # B is (n, k)
                nbA = nbB = min(nbA, nbB)
        else:
            # A is (k, m)
            nbA = mbD = min(nbA, mbD)
            if not transB:
                # B is (k, n)
                mbA = mbB = min(mbA, mbB)
            else:
                # B is (n, k)
                mbA = nbB = min(mbA, nbB)

        if not transB:
            # B is (k, n)
            nbB = nbD = min(nbB, nbD)
        else:
            # B is (n, k)
            mbB = nbD = min(mbB, nbD)

        self.distributions[0]._block_sizes = (mbA, nbA)
        self.distributions[1]._block_sizes = (mbB, nbB)
        self.distributions[2]._block_sizes = (mbD, nbD)

    @utils.precondition(_check_valid_matmul)
    def _infer_algo(self, m, k, n, epilog_AR: bool) -> int:
        """Return distributed matrix multiplication algorithm that is expected to run.
        Currently only tries to infer the tensor parallelism comm-overlap algorithms.

        1 if SUMMA (aka generic algo)
        2 if GEMM+RS
        3 if AG+GEMM
        4 if GEMM+AR
        5 if local GEMM
        -1 otherwise (unknown, probably naive (removed in cuBLASMp 0.11) or SUMMA)
        """
        nranks = self.nranks
        if nranks == 1:
            return 5

        if any(not d._is_1d_distribution() for d in self.distributions):
            return -1  # unknown

        is_transpose = [
            self.mm_traits.a_layout.is_transpose,
            self.mm_traits.b_layout.is_transpose,
            False,
        ]

        global_shape = [
            (m, k) if not is_transpose[0] else (k, m),
            (k, n) if not is_transpose[1] else (n, k),
            (m, n) if not epilog_AR else (m * nranks, n) if self.distributions[2]._is_row_wise() else (m, n * nranks),
        ]

        # Check that data divides evenly and distribution is non-cyclic
        for i in range(3):
            partitioned_dim = 0 if self.distributions[i]._is_row_wise() else 1

            if global_shape[i][partitioned_dim] % nranks != 0:
                # Data has to divide evenly
                return -1

            block_sizes = self.distributions[i].block_sizes
            assert block_sizes is not None
            if global_shape[i][partitioned_dim] // nranks != block_sizes[partitioned_dim]:
                # has to be non-cyclic
                return -1

        transA = is_transpose[0]
        A_distribution = "R" if self.distributions[0]._is_row_wise() else "C"

        transB = is_transpose[1]
        B_distribution = "R" if self.distributions[1]._is_row_wise() else "C"

        C_distribution = "R" if self.distributions[2]._is_row_wise() else "C"

        if cublasMp.get_version() >= 1100:
            # cuBLASMp 0.11 dropped the fallback algorithm.
            expected_algo = 1  # SUMMA if none of the others apply.
        else:
            expected_algo = -1  # naive (aka fallback) or SUMMA (aka generic)
        if epilog_AR:
            expected_algo = 4  # GEMM+AR
        elif (
            C_distribution == "R" and A_distribution == ("C" if transA else "R") and B_distribution == ("R" if transB else "C")
        ):
            expected_algo = 3  # AG+GEMM
        elif (
            C_distribution == "C" and A_distribution == ("R" if transA else "C") and B_distribution == ("C" if transB else "R")
        ):
            expected_algo = 2  # GEMM+RS

        return expected_algo

    def _check_local_gemm_sizes_fp4_fp8(self):
        """Check that the local GEMM size is supported by cuBLASLt"""
        # The cuBLASMp algorithms considered here currently require uniform partitioning,
        # so the logic below assumes local GEMM size is the same on every rank.

        # Get m, n, k for local GEMM
        if self._expected_algo == 3:  # AG+GEMM
            # For local gemm:
            # - m is partitioned
            # - k and n are the global size (B is gathered)
            assert self.mm_traits.M % self.nranks == 0, "Internal error."
            m, n, k = self.mm_traits.M // self.nranks, self.mm_traits.N, self.mm_traits.K
        elif self._expected_algo in (2, 4):  # GEMM+RS, GEMM+AR
            # A and B are partitioned only on k
            assert self.mm_traits.K % self.nranks == 0, "Internal error."
            m, n, k = self.mm_traits.M, self.mm_traits.N, self.mm_traits.K // self.nranks
        elif self._expected_algo == 5:  # non-distributed GEMM
            m, n, k = self.mm_traits.M, self.mm_traits.N, self.mm_traits.K
        else:
            return

        if self.input_type_width == 4:
            errors = []
            if m % 128 != 0:
                errors.append(f"M={m} must be divisible by 128")
            if n % 128 != 0:
                errors.append(f"N={n} must be divisible by 128")
            if k % 64 != 0:
                errors.append(f"K={k} must be divisible by 64")
            if errors:
                raise ValueError(
                    f"FP4 block scaling dimension requirements not met: {', '.join(errors)}. "
                    f"NVFP4 requires M and N divisible by 128, K divisible by 64."
                )
        elif self.input_type_width == 8:
            if self.options.block_scaling and (m % 128 != 0 or n % 128 != 0 or k % 128 != 0):
                raise ValueError("Matrix sizes for local GEMM must be divisible by 128 when block_scaling=True.")

            if m % 16 != 0 or n % 16 != 0 or k % 16 != 0:
                raise ValueError("Matrix sizes for local GEMM must be divisible by 16 for FP8 operations")

    def _validate_scalar_scale(self, operand: str):
        """
        Validates a scalar scale.
        """
        if self.options.block_scaling:
            raise ValueError(f"A scalar tensor-wide scale factor is not allowed for {operand.upper()} when block_scaling=True.")

    def _validate_tensor_scale(self, scale, operand: str, operand_size=None):
        """
        Validates a tensor scale.

        Args:
            scale: The tensor scale to validate
            operand: The operand name (a, b, c, d)
            operand_size: Size of the operand (needed for block scaling shape validation)
        """
        scale_package = utils.infer_object_package(scale)
        if scale_package != self.package:
            raise TypeError(
                f"The quantization scaling tensor for {operand.upper()} must belong to the same package as the operands."
            )

        # Wrap temporarily since this is needed for validation
        scale_wrapped = tensor_wrapper.wrap_operand(scale)

        # Device/memory space validation
        expected_device_id = "cpu" if self.memory_space == "cpu" else self.device_id
        if expected_device_id != scale_wrapped.device_id:
            raise ValueError(
                f'The scale for {operand.upper()} is on device "{scale_wrapped.device_id}", '
                f'but it should be on device "{expected_device_id}" to match the operands memory space.'
            )

        # Shape and dtype validation for non-block-scaling
        if not self.options.block_scaling:
            if scale_wrapped.shape not in ((1,), ()):
                raise ValueError(
                    f"The scale for {operand.upper()} must be of shape (1,) or (). Got {scale_wrapped.shape} instead."
                )
            if scale_wrapped.dtype != "float32":
                raise ValueError(f"The scale for {operand.upper()} must be float32 type. Got {scale_wrapped.dtype} instead.")

        # Shape and dtype validation for block-scaling
        elif self.input_type_width == 8:
            # FP8: 32-element blocks with 128x128 tiled layout (VEC32_UE8M0)
            # Dtype validation (always possible)
            if scale_wrapped.dtype != "uint8":
                raise ValueError(f"Block scales for {operand.upper()} must be uint8 tensor.")

            # Shape validation (only if operand_size is available)
            if operand_size is not None:
                expected_shape = (operand_size // 32,)
                if scale_wrapped.shape != expected_shape:
                    raise ValueError(
                        f"Scales for {operand.upper()} should have shape {expected_shape}. Got {scale_wrapped.shape}."
                    )
        elif self.using_fp4_ab:
            # FP4: 16-element blocks with 128x64 tiled layout (VEC16_UE4M3)
            # Dtype validation (always possible)
            if scale_wrapped.dtype != "float8_e4m3fn":
                raise ValueError(
                    f"Block scales for {operand.upper()} must be float8_e4m3fn tensor (UE4M3 format). "
                    f"Got {scale_wrapped.dtype}."
                )

            # Shape validation (only if operand_size is available)
            if operand_size is not None:
                expected_shape = (operand_size // 16,)
                if scale_wrapped.shape != expected_shape:
                    raise ValueError(
                        f"Scales for {operand.upper()} should have shape {expected_shape}. Got {scale_wrapped.shape}."
                    )
        else:
            raise ValueError("block_scaling == True is not supported for non-FP8/FP4 types.")

    def _required_operand_scale_names(self) -> str:
        names = "ab"
        if self.d_dtype_width <= 8 and not self.options.block_scaling:
            names += "d"
        if self.num_operands == 3 and self.c_dtype_width <= 8:
            names += "c"
        return names

    def _validate_operand_scales(self, quantization_scales, all_required):
        """
        Validates quantization scales, wrapping them into a MatmulQuantizationScales
        object if needed.

        Args:
            quantization_scales: The quantization scales to validate.
            all_required: Whether all scales are required.

        Returns:
            A MatmulQuantizationScales object with the validated quantization scales.
        """
        if quantization_scales is None:
            raise ValueError(
                "Scales are required for narrow-precision (FP8 and lower) operations. "
                "Please set `quantization_scales` argument."
            )

        # wrap the quantization scales into a MatmulQuantizationScales object if needed
        # otherwise, return the quantization scales as is
        quantization_scales = utils.check_or_create_options(
            _configuration.MatmulQuantizationScales, quantization_scales, "Scale factors"
        )

        # Validate which scales are required/allowed
        expected_scales = self._required_operand_scale_names()
        if "d" not in expected_scales and quantization_scales.d is not None:
            if self.options.block_scaling:
                raise ValueError("Quantization scaling is not supported for D when `block_scaling` option is enabled.")
            if self.d_dtype_width > 8:
                raise ValueError(
                    "Quantization scaling is not supported for D when it is not a narrow-precision (FP8 and lower) type."
                )

        if "c" not in expected_scales and quantization_scales.c is not None:
            raise ValueError(
                "Quantization scaling is not supported for C when it is not a narrow-precision (FP8 and lower) type."
            )

        if all_required:
            for operand in expected_scales:
                if getattr(quantization_scales, operand) is None:
                    raise ValueError(f"Scale for {operand.upper()} is not specified")

        # Validate each scale by delegating to scalar/tensor specific validators
        for operand in "abcd":
            scale = getattr(quantization_scales, operand)
            if scale is None:
                continue

            if isinstance(scale, (int, float)):
                self._validate_scalar_scale(operand)
            else:
                # For block scaling, pass operand size for shape validation
                if self.options.block_scaling and operand in ("a", "b"):
                    operand_idx = 0 if operand == "a" else 1
                    operand_size = math.prod(self.operand_extents[operand_idx])

                    # For FP4, data is always packed: double the size to get logical size
                    if self.using_fp4_ab:
                        operand_size *= 2  # Packed tensor has half the elements
                        if self.logger.isEnabledFor(logging.DEBUG):
                            self.logger.debug(f"FP4 scale validation for {operand}: adjusted operand_size={operand_size}")
                else:
                    operand_size = None
                self._validate_tensor_scale(scale, operand, operand_size)

        return quantization_scales

    def _validate_epilog_aux_scale(self, aux_quantization_scale, *, required):
        is_narrow_aux = (
            self.preferences.epilog.aux_type is not None
            and typemaps.NAME_TO_DATA_WIDTH[typemaps.DATA_TYPE_TO_NAME[self.preferences.epilog.aux_type]] <= 8
        )
        if aux_quantization_scale is not None and not is_narrow_aux:
            raise ValueError(
                "Scales for epilog auxiliary output are not supported when `preferences.epilog.aux_type` is not set to a "
                "narrow-precision type."
            )
        elif aux_quantization_scale is None and is_narrow_aux and required:
            raise ValueError(
                '"aux_quantization_scale" epilog input is required when `preferences.epilog.aux_type` is set to a '
                "narrow-precision type."
            )

        # Validate scalar vs tensor scale (same as for operand scales)
        if aux_quantization_scale is not None:
            if isinstance(aux_quantization_scale, (int, float)):
                self._validate_scalar_scale("epilog_aux")
            else:
                # No operand_size for epilog_aux scales
                self._validate_tensor_scale(aux_quantization_scale, "epilog_aux", operand_size=None)

    def _update_quantization_scale_buffer(self, operand, scale, stream, stream_holder):
        device_scales = self.quantization_scales_device
        holder = device_scales.get(operand)
        is_scalar = isinstance(scale, (int, float))
        was_scalar = operand in self._scalar_scale_values

        if is_scalar or self.memory_space == "cpu":
            stream_holder = stream_holder or self._stream_resolver(stream)
            source = tensor_wrapper.wrap_operand(np.asarray([scale], dtype="float32") if is_scalar else scale)
            if is_scalar:
                # Once allocated, the private buffer for this scale lives until free().
                # Reuse it if an earlier plan or reset already allocated it.
                cached_buffer = self._scalar_scale_buffers.get(operand)
                if cached_buffer is None:
                    # No private buffer exists yet, so allocate one and
                    # copy the scalar into it.
                    holder = source.to(self.device_id, stream_holder)
                    # The allocator frees on this stream. For nonblocking compute,
                    # free() queues a wait here before releasing the buffer.
                    self._scalar_scale_buffers[operand] = (holder, stream_holder)
                else:
                    # Copy on this call's stream and preserve the original
                    # allocation stream.
                    holder, _ = cached_buffer
                    holder.copy_(source, stream_holder=stream_holder)
                # Set the active scale to the private holder.
                device_scales[operand] = holder
            # A CPU tensor scale can reuse a previous CPU tensor's GPU mirror
            # when the dtype matches and the shapes are compatible.
            elif (
                holder is not None
                and holder.tensor is not None
                and not was_scalar
                and holder.dtype == source.dtype
                and (
                    holder.shape == source.shape
                    or (source.dtype == "float32" and holder.shape in ((), (1,)) and source.shape in ((), (1,)))
                )
            ):
                if source.shape != holder.shape:
                    # View the CPU scale tensor in the GPU mirror's shape for the copy.
                    source = source.reshape(holder.shape, copy=False)
                holder.copy_(source, stream_holder=stream_holder)
            else:
                device_scales[operand] = source.to(self.device_id, stream_holder)
        else:
            # The caller's GPU tensor can reuse a live holder for the same tensor type.
            if holder is None or holder.tensor is None or was_scalar:
                device_scales[operand] = tensor_wrapper.wrap_operand(scale)
            else:
                holder.tensor = scale

        if is_scalar:
            self._scalar_scale_values[operand] = scale
        else:
            self._scalar_scale_values.pop(operand, None)
        return stream_holder

    def _prepare_single_validated_scale(self, scale, operand: str, cublas_operand: str, stream_holder: utils.StreamHolder):
        """
        Prepares a single validated scale and sets its pointer/mode in mm_desc_ifc.
        Used for both operand scales (a,b,c,d) and epilog scales (epilog_aux).
        Assumes validation already done.
        """
        if scale is None:
            return

        # Reuse equal scalar values while preserving signed zero.
        # Refresh mutable CPU tensors.
        cached_scale = self._scalar_scale_values.get(operand)
        already_copied = cached_scale is scale or (
            isinstance(scale, (int, float))
            and cached_scale is not None
            and cached_scale == scale
            and (scale != 0 or math.copysign(1.0, cached_scale) == math.copysign(1.0, scale))
        )
        if not already_copied:
            self._update_quantization_scale_buffer(operand, scale, None, stream_holder)

        # Set pointer and mode in descriptor
        setattr(self.mm_desc_ifc, f"{cublas_operand}_scale_pointer", self.quantization_scales_device[operand].data_ptr)

        if self.options.block_scaling:
            # MXFP8 uses 32-element blocks with UE8M0, FP4 uses 16-element blocks with UE4M3
            if self.using_fp4_ab:
                # FP4: 16-element block scaling with UE4M3 format
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(f"Using VEC16_UE4M3 scale mode for operand {operand.upper()}.")
                setattr(self.mm_desc_ifc, f"{cublas_operand}_scale_mode", cublasMp.MatmulMatrixScale.VEC16_UE4M3)
            else:
                # FP8: 32-element block scaling with UE8M0 format
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(f"Using VEC32_UE8M0 scale mode for operand {operand.upper()}.")
                setattr(self.mm_desc_ifc, f"{cublas_operand}_scale_mode", cublasMp.MatmulMatrixScale.VEC32_UE8M0)
        else:
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(f"Using SCALAR_32F scale mode for operand {operand.upper()}.")
            setattr(self.mm_desc_ifc, f"{cublas_operand}_scale_mode", cublasMp.MatmulMatrixScale.SCALAR_FP32)

    def _prepare_operand_quantization_scales(self, scales, stream_holder: utils.StreamHolder):
        """
        Prepares validated operand scales (a,b,c,d).
        Assumes scales are validated and wrapped into a MatmulQuantizationScales object.
        """
        for operand in "abcd":
            scale = getattr(scales, operand)
            self._prepare_single_validated_scale(scale, operand, cublas_operand=operand, stream_holder=stream_holder)

    @utils.precondition(_check_valid_matmul)
    @utils.atomic(_rollback_plan_resources, method=True)
    def plan(
        self, *, preferences=None, epilog=None, epilog_inputs=None, stream: utils.AnyStream | int | None = None
    ):  # Epilog inputs require as many inputs (with specific shapes etc) as required by the epilogue. It's a dict.
        """
        Plan the matrix multiplication operation, considering the epilog (if provided).

        Args:
            preferences: {preferences}

            epilog: {epilog}

            epilog_inputs: {epilog_inputs}

            stream: {stream}

        Notes:
            Epilogs that have ``BIAS`` in their name need an epilog input with the key
            ``'bias'``. Epilogs that have ``DRELU`` need an epilog input with the key
            ``'relu_aux'``, which is produced in a "forward pass" epilog like ``RELU_AUX``
            or ``RELU_AUX_BIAS``. Similarly, epilogs with ``DGELU`` in their name require an
            epilog input with the key ``'gelu_aux'``, produced in the corresponding forward
            pass operation.

        See :class:`Matmul` for an example, and further examples can be found in the
        `nvmath/examples/distributed/linalg/advanced/matmul
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/advanced/matmul>`_
        directory.
        """
        log_info = self.logger.isEnabledFor(logging.INFO)
        if log_info:
            self.logger.info("= PLANNING PHASE =")

        # Make the execution device current up front so all device work below runs under it.
        with self._cuda_scopes.device_scope:
            # Release plan resources from a previous plan() call to prevent leaks on
            # re-plan, as well as reset any stale epilogue state. This is a no-op on the
            # first call.
            self._free_plan_resources()

            # Clear epilog operands, since different epilogs can be provided in
            # different calls. We don't need to worry about ordering, since it's
            # the user's responsibility to order calls that accept a stream argument.
            # This applies to CPU operands as well, even though we move them to the GPU,
            # since the execution is blocking.
            self.epilog_operands = {}  # Clear operands in case of repeated planning.
            self.epilog_input_name_to_handler = {}  # Clear input name to handler map as well,
            self.epilog_inputs_traits = {}  # ... and the input traits as well.
            self.epilog_output_handlers = []

            preferences = utils.check_or_create_options(
                _configuration.MatmulPlanPreferences, preferences, "Distributed matrix multiplication plan preferences"
            )
            self.preferences = preferences

            if self._operands_released:
                raise RuntimeError("The Matmul has no operands. Please call reset_operands")

            mm_traits = self.mm_traits

            stream_holder = self._stream_resolver(stream)
            if log_info:
                self.logger.info(f"The specified stream for the matrix multiplication plan is {stream_holder}.")

            if epilog is None and epilog_inputs is not None:
                self.logger.warning(
                    f"Matmul: The provided epilog inputs {epilog_inputs.keys()} are ignored since an epilog is not specified."
                )

            m, n, k = mm_traits.M, mm_traits.N, mm_traits.K

            if self.num_operands == 3:
                if epilog == MatmulEpilog.ALLREDUCE:
                    allreduce_c_global_shape = tuple(
                        x * y for x, y in zip(self.distributions[2].process_grid.shape, (m, n), strict=False)
                    )
                    if tuple(self.problem_spec.shapes[2]) != allreduce_c_global_shape:
                        raise ValueError(
                            f"The global shape of C according to its distribution ({self.problem_spec.shapes[2]}) is "
                            f"not the expected one when using AllReduce epilogue ({allreduce_c_global_shape})"
                        )
                    if self.operands[2].shape != (m, n):
                        raise ValueError(
                            f"The shape of C on every process when using AllReduce epilogue must be (m, n)={(m, n)}"
                        )
                elif tuple(self.problem_spec.shapes[2]) != (m, n):
                    raise ValueError(
                        f"The global shape of C according to its distribution ({self.problem_spec.shapes[2]}) is "
                        f"not the expected shape ({(m, n)})"
                    )

            transA = self.mm_traits.a_layout.is_transpose
            transB = self.mm_traits.b_layout.is_transpose

            operand_names = "abc"
            if not self.distributions[0]._bound:
                for i, d in enumerate(self.distributions):
                    assert not d._bound, "Internal error"
                    if i < self.num_operands:
                        if i == 0:
                            global_shape = (m, k) if not transA else (k, m)
                        elif i == 1:
                            global_shape = (k, n) if not transB else (n, k)
                        else:
                            global_shape = (
                                (m, n) if epilog != MatmulEpilog.ALLREDUCE else allreduce_c_global_shape  # type: ignore
                            )
                        shape = getattr(self.mm_traits, f"{operand_names[i]}_layout").shape
                    else:
                        if epilog == MatmulEpilog.ALLREDUCE:
                            global_shape = tuple(
                                x * y
                                for x, y in zip(self.distributions[2].process_grid.shape, (m, n), strict=False)  # type: ignore
                            )
                        else:
                            global_shape = (m, n)
                        shape = None
                    d._bind(global_shape, shape=shape)
                self._infer_blocking_sizes(self.problem_spec, m, k, n, epilog == MatmulEpilog.ALLREDUCE)

            # Check block size on m dimension.
            m_block_size_A = self.distributions[0].block_sizes[1] if transA else self.distributions[0].block_sizes[0]  # type: ignore[index]
            m_block_size_D = self.distributions[2].block_sizes[0]  # type: ignore[index]
            if m_block_size_A != m_block_size_D:
                raise ValueError("Block size of m dimension must be the same for A and C/D")

            # Check block size on n dimension.
            n_block_size_B = self.distributions[1].block_sizes[0] if transB else self.distributions[1].block_sizes[1]  # type: ignore[index]
            n_block_size_D = self.distributions[2].block_sizes[1]  # type: ignore[index]
            if n_block_size_B != n_block_size_D:
                raise ValueError("Block size of n dimension must be the same for B and C/D")

            # Check block size on k dimension.
            k_block_size_A = self.distributions[0].block_sizes[0] if transA else self.distributions[0].block_sizes[1]  # type: ignore[index]
            k_block_size_B = self.distributions[1].block_sizes[1] if transB else self.distributions[1].block_sizes[0]  # type: ignore[index]
            if k_block_size_A != k_block_size_B:
                raise ValueError("Block size of k dimension must be the same for A and B")

            self._expected_algo = self._infer_algo(m, k, n, epilog == MatmulEpilog.ALLREDUCE)

            # Fill the result traits, now that we know the epilog.
            result_shape = self.distributions[2]._data_shape
            self.result_layout = MatrixLayout(
                shape=result_shape,
                strides=compute_strides(result_shape, (0, 1)) if not self.inplace else self.operands[2].strides,
            )
            mm_traits.d_layout = self.result_layout

            self.epilog = epilog
            if epilog is not None:
                assert epilog in EPILOG_INPUT_HANDLERS_MAP, "Not supported."
                if log_info:
                    self.logger.info(f"The specified epilog is {epilog.name}.")

                epilog_minimum_versions = EPILOG_MINIMUM_VERSIONS_MAP[epilog]
                version = cublasMp.get_version()
                if version < epilog_minimum_versions["cublasMp"]:
                    message = (
                        f"The epilog {epilog.name} requires cublasMp >= {epilog_minimum_versions['cublasMp']}; "
                        f"you have version {version}."
                    )
                    raise ValueError(message)

                # Take a copy of the user-provided inputs.
                if epilog_inputs is not None:
                    epilog_inputs = epilog_inputs.copy()
                else:
                    epilog_inputs = {}

                # Get the dtype of auxiliary buffer
                aux_dtype_name = (
                    typemaps.DATA_TYPE_TO_NAME[self.preferences.epilog.aux_type]  # type: ignore[attr-defined]
                    if self.preferences.epilog.aux_type is not None  # type: ignore[attr-defined]
                    else None
                )

                # Extract aux quantization scale from the inputs.
                aux_quantization_scale = (
                    epilog_inputs.pop("aux_quantization_scale") if "aux_quantization_scale" in epilog_inputs else None
                )
                self._validate_epilog_aux_scale(aux_quantization_scale, required=True)
                self._prepare_single_validated_scale(
                    aux_quantization_scale, "epilog_aux", cublas_operand="epilogue_aux", stream_holder=stream_holder
                )
                self._epilog_aux_scale_required = aux_quantization_scale is not None

                epilog_input_handler_types = EPILOG_INPUT_HANDLERS_MAP[epilog]
                if epilog_input_handler_types:
                    epilog_input_handlers = [
                        handler_type(self.logger, mm_traits, epilog, self.c_dtype_name, self.d_dtype_name, aux_dtype_name)
                        for handler_type in epilog_input_handler_types
                    ]

                    required_epilog_input_names = {h.name for h in epilog_input_handlers}

                    if log_info:
                        self.logger.info(f"The epilog requires the following additional inputs: {required_epilog_input_names}.")
                    if required_epilog_input_names != set(epilog_inputs.keys()):
                        raise ValueError(
                            f"The epilog {epilog.name} requires the following input tensors: "
                            f"{required_epilog_input_names}. The provided tensor names are: {epilog_inputs.keys()}"
                        )

                    # Wrap epilog inputs.
                    for name in epilog_inputs:
                        epilog_inputs[name] = nvmath.internal.tensor_wrapper.wrap_operand(epilog_inputs[name])

                    # Check if epilog inputs all belong to the same package, which is
                    # the same as the package of the MM operands.
                    epilog_package = utils.get_operands_package(list(epilog_inputs.values()))
                    if self.package != epilog_package:
                        message = f"Library package mismatch for epilog: '{self.package}' => '{epilog_package}'"
                        raise TypeError(message)

                    # Check if all epilog inputs all are on the same device, which is
                    # the device of the operands.
                    device_id = utils.get_operands_device_id(list(epilog_inputs.values()))
                    if device_id != "cpu" and self.device_id != device_id:
                        raise ValueError(
                            f"The epilog inputs must be on the same device ({device_id}) as the operands ({self.device_id})."
                        )

                    # Move epilog inputs to the GPU, if needed.
                    if device_id == "cpu":
                        for e in required_epilog_input_names:
                            if self.logger.isEnabledFor(logging.DEBUG):
                                self.logger.debug(f"The epilog input {e} will be copied to device{self.device_id}.")
                            self.epilog_operands[e] = epilog_inputs[e].to(self.device_id, stream_holder)
                    else:
                        for e in required_epilog_input_names:
                            self.epilog_operands[e] = epilog_inputs[e]

                    # First validate all epilog inputs. Use the GPU tensors in case
                    # metadata has changed.
                    for handler in epilog_input_handlers:
                        handler.validate(epilog_inputs[handler.name])

                    # Finally, update the MM descriptor. Note that we pass in
                    # self.epilog_operands (which are on the GPU).
                    for handler in epilog_input_handlers:
                        handler.update(self.mm_desc_ifc, self.epilog_operands[handler.name])
                        self.epilog_input_name_to_handler[handler.name] = handler

                    # Capture the epilog operands traits for consistency checks
                    # when resetting operands.
                    self.epilog_inputs_traits = {
                        name: EpilogInputTraits(
                            dtype=self.epilog_operands[name].dtype,
                            extents=self.epilog_operands[name].shape,
                            strides=self.epilog_operands[name].strides,
                        )
                        for name in self.epilog_operands
                    }

                epilog_output_handler_types = EPILOG_OUTPUT_HANDLERS_MAP[epilog]
                if epilog_output_handler_types:
                    self.epilog_output_handlers = epilog_output_handlers = [
                        handler_type(self.logger, mm_traits, epilog, self.c_dtype_name, self.d_dtype_name, aux_dtype_name)
                        for handler_type in epilog_output_handler_types
                    ]

                    # Update the MM descriptor, except for the device pointer.
                    for ohandler in epilog_output_handlers:
                        ohandler.update(self.mm_desc_ifc)

                # Set the epilog. At this point, we're sure that the epilog inputs,
                # if any, are valid and have been set.
                self.mm_desc_ifc.epilogue = epilog

            # Create descriptors for matrices A, B, C and D.
            matrix_dtypes = (self.a_dtype, self.b_dtype, self.c_dtype, self.d_dtype)
            for i in range(4):
                distribution = self.distributions[min(i, 2)]  # distribution for C/D is the same
                lld = (
                    getattr(self.mm_traits, f"{operand_names[i]}_layout").strides[1]
                    if i < self.num_operands
                    else distribution._data_shape[0]
                )
                if i == 3 and self.inplace:
                    assert self.mm_traits.c_layout is not None, "Internal error."
                    lld = self.mm_traits.c_layout.strides[1]
                descriptor = cublasMp.matrix_descriptor_create(
                    distribution._data_global_shape[0],
                    distribution._data_global_shape[1],
                    distribution.block_sizes[0],  # type: ignore[index]
                    distribution.block_sizes[1],  # type: ignore[index]
                    distribution.first_process[0],
                    distribution.first_process[1],
                    lld,
                    matrix_dtypes[i],
                    self.lib_process_grids[min(i, 2)],
                )
                self.matrix_descriptors.append(descriptor)

            if self.options.block_scaling and self.d_dtype_width <= 8:  # FP8 and FP4
                self.mm_desc_ifc.d_out_scale_mode = (
                    cublasMp.MatmulMatrixScale.VEC16_UE4M3
                    if self.d_dtype_width == 4
                    else cublasMp.MatmulMatrixScale.VEC32_UE8M0
                )

            if self.input_type_width <= 8:
                self._check_local_gemm_sizes_fp4_fp8()
                self._prepare_operand_quantization_scales(self.quantization_scales, stream_holder)

            if self.options.result_amax:
                # Need to set the amax pointer here to get the correct workspace size.
                # cuBLASMp only needs a non-null pointer to plan for amax (it doesn't
                # validate or dereference it).
                self.mm_desc_ifc.amax_d_pointer = 0x1

            # Same as above, but for the epilog aux amax output: the pointer must be
            # non-null before the workspace size query. The real pointer is set in
            # execute(), which raises if the aux output type is not FP8.
            if (
                self.preferences.epilog.aux_amax  # type: ignore[attr-defined]
                and any("float8" in h.attributes()[2] for h in self.epilog_output_handlers)
            ):
                self.mm_desc_ifc.epilogue_aux_amax_pointer = 0x1

            alpha_ptr, beta_ptr = get_numpy_ndarray_ptr(self.alpha), get_numpy_ndarray_ptr(self.beta)
            workspace_size_device, workspace_size_host = cublasMp.matmul_buffer_size(
                self.handle,
                self.mm_desc,
                mm_traits.M,
                mm_traits.N,
                mm_traits.K,
                alpha_ptr,
                self.operands[0].data_ptr,
                1,
                1,
                self.matrix_descriptors[0],
                self.operands[1].data_ptr,
                1,
                1,
                self.matrix_descriptors[1],
                beta_ptr,
                0 if self.num_operands == 2 else self.operands[2].data_ptr,
                1,
                1,
                self.matrix_descriptors[2],
                0,  # d pointer
                1,
                1,
                self.matrix_descriptors[3],
            )
            self._device_workspace.set_size(workspace_size_device)
            self._host_workspace.set_size(workspace_size_host)

            self.mm_planned = True

    def _set_result_sheap_flag(self):
        # This refers only to NVSHMEM symmetric memory.
        self.result_on_symmetric_memory = False
        on_symmetric_memory = {o.is_symmetric_memory for o in self.operands}
        if len(on_symmetric_memory) == 2:
            self.logger.warning(
                "Some operands are on symmetric memory and others are not. Result won't be allocated on symmetric memory"
            )
        elif on_symmetric_memory == {True}:
            if self.memory_space == "cuda" and self.logger.isEnabledFor(logging.INFO):
                self.logger.info("Input operands are on symmetric memory. Result will be allocated on symmetric memory.")
            self.result_on_symmetric_memory = True

    def _check_and_set_operand(
        self,
        operand,
        operand_name,
        mm_desc_ifc,
        stream_holder,
        *,
        operand_index=None,
        epilog_name=None,
        package=None,
        dtype=None,
        extents=None,
        strides=None,
    ):
        """
        Check to make sure that the provided operand is consistent with the one it's
        updating, and update it.
        """
        assert (operand_index is None) ^ (epilog_name is None), "Internal Error."
        assert self.operands is not None, "Internal Error."

        # Make sure that the data type and extents match.
        utils.check_attribute_match(dtype, operand.dtype, "data type")
        utils.check_attribute_match(extents, operand.shape, "extents")

        package = utils.infer_object_package(operand.tensor)

        # Operand C does not support lazy conjugation. For A and B, the conjugate flag of
        # operands used in place must match the original one. Operands copied across memory
        # spaces (CPU) have their conjugation resolved by the copy, and the original flag
        # was recorded after that copy.
        if operand_index == 2:
            check_no_lazy_conjugation(operand, name="operand C")
        elif (
            operand_index is not None
            and self.memory_space == "cuda"
            and self.lazy_conjugation[operand_index] != operand.is_conjugate
        ):
            raise ValueError(f"The provided operand {operand_name} has different conjugate flag than the original operand")

        device_id = operand.device_id
        # When memory_space is "cpu", operands should be on CPU even though
        # self.device_id is the execution device.
        expected_device_id = "cpu" if self.memory_space == "cpu" else self.device_id
        if expected_device_id != device_id:
            raise ValueError(
                f'The operand {operand_name} is on device "{device_id}", but it should be on device '
                f'"{expected_device_id}" to match the original operand.'
            )

        # The new operand must have the same allocation type (NVSHMEM symmetric heap or
        # regular device memory) as the original one, since planning and result
        # allocation depend on it. This is only checked in the validated reset path,
        # reset_operands().
        if operand_index is not None and self.memory_space == "cuda":
            original_on_symmetric_heap = self._operands_on_symmetric_heap[operand_index]
            if original_on_symmetric_heap != operand.is_symmetric_memory:
                raise TypeError(
                    f"The original operand {operand_name} {'is' if original_on_symmetric_heap else 'is not'} on "
                    f"NVSHMEM symmetric memory, so the new {operand_name} operand must "
                    f"{'also be' if original_on_symmetric_heap else 'not be'} on NVSHMEM symmetric memory."
                )

        if device_id == "cpu":
            if self.package != package:
                message = f"Library package mismatch: '{self.package}' => '{package}'"
                raise TypeError(message)

            # Check if we have a GPU buffer to update into.
            if operand_index is not None:
                o = self.operands[operand_index]
            else:
                o = self.epilog_operands[epilog_name]
            if o is None:  # No buffer, create one.
                # Copy operand across memory spaces (CPU to GPU).
                # Currently, AG+GEMM in cuBLASMp performs better when B is on
                # symmetric memory, so the buffer for B is allocated in preparation
                # for NCCL symmetric memory registration.
                o = operand.to(self.device_id, stream_holder, symmetric_memory="nccl" if operand_index == 1 else None)
                if operand_index is not None:
                    self.operands[operand_index] = o
                else:
                    self.epilog_operands[epilog_name] = o
                    # Update the epilog pointer, since we're starting afresh.
                    self.epilog_input_name_to_handler[epilog_name].update(mm_desc_ifc, o)
            else:
                # In-place copy to existing device pointer because the new operand is on the
                # CPU.
                o.copy_(operand, stream_holder=stream_holder)
            if self.memory_space == "cpu" and operand_index == 2:
                # Hold references, needed for inplace operations.
                self.cpu_c_ref = operand
        else:
            if self.package != package:
                message = f"Library package mismatch: '{self.package}' => '{package}'"
                raise TypeError(message)

            utils.check_attribute_match(strides, operand.strides, "strides")

            if self.device_id != device_id:
                raise ValueError(
                    f"The operand {operand_name} must be on the same device ({device_id}) as the original operand "
                    f"({self.device_id})."
                )

            # Finally, replace the original operand by the new one.
            if operand_index is not None:
                self.operands[operand_index] = operand
            else:
                self.epilog_operands[epilog_name] = operand
                # Update the epilog pointer, since we're starting afresh.
                self.epilog_input_name_to_handler[epilog_name].update(mm_desc_ifc, operand)

        if self.logger.isEnabledFor(logging.INFO):
            self.logger.info(f"Operand '{operand_name}' has been reset to the new value.")

        return

    def _reset_operand_scales(self, quantization_scales_obj, stream, stream_holder):
        """
        Unchecked reset of quantization scales for operands A, B, C, and D.

        Works for both CPU and CUDA memory spaces.  For each provided scale the
        function updates the host-side value in ``self.quantization_scales``, updates
        the existing device-side holder in ``self.quantization_scales_device``
        (copy in-place or rebind ``.tensor``), and refreshes the descriptor pointer.

        A stream holder is created lazily only when a CPU-to-GPU copy is needed
        (scalar scales, or tensor scales in CPU memory space).

        Returns the stream_holder (may be newly created).
        """
        mm_desc_ifc = self.mm_desc_ifc
        qsd = self.quantization_scales_device

        if quantization_scales_obj.a is not None:
            stream_holder = self._update_quantization_scale_buffer("a", quantization_scales_obj.a, stream, stream_holder)
            self.quantization_scales.a = quantization_scales_obj.a
            mm_desc_ifc.set_a_scale_pointer_unchecked(qsd["a"].data_ptr)

        if quantization_scales_obj.b is not None:
            stream_holder = self._update_quantization_scale_buffer("b", quantization_scales_obj.b, stream, stream_holder)
            self.quantization_scales.b = quantization_scales_obj.b
            mm_desc_ifc.set_b_scale_pointer_unchecked(qsd["b"].data_ptr)

        if quantization_scales_obj.c is not None:
            stream_holder = self._update_quantization_scale_buffer("c", quantization_scales_obj.c, stream, stream_holder)
            self.quantization_scales.c = quantization_scales_obj.c
            mm_desc_ifc.set_c_scale_pointer_unchecked(qsd["c"].data_ptr)

        if quantization_scales_obj.d is not None:
            stream_holder = self._update_quantization_scale_buffer("d", quantization_scales_obj.d, stream, stream_holder)
            self.quantization_scales.d = quantization_scales_obj.d
            mm_desc_ifc.set_d_scale_pointer_unchecked(qsd["d"].data_ptr)

        return stream_holder

    def _reset_epilog_aux_scale(self, aux_quantization_scale, stream, stream_holder):
        """
        Unchecked reset of aux_quantization_scale.

        Works for both CPU and CUDA memory spaces.  Updates the existing
        device-side holder (copy in-place or rebind ``.tensor``) and refreshes
        the descriptor pointer.
        A stream holder is created lazily only when a CPU-to-GPU copy is needed.

        Returns the stream_holder (may be newly created).
        """
        if aux_quantization_scale is None:
            return stream_holder

        stream_holder = self._update_quantization_scale_buffer("epilog_aux", aux_quantization_scale, stream, stream_holder)
        self.mm_desc_ifc.epilogue_aux_scale_pointer = self.quantization_scales_device["epilog_aux"].data_ptr
        return stream_holder

    def reset_operands_unchecked(
        self,
        *,
        a=None,
        b=None,
        c=None,
        alpha=None,
        beta=None,
        quantization_scales=None,
        epilog_inputs=None,
        stream: utils.AnyStream | int | None = None,
    ):
        """
        {reset_operands_unchecked}
        """
        # Make the device current for the collective (de)registration and the
        # allocation/copy of internal mirrors below.
        with self._cuda_scopes.device_scope:
            if alpha is not None:
                self.alpha[0] = alpha

            if beta is not None and self.num_operands == 3:
                self.beta[0] = beta

            stream_holder = None

            if epilog_inputs is not None and "aux_quantization_scale" in epilog_inputs:
                aux_quantization_scale = epilog_inputs.get("aux_quantization_scale")
                stream_holder = self._reset_epilog_aux_scale(aux_quantization_scale, stream, stream_holder)

            quantization_scales_obj = quantization_scales
            if quantization_scales is not None and isinstance(quantization_scales, dict):
                quantization_scales_obj = _configuration.MatmulQuantizationScales(**quantization_scales)

            if self.memory_space == "cuda":
                if a is not None:
                    self.operands[0].tensor = a  # type: ignore[index, union-attr]
                if b is not None:
                    if self.operands[1].tensor is not None:
                        self._deregister_operand_buffer_perhaps(operand_index=1)
                    self.operands[1].tensor = b  # type: ignore[index, union-attr]
                    self._register_operand_buffer_perhaps(operand_index=1, enable_logging=False)
                if c is not None:
                    self.operands[2].tensor = c  # type: ignore[index, union-attr]

                if epilog_inputs is not None:
                    for epilog_name, epilog_value in epilog_inputs.items():
                        if epilog_name != "aux_quantization_scale":
                            self.epilog_operands[epilog_name].tensor = epilog_value
                            self.epilog_input_name_to_handler[epilog_name].update_pointer(
                                self.mm_desc_ifc, self.epilog_operands[epilog_name].data_ptr
                            )

            else:
                stream_holder = stream_holder or self._stream_resolver(stream)

                if a is not None:
                    a_wrapped = tensor_wrapper.wrap_operand(a)
                    _realloc_if_needed_and_copy_to_mirror(a_wrapped, self.operands[0], self.device_id, stream_holder)  # type: ignore[index, union-attr]
                if b is not None:
                    b_wrapped = tensor_wrapper.wrap_operand(b)
                    register_buffer = self.operands[1].tensor is None
                    _realloc_if_needed_and_copy_to_mirror(
                        b_wrapped, self.operands[1], self.device_id, stream_holder, symmetric_memory="nccl"
                    )  # type: ignore[index, union-attr]
                    if register_buffer:
                        self._register_operand_buffer_perhaps(operand_index=1, enable_logging=False)
                if c is not None:
                    c_wrapped = tensor_wrapper.wrap_operand(c)
                    _realloc_if_needed_and_copy_to_mirror(c_wrapped, self.operands[2], self.device_id, stream_holder)  # type: ignore[index, union-attr]
                    if self.inplace:
                        self.cpu_c_ref = c_wrapped

                if epilog_inputs is not None:
                    for epilog_name, epilog_value in epilog_inputs.items():
                        if epilog_name != "aux_quantization_scale":
                            epilog_input_wrapped = tensor_wrapper.wrap_operand(epilog_value)
                            reallocated = _realloc_if_needed_and_copy_to_mirror(
                                epilog_input_wrapped, self.epilog_operands[epilog_name], self.device_id, stream_holder
                            )
                            if reallocated:
                                self.epilog_input_name_to_handler[epilog_name].update_pointer(
                                    self.mm_desc_ifc, self.epilog_operands[epilog_name].data_ptr
                                )

            if quantization_scales_obj is not None:
                # We can ignore the return value since this is the last operation
                # that may need a stream holder.
                _ = self._reset_operand_scales(quantization_scales_obj, stream, stream_holder)

            self._operands_released = False

    @utils.precondition(_check_valid_matmul)
    def reset_operands(
        self,
        *,
        a=None,
        b=None,
        c=None,
        alpha=None,
        beta=None,
        quantization_scales=None,
        epilog_inputs=None,
        stream: utils.AnyStream | int | None = None,
    ):
        """
        Reset one or more operands held by this :class:`Matmul` instance.

        .. versionchanged:: 0.9
            All parameters are now keyword-only.

        Args:
            a: {a}

            b: {b}

            c: {c}

            alpha: {alpha}

            beta: {beta}

            quantization_scales: {quantization_scales}

            epilog_inputs: {epilog_inputs}

            stream: {stream}

        Semantics:
            - A reset can be partial: supply any of the matrix operands, ``alpha``,
              ``beta``, individual quantization scales, or individual epilog inputs, and
              everything else retains its current value. Calling this method without
              supplying any of them raises a :class:`ValueError`.

            - After :meth:`release_operands`, supply every matrix operand used in the
              original problem, all required operand quantization scales, and all
              required epilog inputs. Include ``epilog_inputs["aux_quantization_scale"]``
              if the plan uses an auxiliary output scale.

            - With GPU-resident operands, resetting a scale supplied as a Python scalar
              through ``quantization_scales`` or ``epilog_inputs["aux_quantization_scale"]``
              copies the value to device memory on the reset stream, so the
              :ref:`general rule <stream-ordering-rule>` applies -- when using multiple
              streams with non-blocking operations, order the reset after any outstanding
              execution that uses the old scale and before any execution that needs the
              new scale.

            - This method will perform various checks on the new operands to make sure:

              - The local shapes, strides, data types match those of the original operands.
              - The packages that the operands belong to match those of the old ones.
              - If input tensors are on GPU, the device must match.
              - {reset_operands_sheap_invariant}

        Examples:

            >>> import cupy as cp
            >>> import nvmath.distributed
            >>> from nvmath.distributed.distribution import Slab

            Get process group used to initialize nvmath.distributed (for information on
            initializing ``nvmath.distributed``, you can refer to the documentation or to
            the Matmul examples in `nvmath/examples/distributed/linalg/advanced
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/advanced/matmul>`_):

            >>> process_group = nvmath.distributed.get_context().process_group

            Get my process rank:

            >>> rank = process_group.rank

            Create two 2-D float64 ndarrays on the GPU (using Slab distributions to
            distribute the matrices across processes):

            >>> M, N, K = 128, 128, 256
            >>> a_shape = Slab.X.shape(rank, (M, K))
            >>> b_shape = Slab.Y.shape(rank, (K, N))
            >>> device_id = nvmath.distributed.get_context().device_id
            >>> with cp.cuda.Device(device_id):
            ...     a = cp.asfortranarray(cp.random.rand(*a_shape))
            ...     b = cp.asfortranarray(cp.random.rand(*b_shape))

            Create an matrix multiplication object as a context manager

            >>> d = [Slab.X, Slab.Y, Slab.X]
            >>> with nvmath.distributed.linalg.advanced.Matmul(a, b, distributions=d) as mm:
            ...     # Plan the operation.
            ...     mm.plan()
            ...
            ...     # Execute the MM to get the first result.
            ...     r1 = mm.execute()
            ...
            ...     # Reset the operands to new CuPy ndarrays.
            ...     with cp.cuda.Device(device_id):
            ...         a_new = cp.asfortranarray(cp.random.rand(*a_shape))
            ...         b_new = cp.asfortranarray(cp.random.rand(*b_shape))
            ...     mm.reset_operands(a=a_new, b=b_new)
            ...
            ...     # Execute to get the new result corresponding to the updated operands.
            ...     r2 = mm.execute()

            Note that if only a subset of operands are reset, the operands that are not
            reset hold their original values.

            With :meth:`reset_operands`, minimal overhead is achieved as problem
            specification and planning are only performed once.

            For the particular example above, explicitly calling :meth:`reset_operands` is
            functionally equivalent to updating the operands in-place, i.e, replacing
            ``mm.reset_operands(a=a_new, b=b_new)`` with ``a[:]=a_new`` and ``b[:]=b_new``.
            Note that updating the operand in-place should be adopted with caution as
            it can only yield the expected result when the operand memory space is
            accessible from the execution space.

            For more details, please refer to `inplace update example
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/advanced/matmul/example06_stateful_inplace.py>`_.

        .. seealso::
            :meth:`release_operands`, :meth:`reset_operands_unchecked`
        """

        # Make the device current for the scale prep, collective (de)registration,
        # and the allocation/copy of internal mirrors below.
        with self._cuda_scopes.device_scope:
            if c is not None and self.num_operands == 2:
                raise ValueError(
                    "The matrix multiplication problem specification does not include operand C, so it cannot be reset."
                )

            # If operands have been released, all required operands must be provided.
            if self._operands_released:
                abc_ok = a is not None and b is not None and (self.num_operands != 3 or c is not None)

                expected_epilog_names = set(self.epilog_inputs_traits)
                if self._epilog_aux_scale_required:
                    expected_epilog_names.add("aux_quantization_scale")
                    if epilog_inputs is None or epilog_inputs.get("aux_quantization_scale") is None:
                        raise ValueError("The 'aux_quantization_scale' epilog input is required after release_operands().")

                epilog_ok = True
                if expected_epilog_names:
                    if epilog_inputs is None:
                        epilog_ok = False
                    elif expected_epilog_names != epilog_inputs.keys():
                        raise ValueError(
                            f"The epilog inputs {expected_epilog_names} are required. The provided epilog input names are "
                            f"{epilog_inputs.keys()}."
                        )

                scales_ok = True
                needs_scales = self.input_type_width <= 8
                if needs_scales and quantization_scales is None:
                    scales_ok = False
                elif needs_scales:
                    quantization_scales = utils.check_or_create_options(
                        _configuration.MatmulQuantizationScales, quantization_scales, "Scale factors"
                    )
                    for operand in self._required_operand_scale_names():
                        if getattr(quantization_scales, operand) is None:
                            raise ValueError(f"Scale for {operand.upper()} is not specified after release_operands().")

                if not abc_ok:
                    raise ValueError(
                        "After release_operands(), all required operands must be provided to reset_operands(). "
                        f"Required: a, b{', c' if self.num_operands == 3 else ''}."
                    )
                if not scales_ok:
                    raise ValueError("After release_operands(), quantization_scales must be provided to reset_operands().")
                if not epilog_ok:
                    raise ValueError(
                        "After release_operands(), epilog_inputs must be provided to reset_operands(). "
                        f"Required epilog inputs: {expected_epilog_names}."
                    )

                self.operands = [None] * self.num_operands  # type: ignore
                self.epilog_operands = dict.fromkeys(self.epilog_inputs_traits)
                if needs_scales:
                    self.quantization_scales = _configuration.MatmulQuantizationScales()
            elif all(arg is None for arg in (a, b, c, alpha, beta, quantization_scales, epilog_inputs)):
                # All arguments are None: there is nothing to update, so reject the call.
                raise ValueError("reset_operands() requires at least one operand to be provided.")

            # Update alpha.
            if alpha is not None:
                try:
                    self.alpha[0] = alpha
                except (ValueError, TypeError) as e:
                    raise ValueError(
                        f"The value provided for alpha {alpha} is not convertible to dtype '{self.alpha.dtype}'."
                    ) from e

            # Update beta.
            if beta is not None:
                if self.num_operands == 2:
                    self.logger.warning(f"Matmul: The provided beta value {beta} is ignored since operand C is not specified.")
                else:
                    try:
                        self.beta[0] = beta
                    except (ValueError, TypeError) as e:
                        raise ValueError(
                            f"The value provided for beta {beta} is not convertible to dtype '{self.beta.dtype}'."
                        ) from e

            stream_holder = self._stream_resolver(stream)

            # Update quantization_scales.
            if quantization_scales is not None:
                quantization_scales = self._validate_operand_scales(quantization_scales, all_required=False)
                # Ignore the return value since the stream was resolved above already
                # so it would be the identity anyway.
                _ = self._reset_operand_scales(quantization_scales, stream, stream_holder)

            if epilog_inputs is not None and "aux_quantization_scale" in epilog_inputs:
                epilog_inputs = epilog_inputs.copy()
                aux_quantization_scale = epilog_inputs.pop("aux_quantization_scale")
                self._validate_epilog_aux_scale(aux_quantization_scale, required=False)
                self._reset_epilog_aux_scale(aux_quantization_scale, stream, stream_holder)

            # Reset the provided operands.
            if a is not None:
                a = tensor_wrapper.wrap_operand(a)
                index = 0
                self._check_and_set_operand(
                    a,
                    "A",
                    self.mm_desc_ifc,
                    stream_holder,
                    operand_index=index,
                    dtype=self.a_dtype_name,
                    extents=self.operand_extents[index],
                    strides=self.operand_strides[index],
                )

            if b is not None:
                b = tensor_wrapper.wrap_operand(b)
                index = 1
                if not self._operands_released:
                    self._deregister_operand_buffer_perhaps(operand_index=index)
                self._check_and_set_operand(
                    b,
                    "B",
                    self.mm_desc_ifc,
                    stream_holder,
                    operand_index=index,
                    dtype=self.b_dtype_name,
                    extents=self.operand_extents[index],
                    strides=self.operand_strides[index],
                )
                self._register_operand_buffer_perhaps(operand_index=index)

            if c is not None:  # If we get here, we know that C is one of the operands in the problem specification.
                c = tensor_wrapper.wrap_operand(c)
                index = 2
                self._check_and_set_operand(
                    c,
                    "C",
                    self.mm_desc_ifc,
                    stream_holder,
                    operand_index=index,
                    dtype=self.c_dtype_name,
                    extents=self.operand_extents[index],
                    strides=self.operand_strides[index],
                )

            # Reset the provided epilog inputs.
            if epilog_inputs is not None:
                for name in epilog_inputs:
                    epilog_input = tensor_wrapper.wrap_operand(epilog_inputs[name])
                    self._check_and_set_operand(
                        epilog_input,
                        name,
                        self.mm_desc_ifc,
                        stream_holder,
                        epilog_name=name,
                        dtype=self.epilog_inputs_traits[name].dtype,
                        extents=self.epilog_inputs_traits[name].extents,
                        strides=self.epilog_inputs_traits[name].strides,
                    )

            self._operands_released = False

    @utils.precondition(_check_valid_matmul)
    def release_operands(self):
        """
        {release_operands}
        """
        if self._operands_released:
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("Operands have already been released; nothing to do.")
            return

        # Deregistration is a collective cuBLASMp/NCCL call, so make the device current.
        with self._cuda_scopes.device_scope:
            self._deregister_buffers()

            # CUDA memory space:
            #   self.operands, self.epilog_operands, and
            #   self.quantization_scales_device can hold direct user references;
            #   self.quantization_scales holds the user-provided scales.
            # CPU memory space:
            #   self.operands, self.epilog_operands, and
            #   self.quantization_scales_device hold internal device mirrors;
            #   self.quantization_scales holds the user-provided scales;
            #   self.cpu_c_ref holds a direct reference to the user's CPU operand C.
            # Release the user references and mirrors of caller-provided CPU tensors.
            # Keep private buffers allocated for Python scalars until free().
            # Note that if/when possible, we keep the TensorHolder wrappers and
            # container structures alive and only release the internal tensor reference.
            # This is useful when reset_operands_unchecked is called subsequently
            # because it can reuse the existing wrappers, saving overhead.
            for op in self.operands:
                op.tensor = None
            for op in self.epilog_operands.values():
                op.tensor = None
            # _scalar_scale_values tracks the scales currently set to Python
            # scalars. Keep those buffers and clear the tensor scale references.
            for name, holder in self.quantization_scales_device.items():
                if name not in self._scalar_scale_values:
                    holder.tensor = None

            # The attribute itself might not exist (non-narrow-precision paths),
            # so check first.
            if hasattr(self, "quantization_scales"):
                self.quantization_scales.a = None
                self.quantization_scales.b = None
                self.quantization_scales.c = None
                self.quantization_scales.d = None

            if self.memory_space == "cpu" and self.cpu_c_ref is not None:
                self.cpu_c_ref.tensor = None

            self._operands_released = True
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("User-provided operands have been released.")

    def _create_result_tensor(self, stream_holder: utils.StreamHolder, log_debug: bool):
        """
        Create the output result tensor for the matmul operation.

        We need special treatment for FP4 output (``float4_e2m1fn_x2``),
        because the logical shape ``(M, N)`` from ``result_traits`` is converted
        to a packed shape where one dimension is halved
        (since two FP4 values are packed per byte).

        For all other dtypes, the logical shape is used directly.
        """
        # result_layout is based on local properties.
        assert self.result_layout is not None, (
            "Internal error: result_layout must be set by plan() before creating the result tensor."
        )

        if self.d_dtype != CudaDataType.CUDA_R_4F_E2M1:
            # Non-FP4 output: no packing needed, use logical shape as-is.
            result_shape = self.result_layout.shape
            result_strides = self.result_layout.strides

            if log_debug:
                self.logger.debug(
                    f"The output tensor shape = {result_shape} with strides = "
                    f"{result_strides} and data type '{self.d_dtype_name}'."
                )

            result = utils.create_empty_tensor(
                self.result_class,
                result_shape,
                self.d_dtype_name,
                self.device_id,
                stream_holder,
                verify_strides=False,
                strides=result_strides,
                symmetric_memory="nvshmem" if self.result_on_symmetric_memory else None,
                make_symmetric=self.result_on_symmetric_memory,
            )
            return result

        # If we are here, we are dealing with FP4 output that must be packed.
        # Convert logical shape/strides to packed (physical) shape/strides.
        # Result is column-major and therefore packed on axis 0.
        result_packed_shape = (self.result_layout.shape[0] // 2, self.result_layout.shape[1])
        result_packed_strides = (self.result_layout.strides[0], self.result_layout.strides[1] // 2)

        if log_debug:
            self.logger.debug(
                f"FP4 output: logical shape = {tuple(self.result_layout.shape)}, "
                f"logical strides = {tuple(self.result_layout.strides)} -> "
                f"packed shape = {result_packed_shape}, packed strides = {result_packed_strides}, "
                f"data type '{self.d_dtype_name}'."
            )

        result = utils.create_empty_tensor(
            self.result_class,
            result_packed_shape,
            self.d_dtype_name,
            self.device_id,
            stream_holder,
            verify_strides=False,
            strides=result_packed_strides,
            symmetric_memory="nvshmem" if self.result_on_symmetric_memory else None,
            make_symmetric=self.result_on_symmetric_memory,
        )
        return result

    @utils.precondition(_check_valid_matmul)
    @utils.precondition(_check_planned, "Execution")
    @utils.precondition(_check_valid_operands, "Execution")
    @utils.atomic(_augment_cublasmp_error, method=True)
    def execute(self, *, release_workspace=False, stream: utils.AnyStream | int | None = None):
        """
        Execute a planned distributed matrix multiplication.

        Args:
            release_workspace: {release_workspace}

            stream: {stream}

        Returns:
           {result}
        """
        log_info = self.logger.isEnabledFor(logging.INFO)
        log_debug = self.logger.isEnabledFor(logging.DEBUG)
        if log_info:
            self.logger.info("= EXECUTION PHASE =")

        scopes = self._cuda_scopes
        # Make the execution device current up front so all device work below runs under it.
        with scopes.device_scope:
            assert self.operands is not None, "Internal error."

            stream_holder = self._stream_resolver(stream)
            if log_info:
                self.logger.info(f"The specified stream for execute() is {stream_holder}.")

            # Allocate workspace if needed.
            # Note: the device workspace is allocated with the cuBLASMp allocator,
            # which calls ncclMemAlloc (which is blocking).
            with (
                self._device_workspace.allocate_perhaps(stream_holder, get_last_event=lambda: self.last_compute_event) as dws,
                self._host_workspace.allocate_perhaps(stream_holder, get_last_event=lambda: self.last_compute_event) as hws,
            ):
                # Create empty tensors for auxiliary output.
                for handler in self.epilog_output_handlers:
                    name = handler.name
                    shape, strides, dtype_name = handler.attributes()
                    if log_debug:
                        self.logger.debug(f"Beginning auxiliary output tensor '{name}' creation...")
                        self.logger.debug(
                            f"The '{name}' tensor shape = {shape} with strides = {strides} and data type '{dtype_name}'."
                        )
                    self.epilog_outputs[name] = aux_tensor = utils.create_empty_tensor(
                        self.result_class,
                        shape,
                        dtype_name,
                        self.device_id,
                        stream_holder,
                        verify_strides=False,
                        strides=strides,
                    )
                    if name == "relu_aux" and self._expected_algo == 3:
                        aux_tensor.tensor[:] = 0
                    if log_debug:
                        self.logger.debug(f"The auxiliary output tensor '{name}' has been created.")
                    if self.preferences.epilog.aux_amax:  # type: ignore[attr-defined]
                        if "float8" not in dtype_name:
                            raise ValueError("epilog.aux_amax=True is not supported when epilog output type is not FP8.")
                        self.epilog_outputs[f"{name}_amax"] = utils.create_empty_tensor(
                            self.result_class,
                            (1,),
                            "float32",  # This is the only type allowed by cuBLAS for AMAX.
                            self.device_id,
                            stream_holder,
                            verify_strides=False,
                        )
                        self.mm_desc_ifc.epilogue_aux_amax_pointer = self.epilog_outputs[f"{name}_amax"].data_ptr

                    # Update the data pointer in the MM descriptor.
                    handler.update_pointer(self.mm_desc_ifc, aux_tensor.data_ptr)

                # Create empty tensor for the result, if the operation is not in-place.
                if self.inplace:
                    if log_debug:
                        self.logger.debug("The operation is in-place (operand C will be overwritten).")
                    result = self.operands[2]
                else:
                    if log_debug:
                        self.logger.debug("Beginning output (empty) tensor creation...")
                    result = self._create_result_tensor(stream_holder, log_debug)
                    if log_debug:
                        self.logger.debug("The output (empty) tensor has been created.")

                self.aux_outputs = {}

                if self.options.result_amax:
                    self.aux_outputs["result_amax"] = utils.create_empty_tensor(
                        self.result_class,
                        (1,),
                        "float32",  # This is the only type allowed by cuBLAS for AMAX.
                        self.device_id,
                        stream_holder,
                        verify_strides=False,
                    )
                    self.mm_desc_ifc.amax_d_pointer = self.aux_outputs["result_amax"].data_ptr

                if self.options.block_scaling and self.d_dtype_width <= 8:  # FP8 and FP4
                    num_output_elements = (
                        self.mm_traits.d_layout.shape[0] * self.mm_traits.d_layout.shape[1]  # type: ignore
                    )
                    d_out_scale = _create_d_out_scale(
                        self.result_class, num_output_elements, self.d_dtype_width, self.device_id, stream_holder
                    )
                    self.aux_outputs["d_out_scale"] = d_out_scale
                    self.mm_desc_ifc.d_out_scale_pointer = d_out_scale.data_ptr

                a, b = self.operands[0], self.operands[1]
                if log_info:
                    self.logger.info("Starting distributed matrix multiplication...")
                    self.logger.info(f"{self.call_prologue}")
                with scopes.launch_scope(stream_holder, timing=log_info) as (
                    self.last_compute_event,
                    elapsed,
                ):
                    cublasMp.set_stream(self.handle, stream_holder.ptr)

                    nullptr = 0
                    cublasMp.matmul(
                        self.handle,
                        self.mm_desc,
                        self.mm_traits.M,
                        self.mm_traits.N,
                        self.mm_traits.K,
                        get_numpy_ndarray_ptr(self.alpha),
                        a.data_ptr,
                        1,
                        1,
                        self.matrix_descriptors[0],
                        b.data_ptr,
                        1,
                        1,
                        self.matrix_descriptors[1],
                        get_numpy_ndarray_ptr(self.beta),
                        nullptr if self.num_operands == 2 else self.operands[2].data_ptr,
                        1,
                        1,
                        self.matrix_descriptors[2],
                        result.data_ptr,
                        1,
                        1,
                        self.matrix_descriptors[3],
                        dws.raw_ptr,
                        dws.size,
                        hws.raw_ptr,
                        hws.size,
                    )

                if log_info and elapsed.data is not None:
                    self.logger.info(
                        f"The distributed matrix multiplication calculation took {elapsed.data:.3f} ms to complete."
                    )

                # Establish ordering wrt the computation and free workspace if requested.
                if release_workspace:
                    dws.release(self.last_compute_event)
                    hws.release(self.last_compute_event)

            # Return the result and auxiliary outputs, if present.
            all_outputs = self.epilog_outputs | self.aux_outputs
            if self.memory_space == "cpu":
                if self.inplace:
                    # Overwrite operand C.
                    assert self.cpu_c_ref is not None, "Internal error."
                    self.cpu_c_ref.copy_(result, stream_holder=stream_holder)
                    out = self.cpu_c_ref.tensor
                else:
                    out = result.to("cpu", stream_holder=stream_holder).tensor
                # Copy auxiliary output to CPU.
                aux = {name: all_outputs[name].to("cpu", stream_holder=stream_holder).tensor for name in all_outputs}
            else:
                out = result.tensor
                # Return the unwrapped epilog output tensor(s).
                aux = {name: all_outputs[name].tensor for name in all_outputs}

            self.aux_outputs = {}
            self.epilog_outputs = {}

            if aux:
                return out, aux

            return out

    def free(self):
        """Free Matmul resources.

        It is recommended that the :class:`Matmul` object be used within a context, but if
        it is not possible then this method must be called explicitly to ensure that the
        matrix multiplication resources (especially internal library objects) are properly
        cleaned up.
        """

        if not self.valid_state:
            return

        # Make the device current up front so the workspace/buffer frees and library
        # teardown below all run under the correct device.
        with self._cuda_scopes.device_scope:
            try:
                event = self.last_compute_event
                if not self.blocking and event is not None and self._scalar_scale_buffers:
                    # The allocator frees each scalar buffer on its allocation stream.
                    streams = {stream.ptr: stream for _, stream in self._scalar_scale_buffers.values()}
                    for stream in streams.values():
                        stream.obj.wait(event)
                self._device_workspace.release(event)
                self._host_workspace.release(event)
                self.last_compute_event = None

                self._free_plan_resources()

                self._deregister_buffers()

                # Destroy matmul descriptor.
                if self.mm_desc is not None:
                    cublasMp.matmul_descriptor_destroy(self.mm_desc)
                    self.mm_desc = None

                # NOTE: cuBLASMp grids are stored in the global cache and destroyed
                # when the cache is cleared (this just clears the references from
                # this object).
                self.lib_process_grids = []

                # Destroy cuBLASMp library handle.
                if self.handle is not None:
                    cublasMp.destroy(self.handle)
                    self.handle = None

                _keep = {"logger", "valid_state"}
                for attr in list(vars(self)):
                    if attr not in _keep:
                        setattr(self, attr, None)

            except Exception as e:
                self.logger.critical("Internal error: only part of the Matmul object's resources have been released.")
                self.logger.critical(str(e))
                raise e
            finally:
                self.valid_state = False

            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("The Matmul object's resources have been released.")


@utils.docstring_decorator(SHARED_MM_DOCUMENTATION, skip_missing=False)
def matmul(
    a,
    b,
    /,
    c=None,
    *,
    distributions: Sequence[Distribution],
    alpha=None,
    beta=None,
    epilog=None,
    epilog_inputs=None,
    qualifiers=None,
    quantization_scales=None,
    options: MatmulOptions | dict[str, typing.Any] | None = None,
    preferences=None,
    stream: utils.AnyStream | int | None = None,
):
    """
    Perform the specified distributed matrix multiplication computation
    :math:`\\mathcal{{F}}(\\alpha a @ b + \\beta c)`, where :math:`\\mathcal{{F}}`
    is the epilog. This function-form is a wrapper around the stateful :class:`Matmul`
    object APIs and is meant for *single* use (the user needs to perform just one matrix
    multiplication, for example), in which case there is no possibility of amortizing
    preparatory costs.

    Detailed information on what's happening within this function can be obtained by passing
    in a :class:`logging.Logger` object to :class:`MatmulOptions` or by setting the
    appropriate options in the root logger object, which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    A user can select the desired logging level and, in general, take advantage of all of
    the functionality offered by the Python `logging` module.

    Args:
        a: {a}

        b: {b}

        c: {c}

        distributions: {distributions}

        alpha: {alpha}

        beta: {beta}

        epilog: {epilog}

        epilog_inputs: {epilog_inputs}

        qualifiers: {qualifiers}

        quantization_scales: {quantization_scales}

        options: {options}

        preferences: {preferences}

        stream: {stream}

    Returns:
        {result}

    Semantics:
        {semantics}

    Narrow-precision support:
        {narrow_precision}

    .. seealso::
        :class:`Matmul`, :class:`MatmulOptions`, :class:`MatmulEpilog`,
        :class:`MatmulPlanPreferences`

        :ref:`NCCL communicator splits <distributed-nccl-communicator-splits>`

    Examples:

        >>> import cupy as cp
        >>> import nvmath.distributed
        >>> from nvmath.distributed.distribution import Slab

        Get process group used to initialize nvmath.distributed (for information on
        initializing ``nvmath.distributed``, you can refer to the documentation or to the
        Matmul examples in `nvmath/examples/distributed/linalg/advanced
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/advanced/matmul>`_):

        >>> process_group = nvmath.distributed.get_context().process_group

        Get my process rank:

        >>> rank = process_group.rank

        Create three float32 ndarrays on the GPU:

        >>> M, N, K = 128, 64, 256
        >>> a_shape = Slab.X.shape(rank, (M, K))
        >>> b_shape = Slab.Y.shape(rank, (K, N))
        >>> c_shape = Slab.X.shape(rank, (M, N))
        >>> device_id = nvmath.distributed.get_context().device_id
        >>> with cp.cuda.Device(device_id):
        ...     a = cp.asfortranarray(cp.random.rand(*a_shape, dtype=cp.float32))
        ...     b = cp.asfortranarray(cp.random.rand(*b_shape, dtype=cp.float32))
        ...     c = cp.asfortranarray(cp.random.rand(*c_shape, dtype=cp.float32))

        Perform the operation :math:`\\alpha a @ b + \\beta c` using :func:`matmul`. The
        result `r` is also a CuPy float32 ndarray:

        >>> distributions = [Slab.X, Slab.Y, Slab.X]
        >>> r = nvmath.distributed.linalg.advanced.matmul(
        ...     a, b, c, alpha=1.23, beta=0.74, distributions=distributions
        ... )

        Note that distributed matrix multiplication is inplace by default when ``c`` is
        provided, meaning that the result is stored in ``c``. Use the ``inplace=False``
        option to change this behavior (see options usage example below).

        >>> assert r is c

        Options can be provided to customize the operation:

        >>> compute_type = (
        ...     nvmath.distributed.linalg.advanced.MatmulComputeType.COMPUTE_32F_FAST_TF32
        ... )
        >>> o = nvmath.distributed.linalg.advanced.MatmulOptions(compute_type=compute_type)
        >>> r = nvmath.distributed.linalg.advanced.matmul(
        ...     a, b, distributions=distributions, options=o
        ... )

        See `MatmulOptions` for the complete list of available options.

        The package current stream is used by default, but a stream can be explicitly
        provided to the Matmul operation. This can be done if the operands are computed on a
        different stream, for example:

        >>> with cp.cuda.Device(device_id):
        ...     s = cp.cuda.Stream()
        ...     with s:
        ...         a = cp.asfortranarray(cp.random.rand(*a_shape, dtype=cp.float32))
        ...         b = cp.asfortranarray(cp.random.rand(*b_shape, dtype=cp.float32))
        >>> r = nvmath.distributed.linalg.advanced.matmul(
        ...     a, b, distributions=distributions, stream=s
        ... )

        The operation above runs on stream `s` and is ordered with respect to the input
        computation.

        Create NumPy ndarrays on the CPU.

        >>> import numpy as np
        >>> a = np.random.rand(*a_shape).astype(np.float32, order="F")
        >>> b = np.random.rand(*b_shape).astype(np.float32, order="F")

        Provide the NumPy ndarrays to :func:`matmul`, with the result also being a NumPy
        ndarray:

        >>> r = nvmath.distributed.linalg.advanced.matmul(a, b, distributions=distributions)

    Notes:
        - This function is a convenience wrapper around :class:`Matmul` and is
          specifically meant for *single* use.

    Further examples can be found in the `nvmath/distributed/examples/linalg/advanced/matmul
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/advanced/matmul>`_
    directory.
    """
    preferences = utils.check_or_create_options(
        _configuration.MatmulPlanPreferences, preferences, "Matrix multiplication plan preferences"
    )

    with Matmul(
        a,
        b,
        c=c,
        distributions=distributions,
        alpha=alpha,
        beta=beta,
        qualifiers=qualifiers,
        options=options,
        stream=stream,
        quantization_scales=quantization_scales,
    ) as mm:
        mm.plan(preferences=preferences, epilog=epilog, epilog_inputs=epilog_inputs, stream=stream)

        r = mm.execute(stream=stream)

    return r


class CublasMpMemoryManager(memory._BaseCUDAMemoryManagerUnordered):
    """
    cuBLASMp memory allocator. Calls cublasMp.malloc()/cublasMp.free()
    which itself uses ncclMemAlloc/ncclMemFree, and (de)registers the
    buffers with NCCL subcommunicators associated with the given cuBLASMp
    process grids.
    """

    class SymmetricMemoryPointer(memory.MemoryPointer):
        def __init__(self, grids, ptr, size):
            super().__init__(ptr, size, finalizer=None)
            self.grids = grids

        def free(self):
            """**This is a collective call**"""
            for grid in self.grids[1:][::-1]:
                cublasMp.buffer_deregister(grid, self.device_ptr)
            cublasMp.free(self.grids[0], self.device_ptr)

    def __init__(self, device_id: int, grids: list[int], logger: logging.Logger):
        """
        Create CublasMpMemoryManager.

        Args:
            device_id: The ID (int) of the device on which memory is to be allocated.

            grids: List of pointers to cuBLASMp process grids. Memory allocated
                with this manager will be registered with the NCCL subcommunicators
                associated with these grids.

           logger (logging.Logger): Python Logger object.
        """
        self.device_id = device_id
        self.grids = grids
        self.logger = logger

    def memalloc_unordered(self, size):
        """**This is a collective call**"""
        assert self.grids, "Internal error"
        # Note: this is a blocking call (it calls ncclMemAlloc which doesn't take a stream).
        ptr = cublasMp.malloc(self.grids[0], size)
        for grid in self.grids[1:]:
            cublasMp.buffer_register(grid, ptr, size)

        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(
                f"CublasMpMemoryManager (allocate memory): size = {size}, pointer = {ptr}, device_id = {self.device_id}"
            )

        return CublasMpMemoryManager.SymmetricMemoryPointer(self.grids, ptr, size)


class cuBLASMpProcessGridCache:
    def __init__(self):
        self.cache = {}
        self.cache_alt = {}
        self.device_id = None
        import threading

        self.lock = threading.Lock()
        self.buf_registrations = defaultdict(int)

    def get_library_process_grid(self, process_grid, device_id, nccl_comm, from_alt=False):
        """**This is a collective call**. Caller must make sure to set device context."""
        with self.lock:
            if self.device_id is None:
                self.device_id = device_id
            else:
                assert self.device_id == device_id
            cache = self.cache if not from_alt else self.cache_alt
            if process_grid not in cache:
                process_grid_cpp = cublasMp.grid_create(
                    process_grid.shape[0],
                    process_grid.shape[1],
                    cublasMp.GridLayout.COL_MAJOR
                    if process_grid.layout == ProcessGrid.Layout.COL_MAJOR
                    else cublasMp.GridLayout.ROW_MAJOR,
                    nccl_comm.ptr,
                )
                cache[process_grid] = process_grid_cpp
                return process_grid_cpp
            return cache[process_grid]

    def clear(self):
        """This is a collective call."""
        with self.lock:
            if len(self.buf_registrations) > 0:
                import warnings

                warnings.warn("There are active NCCL symmetric memory buffer registrations.")

            if len(self.cache) == 0 and len(self.cache_alt) == 0:
                return
            with utils.device_ctx(self.device_id):
                for cache in (self.cache, self.cache_alt):
                    for grid in cache.values():
                        cublasMp.grid_destroy(grid)
                    cache.clear()

    def register_buffer_with_nccl(self, operand, operand_name, grids, logger, ignore_errors=True):
        """This is a collective call"""
        # NOTE: This assumes the operand has dense and contiguous layout, which is currently
        # a requirement for distributed Matmul.
        registration_count = 0
        try:
            for grid in grids:
                # This is a collective call, and every rank needs to call with the same
                # buffer size. This cuBLASMp API is a no-op if called with the same grid,
                # pointer and size.
                cublasMp.buffer_register(grid, operand.data_ptr, operand.size * operand.itemsize)
                registration_count += 1
                # Keep track of how many Matmul objects have registered this buffer
                # with this grid, so that when it reaches 0, the buffer will be
                # deregistered.
                self.buf_registrations[(operand.data_ptr, grid)] += 1
        except nvmath.bindings.cublasMp.cuBLASMpError as e:
            if registration_count > 0:
                raise RuntimeError(
                    "Fatal error: registration with NCCL symmetric memory was successful with some but not all process grids!"
                ) from e
            msg = (
                f"Can't register operand {operand_name} buffer with NCCL symmetric memory. "
                "Check cuBLASMp logs for more information. Also, consider allocating the "
                "operand with a VMM-based allocator (e.g. nccl4py)."
            )
            if not ignore_errors:
                raise RuntimeError(msg) from e
            if logger is not None and logger.isEnabledFor(logging.INFO):
                logger.info(msg)

    def deregister_buffer_with_nccl(self, operand, grids):
        """This is a collective call"""
        for grid in grids:
            key = (operand.data_ptr, grid)
            if key not in self.buf_registrations:
                continue
            self.buf_registrations[key] -= 1
            if self.buf_registrations[key] == 0:
                cublasMp.buffer_deregister(grid, operand.data_ptr)
                del self.buf_registrations[key]


_grid_cache = cuBLASMpProcessGridCache()
