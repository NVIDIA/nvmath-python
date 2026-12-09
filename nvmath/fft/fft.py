# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["FFT", "FFTKey", "fft", "ifft", "rfft", "irfft", "UnsupportedLayoutError", "estimate_workspace_size"]

import contextlib
import enum
import functools
import logging
import math
from collections.abc import Hashable, Sequence
from dataclasses import replace
from typing import Any, Literal, Protocol

import numpy as np

from nvmath.bindings import cufft  # type: ignore

from . import _fft_impl  # type: ignore
from ._common import (
    _RESULT_LAYOUT_IGNORED,
    NULL_PLAN_TRAITS_LOGGER,
    PlanTraits,
    UnsupportedLayoutError,
    _get_fft_result_and_compute_types,
    complex_to_real_equivalent,  # noqa: F401
    real_to_complex_equivalent,  # noqa: F401
)
from ._configuration import DeviceCallable, ExecutionCPU, ExecutionCUDA, FFTDirection, FFTOptions

try:
    from nvmath.bindings.nvpl import fft as fftw  # type: ignore
except ImportError:
    fftw = None  # type: ignore
from nvmath import memory
from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes
from nvmath._internal.stream.resolution import create_stream_resolver_for_stateful_api
from nvmath._internal.utils import check_no_lazy_conjugation
from nvmath._internal.workspace import Workspace
from nvmath.bindings._internal import utils as _bindings_utils  # type: ignore
from nvmath.fft._exec_utils import _check_init_cufft, _check_init_fftw, _get_num_threads_default
from nvmath.internal import tensor_wrapper, utils
from nvmath.internal._layout import StridedLayout, validate_axes
from nvmath.internal.package_wrapper import AnyStream, StreamHolder
from nvmath.internal.tensor_ifc import _numpy_dtype_name
from nvmath.internal.typemaps import (
    DATA_TYPE_TO_NAME,
    FFTW_SUPPORTED_COMPLEX,
    FFTW_SUPPORTED_DOUBLE,
    FFTW_SUPPORTED_FLOAT,
    FFTW_SUPPORTED_SINGLE,
    FFTW_SUPPORTED_TYPES,
    NAME_TO_DATA_TYPE,
    cudaDataType,
)

# Reusable and reentrant, so one instance serves every call.
_NULL_CONTEXT = contextlib.nullcontext()
_NULL_LAUNCH_CONTEXT = contextlib.nullcontext((None, None))


class FFTKey(Hashable, Protocol):
    """
    A protocol for FFT key type annotations.

    FFT key APIs use this protocol to keep their type annotations independent of
    the key's internal representation. Hashability allows applications to use keys
    to look up cached FFT objects and reuse their plans. The same keys identify
    FFT problem specifications for workspace estimation with
    :func:`estimate_workspace_size`.

    Keys compare the problem specification by value, except a custom workspace allocator
    (``FFTOptions.allocator``), which compares by identity: pass the same allocator
    object to get equal keys.

    .. seealso::
        :meth:`FFT.create_key`, :meth:`FFT.create_key_from_metadata`,
        :meth:`FFT.get_key`, :func:`estimate_workspace_size`.

        See the `plan caching example
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/example14_caching.py>`_
        and its `cache implementation
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/caching.py>`_.

    .. versionadded:: 1.1.0
    """

    pass


class CBLoadType(enum.IntEnum):
    COMPLEX64 = (0x0,)
    COMPLEX128 = (0x1,)
    FLOAT32 = (0x2,)
    FLOAT64 = (0x3,)
    UNDEFINED = 0x8


class CBStoreType(enum.IntEnum):
    COMPLEX64 = (0x4,)
    COMPLEX128 = (0x5,)
    FLOAT32 = (0x6,)
    FLOAT64 = (0x7,)
    UNDEFINED = 0x8


SHARED_FFT_DOCUMENTATION = utils.COMMON_SHARED_DOC_MAP.copy()
SHARED_FFT_DOCUMENTATION.update(
    {
        "axes": """\
The dimensions along which the FFT is performed. ``axes[-1]`` is the 'last transformed' axis for rffts.
Only up to 3D FFTs are supported.""".replace("\n", " "),
        #
        "options": """\
Specify options for the FFT as a :class:`FFTOptions` object. Alternatively, a `dict` containing the parameters for the
``FFTOptions`` constructor can also be provided. If not specified, the value will be set to the default-constructed
``FFTOptions`` object.""".replace("\n", " "),
        #
        "execution": """\
Specify execution space options for the FFT as a :class:`ExecutionCUDA` or :class:`ExecutionCPU` object. Alternatively,
a string ('cuda' or 'cpu'), or a `dict` with the 'name' key set to 'cpu' or 'cuda' and optional parameters relevant to
the given execution space. If not specified, the execution space will be selected to match operand's storage (in GPU or
host memory), and the corresponding :class:`ExecutionCUDA` or :class:`ExecutionCPU` object will be
default-constructed.""".replace("\n", " "),
        #
        "prolog": """\
Provide device-callable function in LTO-IR format to use as load-callback as an object of type :class:`DeviceCallable`.
Alternatively, a `dict` containing the parameters for the ``DeviceCallable`` constructor can also be provided. The
default is no prolog. Currently, callbacks are supported only with CUDA execution.""".replace("\n", " "),
        #
        "epilog": """\
Provide device-callable function in LTO-IR format to use as store-callback as an object of type :class:`DeviceCallable`.
Alternatively, a `dict` containing the parameters for the ``DeviceCallable`` constructor can also be provided. The
default is no epilog. Currently, callbacks are supported only with CUDA execution.""".replace("\n", " "),
        #
        "direction": """\
Specify whether forward or inverse FFT is performed (:class:`FFTDirection` object, or as a string from ['forward',
'inverse'], "or as an int from [-1, 1] denoting forward and inverse directions respectively).""".replace("\n", " "),
        #
        "fft_key": """\
FFTKey: A key satisfying the :class:`~nvmath.fft.FFTKey` protocol.""".replace("\n", " "),
        #
        "function_signature": """\
operand,
/,
*,
axes: Sequence[int] | None = None,
options: FFTOptions | dict[str, Any] | None = None,
execution: ExecutionCPU | ExecutionCUDA | str | dict[str, Any] | None = None,
prolog: DeviceCallable | dict[str, Any] | None = None,
epilog: DeviceCallable | dict[str, Any] | None = None,
stream: AnyStream | None = None
""".replace("\n", " "),
    }
)


def _get_fft_default_direction(fft_abstract_type):
    """
    Return the default FFT direction (as object of type configuration.FFTDirection) based on
    the FFT type.
    """
    if fft_abstract_type in ["C2C", "R2C"]:
        return FFTDirection.FORWARD
    elif fft_abstract_type == "C2R":
        return FFTDirection.INVERSE
    else:
        raise ValueError(f"Unsupported FFT Type: '{fft_abstract_type}'")


def _has_only_small_factors(extent):
    # fast track for powers of 2 (and zero)
    if extent & (extent - 1) == 0:
        return True
    # Divide the `extent` by the product of all the prime factors up to
    # 127 present in the `extent` until there are none left.
    # Considering all the prime factors at once is faster, even though the
    # first call (and only the first call) to gcd operates on ints with precision
    # exceeding 64 bits. For common 2, 3, 5, 7 factors, the higher powers are included,
    # to reduce number of iterations.
    # math.prod(p for p in range(2, 128) if is_prime(p)) * 2**10 * 3**7 * 5**5 * 7**4
    magic_prod = 67455891904760197438286248026720562156610454525830430432000000
    d = math.gcd(extent, magic_prod)
    while d > 1:
        if extent == d:
            return True
        extent //= d
        d = math.gcd(extent, d)
    return False


def _is_lto_supported_shape(
    plan_traits: PlanTraits,
    fft_abstract_type: Literal["C2C", "C2R", "R2C"],
    operand_dtype: str,
    prolog: DeviceCallable | None,
    epilog: DeviceCallable | None,
) -> bool:
    """Check if this plan hits a known cuFFT 12.3.x (CUDA 13.3) bug.

    On the cuFFT shipped with CUDA 13.3, an LTO callback applied on the real side
    of a real transform (R2C prolog / C2R epilog) can compute incorrect results
    for lengths with a large prime factor. Resolved in CUDA 13.4; cuFFT <= 12.2
    reports these as unsupported. This is an interim guard so affected plans
    raise instead of returning incorrect results.
    """
    cufft_version = cufft.get_version()
    # Affected: cuFFT 12.3.x only (CUDA 13.3). cufft.get_version() encodes
    # major*1000 + minor*100 + patch (e.g. 12300).
    if not 12300 <= cufft_version < 12400:
        return True

    # Only callbacks on the real side: R2C load (real input) / C2R store (real
    # output). Complex-side callbacks (R2C store, C2R load) are unaffected.
    real_side = (prolog is not None and fft_abstract_type == "R2C") or (epilog is not None and fft_abstract_type == "C2R")
    if not real_side:
        return True

    # We need to check the extent at the last axis (axes[-1]). Since
    # we require `axes[-1]` to have smallest stride, it will land
    # as last of the ``ordered_fft_in_shape`` or ``ordered_fft_out_shape``.
    real_len = plan_traits.ordered_fft_in_shape[-1] if fft_abstract_type == "R2C" else plan_traits.ordered_fft_out_shape[-1]

    # nvmath only allows in-place for C2C, so every R2C/C2R plan is out-of-place.
    # Only even lengths are affected; odd (and strided/unaligned) operands take a
    # different, correct path. This guard is conservative: it may reject some
    # configurations that are fine, but never lets an incorrect plan through.
    if real_len % 2:
        return True

    # Lengths whose prime factors are all <= 127 use a different (correct) path
    # and are unaffected (matches the cuFFT docs' factorization condition).
    if _has_only_small_factors(real_len):
        return True

    # Only sufficiently large transforms are affected; smaller ones use a
    # different, correct path. These size thresholds match the affected cuFFT.
    cap = 8192 if operand_dtype in ("float32", "complex64") else 4096
    return real_len < cap


def check_inplace_overlapping_layout(layout: StridedLayout):
    if not layout.is_unique:
        raise ValueError(
            f"In-place transform is not supported because the tensor with shape "
            f"{layout.shape} and strides {layout.strides} overlaps in memory."
        )


def _allocate_copy(
    user_operand: utils.TensorHolder,
    strides: Sequence[int],
    device_id: int | Literal["cpu"],
    stream_holder,
) -> utils.TensorHolder:
    """
    Allocate the internal copy that the FFT runs on, on ``device_id`` and with the given
    dense strides (see ``_fft_impl.create_key_and_copy_strides``), and copy the operand
    into it. The FFT runs on a copy when the operand is in the other memory space, and for
    C2R, because cuFFT and NVPL overwrite the C2R input. The caller makes the device
    current.

    A copy within the operand's memory space uses ``_dense_copy_assuming_contexts_set``,
    which only the holders of user operands (NumPy, CuPy, Torch) implement: it must not
    be called with an internal holder (``HostTensor``, ``CudaTensor``) in its own space.
    """
    if device_id == user_operand.device_id and tuple(strides) == tuple(user_operand.strides):
        if stream_holder is None:
            return user_operand._dense_copy_assuming_contexts_set()
        with stream_holder.ctx:
            return user_operand._dense_copy_assuming_contexts_set()
    tensor_class = user_operand.host_tensor_class if device_id == "cpu" else user_operand.device_tensor_class
    internal_operand = tensor_class.empty(
        user_operand.shape,
        dtype=user_operand.dtype,
        device_id=device_id,
        strides=strides,
        stream_holder=stream_holder,
    )
    internal_operand.copy_(user_operand, stream_holder=stream_holder)
    return internal_operand


def create_xt_plan_args(*, plan_traits=None, fft_abstract_type=None, operand_data_type=None, inplace=None):
    """
    Create the arguments to xt_make_plan_many() except for the handle. This is also used for
    computing the FFT key.
    """
    assert plan_traits is not None, "Internal error."
    assert fft_abstract_type is not None, "Internal error."
    assert operand_data_type is not None, "Internal error."
    assert inplace is not None, "Internal error."

    result_data_type, compute_data_type = _get_fft_result_and_compute_types(operand_data_type, fft_abstract_type)

    # The input shape to the plan should be the logical FFT shape.
    ordered_plan_shape = plan_traits.ordered_fft_out_shape if fft_abstract_type == "C2R" else plan_traits.ordered_fft_in_shape

    # Handle in-place transforms.
    if inplace:
        ordered_fft_out_shape, ostride, odistance = (
            plan_traits.ordered_fft_in_embedding_shape,
            plan_traits.istride,
            plan_traits.idistance,
        )
    else:
        ordered_fft_out_shape, ostride, odistance = (
            plan_traits.ordered_fft_out_shape,
            plan_traits.ostride,
            plan_traits.odistance,
        )

    return (
        len(ordered_plan_shape),
        ordered_plan_shape,
        plan_traits.ordered_fft_in_embedding_shape,
        plan_traits.istride,
        plan_traits.idistance,
        NAME_TO_DATA_TYPE[operand_data_type],
        ordered_fft_out_shape,
        ostride,
        odistance,
        NAME_TO_DATA_TYPE[result_data_type],
        plan_traits.fft_batch_size,
        NAME_TO_DATA_TYPE[compute_data_type],
    )


def fftw_plan_args(xt_plan_args, operand_ptr, result_ptr, fft_abstract_type, direction):
    """
    Create the arguments for fftw API based on the args created by create_xt_plan_args and
    pointers to the input and the output tensors. Note, that while the pointers to the data
    are required in planning, different pointers may be passed to the same plan in
    subsequent execute call (assuming dtype, memory layout, alignment, and inplace
    properties do not change).
    """
    (
        rank,
        n,
        inembed,
        istride,
        idist,
        input_t,
        onembed,
        ostride,
        odist,
        output_t,
        batch,
        execution_t,
    ) = xt_plan_args

    if input_t in FFTW_SUPPORTED_SINGLE:
        assert output_t in FFTW_SUPPORTED_SINGLE, "Expected single precision output for single precision input"
        precision = fftw.Precision.FLOAT
    elif input_t in FFTW_SUPPORTED_DOUBLE:
        assert output_t in FFTW_SUPPORTED_DOUBLE, "Expected double precision output for double precision input"
        precision = fftw.Precision.DOUBLE
    else:
        supported_types_str = ", ".join(DATA_TYPE_TO_NAME[dtype] for dtype in FFTW_SUPPORTED_TYPES)
        raise ValueError(
            f"Currently, the CPU FFT supports following input types: {supported_types_str}. "
            f"Got input of type {DATA_TYPE_TO_NAME[input_t]}."
        )
    kind = getattr(fftw.Kind, fft_abstract_type)
    if kind == fftw.Kind.C2C:
        supported_in_t, supported_out_t = FFTW_SUPPORTED_COMPLEX, FFTW_SUPPORTED_COMPLEX
    elif kind == fftw.Kind.C2R:
        supported_in_t, supported_out_t = FFTW_SUPPORTED_COMPLEX, FFTW_SUPPORTED_FLOAT
    else:
        assert kind == fftw.Kind.R2C
        supported_in_t, supported_out_t = FFTW_SUPPORTED_FLOAT, FFTW_SUPPORTED_COMPLEX
    if input_t not in supported_in_t:
        supported_types_str = ", ".join(DATA_TYPE_TO_NAME[dtype] for dtype in supported_in_t)
        raise ValueError(
            f"Got unsupported input data type {DATA_TYPE_TO_NAME[input_t]} "
            f"for the {fft_abstract_type} transform. "
            f"Supported types are {supported_types_str}."
        )
    assert output_t in supported_out_t, "Mismatched data type and FFT transform type"
    if direction is None:
        sign = fftw.Sign.UNSPECIFIED
    else:
        sign = fftw.Sign(direction)
    return (
        precision,
        kind,
        sign,
        rank,
        n,
        batch,
        operand_ptr,
        inembed,
        istride,
        idist,
        result_ptr,
        onembed,
        ostride,
        odist,
        fftw.PlannerFlags.ESTIMATE,
    )


def setup_options_and_execution(
    memory_space: Literal["cpu", "cuda"] | None, options, execution
) -> tuple[FFTOptions, ExecutionCUDA | ExecutionCPU]:
    # The operand's memory space is used as the default execution space when 'execution'
    # is not specified. It may be None only when 'execution' is provided explicitly.
    execution = utils.check_or_create_one_of_options(
        (ExecutionCUDA, ExecutionCPU),
        execution,
        "'execution' options",
        default_name=memory_space,
    )
    if execution.name == "cpu":
        _check_init_fftw()
        if execution.num_threads is None:
            execution = replace(execution, num_threads=_get_num_threads_default())
        if not isinstance(execution.num_threads, int) or execution.num_threads <= 0:
            raise ValueError("The 'num_threads' must be a positive integer")
    else:
        assert execution.name == "cuda"
        _check_init_cufft()
    options = utils.check_or_create_options(FFTOptions, options, "FFT options")
    return options, execution


@utils.docstring_decorator(SHARED_FFT_DOCUMENTATION, skip_missing=True)
def create_fft_key(
    plan_args: tuple,
    execution_key: tuple,
    operand_spec: tuple,
    operation_spec: tuple,
    *,
    prolog: DeviceCallable | dict[str, Any] | None = None,
    epilog: DeviceCallable | dict[str, Any] | None = None,
) -> tuple[tuple, tuple | None, tuple, tuple, tuple]:
    """
    Create an FFT key from plan_args, where the FFT runs, the operand spec, and the
    operation spec.

    This key is not designed to be serialized and used on a different machine. It is meant
    for runtime use only.

    It is the user's responsibility to augment this key with the stream in case they use
    stream-ordered memory pools.

    Args:
        plan_args: The plan arguments from create_xt_plan_args.

        execution_key: Where the FFT runs, as ``("cuda", device_id)`` or
            ``("cpu", num_threads)`` (see ``_fft_impl._resolve_execution_key``).

        operand_spec: ``(package, operand_device_id)``: the operand's package and where it
            lives (``"cpu"`` or the GPU index).

        operation_spec: ``(inplace, blocking, allocator_identity, result_layout)``:
            whether the operation overwrites its input, whether execution blocks (the
            effective value, after ``"auto"`` is resolved), ``None`` or a token for the
            custom workspace allocator (see ``_fft_impl._allocator_identity``), and the
            result-layout policy, or ``None`` when it doesn't apply (see
            ``_fft_impl._result_layout_key``).

        prolog: {prolog}

            .. experimental:: parameter

        epilog: {epilog}

            .. experimental:: parameter


    Returns:
        tuple: (plan_args, callable_data, execution_key, operand_spec, operation_spec)
        representing the FFT key.
    """
    # Prolog and epilog, if used.
    callable_data = _fft_impl._callback_key(prolog, epilog)

    # The key is based on plan arguments, callback data (a callable object of type
    # DeviceCallback or None), where the FFT runs (`execution_key`, ("cuda", device_id)
    # or ("cpu", num_threads) from _fft_impl._resolve_execution_key), the operand spec
    # (the operand's package and device), and the operation spec. The operation spec holds
    # the in-place mode, which must be explicit because it does not change the plan
    # arguments, the effective blocking, the allocator identity, and the result-layout
    # policy when it applies.
    return plan_args, callable_data, execution_key, operand_spec, operation_spec


# The memory spaces each operand package supports, for create_key_from_metadata.
_PACKAGE_MEMORY_SPACES = {"numpy": ("cpu",), "cupy": ("cuda",), "torch": ("cpu", "cuda")}

_CUDA_TYPES_TO_CUFFT_TYPE = {
    (cudaDataType.CUDA_C_32F, cudaDataType.CUDA_C_32F): cufft.Type.C2C,
    (cudaDataType.CUDA_R_32F, cudaDataType.CUDA_C_32F): cufft.Type.R2C,
    (cudaDataType.CUDA_C_32F, cudaDataType.CUDA_R_32F): cufft.Type.C2R,
    (cudaDataType.CUDA_C_64F, cudaDataType.CUDA_C_64F): cufft.Type.Z2Z,
    (cudaDataType.CUDA_R_64F, cudaDataType.CUDA_C_64F): cufft.Type.D2Z,
    (cudaDataType.CUDA_C_64F, cudaDataType.CUDA_R_64F): cufft.Type.Z2D,
}


def estimate_workspace_size(
    key: FFTKey,
    *,
    technique: str = "default",
    handle: int | None = None,
) -> int:
    """
    Estimate the workspace size in bytes for the given FFT key.

    Args:
        key: The FFT key returned by :meth:`FFT.create_key` or
          :meth:`FFT.create_key_from_metadata`.

        technique: The estimation technique to use.

          - ``"default"``: Uses ``cufftEstimateMany``, which returns
            the workspace size for default plan settings without
            requiring a handle. Does not support half or bfloat16
            precision keys.
          - ``"refined"``: Uses ``cufftXtGetSizeMany``, which requires
            a ``handle`` and returns the workspace size accounting for
            any settings in the handle (e.g., plan properties).
            With a freshly-created handle, this returns the
            same value as ``"default"``.

        handle: A cuFFT handle as returned by
          ``nvmath.bindings.cufft.create()``. Required when
          ``technique="refined"``; ignored otherwise. The caller is
          responsible to ensure the handle was created on the same
          CUDA device that the key targets.

    Returns:
        int: The estimated workspace size in bytes.

    Semantics:
        - This function does not create a full plan. The callback data
          (prolog/epilog) in the key is ignored, as the underlying
          cuFFT size estimation APIs do not account for callbacks.

        - The returned value is 0 in two cases: (1) the key specifies
          CPU execution, since workspace management is not applicable to
          the CPU backend, or (2) the key specifies CUDA execution but
          no temporary workspace is needed for the given FFT configuration.

    .. tip::
        If an allocated operand is not available but the problem's metadata is known,
        the key can be built from it using :meth:`FFT.create_key_from_metadata`
        (see its documentation for the accepted parameters).

    .. seealso::
        :meth:`FFT.create_key`, :meth:`FFT.create_key_from_metadata`
    """
    if technique not in ("default", "refined"):
        raise ValueError(f"technique must be 'default' or 'refined', got {technique!r}.")

    validated_key = _fft_impl._validate_key_structure(key)
    plan_args, _, execution_tuple, _, _ = validated_key

    assert execution_tuple[0] in ("cpu", "cuda"), (
        f"Internal error: expected execution_tuple[0] to be 'cuda' or 'cpu', got {execution_tuple[0]!r}."
    )
    if execution_tuple[0] == "cpu":
        return 0

    if technique == "refined":
        if handle is None:
            raise ValueError("A cuFFT handle is required when technique='refined'.")
        return cufft.xt_get_size_many(handle, *plan_args)

    # technique == "default"
    inputtype = plan_args[5]
    outputtype = plan_args[9]
    cufft_type = _CUDA_TYPES_TO_CUFFT_TYPE.get((inputtype, outputtype))
    if cufft_type is None:
        raise ValueError(
            f"technique='default' (cufftEstimateMany) does not support "
            f"the data types in this key (inputtype={inputtype}, "
            f"outputtype={outputtype}). Use technique='refined' instead."
        )
    return cufft.estimate_many(
        plan_args[0],  # rank
        plan_args[1],  # n
        plan_args[2],  # inembed
        plan_args[3],  # istride
        plan_args[4],  # idist
        plan_args[6],  # onembed
        plan_args[7],  # ostride
        plan_args[8],  # odist
        cufft_type,
        plan_args[10],  # batch
    )


def set_prolog_and_epilog(handle, prolog, epilog, operand_dtype, result_dtype, logger):
    def set_callback(cbkind, cbobj, dtype):
        if cbobj is None:
            return

        assert cbkind in ["prolog", "epilog"], "Internal error."
        CBType = CBLoadType if cbkind == "prolog" else CBStoreType

        try:
            cufft.xt_set_jit_callback(handle, 0, cbobj.ltoir, cbobj.size, CBType[dtype.upper()], [cbobj.data])
        except _bindings_utils.FunctionNotFoundError as e:
            version = cufft.get_version()
            raise RuntimeError(
                f"The currently running cuFFT version {version} does not support LTO callbacks. \n"
                f"cuFFT LTO callbacks are supported starting with cuFFT 11.3, "
                f"shipped with CUDA Toolkit 12.6U2 (11.3.0) or newer. \n"
            ) from e

        log_debug = logger.isEnabledFor(logging.DEBUG)
        if logger.isEnabledFor(logging.INFO):
            logger.info(f"The specified LTO-IR {cbkind} has been set.")
        if isinstance(cbobj.ltoir, int) and log_debug:
            logger.debug(f"The {cbkind} LTO-IR pointer is {cbobj.ltoir}.")
        if log_debug:
            logger.debug(f"The {cbkind} LTO-IR size is {cbobj.size}, and data is {cbobj.data}.")

    if prolog is not None:
        set_callback("prolog", prolog, operand_dtype)
    if epilog is not None:
        set_callback("epilog", epilog, result_dtype)


class InvalidFFTState(Exception):
    pass


@utils.docstring_decorator(SHARED_FFT_DOCUMENTATION, skip_missing=False)
class FFT:
    """
    Create a stateful object that encapsulates the specified FFT computations and required
    resources. This object ensures the validity of resources during use and releases them
    when they are no longer needed to prevent misuse.

    This object encompasses all functionalities of function-form APIs :func:`fft`,
    :func:`ifft`, :func:`rfft`, and :func:`irfft`, which are convenience wrappers around it.
    The stateful object also allows for the amortization of preparatory costs when the same
    FFT operation is to be performed on multiple operands with the same problem
    specification (see :meth:`reset_operand`, :meth:`reset_operand_unchecked`,
    and :meth:`create_key` for more details).

    Using the stateful object typically involves the following steps:

    1. **Problem Specification**: Initialize the object with a defined operation and
       options.
    2. **Preparation**: Use :meth:`plan` to determine the best algorithmic implementation
       for this specific FFT operation.
    3. **Execution**: Perform the FFT computation with :meth:`execute`, which can be either
       forward or inverse FFT transformation.
    4. **Resource Management**: Ensure all resources are released either by explicitly
       calling :meth:`free` or by managing the stateful object within a context manager.

    Detailed information on each step described above can be obtained by passing in a
    :class:`logging.Logger` object to :class:`FFTOptions` or by setting the appropriate
    options in the root logger object, which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    .. versionchanged:: 0.9.0
        The `operand` parameter is now positional-only.

    Args:
        operand: {operand}

        axes: {axes}

        options: {options}

        execution: {execution}

        stream: {stream}

    Thread Safety:
        An :class:`FFT` instance should only be used by its creating thread; it is not safe
        to use concurrently from multiple threads. The free functions :func:`fft`,
        :func:`ifft`, :func:`rfft`, and :func:`irfft` each create a fresh instance per call
        and are safe to call concurrently from multiple threads.

    .. seealso::
        :meth:`plan`, :meth:`reset_operand`, :meth:`reset_operand_unchecked`,
        :meth:`release_operand`, :meth:`execute`, :meth:`create_key`

    Examples:

        >>> import cupy as cp
        >>> import nvmath

        Create a 3-D complex128 ndarray on the GPU:

        >>> shape = 128, 128, 128
        >>> a = cp.random.rand(*shape) + 1j * cp.random.rand(*shape)

        We will define a 2-D C2C FFT operation along the first two dimensions, batched along
        the last dimension:

        >>> axes = 0, 1

        Create an FFT object encapsulating the problem specification above:

        >>> f = nvmath.fft.FFT(a, axes=axes)

        Options can be provided above to control the behavior of the operation using the
        `options` argument (see :class:`FFTOptions`). Similarly, the execution space (CUDA
        or CPU) and execution options can be passed using the `execution` argument (see
        :class:`ExecutionCUDA`, :class:`ExecutionCPU`).

        Next, plan the FFT. Load and/or store callback functions can be provided to
        :meth:`plan` using the `prolog` and `epilog` option:

        >>> f.plan()

        Now execute the FFT, and obtain the result `r1` as a CuPy ndarray. The transform
        will be performed on GPU, because ``execution`` was not explicitly specified and
        ``a`` resides in GPU memory.

        >>> r1 = f.execute()

        Finally, free the FFT object's resources. To avoid this explicit call, it's
        recommended to use the FFT object as a context manager as shown below, if possible.

        >>> f.free()

        Note that all :class:`FFT` methods execute on the current stream by default.
        Alternatively, the `stream` argument can be used to run a method on a specified
        stream.

        Let's now look at the same problem with NumPy ndarrays on the CPU.

        Create a 3-D complex128 NumPy ndarray on the CPU:

        >>> import numpy as np
        >>> shape = 128, 128, 128
        >>> a = np.random.rand(*shape) + 1j * np.random.rand(*shape)

        Create an FFT object encapsulating the problem specification described earlier and
        use it as a context manager.

        >>> with nvmath.fft.FFT(a, axes=axes) as f:
        ...     f.plan()
        ...
        ...     # Execute the FFT to get the first result.
        ...     r1 = f.execute()

        All the resources used by the object are released at the end of the block.

        The operation was performed on the CPU because ``a`` resides in host memory. With
        ``execution="cuda"``, the :class:`FFT` constructor copies ``a`` to the GPU and the
        transform runs there:

        >>> with nvmath.fft.FFT(a, axes=axes, execution="cuda") as f:
        ...     f.plan()
        ...
        ...     # Execute the FFT to get the first result.
        ...     r1 = f.execute()

        If you modify ``a`` after creating the object, call ``f.reset_operand(a)``
        before ``f.execute()`` to transform the updated values.

        Further examples can be found in the `nvmath/examples/fft
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft>`_ directory.

    Notes:

        - The input must be Hermitian-symmetric when :attr:`FFTOptions.fft_type` is
          ``'C2R'``, otherwise the result is undefined. If the input was produced by an
          R2C FFT of a real operand with odd length along the last transformed axis, set
          :attr:`FFTOptions.last_axis_parity` to ``'odd'`` so the result has that
          length. The transforms are not normalized: divide the result by the product of
          its lengths along the transformed axes to recover the original values.

        - PyTorch lazy flags, including conjugation (e.g., ``x.conj()``), are not
          supported and must be resolved by the caller (see :ref:`pytorch-lazy-flags`).
    """

    def __init__(
        self,
        operand,
        /,
        *,
        axes: Sequence[int] | None = None,
        options: FFTOptions | dict[str, Any] | None = None,
        execution: ExecutionCPU | ExecutionCUDA | str | dict[str, Any] | None = None,
        stream: AnyStream | None = None,
    ):
        self.operand = operand = tensor_wrapper.wrap_operand(operand)
        # The FFT libraries cannot apply PyTorch's lazy conjugation flag. Reject it even
        # when the operand is copied, so that behavior doesn't depend on the memory space.
        check_no_lazy_conjugation(operand, name="an FFT operand")
        options, execution = setup_options_and_execution(operand.device, options, execution)
        self.options = options
        self.execution_options = execution

        self.operand_dim = len(operand.shape)

        if not axes and self.operand_dim > 3:
            raise ValueError(
                f"The tensor is {self.operand_dim}-D and FFTs in number of dimensions > 3 is not supported. The FFT "
                "axes need to be specified using the 'axes' option."
            )

        if self.operand_dim == 0:
            raise ValueError(f"The tensor is {self.operand_dim}-D (i.e. a scalar). FFT does not support scalars.")

        self.operand_data_type = operand.dtype
        self.fft_abstract_type = _fft_impl.get_default_fft_abstract_type(self.operand_data_type, options.fft_type)

        self.result_data_type, self.compute_data_type = _get_fft_result_and_compute_types(operand.dtype, self.fft_abstract_type)

        self.logger = options.logger if options.logger is not None else logging.getLogger()
        log_info = self.logger.isEnabledFor(logging.INFO)
        if log_info:
            self.logger.info(f"The FFT type is {self.fft_abstract_type}.")
            self.logger.info(
                f"The input data type is {self.operand_data_type}, and the result data type is {self.result_data_type}."
            )

        if axes is None:
            axes = range(self.operand_dim)

        # normalize axes into non-negative, distinct, in range
        self.axes = validate_axes(axes, self.operand_dim)

        if log_info:
            self.logger.info(f"The specified FFT axes are {self.axes}.")

        self.package = utils.infer_object_package(operand.tensor)

        # NumPy and CuPy don't support complex32 yet.
        if self.package in ["numpy", "cupy"] and self.result_data_type == "complex32":
            raise TypeError(
                f"The result data type {self.result_data_type} is not supported by the operand package '{self.package}'."
            )

        # The memory space is where the operand lives. Where the FFT runs is resolved once,
        # by the resolver the key builders use, so a key always names this object's device.
        # `_execution_key` is the key's execution part: ("cuda", device_id)
        # or ("cpu", num_threads).
        self.memory_space = "cpu" if operand.device_id == "cpu" else "cuda"
        self._execution_key = _fft_impl._resolve_execution_key(operand.device_id, execution)
        self.execution_space = self._execution_key[0]
        if self.execution_space == "cuda":
            self.execution_device_id = self._execution_key[1]
        else:
            self.execution_device_id = "cpu"
        self.operand_device_id = operand.device_id
        # The key's operand part, from the user's operand (`operand` is rebound to the
        # internal operand further down).
        operand_spec = (operand.name, operand.device_id)
        self.internal_op_package = self._internal_operand_package(self.package)

        # Set blocking or non-blocking behavior.
        self.blocking = _fft_impl._effective_blocking(
            self.options.blocking is True, self.operand_device_id, self.execution_space
        )
        self._allocator_identity = _fft_impl._allocator_identity(self.options.allocator, self.execution_space)
        if self.blocking:
            self.call_prologue = "This call is blocking and will return only after the operation is complete."
        else:
            self.call_prologue = (
                "This call is non-blocking and will return immediately after the operation is launched on the device."
            )

        # As long as we restrict a stateful FFT object to be used only by its
        # creating thread (see Thread Safety section in the docstring),
        # we can cache `self._cuda_scopes.local` here once on the
        # constructing thread, so that it always resolves to the same
        # per-thread `_Scopes`.
        self._cuda_scopes = (
            ThreadLocalCudaScopes(self.execution_device_id, self.blocking).local if self.execution_space == "cuda" else None
        )
        self._device_scope = self._cuda_scopes.device_scope if self._cuda_scopes is not None else contextlib.nullcontext()

        with self._device_scope:
            self._stream_resolver = create_stream_resolver_for_stateful_api(
                operand_package=self.package,
                operand_device_id=self.operand_device_id,
                execution_space=self.execution_space,
                execution_device_id=self.execution_device_id,
                logger=self.logger,
            )
            stream_holder = self._stream_resolver(stream)

            if log_info:
                self.logger.info(
                    f"The input tensor's memory space is {self.memory_space}, and the execution space "
                    f"is {self.execution_space}, with device {self.execution_device_id}."
                )

                self.logger.info(f"The specified stream for the FFT ctor is {stream_holder}.")

            # In-place FFT option, available only for C2C transforms.
            self.inplace = self.options.inplace
            if self.inplace and self.fft_abstract_type != "C2C":
                raise ValueError(
                    f"The in-place option (FFTOptions.inplace=True) is only supported for complex-to-complex FFT. "
                    f"The FFT type is '{self.fft_abstract_type}'."
                )

            # Key and plan_args computed from the user's original operand
            # before any copy occurs.
            #
            # When a copy occurs (across memory spaces or C2R), the copied operand may have
            # different strides than the original. We always compute the key from
            # the user's original operand to match what create_key() does, which
            # describes the copy (see _fft_impl.create_key_and_copy_strides).
            # This ensures:
            # 1. get_key() returns the same value as create_key() for the same operand
            # 2. reset_operand() validates against the user-facing key, which describes
            # the copy the reset makes
            # We only need one key because reset_operand() validation
            # ensures the new operand produces the same key.
            self.key_from_user_operand: tuple[tuple, tuple | None, tuple, tuple, tuple] | None = None
            self.plan_args_from_user_operand: tuple | None = None

            # The strides of the internal copy, with the operand layout and the axes they
            # were computed for (see _copy_strides).
            self._copy_layout: tuple | None = None
            copied = self.memory_space != self.execution_space or self.fft_abstract_type == "C2R"
            # Copy the operand to execution_space's device, or for C2R, if needed. The key
            # raises for an unsupported layout before anything is allocated.
            if copied:
                self.key_from_user_operand, copy_strides = self._key_and_copy_strides(operand, self.axes)
                self.plan_args_from_user_operand = self.key_from_user_operand[0]
                if log_info and self.fft_abstract_type == "C2R":
                    self.logger.info("For C2R FFT, the input is copied to avoid being overwritten by the FFT.")
                self.operand = _allocate_copy(operand, copy_strides, self.execution_device_id, stream_holder)
                # Across memory spaces, the backup holds the user's operand to handle
                # `inplace=True`; in the same space, C2R precludes `inplace=True`.
                self.operand_backup: utils.TensorHolder | None = None if self.execution_space == self.memory_space else operand
            else:
                self.operand, self.operand_backup = operand, None

            # Track whether the user has called release_operand(). This flag is
            # checked in _check_valid_operand to prevent execution after the user
            # has released their operand. It is cleared by reset_operand() and
            # reset_operand_unchecked().
            self._operand_released = False

            # For C2R transforms, cuFFT and FFTW overwrite the input buffer
            # during execute(). This flag marks the operand as stale after each
            # execute() call so that users must call reset_operand() or
            # reset_operand_unchecked() before executing again.
            self._c2r_operand_stale = False

            # For C2R with same-space CUDA, we allocated an auxiliary buffer above
            # on stream_holder. Track its allocation stream so we can ensure
            # proper ordering, for example when the buffer is freed in free().
            self.c2r_buffer_stream = None
            if self.execution_space == "cuda" and self.execution_space == self.memory_space and self.fft_abstract_type == "C2R":
                assert stream_holder is not None
                self.c2r_buffer_stream = stream_holder.obj

            operand = self.operand
            # Class invariant: self.internal_operand_layout always reflects the layout of
            # self.operand. For same-space this is the user's operand; for
            # cross-space it is the execution-space copy.
            self.internal_operand_layout = StridedLayout(operand.shape, operand.strides, operand.itemsize)

            self._preallocated_result: utils.TensorHolder | None = None

            if log_info:
                # Don't use self.inplace here, because we always set it to True for CPU
                # tensors.
                if self.options.inplace:
                    self.logger.info("The FFT will be performed in-place, with the result overwriting the input.")
                else:
                    self.logger.info("The FFT will be performed out-of-place.")

            # Check if FFT is supported and calculate plan traits.
            self.plan_traits = _fft_impl.compute_plan_traits(
                operand.shape,
                operand.strides,
                self.axes,
                operand.itemsize,
                operand.dtype,
                self.execution_options.name,
                self.fft_abstract_type,
                self.options.last_axis_parity,
                _RESULT_LAYOUT_IGNORED if self.options.inplace else self.options.result_layout,
                self.logger,
            )

            # Derive plan_args_from_user_operand from plan_traits if not already set.
            if self.plan_args_from_user_operand is None:
                self.plan_args_from_user_operand = create_xt_plan_args(
                    plan_traits=self.plan_traits,
                    fft_abstract_type=self.fft_abstract_type,
                    operand_data_type=self.operand_data_type,
                    inplace=self.options.inplace,
                )

            # Ensure key_from_user_operand is set (for same-device case
            # and cross-device fallback).
            if self.key_from_user_operand is None:
                self.key_from_user_operand = create_fft_key(
                    self.plan_args_from_user_operand,
                    self._execution_key,
                    operand_spec,
                    (
                        self.options.inplace,
                        self.blocking,
                        self._allocator_identity,
                        _fft_impl._result_layout_key(
                            self.options.result_layout, self.plan_traits.is_sample_interleaved, self.options.inplace
                        ),
                    ),
                )

            if log_info:
                self.logger.info(
                    f"The operand data type = {self.operand_data_type}, shape = {self.internal_operand_layout.shape}, and "
                    f"strides = {self.internal_operand_layout.strides}."
                )
            result_data_type, result_shape, result_strides = (
                (self.operand_data_type, self.internal_operand_layout.shape, self.internal_operand_layout.strides)
                if self.inplace
                else (self.result_data_type, self.plan_traits.result_shape, self.plan_traits.result_strides)
            )
            if log_info:
                self.logger.info(
                    f"The result data type = {result_data_type}, shape = {result_shape}, and strides = {result_strides}."
                )
                self.logger.info(f"The FFT batch size is {self.plan_traits.fft_batch_size}.")

            ordered_fft_out_shape, ostride, odistance = (
                (self.plan_traits.ordered_fft_in_shape, self.plan_traits.istride, self.plan_traits.idistance)
                if self.inplace
                else (self.plan_traits.ordered_fft_out_shape, self.plan_traits.ostride, self.plan_traits.odistance)
            )
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(
                    f"The plan ordered axes = {self.plan_traits.ordered_axes}, ordered input shape = "
                    f"{self.plan_traits.ordered_fft_in_shape}, ordered input embedding shape = "
                    f"{self.plan_traits.ordered_fft_in_embedding_shape}, ordered output shape = {ordered_fft_out_shape}."
                )
                self.logger.debug(
                    f"The plan input stride is {self.plan_traits.istride} with distance {self.plan_traits.idistance}."
                )
                self.logger.debug(f"The plan output stride is {ostride} with distance {odistance}.")

            # The result's package and device.
            self.result_class = operand.__class__

            # Set memory allocator.
            if self.execution_space == "cpu":
                self.allocator = None  # currently, the nvpl/fftw does not support custom workspace allocation
            else:
                self.allocator = (
                    options.allocator
                    if options.allocator is not None
                    else memory._MEMORY_MANAGER[self.internal_op_package](self.execution_device_id, self.logger)
                )

            if self.execution_space == "cpu":
                # the handle is created alongside planning
                self.handle = None
            else:
                # Create handle.
                self.handle = cufft.create()

                # Set stream for the FFT.
                cufft.set_stream(self.handle, stream_holder.ptr)  # type: ignore[union-attr]

                # Plan attributes.
                cufft.set_auto_allocation(self.handle, 0)

            self.fft_planned = False

            # Workspace lifecycle is managed by `Workspace` (allocate-on-demand,
            # reuse, mid-call release, exception cleanup, stream-ordered free).
            # The on_allocated callback re-registers the buffer with the cuFFT
            # handle via cufft.set_work_area on every fresh allocation (not on
            # reuse or the 0-byte fast path). On the CPU/nvpl/fftw path there
            # is no workspace concept, so self.workspace is left as None.
            if self.execution_space == "cuda":
                self.workspace: Workspace | None = Workspace(
                    self.allocator,
                    self.logger,
                    label="fft workspace",
                    on_allocated=lambda raw_ptr: cufft.set_work_area(self.handle, raw_ptr),
                    device_id=self.execution_device_id,
                    try_no_context=self.internal_op_package == "cupy",
                )
            else:
                self.workspace = None

            # Last event recorded by the launch scope; consumed on workspace release
            # so the free is ordered after the compute that touched the buffer.
            self.last_compute_event = None
            # Resolved in plan() once it is known whether the workspace size is tracked
            # and whether a completion event must be recorded; defaults hold until then.
            self._use_workspace = False
            self._needs_event = False
            # Built once: a lambda in execute() would turn `self` into a closure cell there,
            # slowing every attribute access on the hot path.
            self._get_last_compute_event = lambda: self.last_compute_event

            self.valid_state = True
            if log_info:
                self.logger.info("The FFT operation has been created.")

    def _check_planned(self, what):
        """ """
        if not self.fft_planned:
            raise RuntimeError(f"{what} cannot be performed before plan() has been called.")

    def get_key(
        self, *, prolog: DeviceCallable | dict[str, Any] | None = None, epilog: DeviceCallable | dict[str, Any] | None = None
    ) -> FFTKey:
        """
        Call :meth:`get_key` after :meth:`plan` to get a key for this FFT. If you passed
        a ``prolog`` or ``epilog`` to :meth:`plan`, pass the same callbacks to
        :meth:`get_key` to include them in the key. To compute a key before planning,
        use :meth:`FFT.create_key`.

        Args:
            prolog: {prolog}

                .. experimental:: parameter

            epilog: {epilog}

                .. experimental:: parameter

        Returns:
            {fft_key}

        .. seealso::
            :meth:`create_key`, :func:`estimate_workspace_size`
        """
        self._check_planned(what="Returning the key")
        # The key from __init__, with this call's callbacks.
        key = self.key_from_user_operand
        assert key is not None, "Internal error: key_from_user_operand not set."
        return create_fft_key(key[0], key[2], key[3], key[4], prolog=prolog, epilog=epilog)

    @staticmethod
    def create_key(
        operand,
        *,
        axes: Sequence[int] | None = None,
        options: FFTOptions | dict[str, Any] | None = None,
        execution: ExecutionCPU | ExecutionCUDA | str | dict[str, Any] | None = None,
        prolog: DeviceCallable | dict[str, Any] | None = None,
        epilog: DeviceCallable | dict[str, Any] | None = None,
    ) -> FFTKey:
        """
        Create a key as a compact representation of the FFT problem specification based on
        the given operand, axes and the FFT options. Note that different combinations of
        operand layout, axes and options can potentially correspond to the same underlying
        problem specification (key). Users may reuse the FFT objects when different input
        problems map to an identical key.

        Args:
            operand: {operand}

            axes: {axes}

            options: {options}

            execution: {execution}

            prolog: {prolog}

                .. experimental:: parameter

            epilog: {epilog}

                .. experimental:: parameter

        Returns:
            {fft_key}

        Notes:
            - Users may take advantage of this method to create cached version of
              :func:`fft` based on the stateful object APIs (see `caching.py
              <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/caching.py>`_
              for an example implementation).
            - This key is meant for runtime use only and not designed to be serialized or
              used on a different machine.
            - It is the user's responsibility to augment this key with the stream in case
              they use stream-ordered memory pools.
            - The operand's data is never accessed, only the metadata. When an operand is
              not at hand, an equivalent key can be built from that metadata alone
              with :meth:`create_key_from_metadata`.

        .. seealso::
            :meth:`create_key_from_metadata`, :meth:`get_key`,
            :func:`estimate_workspace_size`
        """
        operand = tensor_wrapper.wrap_operand(operand)
        # Dispatching logic leverages two independent "preferential" conditions:
        #   (C1) Single transformed axis: a bare int, a tuple/list of length 1, or
        #        axes=None with a 1-D operand (None means "all axes"); anything else
        #        falls through to the general entries.
        #   (C2) Trivial options and execution (execution is None and options is None or an
        #        empty dict): skips resolving options/execution.
        # These two conditions compose into a 2x2 over the entry points,
        # and when neither holds we call the fully general create_key.

        _ta = type(axes)
        C1 = (len(operand.shape) == 1) if axes is None else (len(axes) == 1 if (_ta is tuple or _ta is list) else _ta is int)
        C2 = execution is None and (options is None or (type(options) is dict and not options))

        if C2:
            if C1:
                return _fft_impl.create_key_single_axis_with_options_and_execution_none_equal_none(
                    operand.shape,
                    operand.strides,
                    axes,
                    operand.dtype,
                    operand.name,
                    operand.device_id,
                    prolog,
                    epilog,
                )
            return _fft_impl.create_key_with_options_and_execution_none_equal_none(
                operand.shape,
                operand.strides,
                axes,
                operand.dtype,
                operand.name,
                operand.device_id,
                prolog,
                epilog,
            )

        if C1:
            return _fft_impl.create_key_single_axis(
                operand.shape,
                operand.strides,
                axes,
                operand.dtype,
                options,
                operand.name,
                operand.device_id,
                execution,
                prolog,
                epilog,
            )

        # neither C1 nor C2: fully general
        return _fft_impl.create_key(
            operand.shape,
            operand.strides,
            axes,
            operand.dtype,
            options,
            operand.name,
            operand.device_id,
            execution,
            prolog,
            epilog,
        )

    @staticmethod
    def create_key_from_metadata(
        package: Literal["numpy", "cupy", "torch"],
        shape: Sequence[int],
        dtype: str | np.dtype | type[np.generic],
        memory_space: Literal["cpu", "cuda"] | int,
        *,
        strides: Sequence[int] | None = None,
        strides_in_bytes: bool = False,
        axes: Sequence[int] | None = None,
        options: FFTOptions | dict[str, Any] | None = None,
        execution: ExecutionCPU | ExecutionCUDA | str | dict[str, Any] | None = None,
        prolog: DeviceCallable | dict[str, Any] | None = None,
        epilog: DeviceCallable | dict[str, Any] | None = None,
    ) -> FFTKey:
        """
        .. experimental:: method

        Create an FFT key from metadata.

        This is the metadata-based counterpart to :meth:`create_key`. Rather than a live
        operand, it describes the problem through the operand's layout (``package``,
        ``shape``, ``dtype``, ``memory_space``, and optionally ``strides``). This is useful
        when an operand is yet to be allocated but its layout is already known, for
        example to estimate the workspace size (see :func:`estimate_workspace_size`)
        ahead of allocation.

        Args:
            package: The operand's package, ``"numpy"``, ``"cupy"``, or ``"torch"``: the
                counterpart of a live operand's package in :meth:`create_key`. The FFT
                returns its result in this package. ``"numpy"`` requires
                ``memory_space="cpu"`` and ``"cupy"`` requires a GPU (``"cuda"`` or a
                device id).

            .. versionadded:: 1.1.0

            shape: Sequence of ints (extent of each dimension in number of elements).

            dtype: The data-type name (e.g. ``"complex64"``, ``"float32"``), or an
                equivalent :class:`numpy.dtype` or NumPy scalar type (e.g.
                ``numpy.complex64``). ``"complex32"`` has no NumPy equivalent and must be
                given as a name.

            .. versionchanged:: 1.1.0
                ``dtype`` also accepts a :class:`numpy.dtype` or NumPy scalar type.

            memory_space: Where the operand is stored, as a string or an int. A string
                must be ``"cpu"`` or ``"cuda"``; ``"cuda"`` means GPU 0. An int is the
                device id of a specific GPU. It is also the default execution space when
                ``execution`` is not given.

            .. versionchanged:: 1.1.0
                ``memory_space`` also accepts a GPU device id.

            strides: Sequence of ints (in number of elements per dimension).
                If omitted, a C-contiguous (row-major) layout is assumed.

            strides_in_bytes: When ``True``, ``strides`` are interpreted as byte strides
                and converted to element strides internally. Each byte stride must be
                divisible by the element size (itemsize); otherwise a :class:`ValueError`
                is raised. Defaults to ``False``, in which case ``strides`` are element
                strides.

            .. versionadded:: 1.1.0

            axes: {axes}

            options: {options}

            execution: Specify execution space options for the FFT as a
                :class:`ExecutionCUDA` or :class:`ExecutionCPU` object. Alternatively, a
                string ('cuda' or 'cpu'), or a `dict` with the 'name' key set to 'cpu' or
                'cuda' and optional parameters relevant to the given execution space. If
                not specified, the execution space defaults to ``memory_space``.

            prolog: {prolog}

            epilog: {epilog}

        Returns:
            {fft_key}

        Examples:
            Build a key from metadata (a contiguous CuPy array on the GPU) and use it to
            estimate the cuFFT workspace size, without allocating an operand. Omitting
            ``strides`` assumes a C-contiguous (row-major) layout:

            >>> import nvmath
            >>> key = nvmath.fft.FFT.create_key_from_metadata(
            ...     "cupy",
            ...     (512, 512),
            ...     "complex64",
            ...     "cuda",
            ... )
            >>> nbytes = nvmath.fft.estimate_workspace_size(key)

            The key matches the one built from an equivalent live operand:

            >>> import cupy as cp
            >>> with cp.cuda.Device(0):
            ...     a = cp.empty((512, 512), dtype=cp.complex64)
            >>> key == nvmath.fft.FFT.create_key(a, execution="cuda")
            True

            For an operand on another GPU, give its device id as ``memory_space``.
            The key stores the GPU the FFT runs on, so it differs from
            the device-0 key above and matches :meth:`create_key`
            for a live operand on GPU 1:

            >>> key1 = nvmath.fft.FFT.create_key_from_metadata(
            ...     "cupy",
            ...     (512, 512),
            ...     "complex64",
            ...     1,
            ... )
            >>> key1 == key
            False

        .. seealso::
            :meth:`create_key`, :meth:`get_key`, :func:`estimate_workspace_size`
        """
        if type(dtype) is not str:
            dtype = _numpy_dtype_name(np.dtype(dtype))

        # `memory_space` is where the operand is, the counterpart of `operand.device_id` in
        # create_key: "cpu", or a GPU as "cuda" (device 0, like ExecutionCUDA) or its id.
        if memory_space == "cpu":
            operand_device_id: int | Literal["cpu"] = "cpu"
        elif memory_space == "cuda":
            operand_device_id = 0
        elif type(memory_space) is int and memory_space >= 0:
            operand_device_id = memory_space
        else:
            raise ValueError(
                f"The 'memory_space' must be 'cpu' or 'cuda', or a GPU device id (a non-negative int), got {memory_space!r}."
            )

        package_memory_spaces = _PACKAGE_MEMORY_SPACES.get(package)
        if package_memory_spaces is None:
            raise ValueError(f"The 'package' must be 'numpy', 'cupy', or 'torch', got {package!r}.")
        # A GPU device id is in memory space "cuda".
        if ("cpu" if operand_device_id == "cpu" else "cuda") not in package_memory_spaces:
            raise ValueError(f"The package {package!r} doesn't support memory_space {memory_space!r}.")

        # Same dispatching logic as create_key.
        # A scalar-int shape means a 1-D operand: mirror as_tuple() (used downstream in
        # _fft_impl) so a bare int does not reach len() here (it has no __len__).
        _ta = type(axes)
        _shape_ndim = 1 if isinstance(shape, int) else len(shape)
        C1 = (_shape_ndim == 1) if axes is None else (len(axes) == 1 if (_ta is tuple or _ta is list) else _ta is int)
        C2 = execution is None and (options is None or (type(options) is dict and not options))

        if C2:
            if C1:
                return _fft_impl.create_key_single_axis_with_options_and_execution_none_equal_none(
                    shape,
                    strides,
                    axes,
                    dtype,
                    package,
                    operand_device_id,
                    prolog,
                    epilog,
                    strides_in_bytes,
                )
            return _fft_impl.create_key_with_options_and_execution_none_equal_none(
                shape,
                strides,
                axes,
                dtype,
                package,
                operand_device_id,
                prolog,
                epilog,
                strides_in_bytes,
            )

        if C1:
            return _fft_impl.create_key_single_axis(
                shape,
                strides,
                axes,
                dtype,
                options,
                package,
                operand_device_id,
                execution,
                prolog,
                epilog,
                strides_in_bytes,
            )

        # neither C1 nor C2: fully general
        return _fft_impl.create_key(
            shape,
            strides,
            axes,
            dtype,
            options,
            package,
            operand_device_id,
            execution,
            prolog,
            epilog,
            strides_in_bytes,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.free()

    def _check_valid_fft(self, *args, **kwargs):
        """
        Check if FFT object is alive and well.
        """
        if not self.valid_state:
            raise InvalidFFTState("The FFT object cannot be used after resources are free'd")

    def _free_plan_resources(self, exception: Exception | None = None) -> bool:
        """
        Free resources allocated in planning.
        """

        if self.workspace is not None:
            self.workspace.set_size(0)
        self.fft_planned = False
        return True

    def _internal_operand_package(self, package_name):
        if self.execution_space == "cuda":
            return package_name if package_name != "numpy" else "cuda"
        else:
            return package_name if package_name != "cupy" else "cupy_host"

    def _allocate_result_operand(self, stream_holder: StreamHolder | None, log_debug, no_context: bool = False):
        """Allocate the output tensor.

        If ``no_context`` is ``True``, the output is allocated without entering the device
        or stream context, and ``stream_holder`` is ignored. The caller must have made the
        execution device and ``stream_holder``'s stream current, and the result class must
        implement ``_empty_assuming_contexts_set``. Pass the workspace's
        ``supports_no_context`` so the output and workspace allocations agree.
        """
        if log_debug:
            self.logger.debug("Beginning output (empty) tensor creation...")
            self.logger.debug(
                f"The output tensor shape = {self.plan_traits.result_shape} with strides = "
                f"{self.plan_traits.result_strides} and data type '{self.result_data_type}'."
            )
        result_class = self.result_class
        if no_context:
            result = result_class._empty_assuming_contexts_set(  # type: ignore[attr-defined]
                self.plan_traits.result_shape,
                self.result_data_type,
                self.plan_traits.result_strides,
            )
        else:
            result = result_class.empty(
                self.plan_traits.result_shape,
                self.execution_device_id,
                dtype=self.result_data_type,
                strides=self.plan_traits.result_strides,
                stream_holder=stream_holder,
            )
        if log_debug:
            self.logger.debug("The output (empty) tensor has been created.")
        return result

    def _get_validate_direction(self, direction):
        if isinstance(direction, str) and (d := direction.upper()) in ["FORWARD", "INVERSE"]:
            direction = FFTDirection[d]
        else:
            direction = FFTDirection(direction)

        if self.fft_abstract_type == "C2R":
            if direction != FFTDirection.INVERSE:
                raise ValueError(
                    f"The specified direction {direction.name} is not compatible with the FFT type '{self.fft_abstract_type}'."
                )
        elif self.fft_abstract_type == "R2C":  # noqa: SIM102
            if direction != FFTDirection.FORWARD:
                raise ValueError(
                    f"The specified direction {direction.name} is not compatible with the FFT type '{self.fft_abstract_type}'."
                )
        return direction

    @utils.precondition(_check_valid_fft)
    @utils.atomic(_free_plan_resources, method=True)
    def plan(
        self,
        *,
        prolog: DeviceCallable | dict[str, Any] | None = None,
        epilog: DeviceCallable | dict[str, Any] | None = None,
        stream: AnyStream | None = None,
        direction: FFTDirection | str | int | None = None,
    ):
        """Plan the FFT.

        Args:
            prolog: {prolog}

                .. experimental:: parameter

            epilog: {epilog}

                .. experimental:: parameter

            stream: {stream}

            direction: If specified, the same direction must be passed to subsequent
                :meth:`execute` calls. It may be used as a hint to optimize C2C planning for
                CPU FFT calls.
        """
        log_info = self.logger.isEnabledFor(logging.INFO)
        log_debug = self.logger.isEnabledFor(logging.DEBUG)

        if self.fft_planned:
            if log_debug:
                self.logger.debug("The FFT has already been planned, and redoing the plan is not supported.")
            return

        with self._device_scope:
            if self.execution_space == "cpu":
                stream_holder = None
                if prolog is not None or epilog is not None:
                    raise ValueError("The 'prolog' and 'epilog' are not supported with CPU 'execution'.")
            else:
                stream_holder = self._stream_resolver(stream)

                # Set stream for the FFT.
                cufft.set_stream(self.handle, stream_holder.ptr)  # type: ignore[union-attr]

                # Set LTO-IR callbacks, if present.
                prolog = utils.check_or_create_options(DeviceCallable, prolog, "prolog", keep_none=True)
                epilog = utils.check_or_create_options(DeviceCallable, epilog, "epilog", keep_none=True)
                if not _is_lto_supported_shape(
                    self.plan_traits,
                    self.fft_abstract_type,
                    self.operand_data_type,
                    prolog,
                    epilog,
                ):
                    cb_kind = "prologs" if self.fft_abstract_type == "R2C" else "epilogs"
                    raise ValueError(
                        f"CUFFT_NOT_SUPPORTED\n"
                        f"cuFFT 12.3.x (CUDA 13.3) does not support LTO {cb_kind} for "
                        f"{self.fft_abstract_type} FFT. "
                        f"As a workaround, you may: "
                        f"1. upgrade to CUDA 13.4 or later, "
                        f"2. apply the callback only on the complex side (epilog for R2C, prolog for C2R), "
                        f"3. adjust the real operand size to comprise prime factors not larger than 127"
                    )
                set_prolog_and_epilog(self.handle, prolog, epilog, self.operand_data_type, self.result_data_type, self.logger)

            # Get all the arguments to xt_make_plan_many except for the first (the handle).
            if self.inplace:
                check_inplace_overlapping_layout(self.internal_operand_layout)
                if self.operand_backup is not None:
                    backup_layout = StridedLayout(
                        self.operand_backup.shape, self.operand_backup.strides, self.operand_backup.itemsize
                    )
                    check_inplace_overlapping_layout(backup_layout)

            plan_args = create_xt_plan_args(
                plan_traits=self.plan_traits,
                fft_abstract_type=self.fft_abstract_type,
                operand_data_type=self.operand_data_type,
                inplace=self.inplace,
            )

            if log_debug:
                self.logger.debug(f"The FFT key (sans callback) is {self.key_from_user_operand}.")

                self.logger.debug(
                    f"The operand CUDA type is {NAME_TO_DATA_TYPE[self.operand_data_type].name}, and the result CUDA type is "
                    f"{NAME_TO_DATA_TYPE[self.result_data_type].name}."
                )
                self.logger.debug(f"The CUDA type used for compute is {NAME_TO_DATA_TYPE[self.compute_data_type].name}.")
            if log_info:
                self.logger.info("Starting FFT planning...")

            if self.execution_space == "cpu":
                if direction is not None:
                    direction = self._get_validate_direction(direction)
                if self.inplace:
                    result_ptr = self.operand.data_ptr
                else:
                    # cuFFT API requires passing pointers to the input and output during
                    # planning. Passing different pointers to (properly strided and
                    # aligned) data in subsequent execute calls is supported, but it is
                    # not clear what planning is allowed to do with the provided pointers.
                    # For one, planning can compare the two pointers for equality to
                    # decide if it is inplace or out-of-place operation. To avoid subtle
                    # issues, just preallocate the result tensor earlier.
                    self._preallocated_result = self._allocate_result_operand(None, log_debug)
                    result_ptr = self._preallocated_result.data_ptr  # type: ignore[attr-defined, union-attr]
                precision, *plan_args = fftw_plan_args(
                    plan_args,
                    self.operand.data_ptr,
                    result_ptr,
                    fft_abstract_type=self.fft_abstract_type,
                    direction=direction,
                )
                with utils.host_call_ctx(timing=log_info) as elapsed:
                    fftw.plan_with_nthreads(precision, self.execution_options.num_threads)  # type: ignore[union-attr]
                    try:
                        assert self.handle is None
                        self.handle = fftw.plan_many(precision, *plan_args)
                    except OverflowError as e:
                        raise ValueError(
                            "Currently, the CPU FFT only supports the problem sizes that "
                            "can be expressed as 32-bit signed integer. "
                            "Tensors with shape extents or stride larger than "
                            "`2147483647` are not currently supported."
                        ) from e
            else:
                assert stream_holder is not None
                assert self._cuda_scopes is not None

                # Planning uses no operand or workspace memory: no last_compute_event.
                with self._cuda_scopes.launch_scope(stream_holder, timing=log_info) as (_, elapsed):
                    assert self.workspace is not None  # cuda execution space => workspace was created
                    self.workspace.set_size(int(cufft.xt_make_plan_many(self.handle, *plan_args)))

                # Record whether a workspace is needed.
                self._use_workspace = self.workspace.size != 0
                # Even without scratch workspace, C2R needs a completion event
                # to order freeing its private input copy after cuFFT finishes.
                self._needs_event = self._use_workspace or self.fft_abstract_type == "C2R" or self.blocking

            self.fft_planned = True

            if log_info and elapsed.data is not None:
                self.logger.info(f"The FFT planning phase took {elapsed.data:.3f} ms to complete.")

    def _maybe_wait_c2r_aux_buffer_on_last_compute(self):
        """
        (private) Make the C2R same-space auxiliary buffer's alloc stream
        wait on ``self.last_compute_event``, so any in-flight compute using
        the buffer is ordered before its (potentially stream-ordered-async)
        free. No-op in every other configuration, or when there is no
        outstanding compute event.
        """
        if (
            self.execution_space == self.memory_space
            and self.fft_abstract_type == "C2R"
            and self.c2r_buffer_stream is not None
            and self.last_compute_event is not None
        ):
            self.c2r_buffer_stream.wait(self.last_compute_event)

    def _reset_axes(self, operand, axes) -> tuple[int, ...]:
        """
        (private) The FFT axes a reset uses: the current ones for ``None``, else ``axes``
        normalized against the new operand's rank, which a reset can change.
        Unlike in __init__, ``None`` does not mean all axes: in a reset, an argument that
        is not passed leaves the object unchanged.
        """
        if axes is None:
            return self.axes
        # Normalize the axes as __init__ does (e.g. -1 is the new operand's last axis) and
        # reject out-of-range or repeated ones: the key and the plan traits expect
        # non-negative, distinct axes (the traits code indexes the shape with them).
        return validate_axes(axes, len(operand.shape))

    def _reset_operand_validate(self, operand, normalized_axes: tuple[int, ...]):
        """(private method) Validate operand compatibility.
        This method is used by :meth:`reset_operand` to validate that the new
        user-provided operand satisfies all the requirements listed in
        the :meth:`reset_operand` docstring.

        Args:
            operand: The new operand tensor to validate.
            normalized_axes: The normalized FFT axes for the new
                             operand (see :meth:`_reset_axes`).

        Raises:
            TypeError: If the library package doesn't match.
            ValueError: If the data type or device doesn't match, or if the
                        operand's traits are incompatible with the original operand.
        """

        # Validate package match
        package = utils.infer_object_package(operand.tensor)
        if self.package != package:
            message = f"Library package mismatch: '{self.package}' => '{package}'"
            raise TypeError(message)

        check_no_lazy_conjugation(operand, name="an FFT operand")

        # Validate data type match
        utils.check_attribute_match(self.operand_data_type, operand.dtype, "data type")

        # Validate device match
        # In principle, we could support memory_space change, but it would require
        # updating self.memory_space and dependent properties like self.blocking,
        # which could be error-prone and would prevent inplace optimizations.
        operand_device_id = operand.device_id
        if operand_device_id != self.operand_device_id:

            def device_str(device_id: int | Literal["cpu"]) -> str:
                return f"cuda:{device_id}" if isinstance(device_id, int) else f"{device_id}"

            raise ValueError(
                f"The new operand must be on the same device as the original one. "
                f"The new operand's device is {device_str(operand_device_id)}, "
                f"the original device is {device_str(self.operand_device_id)}"
            )

        # Validate FFT plan compatibility using key_from_user_operand,
        # matches create_key() behavior.
        # key_from_user_operand is always set after __init__.
        assert self.key_from_user_operand is not None, "Internal error: key_from_user_operand not set."

        try:
            if self.memory_space != self.execution_space or self.fft_abstract_type == "C2R":
                # Also caches the copy layout for _reset_operand_apply.
                new_key, _ = self._key_and_copy_strides(operand, normalized_axes)
            else:
                new_key = _fft_impl.create_key(
                    operand.shape,
                    operand.strides,
                    normalized_axes,
                    operand.dtype,
                    self.options,
                    operand.name,
                    operand.device_id,
                    self.execution_options,
                    None,
                    None,
                )
        except UnsupportedLayoutError:
            new_key = None

        if self.key_from_user_operand != new_key:
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(f"The FFT key corresponding to the original operand is: {self.key_from_user_operand}.")
            if new_key is None:
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(
                        "The FFT key for the new operand cannot be computed since the layout "
                        f"(shape = {operand.shape}, strides = {operand.strides}) and axes = {normalized_axes} combination "
                        "is unsupported."
                    )
            elif self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(f"The FFT key corresponding to the new operand is: {new_key}.")
            raise ValueError(
                "The new operand's traits (data type, shape, or strides), combined with the FFT axes, are incompatible "
                "with the existing FFT plan."
            )

        # Validation passed. The immutable plan state remains valid because:
        # - key_from_user_operand == new_key
        # - plan_args_from_user_operand produces same key, get_key() returns correct value
        # The mutable operand state (axes, layout, and plan traits) is updated separately.
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug("Validation passed; the new operand is compatible with the existing plan.")

    def _prepare_reset_state(
        self, operand, axes: tuple[int, ...], *, enable_logging: bool = True
    ) -> tuple[StridedLayout, PlanTraits | None]:
        """
        Prepare the layout-dependent reset state without mutating this object.

        ``None`` for the returned traits means that the current traits remain valid.
        """
        new_layout = StridedLayout(operand.shape, operand.strides, operand.itemsize)
        new_plan_traits = None
        if axes != self.axes or new_layout != self.internal_operand_layout:
            new_plan_traits = _fft_impl.compute_plan_traits(
                operand.shape,
                operand.strides,
                axes,
                operand.itemsize,
                operand.dtype,
                self.execution_options.name,
                self.fft_abstract_type,
                self.options.last_axis_parity,
                _RESULT_LAYOUT_IGNORED if self.options.inplace else self.options.result_layout,
                # reset_operand_unchecked() skips the DEBUG trace of the plan traits.
                # The null logger, not None, keeps an unsupported layout raising
                # as in reset_operand().
                self.logger if enable_logging else NULL_PLAN_TRAITS_LOGGER,
            )
        return new_layout, new_plan_traits

    def _commit_reset_state(
        self,
        operand,
        operand_backup,
        axes: tuple[int, ...],
        layout: StridedLayout,
        plan_traits: PlanTraits | None,
    ):
        """Commit fully prepared mutable operand state."""
        self.operand = operand
        self.operand_backup = operand_backup
        self.axes = axes
        self.operand_dim = len(operand.shape)
        self.internal_operand_layout = layout
        self._operand_released = False
        self._c2r_operand_stale = False
        if plan_traits is not None:
            self.plan_traits = plan_traits
            # A CPU result preallocated by plan() has the previous result layout.
            self._preallocated_result = None

    def _update_layout_and_plan_traits_if_needed(self, *, enable_logging: bool = True):
        """
        Update layout-derived state after an unchecked direct operand swap.

        This method is used only when execution and memory space match, the transform is
        not C2R, and the FFT axes are unchanged.

        When are plan traits recomputed?

        ===========================  ==============  ===================
        Internal operand             Layout changed  Plan traits updated
        ===========================  ==============  ===================
        Same shape and strides       No              No
        Different shape or strides   Yes             Yes
        ===========================  ==============  ===================
        """
        new_layout = StridedLayout(self.operand.shape, self.operand.strides, self.operand.itemsize)
        if new_layout == self.internal_operand_layout:
            return
        layout, plan_traits = self._prepare_reset_state(self.operand, self.axes, enable_logging=enable_logging)
        self._commit_reset_state(self.operand, self.operand_backup, self.axes, layout, plan_traits)

    def _key_and_copy_strides(self, operand, axes: tuple[int, ...]) -> tuple[tuple, tuple[int, ...]]:
        """
        The key (without callbacks) for ``operand`` along ``axes``, and the strides of the
        internal copy of ``operand`` (C2R or across memory spaces), which the key describes
        (see ``_fft_impl.create_key_and_copy_strides``). Caches the copy strides by the
        operand's shape and strides and ``axes``.
        """
        key, copy_strides = _fft_impl.create_key_and_copy_strides(
            operand.shape,
            operand.strides,
            axes,
            operand.dtype,
            self.options,
            operand.name,
            operand.device_id,
            self.execution_options,
        )
        self._copy_layout = (tuple(operand.shape), tuple(operand.strides), axes, copy_strides)
        return key, copy_strides

    def _copy_strides(self, operand, axes: tuple[int, ...]) -> tuple[int, ...]:
        """
        The strides of the internal copy of ``operand`` along ``axes``, from the cache
        when the operand's shape and strides and ``axes`` are unchanged.
        """
        cached = self._copy_layout
        if cached is not None and cached[:3] == (tuple(operand.shape), tuple(operand.strides), axes):
            return cached[3]
        return self._key_and_copy_strides(operand, axes)[1]

    def _reset_operand_apply(self, operand, stream_holder: StreamHolder | None, axes: tuple[int, ...]):
        """(private method) Apply a validated reset: install or copy the operand, and update
        layout information. This method is used by ``reset_operand()`` after validation has
        passed. It performs the following operations:

        1. Copies the operand tensor if necessary (reallocates when shape changed), ordered
           on the stream that ``reset_operand()`` resolved before changing any state
        2. Updates internal_operand_layout and plan_traits if needed

        Args:
            operand: The validated operand tensor to use.
            stream_holder: The stream to use for execution, resolved by ``reset_operand()``.
            axes: The normalized axes for the new operand.
        """

        log_info = self.logger.isEnabledFor(logging.INFO)

        needs_reallocation = False
        if self.execution_space == self.memory_space and self.fft_abstract_type != "C2R":
            # The FFT runs on the user's operand.
            new_operand, new_operand_backup = operand, None
        else:
            # The FFT runs on an internal copy. Allocate a new one when the previous one was
            # released, when the new operand has a different shape (e.g., same FFT key but
            # rearranged batch dimensions), or when the copy layout changes (e.g. a square
            # `a` copied in K order, then `a.T` with the FFT along axis 0). copy_() rejects
            # incompatible shapes due to broadcasting, and the underlying tensor type varies
            # across backends, so there is no uniform reshape; we reallocate instead.
            copy_strides = self._copy_strides(operand, axes)
            needs_reallocation = (
                self._operand_released
                or self.operand.shape != operand.shape
                or copy_strides != self.internal_operand_layout.strides
            )
            if log_info and self.fft_abstract_type == "C2R":
                self.logger.info("For C2R FFT, the input is copied to avoid being overwritten by the FFT.")
            if needs_reallocation:
                # The old self.operand buffer is implicitly released here (replaced by
                # the new allocation). For the C2R same-space case this is an internal
                # aux buffer the user cannot stream-order against; otherwise it is a
                # cross-space mirror (cross-space operations are blocking).
                # When the operand was already released, release_operand() already
                # performed this ordering, so we skip it here.
                if not self._operand_released:
                    self._maybe_wait_c2r_aux_buffer_on_last_compute()
                new_operand = _allocate_copy(operand, copy_strides, self.execution_device_id, stream_holder)
            else:
                new_operand = self.operand
                new_operand.copy_(operand, stream_holder=stream_holder)
            # Across memory spaces, the backup holds the user's operand.
            new_operand_backup = None if self.execution_space == self.memory_space else operand

        layout, plan_traits = self._prepare_reset_state(new_operand, axes)
        self._commit_reset_state(new_operand, new_operand_backup, axes, layout, plan_traits)

        if (
            needs_reallocation
            and self.execution_space == "cuda"
            and self.execution_space == self.memory_space
            and self.fft_abstract_type == "C2R"
        ):
            assert stream_holder is not None
            self.c2r_buffer_stream = stream_holder.obj

        # Log final result layout
        if log_info:
            self.logger.info(
                f"The reset operand shape = {self.internal_operand_layout.shape}, "
                f"and strides = {self.internal_operand_layout.strides}."
            )
        result_shape, result_strides = (
            (self.internal_operand_layout.shape, self.internal_operand_layout.strides)
            if self.inplace
            else (self.plan_traits.result_shape, self.plan_traits.result_strides)
        )
        if log_info:
            self.logger.info(f"The result shape = {result_shape}, and strides = {result_strides}.")
            self.logger.info("The operand has been reset to the specified operand.")

    @utils.precondition(_check_valid_fft)
    def reset_operand(self, operand, *, axes: Sequence[int] | None = None, stream: AnyStream | None = None):
        """
        Reset the operand held by this :class:`FFT` instance to a new compatible
        operand for subsequent execution.

        Args:
            operand: A tensor (ndarray-like object) compatible with the previous one.
                The new operand is considered compatible if all the
                following properties match with the previous one:

                - The problem specification key for the new operand along ``axes``.
                  Generally the keys will match if the operand shares the same layout
                  (shape, strides and data type). The keys may still match for certain
                  operands with a different layout (shape, rank or strides), see
                  :meth:`create_key` for details.
                - The package that the new operand belongs to.
                - The memory space of the new operand (CPU or GPU).
                - The device that new operand belongs to if it is on GPU.

            axes: The axes along which the FFT runs on the new operand:

                - If ``None`` (the default), the FFT keeps its current axes.
                - If a sequence of ints, the FFT runs on those axes of the new operand.

                The new operand and the axes together determine whether the plan can be
                reused (see ``operand``). For example, a plan for ``a`` along axis 1 can
                be reused for ``a.T`` along axis 0, which is the same transform (see the
                example below).

                .. note::
                    ``None`` does not mean the same as in the :class:`FFT` constructor and
                    :meth:`create_key`, where it selects all axes of the operand. In a
                    reset, ``None`` leaves the axes unchanged. To run the FFT on all axes
                    of the new operand, pass them explicitly, e.g.
                    ``axes=range(operand.ndim)``.

            stream: {stream}

        Semantics:
            - If execution space == memory space and the FFT is not a C2R transform:
              operand reference update with no data copying.

            - If execution space == memory space, the FFT is a C2R transform:
              one data copy to an auxiliary tensor, required to prevent cuFFT from
              overwriting the user's input.

            - If execution space != memory space:
              data must be copied between different memory spaces.

        Examples:

            >>> import cupy as cp
            >>> import nvmath

            Create a 3-D complex128 ndarray on the GPU:

            >>> shape = 128, 128, 128
            >>> a = cp.random.rand(*shape) + 1j * cp.random.rand(*shape)

            Create an FFT object as a context manager

            >>> axes = 0, 1
            >>> with nvmath.fft.FFT(a, axes=axes) as f:
            ...     # Plan the FFT
            ...     f.plan()
            ...
            ...     # Execute the FFT to get the first result.
            ...     r1 = f.execute()
            ...
            ...     # Reset the operand to a new CuPy ndarray.
            ...     b = cp.random.rand(*shape) + 1j * cp.random.rand(*shape)
            ...     f.reset_operand(b)
            ...
            ...     # Execute to get the new result corresponding to the updated operand.
            ...     r2 = f.execute()

            With :meth:`reset_operand`, minimal overhead is achieved as problem
            specification and planning are only performed once.
            However it still performs validation to ensure that the operand is compatible
            with the original, and, if enabled, logging. See :meth:`reset_operand_unchecked`
            for an alternative when the caller has already validated the operand or chooses
            to skip validation and logging.

            For the particular example above, explicitly calling :meth:`reset_operand` is
            equivalent to updating the operand in-place, i.e, replacing
            ``f.reset_operand(b)`` with ``a[:]=b``. Note that updating the operand in-place
            should be adopted with caution as it can only yield the expected result and
            incur no additional copies under the additional constraints below:

                - The operation is not a complex-to-real (C2R) FFT.
                - The operand's memory matches the FFT execution space. More precisely, the
                  operand memory space should be accessible from the execution space (CPU or
                  CUDA).

            For more details, please refer to `inplace update example
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/example05_stateful_inplace.py>`_.

            The new operand may also have a different layout or FFT axes, as long as the
            key still matches. For example, an FFT along axis 1 of a 2-D ndarray can be
            reused for its transpose along axis 0 (the same transforms), without creating
            a new plan:

            >>> a = cp.random.rand(64, 128) + 1j * cp.random.rand(64, 128)
            >>> with nvmath.fft.FFT(a, axes=(1,)) as f:
            ...     f.plan()
            ...     r1 = f.execute()
            ...
            ...     # Reuse the plan for a.T along axis 0: r2 equals r1.T.
            ...     f.reset_operand(a.T, axes=(0,))
            ...     r2 = f.execute()

        .. seealso::
            :meth:`reset_operand_unchecked`, :meth:`release_operand`
        """
        if self.logger.isEnabledFor(logging.INFO):
            self.logger.info("Resetting operand...")

        if operand is None:
            raise ValueError("reset_operand() requires a valid operand.")

        with self._device_scope:
            operand = tensor_wrapper.wrap_operand(operand)
            normalized_axes = self._reset_axes(operand, axes)
            self._reset_operand_validate(operand, normalized_axes)
            # Resolve the stream before changing any state, so that an
            # invalid stream leaves the object as it was.
            stream_holder = self._stream_resolver(stream)
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info(f"The specified stream for reset_operand() is {stream_holder}.")
            self._reset_operand_apply(operand, stream_holder, normalized_axes)

    def reset_operand_unchecked(self, operand, *, axes: Sequence[int] | None = None, stream: AnyStream | None = None):
        """
        .. experimental:: method

        Reset the operand as :meth:`reset_operand` does, but skip its operand-compatibility
        checks and logging.

        Args:
            operand: A tensor (ndarray-like object) that is **guaranteed** by the user
                to be compatible with the original operand used during planning.
                See the ``operand`` parameter in :meth:`reset_operand` for the definition
                of compatibility.

            axes: Same meaning as the ``axes`` parameter in :meth:`reset_operand`
                (``None``, the default, keeps the current axes, unlike in the :class:`FFT`
                constructor), and **guaranteed** by the user to be compatible for the new
                operand.

            stream: {stream}

        Returns:
            None

        Semantics:
            The semantics are the same as in :meth:`reset_operand`, except that this method
            skips the operand-compatibility checks (such as the package, data type, device
            and key match) and logging. Explicitly passed ``axes`` are still checked to be
            distinct and in range for the new operand.

        When to Use:
            - Performance-critical loops with repeated FFT executions on different operands

            - After verifying correctness with :meth:`reset_operand` during development

            - When operand compatibility is guaranteed by construction or invariant

        Examples:

            **Example 1: Optimizing a processing loop**

            .. code-block:: python

                import cupy as cp
                import nvmath

                shape = (1024, 1024)
                operand = cp.ones(shape, dtype=cp.complex64)

                fft = nvmath.fft.FFT(operand, execution="cuda")
                with fft:
                    fft.plan()
                    for i in range(10000):
                        # Process and create new operand with the same shape, dtype,
                        # and device as the original operand
                        new_operand = process_data(...)
                        fft.reset_operand_unchecked(new_operand)
                        result = fft.execute()
                        # block until the result is ready
                        ...

            **Example 2: Streaming data processing**

            Processing a stream of incoming data operands with identical layout:

            .. code-block:: python

                import cupy as cp
                import nvmath

                # Create a stateful FFT object and prepare it once.
                shape = (512, 512)
                initial_operand = cp.empty(shape, dtype=cp.complex64)

                fft = nvmath.fft.FFT(initial_operand, execution="cuda")
                with fft:
                    fft.plan()

                    # Process stream of incoming operands
                    for operand in incoming_data_stream():
                        # The user guarantees that the operand is compatible
                        # with the original (same shape, dtype, device, ...).
                        fft.reset_operand_unchecked(operand)
                        result = fft.execute()
                        # block until the result is ready
                        process_spectrum(result)
                        ...

        .. seealso::
            :meth:`reset_operand`: Safe, validated method for changing operands.
            :meth:`release_operand`: Release the internal references to the operand.
            :meth:`create_key`: For understanding FFT key compatibility.
            :func:`estimate_workspace_size`: For estimating workspace size.
        """
        with self._device_scope:
            normalized_axes = self._reset_axes(operand, axes)
            axes_changed = normalized_axes != self.axes

            # Case 1: Same execution and memory space, non-C2R transform
            # The user guarantees that the operand is in the same memory space as
            # the original operand so we can directly update the operand
            # reference without copying data.
            if self.execution_space == self.memory_space and self.fft_abstract_type != "C2R":
                if axes_changed:
                    # Axis changes require new plan traits. Stage the state so a failure
                    # leaves the current operand state intact.
                    new_operand = self.operand.__class__(operand)
                    layout, plan_traits = self._prepare_reset_state(new_operand, normalized_axes, enable_logging=False)
                    self._commit_reset_state(new_operand, None, normalized_axes, layout, plan_traits)
                else:
                    # Reuse the existing wrapper when the axes are unchanged.
                    self.operand.tensor = operand
                    self.operand_backup = None
                    self._update_layout_and_plan_traits_if_needed(enable_logging=False)
                    self._operand_released = False
                return

            # Cases 2 and 3 require data copying, so we need the stream
            stream_holder = self._stream_resolver(stream)

            # Case 2: C2R transform with same execution and memory space
            # Data must be copied to prevent cuFFT from overwriting the user's input buffer.
            # This is a corner case that stems from cuFFT behavior.
            if self.execution_space == self.memory_space:
                # The internal buffer has the class of the user's (compatible) operand.
                operand_wrapped = self.operand.__class__(operand)
                # A new copy layout needs a new buffer, as in _reset_operand_apply.
                copy_strides = self._copy_strides(operand_wrapped, normalized_axes)
                needs_reallocation = (
                    self._operand_released
                    or self.operand.shape != operand_wrapped.shape
                    or copy_strides != self.internal_operand_layout.strides
                )
                if needs_reallocation:
                    if not self._operand_released:
                        self._maybe_wait_c2r_aux_buffer_on_last_compute()
                    new_operand = _allocate_copy(operand_wrapped, copy_strides, self.execution_device_id, stream_holder)
                else:
                    new_operand = self.operand
                    new_operand.copy_(operand_wrapped, stream_holder=stream_holder)
                layout, plan_traits = self._prepare_reset_state(new_operand, normalized_axes, enable_logging=False)
                self._commit_reset_state(new_operand, None, normalized_axes, layout, plan_traits)
                if needs_reallocation and self.execution_space == "cuda":
                    self.c2r_buffer_stream = stream_holder.obj  # type: ignore[union-attr]
                return

            # Case 3: Cross-space scenario (execution_space != memory_space)
            # Example: CPU operand with CUDA execution, or CUDA operand with CPU execution.
            # Data must be copied between memory spaces.
            # The internal operand is a mirror in the execution space; the backup has the
            # class of the user's (compatible) operand.
            assert self.operand_backup is not None, "Internal error."
            operand_wrapped = self.operand_backup.__class__(operand)
            # A new copy layout needs a new mirror, as in _reset_operand_apply.
            copy_strides = self._copy_strides(operand_wrapped, normalized_axes)
            needs_reallocation = (
                self._operand_released
                or self.operand.shape != operand_wrapped.shape
                or copy_strides != self.internal_operand_layout.strides
            )
            if needs_reallocation:
                new_operand = _allocate_copy(operand_wrapped, copy_strides, self.execution_device_id, stream_holder)
            else:
                new_operand = self.operand
                new_operand.copy_(operand_wrapped, stream_holder=stream_holder)
            layout, plan_traits = self._prepare_reset_state(new_operand, normalized_axes, enable_logging=False)
            self._commit_reset_state(new_operand, operand_wrapped, normalized_axes, layout, plan_traits)

    @utils.precondition(_check_valid_fft)
    def release_operand(self):
        """
        {release_operand}
        """
        if self._operand_released:
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("Operand has already been released; nothing to do.")
            return

        with self._device_scope:
            # We release the references to the user-provided
            # operand and/or GPU mirrors of the user-provided operand
            # and/or the internal auxiliary buffer for C2R transforms
            # since it can be non-negligible memory.
            # Note that we do not release the whole wrapper objects,
            # but only their internal tensor references, which allow
            # us to reuse them without re-wrapping saving some overhead.

            # Case 1 (same-space, non-C2R):
            #   self.operand is the user's tensor,
            #   self.operand_backup is None.
            # Case 2 (same-space, C2R):
            #   self.operand references the internal auxiliary buffer
            #   The user's tensor is not referenced. We must ensure the compute
            #   that used this buffer has completed before releasing it.
            # Case 3 (cross-space):
            #   self.operand is an internal mirror, self.operand_backup
            #   is the user's tensor. Release both.

            self._maybe_wait_c2r_aux_buffer_on_last_compute()
            self.c2r_buffer_stream = None
            self.operand.tensor = None
            if self.operand_backup is not None:
                self.operand_backup.tensor = None

            self._operand_released = True
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("User-provided operand has been released.")

    def get_input_layout(self):
        """
        Returns a pair of tuples: shape and strides of the FFT input.
        Strides are measured in elements.

        .. note::
            In some cases, the FFT operation requires taking a copy of the input tensor
            (e.g. C2R cuFFT, or provided tensor resides on CPU but FFT is executed on GPU).
            The copy is dense, in a layout that the FFT supports, so its strides may differ
            from those of the input tensor passed by the user.
        """
        return self.internal_operand_layout.shape, self.internal_operand_layout.strides

    def get_output_layout(self):
        """
        Returns a pair of tuples: shape and strides of the FFT output.
        Strides are measured in elements.
        """
        return (
            (self.internal_operand_layout.shape, self.internal_operand_layout.strides)
            if self.inplace
            else (self.plan_traits.result_shape, self.plan_traits.result_strides)
        )

    def _check_valid_operand(self, what):
        """ """
        if self._operand_released:
            raise RuntimeError(
                f"{what} cannot be performed after the operand has been released. Use reset_operand() to provide a new "
                f"operand before performing the {what.lower()}."
            )

    def execute(
        self,
        direction: FFTDirection | str | int | None = None,
        stream: AnyStream | None = None,
        release_workspace: bool = False,
    ):
        """
        Execute the FFT operation.

        Args:
            direction: {direction}

            stream: {stream}

            release_workspace: {release_workspace}

        Returns:
            The transformed operand, which remains on the same device and utilizes the same
            package as the input operand. Let ``n`` be the input length along the last
            transformed axis (``axes[-1]``). All other axes keep their input lengths.

            - For C2C FFT, the data type and shape remain identical to the input.
            - For R2C FFT, the output is complex and has length ``n // 2 + 1`` along
              the last transformed axis.
            - For C2R FFT, the output is real and has length ``2 * (n - 1)`` along
              the last transformed axis when :attr:`FFTOptions.last_axis_parity` is
              ``'even'`` (the default), or ``2 * n - 1`` when it is ``'odd'``.

        Semantics:
            - Call :meth:`plan` before the first execution. To reuse the plan with
              another compatible operand, pass it to :meth:`reset_operand`. After
              :meth:`release_operand`, reset the operand before executing again.

            - By default, each call returns a newly allocated result. For complex-to-complex
              (C2C) transforms, setting ``inplace=True`` in :class:`FFTOptions` writes
              the result into the input operand and returns it.

            - A complex-to-real (C2R) transform can overwrite its input, so it runs on
              an internal copy. Between calls to :meth:`execute`, you must call
              :meth:`reset_operand` or :meth:`reset_operand_unchecked` to refresh that
              copy from the same operand or another compatible one. If you skip the
              reset, :meth:`execute` raises :class:`RuntimeError`, because the previous
              execution may have overwritten the copy.

            - With the default ``blocking="auto"``, CUDA execution on a GPU operand is
              asynchronous. Set ``blocking=True`` in :class:`FFTOptions` to wait for
              completion. The call always blocks if the operand is on the CPU or the
              transform runs on the CPU.
        """
        self._check_valid_fft()
        self._check_planned(what="Execution")
        self._check_valid_operand(what="Execution")

        if self.fft_abstract_type == "C2R" and self._c2r_operand_stale:
            raise RuntimeError(
                "For C2R FFTs, execute() cannot be called multiple times without "
                "resetting the operand in between. Please call reset_operand() or "
                "reset_operand_unchecked() before executing again."
            )

        with self._device_scope:
            log_info = self.logger.isEnabledFor(logging.INFO)
            log_debug = self.logger.isEnabledFor(logging.DEBUG)

            if direction is None:
                direction = _get_fft_default_direction(self.fft_abstract_type)
            else:
                direction = self._get_validate_direction(direction)

            stream_holder = self._stream_resolver(stream)

            if self.execution_space == "cpu":
                # Allocate output operand if needed.
                if self.inplace:
                    result_ptr = self.operand.data_ptr
                else:
                    if self._preallocated_result is not None:
                        self.result = self._preallocated_result
                        self._preallocated_result = None
                    else:
                        # For cpu execution we must allocate the result on the host,
                        # but we cannot just forward stream_holder to
                        # _allocate_result_operand because the holder could be not
                        # None when execution is cpu but operands are on gpu.
                        self.result = self._allocate_result_operand(None, log_debug)
                    result_ptr = self.result.data_ptr

                if log_info:
                    self.logger.info(
                        f"Starting FFT {self.fft_abstract_type} calculation in the {direction.name} direction..."  # type: ignore[union-attr]
                    )
                    self.logger.info(f"{self.call_prologue}")

                with utils.host_call_ctx(timing=log_info) as elapsed:
                    fftw.execute(self.handle, self.operand.data_ptr, result_ptr, direction)
            else:
                assert isinstance(self.execution_device_id, int), self.execution_device_id
                assert stream_holder is not None
                assert self.workspace is not None  # cuda execution space => workspace was created
                assert self._cuda_scopes is not None

                scopes = self._cuda_scopes
                # Set stream for the FFT.
                cufft.set_stream(self.handle, stream_holder.ptr)

                # The workspace buffer is plumbed into cuFFT via cufft.set_work_area,
                # which is invoked by the Workspace.on_allocated callback wired in
                # __init__ — so we don't need ws.raw_ptr / ws.size at the xt_exec
                # call site, only the with-block lifetime guarantees.
                # Context-free workspace and result allocations need the current stream.
                no_context = self.workspace.supports_no_context
                stream_ctx = stream_holder.ctx if no_context else _NULL_CONTEXT
                # A zero-byte plan has no workspace buffer to manage.
                with (
                    stream_ctx,
                    self.workspace.allocate_perhaps(
                        stream_holder,
                        get_last_event=self._get_last_compute_event,
                    )
                    if self._use_workspace
                    else _NULL_CONTEXT,
                ):
                    # Allocate output operand if needed.
                    if self.inplace:
                        result_ptr = self.operand.data_ptr
                    else:
                        self.result = self._allocate_result_operand(stream_holder, log_debug, no_context)
                        result_ptr = self.result.data_ptr

                    if log_info:
                        self.logger.info(
                            f"Starting FFT {self.fft_abstract_type} calculation in the {direction.name} direction..."  # type: ignore[union-attr]
                        )
                        self.logger.info(f"{self.call_prologue}")

                    # Skip event recording when nothing consumes it. The event need is
                    # resolved at plan time; timing is the only per-call addition.
                    record = self._needs_event or log_info
                    launch_ctx = scopes.launch_scope(stream_holder, timing=log_info) if record else _NULL_LAUNCH_CONTEXT
                    with launch_ctx as (self.last_compute_event, elapsed):
                        if log_debug:
                            self.logger.debug("The cuFFT execution function is 'xt_exec'.")
                        cufft.xt_exec(self.handle, self.operand.data_ptr, result_ptr, direction)

                    if release_workspace:
                        self.workspace.release(self.last_compute_event)

            if self.fft_abstract_type == "C2R":
                self._c2r_operand_stale = True

            if log_info and elapsed.data is not None:
                self.logger.info(f"The FFT calculation took {elapsed.data:.3f} ms to complete.")

            # Return the result.
            result = self.operand if self.inplace else self.result
            if self.memory_space == self.execution_space:
                out = result.tensor
            else:
                if self.options.inplace:  # Don't use self.inplace here, because we always set it to True for CPU tensors.
                    assert self.operand_backup is not None, "Internal error."
                    self.operand_backup.copy_(result, stream_holder=stream_holder)
                    out = self.operand_backup.tensor
                else:
                    target_dev = "cpu" if self.memory_space == "cpu" else self.operand_device_id
                    out = result.to(target_dev, stream_holder=stream_holder).tensor  # type: ignore[arg-type]

            # Release internal reference to the result to permit recycling of memory.
            self.result = None  # type: ignore

            return out

    def free(self):
        """Free FFT resources.

        It is recommended that the :class:`FFT` object be used within a context, but if it
        is not possible then this method must be called explicitly to ensure that the FFT
        resources (especially internal library objects) are properly cleaned up.
        """
        if not self.valid_state:
            return

        with self._device_scope:
            try:
                # Ensure ordering with respect to the last computation
                # to avoid race conditions when releasing internal resources.
                self._maybe_wait_c2r_aux_buffer_on_last_compute()
                if self.workspace is not None:
                    self.workspace.release(self.last_compute_event)
                self.last_compute_event = None

                if self.handle is not None:
                    if self.execution_space == "cuda":
                        cufft.destroy(self.handle)
                    else:
                        fftw.destroy(self.handle)
                    self.handle = None

                # Set all attributes to None except for logger and valid_state
                _keep = {"logger", "valid_state"}
                for attr in list(vars(self)):
                    if attr not in _keep:
                        setattr(self, attr, None)

            except Exception as e:
                self.logger.critical("Internal error: only part of the FFT object's resources have been released.")
                self.logger.critical(str(e))
                raise e
            finally:
                self.valid_state = False

            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("The FFT object's resources have been released.")


def _fft(
    operand,
    /,
    *,
    axes: Sequence[int] | None = None,
    direction: FFTDirection | str | int | None = None,
    options: FFTOptions | dict[str, Any] | None = None,
    execution: ExecutionCPU | ExecutionCUDA | str | dict[str, Any] | None = None,
    prolog: DeviceCallable | dict[str, Any] | None = None,
    epilog: DeviceCallable | dict[str, Any] | None = None,
    stream: AnyStream | None = None,
    check_dtype: str | None = None,
):
    r"""
    fft({function_signature})

    Perform an N-D *complex-to-complex* (C2C) FFT on the provided complex operand.

    Args:
        operand: {operand}

        axes: {axes}

        options: {options}

        execution: {execution}

        prolog: {prolog}

            .. experimental:: parameter

        epilog: {epilog}

            .. experimental:: parameter

        stream: {stream}

    Returns:
        A transformed operand that retains the same data type and shape as the input. It
        remains on the same device and uses the same package as the input operand.

    .. seealso::
        :func:`ifft`, :func:`irfft`, :func:`rfft`, :class:`FFT`

    Examples:

        >>> import cupy as cp
        >>> import nvmath

        Create a 3-D complex128 ndarray on the GPU:

        >>> shape = 256, 256, 256
        >>> a = cp.random.rand(*shape, dtype=cp.float64) + 1j * cp.random.rand(
        ...     *shape, dtype=cp.float64
        ... )

        Perform a 3-D C2C FFT using :func:`fft`. The result `r` is also a CuPy complex128
        ndarray:

        >>> r = nvmath.fft.fft(a)

        User may also perform FFT along a subset of dimensions, e.g, 2-D C2C FFT along the
        first two dimensions, batched along the last dimension:

        >>> axes = 0, 1
        >>> r = nvmath.fft.fft(a, axes=axes)

        For C2C type FFT operation, the output can be directly computed inplace thus
        overwriting the input operand. This can be specified using options to the FFT:

        >>> o = nvmath.fft.FFTOptions(inplace=True)
        >>> r = nvmath.fft.fft(a, options=o)
        >>> r is a
        True

        See :class:`FFTOptions` for the complete list of available options.

        The package current stream is used by default, but a stream can be explicitly
        provided to the FFT operation. This can be done if the FFT operand is computed on a
        different stream, for example:

        >>> s = cp.cuda.Stream()
        >>> with s:
        ...     a = cp.random.rand(*shape) + 1j * cp.random.rand(*shape)
        >>> r = nvmath.fft.fft(a, stream=s)

        The operation above runs on stream `s` and is ordered with respect to the input
        computation.

        Create a NumPy ndarray on the CPU.

        >>> import numpy as np
        >>> b = np.random.rand(*shape) + 1j * np.random.rand(*shape)

        Provide the NumPy ndarray to :func:`fft`, with the result also being a NumPy
        ndarray:

        >>> r = nvmath.fft.fft(b)

    Notes:
        - This function only takes complex operand for C2C transformation. If the user
          wishes to perform full FFT transformation on real input, please cast the input to
          the corresponding complex data type.
        - This function is a convenience wrapper around :class:`FFT` and is specifically
          meant for *single* use. The same computation can be performed with the stateful
          API using the default `direction` argument in :meth:`FFT.execute`.

    Further examples can be found in the `nvmath/examples/fft
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft>`_ directory.
    """
    if check_dtype is not None:
        assert check_dtype in {"real", "complex"}, "internal error"
        wrapped = tensor_wrapper.wrap_operand(operand)
        if ("complex" in wrapped.dtype) != (check_dtype == "complex"):
            raise ValueError(f"This function expects {check_dtype} operand, found {wrapped.dtype}")

    with FFT(operand, axes=axes, options=options, execution=execution, stream=stream) as fftobj:
        # Plan the FFT.
        fftobj.plan(stream=stream, prolog=prolog, epilog=epilog, direction=direction)

        # Execute the FFT.
        result = fftobj.execute(direction=direction, stream=stream)

    return result


# Forward C2C FFT Function.
fft = functools.wraps(_fft)(functools.partial(_fft, direction=FFTDirection.FORWARD, check_dtype="complex"))
if fft.__doc__ is not None:
    fft.__doc__ = fft.__doc__.format(**SHARED_FFT_DOCUMENTATION)  # type: ignore
fft.__name__ = "fft"


# Forward R2C FFT Function
@utils.docstring_decorator(SHARED_FFT_DOCUMENTATION, skip_missing=False)
def rfft(
    operand,
    /,
    *,
    axes: Sequence[int] | None = None,
    options: FFTOptions | dict[str, Any] | None = None,
    execution: ExecutionCPU | ExecutionCUDA | str | dict[str, Any] | None = None,
    prolog: DeviceCallable | dict[str, Any] | None = None,
    epilog: DeviceCallable | dict[str, Any] | None = None,
    stream: AnyStream | None = None,
):
    r"""
    rfft({function_signature})

    Perform an N-D *real-to-complex* (R2C) FFT on the provided real operand.

    .. versionchanged:: 0.9.0
        The ``operand`` parameter is now positional-only.

    Args:
        operand: {operand}

        axes: {axes}

        options: {options}

        execution: {execution}

        prolog: {prolog}

            .. experimental:: parameter

        epilog: {epilog}

            .. experimental:: parameter

        stream: {stream}

    Returns:
        A complex tensor that remains on the same device and belongs to the same package as
        the input operand. The extent of the last transformed axis in the result will be
        ``operand.shape[axes[-1]] // 2 + 1``.


    .. seealso::
        :func:`fft`, :func:`irfft`, :class:`FFT`.
    """
    wrapped_operand = tensor_wrapper.wrap_operand(operand)
    # check if input operand if real type
    if "complex" in wrapped_operand.dtype:
        raise RuntimeError(f"rfft expects a real input, but got {wrapped_operand.dtype}. Please use fft for complex input.")

    return _fft(
        operand,
        axes=axes,
        options=options,
        execution=execution,
        prolog=prolog,
        epilog=epilog,
        stream=stream,
        check_dtype="real",
    )


# Inverse C2C/R2C FFT Function.
ifft = functools.wraps(_fft)(functools.partial(_fft, direction=FFTDirection.INVERSE, check_dtype="complex"))
ifft.__doc__ = """
    ifft({function_signature})

    Perform an N-D *complex-to-complex* (C2C) inverse FFT on the provided complex operand.
    The direction is implicitly inverse.

    Args:
        operand: {operand}

        axes: {axes}

        options: {options}

        execution: {execution}

        prolog: {prolog}

            .. experimental:: parameter

        epilog: {epilog}

            .. experimental:: parameter

        stream: {stream}

    Returns:
        A transformed operand that retains the same data type and shape as the input. It
        remains on the same device and uses the same package as the input operand.

    .. seealso::
        :func:`fft`, :func:`irfft`, :class:`FFT`.

    Notes:
        - This function only takes complex operand for C2C transformation. If the user wishes
          to perform full FFT transformation on real input, please cast the input to the
          corresponding complex data type.
        - This function is a convenience wrapper around :class:`FFT` and is specifically
          meant for *single* use. The same computation can be performed with the stateful
          API by passing the argument ``direction='inverse'`` when calling
          :meth:`FFT.execute`.
""".format(**SHARED_FFT_DOCUMENTATION)
ifft.__name__ = "ifft"


# Inverse C2R FFT Function.
@utils.docstring_decorator(SHARED_FFT_DOCUMENTATION, skip_missing=False)
def irfft(
    operand,
    /,
    *,
    axes: Sequence[int] | None = None,
    options: FFTOptions | dict[str, Any] | None = None,
    execution: ExecutionCPU | ExecutionCUDA | str | dict[str, Any] | None = None,
    prolog: DeviceCallable | dict[str, Any] | None = None,
    epilog: DeviceCallable | dict[str, Any] | None = None,
    stream: AnyStream | None = None,
):
    """
    irfft({function_signature})

    Perform an N-D *complex-to-real* (C2R) FFT on the provided complex operand. The
    direction is implicitly inverse.

    Args:
        operand: {operand}

        axes: {axes}

        options: {options}

        execution: {execution}

        prolog: {prolog}

            .. experimental:: parameter

        epilog: {epilog}

            .. experimental:: parameter

        stream: {stream}

    Returns:
        A real tensor that remains on the same device and belongs to the same package as the
        input operand. The extent of the last transformed axis in the result will be
        ``(operand.shape[axes[-1]] - 1) * 2`` if :attr:`FFTOptions.last_axis_parity` is
        ``even``, or ``operand.shape[axes[-1]] * 2 - 1`` if
        :attr:`FFTOptions.last_axis_parity` is ``odd``.

    .. seealso::
        :func:`fft`, :func:`ifft`, :class:`FFT`.

    Examples:

        >>> import cupy as cp
        >>> import nvmath

        Create a 3-D symmetric complex128 ndarray on the GPU:

        >>> shape = 512, 768, 256
        >>> a = nvmath.fft.rfft(cp.random.rand(*shape, dtype=cp.float64))

        Perform a 3-D C2R FFT using the :func:`irfft` wrapper. The result `r` is a CuPy
        float64 ndarray:

        >>> r = nvmath.fft.irfft(a)
        >>> r.dtype
        dtype('float64')

    Notes:

        - This function performs an inverse C2R N-D FFT, which is similar to `irfftn` but
          different from `irfft` in various numerical packages.
        - This function is a convenience wrapper around :class:`FFT` and is specifically
          meant for *single* use. The same computation can be performed with the stateful
          API by setting :attr:`FFTOptions.fft_type` to ``'C2R'`` and passing the argument
          ``direction='inverse'`` when calling :meth:`FFT.execute`.
        - **The input to this function must be Hermitian-symmetric, otherwise the result is
          undefined.** While the symmetry requirement is partially captured by the different
          extents in the last transformed dimension between the input and result, there are
          additional `constraints
          <https://docs.nvidia.com/cuda/cufft/#fourier-transform-types>`_. As a specific
          example, 1-D transforms require the first element (and the last element, if the
          extent is even) of the input to be purely real-valued. If the input was
          produced by an R2C FFT of a real operand with odd length along the last
          transformed axis, set :attr:`FFTOptions.last_axis_parity` to ``'odd'`` so the
          result has that length. The transforms are not normalized: divide the result by
          the product of its lengths along the transformed axes to recover the original
          values.
        - For more details, please refer to `C2R example
          <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/example07_c2r.py>`_
          and `odd C2R example
          <https://github.com/NVIDIA/nvmath-python/tree/main/examples/fft/example07_c2r_odd.py>`_.
    """
    options = utils.check_or_create_options(FFTOptions, options, "FFT options")
    assert options is not None
    options.fft_type = "C2R"
    return _fft(
        operand,
        axes=axes,
        direction=FFTDirection.INVERSE,
        options=options,
        execution=execution,
        prolog=prolog,
        epilog=epilog,
        stream=stream,
        check_dtype="complex",
    )
