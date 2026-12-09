# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# distutils: include_dirs = nvmath/internal/_layout
# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: annotation_typing=False
#
# - annotation_typing=False keeps the PEP-484 hints on the public entry points
#   purely documentary: Cython does not treat them as type declarations
# - the `# distutils` line adds nvmath/internal/_layout to the include
#   path so that the "../include/_layout.hpp" cimported by the StridedLayout
#   resolves to nvmath/internal/include.

from cpython.bytes cimport PyBytes_AS_STRING
from libc.stdint cimport int64_t, intptr_t
from libcpp.vector cimport vector  # noqa: F401  (brings axis_vec_t's std::vector methods into scope)

from nvmath.internal._layout._layout cimport (
    BaseLayout,
    ORDER_C,
    ORDER_PERM,
    STRIDED_LAYOUT_MAX_NDIM,
    as_tuple,
    axes_mask_t,
    axis_t,
    axis_vec_t,
    base_has_stride_order,
    base_is_dense,
    base_is_unique,
    base_layout_embedding,
    base_layout_flatten_in_c_order,
    base_layout_min_max_stride,
    base_unit_extents_mask,
    base_volume,
    extent_t,
    flattening_axes_mask_from_range,
    set_base_dense_strides,
    stride_t,
    _carray_integer_t_to_tuple,
    _overflow_checked_mul,
)
from nvmath._internal._strides_helpers cimport fill_contiguous_strides, fill_stride_order

import logging

from nvmath.bindings import cufft as _cufft
from nvmath.fft import _exec_utils
from nvmath.fft._common import PlanTraits as _PlanTraits
from nvmath.fft._common import UnsupportedLayoutError as _UnsupportedLayoutError
from nvmath.fft._common import _RESULT_LAYOUT_IGNORED
from nvmath.fft._common import complex_to_real_equivalent, real_to_complex_equivalent
from nvmath.fft._common import NULL_PLAN_TRAITS_LOGGER as _GET_FFT_PLAN_TRAITS_LOGGER
from nvmath.fft._configuration import DeviceCallable as _DeviceCallable
from nvmath.fft._configuration import ExecutionCPU as _ExecutionCPU
from nvmath.fft._configuration import ExecutionCUDA as _ExecutionCUDA
from nvmath.fft._configuration import FFTOptions as _FFTOptions
from nvmath.internal._layout import validate_axes as _validate_axes
from nvmath.internal.typemaps import NAME_TO_DATA_TYPE, NAME_TO_ITEM_SIZE
from nvmath.internal.utils import check_or_create_one_of_options, check_or_create_options


# compile-time constants
cdef enum:
    EXECUTION_SPACE_CUDA = 0
    EXECUTION_SPACE_CPU = 1
    MAXND = 64 # matches STRIDED_LAYOUT_MAX_NDIM
    MAXAX = 3 # FFT-axis cap (len(axes) <= 3)

# FFT-type discriminant to avoid string comparisons inside _build_key
cdef enum:
    FFT_KIND_C2C = 0
    FFT_KIND_R2C = 1
    FFT_KIND_C2R = 2
    FFT_KIND_OTHER = 3

cdef dict _EXEC_UTILS_DICT = _exec_utils.__dict__
# The set of accepted dtype names, sorted, for the entry-point error message --
# the same object the Python side prints (sorted(NAME_TO_DATA_TYPE)).
cdef list _DTYPE_NAMES = sorted(NAME_TO_DATA_TYPE)

# Typed aliases of the typemaps imported above so the
# critical path dtype->enum / dtype->itemsize lookups uses a direct PyDict_GetItem
# instead of a generic module-global lookup. KeyError and .get() semantics are unchanged.
cdef dict _NAME_TO_DATA_TYPE = NAME_TO_DATA_TYPE
cdef dict _NAME_TO_ITEM_SIZE = NAME_TO_ITEM_SIZE

# Import-time tables for the per-call R2C/C2R result dtype that
# _finish_plan_args computes. Each maps an input dtype name to the exact
# cufft data-type enum object _NAME_TO_DATA_TYPE[real_to_complex_equivalent(n)]
# / _NAME_TO_DATA_TYPE[complex_to_real_equivalent(n)] would return.
# A name for which a transform doesn't apply raises
# inside the try and is simply skipped, so import can't fail.
cdef dict _R2C_RESULT_DATA_TYPE = {}
cdef dict _C2R_RESULT_DATA_TYPE = {}
cdef str _dtype_name
for _dtype_name in NAME_TO_DATA_TYPE:
    try:
        _R2C_RESULT_DATA_TYPE[_dtype_name] = _NAME_TO_DATA_TYPE[real_to_complex_equivalent(_dtype_name)]
    except Exception:
        pass
    try:
        _C2R_RESULT_DATA_TYPE[_dtype_name] = _NAME_TO_DATA_TYPE[complex_to_real_equivalent(_dtype_name)]
    except Exception:
        pass

cdef tuple _CUDA0_EXEC_KEY = ("cuda", 0)

# Default FFT option values, derived once from the FFTOptions dataclass so the
# dataclass in _configuration.py stays the single source of truth.
# This is just one construction cost at import time.
cdef object _DEFAULT_FFT_OPTIONS = _FFTOptions()
cdef object _DEFAULT_FFT_TYPE         = _DEFAULT_FFT_OPTIONS.fft_type
cdef bint   _DEFAULT_INPLACE          = _DEFAULT_FFT_OPTIONS.inplace
cdef str    _DEFAULT_LAST_AXIS_PARITY = _DEFAULT_FFT_OPTIONS.last_axis_parity
cdef str    _DEFAULT_RESULT_LAYOUT    = _DEFAULT_FFT_OPTIONS.result_layout

# The CPU counterpart of _CUDA0_EXEC_KEY cannot be a module constant because of
# _get_num_threads_default, which does not make sense
# to call at import time.
cdef int _CPU_EXEC_COUNT = -1  # sentinel: real thread counts are always positive
cdef tuple _CPU_EXEC_KEY = None

cdef inline tuple _cpu_exec_key(
    int num_threads,
):
    global _CPU_EXEC_COUNT, _CPU_EXEC_KEY
    if num_threads == _CPU_EXEC_COUNT:
        return _CPU_EXEC_KEY
    key = ("cpu", num_threads)
    _CPU_EXEC_COUNT = num_threads
    _CPU_EXEC_KEY = key
    return key


cdef inline tuple _cuda_exec_key(object operand_device_id, object options_device_id):
    # The key's execution part for CUDA execution: a GPU operand runs on its own device,
    # and a host operand on the device from the execution options.
    cdef object device_id = options_device_id if operand_device_id == "cpu" else operand_device_id
    return _CUDA0_EXEC_KEY if device_id == 0 else ("cuda", device_id)


cdef object _unsupported_layout(
    int operand_dim,
    tuple axes,
    object logger,
    str message,
    bint message_in_error=False,  # whether the exception text starts with the message
):
    logger.error(message)
    cdef Py_ssize_t fft_dim = len(axes)
    permutation = tuple([a for a in range(operand_dim) if a not in axes]) + tuple(axes)
    reported_axes = tuple(range(operand_dim - fft_dim, operand_dim))
    if permutation == tuple(range(operand_dim)):
        remedy = (
            "To convert to a supported layout, copy the operand into a new C-contiguous tensor, "
            "using copy() for instance."
        )
    else:
        remedy = (
            f"To convert to a supported layout, create a transposed view using transpose{permutation} and copy the "
            f"view into a new tensor, using view.copy() for instance, and use axes={reported_axes}."
        )
    logger.error(remedy)
    if message_in_error:
        remedy = f"{message} {remedy}"
    return _UnsupportedLayoutError(remedy, permutation, reported_axes)

cdef class _CallbackIdentity:
    # Stands for one callback (prolog or epilog) in FFT keys: equal for the same LTO-IR
    # address and size and the same user data pointer, which is what cuFFT receives. The
    # code itself isn't read or hashed. For LTO-IR given as bytes it holds a strong
    # reference, so the bytes' address can't be reused for other code while a key exists.
    # LTO-IR given as a pointer is the user's memory, which must not change while keys
    # built from it are in use (see DeviceCallable).
    cdef readonly object address
    cdef readonly object size
    cdef readonly object data
    cdef object ltoir  # the LTO-IR bytes, kept alive; None for a pointer

    def __cinit__(self, object address, object size, object data, object ltoir):
        self.address = address
        self.size = size
        self.data = data
        self.ltoir = ltoir

    def __hash__(self):
        return hash((self.address, self.size, self.data))

    def __eq__(self, other):
        cdef _CallbackIdentity o
        if type(other) is not _CallbackIdentity:
            return NotImplemented
        o = <_CallbackIdentity>other
        return self.address == o.address and self.size == o.size and self.data == o.data

    def __repr__(self):
        return f"_CallbackIdentity(address={self.address}, size={self.size}, data={self.data})"


cdef _CallbackIdentity _callback_identity(object ltoir, object size, object data):
    # For LTO-IR given as bytes, the address is that of the bytes' buffer and the size is
    # its length.
    if isinstance(ltoir, bytes):
        return _CallbackIdentity(<intptr_t>PyBytes_AS_STRING(ltoir), len(ltoir), data, ltoir)
    return _CallbackIdentity(ltoir, size, data, None)


cdef object _callback_slot(object callback, str description):
    # One callback's key slot: a _CallbackIdentity, or None without a callback.
    cdef object ltoir, size, data
    if callback is None:
        return None
    if type(callback) is _DeviceCallable:
        return _callback_identity(callback.ltoir, callback.size, callback.data)
    if type(callback) is dict:
        # Fast path for well-formed dicts: build the slot without a DeviceCallable. Any
        # other input goes through DeviceCallable below, which owns validation and errors.
        if (("ltoir" in callback) + ("size" in callback) + ("data" in callback)) == len(callback):
            ltoir = callback.get("ltoir")
            size = callback.get("size")
            data = callback.get("data")
            if data is None or type(data) is int:
                if data is None:
                    data = 0
                if type(ltoir) is bytes or (type(ltoir) is int and type(size) is int):
                    return _callback_identity(ltoir, size, data)
    callback = check_or_create_options(_DeviceCallable, callback, description, keep_none=True)
    return _callback_identity(callback.ltoir, callback.size, callback.data)


cpdef tuple _callback_key(object prolog, object epilog):
    # The callback part of a key. The key builders here and create_fft_key (behind
    # get_key()) all use it, so they normalize callbacks the same way.
    if prolog is None and epilog is None:
        return None
    return (_callback_slot(prolog, "prolog"), _callback_slot(epilog, "epilog"))

# --------------------------------------------------------------------------
# helpers.
# --------------------------------------------------------------------------

cdef inline void _setup_base(
    BaseLayout* base,   # stack layout to point at the caller-owned arrays
    extent_t* shape,    # caller-owned shape array
    stride_t* strides,  # caller-owned strides array
    int ndim,
    int itemsize,
) noexcept nogil:
    # Point a stack BaseLayout at caller-owned C arrays.
    # init_base_layout is deliberately NOT called: it would resize the
    # ._mem vector which this tries to avoid. Every base helper reads
    # only .shape/.strides/.ndim/.itemsize, never ._mem, so leaving ._mem empty
    # is safe (FRIZZI: the point here is that we are trying to minimize overhead
    # so this is showing a direction to do so that works, admittely not super clean.)
    base.shape = shape
    base.strides = strides
    base.ndim = ndim
    base.itemsize = itemsize


# PlanTraitsC exists so ONE traits computation can feed two consumers that
# want different final shapes, without a Python allocation on the create-key hot path:
#   - key path: _build_key -> _finish_plan_args reads these C fields directly to assemble
#     the 12-tuple plan_args and intentionally never builds a Python object
#   - planning path via compute_plan_traits wraps the same fields into the
#     Python _PlanTraits dataclass
# Returning _PlanTraits from _compute_plan_traits instead would be simpler,
# but then the key path would allocate the dataclass and read its attributes
# on every call -- exactly the per-call overhead this struct removes.
cdef struct PlanTraitsC:
    stride_t istride
    stride_t idistance
    stride_t ostride
    stride_t odistance
    int64_t batch_size
    bint optimized_result_layout
    bint is_sample_interleaved  # a batch axis sits inside the sample: result_layout applies
    int operand_dim
    int num_sample
    extent_t result_shape[MAXND]
    stride_t result_strides[MAXND]
    extent_t sample_shape[MAXAX]
    extent_t out_sample_shape[MAXAX]
    axis_t sample_axes[MAXAX]


cdef object _abstract_type_and_kind(
    str dtype,
    object options_fft_type,  # explicit fft type ("C2C"/"R2C"/"C2R") or None
    int* fft_kind_out,        # out: receives the FFT_KIND_* discriminant
):
    # return the abstract FFT type and set *fft_kind_out to the matching FFT_KIND_*
    # The string is kept verbatim for error messages; the int drives the hot-path
    # branches so they avoid str compares.
    if options_fft_type is not None:
        fft_abstract_type = options_fft_type
        if fft_abstract_type == "C2C":
            fft_kind_out[0] = FFT_KIND_C2C
        elif fft_abstract_type == "R2C":
            fft_kind_out[0] = FFT_KIND_R2C
        elif fft_abstract_type == "C2R":
            fft_kind_out[0] = FFT_KIND_C2R
        else:
            fft_kind_out[0] = FFT_KIND_OTHER
    elif dtype[:5] == "float":
        fft_abstract_type = "R2C"
        fft_kind_out[0] = FFT_KIND_R2C
    elif dtype[:7] == "complex":
        fft_abstract_type = "C2C"
        fft_kind_out[0] = FFT_KIND_C2C
    else:
        raise ValueError(f"Unsupported dtype '{dtype}' for FFT.")
    return fft_abstract_type


cdef tuple _finish_plan_args(
    PlanTraitsC* pt,        # raw plan traits produced by _compute_plan_traits
    tuple embedding_shape,
    str dtype,
    int fft_kind,
    bint inplace,
):
    # mirrors create_xt_plan_args: assemble the 12-tuple plan_args
    cdef object dt_in = _NAME_TO_DATA_TYPE[dtype]
    cdef object dt_result
    if fft_kind == FFT_KIND_C2C:
        dt_result = dt_in
    elif fft_kind == FFT_KIND_R2C:
        # A miss means this dtype isn't a valid R2C input (it was skipped at import
        # because real_to_complex_equivalent raised for it). Re-run the live transform
        # so we raise the same AssertionError the reference does, instead of KeyError.
        dt_result = _R2C_RESULT_DATA_TYPE.get(dtype)
        if dt_result is None:
            dt_result = _NAME_TO_DATA_TYPE[real_to_complex_equivalent(dtype)]
    else:  # FFT_KIND_C2R
        dt_result = _C2R_RESULT_DATA_TYPE.get(dtype)
        if dt_result is None:
            dt_result = _NAME_TO_DATA_TYPE[complex_to_real_equivalent(dtype)]

    cdef tuple ordered_fft_in_shape = _carray_integer_t_to_tuple(&pt.sample_shape[0], pt.num_sample)
    cdef tuple ordered_fft_out_shape = _carray_integer_t_to_tuple(&pt.out_sample_shape[0], pt.num_sample)

    # the plan's input shape is the logical FFT shape (the output shape for C2R,
    # the input shape otherwise).
    if fft_kind == FFT_KIND_C2R:
        ordered_plan_shape = ordered_fft_out_shape
    else:
        ordered_plan_shape = ordered_fft_in_shape

    if inplace:
        out_shape_arg = embedding_shape
        ostride_arg = pt.istride
        odistance_arg = pt.idistance
    else:
        out_shape_arg = ordered_fft_out_shape
        ostride_arg = pt.ostride
        odistance_arg = pt.odistance

    return (
        len(ordered_plan_shape),
        ordered_plan_shape,
        embedding_shape,
        pt.istride,
        pt.idistance,
        dt_in,
        out_shape_arg,
        ostride_arg,
        odistance_arg,
        dt_result,
        pt.batch_size,
        dt_in,
    )

# the stride-order -> sample/batch partition.
cdef inline void _split_axes(
    const extent_t* op_shape,
    const stride_t* op_strides,
    axis_vec_t& order_vec,        # operand axes in descending-|stride| order
    int operand_dim,
    int naxes,
    tuple axes_tuple,
    axis_t* sample_axes,          # out: gathered FFT (sample) axes
    extent_t* sample_shape,       # out: gathered sample shape
    stride_t* sample_strides,     # out: gathered sample strides
    axis_t* batch_axes,           # out: gathered batch axes
    extent_t* batch_shape,        # out: gathered batch shape
    stride_t* batch_strides,      # out: gathered batch strides
    int* num_sample_out,          # out: number of sample axes
    int* num_batch_out,           # out: number of batch axes
) noexcept:
    # The reference builds the two axis lists with `axis in axes` comprehensions;
    # use `fft_mask` to turns  each test into a single AND.

    cdef int num_sample = 0
    cdef int num_batch = 0
    cdef int k, i
    cdef axis_t a
    cdef axes_mask_t fft_mask = 0
    for i in range(naxes):
        fft_mask |= (<axes_mask_t>1) << (<axis_t>axes_tuple[i])
    for k in range(operand_dim):
        a = order_vec[k]
        if fft_mask & ((<axes_mask_t>1) << a):
            sample_axes[num_sample] = a
            sample_shape[num_sample] = op_shape[a]
            sample_strides[num_sample] = op_strides[a]
            num_sample += 1
        else:
            batch_axes[num_batch] = a
            batch_shape[num_batch] = op_shape[a]
            batch_strides[num_batch] = op_strides[a]
            num_batch += 1
    num_sample_out[0] = num_sample
    num_batch_out[0] = num_batch


# last-axis size of the result for the given FFT kind
cdef int64_t _last_axis_result_size(
    int fft_kind,           # FFT_KIND_* value
    int64_t last_extent,
    str last_axis_parity,
    str fft_abstract_type,
) except *:
    cdef int64_t last_axis_size
    if fft_kind == FFT_KIND_C2C:
        last_axis_size = last_extent
    elif fft_kind == FFT_KIND_C2R:
        if last_axis_parity == "even":
            # use checked mul so near-INT64 C2R extent raises OverflowError instead
            last_axis_size = _overflow_checked_mul(2, last_extent - 1)
        elif last_axis_parity == "odd":
            # use checked mul
            last_axis_size = _overflow_checked_mul(2, last_extent) - 1
        else:
            raise AssertionError("Unreachable.")
    elif fft_kind == FFT_KIND_R2C:
        last_axis_size = last_extent // 2 + 1
    else:
        # Only reachable by mutating FFTOptions.fft_type after construction to an
        # unrecognized string; this is the message _get_fft_result_and_compute_types
        # (called below in create_xt_plan_args) would raise.
        raise ValueError(f"Unsupported FFT Type: '{fft_abstract_type}'")
    return last_axis_size


# the execution-space istride/ostride constraints
cdef void _apply_execution_constraints(
    str execution_name,      # "cpu" or "cuda"
    str dtype,               # operand data-type name
    int fft_kind,            # FFT_KIND_* value
    str fft_abstract_type,   # "C2C"/"R2C"/"C2R", for error message
    int naxes,
    int64_t batch_size,
    int64_t out_sample_size,
    stride_t* istride,       # in/out: input sample stride, mutated in place
    stride_t* ostride,       # in/out: output sample stride, mutated in place
) except *:
    # the execution-space branch.
    if execution_name == "cpu":
        if out_sample_size == 1:
            istride[0] = 1
            ostride[0] = 1
    else:
        if dtype == "float16" or dtype == "complex32":
            if fft_kind == FFT_KIND_R2C and istride[0] != 1:
                raise ValueError(
                    f"The {fft_abstract_type} FFT of half-precision tensor ({dtype}) "
                    f"is currently not supported for strided inputs "
                    f"(got input stride {istride[0]})."
                )
            if fft_kind == FFT_KIND_C2R and ostride[0] != 1:
                raise ValueError(
                    f"The {fft_abstract_type} FFT of half-precision tensor ({dtype}) "
                    f"is currently not supported for strided outputs "
                    f"(got output stride {ostride[0]})."
                )
            if out_sample_size == 1:
                if _cufft.get_version() < 10702:  # 10702 is shipped with CTK 11.7
                    raise ValueError(
                        f"The FFT of sample size 1 and half-precision type ({dtype}) "
                        f"of size 1 is not supported by the installed cuFFT version. "
                    )
                elif fft_kind == FFT_KIND_C2C:
                    istride[0] = 1
                    ostride[0] = 1

        if naxes == 3 and batch_size > 1 and _cufft.get_version() < 10502:
            raise ValueError(
                "The 3D batched FFT is not supported by the installed cuFFT version. "
                "Please update your CUDA Toolkit (to 11.4.2 or newer)"
            )


# B1: for R2C/C2R the last FFT axis (axes[-1]) must carry the smallest
# stride among the FFT axes. If ordered_axes[-1] != last_axis, reorder stride_order
# (order_vec) to make it so, then re-derive the FFT/batch split from the new order.
# Two branches: a unit-extent last_axis can move anywhere (right after
# the current smallest FFT axis); otherwise the ordered suffix after last_axis is
# hoisted ahead of it. The reorder runs before the split so the whole downstream
# computation uses it. B2/B3 already ran in the shared setup helper.
# Returns 1 instead of raising for an infeasible layout when logger is None, else 0.
cdef int _enforce_last_fft_axis_smallest_stride(
    axis_vec_t& order_vec,   # in/out: stride order, reordered in place
    extent_t* op_shape,
    stride_t* op_strides,
    int operand_dim,
    int itemsize,
    int fft_kind,            # FFT_KIND_* value
    tuple axes_tuple,
    int naxes,
    axis_t last_axis,
    object logger,
) except -1:
    if fft_kind != FFT_KIND_R2C and fft_kind != FFT_KIND_C2R:
        return 0

    cdef axis_vec_t new_order_vec
    cdef axis_t ordered_axes_arr[MAXAX]
    cdef axes_mask_t fft_axis_mask, suffix_mask
    cdef axis_t a, last_in_order
    cdef int k, n_ord, n_new, last_axis_index
    cdef int i
    cdef BaseLayout base

    # ordered_axes = FFT axes in stride_order order.
    fft_axis_mask = 0
    for i in range(naxes):
        fft_axis_mask |= (<axes_mask_t>1) << (<axis_t>axes_tuple[i])
    n_ord = 0
    for k in range(operand_dim):
        a = order_vec[k]
        if fft_axis_mask & ((<axes_mask_t>1) << a):
            ordered_axes_arr[n_ord] = a
            n_ord += 1
    if ordered_axes_arr[n_ord - 1] != last_axis:
        last_in_order = ordered_axes_arr[n_ord - 1]
        new_order_vec.resize(operand_dim)
        n_new = 0
        if op_shape[last_axis] == 1:
            # unit-extent branch: drop last_axis and reinsert it right
            # after last_in_order.
            for k in range(operand_dim):
                a = order_vec[k]
                if a == last_in_order:
                    new_order_vec[n_new] = last_in_order
                    n_new += 1
                    new_order_vec[n_new] = last_axis
                    n_new += 1
                elif a != last_axis:
                    new_order_vec[n_new] = a
                    n_new += 1
        else:
            # suffix-move branch: move ordered_suffix (the FFT axes
            # after last_axis in ordered_axes) ahead of last_axis.
            last_axis_index = 0
            for i in range(n_ord):
                if ordered_axes_arr[i] == last_axis:
                    last_axis_index = i
                    break
            suffix_mask = 0
            for i in range(last_axis_index + 1, n_ord):
                suffix_mask |= (<axes_mask_t>1) << ordered_axes_arr[i]
            for k in range(operand_dim):
                a = order_vec[k]
                if not (suffix_mask & ((<axes_mask_t>1) << a)):
                    if a == last_axis:
                        for i in range(last_axis_index + 1, n_ord):
                            new_order_vec[n_new] = ordered_axes_arr[i]
                            n_new += 1
                    new_order_vec[n_new] = a
                    n_new += 1
        # commit the reordered stride_order.
        for k in range(operand_dim):
            order_vec[k] = new_order_vec[k]
        # the reorder is only valid if it is a genuine stride order of the
        # operand (base_has_stride_order == layout.has_stride_order for a permutation).
        _setup_base(&base, op_shape, op_strides, operand_dim, itemsize)
        if not base_has_stride_order(base_volume(base), base, ORDER_PERM, &order_vec):
            if logger is None:
                return 1
            raise _unsupported_layout(
                operand_dim, axes_tuple, logger,
                f"The last FFT axis specified ({last_axis}) must have the smallest stride of all the FFT axes'. "
            )
    return 0


cdef object _compute_plan_traits(
    extent_t* op_shape,
    stride_t* op_strides,
    int operand_dim,
    int itemsize,
    str dtype,
    int fft_kind,            # FFT_KIND_* value
    str fft_abstract_type,   # "C2C"/"R2C"/"C2R"
    tuple axes_tuple,
    str execution_name,      # "cpu" or "cuda"
    str last_axis_parity,    # "even"/"odd"
    str result_layout,       # "optimized"/"natural" or _RESULT_LAYOUT_IGNORED
    object logger,           # None to return None for an unsupported layout, not raise
    PlanTraitsC* pt,         # out: receives the raw plan traits
):
    # One reused scratch BaseLayout: every base helper reads only
    # .shape/.strides/.ndim/.itemsize and _setup_base rewrites all four,
    # so the operand / input-sample / result / output-sample layouts
    # share this single stack struct.
    cdef BaseLayout base

    # Output BaseLayouts for the two operations that flatten/embedding produce.
    cdef BaseLayout flat_batch      # flattened input batch layout
    cdef BaseLayout sample_embed    # input sample embedding layout
    cdef BaseLayout flat_out_batch  # flattened output batch layout

    # The operand's axes ordered by descending |stride| (== StridedLayout's
    # stride_order) and the FFT/batch split.
    cdef axis_vec_t order_vec
    cdef axis_vec_t result_order_vec

    # Stack scratch for every sub-layout. Cap some at MAXAX
    # because more than 3 FFT axes are rejected before any of this runs.
    cdef extent_t sample_shape[MAXAX]
    cdef stride_t sample_strides[MAXAX]
    cdef extent_t batch_shape[MAXND]
    cdef stride_t batch_strides[MAXND]
    cdef extent_t result_shape[MAXND]
    cdef stride_t result_strides[MAXND]
    cdef extent_t out_sample_shape[MAXAX]
    cdef stride_t out_sample_strides[MAXAX]
    cdef extent_t out_batch_shape[MAXND]
    cdef stride_t out_batch_strides[MAXND]
    cdef axis_t sample_axes[MAXAX]
    cdef axis_t batch_axes[MAXND]

    cdef int num_sample = 0
    cdef int num_batch = 0
    cdef int i
    cdef int64_t sample_volume, batch_size, out_sample_size
    cdef int64_t out_batch_volume
    cdef stride_t istride, idistance, ostride, odistance
    cdef stride_t sample_min, sample_max, out_sample_min, out_sample_max
    cdef stride_t batch_min, batch_max, out_batch_min, out_batch_max
    cdef int64_t last_extent, last_axis_size
    cdef Py_ssize_t last_axis, naxes
    cdef bint is_sample_interleaved, natural_layout
    cdef int in_batch_ndim, out_batch_ndim

    # Gate DEBUG-record construction on the logger's level.
    cdef bint log_debug = logger is not None and logger.isEnabledFor(logging.DEBUG)

    # count gate
    naxes = len(axes_tuple)
    if naxes == 0:
        raise ValueError("At least one FFT axis must be specified, got empty sequence.")
    elif naxes > 3:
        raise ValueError(
            "Only up to 3D FFTs are currently supported. You can use the 'axes' option to specify up to three axes "
            f"along which to perform the FFT. The current number of dimensions is {naxes} corresponding to the "
            f"axes {axes_tuple}."
        )

    # stride_order = layout.stride_order
    fill_stride_order(op_shape, op_strides, operand_dim, order_vec)

    # last_axis = axes[-1]. Empty axes were rejected at the count gate above
    # naxes >= 1 here and this indexed read is in-bounds even with
    # wraparound/boundscheck off.
    last_axis = axes_tuple[naxes - 1]
    # B1: enforce the R2C/C2R last-axis-smallest-stride rule by reordering order_vec
    # (in place) before the FFT/batch split; raises for genuinely infeasible layouts.
    if _enforce_last_fft_axis_smallest_stride(
        order_vec, op_shape, op_strides, operand_dim, itemsize,
        fft_kind, axes_tuple, naxes, last_axis, logger,
    ):
        return None

    # whole-operand FFT gate B3: not layout.has_only_positive_stride.
    # Runs after B1 (the R2C/C2R reorder gate) to mirror the reference ordering. Unit
    # extents are exempt; <= 0 catches negatives and zero (matches
    # base_has_only_positive_stride). B1 only reorders order_vec, so op_shape/op_strides
    # are unchanged here.
    for i in range(operand_dim):
        if op_shape[i] != 1 and op_strides[i] <= 0:
            raise ValueError("Operands with zero or negative strides are not supported for FFTs.")

    # The reference builds these two axis lists:
    #     ordered_axes       = [axis for axis in stride_order if axis in axes]
    #     ordered_batch_axes = [axis for axis in stride_order if axis not in axes]
    #     in_sample_layout   = layout.sub(axes=ordered_axes)
    #     in_batch_layout    = layout.sub(axes=ordered_batch_axes) ...
    # _split_axes builds the FFT-axis bitmask from axes_tuple and partitions in one pass.
    _split_axes(
        op_shape, op_strides, order_vec, operand_dim, naxes, axes_tuple,
        sample_axes, sample_shape, sample_strides,
        batch_axes, batch_shape, batch_strides,
        &num_sample, &num_batch,
    )

    # in_batch_layout = layout.sub(axes=ordered_batch_axes).flattened().
    # The flatten preserves volume, so base_volume(pre-flatten) equals the
    # flattened volume that flatten_into/get_volume/get_min_stride would have observed.
    _setup_base(&base, &batch_shape[0], &batch_strides[0], num_batch, itemsize)
    batch_size = base_volume(base)
    base_layout_flatten_in_c_order(flat_batch, base, batch_size, flattening_axes_mask_from_range(num_batch, 0, -1))
    in_batch_ndim = flat_batch.ndim
    if in_batch_ndim != 1:
        if logger is None:
            return None
        # descriptive message for the "not tileable" batch layout.
        raise _unsupported_layout(
            operand_dim, axes_tuple, logger,
            f"The operand layout corresponding to shape = {_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides = {_carray_integer_t_to_tuple(op_strides, operand_dim)} "
            f"together with the specified axes = {axes_tuple} is currently not supported because it is not tileable."
        )
    base_layout_min_max_stride(batch_size, flat_batch, batch_min, batch_max)
    idistance = batch_min

    # input sample stride + embedding
    # istride = in_sample_layout.min_stride, and the sample volume / max_stride
    # (needed below) all come from the stack sample layout -- no allocation.
    _setup_base(&base, &sample_shape[0], &sample_strides[0], num_sample, itemsize)
    sample_volume = base_volume(base)
    base_layout_min_max_stride(sample_volume, base, sample_min, sample_max)
    istride = sample_min

    # batch/input-stride debug logging (built only when DEBUG is on).
    if log_debug:
        logger.debug(f"Batch size is {batch_size}.")
        logger.debug(f"Input batch stride (idistance) is {idistance}.")
        logger.debug(f"Input sample stride (istride) is {istride}.")

    # the sample embedding; a non-embeddable sample is an unsupported
    # layout. Its ValueError (zero or non-divisible strides) maps to the unsupported
    # -layout exception, and the resulting shape tuple is read directly off the output.
    try:
        base_layout_embedding(sample_embed, base, base_unit_extents_mask(base))
    except ValueError:
        if logger is None:
            return None
        # descriptive message for a sample with no suitable embedding.
        raise _unsupported_layout(
            operand_dim, axes_tuple, logger,
            f"The operand layout corresponding to shape = {_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides = {_carray_integer_t_to_tuple(op_strides, operand_dim)} is "
            "not currently supported because it does not have a suitable embedding dimension."
        )
    ordered_fft_in_embedding_shape = _carray_integer_t_to_tuple(sample_embed.shape, sample_embed.ndim)

    if log_debug:
        logger.debug(f"The operand embedding shape = {ordered_fft_in_embedding_shape}.")

    # volume==0 gate moved to _reproduce_stridedlayout_construction_on_stack_arrays
    # (whole-operand B2), so no per-sample check is needed here.

    # the R2C/C2R last-axis requirement is now enforced (with a reorder)
    # by the B1 block hoisted before the split above; `last_axis` was set there.

    # result last-axis size + result shape
    last_extent = op_shape[last_axis]
    last_axis_size = _last_axis_result_size(fft_kind, last_extent, last_axis_parity, fft_abstract_type)

    if last_axis_size == 0:
        raise ValueError(
            f"The size of the last FFT axis in the result for FFT type '{fft_abstract_type}' is 0 for operand shape = "
            f"{_carray_integer_t_to_tuple(op_shape, operand_dim)} and axes = {axes_tuple}. To fix this, provide 'last_axis_parity' = "
            f"'odd' to the FFT options."
        )

    for i in range(operand_dim):
        result_shape[i] = op_shape[i]
    result_shape[last_axis] = last_axis_size

    # result layout dense strides
    is_sample_interleaved = batch_size > 1 and idistance <= sample_max

    # interleaved-samples debug logging. bool(...) so the bint renders as
    # Python True/False, not 1/0.
    if log_debug:
        logger.debug(f"Are the samples interleaved? {bool(is_sample_interleaved)}.")

    # The ignored policy follows the same layout path as "optimized".
    if result_layout == "natural" or not is_sample_interleaved:
        natural_layout = True
        _setup_base(&base, &result_shape[0], &result_strides[0], operand_dim, itemsize)
        set_base_dense_strides(base, ORDER_PERM, &order_vec)
    else:
        # optimized layout: batch axes outermost, then sample axes.
        natural_layout = False
        result_order_vec.resize(operand_dim)
        for i in range(num_batch):
            result_order_vec[i] = batch_axes[i]
        for i in range(num_sample):
            result_order_vec[num_batch + i] = sample_axes[i]
        _setup_base(&base, &result_shape[0], &result_strides[0], operand_dim, itemsize)
        set_base_dense_strides(base, ORDER_PERM, &result_order_vec)

    # These two blocks stay together: both read the reused `base` (set for the output
    # sample below and re-read by the feasibility checks).
    # the output batch and sample sub-layouts of the result
    # layout just built, and the cuFFT plan quantities read off them:
    #     out_batch_layout  = out_layout.sub(axes=ordered_batch_axes).flattened()
    #     out_sample_layout = out_layout.sub(axes=ordered_axes)
    #     odistance         = out_batch_layout.min_stride
    #     out_sample_size   = out_sample_layout.volume
    #     ostride           = out_sample_layout.min_stride
    # Use similar logic as done above for the input side.
    for i in range(num_batch):
        out_batch_shape[i] = result_shape[batch_axes[i]]
        out_batch_strides[i] = result_strides[batch_axes[i]]
    _setup_base(&base, &out_batch_shape[0], &out_batch_strides[0], num_batch, itemsize)
    out_batch_volume = base_volume(base)
    base_layout_flatten_in_c_order(flat_out_batch, base, out_batch_volume, flattening_axes_mask_from_range(num_batch, 0, -1))
    out_batch_ndim = flat_out_batch.ndim
    base_layout_min_max_stride(out_batch_volume, flat_out_batch, out_batch_min, out_batch_max)
    odistance = out_batch_min

    for i in range(num_sample):
        out_sample_shape[i] = result_shape[sample_axes[i]]
        out_sample_strides[i] = result_strides[sample_axes[i]]
    _setup_base(&base, &out_sample_shape[0], &out_sample_strides[0], num_sample, itemsize)
    out_sample_size = base_volume(base)
    base_layout_min_max_stride(out_sample_size, base, out_sample_min, out_sample_max)
    ostride = out_sample_min

    if natural_layout and is_sample_interleaved:
        # a natural layout is only possible if the output batch is
        # still tileable and the output sample is still contiguous.
        if out_batch_ndim != 1:
            if logger is None:
                return None
            # descriptive message for a non-tileable output batch (natural).
            raise _unsupported_layout(
                operand_dim, axes_tuple, logger,
                f"The operand layout corresponding to shape = {_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides = {_carray_integer_t_to_tuple(op_strides, operand_dim)} "
                f"together with the specified axes = {axes_tuple} is currently not supported with "
                "result_layout='natural', because the output batch would not be tileable."
            )
        if not base_is_dense(out_sample_size, base, ORDER_C, NULL, False, True):
            if logger is None:
                return None
            # descriptive message for a non-contiguous output sample (natural).
            raise _unsupported_layout(
                operand_dim, axes_tuple, logger,
                f"The operand layout corresponding to shape = {_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides = {_carray_integer_t_to_tuple(op_strides, operand_dim)} "
                f"together with the specified axes = {axes_tuple} is currently not supported with "
                "result_layout='natural', because the output sample would be non-contiguous."
            )

    if log_debug:
        logger.debug(
            f"The result layout is '{_carray_integer_t_to_tuple(&result_shape[0], operand_dim)}' "
            f"with the result_strides {_carray_integer_t_to_tuple(&result_strides[0], operand_dim)}."
        )
        logger.debug(f"Output sample stride (ostride) is {ostride}.")
        logger.debug(f"Output batch stride (odistance) is {odistance}.")

    # Mutates istride/ostride in place; the updated values are published below.
    _apply_execution_constraints(
        execution_name, dtype, fft_kind, fft_abstract_type,
        <int>naxes, batch_size, out_sample_size, &istride, &ostride,
    )

    # Publish the raw traits into the caller's PlanTraitsC. These fixed-size stack
    # copies are the function's only output besides the embedding tuple; both the key
    # path (_finish_plan_args) and the planning path (compute_plan_traits) read them.
    pt.istride = istride
    pt.idistance = idistance
    pt.ostride = ostride
    pt.odistance = odistance
    pt.batch_size = batch_size
    pt.optimized_result_layout = not natural_layout
    pt.is_sample_interleaved = is_sample_interleaved
    pt.operand_dim = operand_dim
    pt.num_sample = num_sample
    for i in range(operand_dim):
        pt.result_shape[i] = result_shape[i]
        pt.result_strides[i] = result_strides[i]
    for i in range(num_sample):
        pt.sample_shape[i] = sample_shape[i]
        pt.out_sample_shape[i] = out_sample_shape[i]
        pt.sample_axes[i] = sample_axes[i]

    return ordered_fft_in_embedding_shape


cdef object _compute_plan_traits_single_axis(
    extent_t* op_shape,
    stride_t* op_strides,
    int operand_dim,
    int itemsize,
    str dtype,
    int fft_kind,            # FFT_KIND_* value
    str fft_abstract_type,   # "C2C"/"R2C"/"C2R"
    int axis,
    str execution_name,      # "cpu" or "cuda"
    str last_axis_parity,    # "even"/"odd"
    str result_layout,       # "optimized"/"natural" or _RESULT_LAYOUT_IGNORED
    object logger,           # None to return None for an unsupported layout, not raise
    PlanTraitsC* pt,         # out: receives the raw plan traits
):
    # Single-transformed-axis (len(axes) == 1) specialization of _compute_plan_traits.
    # `axis` is the one already-validated, non-negative, in-range sample axis.
    # With one sample axis the ND sample machinery collapses and can be skipped:
    #   - the FFT-axis bitmask/partition reduces to a single `!= axis` test,
    #   - there is nothing to sort among the sample axes,
    #   - the sample embedding of a 1-D layout is always the layout itself,
    #     so it can never raise and needs no StridedLayout/vector allocation,
    #   - the R2C/C2R "last FFT axis has the smallest stride" check is
    #     always satisfied because the only sample axis *is* the last FFT axis.
    # The batch side and the whole result-layout logic are byte-for-byte the general
    # path (same helpers, same order), which is what keeps the key identical.
    #
    cdef BaseLayout base
    cdef BaseLayout flat_batch      # flattened input batch layout
    cdef BaseLayout flat_out_batch  # flattened output batch layout

    # The operand's axes ordered by descending |stride| (== StridedLayout's
    # stride_order) and the FFT/batch split.
    cdef axis_vec_t order_vec
    cdef axis_vec_t result_order_vec

    cdef extent_t batch_shape[MAXND]
    cdef stride_t batch_strides[MAXND]
    cdef extent_t result_shape[MAXND]
    cdef stride_t result_strides[MAXND]
    cdef extent_t out_batch_shape[MAXND]
    cdef stride_t out_batch_strides[MAXND]
    cdef axis_t batch_axes[MAXND]
    cdef extent_t out_sample_shape[1]
    cdef stride_t out_sample_strides[1]

    cdef int num_batch = 0
    cdef int i, k
    cdef axis_t a
    cdef extent_t sample_extent = op_shape[axis]
    cdef stride_t sample_stride = op_strides[axis]

    cdef int64_t sample_volume, batch_size, out_sample_size, out_batch_volume
    cdef stride_t istride, idistance, ostride, odistance
    cdef stride_t sample_max
    cdef stride_t batch_min, batch_max, out_batch_min, out_batch_max
    cdef stride_t out_sample_min, out_sample_max
    cdef int64_t last_extent, last_axis_size
    cdef bint is_sample_interleaved, natural_layout
    cdef int in_batch_ndim, out_batch_ndim

    # stride_order = layout.stride_order (still over every operand axis:
    # it drives both the batch ordering below and the natural result layout).
    fill_stride_order(op_shape, op_strides, operand_dim, order_vec)

    # whole-operand FFT gate B3: not layout.has_only_positive_stride.
    # B1 (the R2C/C2R reorder gate) is vacuous for a single FFT axis, so the reference
    # reaches B3 directly here. Unit extents are exempt; <= 0 catches negatives and zero
    # (matches base_has_only_positive_stride).
    for i in range(operand_dim):
        if op_shape[i] != 1 and op_strides[i] <= 0:
            raise ValueError("Operands with zero or negative strides are not supported for FFTs.")

    # gather the batch axes in stride order; the single sample axis is
    # `axis`, so the `axis in axes` bitmask test collapses to `a != axis`.
    for k in range(operand_dim):
        a = order_vec[k]
        if a != axis:
            batch_axes[num_batch] = a
            batch_shape[num_batch] = op_shape[a]
            batch_strides[num_batch] = op_strides[a]
            num_batch += 1

    # flattened input batch layout + idistance (unchanged).
    _setup_base(&base, &batch_shape[0], &batch_strides[0], num_batch, itemsize)
    batch_size = base_volume(base)
    base_layout_flatten_in_c_order(flat_batch, base, batch_size, flattening_axes_mask_from_range(num_batch, 0, -1))
    in_batch_ndim = flat_batch.ndim
    if in_batch_ndim != 1:
        if logger is None:
            return None
        # descriptive message for the "not tileable" batch layout.
        raise _unsupported_layout(
            operand_dim, (axis,), logger,
            f"The operand layout corresponding to shape = {_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides = {_carray_integer_t_to_tuple(op_strides, operand_dim)} "
            f"together with the specified axes = {(axis,)} is currently not supported because it is not tileable."
        )
    base_layout_min_max_stride(batch_size, flat_batch, batch_min, batch_max)
    idistance = batch_min

    # the single input sample axis. min_stride == max_stride == the
    # axis' own stride for a non-unit extent, and 1 for a unit/empty/negative extent
    # (base_layout_min_max_stride returns 1 whenever volume <= 1); the embedding of a
    # 1-D layout is the axis itself, so both are produced without an allocation.
    sample_volume = sample_extent
    if sample_volume <= 1:
        istride = 1
        sample_max = 1
    else:
        istride = sample_stride
        sample_max = sample_stride
    ordered_fft_in_embedding_shape = _carray_integer_t_to_tuple(&sample_extent, 1)

    # volume==0 gate moved to _reproduce_stridedlayout_construction_on_stack_arrays
    # (whole-operand B2), so no per-sample check is needed here.

    # B1 (R2C/C2R last-axis reorder) is vacuous for a single FFT axis:
    # ordered_axes[-1] is always `axis` == axes[-1], so the reorder never triggers and
    # the smallest-stride check can never fail here.

    # result last-axis size + result shape.
    last_extent = op_shape[axis]
    last_axis_size = _last_axis_result_size(fft_kind, last_extent, last_axis_parity, fft_abstract_type)
    if last_axis_size == 0:
        raise ValueError(
            f"The size of the last FFT axis in the result for FFT type '{fft_abstract_type}' is 0 for operand shape = "
            f"{_carray_integer_t_to_tuple(op_shape, operand_dim)} and axes = {(axis,)}. To fix this, provide 'last_axis_parity' = "
            f"'odd' to the FFT options."
        )
    for i in range(operand_dim):
        result_shape[i] = op_shape[i]
    result_shape[axis] = last_axis_size

    # interleaving test (unchanged).
    is_sample_interleaved = batch_size > 1 and idistance <= sample_max

    # The ignored policy follows the same layout path as "optimized".
    if result_layout == "natural" or not is_sample_interleaved:
        natural_layout = True
        _setup_base(&base, &result_shape[0], &result_strides[0], operand_dim, itemsize)
        set_base_dense_strides(base, ORDER_PERM, &order_vec)
    else:
        # optimized layout: batch axes outermost, then the single sample axis.
        natural_layout = False
        result_order_vec.resize(operand_dim)
        for i in range(num_batch):
            result_order_vec[i] = batch_axes[i]
        result_order_vec[num_batch] = axis
        _setup_base(&base, &result_shape[0], &result_strides[0], operand_dim, itemsize)
        set_base_dense_strides(base, ORDER_PERM, &result_order_vec)

    # output batch flatten + odistance (unchanged).
    for i in range(num_batch):
        out_batch_shape[i] = result_shape[batch_axes[i]]
        out_batch_strides[i] = result_strides[batch_axes[i]]
    _setup_base(&base, &out_batch_shape[0], &out_batch_strides[0], num_batch, itemsize)
    out_batch_volume = base_volume(base)
    base_layout_flatten_in_c_order(flat_out_batch, base, out_batch_volume, flattening_axes_mask_from_range(num_batch, 0, -1))
    out_batch_ndim = flat_out_batch.ndim
    base_layout_min_max_stride(out_batch_volume, flat_out_batch, out_batch_min, out_batch_max)
    odistance = out_batch_min

    # the single output sample axis. `base` is kept pointing at it
    # for the natural-layout contiguity check below.
    out_sample_shape[0] = result_shape[axis]
    out_sample_strides[0] = result_strides[axis]
    _setup_base(&base, &out_sample_shape[0], &out_sample_strides[0], 1, itemsize)
    out_sample_size = base_volume(base)
    base_layout_min_max_stride(out_sample_size, base, out_sample_min, out_sample_max)
    ostride = out_sample_min

    if natural_layout and is_sample_interleaved:
        # a natural layout is only possible if the output batch is
        # still tileable and the output sample is still contiguous.
        if out_batch_ndim != 1:
            if logger is None:
                return None
            # descriptive message for a non-tileable output batch (natural).
            raise _unsupported_layout(
                operand_dim, (axis,), logger,
                f"The operand layout corresponding to shape = {_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides = {_carray_integer_t_to_tuple(op_strides, operand_dim)} "
                f"together with the specified axes = {(axis,)} is currently not supported with "
                "result_layout='natural', because the output batch would not be tileable."
            )
        if not base_is_dense(out_sample_size, base, ORDER_C, NULL, False, True):
            if logger is None:
                return None
            # descriptive message for a non-contiguous output sample (natural).
            raise _unsupported_layout(
                operand_dim, (axis,), logger,
                f"The operand layout corresponding to shape = {_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides = {_carray_integer_t_to_tuple(op_strides, operand_dim)} "
                f"together with the specified axes = {(axis,)} is currently not supported with "
                "result_layout='natural', because the output sample would be non-contiguous."
            )

    # Mutates istride/ostride in place; the updated values are published below.
    _apply_execution_constraints(
        execution_name, dtype, fft_kind, fft_abstract_type,
        1, batch_size, out_sample_size, &istride, &ostride,
    )

    # Publish the raw traits (num_sample is fixed to 1 here).
    pt.istride = istride
    pt.idistance = idistance
    pt.ostride = ostride
    pt.odistance = odistance
    pt.batch_size = batch_size
    pt.optimized_result_layout = not natural_layout
    pt.is_sample_interleaved = is_sample_interleaved
    pt.operand_dim = operand_dim
    pt.num_sample = 1
    for i in range(operand_dim):
        pt.result_shape[i] = result_shape[i]
        pt.result_strides[i] = result_strides[i]
    pt.sample_shape[0] = sample_extent
    pt.out_sample_shape[0] = out_sample_shape[0]
    pt.sample_axes[0] = axis

    return ordered_fft_in_embedding_shape


def _validate_key_structure(object key) -> tuple:
    # estimate_workspace_size uses this to check a caller-provided key before
    # unpacking it. Other APIs accepting FFT keys can reuse the same checks.
    # _build_key and _build_key_single_axis return the same tuple structure,
    # with plan_args supplied by _finish_plan_args. Keep these checks in sync
    # with those builders; this does not validate the FFT parameter values.
    # The key layout is not part of the public FFTKey contract,
    # so the error message is kept general.
    if not (
        isinstance(key, tuple)
        and len(key) == 5  # (plan_args, callbacks, execution, operand_spec, operation_spec)
        and isinstance(key[0], tuple)  # plan_args
        and len(key[0]) == 12  # cuFFT Xt plan arguments
        and isinstance(key[2], tuple)  # ("cuda", device_id) or ("cpu", num_threads)
        and len(key[2]) == 2
        and isinstance(key[3], tuple)  # operand_spec: (package, operand_device_id)
        and len(key[3]) == 2
        and isinstance(key[4], tuple)  # operation_spec: (inplace, blocking, allocator_identity, result_layout)
        and len(key[4]) == 4
    ):
        raise ValueError(
            "The key must be an FFTKey as returned by FFT.create_key(), "
            f"FFT.create_key_from_metadata(), or FFT.get_key(). Got {key!r}."
        )
    return key


cpdef object _result_layout_key(str result_layout, bint is_sample_interleaved, bint inplace):
    # The key's result-layout part: the policy only when the traits computation used it,
    # which it does only for interleaved samples (a batch axis inside the sample in
    # memory). Otherwise both policies give the same traits, and None keeps those requests
    # on one key. An in-place result is the operand itself so the policy is ignored
    # as per FFTOptions.result_layout rules, and is None too.
    # FFT.__init__ and the key builders both use it.
    return result_layout if (is_sample_interleaved and not inplace) else None


cdef int _check_inplace_unique(
    extent_t* op_shape,
    stride_t* op_strides,
    int operand_dim,
    int itemsize,
) except -1:
    # Reject an in-place transform whose operand overlaps in memory: the result is written
    # back to the operand.
    cdef axis_vec_t order_vec
    cdef BaseLayout base
    fill_stride_order(op_shape, op_strides, operand_dim, order_vec)
    _setup_base(&base, op_shape, op_strides, operand_dim, itemsize)
    if not base_is_unique(base_volume(base), base, order_vec):
        raise ValueError(
            f"In-place transform is not supported because the tensor with shape "
            f"{_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides {_carray_integer_t_to_tuple(op_strides, operand_dim)} "
            f"overlaps in memory."
        )
    return 0


# The FFT runs on a dense internal copy of the operand when the operand is copied across
# memory spaces, and for C2R, which overwrites its input. The copy keeps the operand's
# stride order (_set_dense_strides_in_stride_order); see _plan_traits.
cdef enum:
    NO_COPY = 0
    COPY_IN_SAME_SPACE = 1     # C2R in the operand's memory space
    COPY_ACROSS_SPACES = 2


cdef int _set_dense_strides_in_stride_order(
    extent_t* op_shape,
    stride_t* op_strides,  # in/out: the operand strides, replaced by the copy's strides
    int operand_dim,
    int itemsize,
    int fft_kind,
    tuple axes_tuple,      # normalized FFT axes
) except -1:
    # Sets dense strides in the stride order that the traits computation uses for the
    # operand, i.e. after the R2C/C2R last-axis rule (B1) breaks ties among the FFT axes,
    # so the copy's "natural" result has the operand's "natural" result layout. If only
    # strides of axes of extent 1 change (a dense operand), the operand's strides are kept,
    # and so is its key.
    cdef axis_vec_t order_vec
    cdef BaseLayout base
    cdef stride_t old_strides[MAXND]
    cdef Py_ssize_t naxes = len(axes_tuple)
    cdef int i
    cdef bint changed = False
    for i in range(operand_dim):
        old_strides[i] = op_strides[i]
    fill_stride_order(op_shape, op_strides, operand_dim, order_vec)
    if _enforce_last_fft_axis_smallest_stride(
        order_vec, op_shape, op_strides, operand_dim, itemsize,
        fft_kind, axes_tuple, naxes, <axis_t>axes_tuple[naxes - 1], None,
    ):
        fill_stride_order(op_shape, op_strides, operand_dim, order_vec)  # infeasible: order_vec was reordered
    _setup_base(&base, op_shape, op_strides, operand_dim, itemsize)
    set_base_dense_strides(base, ORDER_PERM, &order_vec)
    for i in range(operand_dim):
        if op_shape[i] != 1 and op_strides[i] != old_strides[i]:
            changed = True
    if not changed:
        for i in range(operand_dim):
            op_strides[i] = old_strides[i]
    return 0


cdef inline int _copy_kind(tuple operand_spec, str execution_name, int fft_kind) except -1:
    if (operand_spec[1] == "cpu") != (execution_name == "cpu"):
        return COPY_ACROSS_SPACES
    return COPY_IN_SAME_SPACE if fft_kind == FFT_KIND_C2R else NO_COPY


cdef inline object _plan_traits_of_layout(
    extent_t* op_shape,
    stride_t* op_strides,
    int operand_dim,
    int itemsize,
    str dtype,
    int fft_kind,
    str fft_abstract_type,
    tuple axes_tuple,         # normalized FFT axes
    str execution_name,
    str last_axis_parity,
    str result_layout,
    object logger,            # None to return None for an unsupported layout, not raise
    PlanTraitsC* pt,
):
    if len(axes_tuple) == 1:
        return _compute_plan_traits_single_axis(
            op_shape, op_strides, operand_dim, itemsize, dtype, fft_kind,
            fft_abstract_type, <int>axes_tuple[0], execution_name, last_axis_parity,
            result_layout, logger, pt,
        )
    return _compute_plan_traits(
        op_shape, op_strides, operand_dim, itemsize, dtype, fft_kind,
        fft_abstract_type, axes_tuple, execution_name, last_axis_parity,
        result_layout, logger, pt,
    )


cdef object _plan_traits(
    extent_t* op_shape,
    stride_t* op_strides,     # in/out: the operand strides, replaced by the copy's strides
    int operand_dim,
    int itemsize,
    str dtype,
    int fft_kind,
    str fft_abstract_type,
    tuple axes_tuple,         # normalized FFT axes
    str execution_name,
    str last_axis_parity,
    str result_layout,
    bint inplace,
    int copy,                 # NO_COPY, COPY_IN_SAME_SPACE, or COPY_ACROSS_SPACES
    PlanTraitsC* pt,          # out: the raw plan traits of the buffer the FFT runs on
):
    # The plan traits of the buffer the FFT runs on: the operand, or its internal copy.
    # With a copy, only the copy's layout must be supported, including the execution's
    # restrictions; the operand needs positive strides on axes of extent greater than one
    # (a stride order). The copy keeps the stride order the traits computation uses for
    # the operand, which keeps the layout and the key of a dense operand, and the
    # operand's "natural" result layout; if that layout can't be planned, this raises,
    # whatever the result layout. So the copy doesn't depend on the result layout, and
    # only metadata decides (no device or library call): the key, the copy, and the plan
    # always agree. Returns the embedding shape from the traits computation.
    cdef stride_t user_strides[MAXND]
    cdef int i
    if copy == NO_COPY:
        embedding_shape = _plan_traits_of_layout(
            op_shape, op_strides, operand_dim, itemsize, dtype, fft_kind, fft_abstract_type,
            axes_tuple, execution_name, last_axis_parity, result_layout, _GET_FFT_PLAN_TRAITS_LOGGER, pt,
        )
        if inplace:
            _check_inplace_unique(op_shape, op_strides, operand_dim, itemsize)
        return embedding_shape
    for i in range(operand_dim):
        if op_shape[i] != 1 and op_strides[i] <= 0:
            raise ValueError("Operands with zero or negative strides are not supported for FFTs.")
        user_strides[i] = op_strides[i]
    if inplace:
        _check_inplace_unique(op_shape, op_strides, operand_dim, itemsize)
    _set_dense_strides_in_stride_order(op_shape, op_strides, operand_dim, itemsize, fft_kind, axes_tuple)
    embedding_shape = _plan_traits_of_layout(
        op_shape, op_strides, operand_dim, itemsize, dtype, fft_kind, fft_abstract_type,
        axes_tuple, execution_name, last_axis_parity, result_layout, None, pt,
    )
    if embedding_shape is not None:
        return embedding_shape
    raise _unsupported_layout(
        operand_dim, axes_tuple, _GET_FFT_PLAN_TRAITS_LOGGER,
        f"The FFT runs on a dense copy of the operand (across memory spaces, or for C2R, which overwrites "
        f"its input). The copy keeps the operand's stride order, which is not supported for the operand "
        f"layout corresponding to shape = {_carray_integer_t_to_tuple(op_shape, operand_dim)} and strides = "
        f"{_carray_integer_t_to_tuple(user_strides, operand_dim)} together with the specified axes = "
        f"{axes_tuple}. Convert the operand to a supported layout.",
        True,
    )


cdef tuple _build_key(
    extent_t* op_shape,
    stride_t* op_strides,
    int operand_dim,
    int itemsize,
    str dtype,
    object axes,               # None for every axis, else an iterable of ints (validate_axes normalizes)
    str execution_name,
    tuple exec_key,            # the key's execution tuple: ("cuda", device_id) or ("cpu", num_threads)
    tuple operand_spec,        # (package, operand_device_id)
    object options_fft_type,   # None (infer from dtype) or the requested fft_type string
    bint inplace,
    bint blocking,             # effective blocking (see _effective_blocking)
    object allocator_identity, # None or an _AllocatorIdentity (see _allocator_identity)
    str last_axis_parity,
    str result_layout,
    object prolog,
    object epilog,
):
    cdef PlanTraitsC pt
    cdef int fft_kind
    cdef tuple axes_tuple

    fft_abstract_type = _abstract_type_and_kind(dtype, options_fft_type, &fft_kind)

    # In-place is only valid for C2C.
    if inplace and fft_abstract_type != "C2C":
        raise ValueError(
            f"The in-place option (FFTOptions.inplace=True) is only supported for complex-to-complex FFT. "
            f"The FFT type is '{fft_abstract_type}'."
        )

    if axes is None:
        axes_tuple = tuple(range(operand_dim))
    else:
        axes_tuple = _validate_axes(axes, operand_dim)

    # The key describes the buffer the FFT runs on (see _plan_traits).
    embedding_shape = _plan_traits(
        op_shape, op_strides, operand_dim, itemsize, dtype, fft_kind,
        fft_abstract_type, axes_tuple, execution_name, last_axis_parity, result_layout,
        inplace, _copy_kind(operand_spec, execution_name, fft_kind), &pt,
    )

    cdef tuple plan_args = _finish_plan_args(&pt, embedding_shape, dtype, fft_kind, inplace)

    # Match create_fft_key: the operand spec, then the operation spec. The operation spec
    # holds the in-place mode, which must be explicit because identical plan arguments can
    # describe both in-place and out-of-place transforms, the effective blocking, the
    # allocator identity, and the result-layout policy when it applies.
    cdef tuple callback_key = _callback_key(prolog, epilog)
    cdef object result_layout_key = _result_layout_key(result_layout, pt.is_sample_interleaved, inplace)
    cdef tuple operation_spec = (inplace, blocking, allocator_identity, result_layout_key)
    return (plan_args, callback_key, exec_key, operand_spec, operation_spec)


cdef tuple _build_key_single_axis(
    extent_t* op_shape,
    stride_t* op_strides,
    int operand_dim,
    int itemsize,
    str dtype,
    int axis,                  # the single, already-validated, NON-NEGATIVE, in-range transform-axis index
    str execution_name,
    tuple exec_key,            # ("cuda", device_id) or ("cpu", num_threads)
    tuple operand_spec,        # (package, operand_device_id)
    object options_fft_type,   # None (infer from dtype) or the requested fft_type string
    bint inplace,
    bint blocking,             # effective blocking (see _effective_blocking)
    object allocator_identity, # None or an _AllocatorIdentity (see _allocator_identity)
    str last_axis_parity,
    str result_layout,
    object prolog,
    object epilog,
):
    cdef PlanTraitsC pt
    cdef int fft_kind

    fft_abstract_type = _abstract_type_and_kind(dtype, options_fft_type, &fft_kind)

    # In-place is only valid for C2C.
    if inplace and fft_abstract_type != "C2C":
        raise ValueError(
            f"The in-place option (FFTOptions.inplace=True) is only supported for complex-to-complex FFT. "
            f"The FFT type is '{fft_abstract_type}'."
        )

    # The key describes the buffer the FFT runs on, as in _build_key.
    embedding_shape = _plan_traits(
        op_shape, op_strides, operand_dim, itemsize, dtype, fft_kind,
        fft_abstract_type, (axis,), execution_name, last_axis_parity, result_layout,
        inplace, _copy_kind(operand_spec, execution_name, fft_kind), &pt,
    )

    cdef tuple plan_args = _finish_plan_args(&pt, embedding_shape, dtype, fft_kind, inplace)
    cdef tuple callback_key = _callback_key(prolog, epilog)
    cdef object result_layout_key = _result_layout_key(result_layout, pt.is_sample_interleaved, inplace)
    cdef tuple operation_spec = (inplace, blocking, allocator_identity, result_layout_key)
    return (plan_args, callback_key, exec_key, operand_spec, operation_spec)


cdef tuple _resolve_execution_fallback(
    execution: "ExecutionCUDA | ExecutionCPU | dict | None",  # subclass instance, dict, or invalid value
    str memory_space,                                         # "cpu" or "cuda"
):
    # Only dicts, subclass instances and invalid values reach here
    # Returns (execution_space, exec_key, num_threads): the CPU count
    # is handed back unresolved, because the reference runs the
    # backend probe before defaulting it.
    execution = check_or_create_one_of_options(
        (_ExecutionCUDA, _ExecutionCPU), execution, "'execution' options", default_name=memory_space
    )
    if execution.name == "cpu":
        return (EXECUTION_SPACE_CPU, None, execution.num_threads)
    return (EXECUTION_SPACE_CUDA, ("cuda", execution.device_id), None)


cdef tuple _resolve_execution_key_none(
    object operand_device_id,  # "cpu" for host memory, else the GPU holding the operand
):
    cdef object num_threads
    if operand_device_id != "cpu":
        if not _EXEC_UTILS_DICT["IS_EXEC_GPU_AVAILABLE"]:
            _exec_utils._check_init_cufft()
        # Without execution options a GPU operand runs on CUDA, on its own device.
        return _cuda_exec_key(operand_device_id, 0)
    if not _EXEC_UTILS_DICT["IS_EXEC_CPU_AVAILABLE"]:
        _exec_utils._check_init_fftw()
    num_threads = _EXEC_UTILS_DICT["NUM_THREADS_DEFAULT"]
    if num_threads is None:
        num_threads = _exec_utils._get_num_threads_default()
    if not isinstance(num_threads, int) or num_threads <= 0:
        raise ValueError("The 'num_threads' must be a positive integer")
    return _cpu_exec_key(num_threads)


cpdef tuple _resolve_execution_key(
    object operand_device_id,                                       # "cpu" for host memory, else the GPU holding the operand
    execution: "None | ExecutionCUDA | ExecutionCPU | str | dict",
):
    # Where an FFT runs, as the key's execution part: ("cuda", device_id) or
    # ("cpu", num_threads), so its first element is the execution space.
    # FFT.__init__ and the key builders both use it, so a key always
    # names the device the planned object runs on.
    # Execution half of what setup_options_and_execution does,
    # but meant to be faster with fewer indirections.

    # the easiest path is when execution is None, because in such
    # case, we rely on where the operand lives to determine the execution space
    # and we don't have to consider both execution and the operand.
    if execution is None:
        return _resolve_execution_key_none(operand_device_id)

    # anything below means execution is NOT None
    cdef int execution_space = EXECUTION_SPACE_CUDA
    cdef object num_threads = None
    cdef tuple exec_key = None

    # `execution` takes precedence over where the operand lives, so when the arg already holds
    # a concrete ExecutionCUDA/ExecutionCPU we read its .device_id / .num_threads directly
    # and skip extra logic.
    if type(execution) is _ExecutionCUDA:
        if not _EXEC_UTILS_DICT["IS_EXEC_GPU_AVAILABLE"]:
            _exec_utils._check_init_cufft()
        return _cuda_exec_key(operand_device_id, execution.device_id)
    if type(execution) is _ExecutionCPU:
        if not _EXEC_UTILS_DICT["IS_EXEC_CPU_AVAILABLE"]:
            _exec_utils._check_init_fftw()
        num_threads = execution.num_threads
        if num_threads is None:
            num_threads = _EXEC_UTILS_DICT["NUM_THREADS_DEFAULT"]
            if num_threads is None:
                num_threads = _exec_utils._get_num_threads_default()
        if not isinstance(num_threads, int) or num_threads <= 0:
            raise ValueError("The 'num_threads' must be a positive integer")
        return _cpu_exec_key(num_threads)

    # execution is a str or a dict: normalize it (str fast-path, else the fallback that
    # runs check_or_create_one_of_options).
    if type(execution) is str:
        if execution == "cuda" or execution.lower() == "cuda":
            exec_key = _CUDA0_EXEC_KEY
        elif execution.lower() == "cpu":
            execution_space = EXECUTION_SPACE_CPU
        else:
            execution_space, exec_key, num_threads = _resolve_execution_fallback(execution, "cpu" if operand_device_id == "cpu" else "cuda")
    else:
        execution_space, exec_key, num_threads = _resolve_execution_fallback(execution, "cpu" if operand_device_id == "cpu" else "cuda")

    # For CUDA, `exec_key` holds the options' device here (set below to the device the FFT
    # runs on); for CPU it is still None: the count it needs is defaulted and validated
    # only after the probe, which is the order the reference uses.

    if execution_space == EXECUTION_SPACE_CPU:
        if not _EXEC_UTILS_DICT["IS_EXEC_CPU_AVAILABLE"]:
            _exec_utils._check_init_fftw()
        if num_threads is None:
            num_threads = _EXEC_UTILS_DICT["NUM_THREADS_DEFAULT"]
            if num_threads is None:
                num_threads = _exec_utils._get_num_threads_default()
        if not isinstance(num_threads, int) or num_threads <= 0:
            raise ValueError("The 'num_threads' must be a positive integer")
        return _cpu_exec_key(num_threads)
    if not _EXEC_UTILS_DICT["IS_EXEC_GPU_AVAILABLE"]:
        _exec_utils._check_init_cufft()
    return _cuda_exec_key(operand_device_id, exec_key[1])


cdef tuple _resolve_options(
    options: "None | FFTOptions | dict",
):
    # The options part of what setup_options_and_execution does. The last two elements are
    # whether blocking was requested explicitly (blocking=True rather than "auto") and the
    # workspace allocator (None for the default).
    fft_type = _DEFAULT_FFT_TYPE
    cdef bint inplace = _DEFAULT_INPLACE
    last_axis_parity = _DEFAULT_LAST_AXIS_PARITY
    result_layout = _DEFAULT_RESULT_LAYOUT
    if options is None:
        return (fft_type, inplace, last_axis_parity, result_layout, False, None)
    else:
        if type(options) is not _FFTOptions:
            options = check_or_create_options(_FFTOptions, options, "FFT options")
        fft_type = options.fft_type
        inplace = bool(options.inplace)
        last_axis_parity = options.last_axis_parity
        result_layout = _RESULT_LAYOUT_IGNORED if inplace else options.result_layout
        return (fft_type, inplace, last_axis_parity, result_layout, options.blocking is True, options.allocator)


cpdef bint _effective_blocking(bint requested, object operand_device_id, str execution_name):
    # Whether execution blocks: when requested, when the operand is on the host, or when
    # execution is on the CPU. FFT.__init__ and the key builders both use it.
    return requested or operand_device_id == "cpu" or execution_name == "cpu"


cdef class _AllocatorIdentity:
    # Stands for a custom workspace allocator in FFT keys: equal only for the same
    # allocator object, whatever its own __eq__ or __hash__ do. It holds a strong
    # reference, so the allocator's id can't be reused while a key exists.
    cdef readonly object allocator

    def __cinit__(self, object allocator):
        self.allocator = allocator

    def __hash__(self):
        return hash(id(self.allocator))

    def __eq__(self, other):
        if type(other) is not _AllocatorIdentity:
            return False
        return (<_AllocatorIdentity>other).allocator is self.allocator

    def __repr__(self):
        return f"_AllocatorIdentity({self.allocator!r})"


cpdef object _allocator_identity(object allocator, str execution_name):
    # The key's allocator part: None for the default allocator and for CPU execution, which
    # takes no workspace allocator; otherwise a token for that allocator object.
    # FFT.__init__ and the key builders both use it.
    if allocator is None or execution_name == "cpu":
        return None
    return _AllocatorIdentity(allocator)


cdef int _reproduce_stridedlayout_construction_on_stack_arrays(
    shape: "Sequence[int]",
    strides: "Sequence[int] | None",  # strides in elements (or bytes if strides_in_bytes), or None for dense C-contiguous
    int itemsize,
    extent_t* op_shape,               # out: stack array filled with the shape
    stride_t* op_strides,             # out: stack array filled with the strides
    bint strides_in_bytes=False,      # when True, `strides` are byte strides folded to element strides via // itemsize
) except -1:
    # this is doing (I think) the same thing as StridedLayout construction,
    # but using stack arrays so no operand layout is allocated.
    # this is admittedly redoing things, but it shows that we can be faster.
    cdef tuple shape_tuple = as_tuple(shape)
    cdef int ndim = len(shape_tuple)
    cdef int i
    cdef stride_t s
    cdef tuple strides_tuple

    # init_base_layout's ndim bound (_layout.pxd).
    if ndim < 0 or ndim > STRIDED_LAYOUT_MAX_NDIM:
        raise ValueError(
            f"Unsupported number of dimensions: {ndim}. Max supported ndim is {STRIDED_LAYOUT_MAX_NDIM}"
        )

    # itemsize comes from NAME_TO_ITEM_SIZE, always a positive power of two, so
    # _validate_itemsize is skipped

    # validate_base_shape (_layout.pxd): negative extents are rejected before the
    # strides length is even looked at.
    for i in range(ndim):
        op_shape[i] = shape_tuple[i]
        if op_shape[i] < 0:
            raise ValueError("Extents must be non-negative")

    # whole-operand FFT gate B2: layout.volume == 0. Negatives are already
    # rejected above, so volume == 0 iff some extent is 0 (equality test avoids overflow).
    for i in range(ndim):
        if op_shape[i] == 0:
            raise ValueError("Invalid number of FFT data points (0) specified.")

    if strides is None:
        fill_contiguous_strides(op_shape, ndim, b'C', op_strides)
    else:
        strides_tuple = as_tuple(strides)
        if len(strides_tuple) != ndim:
            raise ValueError(
                f"Strides, if provided, must have the same length as shape. Shape has {ndim} dimensions, "
                f"but strides has {len(strides_tuple)} elements."
            )
        if strides_in_bytes:
            # Require exact division so byte offsets cannot become truncated element strides.
            for i in range(ndim):
                s = <stride_t>strides_tuple[i]
                if s % itemsize != 0:
                    raise ValueError(
                        f"Operand byte stride {s} is not a multiple of the itemsize {itemsize}; "
                        f"strides_in_bytes requires byte strides divisible by the element size."
                    )
                op_strides[i] = s // itemsize
        else:
            for i in range(ndim):
                op_strides[i] = strides_tuple[i]

    return ndim


# ===================================================
#
# entry points usable from python
#
# ===================================================

# Thin public wrapper over cdef _abstract_type_and_kind so callers can
# resolve the abstract FFT type without a duplicate Python implementation.
# It discards the FFT_KIND_* discriminant that the cdef also computes.
def get_default_fft_abstract_type(
    str dtype,                # operand data-type name, e.g. "complex128"
    fft_type: "str | None",   # explicit fft type ("C2C"/"R2C"/"C2R") or None to infer from dtype
    /,
):
    cdef int fft_kind
    return _abstract_type_and_kind(dtype, fft_type, &fft_kind)


# Planning-path entry (supersedes get_fft_plan_traits): the ONE public way to
# get the full PlanTraits from operand metadata that is ALREADY resolved and validated.
# It expects operand metadata that is already resolved and validated by the caller (normalized
# axes or None, a valid dtype/itemsize); the only differences vs the key entries are the
# flattened,
# key-free inputs it takes instead of an execution object:
#   - `execution_name` is the concrete "cpu"/"cuda" string,
#   - `fft_abstract_type` is the resolved "C2C"/"R2C"/"C2R" string; passing it as
#     options_fft_type recovers the FFT_KIND_* discriminant through the same mapping the
#     key entries use,
#   - `logger` is the FFT's real logger so INFO/DEBUG/ERROR records match the reference.
# It rebuilds the operand layout on stack arrays (no StridedLayout allocation) and runs the
# same shared core as the key entries, then wraps the result as PlanTraits.
def compute_plan_traits(
    shape: "Sequence[int]",           # operand shape (extents)
    strides: "Sequence[int] | None",  # strides in elements, or None for dense C-contiguous
    axes: "Sequence[int] | None",     # normalized FFT axes, or None for every axis
    int itemsize,                     # operand itemsize in bytes, explicitly typed
    str dtype,                        # operand data-type name, e.g. "complex128"
    str execution_name,               # "cpu" or "cuda"
    str fft_abstract_type,            # resolved type string ("C2C"/"R2C"/"C2R")
    str last_axis_parity,             # last-axis parity for R2C/C2R ("even"/"odd")
    str result_layout,                # "natural"/"optimized" or _RESULT_LAYOUT_IGNORED
    logger: "logging.Logger",         # the FFT's real logger
    /,
):
    cdef extent_t op_shape[MAXND]
    cdef stride_t op_strides[MAXND]
    cdef int operand_dim = _reproduce_stridedlayout_construction_on_stack_arrays(
        shape, strides, itemsize, op_shape, op_strides
    )

    cdef int fft_kind
    _abstract_type_and_kind(dtype, fft_abstract_type, &fft_kind)

    cdef tuple axes_tuple = tuple(range(operand_dim)) if axes is None else tuple(axes)

    cdef PlanTraitsC pt
    embedding_shape = _compute_plan_traits(
        op_shape, op_strides, operand_dim, itemsize, dtype, fft_kind,
        fft_abstract_type, axes_tuple, execution_name, last_axis_parity,
        result_layout, logger, &pt,
    )
    # Wrap the raw PlanTraitsC into the Python PlanTraits the planning path
    # consumes.  Every sequence field is a tuple, matching what the reference stored
    # (StridedLayout.shape/.strides return tuples; ordered_axes was tuple(ordered_axes));
    # optimized_result_layout is coerced to a Python bool so its repr matches.
    return _PlanTraits(
        result_shape=_carray_integer_t_to_tuple(&pt.result_shape[0], pt.operand_dim),
        result_strides=_carray_integer_t_to_tuple(&pt.result_strides[0], pt.operand_dim),
        optimized_result_layout=bool(pt.optimized_result_layout),
        is_sample_interleaved=bool(pt.is_sample_interleaved),
        ordered_axes=_carray_integer_t_to_tuple(&pt.sample_axes[0], pt.num_sample),
        ordered_fft_in_shape=_carray_integer_t_to_tuple(&pt.sample_shape[0], pt.num_sample),
        ordered_fft_in_embedding_shape=embedding_shape,
        ordered_fft_out_shape=_carray_integer_t_to_tuple(&pt.out_sample_shape[0], pt.num_sample),
        fft_batch_size=pt.batch_size,
        istride=pt.istride,
        idistance=pt.idistance,
        ostride=pt.ostride,
        odistance=pt.odistance,
    )


# same semantics as create_key_from_metadata
# positional-only and no defaults are intentional here since we want lowest overhead
def create_key(
    shape: "Sequence[int]",                                        # operand shape (extents)
    strides: "Sequence[int] | None",                               # strides in elements, or None for dense C-contiguous
    axes: "Sequence[int] | None",                                  # FFT axes, or None for every axis
    dtype,                                                         # operand data-type name
    options: "FFTOptions | dict | None",                           # None, an FFTOptions, or a dict
    package,                                                       # the operand's package: "numpy", "cupy", or "torch"
    operand_device_id,                                             # "cpu" for host memory, else the GPU holding the operand
    execution: "ExecutionCUDA | ExecutionCPU | str | dict | None", # None, "cuda"/"cpu", an execution object, or a dict
    prolog: "DeviceCallable | None",                               # load callback or None
    epilog: "DeviceCallable | None",                               # store callback or None
    bint strides_in_bytes=False,                                   # when True, `strides` are byte strides folded to element strides
    /,
):
    cdef stride_t op_strides[MAXND]
    cdef int operand_dim
    return _create_key(
        shape, strides, axes, dtype, options, package, operand_device_id, execution, prolog, epilog,
        strides_in_bytes, op_strides, &operand_dim,
    )


# create_key without callbacks, which also returns the strides, in elements, of the buffer
# the FFT runs on: the operand's, or those of its internal copy (see _plan_traits).
def create_key_and_copy_strides(
    shape: "Sequence[int]",                                        # operand shape (extents)
    strides: "Sequence[int] | None",                               # strides in elements, or None for dense C-contiguous
    axes: "Sequence[int] | None",                                  # FFT axes, or None for every axis
    dtype,                                                         # operand data-type name
    options: "FFTOptions | dict | None",                           # None, an FFTOptions, or a dict
    package,                                                       # the operand's package: "numpy", "cupy", or "torch"
    operand_device_id,                                             # "cpu" for host memory, else the GPU holding the operand
    execution: "ExecutionCUDA | ExecutionCPU | str | dict | None", # None, "cuda"/"cpu", an execution object, or a dict
    /,
):
    cdef stride_t op_strides[MAXND]
    cdef int operand_dim
    key = _create_key(
        shape, strides, axes, dtype, options, package, operand_device_id, execution, None, None,
        False, op_strides, &operand_dim,
    )
    return key, _carray_integer_t_to_tuple(op_strides, operand_dim)


cdef tuple _create_key(
    object shape,
    object strides,
    object axes,
    object dtype,
    object options,
    object package,
    object operand_device_id,
    object execution,
    object prolog,
    object epilog,
    bint strides_in_bytes,
    stride_t* op_strides,     # out: the strides of the buffer the FFT runs on
    int* operand_dim_out,
):
    cdef object itemsize
    if not isinstance(dtype, str) or (itemsize := _NAME_TO_ITEM_SIZE.get(dtype)) is None:
        raise ValueError(
            f"Unsupported or invalid 'dtype' {dtype!r}. It must be one of the supported "
            f"data-type names: {_DTYPE_NAMES}."
        )

    cdef extent_t op_shape[MAXND]
    cdef int operand_dim
    operand_dim = _reproduce_stridedlayout_construction_on_stack_arrays(
        shape, strides, <int>itemsize, op_shape, op_strides, strides_in_bytes
    )
    operand_dim_out[0] = operand_dim

    if operand_dim == 0:
        raise ValueError(
            "FFT does not support a scalar (0-D) operand."
        )

    cdef tuple exec_key
    cdef object options_fft_type, last_axis_parity, result_layout
    cdef bint inplace, blocking
    cdef str execution_name

    exec_key = _resolve_execution_key(operand_device_id, execution)
    execution_name = exec_key[0]
    options_fft_type, inplace, last_axis_parity, result_layout, blocking, allocator = _resolve_options(options)
    blocking = _effective_blocking(blocking, operand_device_id, execution_name)
    cdef object allocator_identity = _allocator_identity(allocator, execution_name)
    cdef tuple operand_spec = (package, operand_device_id)

    # _build_key folds _compute_fft_plan_args_and_traits + create_fft_key
    return _build_key(
        op_shape,
        op_strides,
        operand_dim,
        <int>itemsize,
        dtype,
        axes,
        execution_name,
        exec_key,
        operand_spec,
        options_fft_type,
        inplace,
        blocking,
        allocator_identity,
        last_axis_parity,
        result_layout,
        prolog,
        epilog,
    )


# Specialization for when both options and execution are None.
# Behavior is/should be identical to:
#   create_key(
#       shape, strides, axes, dtype, None, operand_device_id, None, prolog, epilog
#   )
# but skips the generic _resolve_execution_key/_resolve_options dispatch.
def create_key_with_options_and_execution_none_equal_none(
    shape: "Sequence[int]",           # operand shape (extents)
    strides: "Sequence[int] | None",  # strides in elements, or None for dense C-contiguous
    axes: "Sequence[int] | None",     # FFT axes, or None for every axis
    dtype,                            # operand data-type name
    package,                          # the operand's package: "numpy", "cupy", or "torch"
    operand_device_id,                # "cpu" for host memory, else the GPU holding the operand
    prolog: "DeviceCallable | None",  # load callback or None
    epilog: "DeviceCallable | None",  # store callback or None
    bint strides_in_bytes=False,      # when True, `strides` are byte strides folded to element strides
    /,
):

    cdef object itemsize
    if not isinstance(dtype, str) or (itemsize := _NAME_TO_ITEM_SIZE.get(dtype)) is None:
        raise ValueError(
            f"Unsupported or invalid 'dtype' {dtype!r}. It must be one of the supported "
            f"data-type names: {_DTYPE_NAMES}."
        )

    cdef extent_t op_shape[MAXND]
    cdef stride_t op_strides[MAXND]
    cdef int operand_dim
    operand_dim = _reproduce_stridedlayout_construction_on_stack_arrays(
        shape, strides, <int>itemsize, op_shape, op_strides, strides_in_bytes
    )
    if operand_dim == 0:
        raise ValueError(
            "FFT does not support a scalar (0-D) operand."
        )

    # This function is specialized for the case where both options and execution are None.
    # Since options are None, we use the options-None defaults.
    cdef str execution_name
    cdef tuple exec_key
    exec_key = _resolve_execution_key_none(operand_device_id)
    execution_name = exec_key[0]
    cdef object options_fft_type = _DEFAULT_FFT_TYPE
    cdef bint inplace = _DEFAULT_INPLACE
    cdef bint blocking = _effective_blocking(False, operand_device_id, execution_name)
    cdef object allocator_identity = None  # default allocator
    cdef tuple operand_spec = (package, operand_device_id)
    cdef object last_axis_parity = _DEFAULT_LAST_AXIS_PARITY
    cdef object result_layout = _DEFAULT_RESULT_LAYOUT

    # _build_key folds _compute_fft_plan_args_and_traits + create_fft_key
    return _build_key(
        op_shape,
        op_strides,
        operand_dim,
        <int>itemsize,
        dtype,
        axes,
        execution_name,
        exec_key,
        operand_spec,
        options_fft_type,
        inplace,
        blocking,
        allocator_identity,
        last_axis_parity,
        result_layout,
        prolog,
        epilog,
    )


# Single-transformed-axis (len(axes) == 1) specialization of create_key. Same semantics
# and error behavior as create_key, but derives the plan traits with the collapsed 1-D
# sample core. It handles every options/execution form (via the shared _resolve_options /
# _resolve_execution_key). CONTRACT: the caller routes only genuine single-axis requests here, so
# this entry does NOT self-heal a multi-axis mis-dispatch; axis validation is kept solely
# for error parity with the general path.
def create_key_single_axis(
    shape: "Sequence[int]",                                        # operand shape (extents)
    strides: "Sequence[int] | None",                               # strides in elements, or None for dense C-contiguous
    axes: "Sequence[int] | None",                                  # FFT axes (expected to select a single axis)
    dtype,                                                         # operand data-type name
    options: "FFTOptions | dict | None",                           # None, an FFTOptions, or a dict
    package,                                                       # the operand's package: "numpy", "cupy", or "torch"
    operand_device_id,                                             # "cpu" for host memory, else the GPU holding the operand
    execution: "ExecutionCUDA | ExecutionCPU | str | dict | None", # None, "cuda"/"cpu", an execution object, or a dict
    prolog: "DeviceCallable | None",                               # load callback or None
    epilog: "DeviceCallable | None",                               # store callback or None
    bint strides_in_bytes=False,                                   # when True, `strides` are byte strides folded to element strides
    /,
):

    cdef object itemsize
    if not isinstance(dtype, str) or (itemsize := _NAME_TO_ITEM_SIZE.get(dtype)) is None:
        raise ValueError(
            f"Unsupported or invalid 'dtype' {dtype!r}. It must be one of the supported "
            f"data-type names: {_DTYPE_NAMES}."
        )

    cdef extent_t op_shape[MAXND]
    cdef stride_t op_strides[MAXND]
    cdef int operand_dim
    operand_dim = _reproduce_stridedlayout_construction_on_stack_arrays(
        shape, strides, <int>itemsize, op_shape, op_strides, strides_in_bytes
    )

    if operand_dim == 0:
        raise ValueError(
            "FFT does not support a scalar (0-D) operand."
        )

    cdef tuple exec_key
    cdef object options_fft_type, last_axis_parity, result_layout
    cdef bint inplace, blocking
    cdef str execution_name
    cdef int axis

    exec_key = _resolve_execution_key(operand_device_id, execution)
    execution_name = exec_key[0]
    options_fft_type, inplace, last_axis_parity, result_layout, blocking, allocator = _resolve_options(options)
    blocking = _effective_blocking(blocking, operand_device_id, execution_name)
    cdef object allocator_identity = _allocator_identity(allocator, execution_name)
    cdef tuple operand_spec = (package, operand_device_id)

    # The caller guarantees a genuine single transform axis here; axis validation is kept only
    # for error parity with the general path (axes=None => 1-D operand => axis 0).
    if axes is None:
        axis = 0
    else:
        validated_axes = _validate_axes(axes, operand_dim)
        # Empty axes are normally routed to the general path, but guard here too so a
        # direct call matches the reference instead of raising IndexError.
        if len(validated_axes) == 0:
            raise ValueError("At least one FFT axis must be specified, got empty sequence.")
        axis = <int>validated_axes[0]

    return _build_key_single_axis(
        op_shape,
        op_strides,
        operand_dim,
        <int>itemsize,
        dtype,
        axis,
        execution_name,
        exec_key,
        operand_spec,
        options_fft_type,
        inplace,
        blocking,
        allocator_identity,
        last_axis_parity,
        result_layout,
        prolog,
        epilog,
    )


# Single-transformed-axis specialization of create_key_with_options_and_execution_none_
# equal_none: both options and execution are None, and len(axes) == 1. Combines the
# options/execution None fast entry with the collapsed 1-D sample core.
def create_key_single_axis_with_options_and_execution_none_equal_none(
    shape: "Sequence[int]",           # operand shape (extents)
    strides: "Sequence[int] | None",  # strides in elements, or None for dense C-contiguous
    axes: "Sequence[int] | None",     # FFT axes (expected to select a single axis)
    dtype,                            # operand data-type name
    package,                          # the operand's package: "numpy", "cupy", or "torch"
    operand_device_id,                # "cpu" for host memory, else the GPU holding the operand
    prolog: "DeviceCallable | None",  # load callback or None
    epilog: "DeviceCallable | None",  # store callback or None
    bint strides_in_bytes=False,      # when True, `strides` are byte strides folded to element strides
    /,
):

    cdef object itemsize
    if not isinstance(dtype, str) or (itemsize := _NAME_TO_ITEM_SIZE.get(dtype)) is None:
        raise ValueError(
            f"Unsupported or invalid 'dtype' {dtype!r}. It must be one of the supported "
            f"data-type names: {_DTYPE_NAMES}."
        )

    cdef extent_t op_shape[MAXND]
    cdef stride_t op_strides[MAXND]
    cdef int operand_dim
    operand_dim = _reproduce_stridedlayout_construction_on_stack_arrays(
        shape, strides, <int>itemsize, op_shape, op_strides, strides_in_bytes
    )
    if operand_dim == 0:
        raise ValueError(
            "FFT does not support a scalar (0-D) operand."
        )

    # Both options and execution are None: use the options-None defaults.
    cdef str execution_name
    cdef tuple exec_key
    exec_key = _resolve_execution_key_none(operand_device_id)
    execution_name = exec_key[0]
    cdef object options_fft_type = _DEFAULT_FFT_TYPE
    cdef bint inplace = _DEFAULT_INPLACE
    cdef bint blocking = _effective_blocking(False, operand_device_id, execution_name)
    cdef object allocator_identity = None  # default allocator
    cdef tuple operand_spec = (package, operand_device_id)
    cdef object last_axis_parity = _DEFAULT_LAST_AXIS_PARITY
    cdef object result_layout = _DEFAULT_RESULT_LAYOUT
    cdef int axis

    # The caller guarantees a genuine single transform axis here; axis validation is kept only
    # for error parity with the general path (axes=None => 1-D operand => axis 0).
    if axes is None:
        axis = 0
    else:
        validated_axes = _validate_axes(axes, operand_dim)
        # Empty axes are normally routed to the general path, but guard here too so a
        # direct call matches the reference instead of raising IndexError.
        if len(validated_axes) == 0:
            raise ValueError("At least one FFT axis must be specified, got empty sequence.")
        axis = <int>validated_axes[0]

    return _build_key_single_axis(
        op_shape,
        op_strides,
        operand_dim,
        <int>itemsize,
        dtype,
        axis,
        execution_name,
        exec_key,
        operand_spec,
        options_fft_type,
        inplace,
        blocking,
        allocator_identity,
        last_axis_parity,
        result_layout,
        prolog,
        epilog,
    )
