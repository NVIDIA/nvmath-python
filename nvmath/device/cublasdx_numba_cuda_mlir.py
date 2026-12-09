# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy
from numba_cuda_mlir import cuda, types
from numba_cuda_mlir._mlir.dialects import arith, llvm
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir.compiler import declare_device
from numba_cuda_mlir.errors import TypingError
from numba_cuda_mlir.extending import (
    intrinsic,
    lowering_registry,
    overload,
    overload_method,
    type_callable,
    typing_registry,
)
from numba_cuda_mlir.lowering_utilities import convert
from numba_cuda_mlir.lowering_utilities.type_conversions import to_numba_type
from numba_cuda_mlir.models import StructModel, register_model
from numba_cuda_mlir.numba_cuda.cudadrv.linkable_code import LTOIR
from numba_cuda_mlir.numba_cuda.extending import typeof_impl
from numba_cuda_mlir.numba_cuda.misc.special import literally
from numba_cuda_mlir.numba_cuda.np import numpy_support
from numba_cuda_mlir.numba_cuda.typing.templates import signature

from nvmath.device.common import (
    axpby,
    clear,
    copy,
    copy_fragment,
    copy_wait,
    make_fragment_like,
    make_tensor,
)
from nvmath.device.common_cuda import get_default_code_type
from nvmath.device.common_numba_cuda_mlir import (
    HostDescriptorBase,
    get_array_pointer,
    get_value_ptr,
    int_to_uint32_ptr,
    overload_type_attribute,
    register_dummy_type,
)
from nvmath.device.common_opaque_tensor_numba_cuda_mlir import (
    LayoutModel,
    LayoutType,
    MathdxOpaqueTensorType,
    OpaqueTensorModel,
    OpaqueTensorType,
    _array_generic_data_ptr,
    build_layout_desc,
    build_opaque_tensor,
    copy_tensor_members,
    get_mathdx_tensor,
    identified_struct,
    insert_member,
    mathdx_tensor_type,
)
from nvmath.device.cublasdx import (
    DevicePipeline,
    Matmul,
    TilePipeline,
    _BlasMatmulLayout,
    _BlasMatmulLikeLayout,
    compile_blas_accumulator_finish_accumulation,
    compile_blas_accumulator_init,
    compile_blas_axpby,
    compile_blas_clear,
    compile_blas_copy,
    compile_blas_device_pipeline_reset_tile,
    compile_blas_execute,
    compile_blas_is_index_in_bounds,
    compile_blas_is_predicated,
    compile_blas_is_thread_active,
    compile_blas_map_idx2crd_partitioner,
    compile_blas_tile_pipeline_accumulator_init,
    compile_blas_tile_pipeline_copy,
    compile_blas_tile_pipeline_destroy,
    compile_blas_tile_pipeline_execute,
    compile_blas_tile_pipeline_init,
)
from nvmath.device.types import complex32, complex64, complex128

from .cublasdx_backend import (
    _BLAS_COMPILED_ARGS,
    _BLAS_DEFINITION_ARGS,
    _BLAS_LAYOUT_METHODS,
    _DEVICE_PIPELINE_COMPILED_ARGS,
    _DEVICE_PIPELINE_DEFINITION_ARGS,
    _PARTITIONER_TAKES_ACCUMULATOR,
    _TILE_PIPELINE_COMPILED_ARGS,
    _TILE_PIPELINE_DEFINITION_ARGS,
    generate_copy_wait_lto,
)

_VALUE_TYPE_BY_NUMBA_IR = {to_numba_type(vt): vt for vt in (complex32, complex64, complex128)}

# ==============================================
# Helpers
# ==============================================


def _check_array_value_types(MM: Matmul, a: types.Array, b: types.Array, c: types.Array) -> bool:
    expected = tuple(to_numba_type(vt) for vt in MM._traits.value_types)
    return (a.dtype, b.dtype, c.dtype) == expected


def _host_dtype(numba_dtype: types.Number):
    if numba_dtype == types.complex32:
        return complex32
    return numpy.dtype(numpy_support.as_dtype(numba_dtype)).type


def _value_dtype(numba_dtype: types.Number):
    # Inverse of to_numba_type for nvmath complex types, complex32 has no numpy dtype.
    value_type = _VALUE_TYPE_BY_NUMBA_IR.get(numba_dtype)
    if value_type is not None:
        return value_type

    return numpy.dtype(numpy_support.as_dtype(numba_dtype)).type


def assert_suggested_tensors(tensors: tuple[types.Type, ...]) -> None:
    """
    Verify that all tensors are suggested or not suggested at the same time.

    BlasAccumulatorType subclasses OpaqueTensorType here
    (unlike numba-cuda), so it is covered.
    """
    suggested = []

    for tensor in tensors:
        assert isinstance(tensor, OpaqueTensorType) and isinstance(tensor.layout, BlasLayoutType)
        suggested.append(tensor.layout.layout.suggested)

    if any(suggested) and not all(suggested):
        raise TypingError("All tensors must be either suggested or not suggested at the same time.")


def assert_tensors_match_matmul(MM: Matmul, layouts: tuple[_BlasMatmulLayout, ...]) -> None:
    if any(BlasType(layout.MM) != BlasType(MM) for layout in layouts):
        raise TypingError(
            "All tensors passed to execute must be created from the same Matmul. "
            "To reuse a buffer, wrap it again with make_tensor(buffer, MM.get_layout_*())."
        )


def assert_tensors_in_order(layouts: tuple[_BlasMatmulLayout, ...]) -> None:
    if tuple(layout.tensor_index for layout in layouts) != (0, 1, 2):
        raise TypingError("Tensors passed to execute must be given in A, B, C order.")


def _declare_accumulator_partitioner_function(accumulator: "BlasAccumulatorType", compile_fn, *extra_args):
    """Declares a partitioner device function that follows the accumulator's own layout.
    With libmathdx >= 0.4.2 it takes the accumulator instance as its first argument."""
    layout = accumulator.layout.layout
    code, symbol = compile_fn(accumulator.MM, code_type=get_default_code_type(), accumulator=layout)
    if _PARTITIONER_TAKES_ACCUMULATOR:
        extra_args = (MathdxOpaqueTensorType(layout.dynamic_strides_size, layout.dynamic_shape_size), *extra_args)
    sig = signature(types.void, *extra_args)
    return declare_device(symbol, sig, link=LTOIR(code.data), abi="c")


# ==============================================
# Matmul Type
# ==============================================


class BlasType(HostDescriptorBase):
    """
    Type class associated with the `cublasdx.Matmul`.
    """

    def __init__(self, blas: Matmul) -> None:
        assert isinstance(blas, Matmul)
        super().__init__(blas, _BLAS_DEFINITION_ARGS, "BlasNumba")

    def _definition_value(self, attr: str):
        # Use the private field: the public `transpose_mode` property is deprecated and
        # reading it here would emit an unexpected DeprecationWarning to users.
        if attr == "transpose_mode":
            return self.host_descriptor._transpose_mode
        return super()._definition_value(attr)


register_dummy_type(BlasType, Matmul, _BLAS_DEFINITION_ARGS + _BLAS_COMPILED_ARGS)


# ==============================================
# Matmul layout getters
# ==============================================


@intrinsic
def _blas_layout(typingctx, blas_numba, method, leading_dimension):
    if not isinstance(blas_numba, BlasType) or not isinstance(method, types.StringLiteral):
        return None

    has_ld = not isinstance(leading_dimension, (types.NoneType, types.Omitted))
    if has_ld and not isinstance(leading_dimension, types.Integer):
        return None

    layout = getattr(blas_numba.host_descriptor, method.literal_value)()
    return_type = BlasLayoutType(layout)

    def codegen(lower_ctx, target, args, kwargs) -> None:
        dim_values = []
        if layout.dynamic_strides_size > 0:
            assert layout.dynamic_strides_size == 1
            if has_ld:
                ld = convert(lower_ctx.load_var(args[2]), T.i64())
            else:
                # Use default MM ld when value is not provided
                ld = arith.constant(T.i64(), layout.MM.leading_dimension[layout.tensor_index])
            dim_values = [ld]
        lower_ctx.store_var(target, build_layout_desc(lower_ctx, return_type, dim_values))

    return signature(return_type, blas_numba, method, leading_dimension), codegen


def ol_blas_layout(blas_numba: BlasType, method: str, leading_dimension=None):
    # leading_dimension is available only for global memory
    if ("gmem" not in method) and (leading_dimension not in {None, types.Omitted(None)}):
        return None

    return lambda blas_numba, leading_dimension=None: _blas_layout(blas_numba, method, leading_dimension)


def overload_blas_layout_method(method: str) -> None:
    overload_method(BlasType, method, strict=False, inline="always", typing_registry=typing_registry)(
        lambda blas_numba, leading_dimension=None: ol_blas_layout(blas_numba, method, leading_dimension)
    )


for _method in _BLAS_LAYOUT_METHODS:
    overload_blas_layout_method(_method)


# ==============================================
# Matmul executes
# ==============================================


@overload_method(BlasType, "execute", strict=False, typing_registry=typing_registry)
def ol_blas_execute(blas_numba: BlasType, _arg1, _arg2, _arg3, _arg4=None, _arg5=None, _arg6=None, _arg7=None, _arg8=None):
    if not isinstance(blas_numba, BlasType):
        return

    none_set = {None, types.Omitted(None), types.none}
    MM = blas_numba.host_descriptor

    # execute(a, b, c) -> tensors API with rmem accumulator
    if {_arg4, _arg5, _arg6, _arg7, _arg8} <= none_set:
        return _build_execute_tensors_rmem_impl(MM, _arg1, _arg2, _arg3)

    # execute(alpha, a, b, beta, c) -> tensors API (smem) or plain arrays (static ld)
    if {_arg6, _arg7, _arg8} <= none_set:
        if isinstance(_arg2, OpaqueTensorType):
            return _build_execute_tensors_smem_impl(MM, _arg1, _arg2, _arg3, _arg4, _arg5)
        return _build_execute_basic_impl(MM, _arg1, _arg2, _arg3, _arg4, _arg5)

    # execute(alpha, a, lda, b, ldb, beta, c, ldc) -> plain arrays (dynamic ld)
    return _build_execute_ldabc_impl(MM, _arg1, _arg2, _arg3, _arg4, _arg5, _arg6, _arg7, _arg8)


def _build_execute_basic_impl(MM: Matmul, alpha, a, b, beta, c):
    if (
        not all(isinstance(x, types.Number) for x in (alpha, beta))
        or not all(isinstance(x, types.Array) for x in (a, b, c))
        or not _check_array_value_types(MM, a, b, c)
    ):
        return None

    code, symbol = compile_blas_execute(
        MM,
        code_type=get_default_code_type(),
        execute_api="static_leading_dimensions",
    )

    c_value_type = MM.c_value_type
    c_ptr = types.CPointer(c.dtype)
    sig = types.void(c_ptr, types.CPointer(a.dtype), types.CPointer(b.dtype), c_ptr, c_ptr)
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(_, alpha, a, b, beta, c, _arg6=None, _arg7=None, _arg8=None):
        aptr = get_array_pointer(a)
        bptr = get_array_pointer(b)
        cptr = get_array_pointer(c)
        alpha_ptr = get_value_ptr(c_value_type(alpha))
        beta_ptr = get_value_ptr(c_value_type(beta))

        blas_device_func(alpha_ptr, aptr, bptr, beta_ptr, cptr)

    return impl


def _build_execute_ldabc_impl(MM: Matmul, alpha, a, lda, b, ldb, beta, c, ldc):
    if (
        not all(isinstance(x, types.Number) for x in (alpha, beta))
        or not all(isinstance(x, types.Array) for x in (a, b, c))
        or not all(isinstance(x, types.Integer) for x in (lda, ldb, ldc))
        or not _check_array_value_types(MM, a, b, c)
    ):
        return None

    code, symbol = compile_blas_execute(
        MM,
        code_type=get_default_code_type(),
        execute_api="dynamic_leading_dimensions",
    )

    c_value_type = MM.c_value_type
    ld_ptr = types.CPointer(types.uint32)
    c_ptr = types.CPointer(c.dtype)
    sig = types.void(c_ptr, types.CPointer(a.dtype), ld_ptr, types.CPointer(b.dtype), ld_ptr, c_ptr, c_ptr, ld_ptr)
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(_, alpha, a, lda, b, ldb, beta, c, ldc):
        aptr = get_array_pointer(a)
        bptr = get_array_pointer(b)
        cptr = get_array_pointer(c)
        alpha_ptr = get_value_ptr(c_value_type(alpha))
        beta_ptr = get_value_ptr(c_value_type(beta))
        lda_ptr = int_to_uint32_ptr(lda)
        ldb_ptr = int_to_uint32_ptr(ldb)
        ldc_ptr = int_to_uint32_ptr(ldc)

        blas_device_func(alpha_ptr, aptr, lda_ptr, bptr, ldb_ptr, beta_ptr, cptr, ldc_ptr)

    return impl


def _build_execute_tensors_rmem_impl(MM: Matmul, a, b, c):
    if not all(isinstance(x, OpaqueTensorType) for x in (a, b, c)) or any(isinstance(x, BlasAccumulatorType) for x in (a, b)):
        return None

    a_layout, b_layout, c_layout = (x.layout.layout for x in (a, b, c))
    if not all(isinstance(x, _BlasMatmulLayout) for x in (a_layout, b_layout, c_layout)) or not (
        c_layout.memory_space == "r" or c_layout.accumulator
    ):
        return None

    assert_suggested_tensors((a, b, c))
    assert_tensors_match_matmul(MM, (a_layout, b_layout, c_layout))
    assert_tensors_in_order((a_layout, b_layout, c_layout))

    code, symbol = compile_blas_execute(
        MM,
        code_type=get_default_code_type(),
        execute_api="tensors",
        tensor_types=(a_layout.tensor_type, b_layout.tensor_type, c_layout.tensor_type),
    )

    sig = types.void(mathdx_tensor_type(a), mathdx_tensor_type(b), mathdx_tensor_type(c))
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(_, a, b, c, _arg4=None, _arg5=None, _arg6=None, _arg7=None, _arg8=None):
        blas_device_func(get_mathdx_tensor(a), get_mathdx_tensor(b), get_mathdx_tensor(c))

    return impl


def _build_execute_tensors_smem_impl(MM: Matmul, alpha, a, b, beta, c):
    if (
        not all(isinstance(x, types.Number) for x in (alpha, beta))
        or not all(isinstance(x, OpaqueTensorType) for x in (a, b, c))
        or any(isinstance(x, BlasAccumulatorType) for x in (a, b, c))
    ):
        return None

    a_layout, b_layout, c_layout = (x.layout.layout for x in (a, b, c))
    if not all(isinstance(x, _BlasMatmulLayout) for x in (a_layout, b_layout, c_layout)) or c_layout.memory_space != "s":
        return None

    assert_tensors_match_matmul(MM, (a_layout, b_layout, c_layout))
    assert_tensors_in_order((a_layout, b_layout, c_layout))

    code, symbol = compile_blas_execute(
        MM,
        code_type=get_default_code_type(),
        execute_api="tensors",
        tensor_types=(a_layout.tensor_type, b_layout.tensor_type, c_layout.tensor_type),
    )

    c_value_type = _host_dtype(c.dtype)
    c_ptr = types.CPointer(c.dtype)
    sig = types.void(c_ptr, mathdx_tensor_type(a), mathdx_tensor_type(b), c_ptr, mathdx_tensor_type(c))
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(_, alpha, a, b, beta, c, _arg6=None, _arg7=None, _arg8=None):
        alpha_ptr = get_value_ptr(c_value_type(alpha))
        beta_ptr = get_value_ptr(c_value_type(beta))
        blas_device_func(alpha_ptr, get_mathdx_tensor(a), get_mathdx_tensor(b), beta_ptr, get_mathdx_tensor(c))

    return impl


# ==============================================
# Matmul accumulator getters
# ==============================================


def _ol_blas_accumulator_generic(blas_numba: BlasType, suggested: bool):
    if not isinstance(blas_numba, BlasType):
        return None

    MM = blas_numba.host_descriptor
    if MM.with_pipeline:
        raise TypingError(
            "Matmul with pipeline must source its accumulator from the tile pipeline: "
            "use tile_pipeline.get_accumulator() instead"
        )
    acc_layout = MM._suggest_accumulator_c() if suggested else MM._get_accumulator_c()
    cosize = acc_layout.cosize
    alignment = max(acc_layout.alignment, 8)
    np_dtype = acc_layout.dtype

    # The layout getter has to stay a literal attribute access in jitted code, so only the
    # bodies differ.
    if suggested:

        def impl(blas_numba):
            buff = cuda.local.array(cosize, dtype=np_dtype, alignment=alignment)
            tensor = make_tensor(buff, blas_numba._suggest_accumulator_c())
            clear(tensor)

            acc = _make_accumulator(tensor)
            acc._init()

            return acc
    else:

        def impl(blas_numba):
            buff = cuda.local.array(cosize, dtype=np_dtype, alignment=alignment)
            tensor = make_tensor(buff, blas_numba._get_accumulator_c())
            clear(tensor)

            acc = _make_accumulator(tensor)
            acc._init()

            return acc

    return impl


@overload_method(BlasType, "suggest_accumulator", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_suggest_accumulator(blas_numba: BlasType):
    return _ol_blas_accumulator_generic(blas_numba, suggested=True)


@overload_method(BlasType, "get_accumulator", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_get_accumulator(blas_numba: BlasType):
    return _ol_blas_accumulator_generic(blas_numba, suggested=False)


# ==============================================
# Matmul layout type
# ==============================================


class BlasLayoutType(LayoutType):
    """
    Type class associated with cuBLASDx matmul opaque tensor layouts.
    """

    def __init__(self, layout: _BlasMatmulLayout) -> None:
        assert isinstance(layout, _BlasMatmulLayout)
        super().__init__(layout)
        # Using handle descriptor in the type name to avoid symbol copy caching
        # by numba.
        MM_type = BlasType(layout.MM)
        self.name = f"BlasLayout(uid={layout.uid},layout={layout.layout},dtype={layout.dtype},MM={MM_type})"

    @property
    def layout(self) -> _BlasMatmulLayout:
        assert isinstance(self._layout, _BlasMatmulLayout)
        return self._layout

    @property
    def supports_element_access(self) -> bool:
        return self.layout.memory_space == "r"

    def make_layout_like(self, dtype: numpy.number) -> "BlasLayoutType":
        src_layout = self.layout
        dst_layout = _BlasMatmulLikeLayout(
            src_layout.MM,
            src_layout.layout,
            dtype,
            leading_dimension=src_layout._default_ld,
        )

        return BlasLayoutType(dst_layout)


register_model(BlasLayoutType)(LayoutModel)


@typeof_impl.register(_BlasMatmulLayout)
def typeof_blas_mm_layout(layout: _BlasMatmulLayout, c) -> BlasLayoutType:
    # We are clearing ld from the layout because it is a runtime value.
    return BlasLayoutType(_BlasMatmulLayout(layout.MM, layout.layout))


@typeof_impl.register(_BlasMatmulLikeLayout)
def typeof_blas_mm_like_layout(layout: _BlasMatmulLikeLayout, c) -> BlasLayoutType:
    # We are clearing ld from the layout because it is a runtime value.
    return BlasLayoutType(_BlasMatmulLikeLayout(layout.MM, layout.layout, layout.dtype))


for _attribute in ("size", "cosize", "alignment"):
    overload_type_attribute(BlasLayoutType, "layout", _attribute)


# ==============================================
# Tensor ops
# ==============================================


@type_callable(make_tensor)
def _type_make_tensor(context):
    def typer(array, layout):
        if not isinstance(array, types.Array) or not isinstance(layout, BlasLayoutType):
            return None

        if array.dtype == layout.dtype:
            return OpaqueTensorType(layout)

        return OpaqueTensorType(layout.make_layout_like(_value_dtype(array.dtype)))

    return typer


@lowering_registry.lower(make_tensor, types.Array, LayoutType)
def _lower_make_tensor(lower_ctx, target, args, kwargs) -> None:
    tensor_ty = lower_ctx.get_numba_type(target.name)
    desc = build_opaque_tensor(lower_ctx, tensor_ty, lower_ctx.load_var(args[0]), lower_ctx.load_var(args[1]))
    lower_ctx.store_var(target, desc)


@intrinsic
def _make_fragment(typingctx, buffer, tensor, dtype):
    if (
        not isinstance(buffer, types.Array)
        or not isinstance(tensor, OpaqueTensorType)
        or not isinstance(dtype, types.NumberClass)
    ):
        return None

    def codegen(lower_ctx, target, args, kwargs) -> None:
        tensor_ty = lower_ctx.get_numba_type(target.name)
        desc = build_opaque_tensor(lower_ctx, tensor_ty, lower_ctx.load_var(args[0]))
        lower_ctx.store_var(target, desc)

    frag_ty = OpaqueTensorType(tensor.layout.make_layout_like(_value_dtype(dtype.dtype)))
    return signature(frag_ty, buffer, tensor, dtype), codegen


@overload(make_fragment_like, strict=False, inline="always", typing_registry=typing_registry)
def ol_make_fragment_like(tensor, dtype):
    if not isinstance(tensor, OpaqueTensorType):
        return None

    layout = tensor.layout
    if not isinstance(layout, BlasLayoutType) or layout.layout.memory_space != "r" or not isinstance(dtype, types.NumberClass):
        return None

    dst_layout = layout.make_layout_like(_value_dtype(dtype.dtype)).layout
    cosize = dst_layout.cosize
    alignment = max(dst_layout.alignment, 8)

    def impl(tensor, dtype):
        buff = cuda.local.array(cosize, dtype=dtype, alignment=alignment)
        return _make_fragment(buff, tensor, dtype)

    return impl


_VALID_ALIGNMENTS = (1, 2, 4, 8, 16)


def _ol_blas_copy_generic(src, dst, alignment_ty, func: str):
    if not isinstance(src, OpaqueTensorType) or not isinstance(dst, OpaqueTensorType):
        return None

    src_layout, dst_layout = src.layout, dst.layout
    if not isinstance(src_layout, BlasLayoutType) or not isinstance(dst_layout, BlasLayoutType):
        return None

    alignment = None
    if alignment_ty not in (None, types.Omitted(None)):
        if not isinstance(alignment_ty, types.IntegerLiteral):
            return lambda src, dst, alignment: literally(alignment)

        alignment = alignment_ty.literal_value
        if alignment not in _VALID_ALIGNMENTS:
            raise TypingError(f"Alignment must be one of {_VALID_ALIGNMENTS}, got {alignment}")

    is_rmem = "r" in (src_layout.layout.memory_space, dst_layout.layout.memory_space)
    if func == "copy_fragment" and not is_rmem:
        raise TypingError("copy_fragment is only supported for rmem tensors. Please use copy instead.")

    if func == "copy" and is_rmem:
        raise TypingError("copy is not supported for rmem tensors. Please use copy_fragment instead.")

    if alignment is not None:
        itemsize = src.dtype.bitwidth // 8
        if alignment < itemsize:
            raise TypingError(f"Alignment must be at least the data type size {itemsize}, got {alignment}")

    code, symbol = compile_blas_copy(
        src_tensor=src_layout.layout,
        dst_tensor=dst_layout.layout,
        code_type=get_default_code_type(),
        alignment=alignment,
    )

    sig = types.void(mathdx_tensor_type(src), mathdx_tensor_type(dst))
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(src, dst, alignment=None):
        blas_device_func(get_mathdx_tensor(src), get_mathdx_tensor(dst))

    return impl


@overload(copy, strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_copy(src, dst, alignment=None):
    return _ol_blas_copy_generic(src, dst, alignment, "copy")


@overload(copy_fragment, strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_copy_fragment(src, dst, alignment=None):
    return _ol_blas_copy_generic(src, dst, alignment, "copy_fragment")


@overload(clear, strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_clear(arr):
    if not isinstance(arr, OpaqueTensorType) or not isinstance(arr.layout, BlasLayoutType):
        return None

    code, symbol = compile_blas_clear(tensor=arr.layout.layout, code_type=get_default_code_type())
    sig = types.void(mathdx_tensor_type(arr))
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(arr):
        blas_device_func(get_mathdx_tensor(arr))

    return impl


@overload(copy_wait, strict=False, inline="always", typing_registry=typing_registry)
def ol_copy_wait():
    symbol, code = generate_copy_wait_lto(get_default_code_type().cc)
    sig = types.void()
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code), abi="c")

    def impl():
        blas_device_func()

    return impl


@overload(axpby, strict=False, inline="always", typing_registry=typing_registry)
def ol_axpby(a, x, b, y):
    if not all(isinstance(v, types.Number) for v in (a, b)) or not all(isinstance(v, OpaqueTensorType) for v in (x, y)):
        return None

    if any(v.layout.layout.memory_space != "r" for v in (x, y)):
        raise TypingError("axpby is only supported for rmem tensors")

    code, symbol = compile_blas_axpby(
        x_tensor=x.layout.layout,
        y_tensor=y.layout.layout,
        code_type=get_default_code_type(),
    )

    sig = types.void(types.CPointer(x.dtype), mathdx_tensor_type(x), types.CPointer(y.dtype), mathdx_tensor_type(y))
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    x_value_type = x.layout.layout.dtype
    y_value_type = y.layout.layout.dtype

    def impl(a, x, b, y):
        a_ptr = get_value_ptr(x_value_type(a))
        b_ptr = get_value_ptr(y_value_type(b))
        blas_device_func(a_ptr, get_mathdx_tensor(x), b_ptr, get_mathdx_tensor(y))

    return impl


# ==============================================
# BlasAccumulatorType implementation
# ==============================================


class BlasAccumulatorType(OpaqueTensorType):
    """
    Type class for Blas accumulator.
    """

    def __init__(self, MM: Matmul, suggested: bool) -> None:
        assert isinstance(MM, Matmul)
        self._MM = MM
        self._suggested = suggested

        acc_layout = MM._suggest_accumulator_c() if suggested else MM._get_accumulator_c()
        assert isinstance(acc_layout, _BlasMatmulLayout)

        super().__init__(BlasLayoutType(acc_layout))
        self.name = f"BlasAccumulator(MM={BlasType(MM)},suggested={suggested})"

    @property
    def MM(self) -> Matmul:
        return self._MM

    @property
    def suggested(self) -> bool:
        return self._suggested

    @property
    def fragment_layout(self) -> BlasLayoutType:
        layout = self._MM.suggest_layout_rmem_c() if self._suggested else self._MM.get_layout_rmem_c()
        assert isinstance(layout, _BlasMatmulLayout)
        return BlasLayoutType(layout)


register_model(BlasAccumulatorType)(OpaqueTensorModel)


@intrinsic
def _make_accumulator(typingctx, tensor):
    if not isinstance(tensor, OpaqueTensorType):
        return None

    def codegen(lower_ctx, target, args, kwargs) -> None:
        lower_ctx.store_var(target, lower_ctx.load_var(args[0]))

    layout = tensor.layout.layout
    return signature(BlasAccumulatorType(layout.MM, suggested=layout.suggested), tensor), codegen


@overload_method(BlasAccumulatorType, "_init", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_accumulator_init(accumulator: BlasAccumulatorType):
    if not isinstance(accumulator, BlasAccumulatorType):
        return None

    layout = accumulator.layout
    code, symbol = compile_blas_accumulator_init(layout.layout, code_type=get_default_code_type())
    sig = types.void(mathdx_tensor_type(accumulator))
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(accumulator):
        blas_device_func(get_mathdx_tensor(accumulator))

    return impl


@intrinsic
def _make_accumulator_fragment(typingctx, buffer, accumulator, dtype):
    if (
        not isinstance(buffer, types.Array)
        or not isinstance(accumulator, BlasAccumulatorType)
        or not isinstance(dtype, types.NumberClass)
    ):
        return None

    def codegen(lower_ctx, target, args, kwargs) -> None:
        frag_ty = lower_ctx.get_numba_type(target.name)
        desc = build_opaque_tensor(lower_ctx, frag_ty, lower_ctx.load_var(args[0]))
        lower_ctx.store_var(target, desc)

    frag_ty = OpaqueTensorType(accumulator.fragment_layout.make_layout_like(_value_dtype(dtype.dtype)))
    return signature(frag_ty, buffer, accumulator, dtype), codegen


@overload_method(BlasAccumulatorType, "make_empty_fragment", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_make_empty_fragment(accumulator: BlasAccumulatorType):
    if not isinstance(accumulator, BlasAccumulatorType):
        return None

    np_dtype = accumulator.fragment_layout.layout.dtype
    layout = accumulator.fragment_layout.make_layout_like(np_dtype).layout
    assert isinstance(layout, _BlasMatmulLayout)

    cosize = layout.cosize
    alignment = max(8, layout.alignment, accumulator.MM.alignment.c)

    def impl(accumulator):
        buff = cuda.local.array(cosize, dtype=np_dtype, alignment=alignment)
        return _make_accumulator_fragment(buff, accumulator, np_dtype)

    return impl


@overload_method(BlasAccumulatorType, "get_results", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_get_results(accumulator: BlasAccumulatorType):
    if not isinstance(accumulator, BlasAccumulatorType):
        return None

    def impl(accumulator):
        frag = accumulator.make_empty_fragment()
        copy_fragment(accumulator, frag)

        return frag

    return impl


@overload_method(BlasAccumulatorType, "is_thread_active", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_is_thread_active(accumulator: BlasAccumulatorType):
    if not isinstance(accumulator, BlasAccumulatorType):
        return None

    is_thread_active = _declare_accumulator_partitioner_function(
        accumulator, compile_blas_is_thread_active, types.CPointer(types.int32)
    )

    if not _PARTITIONER_TAKES_ACCUMULATOR:

        def impl(accumulator):
            active = cuda.local.array(shape=(1,), dtype=numpy.int32)

            is_thread_active(get_array_pointer(active))
            return active[0] != 0

    else:

        def impl(accumulator):
            active = cuda.local.array(shape=(1,), dtype=numpy.int32)

            is_thread_active(get_mathdx_tensor(accumulator), get_array_pointer(active))
            return active[0] != 0

    return impl


@overload_method(BlasAccumulatorType, "partition_and_copy", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_partition_and_copy(accumulator: BlasAccumulatorType, src, dst):
    if (
        not isinstance(accumulator, BlasAccumulatorType)
        or not isinstance(src, OpaqueTensorType)
        or not isinstance(dst, OpaqueTensorType)
    ):
        return None

    src_layout = src.layout.layout
    dst_layout = dst.layout.layout
    assert isinstance(src_layout, _BlasMatmulLayout) and isinstance(dst_layout, _BlasMatmulLayout)

    src_mem = src_layout.memory_space
    dst_mem = dst_layout.memory_space
    assert (src_mem == "r" and dst_mem == "g") or (src_mem == "g" and dst_mem == "r")

    if isinstance(accumulator, PipelinedAccumulatorType):
        return ol_pipelined_accumulator_partition_and_copy(accumulator, src, dst)

    alignment = max(accumulator.MM.alignment.c, src_layout.alignment, dst_layout.alignment)

    def impl(accumulator, src, dst):
        if accumulator.is_thread_active():
            copy_fragment(src, dst, alignment=alignment)

    return impl


@overload_method(BlasAccumulatorType, "make_partition_and_copy", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_make_partition_and_copy(accumulator: BlasAccumulatorType, tensor):
    if not isinstance(accumulator, BlasAccumulatorType) or not isinstance(tensor, OpaqueTensorType):
        return None

    src_layout = tensor.layout.layout
    assert isinstance(src_layout, _BlasMatmulLayout)

    np_dtype = src_layout.dtype
    frag_layout = accumulator.fragment_layout.make_layout_like(np_dtype).layout
    assert isinstance(frag_layout, _BlasMatmulLayout)

    cosize = frag_layout.cosize
    alignment = max(8, frag_layout.alignment, accumulator.MM.alignment.c)

    def impl(accumulator, tensor):
        buff = cuda.local.array(cosize, dtype=np_dtype, alignment=alignment)
        frag = _make_accumulator_fragment(buff, accumulator, np_dtype)

        accumulator.partition_and_copy(tensor, frag)
        return frag

    return impl


@overload_method(BlasAccumulatorType, "is_predicated", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_is_predicated(accumulator: BlasAccumulatorType):
    if not isinstance(accumulator, BlasAccumulatorType):
        return None

    is_predicated = _declare_accumulator_partitioner_function(
        accumulator, compile_blas_is_predicated, types.CPointer(types.int32)
    )

    if not _PARTITIONER_TAKES_ACCUMULATOR:

        def impl(accumulator):
            active = cuda.local.array(shape=(1,), dtype=numpy.int32)

            is_predicated(get_array_pointer(active))
            return active[0] != 0

    else:

        def impl(accumulator):
            active = cuda.local.array(shape=(1,), dtype=numpy.int32)

            is_predicated(get_mathdx_tensor(accumulator), get_array_pointer(active))
            return active[0] != 0

    return impl


@overload_method(BlasAccumulatorType, "is_index_in_bounds", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_is_index_in_bounds(accumulator: BlasAccumulatorType, index):
    if not isinstance(accumulator, BlasAccumulatorType) or not isinstance(index, types.Integer):
        return None

    is_index_in_bounds = _declare_accumulator_partitioner_function(
        accumulator, compile_blas_is_index_in_bounds, *([types.CPointer(types.int32)] * 2)
    )

    if not _PARTITIONER_TAKES_ACCUMULATOR:

        def impl(accumulator, index):
            active = cuda.local.array(shape=(1,), dtype=numpy.int32)

            index_ptr = get_value_ptr(numpy.int32(index))
            active_ptr = get_array_pointer(active)

            is_index_in_bounds(index_ptr, active_ptr)
            return active[0] != 0

    else:

        def impl(accumulator, index):
            active = cuda.local.array(shape=(1,), dtype=numpy.int32)

            index_ptr = get_value_ptr(numpy.int32(index))
            active_ptr = get_array_pointer(active)

            is_index_in_bounds(get_mathdx_tensor(accumulator), index_ptr, active_ptr)
            return active[0] != 0

    return impl


@overload_method(BlasAccumulatorType, "map_fragment_index", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_map_fragment_index(accumulator: BlasAccumulatorType, index):
    if not isinstance(accumulator, BlasAccumulatorType) or not isinstance(index, types.Integer):
        return None

    map_idx2crd = _declare_accumulator_partitioner_function(
        accumulator, compile_blas_map_idx2crd_partitioner, *([types.CPointer(types.int32)] * 3)
    )

    if not _PARTITIONER_TAKES_ACCUMULATOR:

        def impl(accumulator, index):
            i = cuda.local.array(shape=(1,), dtype=numpy.int32)
            j = cuda.local.array(shape=(1,), dtype=numpy.int32)

            index_ptr = get_value_ptr(numpy.int32(index))
            i_ptr = get_array_pointer(i)
            j_ptr = get_array_pointer(j)

            map_idx2crd(index_ptr, i_ptr, j_ptr)
            return (i[0], j[0])

    else:

        def impl(accumulator, index):
            i = cuda.local.array(shape=(1,), dtype=numpy.int32)
            j = cuda.local.array(shape=(1,), dtype=numpy.int32)

            index_ptr = get_value_ptr(numpy.int32(index))
            i_ptr = get_array_pointer(i)
            j_ptr = get_array_pointer(j)

            map_idx2crd(get_mathdx_tensor(accumulator), index_ptr, i_ptr, j_ptr)
            return (i[0], j[0])

    return impl


@overload_method(BlasAccumulatorType, "clear", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_accumulator_clear(accumulator: BlasAccumulatorType):
    if not isinstance(accumulator, BlasAccumulatorType):
        return None

    def impl(accumulator):
        clear(accumulator)

    return impl


@overload_method(BlasAccumulatorType, "partition_like_C", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_partition_like_C(accumulator: BlasAccumulatorType, tensor):
    if not isinstance(accumulator, BlasAccumulatorType):
        return None

    raise NotImplementedError("Blas partition_like_C is not yet implemented, please use map_fragment_index instead")


# ==============================================
# DevicePipeline implementation
# ==============================================


class PipelineModel(StructModel):
    def __init__(self, dmm, fe_type) -> None:
        super().__init__(dmm, fe_type, [("ptr", types.voidptr)])


class MathdxPipelineType(types.Type):
    def __init__(self) -> None:
        super().__init__("MathdxPipeline()")


@register_model(MathdxPipelineType)
class MathdxPipelineModel(StructModel):
    def __init__(self, dmm, fe_type: MathdxPipelineType) -> None:
        super().__init__(dmm, fe_type, [("ptr", types.voidptr)])

    def get_value_type(self):
        if self._value_type is None:
            body = [m.get_value_type() for m in self._models]
            self._value_type = identified_struct("struct.libmathdx_pipeline", body)
        return self._value_type

    def get_data_type(self):
        if self._data_type is None:
            self._data_type = self.get_value_type()
        return self._data_type


class DevicePipelineType(types.Type):
    """
    Type class associated with the `cublasdx.DevicePipeline`.
    """

    def __init__(self, pipeline: DevicePipeline) -> None:
        assert isinstance(pipeline, DevicePipeline)
        self._pipeline = pipeline
        mm_type = BlasType(pipeline.mm)

        attributes = [
            f"a_layout=(dtype={pipeline._a_view.dtype},shape={pipeline._a_view.shape},strides={pipeline.a_strides})",
            f"b_layout=(dtype={pipeline._b_view.dtype},shape={pipeline._b_view.shape},strides={pipeline.b_strides})",
            f"pipeline_depth={pipeline.pipeline_depth}",
            f"mm={mm_type}",
        ]
        attributes.sort()

        super().__init__("DevicePipeline(" + ",".join(attributes) + ")")

    @property
    def pipeline(self) -> DevicePipeline:
        return self._pipeline


register_model(DevicePipelineType)(PipelineModel)


@typeof_impl.register(DevicePipeline)
def typeof_device_pipeline(val: DevicePipeline, c) -> DevicePipelineType:
    return DevicePipelineType(val)


for _attribute in _DEVICE_PIPELINE_DEFINITION_ARGS + _DEVICE_PIPELINE_COMPILED_ARGS:
    overload_type_attribute(DevicePipelineType, "pipeline", _attribute)


def _are_tile_indices(idx, idy) -> bool:
    if isinstance(idx, types.Integer):
        return isinstance(idy, types.Integer)
    if not isinstance(idx, types.UniTuple) or not isinstance(idy, types.UniTuple):
        return False
    return idx.count == idy.count == 2


@overload_method(DevicePipelineType, "get_tile", strict=False, inline="always", typing_registry=typing_registry)
def ol_device_pipeline_get_tile(device_pipeline: DevicePipelineType, smem, idx, idy):
    if (
        not isinstance(device_pipeline, DevicePipelineType)
        or not isinstance(smem, types.Array)
        or not _are_tile_indices(idx, idy)
    ):
        return None

    tile = TilePipeline(device_pipeline.pipeline)
    storage_bytes = tile.storage_bytes
    storage_alignment = tile.storage_alignment

    def impl(device_pipeline, smem, idx, idy):
        buffer = cuda.local.array(storage_bytes, dtype=numpy.byte, alignment=storage_alignment)
        tile_pipeline = _make_tile_pipeline(device_pipeline, buffer)

        tile_pipeline._init(device_pipeline, smem, idx, idy)
        return tile_pipeline

    return impl


@overload_method(DevicePipelineType, "reset_tile", strict=False, inline="always", typing_registry=typing_registry)
def ol_device_pipeline_reset_tile(device_pipeline: DevicePipelineType, tile_pipeline, idx, idy):
    if (
        not isinstance(device_pipeline, DevicePipelineType)
        or not isinstance(tile_pipeline, TilePipelineType)
        or not _are_tile_indices(idx, idy)
    ):
        return None

    assert tile_pipeline.pipeline.device_pipeline == device_pipeline.pipeline

    code, symbol = compile_blas_device_pipeline_reset_tile(
        device_pipeline.pipeline, tile_pipeline.pipeline, code_type=get_default_code_type()
    )
    sig = types.void(MathdxPipelineType(), MathdxPipelineType(), types.CPointer(types.int32), types.CPointer(types.int32))
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    if isinstance(idx, types.Integer):

        def impl(device_pipeline, tile_pipeline, idx, idy):
            idx_ptr = get_value_ptr(numpy.int32(idx))
            idy_ptr = get_value_ptr(numpy.int32(idy))

            blas_device_func(get_mathdx_pipeline(device_pipeline), get_mathdx_pipeline(tile_pipeline), idx_ptr, idy_ptr)
    else:

        def impl(device_pipeline, tile_pipeline, idx, idy):
            idx_arr = cuda.local.array(shape=(2,), dtype=numpy.int32)
            idx_arr[0], idx_arr[1] = idx
            idy_arr = cuda.local.array(shape=(2,), dtype=numpy.int32)
            idy_arr[0], idy_arr[1] = idy

            idx_ptr = get_array_pointer(idx_arr)
            idy_ptr = get_array_pointer(idy_arr)

            blas_device_func(get_mathdx_pipeline(device_pipeline), get_mathdx_pipeline(tile_pipeline), idx_ptr, idy_ptr)

    return impl


# ==============================================
# TilePipeline implementation
# ==============================================


class TilePipelineType(types.Type):
    """
    Type class associated with the `cublasdx.TilePipeline`.
    """

    def __init__(self, pipeline: TilePipeline) -> None:
        assert isinstance(pipeline, TilePipeline)
        self._pipeline = pipeline
        device_pipeline_type = DevicePipelineType(pipeline.device_pipeline)
        super().__init__(f"TilePipeline(device_pipeline={device_pipeline_type})")

    @property
    def pipeline(self) -> TilePipeline:
        return self._pipeline


register_model(TilePipelineType)(PipelineModel)


@typeof_impl.register(TilePipeline)
def typeof_tile_pipeline(val: TilePipeline, c) -> TilePipelineType:
    return TilePipelineType(val)


for _attribute in _TILE_PIPELINE_DEFINITION_ARGS + _TILE_PIPELINE_COMPILED_ARGS:
    overload_type_attribute(TilePipelineType, "pipeline", _attribute)


@intrinsic
def get_mathdx_pipeline(typingctx, value):
    if not isinstance(value, (DevicePipelineType, TilePipelineType)):
        return None

    def codegen(lower_ctx, target, args, kwargs) -> None:
        mathdx_ty = lower_ctx.get_numba_type(target.name)
        ptr = llvm.extractvalue(llvm.PointerType.get(), lower_ctx.load_var(args[0]), [0])
        desc = insert_member(llvm.UndefOp(lower_ctx.get_mlir_type(mathdx_ty)).result, ptr, 0)
        lower_ctx.store_var(target, desc)

    return signature(MathdxPipelineType(), value), codegen


@intrinsic
def _make_tile_pipeline(typingctx, device_pipeline, buffer):
    if not isinstance(device_pipeline, DevicePipelineType) or not isinstance(buffer, types.Array):
        return None

    def codegen(lower_ctx, target, args, kwargs) -> None:
        tile_ty = lower_ctx.get_numba_type(target.name)
        buffer_val = lower_ctx.load_var(args[1])
        desc = llvm.UndefOp(lower_ctx.get_mlir_type(tile_ty)).result
        desc = insert_member(desc, _array_generic_data_ptr(buffer_val), 0)
        lower_ctx.store_var(target, desc)

    return signature(TilePipelineType(TilePipeline(device_pipeline.pipeline)), device_pipeline, buffer), codegen


@overload_method(TilePipelineType, "_init", strict=False, inline="always", typing_registry=typing_registry)
def ol_tile_pipeline_init(tile_pipeline: TilePipelineType, device_pipeline, smem, idx, idy):
    if (
        not isinstance(tile_pipeline, TilePipelineType)
        or not isinstance(device_pipeline, DevicePipelineType)
        or not isinstance(smem, types.Array)
        or not _are_tile_indices(idx, idy)
    ):
        return None

    assert tile_pipeline.pipeline.device_pipeline == device_pipeline.pipeline

    code, symbol = compile_blas_tile_pipeline_init(tile_pipeline.pipeline, code_type=get_default_code_type())
    sig = types.void(
        MathdxPipelineType(),
        MathdxPipelineType(),
        types.CPointer(smem.dtype),
        types.CPointer(types.int32),
        types.CPointer(types.int32),
    )
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    if isinstance(idx, types.Integer):

        def impl(tile_pipeline, device_pipeline, smem, idx, idy):
            smem_ptr = get_array_pointer(smem)
            idx_ptr = get_value_ptr(numpy.int32(idx))
            idy_ptr = get_value_ptr(numpy.int32(idy))

            blas_device_func(
                get_mathdx_pipeline(device_pipeline), get_mathdx_pipeline(tile_pipeline), smem_ptr, idx_ptr, idy_ptr
            )
    else:

        def impl(tile_pipeline, device_pipeline, smem, idx, idy):
            idx_arr = cuda.local.array(shape=(2,), dtype=numpy.int32)
            idx_arr[0], idx_arr[1] = idx
            idy_arr = cuda.local.array(shape=(2,), dtype=numpy.int32)
            idy_arr[0], idy_arr[1] = idy

            smem_ptr = get_array_pointer(smem)
            idx_ptr = get_array_pointer(idx_arr)
            idy_ptr = get_array_pointer(idy_arr)

            blas_device_func(
                get_mathdx_pipeline(device_pipeline), get_mathdx_pipeline(tile_pipeline), smem_ptr, idx_ptr, idy_ptr
            )

    return impl


@overload_method(TilePipelineType, "execute", strict=False, inline="always", typing_registry=typing_registry)
def ol_tile_pipeline_execute(tile_pipeline: TilePipelineType, accumulator):
    if not isinstance(tile_pipeline, TilePipelineType) or not isinstance(accumulator, BlasAccumulatorType):
        return None

    acc_layout = accumulator.layout.layout
    assert isinstance(acc_layout, _BlasMatmulLayout) and acc_layout.accumulator

    code, symbol = compile_blas_tile_pipeline_execute(tile_pipeline.pipeline, acc_layout, code_type=get_default_code_type())
    sig = types.void(MathdxPipelineType(), mathdx_tensor_type(accumulator))
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(tile_pipeline, accumulator):
        blas_device_func(get_mathdx_pipeline(tile_pipeline), get_mathdx_tensor(accumulator))

    return impl


@overload_method(TilePipelineType, "_del", strict=False, inline="always", typing_registry=typing_registry)
def ol_tile_pipeline_del(tile_pipeline: TilePipelineType):
    if not isinstance(tile_pipeline, TilePipelineType):
        return None

    code, symbol = compile_blas_tile_pipeline_destroy(tile_pipeline.pipeline, code_type=get_default_code_type())
    sig = types.void(MathdxPipelineType())
    blas_device_func = declare_device(symbol, sig, link=LTOIR(code.data), abi="c")

    def impl(tile_pipeline):
        blas_device_func(get_mathdx_pipeline(tile_pipeline))

    return impl


@overload_method(TilePipelineType, "get_accumulator", strict=False, inline="always", typing_registry=typing_registry)
def ol_tile_pipeline_get_accumulator(tile_pipeline: TilePipelineType):
    if not isinstance(tile_pipeline, TilePipelineType):
        return

    acc_layout = PipelinedAccumulatorType(tile_pipeline).layout.layout
    assert isinstance(acc_layout, _BlasMatmulLayout)

    code, symbol = compile_blas_tile_pipeline_accumulator_init(
        tile_pipeline.pipeline, acc_layout, code_type=get_default_code_type()
    )
    lto = LTOIR(code.data)

    sig = signature(
        types.void,
        MathdxPipelineType(),
        MathdxOpaqueTensorType(acc_layout.dynamic_strides_size, acc_layout.dynamic_shape_size),
    )
    cublasdx_init_accumulator = declare_device(symbol, sig, link=lto, abi="c")

    alignment = max(acc_layout.alignment, 8)
    c_value_type = acc_layout.dtype

    def impl(tile_pipeline):
        buff = cuda.local.array(acc_layout.cosize, dtype=c_value_type, alignment=alignment)
        acc = _make_pipelined_accumulator(make_tensor(buff, acc_layout), tile_pipeline)
        cublasdx_init_accumulator(get_mathdx_pipeline(tile_pipeline), get_mathdx_tensor(acc))
        return acc

    return impl


@overload_method(BlasAccumulatorType, "finish_accumulation", strict=False, inline="always", typing_registry=typing_registry)
def ol_blas_accumulator_finish_accumulation(accumulator: BlasAccumulatorType):
    if not isinstance(accumulator, BlasAccumulatorType):
        return

    layout = accumulator.layout.layout
    code, symbol = compile_blas_accumulator_finish_accumulation(layout, code_type=get_default_code_type())
    lto = LTOIR(code.data)

    sig = signature(types.void, MathdxOpaqueTensorType(layout.dynamic_strides_size, layout.dynamic_shape_size))
    cublasdx_finish_accumulation = declare_device(symbol, sig, link=lto, abi="c")

    def impl(accumulator):
        cublasdx_finish_accumulation(get_mathdx_tensor(accumulator))

    return impl


# ==============================================
# Pipelined accumulator
# ==============================================


class PipelinedAccumulatorType(BlasAccumulatorType):
    """
    Type class for the accumulator returned by ``TilePipeline.get_accumulator()``.

    Pipelined Matmul cannot build a partitioner from the BLAS descriptor, so the
    accumulator keeps a handle to its tile pipeline, which partitions the
    rmem <-> gmem/smem fragment copies.
    """

    def __init__(self, tile_pipeline: "TilePipelineType") -> None:
        assert isinstance(tile_pipeline, TilePipelineType)
        super().__init__(tile_pipeline.pipeline.device_pipeline.mm, suggested=True)
        self._tile_pipeline = tile_pipeline
        self.name = f"PipelinedAccumulator(tile_pipeline={tile_pipeline})"

    @property
    def tile_pipeline(self) -> "TilePipelineType":
        return self._tile_pipeline


@register_model(PipelinedAccumulatorType)
class PipelinedAccumulatorModel(OpaqueTensorModel):
    def __init__(self, dmm, fe_type: PipelinedAccumulatorType) -> None:
        super().__init__(dmm, fe_type)
        members = list(zip(self._fields, self._members, strict=True)) + [("tile_pipeline", types.voidptr)]
        StructModel.__init__(self, dmm, fe_type, members)


@intrinsic
def _make_pipelined_accumulator(typingctx, tensor, tile_pipeline):
    if not isinstance(tensor, OpaqueTensorType) or not isinstance(tile_pipeline, TilePipelineType):
        return None

    def codegen(lower_ctx, target, args, kwargs) -> None:
        acc_ty = lower_ctx.get_numba_type(target.name)
        tensor_val, tile_pipeline_val = lower_ctx.load_vars(args)

        desc = llvm.UndefOp(lower_ctx.get_mlir_type(acc_ty)).result
        desc, tile_pipeline_index = copy_tensor_members(lower_ctx.get_numba_type(args[0]), tensor_val, desc)
        pipeline_ptr = llvm.extractvalue(llvm.PointerType.get(), tile_pipeline_val, [0])
        lower_ctx.store_var(target, insert_member(desc, pipeline_ptr, tile_pipeline_index))

    return signature(PipelinedAccumulatorType(tile_pipeline), tensor, tile_pipeline), codegen


@intrinsic
def _get_accumulator_tile_pipeline(typingctx, accumulator):
    if not isinstance(accumulator, PipelinedAccumulatorType):
        return None

    def codegen(lower_ctx, target, args, kwargs) -> None:
        tile_pipeline_ty = lower_ctx.get_numba_type(target.name)
        layout = lower_ctx.get_numba_type(args[0]).layout.layout

        # tile_pipeline follows ptr, [strides], [shape] in the pipelined accumulator struct.
        tile_pipeline_index = 1 + int(layout.dynamic_strides_size > 0) + int(layout.dynamic_shape_size > 0)
        pipeline_ptr = llvm.extractvalue(llvm.PointerType.get(), lower_ctx.load_var(args[0]), [tile_pipeline_index])
        desc = insert_member(llvm.UndefOp(lower_ctx.get_mlir_type(tile_pipeline_ty)).result, pipeline_ptr, 0)
        lower_ctx.store_var(target, desc)

    return signature(accumulator.tile_pipeline, accumulator), codegen


def ol_pipelined_accumulator_partition_and_copy(
    accumulator: PipelinedAccumulatorType,
    src: OpaqueTensorType,
    dst: OpaqueTensorType,
):
    src_layout, dst_layout = src.layout.layout, dst.layout.layout
    code, symbol = compile_blas_tile_pipeline_copy(
        accumulator.tile_pipeline.pipeline, src_layout, dst_layout, code_type=get_default_code_type()
    )
    lto = LTOIR(code.data)

    sig = signature(
        types.void,
        MathdxPipelineType(),
        MathdxOpaqueTensorType(src_layout.dynamic_strides_size, src_layout.dynamic_shape_size),
        MathdxOpaqueTensorType(dst_layout.dynamic_strides_size, dst_layout.dynamic_shape_size),
    )
    cublasdx_copy = declare_device(symbol, sig, link=lto, abi="c")

    # cuBLASDx copy_fragment masks inactive threads itself.
    def impl(accumulator, src, dst):
        tile_pipeline = _get_accumulator_tile_pipeline(accumulator)
        cublasdx_copy(get_mathdx_pipeline(tile_pipeline), get_mathdx_tensor(src), get_mathdx_tensor(dst))

    return impl


# ==============================================
# Pipeline kernel argument extension
# ==============================================


class _PipelineExtension:
    def prepare_args(self, ty, val, **kwargs):
        if isinstance(val, DevicePipeline):
            assert isinstance(ty, DevicePipelineType)
            return ty, int(val._storage.handle)
        else:
            return ty, val


#: The ``numba-cuda-mlir`` extensions for kernels that take a
#: :class:`~nvmath.device.DevicePipeline` argument.
#:
#: :meta hide-value:
pipeline_extensions = [_PipelineExtension()]
