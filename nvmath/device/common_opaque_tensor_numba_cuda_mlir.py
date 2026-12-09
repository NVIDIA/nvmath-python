# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import operator
from functools import cached_property

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, llvm, memref
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir.extending import intrinsic, lowering_registry, type_callable, typing_registry
from numba_cuda_mlir.lowering_utilities import (
    GEP_DYNAMIC_INDEX,
    complex_to_llvm_struct,
    convert,
    get_llvm_struct_for_complex,
    get_type_width,
    is_complex_type,
    llvm_struct_to_complex,
)
from numba_cuda_mlir.lowering_utilities.type_conversions import to_numba_type
from numba_cuda_mlir.models import PrimitiveModel, StructModel, register_model
from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.typing.templates import AbstractTemplate, signature

from nvmath.device.common import OpaqueLayout, OpaqueTensor
from nvmath.device.common_numba_cuda_mlir import overload_type_attribute

# ==============================
# MLIR struct helpers
# ==============================


def insert_member(aggregate, value, index: int):
    return llvm.insertvalue(container=aggregate, value=value, position=ir.DenseI64ArrayAttr.get([index]))


def pack_i64_array(values: list):
    arr = llvm.UndefOp(llvm.ArrayType.get(T.i64(), len(values))).result
    for index, value in enumerate(values):
        arr = insert_member(arr, value, index)
    return arr


def identified_struct(name: str, body: list):
    # libmathdx device functions take named C structs (e.g. struct.libmathdx_tensor_1s_0s)
    # by value, so the type must carry the same name to match at LTO link time.
    # The body is set only on first use: later calls reuse the already-defined type.
    struct = llvm.StructType.get_identified(name)

    if struct.opaque:
        struct.set_body(body)

    return struct


# ==============================
# Dynamic dim array member
# ==============================


class _DynamicDimArray(types.Type):
    def __init__(self, size: int) -> None:
        self.size = size
        super().__init__(f"DynamicDimArray(size={size})")


@register_model(_DynamicDimArray)
class _DynamicDimArrayModel(PrimitiveModel):
    def __init__(self, dmm, fe_type: _DynamicDimArray) -> None:
        be_type = llvm.ArrayType.get(T.i64(), fe_type.size)
        super().__init__(dmm, fe_type, be_type)


# ==============================
# LayoutType
# ==============================


class LayoutType(types.Type):
    """
    Type class associated with opaque tensor layouts.
    """

    def __init__(
        self,
        layout: OpaqueLayout,
    ) -> None:
        self._layout = layout
        super().__init__(
            f"Layout(dynamic_shape_size={layout.dynamic_shape_size}, dynamic_strides_size={layout.dynamic_strides_size})"
        )

    @property
    def layout(self) -> OpaqueLayout:
        return self._layout

    @cached_property
    def dtype(self) -> types.Number:
        return to_numba_type(self._layout.dtype)

    @property
    def supports_element_access(self) -> bool:
        return True


@register_model(LayoutType)
class LayoutModel(StructModel):
    def __init__(self, dmm, fe_type: LayoutType) -> None:
        members: list[tuple[str, _DynamicDimArray]] = []
        layout = fe_type.layout

        strides_size = layout.dynamic_strides_size
        if strides_size > 0:
            members += [("strides", _DynamicDimArray(strides_size))]

        shape_size = layout.dynamic_shape_size
        if shape_size > 0:
            members += [("shape", _DynamicDimArray(shape_size))]

        super().__init__(dmm, fe_type, members)


for _attribute in ("uid", "alignment", "storage_bytes"):
    overload_type_attribute(LayoutType, "layout", _attribute)


# ==============================
# OpaqueTensorType
# ==============================


class OpaqueTensorType(types.Type):
    def __init__(self, layout: LayoutType) -> None:
        super().__init__(f"OpaqueTensor(layout={layout})")
        self._layout = layout

    @property
    def uid(self) -> int:
        return self._layout.layout.uid  # type: ignore[attr-defined]

    @property
    def layout(self) -> LayoutType:
        return self._layout

    @property
    def ndim(self) -> int:
        return 2

    @property
    def dtype(self) -> types.Number:
        return self._layout.dtype


@register_model(OpaqueTensorType)
class OpaqueTensorModel(StructModel):
    def __init__(self, dmm, fe_type: OpaqueTensorType) -> None:
        members: list[tuple[str, types.Type]] = [("ptr", types.voidptr)]
        layout = fe_type.layout.layout

        strides_size = layout.dynamic_strides_size
        if strides_size > 0:
            members += [("strides", _DynamicDimArray(strides_size))]

        shape_size = layout.dynamic_shape_size
        if shape_size > 0:
            members += [("shape", _DynamicDimArray(shape_size))]

        super().__init__(dmm, fe_type, members)


overload_type_attribute(OpaqueTensorType, "layout", "layout")


class MathdxOpaqueTensorType(types.Type):
    def __init__(self, dynamic_strides_size: int = 0, dynamic_shape_size: int = 0) -> None:
        self.dynamic_strides_size = dynamic_strides_size
        self.dynamic_shape_size = dynamic_shape_size
        super().__init__(f"MathdxOpaqueTensor({dynamic_strides_size}, {dynamic_shape_size})")


@register_model(MathdxOpaqueTensorType)
class MathdxOpaqueTensorModel(StructModel):
    def __init__(self, dmm, fe_type: MathdxOpaqueTensorType) -> None:
        members: list[tuple[str, types.Type]] = [("ptr", types.voidptr)]

        if fe_type.dynamic_strides_size > 0:
            members += [("strides", _DynamicDimArray(fe_type.dynamic_strides_size))]

        if fe_type.dynamic_shape_size > 0:
            members += [("shape", _DynamicDimArray(fe_type.dynamic_shape_size))]

        self._struct_name = f"struct.libmathdx_tensor_{fe_type.dynamic_strides_size}s_{fe_type.dynamic_shape_size}s"
        super().__init__(dmm, fe_type, members)

    def get_value_type(self):
        if self._value_type is None:
            self._value_type = identified_struct(self._struct_name, [m.get_value_type() for m in self._models])
        return self._value_type

    def get_data_type(self):
        if self._data_type is None:
            self._data_type = self.get_value_type()
        return self._data_type


def mathdx_tensor_type(tensor_ty: OpaqueTensorType) -> MathdxOpaqueTensorType:
    layout = tensor_ty.layout.layout
    return MathdxOpaqueTensorType(layout.dynamic_strides_size, layout.dynamic_shape_size)


def copy_tensor_members(tensor_ty: OpaqueTensorType, src, dst):
    """
    Copies ptr, [strides], [shape] from src into dst.
    Returns dst and the member count.
    """

    layout = tensor_ty.layout.layout
    member_types = [llvm.PointerType.get()]

    if layout.dynamic_strides_size > 0:
        member_types.append(llvm.ArrayType.get(T.i64(), layout.dynamic_strides_size))

    if layout.dynamic_shape_size > 0:
        member_types.append(llvm.ArrayType.get(T.i64(), layout.dynamic_shape_size))

    for index, member_ty in enumerate(member_types):
        dst = insert_member(dst, llvm.extractvalue(member_ty, src, [index]), index)

    return dst, len(member_types)


@intrinsic
def get_mathdx_tensor(typingctx, value):
    if not isinstance(value, OpaqueTensorType):
        return None

    def codegen(lower_ctx, target, args, kwargs) -> None:
        mathdx_ty = lower_ctx.get_numba_type(target.name)
        desc = llvm.UndefOp(lower_ctx.get_mlir_type(mathdx_ty)).result
        desc, _ = copy_tensor_members(lower_ctx.get_numba_type(args[0]), lower_ctx.load_var(args[0]), desc)
        lower_ctx.store_var(target, desc)

    return signature(mathdx_tensor_type(value), value), codegen


# ==============================
# OpaqueTensor construction
# ==============================


@type_callable(OpaqueTensor)
def type_callable_OpaqueTensor(context):
    def typer(buffer_ty: types.Type, layout_ty: types.Type) -> OpaqueTensorType | None:
        if not isinstance(buffer_ty, types.Array) or not isinstance(layout_ty, LayoutType):
            return None
        if buffer_ty.dtype != layout_ty.dtype:
            return None
        return OpaqueTensorType(layout_ty)

    return typer


def _array_generic_data_ptr(buffer_val):
    mr_type = ir.MemRefType(buffer_val.type)

    if mr_type.memory_space is not None:
        generic_mr_type = ir.MemRefType.get(
            shape=mr_type.shape,
            element_type=mr_type.element_type,
            layout=mr_type.layout,
        )
        buffer_val = memref.memory_space_cast(dest=generic_mr_type, source=buffer_val)
        mr_type = ir.MemRefType(buffer_val.type)

    ptr_index = memref.extract_aligned_pointer_as_index(buffer_val)
    offset = memref.extract_strided_metadata(buffer_val)[1]
    elem_bytes = get_type_width(mr_type.element_type) // 8
    byte_offset = arith.muli(offset, arith.constant(T.index(), elem_bytes))
    data_ptr_index = arith.addi(ptr_index, byte_offset)

    ptr_i64 = arith.index_cast(T.i64(), data_ptr_index)
    return llvm.inttoptr(llvm.PointerType.get(), ptr_i64)


def build_opaque_tensor(lower_ctx, tensor_ty: OpaqueTensorType, buffer_val, layout_val=None):
    olayout = tensor_ty.layout.layout
    desc = llvm.UndefOp(lower_ctx.get_mlir_type(tensor_ty)).result
    desc = insert_member(desc, _array_generic_data_ptr(buffer_val), 0)

    strides_size = olayout.dynamic_strides_size
    shape_size = olayout.dynamic_shape_size
    if strides_size == 0 and shape_size == 0:
        return desc

    assert layout_val is not None

    tensor_field = 1
    layout_field = 0

    if strides_size > 0:
        arr_ty = llvm.ArrayType.get(T.i64(), strides_size)
        arr = llvm.extractvalue(arr_ty, layout_val, [layout_field])
        desc = insert_member(desc, arr, tensor_field)

        tensor_field += 1
        layout_field += 1

    if shape_size > 0:
        arr_ty = llvm.ArrayType.get(T.i64(), shape_size)
        arr = llvm.extractvalue(arr_ty, layout_val, [layout_field])
        desc = insert_member(desc, arr, tensor_field)

    return desc


@lowering_registry.lower(OpaqueTensor, types.Array, LayoutType)
def impl_opaque_tensor(lower_ctx, target, args, kwargs) -> None:
    buffer_var, layout_var = args
    tensor_ty: OpaqueTensorType = lower_ctx.get_numba_type(target.name)

    desc = build_opaque_tensor(lower_ctx, tensor_ty, lower_ctx.load_var(buffer_var), lower_ctx.load_var(layout_var))
    lower_ctx.store_var(target, desc)


def build_layout_desc(lower_ctx, layout_ty: LayoutType, dim_values: list):
    olayout = layout_ty.layout
    desc = llvm.UndefOp(lower_ctx.get_mlir_type(layout_ty)).result

    field = 0
    cursor = 0
    for size in (olayout.dynamic_strides_size, olayout.dynamic_shape_size):
        if size > 0:
            desc = insert_member(desc, pack_i64_array(dim_values[cursor : cursor + size]), field)
            field += 1
            cursor += size

    return desc


# ==============================
# Element access (fragment get/set)
# ==============================


@typing_registry.register_global(operator.getitem)
class OpaqueTensorGetItem(AbstractTemplate):
    def generic(self, args, kws):
        if kws or len(args) != 2:
            return None

        tensor_ty, index_ty = args
        if not isinstance(tensor_ty, OpaqueTensorType) or not isinstance(index_ty, types.Integer):
            return None
        if not tensor_ty.layout.supports_element_access:
            return None

        return signature(tensor_ty.dtype, tensor_ty, index_ty)


@typing_registry.register_global(operator.setitem)
class OpaqueTensorSetItem(AbstractTemplate):
    def generic(self, args, kws):
        if kws or len(args) != 3:
            return None

        tensor_ty, index_ty, value_ty = args
        if (
            not isinstance(tensor_ty, OpaqueTensorType)
            or not isinstance(index_ty, types.Integer)
            or not isinstance(value_ty, types.Number)
        ):
            return None
        if not tensor_ty.layout.supports_element_access:
            return None

        return signature(types.none, tensor_ty, index_ty, tensor_ty.dtype)


def _gep(base_ptr, i64_index, elem_ty):
    return llvm.getelementptr(llvm.PointerType.get(), base_ptr, [i64_index], [GEP_DYNAMIC_INDEX], elem_ty, None)


def load_element(lower_ctx, base_ptr, index_val, ele_ty):
    value_ty = lower_ctx.get_mlir_type(ele_ty)
    storage_ty = lower_ctx.get_storage_type(ele_ty)
    index = convert(index_val, T.i64())

    if is_complex_type(value_ty):
        gep_ty = get_llvm_struct_for_complex(value_ty)
        loaded = llvm.load(gep_ty, _gep(base_ptr, index, gep_ty))
        return llvm_struct_to_complex(loaded, value_ty)

    return lower_ctx.from_storage(ele_ty, llvm.load(storage_ty, _gep(base_ptr, index, storage_ty)))


def store_element(lower_ctx, base_ptr, index_val, ele_ty, value):
    value_ty = lower_ctx.get_mlir_type(ele_ty)
    storage_ty = lower_ctx.get_storage_type(ele_ty)
    index = convert(index_val, T.i64())
    value = convert(value, value_ty)

    if is_complex_type(value_ty):
        gep_ty = get_llvm_struct_for_complex(value_ty)
        llvm.store(complex_to_llvm_struct(value), _gep(base_ptr, index, gep_ty))
        return

    llvm.store(lower_ctx.as_storage(ele_ty, value), _gep(base_ptr, index, storage_ty))


def _tensor_data_ptr(tensor_val):
    return llvm.extractvalue(llvm.PointerType.get(), tensor_val, [0])


@lowering_registry.lower(operator.getitem, OpaqueTensorType, types.Integer)
def lower_opaque_tensor_getitem(lower_ctx, target, args, kwargs) -> None:
    tensor_val, index_val = lower_ctx.load_vars(args)
    tensor_ty = lower_ctx.get_numba_type(args[0])

    value = load_element(lower_ctx, _tensor_data_ptr(tensor_val), index_val, tensor_ty.dtype)
    lower_ctx.store_var(target, value)


@lowering_registry.lower(operator.setitem, OpaqueTensorType, types.Integer, types.Number)
def lower_opaque_tensor_setitem(lower_ctx, target, args, kwargs) -> None:
    tensor_val, index_val, value = lower_ctx.load_vars(args)
    ele_ty = lower_ctx.get_numba_type(args[0]).dtype

    store_element(lower_ctx, _tensor_data_ptr(tensor_val), index_val, ele_ty, value)
