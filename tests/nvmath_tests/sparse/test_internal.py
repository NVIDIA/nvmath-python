# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the helpers in nvmath.sparse._internal.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sps

from nvmath.bindings._internal.utils import FunctionNotFoundError
from nvmath.sparse._internal import cusparse_utils
from nvmath.sparse._internal.common_utils import check_supported_package, get_operands_index_type, wrap_sparse_operand
from nvmath.sparse._internal.sparse_bsc_ifc import BSCTensorHolder
from nvmath.sparse._internal.sparse_bsr_ifc import BSRTensorHolder
from nvmath.sparse._internal.sparse_csc_ifc import CSCTensorHolder
from nvmath.sparse._internal.sparse_csr_ifc import CSRTensorHolder
from nvmath.sparse._internal.sparse_dia_ifc import DIATensorHolder
from nvmath.sparse._internal.sparse_ust_ifc import USTensorHolder
from nvmath.sparse.ust import Tensor

# ==========================
# common_utils
# ==========================


def test_check_supported_package_rejects_mixed_and_unsupported_packages():
    with pytest.raises(ValueError, match="do not belong to the same package"):
        check_supported_package([np.zeros(1), SimpleNamespace()])

    with pytest.raises(TypeError, match="package types is not supported"):
        check_supported_package([SimpleNamespace()])


def test_get_operands_index_type():
    int32_operand = SimpleNamespace(index_type="int32")
    int64_operand = SimpleNamespace(index_type="int64")

    assert get_operands_index_type([int32_operand, int32_operand]) == "int32"

    with pytest.raises(ValueError, match="same index type"):
        get_operands_index_type([int32_operand, int64_operand])


# ==========================
# cusparse_utils
# ==========================


def _buffer(size=1, data_ptr=1):
    return SimpleNamespace(size=size, data_ptr=data_ptr)


def _cusparse_operand(format_name, *, index_type="unsupported", pointer=1):
    values = _buffer(size=4 if format_name == "bsr" else 1, data_ptr=pointer + 2)
    operand = SimpleNamespace(index_type=index_type, dtype="float32", values=values)

    if format_name == "coo":
        operand.indices = (_buffer(data_ptr=pointer), _buffer(data_ptr=pointer + 1))
    elif format_name == "csr":
        operand.crow_indices = _buffer(size=3, data_ptr=pointer)
        operand.col_indices = _buffer(data_ptr=pointer + 1)
    elif format_name == "bsr":
        operand.block_size = (2, 2)
        operand.block_order = "right"
        operand.crow_indices = _buffer(size=3, data_ptr=pointer)
        operand.col_indices = _buffer(data_ptr=pointer + 1)
    elif format_name == "csc":
        operand.ccol_indices = _buffer(size=3, data_ptr=pointer)
        operand.row_indices = _buffer(data_ptr=pointer + 1)
    else:
        raise AssertionError(f"Unknown sparse format: {format_name}")

    return operand


def _layout_traits():
    return SimpleNamespace(mm_shape=(4, 4), batch_count=1, batch_broadcast=True)


@pytest.mark.parametrize(
    ("ifc_type", "format_name"),
    [
        (cusparse_utils.COOIfc, "coo"),
        (cusparse_utils.CSRIfc, "csr"),
        (cusparse_utils.BSRIfc, "bsr"),
        (cusparse_utils.CSCIfc, "csc"),
    ],
)
def test_cusparse_ifc_create_rejects_unsupported_index_types(ifc_type, format_name):
    ifc = ifc_type(_cusparse_operand(format_name), _layout_traits())

    with pytest.raises(TypeError, match="index type unsupported"):
        ifc.create()


def test_cusparse_bsr_create_translates_missing_binding(monkeypatch):
    missing_binding = FunctionNotFoundError("create_bsr is unavailable")

    def create_bsr(*args):
        raise missing_binding

    monkeypatch.setattr(cusparse_utils, "cusparse", SimpleNamespace(create_bsr=create_bsr))
    ifc = cusparse_utils.BSRIfc(_cusparse_operand("bsr", index_type="int32"), _layout_traits())

    with pytest.raises(RuntimeError, match="BSR is not supported by the installed cuSPARSE library") as error:
        ifc.create()

    assert error.value.__cause__ is missing_binding


@pytest.mark.parametrize("has_descriptor", [False, True], ids=["create", "replace"])
def test_cusparse_bsr_update_descriptor(monkeypatch, has_descriptor):
    old_descriptor = object()
    new_descriptor = object()
    destroyed = []
    created = []

    def create_bsr(*args):
        created.append(args)
        return new_descriptor

    def destroy_sp_mat(descriptor):
        destroyed.append(descriptor)

    monkeypatch.setattr(
        cusparse_utils,
        "cusparse",
        SimpleNamespace(create_bsr=create_bsr, destroy_sp_mat=destroy_sp_mat),
    )
    ifc = cusparse_utils.BSRIfc(_cusparse_operand("bsr", index_type="int32"), _layout_traits())
    if has_descriptor:
        ifc.descriptor = old_descriptor

    ifc.update(_cusparse_operand("bsr", index_type="int32", pointer=11))

    assert destroyed == ([old_descriptor] if has_descriptor else [])
    assert ifc.descriptor is new_descriptor
    assert (ifc.crow_indices_data_ptr, ifc.col_indices_data_ptr, ifc.values_data_ptr) == (11, 12, 13)
    # (block rows, block cols, nnz blocks, block dim 0, block dim 1) for a 4x4 matrix with
    # a single 2x2 block, followed by the new crow, col, and values pointers.
    assert created[0][:5] == (2, 2, 1, 2, 2)
    assert created[0][5:8] == (11, 12, 13)


# ==========================
# Compressed tensor holders (CSR, CSC, BSR, BSC)
# ==========================

_COMPRESSED_HOLDERS = {
    "csr": CSRTensorHolder,
    "csc": CSCTensorHolder,
    "bsr": BSRTensorHolder,
    "bsc": BSCTensorHolder,
}


def _compressed_holder(
    format_name, shape, pointers, indices, values, *, coalesced=True, sorted_indices=True, block_order="right"
):
    metadata = {
        "is_coalesced": lambda _: coalesced,
        "has_sorted_indices": lambda _: sorted_indices,
        "num_sparse_dim": lambda _: 2,
        "num_dense_dim": lambda _: 0,
    }
    args = (pointers, indices, values)
    if format_name in ("bsr", "bsc"):
        args = ((2, 2), block_order, *args)
    return _COMPRESSED_HOLDERS[format_name](*args, attr_name_map=metadata, tensor=SimpleNamespace(shape=shape))


@pytest.mark.parametrize("format_name", _COMPRESSED_HOLDERS)
def test_compressed_holder_rejects_invalid_metadata_and_layout(format_name):
    blocked = format_name in ("bsr", "bsc")
    pointers = np.array([0, 1, 2], dtype=np.int64)
    indices = np.array([0, 1], dtype=np.int64)
    values = np.ones((2, 2, 2) if blocked else (2,), dtype=np.float32)

    with pytest.raises(ValueError, match="not coalesced"):
        _compressed_holder(format_name, (4, 4), pointers, indices, values, coalesced=False).to_ust(stream=None)
    if format_name != "bsc":
        with pytest.raises(ValueError, match="not coalesced"):
            _compressed_holder(format_name, (4, 4), pointers, indices, values, sorted_indices=False).to_ust(stream=None)

    with pytest.raises(ValueError, match="dense and contiguous"):
        _compressed_holder(format_name, (4, 4), pointers, np.arange(4, dtype=np.int64)[::2], values).to_ust(stream=None)

    batched_pointers = np.asfortranarray(np.zeros((2, 3, 3), dtype=np.int64))
    batched_indices = np.zeros((2, 3, 1), dtype=np.int64)
    batched_values = np.ones((2, 3, 1, 2, 2) if blocked else (2, 3, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="batch dimensions.*C-layout"):
        _compressed_holder(format_name, (2, 3, 4, 4), batched_pointers, batched_indices, batched_values).to_ust(stream=None)


def test_bsr_holder_rejects_batched_left_block_layout():
    holder = _compressed_holder(
        "bsr",
        (2, 4, 4),
        np.zeros((2, 3), dtype=np.int64),
        np.zeros((2, 1), dtype=np.int64),
        np.ones((2, 1, 2, 2), dtype=np.float32),
        block_order="left",
    )
    with pytest.raises(ValueError, match="left.*not currently supported for batched BSR"):
        holder.to_ust(stream=None)


def test_torch_bsc_holder_reset_rewraps_component_tensors():
    torch = pytest.importorskip("torch")
    first = torch.ones((4, 4), dtype=torch.float32).to_sparse_bsc((2, 2))
    replacement = torch.eye(4, dtype=torch.float32).to_sparse_bsc((2, 2))
    holder = wrap_sparse_operand(first)
    old_values = holder.values.tensor.clone()

    holder.reset_unchecked(replacement)

    assert holder.tensor is replacement
    torch.testing.assert_close(holder.ccol_indices.tensor, replacement.ccol_indices())
    torch.testing.assert_close(holder.row_indices.tensor, replacement.row_indices())
    torch.testing.assert_close(holder.values.tensor, replacement.values())
    assert not torch.equal(old_values, holder.values.tensor)


# ==========================
# DIA tensor holder
# ==========================


def _scipy_dia(values):
    return sps.dia_matrix(
        (np.asarray(values, dtype=np.float32).reshape(1, 3), np.array([0], dtype=np.int32)),
        shape=(3, 3),
    )


def test_scipy_dia_holder_copy_release_and_reset():
    source_tensor = _scipy_dia([1, 2, 3])
    target_tensor = _scipy_dia([0, 0, 0])
    source = wrap_sparse_operand(source_tensor)
    target = wrap_sparse_operand(target_tensor)

    target.copy_(source, stream_holder=None)
    np.testing.assert_array_equal(target.offsets.tensor, source_tensor.offsets)
    np.testing.assert_array_equal(target.values.tensor, source_tensor.data)

    target.release()
    assert target.tensor is None
    assert target.offsets is None
    assert target.values is None

    replacement = _scipy_dia([4, 5, 6])
    target.reset_unchecked(replacement)
    assert target.tensor is replacement
    np.testing.assert_array_equal(target.offsets.tensor, replacement.offsets)
    np.testing.assert_array_equal(target.values.tensor, replacement.data)


def test_dia_holder_converts_to_ust_and_rejects_noncontiguous_values():
    native = _scipy_dia([2, 3, 5])
    holder = wrap_sparse_operand(native)

    ust = holder.to_ust(stream=None)
    assert ust.tensor_format.name == "DIAJ"
    np.testing.assert_array_equal(ust._crd[0].tensor, native.offsets)
    np.testing.assert_array_equal(ust._val.tensor, native.data.reshape(-1))

    noncontiguous_values = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::-1]
    noncontiguous = DIATensorHolder(np.array([0], dtype=np.int32), noncontiguous_values, shape=(4, 4))
    with pytest.raises(ValueError, match="dense and contiguous"):
        noncontiguous.to_ust(stream=None)


def test_ust_backed_dia_holder_transfer_and_reset():
    attr_name_map = {
        "offsets": lambda tensor: tensor._crd[0],
        "values": lambda tensor: tensor._val,
    }
    first_ust = wrap_sparse_operand(_scipy_dia([1, 1, 1])).to_ust(stream=None)
    holder = DIATensorHolder.create_from_tensor(first_ust, attr_name_map=attr_name_map)

    transferred = holder.to(device_id="cpu", stream_holder=None)
    assert isinstance(transferred, DIATensorHolder)
    assert transferred is not holder
    assert transferred.tensor is not first_ust
    np.testing.assert_array_equal(transferred.offsets.tensor, first_ust._crd[0].tensor)
    np.testing.assert_array_equal(transferred.values.tensor, first_ust._val.tensor)

    replacement_ust = wrap_sparse_operand(_scipy_dia([7, 8, 9])).to_ust(stream=None)
    holder.reset_unchecked(replacement_ust)
    assert holder.tensor is replacement_ust
    assert holder.offsets is replacement_ust._crd[0]
    assert holder.values is replacement_ust._val


# ==========================
# UST tensor holder
# ==========================


def test_ust_holder_exposes_backing_views_and_conversion_contract():
    tensor = Tensor.from_package(sps.csr_matrix(np.array([[0, 2], [3, 0]], dtype=np.float32)))
    holder = USTensorHolder.create_from_tensor(tensor)

    assert holder.pos is tensor._pos
    assert holder.crd is tensor._crd
    assert holder.val is tensor._val
    assert holder.values is tensor._val
    assert holder.to_ust(stream=None) is tensor
