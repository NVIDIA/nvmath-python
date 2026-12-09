# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for reset_operands(): an `a` with a different number of stored elements is rejected
when dispatching to a library (code generation recomputes its kernel parameters), and
operands can be reset before planning. Replanning may switch between the library and code
generation paths, and the library descriptors must follow the current operands.
"""

import pytest

from nvmath._internal.workspace import Workspace
from nvmath.sparse import MatmulBackend, compile_matmul_prolog
from nvmath.sparse.generic import Matmul
from nvmath.sparse.ust import Tensor

from ...utils.common_axes import JIT_AVAILABLE, DType, Framework, OperandPlacement, SparseArrayType
from .utils.data_helpers import (
    calculate_reference,
    compare_results,
    create_random_dense_matrix,
    create_random_sparse_matrix,
    create_zero_dense_matrix,
)

M, K, N = 32, 40, 6
DTYPE = DType.float32

# The number of stored elements is determined by the density (about 128 and 384).
FEW, MANY = 0.1, 0.3

# Dispatch to cuSPARSE with a torch CSR, and the code generation path with a UST.
PATHS = ["dispatch", "codegen"]
PLACEMENTS = [OperandPlacement.host, OperandPlacement.device]


def _operands(path, operand_placement, density, seed):
    """The torch CSR matrix, and the operand `a` to use for the given path."""
    A = create_random_sparse_matrix(Framework.torch, operand_placement, SparseArrayType.CSR, M, K, density, DTYPE, seed)
    return A, Tensor.from_package(A) if path == "codegen" else A


def _dense(operand_placement, seed):
    return create_random_dense_matrix(Framework.torch, operand_placement, K, N, DTYPE, seed)


def _zeros(operand_placement):
    return create_zero_dense_matrix(Framework.torch, operand_placement, M, N, DTYPE)


def _wrap(path, x):
    return Tensor.from_package(x) if path == "codegen" else x


def _matmul(path, a, B, C):
    if path == "codegen":
        return Matmul(a, Tensor.from_package(B), Tensor.from_package(C), options={"codegen": True})
    return Matmul(a, B, C)


@pytest.mark.parametrize("operand_placement", PLACEMENTS)
def test_reset_different_nnz(operand_placement):
    pytest.importorskip("torch")

    A1, a1 = _operands("dispatch", operand_placement, FEW, 1)
    _, a2 = _operands("dispatch", operand_placement, MANY, 2)  # more stored elements
    B, C = _dense(operand_placement, 3), _zeros(operand_placement)
    reference = calculate_reference(A1, B, C, DTYPE)

    with _matmul("dispatch", a1, B, C) as mm:
        mm.plan()
        with pytest.raises(TypeError, match="stored elements"):
            mm.reset_operands(a=a2)

        # The rejected reset leaves the operands unchanged.
        mm.execute()
    compare_results(C, reference, DTYPE)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("operand_placement", PLACEMENTS)
def test_reset_same_nnz_different_pattern(operand_placement, path):
    pytest.importorskip("torch")

    A1, a1 = _operands(path, operand_placement, FEW, 1)
    A2, a2 = _operands(path, operand_placement, FEW, 2)  # other positions
    assert A1.values().numel() == A2.values().numel()
    B, C = _dense(operand_placement, 3), _zeros(operand_placement)
    reference = calculate_reference(A2, B, C, DTYPE)

    with _matmul(path, a1, B, C) as mm:
        mm.plan()
        mm.reset_operands(a=a2)
        mm.execute()
    compare_results(C, reference, DTYPE)


@pytest.mark.parametrize("operand_placement", PLACEMENTS)
def test_reset_different_nnz_after_release(operand_placement):
    pytest.importorskip("torch")

    _, a1 = _operands("dispatch", operand_placement, FEW, 1)
    _, a2 = _operands("dispatch", operand_placement, MANY, 2)
    B, C = _dense(operand_placement, 3), _zeros(operand_placement)

    with _matmul("dispatch", a1, B, C) as mm:
        mm.plan()
        mm.execute()
        mm.release_operands()

        # The original size is remembered after the operands are released.
        with pytest.raises(TypeError, match="stored elements"):
            mm.reset_operands(a=a2, b=_dense(operand_placement, 4), c=_zeros(operand_placement))


@pytest.mark.parametrize("b_conj_init", [True, False])
@pytest.mark.parametrize("b_conj_reset", [True, False])
def test_reset_conjugate_flag_host(b_conj_init, b_conj_reset):
    pytest.importorskip("torch")

    # The H2D copy into the internal device buffer resolves the conjugation of `b`.
    host, dtype = OperandPlacement.host, DType.complex64
    A = create_random_sparse_matrix(Framework.torch, host, SparseArrayType.CSR, M, K, FEW, dtype, 1)
    B1 = create_random_dense_matrix(Framework.torch, host, K, N, dtype, 3)
    B2 = create_random_dense_matrix(Framework.torch, host, K, N, dtype, 4)
    B1 = B1.conj() if b_conj_init else B1
    B2 = B2.conj() if b_conj_reset else B2
    C = create_zero_dense_matrix(Framework.torch, host, M, N, dtype)
    reference = A.to_dense() @ B2

    with Matmul(A, B1, C) as mm:
        mm.plan()
        mm.reset_operands(b=B2)
        mm.execute()
    compare_results(C, reference, dtype)


@pytest.mark.parametrize("operand_placement", PLACEMENTS)
def test_lazy_conjugation_c_rejected(operand_placement):
    """A lazily conjugated `c` is rejected by the constructor and by reset_operands()."""
    pytest.importorskip("torch")

    dtype = DType.complex64
    A = create_random_sparse_matrix(Framework.torch, operand_placement, SparseArrayType.CSR, M, K, FEW, dtype, 1)
    B = create_random_dense_matrix(Framework.torch, operand_placement, K, N, dtype, 3)
    C = create_zero_dense_matrix(Framework.torch, operand_placement, M, N, dtype)
    match = "PyTorch lazy conjugation of operand C"

    with pytest.raises(ValueError, match=match):
        Matmul(A, B, C.conj())

    with Matmul(A, B, C) as mm:
        mm.plan()
        with pytest.raises(ValueError, match=match):
            mm.reset_operands(c=C.conj())


@pytest.mark.parametrize("unchecked", [False, True])
@pytest.mark.parametrize("which", ["a", "b", "c"])
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("operand_placement", PLACEMENTS)
def test_reset_before_plan(operand_placement, path, which, unchecked):
    pytest.importorskip("torch")

    A1, a1 = _operands(path, operand_placement, FEW, 1)
    A2, a2 = _operands(path, operand_placement, FEW, 2)
    B1, B2 = _dense(operand_placement, 3), _dense(operand_placement, 4)
    C1, C2 = _zeros(operand_placement), _zeros(operand_placement)

    with _matmul(path, a1, B1, C1) as mm:
        reset = mm.reset_operands_unchecked if unchecked else mm.reset_operands
        if which == "a":
            reset(a=a2)
            A, B, C = A2, B1, C1
        elif which == "b":
            reset(b=_wrap(path, B2))
            A, B, C = A1, B2, C1
        else:
            reset(c=_wrap(path, C2))
            A, B, C = A1, B1, C2
        reference = calculate_reference(A, B, C, DTYPE)
        mm.plan()
        mm.execute()
    compare_results(C, reference, DTYPE)


@pytest.mark.parametrize("unchecked", [False, True])
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("operand_placement", PLACEMENTS)
def test_reset_different_nnz_before_plan(operand_placement, path, unchecked):
    pytest.importorskip("torch")

    # There are no library descriptors yet, so the number of nonzeros may change.
    _, a1 = _operands(path, operand_placement, FEW, 1)
    A2, a2 = _operands(path, operand_placement, MANY, 2)
    B, C = _dense(operand_placement, 3), _zeros(operand_placement)
    reference = calculate_reference(A2, B, C, DTYPE)

    with _matmul(path, a1, B, C) as mm:
        reset = mm.reset_operands_unchecked if unchecked else mm.reset_operands
        reset(a=a2)
        mm.plan()
        mm.execute()
    compare_results(C, reference, DTYPE)


def test_reset_nnz_follows_planned_operand():
    torch = pytest.importorskip("torch")

    # The library plan is created from the operand reset before planning.
    device = OperandPlacement.device
    _, a1 = _operands("dispatch", device, FEW, 1)
    A2, a2 = _operands("dispatch", device, MANY, 2)
    # The same number of stored elements as `a2`, with different values.
    A3 = a3 = torch.sparse_csr_tensor(A2.crow_indices(), A2.col_indices(), 2 * A2.values(), A2.shape)
    B, C = _dense(device, 3), _zeros(device)
    reference = calculate_reference(A3, B, C, DTYPE)

    with _matmul("dispatch", a1, B, C) as mm:
        mm.reset_operands(a=a2)
        mm.plan()
        mm.reset_operands(a=a3)
        with pytest.raises(TypeError, match="stored elements"):
            mm.reset_operands(a=a1)
        mm.execute()
    compare_results(C, reference, DTYPE)


@pytest.mark.skipif(not JIT_AVAILABLE, reason="The code generation path requires JIT compilation.")
def test_replan_library_codegen_library():
    pytest.importorskip("torch")

    # Operands reset under code generation must reach the recreated library descriptors.
    device = OperandPlacement.device
    _, a1 = _operands("codegen", device, FEW, 1)
    A2, a2 = _operands("codegen", device, MANY, 2)
    B, C1, C2 = _dense(device, 3), _zeros(device), _zeros(device)
    reference = calculate_reference(A2, B, C2, DTYPE)

    def identity(a):
        return a

    prolog_a = compile_matmul_prolog(identity, operand_label="a", dtype="float32")

    with Matmul(a1, Tensor.from_package(B), Tensor.from_package(C1), beta=1.0) as mm:
        assert mm.backend is None
        mm.plan()
        assert mm.backend == MatmulBackend.CUSPARSE
        mm.plan(prologs={"a": prolog_a})
        assert mm.backend == MatmulBackend.CODEGEN
        mm.reset_operands(a=a2, c=Tensor.from_package(C2))
        mm.plan()
        assert mm.backend == MatmulBackend.CUSPARSE
        with pytest.raises(TypeError, match="stored elements"):
            mm.reset_operands(a=a1)
        mm.execute()
    compare_results(C2, reference, DTYPE)


def test_replan_after_failed_plan(monkeypatch):
    pytest.importorskip("torch")

    # A failed plan releases the library descriptors, so replanning recreates them.
    device = OperandPlacement.device
    _, a1 = _operands("dispatch", device, FEW, 1)
    A2, a2 = _operands("dispatch", device, MANY, 2)
    B, C = _dense(device, 3), _zeros(device)
    reference = calculate_reference(A2, B, C, DTYPE)

    def fail(self, size):
        raise RuntimeError("injected planning failure")

    with _matmul("dispatch", a1, B, C) as mm:
        monkeypatch.setattr(Workspace, "set_size", fail)
        with pytest.raises(RuntimeError, match="injected planning failure"):
            mm.plan()
        monkeypatch.undo()
        assert mm.backend is None

        mm.reset_operands(a=a2)
        mm.plan()
        assert mm.backend == MatmulBackend.CUSPARSE
        mm.execute()
    compare_results(C, reference, DTYPE)
