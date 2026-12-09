# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from nvmath.sparse.generic import Matmul
from nvmath.sparse.ust import NamedFormats, Tensor

from ...utils.common_axes import DType, Framework, OperandPlacement
from .utils.data_helpers import (
    calculate_reference,
    compare_results,
    create_random_dense_matrix,
    create_zero_dense_matrix,
)


@pytest.mark.parametrize(
    "format_a",
    [
        NamedFormats.ConstJagged(2, offset=0),
        NamedFormats.ConstJagged(2, offset=1),
        NamedFormats.VarJagged(2),
    ],
)
def test_mm_jagged(format_a):
    torch = pytest.importorskip("torch")

    A = torch.tensor(
        [
            [0, 1, 2, 0, 0, 0, 0, 0, 0],
            [0, 0, 3, 0, 4, 5, 0, 6, 7],
            [0, 0, 8, 9, 0, 0, 0, 0, 0],
            [0, 10, 11, 0, 12, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    ).cuda()
    B = torch.arange(9 * 5, dtype=torch.float32).reshape(9, 5).cuda()
    C = torch.zeros(4 * 5, dtype=torch.float32).reshape(4, 5).cuda()

    A_u = Tensor.from_package(A)
    A_u = A_u.convert(tensor_format=format_a)
    B_u = Tensor.from_package(B)
    C_u = Tensor.from_package(C)

    with Matmul(A_u, B_u, C_u, options={"codegen": True}) as mm:
        mm.plan()
        mm.execute()

    E = torch.mm(A, B)
    compare_results(C, E, DType.float32)


@pytest.mark.parametrize("operand_placement", [OperandPlacement.host, OperandPlacement.device])
@pytest.mark.parametrize("density", [0.05, 0.3, 1.0])
@pytest.mark.parametrize(
    "format_a, clear_first_column",
    [
        (NamedFormats.ConstJagged(2, offset=0), False),
        (NamedFormats.ConstJagged(2, offset=1), True),  # the rows must start at offset 1
        (NamedFormats.VarJagged(2), False),
    ],
)
def test_mm_jagged_random(format_a, clear_first_column, density, operand_placement):
    pytest.importorskip("torch")

    m, k, n = 37, 29, 5
    dtype = DType.float32
    A = create_random_dense_matrix(Framework.torch, operand_placement, m, k, dtype, seed=1, density=density)
    if clear_first_column:
        A[:, 0] = 0
    if density < 0.1:
        assert not A.any(dim=1).all()  # includes empty rows
    B = create_random_dense_matrix(Framework.torch, operand_placement, k, n, dtype, seed=2)
    C = create_zero_dense_matrix(Framework.torch, operand_placement, m, n, dtype)
    reference = calculate_reference(A, B, C, dtype)

    A_u = Tensor.from_package(A).convert(tensor_format=format_a)
    with Matmul(A_u, Tensor.from_package(B), Tensor.from_package(C), options={"codegen": True}) as mm:
        mm.plan()
        mm.execute()
    compare_results(C, reference, dtype)
