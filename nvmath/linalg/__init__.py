# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from nvmath._utils import module_init_force_cupy_lib_load

# Must precede submodule imports: dlopen NVIDIA libs before any transitive
# import can load cupy (cupy#9127).
module_init_force_cupy_lib_load()

from nvmath.bindings.cublas import ComputeType  # type: ignore  # noqa: E402

from . import advanced  # noqa: E402
from .generic import (  # noqa: E402
    DiagType,
    ExecutionCPU,
    ExecutionCUDA,
    FillMode,
    InvalidMatmulState,
    Matmul,
    MatmulOptions,
    SideMode,
    matmul,
)
from .generic.solvermod import (  # noqa: E402
    DirectSolver,
    DirectSolverOptions,
    FactorizeInfo,
    InvalidDirectSolverState,
    direct_solver,
)

# Kept ahead of .generic, whose submodules import from here.
from .qualifiers import (  # noqa: E402
    DiagonalMatrixQualifier,
    GeneralMatrixQualifier,
    HermitianMatrixQualifier,
    MatrixQualifier,
    SymmetricMatrixQualifier,
    TriangularMatrixQualifier,
    matrix_qualifiers_dtype,
)

__all__ = [
    "advanced",
    "ComputeType",
    "DiagonalMatrixQualifier",
    "ExecutionCPU",
    "ExecutionCUDA",
    "FactorizeInfo",
    "GeneralMatrixQualifier",
    "HermitianMatrixQualifier",
    "InvalidMatmulState",
    "InvalidDirectSolverState",
    "DirectSolver",
    "DirectSolverOptions",
    "matmul",
    "Matmul",
    "MatmulOptions",
    "MatrixQualifier",
    "matrix_qualifiers_dtype",
    "direct_solver",
    "SymmetricMatrixQualifier",
    "TriangularMatrixQualifier",
    "SideMode",
    "FillMode",
    "DiagType",
]
