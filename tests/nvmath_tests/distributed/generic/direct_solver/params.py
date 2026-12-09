# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared parametrization data for the distributed :class:`DirectSolver` tests."""

from __future__ import annotations

import dataclasses
import os

import pytest

from nvmath.bindings import cublas
from nvmath.distributed._internal.tensor_wrapper import maybe_register_package
from nvmath.linalg import HermitianMatrixQualifier, MatrixQualifier

# ``nranks`` must be known at import time so ``uncollect_if`` (which runs before
# fixtures) can prune nranks-dependent combos, and so module-level skip marks can
# be built. Mirrors ``test_matmul.py``: read ``WORLD_SIZE`` under torchrun (where
# importing mpi4py is explicitly disallowed), else fall back to MPI.
if "TORCHELASTIC_RUN_ID" in os.environ:
    NRANKS = int(os.environ["WORLD_SIZE"])
else:
    from mpi4py import MPI

    NRANKS = MPI.COMM_WORLD.Get_size()

# Process counts the suite is designed for. ``GLOBAL_N`` divides evenly by each.
VALID_NRANKS = (1, 2, 4)
GLOBAL_N = 64
NRHS = 4

# Slab tags used by the e2e sweep: "R" == row-partitioned, "C" == col-partitioned.
PARTITION_DIM = {"R": 0, "C": 1}

# ``(package, memory_space)`` combos for the e2e correctness sweep. The
# ``inplace`` axis is orthogonal and parametrized separately by each test.
# numpy/cpu is always present; cupy and torch are optional and extend the sweep
# only when importable. Registering the package with the distributed tensor
# wrapper here keeps the registration next to the availability probe.
PACKAGE_MEMSPACES: list[tuple[str, str]] = [
    ("numpy", "cpu"),
]

try:
    import cupy  # noqa: F401

    HAS_CUPY = True
    maybe_register_package("cupy")
    PACKAGE_MEMSPACES.append(("cupy", "cuda"))
except ImportError:
    HAS_CUPY = False

try:
    import torch  # noqa: F401

    maybe_register_package("torch")
    PACKAGE_MEMSPACES.extend([("torch", "cpu"), ("torch", "cuda")])
except ImportError:
    pass

# cuda-operand tests need cupy for array construction/comparison.
skip_if_no_cupy = pytest.mark.skipif(not HAS_CUPY, reason="cupy is required for cuda-operand tests")


@dataclasses.dataclass(frozen=True)
class StructureSpec:
    """How 'a' is structured, and the qualifier that declares that to the solver."""

    is_cholesky: bool
    fill_mode: cublas.FillMode | None = None

    def __post_init__(self) -> None:
        assert (self.fill_mode is not None) == self.is_cholesky, "a fill mode is meaningful only for Cholesky"

    @property
    def qualifiers(self) -> MatrixQualifier | None:
        """The ``qualifiers`` argument for this structure, or None to leave 'a' general.

        Built per call rather than stored: the array is mutable, so handing every test
        the same one would let a stray write in one of them travel to the others.
        """
        if not self.is_cholesky:
            return None
        # Hermitian covers both the real-symmetric and
        # complex-hermitian SPD operands the factories build.
        return HermitianMatrixQualifier.create(uplo=self.fill_mode, positive_definite=True)

    @property
    def stored_triangle(self) -> cublas.FillMode | None:
        """The triangle SPD operands populate, or None when 'a' is stored whole (LU)."""
        return self.fill_mode


LU_SPEC = StructureSpec(is_cholesky=False)
CHOLESKY_LOWER_SPEC = StructureSpec(is_cholesky=True, fill_mode=cublas.FillMode.LOWER)
CHOLESKY_UPPER_SPEC = StructureSpec(is_cholesky=True, fill_mode=cublas.FillMode.UPPER)
