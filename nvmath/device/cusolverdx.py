# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = [
    "Solver",
    "CholeskySolver",
    "LUSolver",
    "LUPivotSolver",
    "TriangularSolver",
    "QRFactorize",
    "LQFactorize",
    "QRMultiply",
    "LQMultiply",
    "LeastSquaresSolver",
    "compile_solver_execute",
    "get_solver_universal_fatbin",
]

from collections.abc import Sequence
from functools import cached_property
from typing import Any, Literal

import numpy as np

from nvmath._internal._strides_helpers import compute_matrix_strides
from nvmath._utils import get_nvrtc_version
from nvmath.bindings import mathdx
from nvmath.internal.utils import docstring_decorator

from .common import SHARED_DEVICE_DOCSTRINGS, check_code_type, parse_code_type, parse_sm
from .common_backend import get_isa_version, get_lto
from .common_cuda import (
    Code,
    ComputeCapability,
)
from .cusolverdx_backend import (
    _CUSOLVERDX_0_4_LIBMATHDX_VERSION,
    _ENABLE_CUSOLVERDX_0_4,
    ALLOWED_ARRANGEMENT,
    ALLOWED_CUSOLVERDX_FUNCTIONS,
    ALLOWED_DATA_TYPE,
    ALLOWED_DIAG,
    ALLOWED_EIG_TYPE,
    ALLOWED_FILL_MODE,
    ALLOWED_REAL_NP_TYPES,
    ALLOWED_SIDE,
    ALLOWED_TRANSPOSE_MODE,
    CUSOLVERDX_0_4_ALLOWED_FUNCTIONS,
    DIAG_SUPPORTED_FUNCTIONS,
    EIG_TYPE_SUPPORTED_FUNCTIONS,
    FILL_MODE_SUPPORTED_FUNCTIONS,
    JOB_SUPPORT_MAP,
    JOB_SUPPORTED_FUNCTIONS,
    SIDE_SUPPORTED_FUNCTIONS,
    _get_universal_fatbin_data,
    generate_code,
    generate_SOLVER,
    get_int_traits,
    get_str_trait,
    validate,
)
from .types import Complex, complex64, complex128

# ==========================
# docs
# ==========================

SOLVER_DOCSTRING_SIZE_BASE = """Problem size specified as a sequence of 1 to 3 elements:
``(M,)`` (treated as ``(M, M, 1)``), ``(M, N)`` (treated as ``(M, N, 1)``), or ``(M, N, K)``.
See the :cusolverdx_doc:`cuSOLVERDx Size operator <api/description_ops.html#size-operator>`.""".replace("\n", " ")

SOLVER_DOCSTRING = {
    # The options are a bulleted list, indented to continue the description of the
    # `function` entry in the "Args" section of the Solver docstring, so newlines are kept.
    "function": (
        "Solver function to be executed by the execute() method. List of available options:\n\n"
        + "\n".join(f"            * ``'{k}'``: {v}" for k, v in ALLOWED_CUSOLVERDX_FUNCTIONS.items())
        + "\n\n            Functions "
        + ", ".join(f"``'{k}'``" for k in CUSOLVERDX_0_4_ALLOWED_FUNCTIONS)
        + f" require libmathdx {_CUSOLVERDX_0_4_LIBMATHDX_VERSION} or later"
        + " (see :ref:`device-api-supported-libraries`)."
    ),
    #
    "size": SOLVER_DOCSTRING_SIZE_BASE,
    #
    "arrangement": f"""Storage layout for matrices A, B and C, specified as a sequence of 1-3 elements
``(arr_A, arr_B, arr_C)``. Each element can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_ARRANGEMENT)}.
Omitted trailing elements default to ``arr_A``.
Defaults to ``("col_major", "col_major", "col_major")``.""".replace("\n", " "),
    #
    "transpose_mode": f"""Transpose mode of matrix A. Refer to cuSOLVERDx documentation,
as some functions do not support this option.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_TRANSPOSE_MODE)}.
Defaults to ``'non_transposed'``.""".replace("\n", " "),
    #
    "side": f"""Side of matrix A in a multiplication operation.
Required and supported only by functions: {", ".join(f"``'{v}'``" for v in SIDE_SUPPORTED_FUNCTIONS)}.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_SIDE)}.""".replace("\n", " "),
    #
    "diag": f"""Indicates whether the diagonal elements of matrix A are ones or not.
Required and supported only by {", ".join(f"``'{v}'``" for v in DIAG_SUPPORTED_FUNCTIONS)} functions.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_DIAG)}.""".replace("\n", " "),
    #
    "fill_mode": f"""Indicates which part of matrix A is filled and should be used by function.
Required and supported only by functions: {", ".join(f"``'{v}'``" for v in FILL_MODE_SUPPORTED_FUNCTIONS)}.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_FILL_MODE)}.""".replace("\n", " "),
    #
    "job": f"""Selects whether eigenvectors or singular vectors are computed and how they are stored.
Required and supported only by functions: {", ".join(f"``'{v}'``" for v in JOB_SUPPORTED_FUNCTIONS)}.
Specified either as a single value applied to both sides, or as a sequence of 2 elements ``(job_u, job_vt)``
selecting the left and the right singular vectors separately for the singular value decomposition functions.
{" ".join(f"For ``'{f}'``: " + ", ".join(f"``'{v}'``" for v in jobs) + "." for f, jobs in JOB_SUPPORT_MAP.items())}
Requires libmathdx {_CUSOLVERDX_0_4_LIBMATHDX_VERSION} or later
(see :ref:`device-api-supported-libraries`).""".replace("\n", " "),
    #
    "eig_type": f"""Selects the form of the Hermitian-definite generalized eigenproblem, matching LAPACK's ``itype``.
Supported only by functions: {", ".join(f"``'{v}'``" for v in EIG_TYPE_SUPPORTED_FUNCTIONS)}.
Can be one of: {", ".join(f"``{v}``" for v in ALLOWED_EIG_TYPE)}.
Defaults to ``1``.
Requires libmathdx {_CUSOLVERDX_0_4_LIBMATHDX_VERSION} or later
(see :ref:`device-api-supported-libraries`).""".replace("\n", " "),
    #
    "batches_per_block": """Number of batches to compute in parallel in a single CUDA block.
Can be a positive integer or the string ``'suggested'`` for automatic selection of an optimal value.
We recommend using 1 for matrix A size larger than or equal to 16 x 16,
and using ``'suggested'`` for smaller sizes to achieve optimal performance.
Defaults to 1. Supported only with ``'Block'`` execution.""".replace("\n", " "),
    #
    "data_type": f"""The data type of the input matrices,
can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_DATA_TYPE)}.
Defaults to ``'real'``.""".replace("\n", " "),
    #
    "leading_dimensions": """The leading dimensions for input matrices A, B and C,
specified as a sequence of 1-3 non-negative elements (``lda``, ``ldb``, ``ldc``) or ``None``.
A value of 0 marks a matrix that the function does not use, for example a singular vector matrix
that is not computed. An omitted ``ldb`` defaults to ``lda`` and an omitted ``ldc`` defaults to 0.
If not provided, it will be automatically deduced from ``size``, ``arrangement`` and ``job``.
""".replace("\n", " "),
    #
    "block_dim": """The block dimension for launching the CUDA kernel,
specified as a 1 to 3 integer sequence (x, y, z) where missing dimensions are assumed to be 1.
Can be a sequence of 1 to 3 positive integers, the string ``'suggested'``
for optimal value selection, or ``None`` for the default value.
Supported only with ``'Block'`` execution.""".replace("\n", " "),
    #
    "execution": SHARED_DEVICE_DOCSTRINGS["execution"]
    + """ With ``'Block'`` execution, the CUDA block cooperatively solves ``batches_per_block`` problems.
With ``'Thread'`` execution, each thread solves a single problem independently and
the block-only properties ``batches_per_block``, ``block_dim`` and ``block_size`` are ``None``.""".replace("\n", " "),
    #
    "precision": f"""The computation precision specified as a numpy float dtype.
Currently supports: {", ".join(f"``numpy.{v.__name__}``" for v in ALLOWED_REAL_NP_TYPES)}.""".replace("\n", " "),
    #
    "sm": SHARED_DEVICE_DOCSTRINGS["sm"],
}

# ==========================
# Solver class
# ==========================


@docstring_decorator(SOLVER_DOCSTRING, skip_missing=False)
class Solver:
    """
    A class that encapsulates a dense matrix factorization and solve device function.

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, rows, cols)``
        with strides ``(ld * cols, 1, ld)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, rows, cols)``
        with strides ``(ld * rows, ld, 1)``

    Args:
        function (str): {function}

        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        sm (ComputeCapability): {sm}

        arrangement (Sequence[str], optional): {arrangement}

        transpose_mode (str, optional): {transpose_mode}

        side (str, optional): {side}

        diag (str, optional): {diag}

        fill_mode (str, optional): {fill_mode}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimensions (Sequence[int], optional): {leading_dimensions}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

        job (str | Sequence[str], optional): {job}

        eig_type (int, optional): {eig_type}

    See Also:
        The attributes of this class provide a 1:1
        mapping with the CUDA C++ cuSOLVERDx APIs.
        For further details, please refer to :cusolverdx_doc:`cuSOLVERDx documentation
        <index.html>`.
    """

    # Sections of the attributes in the API reference, in the order of the cuSOLVERDx traits
    # (https://docs.nvidia.com/cuda/cusolverdx/api/traits.html); see
    # docs/sphinx/_ext/attribute_groups.py.
    _doc_attribute_groups = (
        (
            "Description traits",
            (
                "size",
                "m",
                "n",
                "k",
                "data_type",
                "precision",
                "function",
                "arrangement",
                "a_arrangement",
                "b_arrangement",
                "transpose_mode",
                "fill_mode",
                "side",
                "diag",
                "job",
                "eig_type",
                "leading_dimensions",
                "lda",
                "ldb",
                "sm",
                "block_dim",
                "execution",
            ),
        ),
        (
            "Execution traits",
            (
                "value_type",
                "info_type",
                "ldc",
                "c_arrangement",
                "workspace_size",
            ),
        ),
        ("Block execution traits", ("batches_per_block", "block_size")),
    )

    def __init__(
        self,
        function: str,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        *,
        sm: ComputeCapability | int | None = None,
        arrangement: Sequence[str] | None = None,
        transpose_mode: str | None = None,
        side: str | None = None,
        diag: str | None = None,
        fill_mode: str | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimensions: Sequence[int] | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
        job: str | Sequence[str] | None = None,
        eig_type: int | None = None,
    ):
        if get_nvrtc_version() < (12, 6, 85):
            raise RuntimeError("cuSOLVERDx requires CUDA Toolkit 12.6 Update 3 or later.")

        sm = parse_sm(sm)

        validate(
            function=function,
            size=size,
            precision=precision,
            execution=execution,
            sm=sm,
            arrangement=arrangement,
            transpose_mode=transpose_mode,
            side=side,
            diag=diag,
            fill_mode=fill_mode,
            batches_per_block=batches_per_block,
            data_type=data_type,
            leading_dimensions=leading_dimensions,
            block_dim=block_dim,
            job=job,
            eig_type=eig_type,
        )

        if len(size) == 1:
            size = (size[0], size[0], 1)
        elif len(size) == 2:
            size = (size[0], size[1], 1)
        else:
            size = (size[0], size[1], size[2])

        if block_dim is not None and block_dim != "suggested":
            if len(block_dim) == 1:
                block_dim = (block_dim[0], 1, 1)
            elif len(block_dim) == 2:
                block_dim = (block_dim[0], block_dim[1], 1)
            else:
                block_dim = (block_dim[0], block_dim[1], block_dim[2])

        if arrangement is not None:
            arr_a = arrangement[0]
            arr_b = arrangement[1] if len(arrangement) > 1 else arr_a
            arr_c = arrangement[2] if len(arrangement) > 2 else arr_a
            arrangement = (arr_a, arr_b, arr_c)

        if job is not None:
            # Single string kept for backward compatibility (pre-SVD API, mirrors C++ Job<>)
            job = (job,) if isinstance(job, str) else tuple(job)
            job = (job[0], job[-1])

        self._function = function
        self._size = size
        self._precision = precision
        self._execution = execution
        self._sm = sm
        self._arrangement = arrangement
        self._transpose_mode = transpose_mode
        self._side = side
        self._diag = diag
        self._fill_mode = fill_mode
        self._data_type = data_type
        self._job = job
        self._eig_type = eig_type

        self._batches_per_block = batches_per_block if batches_per_block != "suggested" else None
        self._leading_dimensions = tuple(leading_dimensions) if leading_dimensions is not None else None
        self._block_dim = block_dim if block_dim != "suggested" and block_dim is not None else None

        if batches_per_block == "suggested" or block_dim == "suggested":
            # Update suggested fields
            traits = _SolverTraits(self)

            if batches_per_block == "suggested":
                self._batches_per_block = traits.suggested_batches_per_block

            if block_dim == "suggested":
                self._block_dim = traits.suggested_block_dim

        if self._leading_dimensions is not None:
            # 0 is only valid for matrices the function does not use (default ld is 0)
            default_lds = self._calculate_default_leading_dimensions()

            for idx, (ld, default_ld) in enumerate(zip(self._leading_dimensions, default_lds, strict=False)):
                if ld == 0 and default_ld != 0:
                    raise ValueError(
                        f'For function "{function}", parameter "leading_dimensions" can be 0 only for unused matrices. '
                        f"Got leading_dimensions[{idx}] = 0."
                    )

    # ==========================
    # Operator properties
    # ==========================

    @property
    def function(self) -> str:
        """The solver function, for example ``'potrf'``."""
        return self._function

    @property
    def size(self) -> tuple[int, int, int]:
        """The problem size ``(M, N, K)``."""
        return self._size

    @property
    def m(self) -> int:
        """The ``M`` dimension of :attr:`size`."""
        m, _, _ = self.size
        return m

    @property
    def n(self) -> int:
        """The ``N`` dimension of :attr:`size`."""
        _, n, _ = self.size
        return n

    @property
    def k(self) -> int:
        """The ``K`` dimension of :attr:`size`."""
        _, _, k = self.size
        return k

    @property
    def precision(self) -> type[np.floating]:
        """The floating-point precision of the matrices."""
        return self._precision

    @property
    def execution(self) -> str:
        """The execution method, ``'Block'`` or ``'Thread'``."""
        return self._execution

    @property
    def sm(self) -> ComputeCapability:
        """The target compute capability."""
        return self._sm

    @property
    def arrangement(self) -> tuple[str, str, str]:
        """The arrangements of A, B and C."""
        if self._arrangement is None:
            # TODO: replace with libmathdx trait when supported
            return ("col_major", "col_major", "col_major")

        return self._arrangement

    @property
    def a_arrangement(self) -> str:
        """The arrangement of A."""
        return self.arrangement[0]

    @property
    def b_arrangement(self) -> str:
        """The arrangement of B."""
        return self.arrangement[1]

    @property
    def c_arrangement(self) -> str:
        """The arrangement of C."""
        return self.arrangement[2]

    @property
    def transpose_mode(self) -> str | None:
        """The transpose mode of A or Q. ``None`` when not given."""
        return self._transpose_mode

    @property
    def side(self) -> str | None:
        """The side on which A or Q is applied. ``None`` when not given."""
        return self._side

    @property
    def diag(self) -> str | None:
        """Whether the diagonal of A is assumed to be ones. ``None`` when not given."""
        return self._diag

    @property
    def fill_mode(self) -> str | None:
        """The filled (used) triangle of A. ``None`` when not given."""
        return self._fill_mode

    @property
    def batches_per_block(self) -> int | None:
        """
        The number of problems solved by one CUDA block. ``None`` for ``'Thread'``
        execution.
        """
        # Block-only: cuSOLVERDx has no BatchesPerBlock for thread execution
        if self._execution == "Thread":
            return None

        return self._batch_count

    @property
    def _batch_count(self) -> int:
        if self._batches_per_block is None:
            # TODO: replace with libmathdx trait when supported
            return 1

        return self._batches_per_block

    @property
    def data_type(self) -> str:
        """Whether the matrices are ``'real'`` or ``'complex'``."""
        if self._data_type is None:
            # TODO: replace with libmathdx trait when supported
            return "real"
        return self._data_type

    @property
    def leading_dimensions(self) -> tuple[int, int, int]:
        """The leading dimensions ``(lda, ldb, ldc)`` of the function's matrices."""
        if self._leading_dimensions is None:
            # TODO: replace with libmathdx trait when supported
            lds: tuple[int, ...] = self._calculate_default_leading_dimensions()
        else:
            lds = self._leading_dimensions

        lda = lds[0]
        ldb = lds[1] if len(lds) > 1 else lda
        ldc = lds[2] if len(lds) > 2 else 0

        return (lda, ldb, ldc)

    @property
    def lda(self) -> int:
        """The leading dimension of A."""
        return self.leading_dimensions[0]

    @property
    def ldb(self) -> int:
        """The leading dimension of B."""
        return self.leading_dimensions[1]

    @property
    def ldc(self) -> int:
        """The leading dimension of C."""
        return self.leading_dimensions[2]

    @property
    def block_dim(self) -> tuple[int, int, int] | None:
        """The CUDA block dimensions. ``None`` for ``'Thread'`` execution."""
        # Block-only: cuSOLVERDx has no BlockDim for thread execution
        if self._execution == "Thread":
            return None

        if self._block_dim is None:
            return self._traits.block_dim

        return self._block_dim

    @property
    def block_size(self) -> int | None:
        """
        The number of threads in :attr:`block_dim`. ``None`` for ``'Thread'`` execution.
        """
        block_dim = self.block_dim
        if block_dim is None:
            return None

        return block_dim[0] * block_dim[1] * block_dim[2]

    @property
    def job(self) -> tuple[str, str] | None:
        """
        The ``(jobu, jobvt)`` pair selecting which eigenvectors or singular vectors are
        computed. ``None`` when not given.
        """
        return self._job

    @property
    def eig_type(self) -> int | None:
        """
        The form of the generalized eigenproblem (LAPACK ``itype``). ``None`` when not
        given.
        """
        return self._eig_type

    # ==========================
    # Trait properties
    # ==========================

    @cached_property
    def _traits(self):
        return _SolverTraits(self)

    @property
    def workspace_size(self) -> int:
        """The workspace size in elements of :attr:`value_type`, not in bytes."""
        if not _ENABLE_CUSOLVERDX_0_4:
            raise RuntimeError(f"workspace size requires libmathdx {_CUSOLVERDX_0_4_LIBMATHDX_VERSION} or later")

        return self._traits.workspace_size

    @property
    def value_type(self) -> type[np.floating] | Complex:
        """The type of the matrix values."""
        if self.data_type == "complex":
            return complex64 if self.precision == np.float32 else complex128
        return self.precision

    @property
    def info_type(self) -> type[np.signedinteger]:
        """The type of the ``info`` status values."""
        return np.int32

    @property
    def ipiv_type(self) -> type[np.signedinteger]:
        """The type of the ``ipiv`` pivot indices."""
        return np.int32

    @property
    def tau_type(self) -> type[np.floating] | Complex:
        """The type of the ``tau`` Householder scalars."""
        return self.value_type

    # ==========================
    # execute()
    # ==========================

    def execute(*args) -> None:
        """
        Executes :attr:`function`. It maps to the :cusolverdx_doc:`cuSOLVERDx C++ execute
        method <api/methods.html>` and can be called only inside a kernel.

        The arguments are those of the C++ ``execute`` of :attr:`function`, in the same
        order (see :ref:`the function table <device-api-cusolver-supported-functions>`):

        - ``info`` and ``ipiv`` are arrays of :attr:`info_type` and :attr:`ipiv_type`
          values.
        - ``lambda`` (``'heev'``, ``'hegv'``) and ``S`` (``'gesvd'``) are arrays of
          :attr:`precision` values.
        - ``workspace`` is an array of :attr:`workspace_size` :attr:`value_type` values.
        - The matrices, vectors and ``tau`` are arrays of :attr:`value_type` values.

        Arrays can be in global or shared memory, or in registers with ``'Thread'``
        execution. The leading dimensions are either all compile-time or all runtime,
        shown here for ``'potrs'``:

        - ``execute(a, b)``: the compile-time leading dimensions.
        - ``execute(a, lda, b, ldb)``: runtime leading dimensions, each passed as an
          integer right after its matrix. Unlike in C++, they cannot be mixed with
          compile-time ones.

        ``'htev'``, ``'bdsvd'`` and ``'gesvd'`` take their vector arrays only when
        :attr:`job` computes vectors into separate arrays, for example
        ``execute(d, e, info)`` or ``execute(d, e, V, info)`` for ``'htev'``. Without
        vectors, ``'htev'`` and ``'bdsvd'`` support only the compile-time leading
        dimensions.

        A call that matches none of these forms fails to compile.
        """
        raise RuntimeError("execute should not be called directly outside of a jitted kernel.")

    # ==========================
    # Private methods
    # ==========================

    def _generate_SOLVER(self, execution_api):
        return generate_SOLVER(
            function=self._function,
            size=self._size,
            precision=self._precision,
            execution=self._execution,
            sm=self._sm,
            arrangement=self.arrangement,  # TODO: remove property when libmathdx supports traits
            transpose_mode=self._transpose_mode,
            side=self._side,
            diag=self._diag,
            fill_mode=self._fill_mode,
            batches_per_block=self.batches_per_block,  # TODO: remove property when libmathdx supports traits
            data_type=self.data_type,  # TODO: remove property when libmathdx supports traits
            leading_dimensions=self.leading_dimensions,  # TODO: remove property when libmathdx supports traits
            block_dim=self._block_dim,
            execution_api=execution_api,
            job=self._job,
            eig_type=self._eig_type,
        )

    def _calculate_default_leading_dimensions(self) -> tuple[int, int, int]:
        """
        Calculates default leading dimensions ``(lda, ldb, ldc)`` from the problem size,
        arrangement and function, matching cuSOLVERDx defaults. 0 marks an unused matrix.
        """

        def calculate_ld(rows, cols, arr):
            return rows if arr == "col_major" else cols

        arr_a, arr_b, arr_c = self.arrangement
        m, n, k = self.size
        job_u, job_vt = self.job if self.job is not None else (None, None)

        ldc = 0

        match self.function:
            case "unmqr":
                lda = calculate_ld(m if self.side == "left" else n, k, arr_a)
                ldb = calculate_ld(m, n, arr_b)
            case "unmlq":
                lda = calculate_ld(k, m if self.side == "left" else n, arr_a)
                ldb = calculate_ld(m, n, arr_b)
            case "trsm":
                assert self.side is not None
                lda = m if self.side == "left" else n
                ldb = calculate_ld(m, n, arr_b)
            case "gtsv_no_pivot":
                lda = m  # ignored
                ldb = calculate_ld(m, k, arr_b)
            case "hegst" | "hegv":
                lda = ldb = m
            case "bdsvd":
                lda = 0 if job_u == "no_vectors" else m
                ldb = 0 if job_vt == "no_vectors" else m
            case "gesvd":
                min_mn = min(m, n)
                skipped_vectors = ("no_vectors", "overwrite_vectors")

                lda = calculate_ld(m, n, arr_a)
                ldb = 0 if job_u in skipped_vectors else calculate_ld(m, m if job_u == "all_vectors" else min_mn, arr_b)
                ldc = 0 if job_vt in skipped_vectors else calculate_ld(n if job_vt == "all_vectors" else min_mn, n, arr_c)
            case _:
                lda = calculate_ld(m, n, arr_a)
                ldb = calculate_ld(max(m, n), k, arr_b)

        return (lda, ldb, ldc)


# ==========================
# Internal traits class
# ==========================


class _SolverTraits:
    def __init__(self, solver: Solver):
        h = solver._generate_SOLVER("compiled_leading_dim")

        try:
            if solver.execution == "Block":
                self.suggested_batches_per_block = int(
                    mathdx.cusolverdx_get_trait_int64(h.descriptor, mathdx.CusolverdxTraitType.SUGGESTED_BATCHES_PER_BLOCK)
                )

                self.suggested_block_dim = tuple(
                    get_int_traits(h.descriptor, mathdx.CusolverdxTraitType.SUGGESTED_BLOCK_DIM, 3)
                )
                self.block_dim = tuple(get_int_traits(h.descriptor, mathdx.CusolverdxTraitType.BLOCK_DIM, 3))

            if _ENABLE_CUSOLVERDX_0_4:
                self.workspace_size = int(
                    mathdx.cusolverdx_get_trait_int64(h.descriptor, mathdx.CusolverdxTraitType.WORKSPACE_SIZE)
                )

        except mathdx.LibMathDxError as e:
            raise RuntimeError(
                "Failed to compile the solver. This may indicate incompatible "
                f"parameter combination. Please refer to the cuSOLVERDx documentation. Details: {e}"
            ) from e


# ==========================
# Compile function
# ==========================


def compile_solver_execute(
    solver: Solver,
    code_type: Any,
    execution_api: str,
) -> tuple[Code, str]:
    """
    Compiles the device function that executes the solver to LTO-IR for the given code
    type.

    The device function wraps the :cusolverdx_doc:`cuSOLVERDx C++ execute method
    <api/methods.html>`. It returns ``void`` and takes the arguments of
    :meth:`Solver.execute` in the same order, each passed as a pointer:

    - Arrays point to ``T``, the C++ type of :attr:`Solver.value_type`, except
      ``lambda`` and ``S``, which point to the C++ type of
      :attr:`Solver.precision`, and ``info`` and ``ipiv``, which point to ``int``.
    - Leading dimensions, present only with ``execution_api='runtime_leading_dim'``,
      point to ``unsigned int``.

    For example, ``'potrs'`` compiles to ``void symbol(T* a, T* b)`` with
    ``'compiled_leading_dim'``, and to
    ``void symbol(T* a, unsigned int* lda, T* b, unsigned int* ldb)`` with
    ``'runtime_leading_dim'``.

    Args:
        solver (Solver): The solver device function to compile.

        code_type (CodeType): The target code type, an instance of
            :py:class:`nvmath.device.CodeType` or a compatible 2-tuple.

        execution_api (str): The execution API, ``'compiled_leading_dim'`` or
            ``'runtime_leading_dim'``.

    Returns:
        A tuple of the compiled :py:class:`nvmath.device.Code` and the ``extern "C"``
        symbol name of the device function.

    .. note::
        The LTO-IR calls into pre-compiled cuSOLVERDx implementations. Link it together
        with the fatbin returned by :func:`get_solver_universal_fatbin`.
    """
    code_type = parse_code_type(code_type)
    check_code_type(code_type, "cuSOLVERDx")

    h = solver._generate_SOLVER(execution_api).descriptor

    try:
        code = generate_code(h, code_type.cc)
    except mathdx.LibMathDxError as e:
        raise RuntimeError(
            "Failed to compile the solver. This may indicate incompatible "
            f"parameter combination. Please refer to the cuSOLVERDx documentation. Details: {e}"
        ) from e

    lto = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)
    symbol = get_str_trait(h, mathdx.CusolverdxTraitType.SYMBOL_NAME)

    return Code(code_type, isa_version, lto), symbol


def get_solver_universal_fatbin() -> bytes:
    """
    Return the universal cuSOLVERDx fatbin.

    The LTO-IR generated by :func:`compile_solver_execute` calls into pre-compiled
    cuSOLVERDx implementations that libmathdx ships in this fatbin, so a third-party
    compiler must link the fatbin together with the LTO-IR. The fatbin is the same for
    every :class:`Solver`, so it needs to be linked only once per program.

    Returns:
        The fatbin as ``bytes``.

    Example::

        solver = Solver(
            function="potrf",
            size=(32, 32),
            precision=np.float32,
            execution="Block",
            fill_mode="lower",
        )
        code, symbol = compile_solver_execute(
            solver, code_type=current_device_lto(), execution_api="compiled_leading_dim"
        )
        # Link both with the third-party compiler or linker (e.g. nvJitLink).
        link_inputs = [code.data, get_solver_universal_fatbin()]
    """
    return _get_universal_fatbin_data()


# ==========================
# Pythonic Adapters
# ==========================

# The adapters forward these properties to the wrapped Solver, so they share its docstrings.
_SOLVER_PROPERTY_DOCSTRING = {
    "size": Solver.size.__doc__,
    "m": Solver.m.__doc__,
    "n": Solver.n.__doc__,
    "k": Solver.k.__doc__,
    "precision": Solver.precision.__doc__,
    "execution": Solver.execution.__doc__,
    "sm": Solver.sm.__doc__,
    "arrangement": Solver.arrangement.__doc__,
    "a_arrangement": Solver.a_arrangement.__doc__,
    "b_arrangement": Solver.b_arrangement.__doc__,
    "batches_per_block": Solver.batches_per_block.__doc__,
    "data_type": Solver.data_type.__doc__,
    "leading_dimensions": Solver.leading_dimensions.__doc__,
    "lda": Solver.lda.__doc__,
    "ldb": Solver.ldb.__doc__,
    "block_dim": Solver.block_dim.__doc__,
    "block_size": Solver.block_size.__doc__,
    "value_type": Solver.value_type.__doc__,
    "info_type": Solver.info_type.__doc__,
    "tau_type": Solver.tau_type.__doc__,
}


def _solver_attribute_groups(cls: type) -> type:
    """Sets the :class:`Solver` attribute sections, restricted to ``cls`` properties."""
    groups = (
        (title, tuple(name for name in names if isinstance(getattr(cls, name, None), property)))
        for title, names in Solver._doc_attribute_groups
    )
    cls._doc_attribute_groups = tuple((title, names) for title, names in groups if names)  # type: ignore[attr-defined]
    return cls


@docstring_decorator(_SOLVER_PROPERTY_DOCSTRING)
class _SolverProperties:
    def __init__(self, source: Solver):
        self._properties_source = source

    @property
    def size(self) -> tuple[int, int, int]:
        """{size}"""
        return self._properties_source.size

    @property
    def m(self) -> int:
        """{m}"""
        return self._properties_source.m

    @property
    def n(self) -> int:
        """{n}"""
        return self._properties_source.n

    @property
    def k(self) -> int:
        """{k}"""
        return self._properties_source.k

    @property
    def precision(self) -> type[np.floating]:
        """{precision}"""
        return self._properties_source.precision

    @property
    def execution(self) -> str:
        """{execution}"""
        return self._properties_source.execution

    @property
    def sm(self) -> ComputeCapability:
        """{sm}"""
        return self._properties_source.sm

    @property
    def arrangement(self) -> tuple[str, str, str]:
        """{arrangement}"""
        return self._properties_source.arrangement

    @property
    def a_arrangement(self) -> str:
        """{a_arrangement}"""
        return self._properties_source.a_arrangement

    @property
    def b_arrangement(self) -> str:
        """{b_arrangement}"""
        return self._properties_source.b_arrangement

    @property
    def batches_per_block(self) -> int | None:
        """{batches_per_block}"""
        return self._properties_source.batches_per_block

    @property
    def _batch_count(self) -> int:
        return self._properties_source._batch_count

    @property
    def data_type(self) -> str:
        """{data_type}"""
        return self._properties_source.data_type

    @property
    def leading_dimensions(self) -> tuple[int, int, int]:
        """{leading_dimensions}"""
        return self._properties_source.leading_dimensions

    @property
    def lda(self) -> int:
        """{lda}"""
        return self._properties_source.lda

    @property
    def ldb(self) -> int:
        """{ldb}"""
        return self._properties_source.ldb

    @property
    def block_dim(self) -> tuple[int, int, int] | None:
        """{block_dim}"""
        return self._properties_source.block_dim

    @property
    def block_size(self) -> int | None:
        """{block_size}"""
        return self._properties_source.block_size

    @property
    def value_type(self) -> type[np.floating] | Complex:
        """{value_type}"""
        return self._properties_source.value_type


@docstring_decorator(_SOLVER_PROPERTY_DOCSTRING)
class _LinearSolverProperties(_SolverProperties):
    def __init__(self, source: Solver):
        super().__init__(source)

    @property
    def info_type(self) -> type[np.signedinteger]:
        """{info_type}"""
        return self._properties_source.info_type

    @property
    def info_shape(self) -> tuple[int]:
        """
        The shape ``(batches_per_block,)`` of the ``info`` array, one status per problem.
        The batch size is 1 with ``'Thread'`` execution.
        """
        return (self._batch_count,)

    @property
    def info_strides(self) -> tuple[int]:
        """The strides of the ``info`` array, in elements."""
        return (1,)

    @property
    def a_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, M, N)`` of the A array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.m, self.n)

    @property
    def b_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, N, K)`` of the B array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.n, self.k)

    def a_strides(self, *, lda: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the A array in elements, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        lda = self.lda if lda is None else lda
        return compute_matrix_strides(self.a_shape[1:], lda, self.a_arrangement)

    def b_strides(self, *, ldb: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the B array in elements, for the compile-time leading dimension or
        for ``ldb`` if given. Works on the host and inside a kernel.
        """
        ldb = self.ldb if ldb is None else ldb
        return compute_matrix_strides(self.b_shape[1:], ldb, self.b_arrangement)

    def a_size(self, *, lda: int | None = None) -> int:
        """
        The number of elements of the A array, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        return self.a_strides(lda=lda)[0] * self.a_shape[0]

    def b_size(self, *, ldb: int | None = None) -> int:
        """
        The number of elements of the B array, for the compile-time leading dimension or
        for ``ldb`` if given. Works on the host and inside a kernel.
        """
        return self.b_strides(ldb=ldb)[0] * self.b_shape[0]


# ==========================
# Cholesky Solver
# ==========================

ADAPTERS_API_LD_DOCSTRING = """
Note: When provided in the constructor, leading dimensions are set at compile-time.
To use runtime leading dimensions (avoiding recompilation for different leading dimensions),
provide the leading dimension parameters directly to the device methods instead.
""".replace("\n", " ")

CHOLESKY_SOLVER_DOCSTRING = SOLVER_DOCSTRING.copy()
del CHOLESKY_SOLVER_DOCSTRING["function"]
del CHOLESKY_SOLVER_DOCSTRING["transpose_mode"]
del CHOLESKY_SOLVER_DOCSTRING["side"]
del CHOLESKY_SOLVER_DOCSTRING["diag"]
del CHOLESKY_SOLVER_DOCSTRING["job"]
del CHOLESKY_SOLVER_DOCSTRING["eig_type"]

CHOLESKY_SOLVER_DOCSTRING["size"] = f"""{SOLVER_DOCSTRING_SIZE_BASE}
``M`` represents the dimension of the square matrix A (``M`` x ``M``) used in factorization, ``N`` must be equal to ``M``.
``K`` represents the number of columns in the right-hand side matrix B
(dimensions ``M`` x ``K``) for the solve operation.""".replace("\n", " ")
CHOLESKY_SOLVER_DOCSTRING["leading_dimensions"] = SOLVER_DOCSTRING["leading_dimensions"] + ADAPTERS_API_LD_DOCSTRING
CHOLESKY_SOLVER_DOCSTRING["fill_mode"] = f"""Indicates which part of matrix A is filled and should be used by function.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_FILL_MODE)}.""".replace("\n", " ")


@_solver_attribute_groups
@docstring_decorator(CHOLESKY_SOLVER_DOCSTRING, skip_missing=False)
class CholeskySolver(_LinearSolverProperties):
    """
    A class that encapsulates Cholesky factorization and solve device functions
    for Hermitian positive definite matrices.

    **Available operations:**

    * factorize: Computes the Cholesky factorization
      A = L @ L^H (lower) or A = U^H @ U (upper),
      where L is a lower triangular matrix and U is an upper triangular matrix.
      The choice depends on the fill_mode parameter.
    * solve: Solves the system Ax = B using a previously computed Cholesky factorization

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * N, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * M, lda, 1)``

    **For matrix B (N x K):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, N, K)``
      with strides ``(ldb * K, 1, ldb)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, N, K)``
      with strides ``(ldb * N, ldb, 1)``

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        fill_mode (str): {fill_mode}

        sm (ComputeCapability): {sm}

        arrangement (Sequence[str], optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimensions (Sequence[int], optional): {leading_dimensions}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

        * :cusolverdx_doc:`factorize <get_started/functions/potrf.html>`
        * :cusolverdx_doc:`solve <get_started/functions/potrs.html>`
    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        fill_mode: str,
        *,
        sm: ComputeCapability | int | None = None,
        arrangement: Sequence[str] | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimensions: Sequence[int] | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        if fill_mode is None:
            raise ValueError("fill_mode must be provided for CholeskySolver")

        def construct(function, block_dim, batches_per_block, leading_dimensions):
            return Solver(
                function=function,
                size=size,
                precision=precision,
                execution=execution,
                sm=sm,
                arrangement=arrangement,
                fill_mode=fill_mode,
                batches_per_block=batches_per_block,
                data_type=data_type,
                leading_dimensions=leading_dimensions,
                block_dim=block_dim,
            )

        self._factorize = construct("potrf", block_dim, batches_per_block, leading_dimensions)
        self._solve = construct(
            "potrs", self._factorize.block_dim, self._factorize.batches_per_block, self._factorize.leading_dimensions
        )

        super().__init__(self._solve)

        if self.m != self.n:
            raise ValueError("A must be a square matrix for CholeskySolver.")

    # ==========================
    # Property methods
    # ==========================

    @property
    def fill_mode(self) -> str:
        """The filled part of the symmetric or Hermitian A. Always set."""
        return self._solve.fill_mode

    # ==========================
    # Device function methods
    # ==========================

    def factorize(self, a: Any, info: Any, lda: int | None = None) -> None:
        """
        Computes the Cholesky factorization of a Hermitian positive definite matrix A.

        This device function computes A = L @ L^H (if fill_mode = ``'lower'``)
        or A = U^H @ U (if fill_mode = ``'upper'``). Uses cuSOLVERDx ``'potrf'``.

        If ``lda`` is provided, uses runtime version with the specified
        leading dimension. If ``lda`` is not provided (``None``),
        uses compile-time version with
        default or constructor-provided leading dimensions.

        For more details, see: :cusolverdx_doc:`get_started/functions/potrf.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the matrix according to the specified
               arrangement and leading dimension (see :class:`CholeskySolver`).
               On entry, contains the Hermitian positive definite matrix.
               On exit, contains the triangular factor L (lower) or U (upper).
            info: Pointer to a 1D array of ``int32``. On exit, ``info[batch_id] = 0``
                  indicates success for that batch, ``info[batch_id] != 0``
                  indicates the matrix is not positive definite.
            lda: Optional runtime leading dimension of matrix A.
                 If not specified, the compile-time ``lda`` is used.
        """
        raise RuntimeError("factorize should not be called directly outside of a jitted kernel.")

    def solve(self, a: Any, b: Any, lda: int | None = None, ldb: int | None = None) -> None:
        """
        Solves a system of linear equations Ax = B using the Cholesky factorization.

        This device function uses the previously computed
        factorization A = L @ L^H (lower) or A = U^H @ U (upper)
        to solve the system. Uses cuSOLVERDx ``'potrs'``.

        If ``lda`` and ``ldb`` are provided, uses
        runtime version with the specified leading dimensions.
        If not provided (``None``), uses
        compile-time version with default or constructor-provided leading dimensions.

        For more details, see: :cusolverdx_doc:`get_started/functions/potrs.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the triangular factor L (lower) or U (upper)
               from the Cholesky factorization, according
               to the specified arrangement
               and leading dimension (see :class:`CholeskySolver`).
            b: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing the
               matrix according to the specified
               arrangement and leading dimension (see :class:`CholeskySolver`).
               The matrix is overwritten in place with the solution matrix x.
            lda: Optional runtime leading dimension of matrix A.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``lda`` is used.
            ldb: Optional runtime leading dimension of matrix B.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``ldb`` is used.
        """
        raise RuntimeError("solve should not be called directly outside of a jitted kernel.")


# ==========================
# LU Solver
# ==========================

LU_SOLVER_DOCSTRING = SOLVER_DOCSTRING.copy()
del LU_SOLVER_DOCSTRING["function"]
del LU_SOLVER_DOCSTRING["fill_mode"]
del LU_SOLVER_DOCSTRING["side"]
del LU_SOLVER_DOCSTRING["diag"]
del LU_SOLVER_DOCSTRING["job"]
del LU_SOLVER_DOCSTRING["eig_type"]

LU_SOLVER_DOCSTRING["size"] = f"""{SOLVER_DOCSTRING_SIZE_BASE}
``M`` and ``N`` represent the dimensions of the matrix A used in factorization.
``K`` represents the number of columns in the right-hand side matrix B (dimensions ``N`` x ``K``) for the ``solve`` operation.
To use :meth:`solve`, ``N`` must be equal to ``M``,
otherwise an exception will be thrown when ``solver.solve()`` is used.""".replace("\n", " ")
LU_SOLVER_DOCSTRING["leading_dimensions"] = SOLVER_DOCSTRING["leading_dimensions"] + ADAPTERS_API_LD_DOCSTRING
LU_SOLVER_DOCSTRING["transpose_mode"] = f"""Transpose mode of matrix A for the solve operation.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_TRANSPOSE_MODE)}.
Defaults to ``'non_transposed'``.""".replace("\n", " ")


@_solver_attribute_groups
@docstring_decorator(LU_SOLVER_DOCSTRING, skip_missing=False)
class LUSolver(_LinearSolverProperties):
    """
    A class that encapsulates cuSOLVERDx LU factorization without pivoting
    and linear solver for general matrices.

    **Available operations:**

    * factorize: Computes the LU factorization A = L @ U,
      where L is a unit lower triangular matrix and U is an upper triangular matrix.
    * solve: Solves the system Ax = B using a previously computed LU factorization.

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * N, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * M, lda, 1)``

    **For matrix B (N x K):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, N, K)``
      with strides ``(ldb * K, 1, ldb)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, N, K)``
      with strides ``(ldb * N, ldb, 1)``

    .. note::
        If a nonsingular matrix A is diagonally dominant, then it is safe to factorize
        without pivoting. If a matrix is not diagonally dominant, then pivoting is usually
        required to ensure numerical stability (see :class:`LUPivotSolver`).

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        sm (ComputeCapability): {sm}

        transpose_mode (str, optional): {transpose_mode}

        arrangement (Sequence[str], optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimensions (Sequence[int], optional): {leading_dimensions}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

          * :cusolverdx_doc:`factorize <get_started/functions/getrf.html>`
          * :cusolverdx_doc:`solve <get_started/functions/getrs.html>`

    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        *,
        sm: ComputeCapability | int | None = None,
        transpose_mode: str = "non_transposed",
        arrangement: Sequence[str] | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimensions: Sequence[int] | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        def construct(function, transpose_mode, block_dim, batches_per_block, leading_dimensions):
            return Solver(
                function=function,
                size=size,
                precision=precision,
                execution=execution,
                sm=sm,
                arrangement=arrangement,
                batches_per_block=batches_per_block,
                data_type=data_type,
                leading_dimensions=leading_dimensions,
                block_dim=block_dim,
                transpose_mode=transpose_mode,
            )

        if transpose_mode is None:
            raise ValueError("transpose_mode must be provided for LUSolver")

        self._factorize = construct("getrf_no_pivot", "non_transposed", block_dim, batches_per_block, leading_dimensions)
        self._transpose_mode = transpose_mode
        self._solve = (
            construct(
                "getrs_no_pivot",
                transpose_mode,
                self._factorize.block_dim,
                self._factorize.batches_per_block,
                self._factorize.leading_dimensions,
            )
            if self._factorize.m == self._factorize.n
            else None
        )

        super().__init__(self._factorize)

    # ==========================
    # Property methods
    # ==========================

    @property
    def transpose_mode(self) -> str:
        """
        The transpose mode of A in :meth:`solve`. :meth:`factorize` always uses
        ``'non_transposed'``.
        """
        return self._transpose_mode

    # ==========================
    # Device function methods
    # ==========================

    def factorize(self, a: Any, info: Any, lda: int | None = None) -> None:
        """
        Computes the LU factorization of a general matrix A without pivoting.

        This device function computes A = L @ U, where L is a unit lower triangular matrix
        and U is an upper triangular matrix. This variant is suitable for diagonally
        dominant matrices or when pivoting is not required.
        Uses cuSOLVERDx ``'getrf_no_pivot'``.

        If ``lda`` is provided, uses runtime version with the specified leading dimension.
        If ``lda`` is not provided (``None``), uses compile-time version with default
        or constructor-provided leading dimensions.

        .. note::
            The ``transpose_mode`` parameter does not affect factorization.
            This operation always treats the input matrix as-is (non-transposed).

        For more details, see: :cusolverdx_doc:`get_started/functions/getrf.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched matrix according to the specified arrangement and leading
               dimension (see :class:`LUSolver`). The matrix is overwritten in place.
               On exit, contains the factors L and U from the factorization A = L @ U.
               The unit diagonal elements of L are not stored.
            info: Pointer to a 1D array of ``int32``.
                  On exit, ``info[batch_id] = 0`` indicates success for that batch,
                  ``info[batch_id] = i > 0`` indicates ``U(i,i)`` is exactly zero,
                  meaning the factorization has been completed but the factor U
                  is singular and division by zero will occur if it is used to solve
                  a system of equations.
            lda: Optional runtime leading dimension of matrix A.
                 If not specified, the compile-time ``lda`` is used.
        """
        raise RuntimeError("factorize should not be called directly outside of a jitted kernel.")

    def solve(self, a: Any, b: Any, lda: int | None = None, ldb: int | None = None) -> None:
        """
        Solves a system of linear equations Ax = B
        using the LU factorization without pivoting.
        The ``a`` operand must be a square matrix (``M == N``),
        otherwise this function will throw an exception.

        This device function uses the previously computed factorization A = L @ U
        to solve the system. Uses cuSOLVERDx ``'getrs_no_pivot'``.

        If ``lda`` and ``ldb`` are provided, uses runtime version with
        the specified leading dimensions. If not provided (``None``),
        uses compile-time version with default or constructor-provided
        leading dimensions.

        .. note::
            The ``transpose_mode`` parameter (set in constructor) determines which
            system is solved: A*x=B (``'non_transposed'``), A^T*x=B (``'transposed'``),
            or A^H*x=B (``'conj_transposed'`` for complex matrices).

        For more details, see: :cusolverdx_doc:`get_started/functions/getrs.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched factors L and U from the LU factorization, according to
               the specified arrangement
               and leading dimension (see :class:`LUSolver`).
               The unit diagonal elements of L are not stored.
               See the :meth:`factorize` documentation for details.
            b: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched matrix according to the specified arrangement and leading
               dimension (see :class:`LUSolver`).
               The matrix is overwritten in place with the solution matrix x.
            lda: Optional runtime leading dimension of matrix A.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``lda`` is used.
            ldb: Optional runtime leading dimension of matrix B.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``ldb`` is used.
        """
        raise RuntimeError("solve should not be called directly outside of a jitted kernel.")


# ==========================
# Triangular Solver
# ==========================

TRIANGULAR_SOLVER_DOCSTRING = SOLVER_DOCSTRING.copy()
del TRIANGULAR_SOLVER_DOCSTRING["function"]
del TRIANGULAR_SOLVER_DOCSTRING["job"]
del TRIANGULAR_SOLVER_DOCSTRING["eig_type"]

TRIANGULAR_SOLVER_DOCSTRING["size"] = f"""{SOLVER_DOCSTRING_SIZE_BASE}
``M`` and ``N`` represent the dimensions of matrices A and B.
When ``side='left'``, A is ``M`` x ``M``, otherwise when ``side='right'``, A is ``N`` x ``N``.
B is always ``M`` x ``N``.""".replace("\n", " ")

TRIANGULAR_SOLVER_DOCSTRING["side"] = f"""Side of matrix A in the triangular solve operation (required for TRSM).
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_SIDE)}.
If ``side='left'``, solves op(A) * X = B where A is ``M`` x ``M``.
If ``side='right'``, solves X * op(A) = B where A is ``N`` x ``N``.""".replace("\n", " ")

TRIANGULAR_SOLVER_DOCSTRING["fill_mode"] = f"""Indicates which part of triangular matrix A is filled and should be used.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_FILL_MODE)}.
For lower fill mode, only the diagonal and lower triangular part of A is processed, the upper part is untouched.
For upper fill mode, only the diagonal and upper triangular part of A is processed, the lower part is untouched.""".replace(
    "\n", " "
)

TRIANGULAR_SOLVER_DOCSTRING["diag"] = f"""Indicates whether the diagonal elements of matrix A are unity or not.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_DIAG)}.
For unit diagonal mode, the diagonal elements of A are unity and are not accessed.
For non-unit diagonal mode, the diagonal elements of A are used in the computation.""".replace("\n", " ")

TRIANGULAR_SOLVER_DOCSTRING["transpose_mode"] = f"""Transpose mode for operation op(A) applied to matrix A.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_TRANSPOSE_MODE)}.
Defaults to ``'non_transposed'``.""".replace("\n", " ")

TRIANGULAR_SOLVER_DOCSTRING["leading_dimensions"] = SOLVER_DOCSTRING["leading_dimensions"] + ADAPTERS_API_LD_DOCSTRING


@_solver_attribute_groups
@docstring_decorator(TRIANGULAR_SOLVER_DOCSTRING, skip_missing=False)
class TriangularSolver(_SolverProperties):
    """
    A class that encapsulates triangular matrix-matrix solve device function (``'trsm'``).

    TRSM (TRiangular Solve for Matrix) solves a triangular linear system
    with multiple right-hand sides:

    * op(A) * X = B (if ``side='left'``)
    * X * op(A) = B (if ``side='right'``)

    where:

    * A is the input batched triangular matrix stored in lower or upper mode
    * B is the batched right-hand side matrix, overwritten by the result X on exit
    * Operation op(A) indicates if matrix A is ``'non_transposed'``,
      ``'transposed'`` (for real data type),
      or ``'conj_transposed'`` (for complex data type)

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (M x M) with ``side='left'``:**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, M)``
      with strides ``(lda * M, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, M)``
      with strides ``(lda * M, lda, 1)``

    **For matrix A (N x N) with ``side='right'``:**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, N, N)``
      with strides ``(lda * N, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, N, N)``
      with strides ``(lda * N, lda, 1)``

    **For matrix B (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(ldb * N, 1, ldb)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(ldb * M, ldb, 1)``

    .. note::
        The TRSM function is temporarily exposed in cuSOLVERDx library
        and will be moved to cuBLASDx library in a future release.

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        side (str): {side}

        fill_mode (str): {fill_mode}

        diag (str): {diag}

        transpose_mode (str, optional): {transpose_mode}

        sm (ComputeCapability): {sm}

        arrangement (Sequence[str], optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimensions (Sequence[int], optional): {leading_dimensions}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

        * :cusolverdx_doc:`trsm <get_started/functions/trsm.html>`
    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        side: str,
        fill_mode: str,
        diag: str,
        transpose_mode: str = "non_transposed",
        *,
        sm: ComputeCapability | int | None = None,
        arrangement: Sequence[str] | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimensions: Sequence[int] | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        self._solve: Solver = Solver(
            function="trsm",
            size=size,
            precision=precision,
            execution=execution,
            sm=sm,
            side=side,
            fill_mode=fill_mode,
            diag=diag,
            transpose_mode=transpose_mode,
            arrangement=arrangement,
            batches_per_block=batches_per_block,
            data_type=data_type,
            leading_dimensions=leading_dimensions,
            block_dim=block_dim,
        )

        super().__init__(self._solve)

        if not isinstance(self._solve.side, str):
            raise ValueError("side must be provided for TriangularSolver")

        if not isinstance(self._solve.fill_mode, str):
            raise ValueError("fill_mode must be provided for TriangularSolver")

        if not isinstance(self._solve.diag, str):
            raise ValueError("diag must be provided for TriangularSolver")

    # ==========================
    # Property methods
    # ==========================

    @property
    def side(self) -> str:
        """The side of A in the solve. Always set."""
        assert self._solve.side is not None
        return self._solve.side

    @property
    def fill_mode(self) -> str:
        """The filled part of the triangular A. Always set."""
        assert self._solve.fill_mode is not None
        return self._solve.fill_mode

    @property
    def diag(self) -> str:
        """Whether the diagonal of A is assumed to be ones. Always set."""
        assert self._solve.diag is not None
        return self._solve.diag

    @property
    def transpose_mode(self) -> str:
        """The transpose mode of A. Defaults to ``'non_transposed'``."""
        assert self._solve.transpose_mode is not None
        return self._solve.transpose_mode

    @property
    def a_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, M, M)`` of the A array for ``'left'`` :attr:`side`,
        ``(batches_per_block, N, N)`` for ``'right'``. The batch size is 1 with ``'Thread'``
        execution.
        """
        dim = self.m if self.side == "left" else self.n
        return (self._batch_count, dim, dim)

    @property
    def b_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, M, N)`` of the B array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.m, self.n)

    def a_strides(self, *, lda: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the A array in elements, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        lda = self.lda if lda is None else lda
        return compute_matrix_strides(self.a_shape[1:], lda, self.a_arrangement)

    def b_strides(self, *, ldb: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the B array in elements, for the compile-time leading dimension or
        for ``ldb`` if given. Works on the host and inside a kernel.
        """
        ldb = self.ldb if ldb is None else ldb
        return compute_matrix_strides(self.b_shape[1:], ldb, self.b_arrangement)

    def a_size(self, *, lda: int | None = None) -> int:
        """
        The number of elements of the A array, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        return self.a_strides(lda=lda)[0] * self.a_shape[0]

    def b_size(self, *, ldb: int | None = None) -> int:
        """
        The number of elements of the B array, for the compile-time leading dimension or
        for ``ldb`` if given. Works on the host and inside a kernel.
        """
        return self.b_strides(ldb=ldb)[0] * self.b_shape[0]

    # ==========================
    # Device function methods
    # ==========================

    def solve(self, a: Any, b: Any, lda: int | None = None, ldb: int | None = None) -> None:
        """
        Solves a triangular linear system with multiple right-hand sides:
            ``op(A) * X = B`` (if ``side='left'``)
            ``X * op(A) = B`` (if ``side='right'``)

        This device function solves a triangular system where A is a triangular matrix.
        Uses cuSOLVERDx ``'trsm'``. The operation is in-place: result X overwrites B.

        If ``lda`` and ``ldb`` are provided, uses runtime version with the
        specified leading dimensions. If not provided (``None``), uses compile-time
        version with default or constructor-provided leading dimensions.

        For more details, see: :cusolverdx_doc:`get_started/functions/trsm.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched triangular matrix according to the specified arrangement
               and leading dimension (see :class:`TriangularSolver`).
               The ``fill_mode`` parameter denotes which
               part of the matrix is used (the other part is ignored).
               For unit diagonal mode (``diag='unit'``),
               diagonal elements are unity and not accessed.
            b: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution),
               storing the batched ``M`` x ``N`` right-hand side
               matrix according to the specified arrangement
               and leading dimension (see :class:`TriangularSolver`).
               The operation is in-place: result X overwrites B.
            lda: Optional runtime leading dimension for matrix A.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``lda`` is used.
            ldb: Optional runtime leading dimension for matrix B.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``ldb`` is used.
        """
        raise RuntimeError("solve should not be called directly outside of a jitted kernel.")


# ==========================
# LU Pivot Solver
# ==========================


@_solver_attribute_groups
@docstring_decorator(LU_SOLVER_DOCSTRING, skip_missing=False)
class LUPivotSolver(_LinearSolverProperties):
    """
    A class that encapsulates cuSOLVERDx LU factorization with partial pivoting
    and linear solver for general matrices.

    **Available operations:**

    * factorize: Computes the LU factorization P @ A = L @ U with partial pivoting,
      where P is a permutation matrix, L is a
      unit lower triangular matrix and U is an upper triangular matrix.
    * solve: Solves the system Ax = B using a previously
      computed LU factorization with partial pivoting

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * N, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * M, lda, 1)``

    **For matrix B (N x K):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, N, K)``
      with strides ``(ldb * K, 1, ldb)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, N, K)``
      with strides ``(ldb * N, ldb, 1)``

    .. note::
        This solver uses partial pivoting for improved numerical stability and is
        suitable for general matrices. If your matrix is diagonally dominant,
        you may consider using :class:`LUSolver` which does not use pivoting
        and may be faster.

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        sm (ComputeCapability): {sm}

        transpose_mode (str, optional): {transpose_mode}

        arrangement (Sequence[str], optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimensions (Sequence[int], optional): {leading_dimensions}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

          * :cusolverdx_doc:`factorize <get_started/functions/getrf.html>`
          * :cusolverdx_doc:`solve <get_started/functions/getrs.html>`

    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        *,
        sm: ComputeCapability | int | None = None,
        transpose_mode: str = "non_transposed",
        arrangement: Sequence[str] | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimensions: Sequence[int] | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        def construct(function, transpose_mode, block_dim, batches_per_block, leading_dimensions):
            return Solver(
                function=function,
                size=size,
                precision=precision,
                execution=execution,
                sm=sm,
                arrangement=arrangement,
                batches_per_block=batches_per_block,
                data_type=data_type,
                leading_dimensions=leading_dimensions,
                block_dim=block_dim,
                transpose_mode=transpose_mode,
            )

        if transpose_mode is None:
            raise ValueError("transpose_mode must be provided for LUPivotSolver")

        self._factorize = construct("getrf_partial_pivot", "non_transposed", block_dim, batches_per_block, leading_dimensions)
        self._solve = (
            construct(
                "getrs_partial_pivot",
                transpose_mode,
                self._factorize.block_dim,
                self._factorize.batches_per_block,
                self._factorize.leading_dimensions,
            )
            if self._factorize.m == self._factorize.n
            else None
        )
        self._transpose_mode = transpose_mode

        super().__init__(self._factorize)

    # ==========================
    # Property methods
    # ==========================

    @property
    def transpose_mode(self) -> str:
        """
        The transpose mode of A in :meth:`solve`. :meth:`factorize` always uses
        ``'non_transposed'``.
        """
        return self._transpose_mode

    @property
    def ipiv_type(self) -> type[np.signedinteger]:
        """The type of the ``ipiv`` pivot indices."""
        return self._factorize.ipiv_type

    @property
    def ipiv_shape(self) -> tuple[int, int]:
        """
        The shape ``(batches_per_block, min(M, N))`` of the ``ipiv`` array. The batch size
        is 1 with ``'Thread'`` execution.
        """
        return (self._batch_count, min(self.m, self.n))

    @property
    def ipiv_strides(self) -> tuple[int, int]:
        """The strides of the ``ipiv`` array, in elements."""
        return (self.ipiv_shape[1], 1)

    @property
    def ipiv_size(self) -> int:
        """The number of elements of the ``ipiv`` array."""
        return self.ipiv_shape[0] * self.ipiv_shape[1]

    # ==========================
    # Device function methods
    # ==========================

    def factorize(self, a: Any, ipiv: Any, info: Any, lda: int | None = None) -> None:
        """
        Computes the LU factorization of a general matrix A with partial pivoting.

        This device function computes P @ A = L @ U, where P is a permutation matrix,
        L is a unit lower triangular matrix and U is an upper triangular matrix.
        This variant uses partial pivoting for improved numerical stability
        and is suitable for general matrices. Uses cuSOLVERDx ``'getrf_partial_pivot'``.

        If ``lda`` is provided, uses runtime version with the specified leading dimension.
        If ``lda`` is not provided (``None``), uses compile-time version with default
        or constructor-provided leading dimensions.

        .. note::
            The ``transpose_mode`` parameter does not affect factorization.
            This operation always treats the input matrix as-is (non-transposed).

        For more details, see: :cusolverdx_doc:`get_started/functions/getrf.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched matrix according to the specified arrangement
               and leading dimension (see :class:`LUPivotSolver`).
               The matrix is overwritten in place.
               On exit, contains the factors L and U from the factorization P @ A = L @ U.
               The unit diagonal elements of L are not stored.
            ipiv: Pointer to a 1D array of ``int32``, storing pivot indices.
                  The array has size min(M, N) for each batch.
                  On exit, ``ipiv[batch_id * min(M, N) + i]`` indicates that row i
                  was interchanged with row ``ipiv[batch_id * min(M, N) + i] - 1``
                  in the batch_id-th batch of A.
            info: Pointer to a 1D array of ``int32``. On exit, ``info[batch_id] = 0``
                  indicates success for that batch, ``info[batch_id] = i > 0``
                  indicates ``U(i,i)`` is exactly zero,
                  meaning the factorization has been completed but the factor U
                  is singular and division by zero will occur if it is used to solve
                  a system of equations.
            lda: Optional runtime leading dimension of matrix A.
                 If not specified, the compile-time ``lda`` is used.
        """
        raise RuntimeError("factorize should not be called directly outside of a jitted kernel.")

    def solve(self, a: Any, ipiv: Any, b: Any, lda: int | None = None, ldb: int | None = None) -> None:
        """
        Solves a system of linear equations Ax = B
        using the LU factorization with partial pivoting.
        The ``a`` operand must be a square matrix (``M == N``),
        otherwise this function will throw an exception.

        This device function uses the previously computed factorization P @ A = L @ U
        to solve the system. Uses cuSOLVERDx ``'getrs_partial_pivot'``.

        If ``lda`` and ``ldb`` are provided, uses runtime version with
        the specified leading dimensions. If not provided (``None``),
        uses compile-time version with default or constructor-provided
        leading dimensions.

        .. note::
            The ``transpose_mode`` parameter (set in constructor) determines which
            system is solved: A*x=B (``'non_transposed'``), A^T*x=B (``'transposed'``),
            or A^H*x=B (``'conj_transposed'`` for complex matrices).

        For more details, see: :cusolverdx_doc:`get_started/functions/getrs.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched factors L and U from the LU factorization with partial
               pivoting, according
               to the specified arrangement
               and leading dimension (see :class:`LUPivotSolver`).
               The unit diagonal elements of L are not stored.
               See the :meth:`factorize` documentation for details.
            ipiv: Pointer to a 1D array of ``int32`` in global or shared memory
                  (or registers with ``'Thread'`` execution) storing pivot indices.
                  The array has size min(M, N) for each batch. The ipiv array should contain
                  the pivot information from the :meth:`factorize` call.
                  ``ipiv[batch_id * min(M, N) + i]`` indicates that row i was interchanged
                  with row ``ipiv[batch_id * min(M, N) + i] - 1``
                  in the batch_id-th batch of A.
            b: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched matrix according to the specified arrangement
               and leading dimension (see :class:`LUPivotSolver`).
               The matrix is overwritten in place with the solution matrix x.
            lda: Optional runtime leading dimension of matrix A.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``lda`` is used.
            ldb: Optional runtime leading dimension of matrix B.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``ldb`` is used.
        """
        raise RuntimeError("solve should not be called directly outside of a jitted kernel.")


# ==========================
# QR/LQ Factorizers Base
# ==========================

ORTOGHONAL_FACTORIZER_DOCSTRING = SOLVER_DOCSTRING.copy()
del ORTOGHONAL_FACTORIZER_DOCSTRING["function"]
del ORTOGHONAL_FACTORIZER_DOCSTRING["fill_mode"]
del ORTOGHONAL_FACTORIZER_DOCSTRING["side"]
del ORTOGHONAL_FACTORIZER_DOCSTRING["diag"]
del ORTOGHONAL_FACTORIZER_DOCSTRING["transpose_mode"]
del ORTOGHONAL_FACTORIZER_DOCSTRING["job"]
del ORTOGHONAL_FACTORIZER_DOCSTRING["eig_type"]

ORTOGHONAL_FACTORIZER_DOCSTRING["size"] = f"""{SOLVER_DOCSTRING_SIZE_BASE}
``M`` and ``N`` represent the dimensions of the matrix A used in factorization.
``K`` is ignored if specified.""".replace("\n", " ")

ORTOGHONAL_FACTORIZER_DOCSTRING["arrangement"] = f"""Storage layout for matrix A.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_ARRANGEMENT)}. Defaults to ``'col_major'``.""".replace("\n", " ")

ORTOGHONAL_FACTORIZER_DOCSTRING["leading_dimension"] = (
    """The leading dimension for input matrix A, or ``None``.
If not provided, it will be automatically deduced from ``size`` and ``arrangement``.""".replace("\n", " ")
    + " "
    + ADAPTERS_API_LD_DOCSTRING
)


@docstring_decorator(_SOLVER_PROPERTY_DOCSTRING)
class _OrthogonalFactorizerProperties:
    def __init__(self, source: Solver):
        self._properties_source = source

    @property
    def size(self) -> tuple[int, int, int]:
        """{size}"""
        return self._properties_source.size

    @property
    def m(self) -> int:
        """{m}"""
        return self._properties_source.m

    @property
    def n(self) -> int:
        """{n}"""
        return self._properties_source.n

    @property
    def precision(self) -> type[np.floating]:
        """{precision}"""
        return self._properties_source.precision

    @property
    def execution(self) -> str:
        """{execution}"""
        return self._properties_source.execution

    @property
    def sm(self) -> ComputeCapability:
        """{sm}"""
        return self._properties_source.sm

    @property
    def a_arrangement(self) -> str:
        """{a_arrangement}"""
        return self._properties_source.a_arrangement

    @property
    def batches_per_block(self) -> int | None:
        """{batches_per_block}"""
        return self._properties_source.batches_per_block

    @property
    def _batch_count(self) -> int:
        return self._properties_source._batch_count

    @property
    def data_type(self) -> str:
        """{data_type}"""
        return self._properties_source.data_type

    @property
    def lda(self) -> int:
        """{lda}"""
        return self._properties_source.lda

    @property
    def block_dim(self) -> tuple[int, int, int] | None:
        """{block_dim}"""
        return self._properties_source.block_dim

    @property
    def block_size(self) -> int | None:
        """{block_size}"""
        return self._properties_source.block_size

    @property
    def value_type(self) -> type[np.floating] | Complex:
        """{value_type}"""
        return self._properties_source.value_type

    @property
    def tau_type(self) -> type[np.floating] | Complex:
        """{tau_type}"""
        return self._properties_source.tau_type

    @property
    def tau_shape(self) -> tuple[int, int]:
        """
        The shape ``(batches_per_block, min(M, N))`` of the ``tau`` array. The batch size is
        1 with ``'Thread'`` execution.
        """
        return (self._batch_count, min(self.m, self.n))

    @property
    def tau_strides(self) -> tuple[int, int]:
        """The strides of the ``tau`` array, in elements."""
        return (self.tau_shape[1], 1)

    @property
    def a_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, M, N)`` of the A array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.m, self.n)

    def a_strides(self, *, lda: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the A array in elements, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        lda = self.lda if lda is None else lda
        return compute_matrix_strides(self.a_shape[1:], lda, self.a_arrangement)

    def a_size(self, *, lda: int | None = None) -> int:
        """
        The number of elements of the A array, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        return self.a_strides(lda=lda)[0] * self.a_shape[0]

    @property
    def tau_size(self) -> int:
        """The number of elements of the ``tau`` array."""
        return self.tau_shape[0] * self.tau_shape[1]


# ==========================
# QR Factorize
# ==========================


@_solver_attribute_groups
@docstring_decorator(ORTOGHONAL_FACTORIZER_DOCSTRING, skip_missing=False)
class QRFactorize(_OrthogonalFactorizerProperties):
    """
    A class that encapsulates QR orthogonal factorization device function
    for general matrices using Householder reflections.

    **Available operation:**

    * factorize: Computes the QR factorization A = Q @ R,
      where Q is a unitary M x M matrix
      and R is an upper triangular matrix (if M >= N)
      or upper trapezoidal matrix (if M < N).

    The factorization uses Householder reflection transformations and does not explicitly
    form the unitary matrix Q. Instead, Q is represented as a product of Householder vectors
    stored in the input matrix A along with the tau array.

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * N, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * M, lda, 1)``

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        sm (ComputeCapability): {sm}

        arrangement (str, optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimension (int, optional): {leading_dimension}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

        * :cusolverdx_doc:`factorize (geqrf) <get_started/functions/geqrf.html>`
    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        *,
        sm: ComputeCapability | int | None = None,
        arrangement: str | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimension: int | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        self._factorize = Solver(
            function="geqrf",
            size=size,
            precision=precision,
            execution=execution,
            sm=sm,
            arrangement=(arrangement,) if arrangement is not None else None,
            batches_per_block=batches_per_block,
            data_type=data_type,
            leading_dimensions=(leading_dimension,) if leading_dimension is not None else None,
            block_dim=block_dim,
        )
        super().__init__(self._factorize)

    # ==========================
    # Device function methods
    # ==========================

    def factorize(self, a: Any, tau: Any, lda: int | None = None) -> None:
        """
        Computes the QR factorization of a general matrix A using Householder reflections.

        This device function computes A = Q @ R, where Q is a unitary M x M matrix
        and R is an upper triangular matrix (if M >= N)
        or upper trapezoidal matrix (if M < N).
        Uses cuSOLVERDx ``'geqrf'``.

        If ``lda`` is provided, uses runtime version with the
        specified leading dimension. If ``lda`` is not provided (``None``),
        uses compile-time version with
        default or constructor-provided leading dimensions.

        Matrix Q is not explicitly formed. Instead, Q is represented as a product of
        min(M, N) Householder vectors: Q = H(0) * H(1) * ... * H(min(M, N) - 1).

        Each Householder vector has the form H(i) = I - tau[i] * v * v^H, where:

        * v is a vector of size M for each batch
        * v[0:i] = 0, v[i] = 1
        * v[i+1:M] is stored on exit in A[i+1:M, i]

        For more details, see: :cusolverdx_doc:`get_started/functions/geqrf.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched matrix according
               to the specified arrangement
               and leading dimension (see :class:`QRFactorize`).
               The matrix is overwritten in place.
               On exit, the upper triangular or upper trapezoidal part (including diagonal)
               contains the matrix R. The elements below the diagonal, with the array tau,
               represent the unitary matrix Q as a product of Householder vectors.
            tau: Pointer to a 1D array of size min(M, N) for each batch.
                 Contains the scalar factors of the Householder reflections.
                 The tau array, together with the Householder vectors stored in A,
                 defines the unitary matrix Q.
            lda: Optional runtime leading dimension of matrix A.
                 If not specified, the compile-time ``lda`` is used.
        """
        raise RuntimeError("factorize should not be called directly outside of a jitted kernel.")


# ==========================
# LQ Factorize
# ==========================


@_solver_attribute_groups
@docstring_decorator(ORTOGHONAL_FACTORIZER_DOCSTRING, skip_missing=False)
class LQFactorize(_OrthogonalFactorizerProperties):
    """
    A class that encapsulates LQ orthogonal factorization device function
    for general matrices using Householder reflections.

    **Available operation:**

    * factorize: Computes the LQ factorization A = L @ Q,
      where L is a lower triangular matrix (if M <= N)
      or lower trapezoidal matrix (if M > N)
      and Q is a unitary N x N matrix.

    The factorization uses Householder reflection transformations and does not explicitly
    form the unitary matrix Q. Instead, Q is represented as a product of Householder vectors
    stored in the input matrix A along with the tau array.

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * N, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * M, lda, 1)``

    .. note::
        The LQ factorization is essentially equivalent to the
        QR factorization of A^T (or A^H for complex types).

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        sm (ComputeCapability): {sm}

        arrangement (str, optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimension (int, optional): {leading_dimension}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

        * :cusolverdx_doc:`factorize (gelqf) <get_started/functions/gelqf.html>`
    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        *,
        sm: ComputeCapability | int | None = None,
        arrangement: str | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimension: int | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        self._factorize = Solver(
            function="gelqf",
            size=size,
            precision=precision,
            execution=execution,
            sm=sm,
            arrangement=(arrangement,) if arrangement is not None else None,
            batches_per_block=batches_per_block,
            data_type=data_type,
            leading_dimensions=(leading_dimension,) if leading_dimension is not None else None,
            block_dim=block_dim,
        )
        super().__init__(self._factorize)

    # ==========================
    # Device function methods
    # ==========================

    def factorize(self, a: Any, tau: Any, lda: int | None = None) -> None:
        """
        Computes the LQ factorization of a general matrix A using Householder reflections.

        This device function computes A = L @ Q, where L is a lower triangular matrix
        (if M <= N) or lower trapezoidal matrix (if M > N),
        and Q is a unitary N x N matrix.
        Uses cuSOLVERDx ``'gelqf'``.

        If ``lda`` is provided, uses runtime version with the
        specified leading dimension. If ``lda`` is not provided (``None``),
        uses compile-time version with
        default or constructor-provided leading dimensions.

        The LQ factorization is essentially the same as the QR factorization of A^T
        (or A^H for complex data types).

        Matrix Q is not explicitly formed. Instead, Q is represented as a product of
        min(M, N) Householder vectors: Q = H(min(M, N) - 1)^H * ... * H(1)^H * H(0)^H.

        Each Householder vector has the form H(i) = I - tau[i] * v * v^H, where:

        * v is a vector of size N for each batch
        * v[0:i] = 0, v[i] = 1
        * conjugate(v[i+1:N]) is stored on exit in A[i, i+1:N]

        For more details, see: :cusolverdx_doc:`get_started/functions/gelqf.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched M x N matrix according
               to the specified arrangement
               and leading dimension (see :class:`LQFactorize`).
               The matrix is overwritten in place.
               On exit, the lower triangular or lower trapezoidal part (including diagonal)
               contains the matrix L. The elements above the diagonal, with the array tau,
               represent the unitary matrix Q as a product of Householder vectors.
            tau: Pointer to a 1D array of size min(M, N) for each batch.
                 Contains the scalar factors of the Householder reflections.
                 The tau array, together with the Householder vectors stored in A,
                 defines the unitary matrix Q.
            lda: Optional runtime leading dimension of matrix A.
                 If not specified, the compile-time ``lda`` is used.
        """
        raise RuntimeError("factorize should not be called directly outside of a jitted kernel.")


# ==========================
# QR Multiplier (UNMQR)
# ==========================

QR_MULTIPLIER_DOCSTRING = SOLVER_DOCSTRING.copy()
del QR_MULTIPLIER_DOCSTRING["function"]
del QR_MULTIPLIER_DOCSTRING["fill_mode"]
del QR_MULTIPLIER_DOCSTRING["diag"]
del QR_MULTIPLIER_DOCSTRING["job"]
del QR_MULTIPLIER_DOCSTRING["eig_type"]

QR_MULTIPLIER_DOCSTRING["size"] = f"""{SOLVER_DOCSTRING_SIZE_BASE}
``M`` and ``N`` represent the dimensions of matrix C.
``K`` represents the number of Householder reflections from the QR factorization.
If ``side='left'``, then ``K <= M`` and A is ``M`` x ``K``.
If ``side='right'``, then ``K <= N`` and A is ``N`` x ``K``.""".replace("\n", " ")

QR_MULTIPLIER_DOCSTRING["side"] = f"""Side of matrix Q in the multiplication operation.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_SIDE)}.
If ``side='left'``, computes op(Q) * C where Q is ``M`` x ``M``.
If ``side='right'``, computes C * op(Q) where Q is ``N`` x ``N``.""".replace("\n", " ")

QR_MULTIPLIER_DOCSTRING["transpose_mode"] = f"""Transpose mode for operation op(Q) applied to matrix Q.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_TRANSPOSE_MODE)}.
Defaults to ``'non_transposed'``.""".replace("\n", " ")

QR_MULTIPLIER_DOCSTRING["arrangement"] = f"""Storage layout for matrices A and C, specified as a sequence of 1-2 elements
``(arr_A, arr_C)``. Each element can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_ARRANGEMENT)}.
An omitted ``arr_C`` defaults to ``arr_A``.
Defaults to ``("col_major", "col_major")``.""".replace("\n", " ")

QR_MULTIPLIER_DOCSTRING["leading_dimensions"] = (
    """The leading dimensions for matrices A and C,
specified as a sequence of 1-2 elements (``lda``, ``ldc``) or ``None``. As in cuSOLVERDx, C uses the
second element, which the :attr:`ldb` property returns. An omitted ``ldc`` defaults to ``lda``.
If not provided, it will be automatically deduced from ``size`` and ``arrangement``.""".replace("\n", " ")
    + ADAPTERS_API_LD_DOCSTRING
)


@_solver_attribute_groups
@docstring_decorator(QR_MULTIPLIER_DOCSTRING, skip_missing=False)
class QRMultiply(_SolverProperties):
    """
    A class that encapsulates the multiplication of a matrix C by the unitary matrix Q
    from a QR factorization (UNMQR operation).

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (containing Householder vectors):**

    * If ``side='left'``: A is ``M`` x ``K``
    * If ``side='right'``: A is ``N`` x ``K``
    * **Column-major arrangement**: Matrix shape ``(batches_per_block, rows, K)``
      with strides ``(lda * K, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, rows, K)``
      with strides ``(lda * rows, lda, 1)``

    **For matrix C (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(ldc * N, 1, ldc)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(ldc * M, ldc, 1)``

    ``ldc`` is the second element of ``leading_dimensions``, or the ``ldc`` argument of
    :meth:`multiply`.

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        side (str): {side}

        sm (ComputeCapability): {sm}

        transpose_mode (str, optional): {transpose_mode}

        arrangement (Sequence[str], optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimensions (Sequence[int], optional): {leading_dimensions}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

        * :cusolverdx_doc:`unmqr <get_started/functions/unmqr.html>`
    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        side: str,
        *,
        sm: ComputeCapability | int | None = None,
        transpose_mode: str = "non_transposed",
        arrangement: Sequence[str] | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimensions: Sequence[int] | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        self._multiply: Solver = Solver(
            function="unmqr",
            size=size,
            precision=precision,
            execution=execution,
            sm=sm,
            side=side,
            transpose_mode=transpose_mode,
            arrangement=arrangement,
            batches_per_block=batches_per_block,
            data_type=data_type,
            leading_dimensions=leading_dimensions,
            block_dim=block_dim,
        )

        super().__init__(self._multiply)

        if not isinstance(self._multiply.transpose_mode, str):
            raise ValueError("transpose_mode must be provided for QRMultiply")

        if not isinstance(self._multiply.side, str):
            raise ValueError("side must be provided for QRMultiply")

    # ==========================
    # Property methods
    # ==========================

    @property
    def side(self) -> str:
        """The side of Q in the multiplication. Always set."""
        assert self._multiply.side is not None
        return self._multiply.side

    @property
    def transpose_mode(self) -> str:
        """The transpose mode of Q. Defaults to ``'non_transposed'``."""
        assert self._multiply.transpose_mode is not None
        return self._multiply.transpose_mode

    @property
    def arrangement(self) -> tuple[str, str, str]:
        """
        The arrangements of A and C. C is the second element, as in cuSOLVERDx. The third
        is unused.
        """
        return self._multiply.arrangement

    @property
    def b_arrangement(self) -> str:
        """The arrangement of C, which takes the place of B as in cuSOLVERDx."""
        return self._multiply.b_arrangement

    @property
    def leading_dimensions(self) -> tuple[int, int, int]:
        """
        The leading dimensions of A and C. C is the second element, as in cuSOLVERDx. The
        third is unused.
        """
        return self._multiply.leading_dimensions

    @property
    def ldb(self) -> int:
        """The leading dimension of C, which takes the place of B as in cuSOLVERDx."""
        return self._multiply.ldb

    @property
    def tau_type(self) -> type[np.floating] | Complex:
        """The type of the ``tau`` Householder scalars."""
        return self.value_type

    @property
    def tau_shape(self) -> tuple[int, int]:
        """
        The shape ``(batches_per_block, K)`` of the ``tau`` array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.k)

    @property
    def tau_strides(self) -> tuple[int, int]:
        """The strides of the ``tau`` array, in elements."""
        return (self.tau_shape[1], 1)

    @property
    def a_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, M, K)`` of the A array for ``'left'`` :attr:`side`,
        ``(batches_per_block, N, K)`` for ``'right'``. The batch size is 1 with ``'Thread'``
        execution.
        """
        rows = self.m if self.side == "left" else self.n
        return (self._batch_count, rows, self.k)

    @property
    def c_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, M, N)`` of the C array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.m, self.n)

    def a_strides(self, *, lda: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the A array in elements, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        lda = self.lda if lda is None else lda
        return compute_matrix_strides(self.a_shape[1:], lda, self.a_arrangement)

    def c_strides(self, *, ldc: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the C array in elements, for the compile-time leading dimension
        (:attr:`ldb`) or for ``ldc`` if given. Works on the host and inside a kernel.
        """
        ldc = self.ldb if ldc is None else ldc
        return compute_matrix_strides(self.c_shape[1:], ldc, self.b_arrangement)

    def a_size(self, *, lda: int | None = None) -> int:
        """
        The number of elements of the A array, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        return self.a_strides(lda=lda)[0] * self.a_shape[0]

    def c_size(self, *, ldc: int | None = None) -> int:
        """
        The number of elements of the C array, for the compile-time leading dimension
        (:attr:`ldb`) or for ``ldc`` if given. Works on the host and inside a kernel.
        """
        return self.c_strides(ldc=ldc)[0] * self.c_shape[0]

    @property
    def tau_size(self) -> int:
        """The number of elements of the ``tau`` array."""
        return self.tau_shape[0] * self.tau_shape[1]

    # ==========================
    # Device function methods
    # ==========================

    def multiply(self, a: Any, tau: Any, c: Any, lda: int | None = None, ldc: int | None = None) -> None:
        """
        Multiplies matrix C by the unitary matrix Q from a QR factorization.

        This device function computes:
            ``op(Q) * C`` (if ``side='left'``)
            ``C * op(Q)`` (if ``side='right'``)

        where Q is the unitary matrix from the QR factorization, represented
        by Householder vectors stored in A and the tau array.
        Uses cuSOLVERDx ``'unmqr'``. The result overwrites matrix C.

        If ``lda`` and ``ldc`` are provided, uses runtime version with the
        specified leading dimensions. If not provided (``None``), uses compile-time
        version with default or constructor-provided leading dimensions.

        For more details, see: :cusolverdx_doc:`get_started/functions/unmqr.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched matrix containing Householder vectors from the QR
               factorization, according to the specified
               arrangement and leading dimension (see :class:`QRMultiply`).
               The elements below the diagonal of A, with the array tau, represent the
               unitary matrix Q as a product of Householder reflections.
               If ``side='left'``, A is ``M`` x ``K``.
               If ``side='right'``, A is ``N`` x ``K``.
            tau: Pointer to a 1D array of size K for each batch, containing the scalar
                 factors of the Householder reflections from the QR factorization.
                 The tau array, together with the Householder vectors in A, defines Q.
            c: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution),
               storing the batched ``M`` x ``N`` matrix
               according to the specified arrangement
               and leading dimension (see :class:`QRMultiply`).
               The operation is in-place: result overwrites C.
            lda: Optional runtime leading dimension for matrix A.
                 The ``lda`` and ``ldc`` must be specified together.
                 If not specified, the compile-time ``lda`` is used.
            ldc: Optional runtime leading dimension for matrix C.
                 The ``lda`` and ``ldc`` must be specified together.
                 If not specified, the compile-time ``ldc`` is used.
        """
        raise RuntimeError("multiply should not be called directly outside of a jitted kernel.")


# ==========================
# LQ Multiplier (UNMLQ)
# ==========================

LQ_MULTIPLIER_DOCSTRING = SOLVER_DOCSTRING.copy()
del LQ_MULTIPLIER_DOCSTRING["function"]
del LQ_MULTIPLIER_DOCSTRING["fill_mode"]
del LQ_MULTIPLIER_DOCSTRING["diag"]
del LQ_MULTIPLIER_DOCSTRING["job"]
del LQ_MULTIPLIER_DOCSTRING["eig_type"]

LQ_MULTIPLIER_DOCSTRING["size"] = f"""{SOLVER_DOCSTRING_SIZE_BASE}
``M`` and ``N`` represent the dimensions of matrix C.
``K`` represents the number of Householder reflections from the LQ factorization.
If ``side='left'``, then ``K <= M`` and A is ``K`` x ``M``.
If ``side='right'``, then ``K <= N`` and A is ``K`` x ``N``.""".replace("\n", " ")

LQ_MULTIPLIER_DOCSTRING["side"] = f"""Side of matrix Q in the multiplication operation.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_SIDE)}.
If ``side='left'``, computes op(Q) * C where Q is ``M`` x ``M``.
If ``side='right'``, computes C * op(Q) where Q is ``N`` x ``N``.""".replace("\n", " ")

LQ_MULTIPLIER_DOCSTRING["transpose_mode"] = f"""Transpose mode for operation op(Q) applied to matrix Q.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_TRANSPOSE_MODE)}.
Defaults to ``'non_transposed'``.""".replace("\n", " ")

LQ_MULTIPLIER_DOCSTRING["arrangement"] = QR_MULTIPLIER_DOCSTRING["arrangement"]

LQ_MULTIPLIER_DOCSTRING["leading_dimensions"] = QR_MULTIPLIER_DOCSTRING["leading_dimensions"]


@_solver_attribute_groups
@docstring_decorator(LQ_MULTIPLIER_DOCSTRING, skip_missing=False)
class LQMultiply(_SolverProperties):
    """
    A class that encapsulates the multiplication of a matrix C by the unitary matrix Q
    from an LQ factorization (UNMLQ operation).

    **Memory Layout Requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (containing Householder vectors):**

    * If ``side='left'``: A is ``K`` x ``M``
    * If ``side='right'``: A is ``K`` x ``N``
    * **Column-major arrangement**: Matrix shape ``(batches_per_block, K, cols)``
      with strides ``(lda * cols, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, K, cols)``
      with strides ``(lda * K, lda, 1)``

    **For matrix C (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(ldc * N, 1, ldc)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(ldc * M, ldc, 1)``

    ``ldc`` is the second element of ``leading_dimensions``, or the ``ldc`` argument of
    :meth:`multiply`.

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        side (str): {side}

        sm (ComputeCapability): {sm}

        transpose_mode (str, optional): {transpose_mode}

        arrangement (Sequence[str], optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimensions (Sequence[int], optional): {leading_dimensions}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

        * :cusolverdx_doc:`unmlq <get_started/functions/unmlq.html>`
    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        side: str,
        *,
        sm: ComputeCapability | int | None = None,
        transpose_mode: str = "non_transposed",
        arrangement: Sequence[str] | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimensions: Sequence[int] | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        self._multiply: Solver = Solver(
            function="unmlq",
            size=size,
            precision=precision,
            execution=execution,
            sm=sm,
            side=side,
            transpose_mode=transpose_mode,
            arrangement=arrangement,
            batches_per_block=batches_per_block,
            data_type=data_type,
            leading_dimensions=leading_dimensions,
            block_dim=block_dim,
        )

        super().__init__(self._multiply)

        if not isinstance(self._multiply.transpose_mode, str):
            raise ValueError("transpose_mode must be provided for LQMultiply")

        if not isinstance(self._multiply.side, str):
            raise ValueError("side must be provided for LQMultiply")

    # ==========================
    # Property methods
    # ==========================

    @property
    def side(self) -> str:
        """The side of Q in the multiplication. Always set."""
        assert self._multiply.side is not None
        return self._multiply.side

    @property
    def transpose_mode(self) -> str:
        """The transpose mode of Q. Defaults to ``'non_transposed'``."""
        assert self._multiply.transpose_mode is not None
        return self._multiply.transpose_mode

    @property
    def arrangement(self) -> tuple[str, str, str]:
        """
        The arrangements of A and C. C is the second element, as in cuSOLVERDx. The third
        is unused.
        """
        return self._multiply.arrangement

    @property
    def b_arrangement(self) -> str:
        """The arrangement of C, which takes the place of B as in cuSOLVERDx."""
        return self._multiply.b_arrangement

    @property
    def leading_dimensions(self) -> tuple[int, int, int]:
        """
        The leading dimensions of A and C. C is the second element, as in cuSOLVERDx. The
        third is unused.
        """
        return self._multiply.leading_dimensions

    @property
    def ldb(self) -> int:
        """The leading dimension of C, which takes the place of B as in cuSOLVERDx."""
        return self._multiply.ldb

    @property
    def tau_type(self) -> type[np.floating] | Complex:
        """The type of the ``tau`` Householder scalars."""
        return self.value_type

    @property
    def tau_shape(self) -> tuple[int, int]:
        """
        The shape ``(batches_per_block, K)`` of the ``tau`` array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.k)

    @property
    def tau_strides(self) -> tuple[int, int]:
        """The strides of the ``tau`` array, in elements."""
        return (self.tau_shape[1], 1)

    @property
    def a_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, K, M)`` of the A array for ``'left'`` :attr:`side`,
        ``(batches_per_block, K, N)`` for ``'right'``. The batch size is 1 with ``'Thread'``
        execution.
        """
        cols = self.m if self.side == "left" else self.n
        return (self._batch_count, self.k, cols)

    @property
    def c_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, M, N)`` of the C array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.m, self.n)

    def a_strides(self, *, lda: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the A array in elements, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        lda = self.lda if lda is None else lda
        return compute_matrix_strides(self.a_shape[1:], lda, self.a_arrangement)

    def c_strides(self, *, ldc: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the C array in elements, for the compile-time leading dimension
        (:attr:`ldb`) or for ``ldc`` if given. Works on the host and inside a kernel.
        """
        ldc = self.ldb if ldc is None else ldc
        return compute_matrix_strides(self.c_shape[1:], ldc, self.b_arrangement)

    def a_size(self, *, lda: int | None = None) -> int:
        """
        The number of elements of the A array, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        return self.a_strides(lda=lda)[0] * self.a_shape[0]

    def c_size(self, *, ldc: int | None = None) -> int:
        """
        The number of elements of the C array, for the compile-time leading dimension
        (:attr:`ldb`) or for ``ldc`` if given. Works on the host and inside a kernel.
        """
        return self.c_strides(ldc=ldc)[0] * self.c_shape[0]

    @property
    def tau_size(self) -> int:
        """The number of elements of the ``tau`` array."""
        return self.tau_shape[0] * self.tau_shape[1]

    # ==========================
    # Device function methods
    # ==========================

    def multiply(self, a: Any, tau: Any, c: Any, lda: int | None = None, ldc: int | None = None) -> None:
        """
        Multiplies matrix C by the unitary matrix Q from an LQ factorization.

        This device function computes:
            ``op(Q) * C`` (if ``side='left'``)
            ``C * op(Q)`` (if ``side='right'``)

        where Q is the unitary matrix from the LQ factorization, represented
        by Householder vectors stored in A and the tau array.
        Uses cuSOLVERDx ``'unmlq'``. The result overwrites matrix C.

        If ``lda`` and ``ldc`` are provided, uses runtime version with the
        specified leading dimensions. If not provided (``None``), uses compile-time
        version with default or constructor-provided leading dimensions.

        For more details, see: :cusolverdx_doc:`get_started/functions/unmlq.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched matrix containing Householder vectors from the LQ
               factorization, according to the specified
               arrangement and leading dimension (see :class:`LQMultiply`).
               The elements above the diagonal of A, with the array tau, represent the
               unitary matrix Q as a product of Householder reflections.
               If ``side='left'``, A is ``K`` x ``M``.
               If ``side='right'``, A is ``K`` x ``N``.
            tau: Pointer to a 1D array of size K for each batch, containing the scalar
                 factors of the Householder reflections from the LQ factorization.
                 The tau array, together with the Householder vectors in A, defines Q.
            c: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution),
               storing the batched ``M`` x ``N`` matrix
               according to the specified arrangement
               and leading dimension (see :class:`LQMultiply`).
               The operation is in-place: result overwrites C.
            lda: Optional runtime leading dimension for matrix A.
                 The ``lda`` and ``ldc`` must be specified together.
                 If not specified, the compile-time ``lda`` is used.
            ldc: Optional runtime leading dimension for matrix C.
                 The ``lda`` and ``ldc`` must be specified together.
                 If not specified, the compile-time ``ldc`` is used.
        """
        raise RuntimeError("multiply should not be called directly outside of a jitted kernel.")


# ==========================
# Least Squares Solver
# ==========================

LEAST_SQUARES_SOLVER_DOCSTRING = SOLVER_DOCSTRING.copy()
del LEAST_SQUARES_SOLVER_DOCSTRING["function"]
del LEAST_SQUARES_SOLVER_DOCSTRING["fill_mode"]
del LEAST_SQUARES_SOLVER_DOCSTRING["side"]
del LEAST_SQUARES_SOLVER_DOCSTRING["diag"]

LEAST_SQUARES_SOLVER_DOCSTRING["size"] = f"""{SOLVER_DOCSTRING_SIZE_BASE}
``M`` and ``N`` represent the dimensions of matrix A (``M`` x ``N``).
``K`` represents the number of columns in the right-hand side matrix B.""".replace("\n", " ")

LEAST_SQUARES_SOLVER_DOCSTRING["transpose_mode"] = f"""Transpose mode for operation op(A) applied to matrix A.
Can be one of: {", ".join(f"``'{v}'``" for v in ALLOWED_TRANSPOSE_MODE)}.
Defaults to ``'non_transposed'``.""".replace("\n", " ")

LEAST_SQUARES_SOLVER_DOCSTRING["leading_dimensions"] = SOLVER_DOCSTRING["leading_dimensions"] + ADAPTERS_API_LD_DOCSTRING


@_solver_attribute_groups
@docstring_decorator(LEAST_SQUARES_SOLVER_DOCSTRING, skip_missing=False)
class LeastSquaresSolver(_SolverProperties):
    """
    A class that encapsulates least squares solver device function (``'gels'``).
    GELS (GEneral Least Squares) solves overdetermined
    or underdetermined least squares problems:

    .. math::
       \\min \\| op(A) * X - B \\|_2

    using the QR or LQ factorization of A, and overwriting B with the solution X.

    **Memory layout requirements:**

    Matrices can be stored in global or shared memory (recommended for performance),
    or, with ``'Thread'`` execution, also in registers, according
    to their arrangement and leading dimension (ld).
    With ``'Thread'`` execution, each thread operates on a single problem,
    so the leading batch dimension of the shapes below is 1:

    **For matrix A (M x N):**

    * **Column-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * N, 1, lda)``
    * **Row-major arrangement**: Matrix shape ``(batches_per_block, M, N)``
      with strides ``(lda * M, lda, 1)``

    **Matrix B and X** are stored in the same buffer (B is overwritten by X in place).
    The buffer has shape ``(batches_per_block, max(M, N), K)``. The second leading
    dimension ``ldb`` refers to this shared B/X buffer
    and must satisfy ``ldb >= max(M, N)``.
    Logical shapes differ by :attr:`transpose_mode`.
    Use :attr:`b_shape` and :attr:`x_shape` for B and X.

    **Matrix B** (right-hand side):

    * **Logical shape**: :attr:`b_shape` - ``(batches_per_block, M, K)`` if non-transposed,
      ``(batches_per_block, N, K)`` if transposed.
    * **Column-major arrangement**: strides ``(ldb * K, 1, ldb)``.
    * **Row-major arrangement**: strides ``(ldb * max(M, N), ldb, 1)``.

    **Matrix X** (solution):

    * **Logical shape**: :attr:`x_shape` - ``(batches_per_block, N, K)`` if non-transposed,
      ``(batches_per_block, M, K)`` if transposed.
    * **Column-major arrangement**: strides ``(ldb * K, 1, ldb)``.
    * **Row-major arrangement**: strides ``(ldb * max(M, N), ldb, 1)``.

    .. note::
        GELS is an in-place function. Matrix A is overwritten by the QR or LQ factorization,
        and matrix B is overwritten by the solution X. Both B and X use the single buffer
        of shape ``(max(M, N), K)`` per batch.

    Args:
        size (Sequence[int]): {size}

        precision (type[np.floating]): {precision}

        execution (str): {execution}

        sm (ComputeCapability): {sm}

        transpose_mode (str, optional): {transpose_mode}

        arrangement (Sequence[str], optional): {arrangement}

        batches_per_block (int | Literal["suggested"], optional): {batches_per_block}

        data_type (str, optional): {data_type}

        leading_dimensions (Sequence[int], optional): {leading_dimensions}

        block_dim (Sequence[int] | Literal["suggested"], optional): {block_dim}

    See Also:
        For further details, please refer to the cuSOLVERDx documentation:

        * :cusolverdx_doc:`gels <get_started/functions/gels.html>`
    """

    # ==========================
    # Constructor
    # ==========================

    def __init__(
        self,
        size: Sequence[int],
        precision: type[np.floating],
        execution: str,
        *,
        sm: ComputeCapability | int | None = None,
        transpose_mode: str = "non_transposed",
        arrangement: Sequence[str] | None = None,
        batches_per_block: int | Literal["suggested"] | None = None,
        data_type: str | None = None,
        leading_dimensions: Sequence[int] | None = None,
        block_dim: Sequence[int] | Literal["suggested"] | None = None,
    ):
        self._solve: Solver = Solver(
            function="gels",
            size=size,
            precision=precision,
            execution=execution,
            sm=sm,
            transpose_mode=transpose_mode,
            arrangement=arrangement,
            batches_per_block=batches_per_block,
            data_type=data_type,
            leading_dimensions=leading_dimensions,
            block_dim=block_dim,
        )

        super().__init__(self._solve)

    # ==========================
    # Property methods
    # ==========================

    @property
    def transpose_mode(self) -> str:
        """The transpose mode of A. Defaults to ``'non_transposed'``."""
        assert self._solve.transpose_mode is not None
        return self._solve.transpose_mode

    @property
    def ldb(self) -> int:
        """The leading dimension of the array shared by B and X."""
        return self._solve.ldb

    @property
    def tau_type(self) -> type[np.floating] | Complex:
        """The type of the ``tau`` Householder scalars."""
        return self._solve.tau_type

    @property
    def tau_shape(self) -> tuple[int, int]:
        """
        The shape ``(batches_per_block, min(M, N))`` of the ``tau`` array. The batch size is
        1 with ``'Thread'`` execution.
        """
        return (self._batch_count, min(self.m, self.n))

    @property
    def tau_strides(self) -> tuple[int, int]:
        """The strides of the ``tau`` array, in elements."""
        return (self.tau_shape[1], 1)

    @property
    def a_shape(self) -> tuple[int, int, int]:
        """
        The shape ``(batches_per_block, M, N)`` of the A array. The batch size is 1 with
        ``'Thread'`` execution.
        """
        return (self._batch_count, self.m, self.n)

    @property
    def b_shape(self) -> tuple[int, int, int]:
        """
        The shape of the B input, ``(batches_per_block, M, K)`` for ``'non_transposed'``
        :attr:`transpose_mode`, otherwise ``(batches_per_block, N, K)``. B and X share one
        array, see :meth:`bx_strides`. The batch size is 1 with ``'Thread'`` execution.
        """
        return (self._batch_count, self.m if self.transpose_mode == "non_transposed" else self.n, self.k)

    @property
    def x_shape(self) -> tuple[int, int, int]:
        """
        The shape of the X result, ``(batches_per_block, N, K)`` for ``'non_transposed'``
        :attr:`transpose_mode`, otherwise ``(batches_per_block, M, K)``. B and X share one
        array, see :meth:`bx_strides`. The batch size is 1 with ``'Thread'`` execution.
        """
        return (self._batch_count, self.n if self.transpose_mode == "non_transposed" else self.m, self.k)

    def a_strides(self, *, lda: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the A array in elements, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        lda = self.lda if lda is None else lda
        return compute_matrix_strides(self.a_shape[1:], lda, self.a_arrangement)

    def bx_strides(self, *, ldb: int | None = None) -> tuple[int, int, int]:
        """
        The strides of the array shared by B and X, ``max(M, N)`` rows by ``K`` columns per
        problem, in elements, for the compile-time leading dimension or for ``ldb`` if
        given. Works on the host and inside a kernel.
        """
        ldb = self.ldb if ldb is None else ldb
        return compute_matrix_strides((max(self.m, self.n), self.k), ldb, self.b_arrangement)

    def a_size(self, *, lda: int | None = None) -> int:
        """
        The number of elements of the A array, for the compile-time leading dimension or
        for ``lda`` if given. Works on the host and inside a kernel.
        """
        return self.a_strides(lda=lda)[0] * self.a_shape[0]

    def bx_size(self, *, ldb: int | None = None) -> int:
        """
        The number of elements of the array shared by B and X, for the compile-time leading
        dimension or for ``ldb`` if given. Works on the host and inside a kernel.
        """
        return self.bx_strides(ldb=ldb)[0] * self._batch_count

    @property
    def tau_size(self) -> int:
        """The number of elements of the ``tau`` array."""
        return self.tau_shape[0] * self.tau_shape[1]

    # ==========================
    # Device function methods
    # ==========================

    def solve(self, a: Any, tau: Any, b: Any, lda: int | None = None, ldb: int | None = None) -> None:
        """
        Solves a least squares problem using QR or LQ factorization.

        This device function solves:

        .. math::
           \\min \\| op(A) * X - B \\|_2

        using the QR or LQ factorization of A, and overwrites B with the solution X.
        Uses cuSOLVERDx ``'gels'``. The operation is in-place: matrix A is overwritten
        by the factorization, and matrix B is overwritten by the solution X.

        If ``lda`` and ``ldb`` are provided, uses runtime version with the
        specified leading dimensions. If not provided (``None``), uses compile-time
        version with default or constructor-provided leading dimensions.

        .. note::
            The choice between QR and LQ factorization depends on the problem dimensions
            and transpose mode:

            * If ``op(A)`` is ``'non_transposed'`` and ``M >= N``: uses QR factorization
            * If ``op(A)`` is ``'non_transposed'`` and ``M < N``: uses LQ factorization
            * If ``op(A)`` is ``'transposed'`` or ``'conj_transposed'``
              and ``M >= N``: uses LQ factorization
            * If ``op(A)`` is ``'transposed'`` or ``'conj_transposed'``
              and ``M < N``: uses QR factorization

        For more details, see: :cusolverdx_doc:`get_started/functions/gels.html`

        Args:
            a: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution), storing
               the batched matrix according to the specified arrangement
               and leading dimension (see :class:`LeastSquaresSolver`).
               The matrix is overwritten in place by the QR or LQ factorization.
            tau: Pointer to a 1D array of size min(M, N) for each batch.
                 Contains the scalar factors of the Householder reflections.
                 The tau array, together with the Householder vectors stored in A,
                 defines the unitary matrix Q.
            b: Pointer to an array in global or shared memory (or registers with
               ``'Thread'`` execution),
               storing the batched right-hand side matrix
               according to the specified arrangement
               and leading dimension (see :class:`LeastSquaresSolver`).
               The storage size is ``max(M, N) x K`` per batch.
               The operation is in-place: result X overwrites B.
            lda: Optional runtime leading dimension for matrix A.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``lda`` is used.
            ldb: Optional runtime leading dimension for matrix B.
                 The ``lda`` and ``ldb`` must be specified together.
                 If not specified, the compile-time ``ldb`` is used.
        """
        raise RuntimeError("solve should not be called directly outside of a jitted kernel.")
