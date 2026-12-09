# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Literal

import numpy as np

from nvmath._internal.qualifiers import MatrixProperty
from nvmath.bindings import (
    cublas,  # type: ignore[attr-defined]
    cusolver,  # type: ignore[attr-defined]
    cusolverMp,  # type: ignore[attr-defined]
)
from nvmath.distributed.distribution import BlockCyclic, ConvertDistributionError, Distribution
from nvmath.internal import typemaps, utils
from nvmath.internal.tensor_ifc import AnyTensor, TensorHolder
from nvmath.internal.tensor_ifc_ndbuffer import NDBufferTensor
from nvmath.linalg import (
    GeneralMatrixQualifier,
    HermitianMatrixQualifier,
    MatrixQualifier,
    SymmetricMatrixQualifier,
    matrix_qualifiers_dtype,
)

from ._components import (
    DistributedOp,
    InvalidDistributedOpState,
    OperandResetInvariants,
    ResolvedSpec,
)
from ._configuration import DirectSolverOptions
from ._problem_spec import (
    OperandInput,
    ReducibleOptions,
    ReducibleProblemSpec,
    _check_block_cyclic_requirements,
    _grid_coords,
)

__all__ = ["DirectSolver", "InvalidDirectSolverState", "direct_solver"]

# Lets code written against the released API keep catching this by its old name, now
# that the guard lives in the shared engine and raises InvalidDistributedOpState.
InvalidDirectSolverState = InvalidDistributedOpState

# Direct-solver dtype support matrix: (dtype(a), dtype(b)) -> cuSOLVERMp ``computeType``.
# The documented supported-combinations tables for getrf/getrs and potrf/potrs list
# only same-type rows, so the compute type equals the operand dtype and the matrix is
# identical for LU and Cholesky.
_SOLVER_COMPUTE_TYPE_TABLE: dict[tuple[str, str], str] = {
    ("float32", "float32"): "float32",
    ("float64", "float64"): "float64",
    ("complex64", "complex64"): "complex64",
    ("complex128", "complex128"): "complex128",
}


@dataclasses.dataclass(slots=True)
class _DirectSolverReducibleOptions(ReducibleOptions):
    options_class_name: ClassVar[str] = "DirectSolverOptions"

    # A handle's pointer value is per-rank, so only its presence is compared. Report that in
    # terms of the ``handle`` option the user set, and say how to fix it. The qualifiers
    # get their own messages.
    mismatch_messages: ClassVar[dict[str, str]] = {
        "handle_is_none": (
            "DirectSolverOptions.handle presence is inconsistent across processes: "
            "some ranks supplied a handle while others did not; either pass a handle "
            "on every rank or on none."
        ),
        "qualifiers": (
            "The qualifiers are inconsistent across processes: either pass the same "
            "qualifiers on every rank, or omit them on every rank to get the default."
        ),
    }

    inplace_a: bool = True
    inplace_b: bool = True
    blocking: Literal[True, "auto"] = "auto"
    handle_is_none: bool = True
    # Typed ``Any`` because the reduction only checks that the ranks agree on it.
    # ``_resolve_spec`` interprets it afterwards, and rejects it if it is malformed.
    qualifiers: Any = None

    def __init__(self, options: DirectSolverOptions, qualifiers: Any):
        self.inplace_a = options.inplace_a
        self.inplace_b = options.inplace_b
        self.blocking = options.blocking
        self.handle_is_none = options.handle is None
        self.qualifiers = qualifiers


# Shared doc fragments for the distributed dense direct linear solver public API.
GENERIC_DIRECT_SOLVER_DOCUMENTATION: dict = utils.COMMON_SHARED_DOC_MAP.copy()
GENERIC_DIRECT_SOLVER_DOCUMENTATION.update(
    {
        "a": """\
A distributed tensor representing the left-hand side operand :math:`a` of the linear system
:math:`a @ x = b` (see `Semantics`_). The currently
supported types are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and
:class:`torch.Tensor`.""".replace("\n", " "),
        #
        "b": """\
A distributed tensor representing the right-hand side :math:`b` of the linear system
:math:`a @ x = b` (see `Semantics`_). The currently
supported types are :class:`numpy.ndarray`, :class:`cupy.ndarray`, and
:class:`torch.Tensor`.""".replace("\n", " "),
        #
        "distributions": """\
A sequence ``[distribution_for_a, distribution_for_b]`` specifying how :math:`a` and
:math:`b` are partitioned across processes. See `Semantics`_ and `Requirements`_ for the
supported distribution types and the constraints they must satisfy (which depend on whether
an LU or a Cholesky factorization is selected; see ``qualifiers``).""".replace("\n", " "),
        #
        "qualifiers": """\
An optional matrix qualifier for :math:`a` (or a sequence of qualifiers) selecting the
factorization, given as a :class:`numpy.ndarray` of
:class:`~nvmath.linalg.matrix_qualifiers_dtype` elements from
:meth:`GeneralMatrixQualifier.create`, :meth:`HermitianMatrixQualifier.create`, or
:meth:`SymmetricMatrixQualifier.create`. Pass a single qualifier (bare or one-element) for
:math:`a`, or one per operand as ``(a, b)``; if omitted or empty, both operands are general.
A general :math:`a` (the default) selects LU with partial pivoting, while asserting
``positive_definite=True`` on a :class:`HermitianMatrixQualifier` (or a
:class:`SymmetricMatrixQualifier` for real dtypes) selects Cholesky, reading only the
``uplo`` triangle. A symmetric or Hermitian qualifier without positive-definiteness is
rejected, the qualifier for :math:`b` must be general, and conjugate qualifiers are
unsupported. Positive-definiteness is not verified up front, so
:meth:`DirectSolver.factorize` is what reports a non-positive-definite :math:`a`. The
qualifiers must be identical on every process; see :ref:`matrix-tensor-qualifiers`.""".replace("\n", " "),
        #
        "options": """\
Specify options for the direct solver as a :class:`DirectSolverOptions` object.
Alternatively, a `dict` containing the parameters for the ``DirectSolverOptions``
constructor can also be provided. If not specified, the value will be set to the
default-constructed ``DirectSolverOptions`` object.""".replace("\n", " "),
        #
        "result": """\
A distributed tensor representing the solution :math:`x` of the linear system
:math:`a @ x = b`
(see `Semantics`_). It has the same distribution,
local shape, device, and package as the right-hand side ``b``. When the
:attr:`~nvmath.distributed.linalg.DirectSolverOptions.inplace_b` attribute of
:class:`DirectSolverOptions` is ``True`` (the default), :math:`x` is written into
``b`` in place and the returned object is ``b`` itself.""".replace("\n", " "),
        #
        "semantics": """\
        .. _Semantics:

        The distributed direct solver solves the dense linear system :math:`a @ x = b` for
        :math:`x`, where :math:`a` is a square ``(n, n)`` matrix and :math:`b` has shape
        ``(n, nrhs)`` or ``(n,)``, where ``nrhs`` is the number of RHS vectors.

        The factorization is selected from the ``qualifiers`` given for :math:`a`: a general
        :math:`a` (the default) is factorized with an LU factorization with partial pivoting,
        while a symmetric or Hermitian positive-definite :math:`a` is factorized with a
        Cholesky factorization. In either case :meth:`DirectSolver.factorize` computes the
        factorization and :meth:`DirectSolver.solve` performs the subsequent triangular
        solves.
        The computation always runs on the GPU; CPU operands are copied to the device
        and back automatically.

        On each process, ``a`` and ``b`` hold only the portions of the global
        matrices :math:`a` and :math:`b` that are assigned to that process. The
        corresponding entries of ``distributions`` describe how :math:`a` and
        :math:`b` are partitioned across processes.

        The solution :math:`x` has the same local shape, memory space, and package
        as ``b`` and follows ``b``'s distribution. By default,
        :meth:`DirectSolver.factorize` overwrites ``a`` with its factors and
        :meth:`DirectSolver.solve` overwrites ``b`` with :math:`x` and returns
        ``b``; this in-place behavior is controlled by the
        :attr:`~nvmath.distributed.linalg.DirectSolverOptions.inplace_a` and
        :attr:`~nvmath.distributed.linalg.DirectSolverOptions.inplace_b` attributes of
        :class:`DirectSolverOptions` (both ``True`` by default). If :math:`a` cannot be
        factorized, :meth:`DirectSolver.factorize` raises: for an LU factorization when
        :math:`a` is singular, and for a Cholesky factorization when :math:`a` is not
        positive definite.
""".strip(),
        #
        "requirements": """\
        .. _Requirements:

        **Operands.**

        - The global number of columns of ``a`` must match the global number of rows of
          ``b`` (both equal :math:`n`, the order of the square system).
        - ``a`` and ``b`` must belong to the same package and have the same dtype; see
          the `cuSOLVERMp documentation <https://docs.nvidia.com/cuda/cusolvermp/>`_ for
          the list of supported dtypes.
        - ``a`` and ``b`` must reside in the same memory space on each process, and
          GPU operands must be on the device bound to the distributed runtime on
          that process.
        - The local arrays must be column-major; a padded leading dimension
          (a column-major slice of a larger buffer) is allowed.

        **Distributions.**

        ``distributions`` must contain exactly two entries,
        ``[distribution_for_a, distribution_for_b]``, describing how ``a`` and ``b`` are
        partitioned across processes.

        *The simple case.* Pass ``Slab.X`` for both ``a`` and ``b``. Each process then owns
        an equal, contiguous range of rows of both operands, and the only requirement is
        that :math:`n` be divisible by the number of processes. This is the easiest choice
        but not the most performant one.

        *The general case.* Each entry may be a
        :class:`~nvmath.distributed.distribution.Slab` or
        :class:`~nvmath.distributed.distribution.BlockCyclic` distribution, and ``a`` and
        ``b`` may use different ones. The following rules then apply:

        - **Slab.** The global extent along the partitioned axis must be divisible by the
          number of processes.
        - **Process grid.** A ``BlockCyclic`` distribution must keep the default
          ``first_process`` of ``(0, 0)`` and use a ``COL_MAJOR`` or ``ROW_MAJOR`` layout,
          without replication (``replication_factor=1``).
        - **Block sizes.** ``a`` and ``b`` must have the same row block size. For a Cholesky
          factorization, the row and column block sizes of ``a`` must also be equal. The
          column block size of ``b`` is never constrained.

          These rules need your attention only if you set ``block_sizes`` explicitly or use
          a grid that partitions both axes. When both distributions partition a single axis
          and leave the block sizes to nvmath (any ``Slab``, or a ``BlockCyclic`` with
          ``block_sizes=None`` on a ``(P, 1)`` or ``(1, P)`` grid), nvmath picks block sizes
          that satisfy them.
        - **1-D b.** A ``b`` of shape ``(n,)`` must be partitioned by rows only: use
          ``Slab.X`` or a 1-D ``BlockCyclic``. A 2-D ``b`` accepts any distribution above.
""".strip(),
        #
        # Re-generate these two with ``version_added=None``: the ``COMMON_SHARED_DOC_MAP``
        # defaults stamp ".. versionadded:: 0.9.0", which does not apply to the (newer)
        # distributed direct solver.
        "release_operands": utils._release_operand_docstring(
            True,
            execution_methods=("factorize", "solve"),
            extra_copy_condition=", or when ``inplace_a`` / ``inplace_b`` is ``False``",
        ),
        "reset_operands_unchecked": utils._reset_operand_unchecked_docstring(True),
    }
)


@utils.docstring_decorator(GENERIC_DIRECT_SOLVER_DOCUMENTATION, skip_missing=False)
class DirectSolver(DistributedOp):
    """
    A reusable stateful solver for a distributed dense linear system :math:`a x = b`.

    Use :class:`DirectSolver` when your system has a fixed structure and you need to
    solve for different right-hand sides with the same coefficient matrix ``a``.
    Call :meth:`plan` and :meth:`factorize` once, before the first solve. The solver
    then uses the stored factors for each new ``b``, amortizing the cost of preparation
    across all right-hand sides.
    For a single solve, use :func:`direct_solver`.

    The following sketch shows how two solves share one factorization, assuming the
    operands and their distributions are already set up. For the second solve,
    :meth:`reset_operands` takes a separate array, ``b_next``, which must have the
    same structure and distribution as ``b``.

    .. code-block:: python

        with DirectSolver(a, b, distributions=distributions) as solver:
            solver.plan()
            solver.factorize()
            x = solver.solve()

            solver.reset_operands(b=b_next)
            x_next = solver.solve()

    The example uses the default LU factorization with partial pivoting. If ``a`` is
    Hermitian positive definite, you can select Cholesky by passing a Hermitian
    qualifier with ``positive_definite=True``. For a real symmetric positive-definite
    matrix, you can use a symmetric qualifier with the same setting.

    The context manager releases the solver's resources when the ``with`` block ends.
    If you manage the solver explicitly, call :meth:`free` when finished.

    To log solver activity, pass a :class:`logging.Logger` to :class:`DirectSolverOptions`
    or configure the root logger as shown here.

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    Args:
        a: {a}

        b: {b}

        distributions: {distributions}

        qualifiers: {qualifiers}

        options: {options}

        stream: {stream}

    Semantics:
        {semantics}

    Thread Safety:
        A :class:`DirectSolver` instance should only be used by its creating thread; it is
        not safe to use concurrently from multiple threads.

    Requirements:
        {requirements}

    .. note::
        PyTorch lazy flags, including conjugation (e.g., ``a.conj()``), are not supported
        and must be resolved by the caller (see :ref:`pytorch-lazy-flags`).

    .. seealso::
        :meth:`plan`, :meth:`factorize`, :meth:`solve`, :meth:`reset_operands`,
        :meth:`reset_operands_unchecked`, :meth:`release_operands`, :meth:`free`,
        :class:`DirectSolverOptions`, :func:`direct_solver`.

        :ref:`NCCL communicator splits <distributed-nccl-communicator-splits>`

    Examples:

        >>> import numpy as np
        >>> import nvmath.distributed
        >>> from nvmath.distributed.distribution import Slab
        >>> from nvmath.distributed.linalg import DirectSolver

        Get the process group used to initialize nvmath.distributed (for information on
        initializing ``nvmath.distributed``, you can refer to the documentation or to the
        direct solver examples in `nvmath/examples/distributed/linalg/generic/direct_solver
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/
        generic/direct_solver>`_):

        >>> process_group = nvmath.distributed.get_context().process_group

        Get my process rank and the total number of processes:

        >>> rank = process_group.rank
        >>> nranks = process_group.nranks

        We will solve the dense square system :math:`a @ x = b`, where :math:`a` has shape
        ``(n, n)`` and :math:`b` has shape ``(n, nrhs)``. Both operands use a
        :class:`~nvmath.distributed.distribution.Slab` distribution, so each process owns a
        contiguous block of rows of the global matrices. This is used here for convenience
        of exposition and is not necessarily the most performant choice. For :math:`a`, a
        :class:`~nvmath.distributed.distribution.BlockCyclic` distribution is
        generally preferred, as it improves load balancing across processes.

        Create the local row slabs on the CPU (cuSOLVERMp requires column-major):

        >>> n, nrhs = 256, 8
        >>> local_n = n // nranks  # assume n is divisible by the process count
        >>> rng = np.random.default_rng(rank)
        >>> a = rng.random((local_n, n)).astype(np.float64, order="F")
        >>> b = rng.random((local_n, nrhs)).astype(np.float64, order="F")

        Make the global :math:`a` diagonally dominant so the system is well-conditioned.
        The diagonal entry ``a[i, i]`` of this rank's row band is at local position
        ``[k, rank * local_n + k]``:

        >>> idx = np.arange(local_n)
        >>> a[idx, rank * local_n + idx] += n

        Create a DirectSolver object encapsulating the problem specification above:

        >>> distributions = [Slab.X, Slab.X]
        >>> solver = DirectSolver(a, b, distributions=distributions)

        Options can be provided above to control the behavior of the operation using the
        `options` argument (see :class:`DirectSolverOptions`). A ``qualifiers`` argument can
        also be provided to describe :math:`a` and select the factorization (for example, a
        Hermitian positive-definite qualifier to request a Cholesky factorization); it
        defaults to a general matrix, which uses LU.

        Next, plan the operation:

        >>> solver.plan()

        Factorize the matrix, then solve the system.
        By default, the solution :math:`x` overwrites ``b`` and is returned:

        >>> solver.factorize()
        >>> x = solver.solve()

        Finally, free the object's resources. To avoid having to explicitly make this call,
        it's recommended to use the DirectSolver object as a context manager as shown below,
        if possible.

        >>> solver.free()

        A benefit of the stateful API is that an expensive factorization can
        be reused across multiple right-hand sides: factorize once, then solve
        repeatedly, resetting only ``b`` between solves.

        Further examples can be found in the
        `nvmath/examples/distributed/linalg/generic/direct_solver
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/
        generic/direct_solver>`_
        directory.
    """

    # ``_factorized``: whether the factors retained in 'a' (and, for LU, ``ipiv``) are
    # currently valid. Set by factorize() on success, cleared while one is in flight and
    # when 'a' changes.
    # ``_qualifiers``: the caller's qualifiers argument, held exactly as given.
    __slots__ = ("_is_cholesky", "_uplo", "_factorized", "_qualifiers")

    # Set by _resolve_qualifiers_and_decide_algorithm, called from _resolve_spec.
    _is_cholesky: bool
    _uplo: cublas.FillMode

    # Single-source-of-truth operand names and indices: 'a' is the factored matrix,
    # 'b' the right-hand side. The base class owns the operands and keeps all
    # per-operand state in declaration order, so this class addresses everything
    # per-operand by index; the order is the one the ``operand_inputs`` tuple
    # declares in __init__ below.
    _a_name = "a"
    _b_name = "b"
    _a_index = 0
    _b_index = 1

    def __init__(
        self,
        a: AnyTensor,
        b: AnyTensor,
        /,
        *,
        distributions: Sequence[Distribution],
        qualifiers: MatrixQualifier | Sequence[MatrixQualifier] | None = None,
        options: DirectSolverOptions | dict[str, Any] | None = None,
        stream: utils.AnyStream | int | None = None,
    ) -> None:
        self._options: DirectSolverOptions = utils.check_or_create_options(  # type: ignore[assignment]
            DirectSolverOptions, options, "Distributed direct solver options"
        )
        self._logger = self._options.logger if self._options.logger is not None else logging.getLogger()

        # Kept as given, so the reduction can check that the ranks agree on it.
        # _resolve_spec interprets it afterwards, and rejects it if it is malformed.
        self._qualifiers: Any = qualifiers

        # factorize()/solve() currently synchronize unconditionally, even when the
        # default scope policy allows non-blocking launches. See ``_routine_call_ctx``.
        # TODO: enable asynchronous execution for GPU operands with blocking="auto".

        super().__init__(
            # Declared in _a_index / _b_index order; see the constants above.
            operand_inputs=(
                OperandInput(self._a_name, a, ndim_allowed=(2,), promotable=False),
                OperandInput(self._b_name, b, ndim_allowed=(1, 2), promotable=True),
            ),
            distributions=distributions,
            stream=stream,
        )

    def _resolve_qualifiers_and_decide_algorithm(self, dtype_a: str) -> None:
        """
        Three cases are supported for the ``self._qualifiers`` argument:

        - nothing, or an empty sequence, leaving both operands general;
        - a single qualifier, bare or as a one-element sequence, describing 'a' and
          leaving 'b' general;
        - one per operand

        The qualifier for 'a' then picks the factorization: a positive-definite guarantee
        selects Cholesky, otherwise LU. A symmetric/Hermitian qualifier is REQUIRED to
        assert POSITIVE_DEFINITE; otherwise a ValueError is raised for now.
        A symmetric qualifier on a complex ``dtype_a`` is still rejected here,
        because potrf would factorize the Hermitian interpretation and silently
        mishandle a genuine complex-symmetric claim.
        """

        resolved = np.full(2, GeneralMatrixQualifier.create(), dtype=matrix_qualifiers_dtype)

        if self._qualifiers is not None:
            given = np.asarray(self._qualifiers)
            if given.shape != (0,):
                if given.dtype != matrix_qualifiers_dtype:
                    raise ValueError(
                        f"The qualifiers must have dtype 'nvmath.linalg.matrix_qualifiers_dtype'; got dtype {given.dtype}."
                    )
                if given.shape in ((), (1,)):
                    # A single qualifier describes 'a' and leaves 'b' general,
                    # whether it arrives bare or as a one-element sequence.
                    resolved[self._a_index] = given.reshape(())
                elif given.shape == (2,):
                    # One per operand, in the order the operands are declared in.
                    resolved[:] = given
                else:
                    raise ValueError(
                        f"The qualifiers must be a single qualifier describing '{self._a_name}', or one "
                        f"per operand in the order ('{self._a_name}', '{self._b_name}'); got shape {given.shape}."
                    )

        # check 'a'
        a_qualifier = resolved[self._a_index]
        # A general 'a' takes LU; a symmetric/Hermitian 'a' is accepted here and its
        # factorization is decided below (Cholesky requires POSITIVE_DEFINITE, otherwise it
        # is rejected below). Any other structure has no routine.
        if not GeneralMatrixQualifier.is_valid(a_qualifier) and not (
            SymmetricMatrixQualifier.is_valid(a_qualifier) or HermitianMatrixQualifier.is_valid(a_qualifier)
        ):
            raise ValueError(
                f"DirectSolver supports a general, Hermitian, or symmetric qualifier for '{self._a_name}', "
                f"but got {GeneralMatrixQualifier.to_string(a_qualifier)}."
            )
        if a_qualifier["conjugate"]:
            raise ValueError(
                f"DirectSolver does not support a conjugate qualifier for '{self._a_name}': solving the "
                "conjugated system is not implemented."
            )

        # A symmetric 'a' on a complex dtype would drive potrf to factorize the Hermitian
        # interpretation, silently mishandling a genuine complex-symmetric claim; reject it
        # and point at HermitianMatrixQualifier, as the non-distributed side does. This is
        # dtype-aware, which is why the resolution needs the dtype of 'a'.
        if SymmetricMatrixQualifier.is_valid(a_qualifier) and dtype_a.startswith("complex"):
            raise ValueError(
                f"A symmetric qualifier for '{self._a_name}' is not supported for the complex dtype {dtype_a}, because "
                "the Cholesky factorization applies to Hermitian matrices. Use HermitianMatrixQualifier instead."
            )

        # check 'b'
        b_qualifier = resolved[self._b_index]
        if not GeneralMatrixQualifier.is_valid(b_qualifier):
            raise ValueError(
                f"DirectSolver does not support the qualifier given for '{self._b_name}': "
                f"{GeneralMatrixQualifier.to_string(b_qualifier)}. Expected GeneralMatrixQualifier."
            )
        if b_qualifier["conjugate"]:
            raise ValueError(f"DirectSolver does not support a conjugate qualifier for '{self._b_name}'.")

        # A symmetric/Hermitian 'a' is solved by Cholesky, which reads only the `uplo`
        # triangle and treats the matrix as its symmetric completion. Require
        # POSITIVE_DEFINITE for now. For an LU solve, pass a general
        # qualifier for 'a' instead.
        if (SymmetricMatrixQualifier.is_valid(a_qualifier) or HermitianMatrixQualifier.is_valid(a_qualifier)) and not (
            a_qualifier["properties"] & MatrixProperty.POSITIVE_DEFINITE
        ):
            raise ValueError(
                f"A Hermitian or symmetric qualifier for '{self._a_name}' must assert "
                "MatrixProperty.POSITIVE_DEFINITE, set through create(positive_definite=True), because "
                f"DirectSolver uses it to select a Cholesky factorization; pass a general qualifier for "
                f"'{self._a_name}' to solve with LU instead."
            )

        self._is_cholesky = bool(a_qualifier["properties"] & MatrixProperty.POSITIVE_DEFINITE)
        self._uplo = cublas.FillMode(a_qualifier["uplo"])

    # ---- derived problem extents ----------------------------------------------
    # Global dims are NOT stored on the spec but derived: each operand carries
    # its own ``global_extents`` so make that the single source of truth

    @property
    def _global_m(self) -> int:
        """Global row count of 'a'; derived, never stored."""
        return self._resolved_spec.global_extents[self._a_index][0]

    @property
    def _global_n(self) -> int:
        """Global column count of 'a'; derived, never stored."""
        return self._resolved_spec.global_extents[self._a_index][1]

    @property
    def _nrhs(self) -> int:
        """Column count of 'b'; derived, never stored. Fixed for the object's lifetime --
        reset_operands cannot change the shape of 'b' -- so the spec stays authoritative."""
        return self._resolved_spec.global_extents[self._b_index][1]

    # ---- DistributedOp hooks --------------------------------------------------
    # The two block-size helpers are the solver's own, but only _resolve_spec calls
    # them, so they stay directly beneath it.

    def _init_teardown_safe_defaults(self) -> None:
        super()._init_teardown_safe_defaults()
        self._factorized: bool = False

    def _on_operand_reset(self, index: int) -> None:
        # A new 'a' invalidates the retained factors.
        if index == self._a_index:
            self._factorized = False

    def _reducible_options(self) -> _DirectSolverReducibleOptions:
        return _DirectSolverReducibleOptions(self._options, self._qualifiers)

    def _resolve_spec(self, merged_spec: ReducibleProblemSpec, wrapped_operands: tuple[TensorHolder, ...]) -> ResolvedSpec:
        """
        Derive the resolved spec for the direct solve (square 'a' + RHS 'b').
        The bulk is shared between the two methods; only the block-size rule differs.
        """
        # ``merged_spec`` comes out of the collective initialization and
        # is therefore by construction the same on every rank.

        a_name, b_name = self._a_name, self._b_name
        rank = self._runtime.rank
        package = merged_spec.packages[self._a_index]
        stream_package = "cuda" if package == "numpy" else package
        memory_space = merged_spec.memory_spaces[self._a_index]
        execution_space: Literal["cuda"] = "cuda"
        cross_space = memory_space != execution_space

        # Gate (dtype(a), dtype(b)) against the support matrix and read the compute type
        # off the same lookup (symmetric across ranks; dtypes are cross-rank-identical
        # post-reduction).
        dtype_a = merged_spec.dtypes[self._a_index]
        dtype_b = merged_spec.dtypes[self._b_index]
        dtype_combo = (dtype_a, dtype_b)
        if dtype_combo not in _SOLVER_COMPUTE_TYPE_TABLE:
            supported = ", ".join("(" + ", ".join(k) + ")" for k in _SOLVER_COMPUTE_TYPE_TABLE)
            raise ValueError(
                f"DirectSolver does not support this operand dtype combination: "
                f"'{a_name}' is {dtype_a} and '{b_name}' is {dtype_b}. Supported "
                f"({a_name}, {b_name}) combinations are {supported}."
            )
        cuda_dtype_a = typemaps.NAME_TO_DATA_TYPE[dtype_a]
        cuda_dtype_b = typemaps.NAME_TO_DATA_TYPE[dtype_b]
        compute_dtype_name = _SOLVER_COMPUTE_TYPE_TABLE[dtype_combo]
        compute_cuda_dtype = typemaps.NAME_TO_DATA_TYPE[compute_dtype_name]

        # Qualifiers are resolved here because reduction has held every rank to the same
        # argument by now, so any rejection lands the same way everywhere.
        self._resolve_qualifiers_and_decide_algorithm(dtype_a)

        global_shape_a = tuple(merged_spec.shapes[self._a_index])
        global_shape_b = tuple(merged_spec.shapes[self._b_index])
        if len(global_shape_a) != 2 or global_shape_a[0] != global_shape_a[1]:
            raise ValueError(f"DirectSolver requires '{a_name}' to be a square matrix; got global shape {global_shape_a}.")
        global_m = int(global_shape_a[0])
        global_n = int(global_shape_a[1])
        if len(global_shape_b) != 2 or global_shape_b[0] != global_m or global_shape_b[1] < 1:
            raise ValueError(f"Global shape of '{b_name}' must be ({global_m}, NRHS) with NRHS >= 1; got {global_shape_b}.")
        nrhs = int(global_shape_b[1])

        # Now that the global shape is known, re-express the distributions in the form
        # cuSOLVERMp works in. Deferred to here because a conversion may need the global
        # shape, and raising is safe because ``merged_spec`` is identical on every rank.
        for i, name in ((self._a_index, a_name), (self._b_index, b_name)):
            try:
                merged_spec.distributions[i] = merged_spec.distributions[i].to(BlockCyclic, ndim=2)
            # A distribution with no BlockCyclic conversion at all (Box) reports it as
            # NotImplementedError rather than ConvertDistributionError.
            except (ConvertDistributionError, NotImplementedError) as e:
                raise TypeError(
                    f"DirectSolver requires a distribution for '{name}' that is "
                    f"convertible to BlockCyclic; got {merged_spec.distributions[i]}."
                ) from e
            _check_block_cyclic_requirements(name, merged_spec.distributions[i], rank)

        dist_a = merged_spec.distributions[self._a_index]
        dist_b = merged_spec.distributions[self._b_index]

        # Finalize the copied distributions with the recovered global shapes.
        for d, expected, name in (
            (dist_a, (global_m, global_n), a_name),
            (dist_b, (global_m, nrhs), b_name),
        ):
            if d._bound:
                if tuple(d._data_global_shape) != expected:
                    raise ValueError(
                        f"distribution for '{name}' was already bound to global_shape={d._data_global_shape}, but the "
                        f"global shape recovered from local operand shapes is {expected}. Pass an unbound distribution, "
                        f"or bind it to the correct global shape."
                    )
            else:
                d._bind(expected)

        # Resolve the block sizes for 'a' and 'b' based on the method and the distributions.
        # This is where the rules differ.
        if self._is_cholesky:
            (mb_a, nb_a), (mb_b, nb_b) = self._resolve_square_block(dist_a, dist_b, global_m)
        else:
            (mb_a, nb_a), (mb_b, nb_b) = self._resolve_matching_row_block(dist_a, dist_b, global_m)

        # Publish the reconciled blocks on the distributions, so the local extents below
        # and the matrix descriptors later derive from one blocking instead of two.
        # Rewriting in place is safe because the distributions are copies
        # (:func:`collective_problem_spec` copies the user's), and a
        # rejected layout raises above, leaving them as the reducer produced them.
        dist_a._block_sizes = (mb_a, nb_a)
        dist_b._block_sizes = (mb_b, nb_b)

        grid_a = dist_a.process_grid
        grid_b = dist_b.process_grid
        coords_a = _grid_coords(grid_a, rank)
        coords_b = _grid_coords(grid_b, rank)
        user_a = wrapped_operands[self._a_index]
        user_b = wrapped_operands[self._b_index]
        user_device_id: int | Literal["cpu"] = "cpu" if memory_space == "cpu" else self._runtime.device_id

        def _snapshot_reset_invariants(name, user) -> OperandResetInvariants:
            return OperandResetInvariants(
                name=name,
                dtype_name=user.dtype,
                local_shape=tuple(user.shape),
                local_strides=tuple(user.strides),
                package=package,
                device_id=user_device_id,
            )

        self._logger.info(
            "DirectSolver(%s): rank=%d; m=%d n=%d nrhs=%d; a grid (%dx%d) coord (%d,%d) block (%d,%d); "
            "b grid (%dx%d) coord (%d,%d) block (%d,%d)",
            "Cholesky" if self._is_cholesky else "LU",
            rank,
            global_m,
            global_n,
            nrhs,
            grid_a.shape[0],
            grid_a.shape[1],
            coords_a[0],
            coords_a[1],
            mb_a,
            nb_a,
            grid_b.shape[0],
            grid_b.shape[1],
            coords_b[0],
            coords_b[1],
            mb_b,
            nb_b,
        )

        # Every per-operand tuple below is (a, b) -- the declared operand order, i.e.
        # (_a_index, _b_index). Transposing any one of them would go unnoticed here and
        # mis-describe an operand everywhere downstream, so keep them all in step.
        return ResolvedSpec(
            package=package,
            stream_package=stream_package,
            memory_space=memory_space,
            execution_space=execution_space,
            compute_cuda_dtype=compute_cuda_dtype,
            compute_dtype_name=compute_dtype_name,
            cuda_dtype=(cuda_dtype_a, cuda_dtype_b),
            distribution=(dist_a, dist_b),
            process_grid=(grid_a, grid_b),
            grid_shape=(tuple(grid_a.shape), tuple(grid_b.shape)),
            grid_coords=(coords_a, coords_b),
            block_sizes=((mb_a, nb_a), (mb_b, nb_b)),
            local_extents=(tuple(dist_a.shape(rank)), tuple(dist_b.shape(rank))),
            global_extents=((global_m, global_n), (global_m, nrhs)),
            submatrix_iaja=((1, 1), (1, 1)),
            need_mirror=(
                cross_space or not self._options.inplace_a,
                cross_space or not self._options.inplace_b,
            ),
            inplace=(self._options.inplace_a, self._options.inplace_b),
            reset_invariants=(_snapshot_reset_invariants(a_name, user_a), _snapshot_reset_invariants(b_name, user_b)),
        )

    def _resolve_matching_row_block(
        self,
        dist_a: BlockCyclic,
        dist_b: BlockCyclic,
        global_m: int,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """
        LU requires 'a' and 'b' to have matching row block size, i.e. ``MB_A == MB_B``.
        Row block sizes that differ can sometimes be made to match, e.g. when both
        distributions are 1-D ``BlockCyclic`` with ``block_sizes=None``. This method makes
        them match when possible, otherwise raises.

        ``nb_b`` is intentionally not constrained against ``nb_a`` because it controls
        how the NRHS columns of 'b' are dealt across its process columns and is independent
        of the column blocking of 'a'.

        Mirrors :meth:`Matmul._infer_blocking_sizes` in matmulmod.py, except that this only
        computes: the matched ``(mb, nb)`` pairs come back for the caller to publish and
        neither distribution is touched here.
        """
        a_name, b_name = self._a_name, self._b_name
        # Distributions must be bound, so block_sizes must be concrete.
        assert dist_a.block_sizes is not None and dist_b.block_sizes is not None
        mb_a, nb_a = dist_a.block_sizes
        mb_b, nb_b = dist_b.block_sizes

        if mb_a == mb_b:
            # Already the matching row block getrs' trsm wants.
            return (mb_a, nb_a), (mb_b, nb_b)

        both_safe_to_realign = all(dist.block_sizes_inferred and dist._is_1d_distribution() for dist in (dist_a, dist_b))
        if both_safe_to_realign:
            # Both are 1-D BlockCyclic with inferred block sizes here, so each mb
            # was inferred by _infer_block_sizes as a uniform partition of global_m
            # and is one of {global_m, global_m // nranks}. They differ only when one
            # operand leaves its row dim un-partitioned (mb == global_m): there a single
            # block is interchangeable with nranks contiguous blocks of
            # global_m // nranks, so shrinking that mb relabels block boundaries
            # without moving any data.
            # Picking min() lands on the partitioned operand's mb (global_m //
            # nranks). It is still a divisor of global_m -- so the result remains a
            # valid uniform block and needs no divisibility re-check -- and it now
            # matches on both sides, satisfying cusolverMpTrsm's A.MB == X.MB rule.
            aligned = min(mb_a, mb_b)
            self._logger.debug(
                "Row blocks differ, but both distributions are safe to realign: matching them internally "
                "to satisfy getrs' MB_A == MB_B rule. This relabels block boundaries only -- no data "
                "moves and the caller's operands and distributions are untouched. "
                "Row block of '%s'=%d and of '%s'=%d -> %d (global_m=%d).",
                a_name,
                mb_a,
                b_name,
                mb_b,
                aligned,
                global_m,
            )
            return (aligned, nb_a), (aligned, nb_b)

        raise ValueError(
            f"LU-based DirectSolver requires the row block of '{b_name}' to match the "
            f"row block of '{a_name}', but got {mb_a} for '{a_name}' and {mb_b} for '{b_name}'. "
            f"See the distribution requirements in the DirectSolver documentation."
        )

    def _resolve_square_block(
        self,
        dist_a: BlockCyclic,
        dist_b: BlockCyclic,
        global_m: int,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """
        Make the row and column block of 'a' equal and align the row block of 'b' to it
        when possible, otherwise raising. The two rules, enforced one at a time in the
        body, are potrf's ``MB_A == NB_A`` and potrs' ``MB_B == MB_A``.

        Neither rule is about anything the caller chose: ``Slab`` and
        ``BlockCyclic(..., block_sizes=None)`` take no block size, so each axis's block is
        derived at bind time as that axis's global extent over its grid extent. Since 'a'
        is square (m by m), a (p, q) grid derives blocks (m // p, m // q) for it -- square
        only when p == q, and so never for a Slab, whose grid is 1-D. Rejecting that would
        have Cholesky refuse layouts LU accepts, with the data already sitting exactly where
        potrf wants it.

        Like :meth:`_resolve_matching_row_block`, this only computes: both rules are
        resolved against the block sizes the operands arrived with, so the errors can
        quote those rather than a derived value, and the reconciled pairs come back for
        the caller to publish.
        """
        a_name, b_name = self._a_name, self._b_name
        # Block sizes as the operands arrived: user-supplied for a plain BlockCyclic,
        # derived by ``_infer_block_sizes`` at bind time for
        # Slab / BlockCyclic(..., block_sizes=None).
        # Distributions must be bound, so block_sizes must be concrete.
        assert dist_a.block_sizes is not None and dist_b.block_sizes is not None
        original_a, original_b = dist_a.block_sizes, dist_b.block_sizes
        mb_a, nb_a = original_a
        mb_b, nb_b = original_b

        if mb_a == nb_a == mb_b:
            # Both rules already hold, so there is nothing to relabel.
            return (mb_a, nb_a), (mb_b, nb_b)

        # Rule 1: potrf needs the row and column block of 'a' to be equal. Making them
        # equal is free only where a single process owns the whole axis being re-cut,
        # since one owner holds every piece however the axis is cut; an axis split across
        # processes has its block pinned by that ownership. A 1-D grid is exactly that
        # case -- one axis pinned, the other whole -- and a whole axis is one big block,
        # so min() is the pinned block and the free axis adopts it. A 2-D grid pins both
        # axes, and a plain BlockCyclic's blocks are the caller's own, so there the rule
        # can only be reported, not satisfied.
        relabeled_a_block = False
        if mb_a != nb_a:
            if not (dist_a.block_sizes_inferred and dist_a._is_1d_distribution()):
                raise ValueError(
                    f"Cholesky-based DirectSolver requires the row and column block of '{a_name}' "
                    f"to be equal, but got {original_a} for '{a_name}'. See the distribution "
                    f"requirements in the DirectSolver documentation."
                )
            mb_a = nb_a = min(mb_a, nb_a)
            relabeled_a_block = True

        # Rule 2: potrs needs the row block of 'b' to equal the block of 'a'. By the same
        # single-owner argument, matching them is free only when the *rows* of 'b' live on
        # one process, which is what a column-wise (1, P) grid gives; a row-wise grid
        # splits the rows and pins the row block to that partition, leaving only a raise.
        relabeled_b_row_block = False
        if mb_b != mb_a:
            if not (dist_b.block_sizes_inferred and dist_b._is_col_wise()):
                # Rule 1 may have moved the block of 'a' to a value the caller never wrote
                # down, so say where it came from rather than quoting it bare.
                provenance = ""
                if relabeled_a_block:
                    provenance = (
                        f" The block of '{a_name}' was relabeled from {original_a} to make its row "
                        f"and column block equal, as Cholesky requires."
                    )
                raise ValueError(
                    f"Cholesky-based DirectSolver requires the row block of '{b_name}' to match "
                    f"the block of '{a_name}', but got {mb_a} for '{a_name}' and {mb_b} for "
                    f"'{b_name}'.{provenance} See the distribution requirements in the "
                    f"DirectSolver documentation."
                )
            mb_b = mb_a
            relabeled_b_row_block = True

        # Both rules hold now, so report in debug mode.
        if relabeled_a_block:
            self._logger.debug(
                "Blocks of '%s' are not square, but its distribution is safe to realign: making "
                "them equal internally to satisfy potrf's MB_A == NB_A rule. This relabels block "
                "boundaries only -- no data moves and the caller's operands and distributions are "
                "untouched. block_sizes=%s -> (%d, %d) (global_m=%d).",
                a_name,
                original_a,
                mb_a,
                nb_a,
                global_m,
            )
        if relabeled_b_row_block:
            self._logger.debug(
                "Row block of '%s' differs from the block of '%s', but its distribution is safe to "
                "realign: matching it internally to satisfy potrs' MB_A == MB_B rule. This relabels block "
                "boundaries only -- no data moves and the caller's operands and distributions are "
                "untouched. Row block=%d -> %d (global_m=%d).",
                b_name,
                a_name,
                original_b[0],
                mb_b,
                global_m,
            )

        return (mb_a, nb_a), (mb_b, nb_b)

    def _allocate_aux(self, stream_holder) -> None:
        if self._is_cholesky:
            # potrf / potrs need no auxiliary buffers (no pivots, no tau).
            return

        # ipiv holds one int64 pivot per local column cuSOLVERMp factorizes, i.e. the
        # distribution's prescribed local column extent (numroc), not the user's
        # possibly-padded shape[1]. max(.., 1) for zero-column ranks.
        local_cols_a = self._resolved_spec.local_extents[self._a_index][1]
        self._aux["ipiv"] = NDBufferTensor.empty(
            (max(local_cols_a, 1),),
            device_id=self._runtime.device_id,
            dtype="int64",
            stream_holder=stream_holder,
        )
        self._aux_alloc_stream = stream_holder.obj

    def _compute_workspace_sizes(self, stream_holder) -> dict[str, tuple[int, int]]:
        a, b = self._operands[self._a_index], self._operands[self._b_index]
        ia_a, ja_a = self._resolved_spec.submatrix_iaja[self._a_index]
        ia_b, ja_b = self._resolved_spec.submatrix_iaja[self._b_index]

        if self._is_cholesky:
            # https://docs.nvidia.com/cuda/cusolvermp/usage/functions.html#cusolvermppotrf-buffersize
            factor_bytes = cusolverMp.potrf_buffer_size(
                self._handle,
                self._uplo,
                self._global_n,
                a.compute.data_ptr,
                ia_a,
                ja_a,
                a.desc,
                self._resolved_spec.compute_cuda_dtype,
            )
            # https://docs.nvidia.com/cuda/cusolvermp/usage/functions.html#cusolvermppotrs-buffersize
            solve_bytes = cusolverMp.potrs_buffer_size(
                self._handle,
                self._uplo,
                self._global_n,
                self._nrhs,
                a.compute.data_ptr,
                ia_a,
                ja_a,
                a.desc,
                b.compute.data_ptr,
                ia_b,
                ja_b,
                b.desc,
                self._resolved_spec.compute_cuda_dtype,
            )
            return {"factor": factor_bytes, "solve": solve_bytes}

        ipiv = self._aux["ipiv"]
        # https://docs.nvidia.com/cuda/cusolvermp/usage/functions.html#cusolvermpgetrf-buffersize
        factor_bytes = cusolverMp.getrf_buffer_size(
            self._handle,
            self._global_m,
            self._global_n,
            a.compute.data_ptr,
            ia_a,
            ja_a,
            a.desc,
            ipiv.data_ptr,
            self._resolved_spec.compute_cuda_dtype,
        )
        # https://docs.nvidia.com/cuda/cusolvermp/usage/functions.html#cusolvermpgetrs-buffersize
        solve_bytes = cusolverMp.getrs_buffer_size(
            self._handle,
            cublas.Operation.N,
            self._global_m,
            self._nrhs,
            a.compute.data_ptr,
            ia_a,
            ja_a,
            a.desc,
            ipiv.data_ptr,
            b.compute.data_ptr,
            ia_b,
            ja_b,
            b.desc,
            self._resolved_spec.compute_cuda_dtype,
        )
        return {"factor": factor_bytes, "solve": solve_bytes}

    # ---- factorization internals ----------------------------------------------

    def _check_factorized(self, *args, **kwargs) -> None:
        """Precondition for the routines that consume the retained factors.

        Same shape as the engine's ``_check_*`` guards, so a consuming method applies it
        the same way, via :func:`utils.precondition`. Declare it last (the innermost
        decorator) so the cheaper validity / planning checks run first.
        """
        what = kwargs["what"]
        if not self._factorized:
            raise RuntimeError(f"{what} cannot be performed before factorize() has been called.")

    def _positive_info_message(self) -> Callable[[int], str]:
        """What an ``info > 0`` from the factor routine means, for the info check
        :meth:`factorize` runs: getrf and potrf both fail on a positive info, but they
        report different failures."""
        if self._is_cholesky:
            return lambda info: (
                f"DirectSolver Cholesky factorization failed: matrix is not positive definite (leading minor of order {info})."
            )
        return lambda info: f"DirectSolver LU factorization failed: matrix is singular (leading minor of order {info})."

    def _call_factorization_routine(self, device_wsp, host_wsp, stream_holder) -> None:
        """The raw factorization (getrf / potrf), invoked by :meth:`factorize`.

        Overwrites 'a' with the factors -- and, for LU, fills ``ipiv`` -- which is what
        :meth:`factorize`'s mirror handling and the consuming routines assume.
        """
        a = self._operands[self._a_index]
        assert self._info is not None
        ia_a, ja_a = self._resolved_spec.submatrix_iaja[self._a_index]

        # getrf and potrf report an unfactorizable matrix differently: both leave the
        # failing leading minor's order in ``info``, but potrf *also* fails the call with
        # INTERNAL_ERROR.
        # Either way, the raising belongs to the cross-rank info check in factorize(), not
        # here: potrf's error is not collective -- a rank owning no part of 'a' returns
        # success instead -- so raising at the call would raise on some ranks only, and
        # strand the rest in that check's reduce.
        # The potrf branch below therefore absorbs the error: potrf writes ``info``
        # and syncs the stream before returning, so the order is already in
        # the buffer the check reads.
        if self._is_cholesky:
            try:
                cusolverMp.potrf(
                    self._handle,
                    self._uplo,
                    self._global_n,
                    a.compute.data_ptr,
                    ia_a,
                    ja_a,
                    a.desc,
                    self._resolved_spec.compute_cuda_dtype,
                    device_wsp.raw_ptr,
                    device_wsp.size,
                    host_wsp.raw_ptr,
                    host_wsp.size,
                    self._info.info_device_ptr,
                )
            except cusolverMp.cuSOLVERMpError as e:
                # The binding raises one exception type whatever went wrong, so this sorts
                # out which failure it was. The guard is a rejection test: true for the two
                # that must propagate, false for the one absorbed.
                # - Not INTERNAL_ERROR: a different failure entirely (argument validation
                #   gives INVALID_VALUE, non-square blocks NOT_SUPPORTED). Re-raise.
                # - INTERNAL_ERROR with ``info`` still 0: potrf zeroes the word on entry and
                #   writes a positive value only for a bad leading minor, so this was a CUDA
                #   or NCCL failure, nothing about the matrix. Re-raise.
                # - INTERNAL_ERROR with ``info`` > 0: the non-positive-definite report.
                #   Return normally with the exception dropped -- the order stays in the
                #   info buffer, and factorize()'s check raises from it, on every rank.
                status = e.status  # type: ignore[attr-defined]  # set in __init__, absent from the generated stub
                if status != cusolver.Status.INTERNAL_ERROR or self._info.sync_and_read_locally(stream_holder) <= 0:
                    raise
            return

        cusolverMp.getrf(
            self._handle,
            self._global_m,
            self._global_n,
            a.compute.data_ptr,
            ia_a,
            ja_a,
            a.desc,
            self._aux["ipiv"].data_ptr,
            self._resolved_spec.compute_cuda_dtype,
            device_wsp.raw_ptr,
            device_wsp.size,
            host_wsp.raw_ptr,
            host_wsp.size,
            self._info.info_device_ptr,
        )

    # ---- solve internals ------------------------------------------------------

    def _call_solve_routine(self, device_wsp, host_wsp, stream_holder) -> None:
        """The raw solve (getrs / potrs), invoked by :meth:`solve`."""
        a = self._operands[self._a_index]
        b = self._operands[self._b_index]
        assert self._info is not None
        ia_a, ja_a = self._resolved_spec.submatrix_iaja[self._a_index]
        ia_b, ja_b = self._resolved_spec.submatrix_iaja[self._b_index]

        # cuSOLVERMp 0.8.0 does not zero the solve's d_info on entry; zero it so a future
        # reader sees 0 on success. Newer versions are correct.
        if self._version == 800:
            self._info.reset_info_device(stream_holder)

        if self._is_cholesky:
            cusolverMp.potrs(
                self._handle,
                self._uplo,
                self._global_n,
                self._nrhs,
                a.compute.data_ptr,
                ia_a,
                ja_a,
                a.desc,
                b.compute.data_ptr,
                ia_b,
                ja_b,
                b.desc,
                self._resolved_spec.compute_cuda_dtype,
                device_wsp.raw_ptr,
                device_wsp.size,
                host_wsp.raw_ptr,
                host_wsp.size,
                self._info.info_device_ptr,
            )
            return

        cusolverMp.getrs(
            self._handle,
            cublas.Operation.N,  # trans=N: getrs only supports non-transposed
            self._global_n,
            self._nrhs,
            a.compute.data_ptr,
            ia_a,
            ja_a,
            a.desc,
            self._aux["ipiv"].data_ptr,
            b.compute.data_ptr,
            ia_b,
            ja_b,
            b.desc,
            self._resolved_spec.compute_cuda_dtype,
            device_wsp.raw_ptr,
            device_wsp.size,
            host_wsp.raw_ptr,
            host_wsp.size,
            self._info.info_device_ptr,
        )
        # getrs info is intentionally not checked: it only writes on an invalid argument
        # (solver-internal bug), and there is no info>0 case for a triangular solve.

    def _dispatch_solution(self, stream_holder) -> Any:
        """Return-path dispatch (outer: operand memory space, inner: in-place).

        The cpu arms go through a D->H copy that stream-syncs internally; the cuda arms
        leave stream work pending and sync explicitly (solve always blocks).
        """
        b = self._operands[self._b_index]
        if self._resolved_spec.memory_space == "cpu":
            assert b.user is not None
            if self._resolved_spec.inplace[self._b_index]:
                b.user.copy_(b.compute, stream_holder=stream_holder)
                out = b.user.tensor
            else:
                # D2H into a fresh CPU tensor; keep the mirror as op-owned scratch for
                # the next solve.
                out = b.compute.to("cpu", stream_holder).tensor
        else:
            if self._resolved_spec.inplace[self._b_index]:
                # No mirror: the solve wrote 'x' into the user's 'b' in place.
                out = b.compute.tensor
            else:
                # Hand the mirror buffer (now holding x) to the caller and null the slot
                # so the object no longer references it; a later solve() / reset_operands
                # reallocates a fresh mirror.
                out = b.compute.tensor
                b.compute.tensor = None
            stream_holder.obj.sync()

        self._logger.info("Solver execution has been completed on rank %d.", self._runtime.rank)
        return out

    # ---- public API -----------------------------------------------------------

    def plan(self, *, stream: utils.AnyStream | int | None = None) -> None:
        """
        Plan the distributed direct solver. This queries cuSOLVERMp for the host and device
        workspace sizes needed by the factorization and the solve.
        Planning is idempotent, so calling it again after a successful plan is a no-op.

        Args:
            stream: {stream}

        .. seealso::
            :meth:`factorize`, :meth:`solve`.
        """
        super().plan(stream=stream)

    @utils.precondition(DistributedOp._check_valid)
    @utils.precondition(DistributedOp._check_valid_operands, "Factorization")
    @utils.precondition(DistributedOp._check_planned, "Factorization")
    def factorize(self, *, stream: utils.AnyStream | int | None = None) -> None:
        """
        Factorize the matrix :math:`a`.

        Depending on the ``qualifiers`` given at construction, this computes either an LU
        factorization with partial pivoting (a general :math:`a`, the default) or a Cholesky
        factorization (a symmetric or Hermitian positive-definite :math:`a`).

        Args:
            stream: {stream}

        Semantics:
            - Each call factorizes the left-hand side ``a`` currently held by the solver.
              With ``inplace_a=True`` (the default), ``a`` is overwritten with its factors,
              so new values must be supplied before :meth:`factorize` is called again.

            - To supply new values, call :meth:`reset_operands` (or
              :meth:`reset_operands_unchecked`) with the new ``a``. This is the only
              supported way when ``a`` is on the CPU or ``inplace_a=False``: the solver
              then works on an internal copy, and changes made directly to ``a`` may not
              be picked up.

            - When ``a`` is on the GPU and ``inplace_a=True``, the solver works on ``a``
              itself, so users may instead modify it in place, for example with
              ``a[:] = a_new``. The solver cannot detect such in-place changes: after
              modifying ``a``, :meth:`factorize` must be called again before
              :meth:`solve`, which would otherwise read the modified ``a`` as if it held
              the factors.

            - A :class:`RuntimeError` is raised on every process if :math:`a` cannot be
              factorized: when :math:`a` is singular for LU, or not positive definite for
              Cholesky. After such a failure ``a`` is left unchanged, except for a GPU
              ``a`` with ``inplace_a=True``, whose contents are then undefined.

        .. seealso::
            :meth:`plan`, :meth:`solve`, :meth:`reset_operands`.
        """
        with self._device_scope:
            self._logger.info("= FACTORIZATION PHASE =")
            # Cleared upfront: a factor call that raises partway leaves the buffer holding
            # neither the user's 'a' nor usable factors, so a stale True from an earlier
            # success would let solve() run on those bytes.
            self._factorized = False

            stream_holder = self._stream_resolver(stream)
            self._logger.info("The specified stream for factorize is %s.", stream_holder)

            # 'a' is the target: the factorization reads it and overwrites it with
            # the factors. _routine_call_ctx re-asserts the factor routine's own
            # workspace size, which a prior solve left sized to the solve request
            # (the shared buffer only grows).
            with self._routine_call_ctx(stream_holder, target_index=self._a_index, sizes_key="factor") as (
                device_wsp,
                host_wsp,
            ):
                self._call_factorization_routine(device_wsp, host_wsp, stream_holder)

            # Unconditional, blocking sync + cross-rank info check; raises on
            # illegal-argument and on the failure a positive info reports (singular
            # for LU, not positive definite for Cholesky).
            #
            # The sole place a factorization failure becomes an exception, including
            # one whose routine also flagged it by failing its own call -- such a
            # routine reports to whichever ranks it ran on, which need not be all
            # of them (a rank owning no part of 'a' may be excused early), so the
            # reduce here is what makes the verdict unanimous. A routine that reduced
            # its own info does not make this redundant; it makes it agree
            # with itself sooner.
            self._sync_and_check_info_collectively(stream_holder, positive_info_message=self._positive_info_message())

            # Deliberately after the info check above, so a failed (e.g. singular)
            # factorization leaves the user's 'a' intact rather than overwriting it with
            # partial factors.
            self._copy_to_user_operand_if_inplace(self._a_index, stream_holder)

            self._factorized = True
            self._logger.info("Factorization has been completed on rank %d.", self._runtime.rank)

    @utils.precondition(DistributedOp._check_valid)
    @utils.precondition(DistributedOp._check_valid_operands, "Solver Execution")
    @utils.precondition(DistributedOp._check_planned, "Solver Execution")
    @utils.precondition(_check_factorized, "Solver Execution")
    def solve(self, *, stream: utils.AnyStream | int | None = None) -> AnyTensor:
        """
        Solve the factorized system :math:`a @ x = b` for :math:`x` using the factors
        from the most recent :meth:`factorize` and the current right-hand side ``b``.

        Args:
            stream: {stream}

        Returns:
            {result}

        Semantics:
            - Each call uses the right-hand side ``b`` currently held by the solver. With
              ``inplace_b=True`` (the default), ``b`` is overwritten with the solution, so
              new values must be supplied before :meth:`solve` is called again.

            - To supply new values, call :meth:`reset_operands` (or
              :meth:`reset_operands_unchecked`) with the new ``b``. This is the only
              supported way when ``b`` is on the CPU or ``inplace_b=False``: the solver
              then works on an internal copy, and changes made directly to ``b`` may not
              be picked up.

            - When ``b`` is on the GPU and ``inplace_b=True``, the solver works on ``b``
              itself, so users may instead modify it in place, for example with
              ``b[:] = b_new``.

        .. seealso::
            :meth:`plan`, :meth:`factorize`, :meth:`reset_operands`.
        """
        with self._device_scope:
            self._logger.info("= SOLVER EXECUTION PHASE =")

            stream_holder = self._stream_resolver(stream)
            self._logger.info("The specified stream for solve is %s.", stream_holder)

            # 'b' is the target: the solve reads it and overwrites it with 'x'.
            # _routine_call_ctx re-asserts the solve's own workspace size, which factorize
            # left sized to the factor request (the shared buffer only grows).
            with self._routine_call_ctx(stream_holder, target_index=self._b_index, sizes_key="solve") as (
                device_wsp,
                host_wsp,
            ):
                self._call_solve_routine(device_wsp, host_wsp, stream_holder)

            return self._dispatch_solution(stream_holder)

    @utils.precondition(DistributedOp._check_valid)
    def reset_operands(
        self,
        *,
        a: AnyTensor | None = None,
        b: AnyTensor | None = None,
        stream: utils.AnyStream | int | None = None,
    ) -> None:
        """
        Reset one or both operands held by this :class:`DirectSolver` instance.

        Args:
            a: New left-hand side, or ``None`` to keep the previous left-hand side.

            b: New right-hand side, or ``None`` to keep the previous right-hand side.

            stream: {stream}

        Semantics:
            - At least one operand is required (all of them after
              :meth:`release_operands`), otherwise a :class:`ValueError` is raised.

            - Each new operand is checked against the one it replaces, and a
              :class:`ValueError` is raised unless:

              - The local shape, strides, and data type match.
              - The package matches.
              - The device matches.

            - The distribution of each operand is fixed at construction and cannot be
              changed by :meth:`reset_operands`.

            - When an operand is on the GPU and its ``inplace_a`` / ``inplace_b`` option
              is ``True``, the solver keeps a reference to the new array and works on it
              directly. Otherwise the new values are copied into the solver's internal
              copy during this call.

            - Resetting ``a`` invalidates the current factorization, so :meth:`factorize`
              must be called again before the next :meth:`solve`.

        .. seealso::
            :meth:`reset_operands_unchecked`, :meth:`release_operands`.
        """
        with self._device_scope:
            # The public keywords are the user's vocabulary; the engine's is operand order.
            self._reset_operands((a, b), stream=stream)  # (_a_index, _b_index)

    # Deliberately undecorated: this is the documented no-validation fast path
    def reset_operands_unchecked(
        self,
        *,
        a: AnyTensor | None = None,
        b: AnyTensor | None = None,
        stream: utils.AnyStream | int | None = None,
    ) -> None:
        """
        {reset_operands_unchecked}
        """
        with self._device_scope:
            self._reset_operands_unchecked((a, b), stream=stream)  # (_a_index, _b_index)

    def release_operands(self) -> None:
        """
        {release_operands}
        """
        super().release_operands()

    def free(self) -> None:
        """
        Free the :class:`DirectSolver` resources.

        It is recommended that the :class:`DirectSolver` object be used within a context
        manager, but if that is not possible this method must be called explicitly to ensure
        the solver's resources are properly cleaned up.

        Calling this method more than once is safe. Once freed, the solver cannot be
        used again: methods such as :meth:`factorize` and :meth:`solve` raise
        :class:`InvalidDirectSolverState`.
        """
        super().free()


@utils.docstring_decorator(GENERIC_DIRECT_SOLVER_DOCUMENTATION, skip_missing=False)
def direct_solver(
    a: AnyTensor,
    b: AnyTensor,
    /,
    *,
    distributions: Sequence[Distribution],
    qualifiers: MatrixQualifier | Sequence[MatrixQualifier] | None = None,
    options: DirectSolverOptions | dict[str, Any] | None = None,
    stream: utils.AnyStream | int | None = None,
) -> AnyTensor:
    """
    Solve the distributed dense linear system :math:`a @ x = b` for :math:`x`. This
    function-form API is a convenience wrapper around the stateful :class:`DirectSolver`
    object and is meant for *single* use (the user needs to perform just one solve, for
    example).

    By default the system is solved with an LU factorization with partial pivoting; passing
    a symmetric or Hermitian positive-definite ``qualifiers`` for :math:`a` selects a
    Cholesky factorization instead (see the ``qualifiers`` argument and `Semantics`_).

    Args:
        a: {a}

        b: {b}

        distributions: {distributions}

        qualifiers: {qualifiers}

        options: {options}

        stream: {stream}

    Returns:
        {result}

    Semantics:
        {semantics}

    Requirements:
        {requirements}

    .. seealso::
        :class:`DirectSolver`, :class:`DirectSolverOptions`.

        :ref:`NCCL communicator splits <distributed-nccl-communicator-splits>`

    Examples:

        >>> import numpy as np
        >>> import nvmath.distributed
        >>> from nvmath.distributed.distribution import Slab
        >>> from nvmath.distributed.linalg import direct_solver

        Get the process group used to initialize nvmath.distributed (for information on
        initializing ``nvmath.distributed``, you can refer to the documentation or to the
        direct solver examples in `nvmath/examples/distributed/linalg/generic/direct_solver
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/
        generic/direct_solver>`_):

        >>> process_group = nvmath.distributed.get_context().process_group

        Get my process rank and the total number of processes:

        >>> rank = process_group.rank
        >>> nranks = process_group.nranks

        We will solve the dense square system :math:`a @ x = b`, where :math:`a` has shape
        ``(n, n)`` and :math:`b` has shape ``(n, nrhs)``. Both operands use a
        :class:`~nvmath.distributed.distribution.Slab` distribution, so each process owns a
        contiguous block of rows of the global matrices (chosen here for convenience of
        exposition; a :class:`~nvmath.distributed.distribution.BlockCyclic` distribution is
        generally preferred for :math:`a`, as it improves load balancing across processes).

        Create the local row slabs on the CPU (cuSOLVERMp requires column-major), and make
        the global :math:`a` diagonally dominant so the system is well-conditioned. The
        diagonal entry ``a[i, i]`` of this rank's row band is at local position
        ``[k, rank * local_n + k]``:

        >>> n, nrhs = 256, 8
        >>> local_n = n // nranks  # assume n is divisible by the process count
        >>> rng = np.random.default_rng(rank)
        >>> a = rng.random((local_n, n)).astype(np.float64, order="F")
        >>> b = rng.random((local_n, nrhs)).astype(np.float64, order="F")
        >>> idx = np.arange(local_n)
        >>> a[idx, rank * local_n + idx] += n

        Solve the system with a single call to :func:`direct_solver`. By default the
        solution :math:`x` overwrites ``b`` in place and is returned, so ``x`` is a NumPy
        ndarray with the same distribution and local shape as ``b``:

        >>> distributions = [Slab.X, Slab.X]
        >>> x = direct_solver(a, b, distributions=distributions)
        >>> assert x is b

        Options can be provided to control the behavior of the operation using the
        ``options`` argument (see :class:`DirectSolverOptions`), and a ``qualifiers``
        argument can be provided to describe :math:`a` and select the factorization (it
        defaults to a general matrix, which uses LU).

    Notes:
        - This function is a convenience wrapper around :class:`DirectSolver` and is
          specifically meant for *single* use. To amortize the cost of the factorization
          across multiple right-hand sides, use the stateful :class:`DirectSolver` API.

    Further examples can be found in the
    `nvmath/examples/distributed/linalg/generic/direct_solver
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/
    generic/direct_solver>`_
    directory.
    """
    with DirectSolver(a, b, distributions=distributions, qualifiers=qualifiers, options=options, stream=stream) as solver:
        solver.plan(stream=stream)
        solver.factorize(stream=stream)
        return solver.solve(stream=stream)
