# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0


__all__ = (
    "DirectSolver",
    "direct_solver",
    "InvalidDirectSolverState",
    "DirectSolverOptions",
    "FactorizeInfo",
)


import itertools
import logging
import warnings
from collections.abc import Callable, Sequence
from typing import Any, TypeAlias, cast

import numpy as np

from nvmath import memory
from nvmath._internal._numpy_utils import get_numpy_ndarray_ptr
from nvmath._internal._strides_helpers import compute_strides
from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes, _NoTimingValue
from nvmath._internal.stream.resolution import StatefulCudaStreamResolver, create_stream_resolver_for_stateful_api
from nvmath._internal.utils import check_no_lazy_conjugation
from nvmath._internal.workspace import Workspace, get_pinned_memory_resource
from nvmath.bindings import cublas, cusolver, cusolverDn
from nvmath.internal import tensor_wrapper, typemaps, utils
from nvmath.internal.tensor_ifc import TensorHolder
from nvmath.internal.tensor_ifc_ndbuffer import NDBufferTensor
from nvmath.internal.tensor_ifc_numpy import CudaTensor
from nvmath.linalg._internal import solver_utils
from nvmath.linalg._internal.solver_utils import SolverBackend
from nvmath.linalg._internal.utils import get_handle
from nvmath.linalg.generic import ExecutionCUDA
from nvmath.linalg.generic._configuration.solver_configuration import (
    DirectSolverOptions,
    FactorizeInfo,
)
from nvmath.linalg.qualifiers import MatrixQualifier

AnyTensor: TypeAlias = tensor_wrapper.AnyTensor


# Shared doc fragments for the dense direct linear solver public API.
GENERIC_DIRECT_SOLVER_DOCUMENTATION: dict = utils.COMMON_SHARED_DOC_MAP.copy()
GENERIC_DIRECT_SOLVER_DOCUMENTATION.update(
    {
        "a": r"""\
The dense operand (or sequence of operands) representing the left-hand side (LHS) of the system
of equations: a square matrix ``a`` (or batch of square ``(n, n)`` matrices) for ``a @ x = b``.
The LHS may be a (sequence of) :class:`numpy.ndarray`, :class:`cupy.ndarray`, and
:class:`torch.Tensor`. For *batched* input, ``a`` can also be a single tensor of shape
``(*batch_shape, n, n)`` (implicit batching) or a :class:`list` or :class:`tuple` of matrices of
the *same* shape. Refer to the **Semantics** section for details.\
""".replace("\n", " "),
        "b": r"""\
The ndarray/tensor or (sequence of ndarray/tensors) representing the dense right-hand side (RHS) of
the system of equations. The RHS operand may be a (sequence of) :class:`numpy.ndarray`,
:class:`cupy.ndarray`, and :class:`torch.Tensor`. Unbatched shapes are ``(n,)`` or ``(n, nrhs)``;
with batching parallel to ``a``, use a :class:`list` / :class:`tuple` of 1D/2D arrays (explicit) or a
single tensor ``(*batch_shape, n, nrhs)`` (implicit). The package and device must match ``a``. Refer
to the **Semantics** section for details.\
""".replace("\n", " "),
        "options": r"""\
Specify options for the direct linear solver as a :class:`DirectSolverOptions` object. Alternatively, a
`dict` containing the parameters for the ``DirectSolverOptions`` constructor can also be
provided. If not specified, the value will be set to the default-constructed ``DirectSolverOptions``
object.\
""".replace("\n", " "),
        "execution": r"""\
Specify execution space options for the direct solver as an :class:`ExecutionCUDA` object. Alternatively, a
string (``"cuda"``) or a ``dict`` with a ``"name"`` of ``"cuda"`` and optional
``device_id`` relevant to the given execution space. The default execution space is ``"cuda"`` and the
corresponding :class:`ExecutionCUDA` will be default-constructed on device 0. CPU operands are executed
on the selected CUDA device as needed.\
""".replace("\n", " "),
        "qualifiers": r"""\
If desired, describe the LHS operand ``a`` with a :class:`numpy.ndarray` holding a single
:class:`~nvmath.linalg.matrix_qualifiers_dtype` element, as returned by
:meth:`GeneralMatrixQualifier.create`, :meth:`HermitianMatrixQualifier.create` or
:meth:`SymmetricMatrixQualifier.create`. The qualifier selects a factorization based on
the claimed matrix structure and properties; by default a general matrix and LU
factorization are assumed. See :ref:`Semantics <generic-direct-solver-semantics>` for the
selection rules and batching limitations, and :ref:`matrix-tensor-qualifiers` for details
about qualifiers.\
""".replace("\n", " "),
        "result": r"""\
The result of the specified direct linear solve, ``x``, which has the same batching structure
as the RHS ``b`` (a single array/tensor, or a sequence of ndarray/tensors, each the same shape as
the corresponding tensor in ``b``), a dtype matching ``a`` and ``b``, and device and package
placement consistent with the chosen execution and operands.\
""".replace("\n", " "),
        "return_info": r"""\
If ``True``, return a :class:`FactorizeInfo` object alongside the solution.
If ``False``, return only the solution. This option does not force
synchronization. The default is ``False``.\
""".replace("\n", " "),
        "factorize_returns": r"""\
A :class:`FactorizeInfo` object holding the device factorization status. Call
:meth:`FactorizeInfo.get_value` to copy the status to host memory.\
""".replace("\n", " "),
        "direct_solver_returns": r"""\
If ``return_info`` is ``False``, the result of the specified direct linear
solve, ``x``, which has the same batching structure as the RHS ``b`` (a
single array/tensor, or a sequence of ndarray/tensors, each the same shape
as the corresponding tensor in ``b``), a dtype matching ``a`` and ``b``,
and device and package placement consistent with the chosen execution and
operands. Otherwise, a 2-tuple of that result and a :class:`FactorizeInfo`
object.\
""".replace("\n", " "),
        "semantics": r"""\
        The dense direct linear solver solves :math:`a @ x = b` for ``x`` given the left-hand side
        (LHS) ``a`` and the right-hand side (RHS) ``b`` (square dense :math:`a`, dense ``b``), using
        a factorization and triangular solves on the target device. The factorization is an LU
        decomposition by default, a Cholesky decomposition when ``qualifiers`` claims a Hermitian
        positive definite LHS (symmetric positive definite for a real dtype), and a Bunch-Kaufman
        decomposition when it claims symmetry without positive definiteness.

        * **Non-batched:** ``a`` is a square ``(n, n)`` matrix; ``b`` is a vector
          ``(n,)`` or a matrix ``(n, nrhs)`` (one or more right-hand sides). The
          solve runs on the selected CUDA device using **cuSOLVER**.

        * **Batched** (explicit or implicit): the solve uses batched APIs, so in
          one call every batch entry shares the *same* system size :math:`n` (all
          ``(n, n)`` ``a``). For ``b``, explicit batching uses per-item shapes
          ``(n,)`` or ``(n, m)``; implicit batching uses ``(*batch_shape, n, nrhs)``.
          If ``a`` and ``b`` are implicitly batched, they must share the same leading
          ``batch_shape`` where applicable. The LHS and RHS batching forms may differ
          (for example, a sequence of ``a`` with an implicitly batched ``b``, or the
          reverse) as long as the number of batch entries is the same for ``a`` and
          ``b``. LU uses the **cuBLAS** batched APIs and Cholesky the **cuSOLVER**
          ones; both accept any ``nrhs``. Bunch-Kaufman does not support batched
          input.

        .. seealso:: :class:`nvmath.sparse.advanced.DirectSolver` for
           :math:`a` as a **sparse** CSR matrix (a different feature set and
           backend).
""".strip(),
        "direct_solver_note": r""".. note::

        - Currently supported dtypes are: ``float32``, ``float64``, ``complex64``,
          ``complex128`` for both ``a`` and ``b``.
        - If users provide ``options.handle``, it is used on the cuSOLVER paths,
          which are non-batched execution and batched Cholesky. In batched LU
          execution (cuBLAS path), the provided handle is ignored and an internal
          cached cuBLAS handle is used.
        - When ``inplace_a=True`` or ``inplace_b=True`` for batched execution,
          users are responsible for ensuring that the LHS and RHS batch entries do
          not overlap in memory.
""",
        "reset_operands_inplace_note": r""".. note::

            When ``inplace_a=True`` or ``inplace_b=True`` and the input operands
            reside on the GPU, replacement operands must have the same layout as the
            original operands. CPU operands are copied through internal GPU buffers, so
            this layout restriction does not apply to CPU inputs.""",
        "factorize_return_info_note": r""".. note::

            The ``return_info`` option is independent of the ``blocking`` option.

            During blocking execution, :meth:`FactorizeInfo.raise_if_failed` is
            called internally before this function returns, so setting
            ``return_info=True`` is not necessary.

            During non-blocking execution, users are responsible for checking the
            returned status with :meth:`FactorizeInfo.get_value` or
            :meth:`FactorizeInfo.raise_if_failed`, so setting ``return_info=True``
            is recommended. Accessing the status may block while it is copied to
            host memory.""",
    }
)
GENERIC_DIRECT_SOLVER_DOCUMENTATION["release_operands"] = utils._release_operand_docstring(
    True,
    version_added=None,
    execution_methods=("factorize", "solve"),
    extra_copy_condition=", or when ``inplace_a`` / ``inplace_b`` is ``False``",
)


class InvalidDirectSolverState(Exception):
    """
    Raised when a :class:`DirectSolver` instance (or a method on it) is used after
    :meth:`DirectSolver.free` has run and resources are invalid.
    """


@utils.docstring_decorator(GENERIC_DIRECT_SOLVER_DOCUMENTATION, skip_missing=False)
class DirectSolver:
    r"""
    Create a stateful object that encapsulates the specified dense direct linear solver
    computations and required resources. This object ensures the validity of resources during
    use and releases them when they are no longer needed to prevent misuse.

    This object encompasses all functionality of the function-form API
    :func:`~nvmath.linalg.direct_solver`, which is a
    convenience wrapper around it. The stateful object also allows amortization of preparatory
    costs (for example :meth:`plan` and :meth:`factorize`) when the same size and layout
    are reused, including after :meth:`reset_operands` to update ``a``/``b``.

    Using the stateful object typically involves the following steps:

    1. **Problem specification**: Initialize the object with ``a``, ``b``, and optional
       ``options`` / ``execution`` / ``stream``.
    2. **Preparation**: :meth:`plan` in preparation for factorization (see **Semantics**).
    3. **Execution**: :meth:`factorize`, then :meth:`solve` to obtain ``x`` (or :meth:`solve`
       again with the same ``a`` and an updated ``b`` after :meth:`reset_operands` when the
       matrix or RHS values change without recreating the solver).
    4. **Resource management**: Release resources with :meth:`free` or by using a ``with`` block.

    More detail on what each phase is doing (planning, factorization, and solve) can be
    seen in the logs by passing a :class:`logging.Logger` in :class:`DirectSolverOptions`,
    or by configuring the root logger that :class:`DirectSolverOptions` uses by default, for
    example:

    >>> import logging
    >>> logging.basicConfig(
    ...     level=logging.INFO,
    ...     format="%(asctime)s %(levelname)-8s %(message)s",
    ...     datefmt="%m-%d %H:%M:%S",
    ... )

    Args:
        a: {a}
        b: {b}
        options: {options}
        execution: {execution}
        stream: {stream}
        qualifiers: {qualifiers}

    .. _generic-direct-solver-semantics:

    Semantics:
        {semantics}

    Thread Safety:
        A :class:`DirectSolver` instance should only be used by its creating thread; it is
        not safe to use concurrently from multiple threads. The free function
        :func:`~nvmath.linalg.direct_solver` creates a fresh instance per call and is safe
        to call concurrently from multiple threads.

    {direct_solver_note}

    .. note::
        PyTorch lazy flags, including conjugation (e.g., ``a.conj()``), are not supported
        and must be resolved by the caller (see :ref:`pytorch-lazy-flags`).

    .. seealso:: :func:`~nvmath.linalg.direct_solver`, :class:`DirectSolverOptions`, :class:`ExecutionCUDA`, and
        :class:`nvmath.sparse.advanced.DirectSolver` (sparse ``a``).

    Examples:

        Non-batched :class:`numpy.ndarray` operands: build a well-conditioned
        :math:`n \times n` system and solve with :meth:`plan`, :meth:`factorize`, and
        :meth:`solve` inside a context manager so that :meth:`free` is called
        automatically:

        >>> import numpy as np
        >>> import nvmath.linalg as la
        >>>
        >>> n = 4
        >>> rng = np.random.default_rng(0)
        >>> a = rng.standard_normal((n, n), dtype=np.float64)
        >>> a = a + n * np.eye(n, dtype=np.float64)
        >>> b = np.ones(n, dtype=np.float64)
        >>>
        >>> with la.DirectSolver(a, b) as solver:
        ...     solver.plan()
        ...     info = solver.factorize()
        ...     x = solver.solve()
        >>> x.shape
        (4,)

        The same call pattern applies to :class:`cupy.ndarray` and
        :class:`torch.Tensor` on the default CUDA device when the operands
        already live on the GPU, and to batching; see **Semantics** and the
        example-tree link below. Further worked examples (implicit batching,
        :meth:`reset_operands`, streams) are in
        `generic direct solver examples
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/linalg/generic/direct_solver>`_
        on GitHub.

    """  # noqa: W505

    def __init__(
        self,
        a: AnyTensor,
        b: AnyTensor,
        options: DirectSolverOptions | dict[str, Any] | None = None,
        execution: ExecutionCUDA | str | dict[str, Any] | None = None,
        stream: utils.AnyStream | int | None = None,
        qualifiers: MatrixQualifier | None = None,
    ):
        # Process options.
        self.options: DirectSolverOptions = utils.check_or_create_options(
            DirectSolverOptions, options, "direct linear solver options"
        )  # type: ignore[assignment]
        self.inplace_a = self.options.inplace_a
        self.inplace_b = self.options.inplace_b

        # Process execution options. The default execution space is CUDA.
        self.execution_options = utils.check_or_create_one_of_options(
            (ExecutionCUDA,), execution, "execution options", default_name="cuda"
        )

        self.logger = self.options.logger if self.options.logger is not None else logging.getLogger()
        log_info = self.logger.isEnabledFor(logging.INFO)
        log_debug = self.logger.isEnabledFor(logging.DEBUG)
        if log_info:
            self.logger.info("= SPECIFICATION PHASE =")

        # Wrap operands, check dtypes/devices, and validate LHS/RHS batching consistency.
        (
            self.lhs_backup,
            self.lhs_batch_info,
            self.rhs_backup,
            self.rhs_batch_info,
            self.n,
            self.nrhs,
            self.package,
            self.input_device_id,
            self.dtype_name,
            lhs_layout,
            rhs_layout,
        ) = solver_utils.parse_solver_operands(
            a,
            b,
            check_inplace_a_layout=self.inplace_a,
            check_inplace_b_layout=self.inplace_b,
        )
        check_no_lazy_conjugation(self.lhs_backup, name="operand 'a'")
        check_no_lazy_conjugation(self.rhs_backup, name="operand 'b'")

        self.memory_space = solver_utils.get_single_or_sequence_attr(self.lhs_backup, "device")
        if self.memory_space == "cuda":
            # When the operands are on device,
            # we respect the device id of the operands over execution options.
            self.execution_device = solver_utils.get_single_or_sequence_attr(self.lhs_backup, "device_id")
            self.copy_across_memspace = False
        else:
            # When the operands are on CPU,
            # we use the device id from execution options.
            self.execution_device = self.execution_options.device_id
            self.copy_across_memspace = True

        self.blocking = self.options.blocking != "auto" or self.copy_across_memspace

        # As long as we restrict a stateful DirectSolver object to be used only by its
        # creating thread (see Thread Safety section in the docstring),
        # we can cache `ThreadLocalCudaScopes(...).local` here once on the
        # constructing thread, so that it always resolves to the same
        # per-thread `_Scopes`.
        self._cuda_scopes = ThreadLocalCudaScopes(self.execution_device, self.blocking).local
        self._device_scope = self._cuda_scopes.device_scope

        with self._device_scope:
            if self.blocking:
                self.call_prologue = "This call is blocking and will return only after the operation is complete."
            else:
                self.call_prologue = (
                    "This call is non-blocking and will return immediately after the operation is launched on the device."
                )

            # LHS/RHS batching consistency is already validated in parse_solver_operands.
            # Use LHS metadata for batched flag and batch_count.
            self.batched = self.lhs_batch_info.explicitly_batched or self.lhs_batch_info.implicitly_batched
            self.batch_count = self.lhs_batch_info.batch_count
            self.cuda_dtype = typemaps.NAME_TO_DATA_TYPE[self.dtype_name]

            # A Hermitian or symmetric LHS qualifier selects Cholesky (POTRF/POTRS) when it
            # claims positive definiteness and Bunch-Kaufman (SYTRF/SYTRS) when it does not,
            # while no such qualifier selects LU; batching then picks the plain or the
            # *Batched routine form. uplo is only read on the two triangular backends.
            #
            # Operand forms accepted by every backend:
            #   - Non-batched: lhs/a: (n, n); rhs/b: (n,) or (n, nrhs)
            #   - Explicit batching: lhs/a: list/tuple of (n, n);
            #                        rhs/b: list/tuple of (n,) or (n, nrhs)
            #   - Implicit batching: lhs/a: (*batch_shape, n, n);
            #                        rhs/b: (*batch_shape, n, nrhs)
            self.backend, self.uplo = solver_utils.parse_solver_backend(qualifiers, self.dtype_name, self.batched)
            if (
                self.backend
                in (
                    SolverBackend.CUBLAS_GETRF_GETRS_BATCHED,
                    SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED,
                    SolverBackend.CUSOLVER_SYTRF_SYTRS,
                )
                and self.dtype_name not in solver_utils.SUPPORTED_DTYPE_NAMES
            ):
                raise ValueError(
                    f"The dtype {self.dtype_name} is not supported by the {self.backend.name} backend. "
                    f"The supported dtypes are {', '.join(sorted(solver_utils.SUPPORTED_DTYPE_NAMES))}."
                )
            if log_info:
                self.logger.info(f"Execution will be performed using the {self.backend.name} backend.")

            if (
                self.backend
                in (
                    SolverBackend.CUSOLVER_POTRF_POTRS,
                    SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED,
                )
                and cusolver.get_version() == solver_utils.CUSOLVER_VERSION_MISSING_POTRF_STATUS
            ):
                warnings.warn(
                    "cuSOLVER 11.4.2, from CUDA 12.0.0, may not report a Cholesky factorization that failed on a negative "
                    "pivot: factorize() may report success while the factor and the solution hold NaNs. Check the "
                    "solution for NaNs, or upgrade to CUDA 12.0.1 (cuSOLVER 11.4.3) or newer.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            # Cache the backend traits the branches below key off.
            self.requires_f_order = self.backend.requires_f_order
            self.requires_pointer_arrays = self.backend.requires_pointer_arrays

            self.input_operand_class = solver_utils.get_single_or_sequence_attr(self.lhs_backup, "__class__")
            if self.copy_across_memspace and self.package == "numpy":
                self.internal_operand_class = self.input_operand_class.device_tensor_class
            else:
                self.internal_operand_class = self.input_operand_class

            # DirectSolver only supports ExecutionCUDA for now, so the factory always
            # returns a StatefulCudaStreamResolver, whose __call__ returns a StreamHolder
            # rather than the protocol's StreamHolder | None. Casting once here lets
            # mypy treat every resolver call as non-optional, so we can avoid having to
            # use `type: ignore` or a None check. Relax if/when CPU execution is added.
            self._stream_resolver = cast(
                StatefulCudaStreamResolver,
                create_stream_resolver_for_stateful_api(
                    operand_package=self.package,  # raw operand package deduced in parse_solver_operands above
                    operand_device_id=self.input_device_id,
                    execution_space="cuda",
                    execution_device_id=self.execution_device,
                    logger=self.logger,
                ),
            )

            # Get the wrapped input shapes:
            #   - For explicit batching, this represents the per-batch shapes.
            #   - For implicit batching or non-batched, this represents the full tensor
            # shape.
            self.lhs_shape = solver_utils.get_single_or_sequence_attr(self.lhs_backup, "shape")  # type: ignore[assignment]
            self.rhs_shape = solver_utils.get_single_or_sequence_attr(self.rhs_backup, "shape")  # type: ignore[assignment]

            if log_info:
                if self.batched:
                    self.logger.info("Batched problem specification:")
                    self.logger.info(f"  dtype: {self.dtype_name}")
                    self.logger.info(f"  lhs shape(s): {self.lhs_shape!r}")
                    self.logger.info(f"  rhs shape(s): {self.rhs_shape!r}")
                    self.logger.info(f"  lhs batching: {self.lhs_batch_info}")
                    self.logger.info(f"  rhs batching: {self.rhs_batch_info}")
                else:
                    self.logger.info("Non-batched problem specification:")
                    self.logger.info(f"  dtype: {self.dtype_name}")
                    self.logger.info(f"  lhs shape(s): {self.lhs_shape!r}")
                    self.logger.info(f"  rhs shape(s): {self.rhs_shape!r}")

            # lhs_backup/rhs_backup wrap the user operands and keep them available for
            # reset/retry flows when their inplace option is False.
            # lhs/rhs are internal execution buffers otherwise.
            stream_holder = self._stream_resolver(stream)

            # Keep track of the lhs/rhs allocation streams to ensure
            # proper ordering in free() and release_operands().
            self.input_lhs_layout = lhs_layout
            self.input_rhs_layout = rhs_layout

            if self.inplace_a and not self.copy_across_memspace:
                if lhs_layout is None:
                    raise RuntimeError("Internal error: inplace_a LHS layout was not computed.")
                # Rejected for both dtypes, even though a real symmetric LHS could be
                # absorbed by flipping uplo, so that the supported layouts do not depend
                # on the dtype. See SolverBackend.requires_f_order.
                if self.requires_f_order and lhs_layout.order != "F":
                    raise ValueError(
                        f"The {self.backend.name} backend requires a column-major LHS execution buffer, but 'a' is "
                        f"{lhs_layout.order}-ordered and inplace_a is True. Pass a column-major "
                        "(Fortran-ordered) 'a', or set inplace_a to False."
                    )
                self.lhs = self.lhs_backup
                self.lhs_backup = None
                self.lhs_mirror_stream = None
                self.lhs_layout = lhs_layout
            else:
                self.lhs = self._create_empty_lhs(stream_holder)
                solver_utils.copy_operands(self.lhs, self.lhs_backup, stream_holder)
                self.lhs_layout = solver_utils.LHSLayout("F", self.n)
                if log_debug:
                    self.logger.debug("lhs/a has been copied to the execution space for the linear solver...")
            # GETRF always factorizes the column-major view of lhs. For C-order input
            # that view is A.T, so GETRS uses op=T to solve against the original A.
            self.getrs_operation = cublas.Operation.N if self.lhs_layout.order == "F" else cublas.Operation.T
            # Whether the execution LHS buffer contains the same values as the source LHS.
            # For device-resident inplace_a, these are the same allocation, so this remains
            # True and freshness is user-managed.
            self.lhs_synced = True

            if self.inplace_b and not self.copy_across_memspace:
                if rhs_layout is None:
                    raise RuntimeError("Internal error: inplace_b RHS layout was not computed.")
                self.rhs = self.rhs_backup
                self.rhs_backup = None
                self.rhs_mirror_stream = None
                self.rhs_layout = rhs_layout
            else:
                self.rhs = self._create_empty_rhs(stream_holder)
                solver_utils.copy_operands(self.rhs, self.rhs_backup, stream_holder)
                self.rhs_layout = solver_utils.get_rhs_layout(self.rhs, self.nrhs, check_inplace_compatible_strides=False)
            # Whether the execution RHS buffer contains the same values as the source RHS.
            # For device-resident inplace_b, these are the same allocation, so this remains
            # True
            # and freshness is user-managed.
            self.rhs_synced = True
            if log_debug:
                self.logger.debug("rhs/b has been copied to the execution space for the linear solver...")

            # Resources held per backend, with typical buffer shapes:
            #
            #   CUSOLVER_GETRF_GETRS: own or user handle, params, solve_info (1,) int32,
            #     plus a (n,) int64 pivot buffer.
            #   CUBLAS_GETRF_GETRS_BATCHED: cached internal handle, a (batch_count, n) int32
            #     pivot buffer, plus (batch_count,) uint64 LHS/RHS pointer arrays.
            #     No params and no solve_info.
            #   CUSOLVER_POTRF_POTRS: own or user handle, params, solve_info (1,) int32.
            #     No pivots.
            #   CUSOLVER_POTRF_POTRS_BATCHED: own or user handle, solve_info (1,) int32,
            #     plus uint64 LHS/RHS pointer arrays with batch_count entries for one RHS,
            #     or batch_count * nrhs entries for multiple RHS. No params and no pivots.
            #   CUSOLVER_SYTRF_SYTRS: own or user handle, solve_info (1,) int32, plus both a
            #     (n,) int32 pivot buffer for SYTRF and a (n,) int64 one for SYTRS.
            #     No params.
            #
            self.solve_info_device: CudaTensor | None = None
            if self.backend == SolverBackend.CUBLAS_GETRF_GETRS_BATCHED:
                # When execution is dispatched to cuBLAS, the provided handle is ignored.
                # A cached handle is reused when available; otherwise one is created and
                # cached.
                if self.options.handle is not None:
                    warnings.warn(
                        "Batched LU execution is performed with cuBLAS, so the provided handle is ignored. "
                        "To avoid this warning, leave 'options.handle' unset for this problem specification.",
                        UserWarning,
                        stacklevel=2,
                    )

                # get the cached cublas handle
                self.handle = get_handle(self.execution_device, binding="cublas")
                if log_info:
                    self.logger.info("A cached cuBLAS handle has been retrieved or created.")

                self.own_handle = False
            else:
                assert self.backend in (
                    SolverBackend.CUSOLVER_GETRF_GETRS,
                    SolverBackend.CUSOLVER_POTRF_POTRS,
                    SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED,
                    SolverBackend.CUSOLVER_SYTRF_SYTRS,
                ), "Internal Error."

                self.solve_info_device = CudaTensor.empty(
                    (1,), self.execution_device, dtype="int32", stream_holder=stream_holder
                )
                if log_debug:
                    self.logger.debug("Allocating info in the execution space for the linear solver execution...")
                if self.options.handle is None:
                    self.handle = cusolverDn.create()
                    self.own_handle = True
                    if log_info:
                        self.logger.info("A cusolverDn handle has been created.")
                else:
                    self.handle = self.options.handle
                    self.own_handle = False

            self.params = None
            if self.backend.requires_params:
                self.params = cusolverDn.create_params()
                if log_info:
                    self.logger.info("A cusolverDn params object has been created.")

            # Create pivot buffers for the backends that pivot. One buffer usually serves
            # both the factorization and the solve; when the two routines expect different
            # pivot dtypes, each gets its own and factorize() widens the pivots from one
            # into the other.
            self.factorize_pivot: TensorHolder | None = None
            self.solve_pivot: TensorHolder | None = None
            if (pivot_dtypes := self.backend.pivot_dtypes) is not None:
                factorize_pivot_dtype, solve_pivot_dtype = pivot_dtypes
                pivot_shape = (self.batch_count, self.n) if self.batched else (self.n,)
                self.factorize_pivot = self._create_internal_operand(pivot_shape, factorize_pivot_dtype, stream_holder)
                if solve_pivot_dtype == factorize_pivot_dtype:
                    self.solve_pivot = self.factorize_pivot
                else:
                    self.solve_pivot = self._create_internal_operand(pivot_shape, solve_pivot_dtype, stream_holder)

            self.lhs_pointers: TensorHolder | None = None
            self.rhs_pointers: TensorHolder | None = None
            self.lhs_ptr_tiling: solver_utils.PointerTiling | None = None
            self.rhs_ptr_tiling: solver_utils.PointerTiling | None = None
            if self.requires_pointer_arrays:
                # potrsBatched solves one right-hand side per batch entry, so batched
                # Cholesky covers nrhs > 1 by handing it every column as an entry of its
                # own, which takes batch_count * nrhs pointers on both sides (see solve()).
                if self.backend == SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED and self.nrhs > 1:
                    self.lhs_ptr_tiling = solver_utils.PointerTiling(count=self.nrhs, stride=0)
                    self.rhs_ptr_tiling = solver_utils.PointerTiling(count=self.nrhs, stride=self.rhs_layout.ldb)
                # Per-batch device pointers for the *Batched APIs: explicit batching gathers
                # data_ptr from each wrapped tensor; implicit batching uses batch_indices on
                # one strided tensor.
                if self.lhs_batch_info.implicitly_batched:
                    self.lhs_batch_indices = tuple(itertools.product(*list(map(range, self.lhs_batch_info.batch_shape))))  # type: ignore[assignment]
                else:
                    self.lhs_batch_indices = None  # type: ignore[assignment]
                self.lhs_pointers = solver_utils.get_operands_ptr_array(
                    self.lhs, self.lhs_batch_indices, self.lhs_ptr_tiling
                ).to(device_id=self.execution_device, stream_holder=stream_holder)
                if self.rhs_batch_info.implicitly_batched:
                    self.rhs_batch_indices = tuple(itertools.product(*list(map(range, self.rhs_batch_info.batch_shape))))  # type: ignore[assignment]
                else:
                    self.rhs_batch_indices = None  # type: ignore[assignment]
                self.rhs_pointers = solver_utils.get_operands_ptr_array(
                    self.rhs, self.rhs_batch_indices, self.rhs_ptr_tiling
                ).to(device_id=self.execution_device, stream_holder=stream_holder)

            # Stream used when allocating handles/pointers above; free() may wait on it.
            self.resource_alloc_stream = stream_holder.obj

            self.solver_planned = False
            self.solver_factorized = False
            # Last GPU event from factorize/solve; free() waits so teardown cannot race
            # kernels.
            self.last_compute_event = None

            self._operands_released = False

            # Set memory allocator.
            memory_package = "cuda" if self.package == "numpy" else self.package
            self.allocator = (
                self.options.allocator
                if self.options.allocator is not None
                else memory._MEMORY_MANAGER[memory_package](self.execution_device, self.logger)
            )

            # resolution deferred until plan() is called
            self._factorize_func: Callable | None = None
            self._solve_func: Callable | None = None
            # SYTRF alone takes its workspace size in elements rather than bytes.
            self._factorize_lwork: int = 0

            # Workspace lifecycle is managed by `Workspace` (allocate-on-demand,
            # reuse, exception cleanup, stream-ordered free).
            self.device_workspace = Workspace(
                self.allocator,
                self.logger,
                label="device workspace",
                device_id=self.execution_device,
            )
            # cuSOLVER getrf/potrf may use host workspace during factorization. Use pinned
            # host memory so Workspace can order its lifetime on the compute stream.
            # Prefer PinnedMemoryResource when runtime support is available; otherwise
            # fall back to synchronous LegacyPinnedMemoryResource.
            host_mr = get_pinned_memory_resource(self.execution_device)
            self.host_workspace = Workspace(
                host_mr, device_id=self.execution_device, logger=self.logger, label="host workspace"
            )

            self.valid_state = True
            if log_info:
                self.logger.info("The DirectSolver operation has been created.")

    def _check_valid_solver(self, *args, **kwargs):
        """
        Check if the DirectSolver object is alive and well.
        """
        if not self.valid_state:
            raise InvalidDirectSolverState("The DirectSolver object cannot be used after resources are free'd")

    def _check_planned(self, *args, **kwargs):
        what = kwargs["what"]
        if not self.solver_planned:
            raise RuntimeError(f"{what} cannot be performed before plan() has been called.")

    def _check_factorized(self, *args, **kwargs):
        what = kwargs["what"]
        if not self.solver_factorized:
            raise RuntimeError(f"{what} cannot be performed before factorize() has been called.")

    def _check_valid_operands(self, *args, **kwargs):
        """
        Check if the operands are available for the operation.
        """
        what = kwargs["what"]
        if self._operands_released:
            raise RuntimeError(
                f"{what} cannot be performed after the operands have been released. "
                f"Use reset_operands() to provide new operands before performing the {what.lower()}."
            )

    def _check_lhs_layout(self, lhs_layout):
        expected_layout = self.input_lhs_layout if self.copy_across_memspace and self.inplace_a else self.lhs_layout
        if lhs_layout != expected_layout:
            raise ValueError(
                f"The layout of 'a' ({lhs_layout}) must match the original layout ({expected_layout}) when inplace_a is True."
            )

    def _check_rhs_layout(self, rhs_layout):
        expected_layout = self.input_rhs_layout if self.copy_across_memspace and self.inplace_b else self.rhs_layout
        if rhs_layout != expected_layout:
            raise ValueError(
                f"The layout of 'b' ({rhs_layout}) must match the original layout ({expected_layout}) when inplace_b is True."
            )

    @utils.precondition(_check_valid_solver)
    def release_operands(self):
        """
        {release_operands}
        """
        if self._operands_released:
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("Operands have already been released; nothing to do.")
            return

        with self._device_scope:
            if self.lhs_mirror_stream is not None:
                if self.last_compute_event is not None:
                    self.lhs_mirror_stream.wait(self.last_compute_event)
                self.lhs_mirror_stream = None
            if self.rhs_mirror_stream is not None:
                if self.last_compute_event is not None:
                    self.rhs_mirror_stream.wait(self.last_compute_event)
                self.rhs_mirror_stream = None

            def release_wrapped_reference(wrapped_ops):
                if isinstance(wrapped_ops, Sequence):
                    for op in wrapped_ops:
                        op.tensor = None
                else:
                    wrapped_ops.tensor = None

            # When possible, we keep the TensorHolder wrappers alive and only release the
            # internal tensor reference so that reset_operands_unchecked can reuse them
            # without re-wrapping.
            # When inplace_a is True on device operands, the user operand is self.lhs
            # directly. CPU inplace keeps the user operand in self.lhs_backup.
            if self.inplace_a and not self.copy_across_memspace:
                release_wrapped_reference(self.lhs)
            else:
                release_wrapped_reference(self.lhs_backup)
                self.lhs = None

            # When inplace_b is True on device operands, the user operand is self.rhs
            # directly. CPU inplace keeps the user operand in self.rhs_backup.
            if self.inplace_b and not self.copy_across_memspace:
                release_wrapped_reference(self.rhs)
            elif self.rhs_backup is not None:
                release_wrapped_reference(self.rhs_backup)
                self.rhs = None

            self._operands_released = True
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("User-provided operands have been released.")

    @utils.precondition(_check_valid_solver)
    def reset_operands(self, *, a=None, b=None, stream: utils.AnyStream | int | None = None):
        """
        Replace ``a`` and/or ``b`` with operands that match the *same* problem shape,
        batching, device, package, and dtype as the original.

        Args:
            a: New left-hand side, or ``None`` to keep the previous left-hand side.
            b: New right-hand side, or ``None`` to keep the previous right-hand side.
            stream: {stream}

        Semantics:
            - Only the operands explicitly passed are updated. At least one operand
              is required (all of them after :meth:`release_operands`), otherwise
              a :class:`ValueError` is raised.

            - Supplying a new ``a`` invalidates the current factorization; call
              :meth:`factorize` again before the next :meth:`solve`.

        {reset_operands_inplace_note}
        """
        # if the operands have been released, both 'a' and 'b' must be provided
        if self._operands_released:
            if a is None or b is None:
                raise ValueError("After release_operands(), both 'a' and 'b' must be provided to reset_operands().")
        elif a is None and b is None:
            # All arguments are None: there is nothing to update, so reject the call.
            raise ValueError("reset_operands() requires at least one operand to be provided.")

        with (
            self._device_scope,
            self._cuda_scopes.launch_scope(stream_holder := self._stream_resolver(stream), timing=False) as (
                self.last_compute_event,
                _,
            ),
        ):
            log_info = self.logger.isEnabledFor(logging.INFO)

            def _check_operands_space(operand, operand_name):
                package = solver_utils.get_single_or_sequence_attr(operand, "name")
                device_id = solver_utils.get_single_or_sequence_attr(operand, "device_id")
                dtype_name = solver_utils.get_single_or_sequence_attr(operand, "dtype")
                if package != self.package:
                    raise ValueError(
                        f"The package for {operand_name} ({package}) must match the original one ({self.package})."
                    )
                if device_id != self.input_device_id:
                    raise ValueError(
                        f"The device id for {operand_name} ({device_id}) must match the original one ({self.input_device_id})."
                    )
                if dtype_name != self.dtype_name:
                    raise ValueError(
                        f"The dtype for {operand_name} ({dtype_name}) must match the original one ({self.dtype_name})."
                    )

            if a is not None:
                lhs, lhs_batch_info, n, lhs_layout = solver_utils.wrap_check_solver_lhs(
                    a, check_inplace_a_layout=self.inplace_a
                )
                if lhs_batch_info != self.lhs_batch_info:
                    raise ValueError(
                        f"The batching metadata for 'a' ({lhs_batch_info!r}) must match the original ({self.lhs_batch_info!r})."
                    )
                if n != self.n:
                    raise ValueError(f"The number of columns for 'a' ({n}) must match the original one ({self.n}).")
                _check_operands_space(lhs, "a")
                check_no_lazy_conjugation(lhs, name="operand 'a'")
                if self.inplace_a and not self.copy_across_memspace:
                    self._check_lhs_layout(lhs_layout)
                    self.lhs = lhs
                else:
                    self.lhs_backup = lhs
                    if self.lhs is None:
                        self.lhs = self._create_empty_lhs(stream_holder)
                    solver_utils.copy_operands(self.lhs, self.lhs_backup, stream_holder)
                if self.requires_pointer_arrays:
                    solver_utils.update_operands_ptr_array(
                        self.lhs_pointers,  # type: ignore[arg-type]
                        self.lhs,
                        stream_holder,
                        self.lhs_batch_indices,
                        self.lhs_ptr_tiling,
                    )
                self.lhs_synced = True
                self.solver_factorized = False
                if log_info:
                    self.logger.info("User-provided lhs/a has been reset.")
            if b is not None:
                rhs, rhs_batch_info, n, nrhs, rhs_layout = solver_utils.wrap_check_solver_rhs(
                    b, check_inplace_b_layout=self.inplace_b
                )
                if rhs_batch_info != self.rhs_batch_info:
                    raise ValueError(
                        f"The batching metadata for 'b' ({rhs_batch_info!r}) must match the original ({self.rhs_batch_info!r})."
                    )
                if n != self.n:
                    raise ValueError(f"The number of columns for 'b' ({n}) must match the original one ({self.n}).")
                if nrhs != self.nrhs:
                    raise ValueError(
                        f"The number of right-hand sides for 'b' ({nrhs}) must match the original one ({self.nrhs})."
                    )
                _check_operands_space(rhs, "b")
                check_no_lazy_conjugation(rhs, name="operand 'b'")
                if self.inplace_b and not self.copy_across_memspace:
                    self._check_rhs_layout(rhs_layout)
                    self.rhs = rhs
                else:
                    self.rhs_backup = rhs
                    if self.rhs is None:
                        self.rhs = self._create_empty_rhs(stream_holder)
                    solver_utils.copy_operands(self.rhs, self.rhs_backup, stream_holder)
                if self.requires_pointer_arrays:
                    solver_utils.update_operands_ptr_array(
                        self.rhs_pointers,  # type: ignore[arg-type]
                        self.rhs,
                        stream_holder,
                        self.rhs_batch_indices,
                        self.rhs_ptr_tiling,
                    )
                self.rhs_synced = True
                if log_info:
                    self.logger.info("User-provided rhs/b has been reset.")

            self._operands_released = False

    def reset_operands_unchecked(self, *, a=None, b=None, stream: utils.AnyStream | int | None = None):
        """
        .. experimental:: method

        This method is a performance-optimized alternative to :meth:`reset_operands` that
        eliminates validation and logging overhead, making it ideal for
        performance-critical loops where ``a``/``b`` compatibility is guaranteed by the
        caller.

        This method accepts the same parameters as :meth:`reset_operands`.

        Args:
            a: New left-hand side, or ``None`` to keep the previous one. The caller must
                guarantee the same invariants :meth:`reset_operands` would enforce; this
                method does not validate.
            b: New right-hand side, or ``None`` to keep the previous one. Same invariants
                as ``a`` where applicable.
            stream: {stream}

        Returns:
            None

        Semantics:
            The semantics are the same as in :meth:`reset_operands`, except that this
            method does not perform any validation
            (e.g. batching metadata, ``n``, ``n_rhs``, device, and dtype) or logging.

        When to Use:
            - Performance-critical loops with repeated :meth:`solve` or operand updates
              when compatibility is already guaranteed

            - After verifying correctness with :meth:`reset_operands` during development

            - When ``a``/``b`` compatibility is guaranteed by construction or invariant

        {reset_operands_inplace_note}

        .. seealso::
            :meth:`reset_operands`, :meth:`release_operands`
        """
        with (
            self._device_scope,
            self._cuda_scopes.launch_scope(stream_holder := self._stream_resolver(stream), timing=False) as (
                self.last_compute_event,
                _,
            ),
        ):
            if a is not None:
                if self.inplace_a and not self.copy_across_memspace:
                    # inplace_a requires operands to be in the execution space,
                    # therefore we can directly update self.lhs with the
                    # user-provided operands.
                    if self.lhs_batch_info.explicitly_batched:
                        for lhs_wrapper, lhs_raw in zip(self.lhs, a, strict=True):
                            lhs_wrapper.tensor = lhs_raw
                    else:
                        self.lhs.tensor = a
                else:
                    if self.lhs is None:
                        self.lhs = self._create_empty_lhs(stream_holder, enable_logging=False)
                    # update the internal tensor references held by the wrappers
                    # for the user-provided operands.
                    if self.lhs_batch_info.explicitly_batched:
                        for lhs_wrapper, lhs_raw in zip(self.lhs_backup, a, strict=True):
                            lhs_wrapper.tensor = lhs_raw
                    else:
                        self.lhs_backup.tensor = a
                    solver_utils.copy_operands(self.lhs, self.lhs_backup, stream_holder)
                if self.requires_pointer_arrays:
                    solver_utils.update_operands_ptr_array(
                        self.lhs_pointers,  # type: ignore[arg-type]
                        self.lhs,
                        stream_holder,
                        self.lhs_batch_indices,
                        self.lhs_ptr_tiling,
                    )
                self.lhs_synced = True
                self.solver_factorized = False
            if b is not None:
                if self.inplace_b and not self.copy_across_memspace:
                    # inplace_b requires operands to be in the execution space,
                    # therefore we can directly update self.rhs with the
                    # user-provided operands.
                    if self.rhs_batch_info.explicitly_batched:
                        for rhs_wrapper, rhs_raw in zip(self.rhs, b, strict=True):
                            rhs_wrapper.tensor = rhs_raw
                    else:
                        self.rhs.tensor = b
                else:
                    if self.rhs is None:
                        self.rhs = self._create_empty_rhs(stream_holder, enable_logging=False)
                    # update the internal tensor references held by the wrappers
                    # for the user-provided operands.
                    if self.rhs_batch_info.explicitly_batched:
                        for rhs_wrapper, rhs_raw in zip(self.rhs_backup, b, strict=True):
                            rhs_wrapper.tensor = rhs_raw
                    else:
                        self.rhs_backup.tensor = b
                    solver_utils.copy_operands(self.rhs, self.rhs_backup, stream_holder)
                if self.requires_pointer_arrays:
                    solver_utils.update_operands_ptr_array(
                        self.rhs_pointers,  # type: ignore[arg-type]
                        self.rhs,
                        stream_holder,
                        self.rhs_batch_indices,
                        self.rhs_ptr_tiling,
                    )
                self.rhs_synced = True
            self._operands_released = False

    @utils.precondition(_check_valid_solver)
    @utils.precondition(_check_valid_operands, "Planning")
    def plan(self, stream: utils.AnyStream | int | None = None):
        """
        Plan the dense direct solve. This is the **preparation** step before numerical
        factorization (any sizing or setup required for the current operands on the
        selected device). After planning, the object is ready for :meth:`factorize`.

        In the class-based workflow, call :meth:`plan` once before calling
        :meth:`factorize` and :meth:`solve`.

        Args:
            stream: {stream}

        .. seealso::
            :meth:`factorize`, :meth:`solve`.
        """
        log_info = self.logger.isEnabledFor(logging.INFO)
        if log_info:
            self.logger.info("= PLANNING PHASE =")
        if self.solver_planned:
            if log_info:
                self.logger.info("Skipping planning since it has already been performed in a previous call.")
            return

        with self._device_scope:
            elapsed: utils.Value | _NoTimingValue | None = None
            if self.backend == SolverBackend.CUBLAS_GETRF_GETRS_BATCHED:
                # cublas does not require workspace memory for cublasXgetrf/getrsBatched
                if log_info:
                    self.logger.info(
                        "For batched input, workspace memory allocation is not required for cublasXgetrf/getrsBatched."
                    )
                self.device_workspace.set_size(0)
                self.host_workspace.set_size(0)
                # resolve the function pointers for the batched getrf/getrs functions
                match self.dtype_name:
                    case "float32":
                        self._factorize_func = cublas.sgetrf_batched
                        self._solve_func = cublas.sgetrs_batched
                    case "float64":
                        self._factorize_func = cublas.dgetrf_batched
                        self._solve_func = cublas.dgetrs_batched
                    case "complex64":
                        self._factorize_func = cublas.cgetrf_batched
                        self._solve_func = cublas.cgetrs_batched
                    case "complex128":
                        self._factorize_func = cublas.zgetrf_batched
                        self._solve_func = cublas.zgetrs_batched
                    case _:
                        raise NotImplementedError(f"The dtype {self.dtype_name} is not supported yet.")
            elif self.backend == SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED:
                # The legacy batched Cholesky API sizes its own scratch space internally, so
                # there is nothing to query and nothing to allocate.
                if log_info:
                    self.logger.info(
                        "For batched Cholesky, workspace memory allocation is not required for "
                        "cusolverDn<t>potrfBatched/potrsBatched."
                    )
                self.device_workspace.set_size(0)
                self.host_workspace.set_size(0)
                # resolve the function pointers for the batched potrf/potrs functions
                match self.dtype_name:
                    case "float32":
                        self._factorize_func = cusolverDn.spotrf_batched
                        self._solve_func = cusolverDn.spotrs_batched
                    case "float64":
                        self._factorize_func = cusolverDn.dpotrf_batched
                        self._solve_func = cusolverDn.dpotrs_batched
                    case "complex64":
                        self._factorize_func = cusolverDn.cpotrf_batched
                        self._solve_func = cusolverDn.cpotrs_batched
                    case "complex128":
                        self._factorize_func = cusolverDn.zpotrf_batched
                        self._solve_func = cusolverDn.zpotrs_batched
                    case _:
                        raise NotImplementedError(f"The dtype {self.dtype_name} is not supported yet.")
            elif self.backend == SolverBackend.CUSOLVER_SYTRF_SYTRS:
                match self.dtype_name:
                    case "float32":
                        self._factorize_func = cusolverDn.ssytrf
                        factorize_buffer_size = cusolverDn.ssytrf_buffer_size
                    case "float64":
                        self._factorize_func = cusolverDn.dsytrf
                        factorize_buffer_size = cusolverDn.dsytrf_buffer_size
                    case "complex64":
                        self._factorize_func = cusolverDn.csytrf
                        factorize_buffer_size = cusolverDn.csytrf_buffer_size
                    case "complex128":
                        self._factorize_func = cusolverDn.zsytrf
                        factorize_buffer_size = cusolverDn.zsytrf_buffer_size
                    case _:
                        raise NotImplementedError(f"The dtype {self.dtype_name} is not supported yet.")
                self._solve_func = cusolverDn.xsytrs
                scopes = self._cuda_scopes
                stream_holder = self._stream_resolver(stream)
                with scopes.launch_scope(stream_holder, timing=log_info) as (self.last_compute_event, elapsed):
                    cusolverDn.set_stream(self.handle, stream_holder.ptr)
                    # This is the one backend whose halves come from different API
                    # generations, so the two queries report their sizes differently: SYTRF
                    # counts elements and has no host workspace, while Xsytrs counts bytes.
                    self._factorize_lwork = factorize_buffer_size(
                        self.handle,
                        self.n,
                        self.lhs.data_ptr,
                        self.lhs_layout.lda,
                    )
                    solve_size_device, solve_size_host = cusolverDn.xsytrs_buffer_size(
                        self.handle,
                        self.uplo,
                        self.n,
                        self.nrhs,
                        self.cuda_dtype,
                        self.lhs.data_ptr,
                        self.lhs_layout.lda,
                        self.solve_pivot.data_ptr,  # type: ignore[union-attr]
                        self.cuda_dtype,
                        self.rhs.data_ptr,
                        self.rhs_layout.ldb,
                    )
                    # factorize() and solve() share one workspace pair, so it has to cover
                    # whichever of the two asks for more.
                    factorize_size_device = self._factorize_lwork * np.dtype(self.dtype_name).itemsize
                    self.device_workspace.set_size(max(factorize_size_device, solve_size_device))
                    self.host_workspace.set_size(solve_size_host)
            else:
                # Resolve the function pointers for the non-batched potrf/potrs or
                # getrf/getrs functions, whose workspace has to be sized by a query below.
                cholesky = self.backend == SolverBackend.CUSOLVER_POTRF_POTRS
                if cholesky:
                    self._factorize_func = cusolverDn.xpotrf
                    self._solve_func = cusolverDn.xpotrs
                else:
                    self._factorize_func = cusolverDn.xgetrf
                    self._solve_func = cusolverDn.xgetrs
                scopes = self._cuda_scopes
                stream_holder = self._stream_resolver(stream)
                with scopes.launch_scope(stream_holder, timing=log_info) as (self.last_compute_event, elapsed):
                    cusolverDn.set_stream(self.handle, stream_holder.ptr)
                    if cholesky:
                        workspace_size_device, workspace_size_host = cusolverDn.xpotrf_buffer_size(
                            self.handle,
                            self.params,
                            self.uplo,
                            self.n,
                            self.cuda_dtype,
                            self.lhs.data_ptr,
                            self.lhs_layout.lda,
                            self.cuda_dtype,
                        )
                    else:
                        workspace_size_device, workspace_size_host = cusolverDn.xgetrf_buffer_size(
                            self.handle,
                            self.params,
                            self.n,
                            self.n,
                            self.cuda_dtype,
                            self.lhs.data_ptr,
                            self.lhs_layout.lda,
                            self.cuda_dtype,
                        )
                    self.device_workspace.set_size(workspace_size_device)
                    self.host_workspace.set_size(workspace_size_host)

            if log_info and elapsed is not None:
                if elapsed.data is not None:
                    self.logger.info(f"Planning took {elapsed.data:.3f} ms to complete.")
                else:
                    self.logger.info("Planning has been completed.")
            self.solver_planned = True

    def _create_internal_operand(self, shape, dtype, stream_holder, strides=None):
        return utils.create_empty_tensor(
            self.internal_operand_class,
            shape,
            dtype,
            self.execution_device,
            stream_holder,
            verify_strides=False,
            strides=strides,
        )

    def _create_empty_lhs(self, stream_holder: utils.StreamHolder, *, enable_logging: bool = True):
        # TODO: currently lhs is created with F order, matching the generally
        # expected input for cusolver/cublas. In principle we could optimize it such that:
        # 1. If input is in C order, lhs also gets created in C order and
        #    makes use of cublas.Operation.T to perform the equivalent operation.
        # 2. If input is not in C order, lhs also gets created in F order and
        #    makes use of cublas.Operation.N to perform the equivalent operation.
        # 3. This would help speedup the d2d copy process when the input is in C order.
        if not self.batched:
            lhs = self._create_internal_operand(self.lhs_shape, self.dtype_name, stream_holder, (1, self.n))
        elif self.lhs_batch_info.explicitly_batched:
            lhs = [
                self._create_internal_operand(self.lhs_shape, self.dtype_name, stream_holder, (1, self.n))
                for _ in range(self.batch_count)
            ]
        else:
            assert self.lhs_batch_info.implicitly_batched, "Internal Error."
            # For execution, store lhs as shape (m, m, *batch_shape) in F order.
            opt_shape = (self.n, self.n) + self.lhs_shape[:-2]
            opt_strides = compute_strides(opt_shape, "F")
            # revert the the original view to get the correct strides
            shape = self.lhs_shape
            strides = opt_strides[2:] + opt_strides[:2]
            lhs = self._create_internal_operand(shape, self.dtype_name, stream_holder, strides)
        # Update the allocation stream for proper ordering in free() and release_operands()
        self.lhs_mirror_stream = stream_holder.obj
        if enable_logging and self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug("Allocating lhs/a in the execution space for the linear solver...")
        return lhs

    def _create_empty_rhs(self, stream_holder: utils.StreamHolder, *, enable_logging: bool = True):
        if not self.batched:
            rhs = self._create_internal_operand(
                self.rhs_shape, self.dtype_name, stream_holder, compute_strides(self.rhs_shape, "F")
            )
        elif self.rhs_batch_info.explicitly_batched:
            strides = compute_strides(self.rhs_shape, "F")
            rhs = [
                self._create_internal_operand(self.rhs_shape, self.dtype_name, stream_holder, strides)
                for _ in range(self.batch_count)
            ]
        else:
            assert self.rhs_batch_info.implicitly_batched, "Internal Error."
            b_dim = len(self.rhs_shape)
            batch_dim = len(self.rhs_batch_info.batch_shape)

            if b_dim == batch_dim + 1:
                # m, nrhs
                opt_shape = (self.n,) + self.rhs_batch_info.batch_shape
                opt_strides = compute_strides(opt_shape, "F")
                strides = opt_strides[1:] + opt_strides[:1]
            else:
                assert b_dim == batch_dim + 2, "Internal Error."
                opt_shape = (self.n, self.nrhs) + self.rhs_batch_info.batch_shape
                opt_strides = compute_strides(opt_shape, "F")
                strides = opt_strides[2:] + opt_strides[:2]
            rhs = self._create_internal_operand(self.rhs_shape, self.dtype_name, stream_holder, strides)
        # Update the allocation stream for proper ordering in free() and release_operands()
        self.rhs_mirror_stream = stream_holder.obj
        if enable_logging and self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug("Allocating rhs/b in the execution space for the linear solver...")
        return rhs

    @utils.precondition(_check_valid_solver)
    @utils.precondition(_check_planned, "Factorization")
    @utils.precondition(_check_valid_operands, "Factorization")
    def factorize(self, *, release_workspace: bool = False, stream: utils.AnyStream | int | None = None) -> FactorizeInfo:
        """
        Factorize the system of equations. This performs a numerical **LU** decomposition
        of the left-hand side ``a`` for the current problem, a **Cholesky** decomposition
        when ``qualifiers`` claims a Hermitian positive definite LHS (symmetric positive
        definite for a real dtype), or a **Bunch-Kaufman** decomposition when it claims
        symmetry alone. Call :meth:`plan` first.

        Each call factorizes the LHS ``a`` currently held by the solver. To
        change the LHS values between calls, call :meth:`reset_operands` (or
        :meth:`reset_operands_unchecked`) with the new ``a``. Alternatively,
        when ``inplace_a=True`` and ``a`` is accessible from the execution
        space, users may directly modify ``a`` in place, for example with
        ``a[:] = a_new``. In that case, users are responsible for ensuring
        that ``a`` contains the intended LHS values before each call, since
        :meth:`factorize` overwrites that operand with its factors.

        Args:
            release_workspace: {release_workspace}

            stream: {stream}

        Returns:
            {factorize_returns}

        .. seealso::
            :meth:`plan`, :meth:`solve`, :meth:`reset_operands`.
        """
        with self._device_scope:
            log_info = self.logger.isEnabledFor(logging.INFO)
            if log_info:
                self.logger.info("= FACTORIZATION PHASE =")
                if self.blocking:
                    self.logger.info("This call is blocking and will return only after the operation is complete.")
                else:
                    self.logger.info("This call is asynchronous and will return immediately.")
            self.solver_factorized = False

            scopes = self._cuda_scopes
            stream_holder = self._stream_resolver(stream)

            if not self.lhs_synced:
                solver_utils.copy_operands(self.lhs, self.lhs_backup, stream_holder)
                self.lhs_synced = True

            factorize_func = self._factorize_func
            assert factorize_func is not None, "Internal error"

            factorize_info = FactorizeInfo._create(
                (self.batch_count,),
                "int32",
                self.batched,
                stream_holder,
                self._stream_resolver,
            )
            factorize_info_device = factorize_info._info_device

            if self.backend == SolverBackend.CUBLAS_GETRF_GETRS_BATCHED:
                with scopes.launch_scope(stream_holder, timing=log_info) as (self.last_compute_event, elapsed):
                    cublas.set_stream(self.handle, stream_holder.ptr)
                    factorize_func(
                        self.handle,
                        self.n,
                        self.lhs_pointers.data_ptr,  # type: ignore[union-attr]
                        self.lhs_layout.lda,
                        self.factorize_pivot.data_ptr,  # type: ignore[union-attr]
                        factorize_info_device.data_ptr,
                        self.batch_count,
                    )
            elif self.backend == SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED:
                with scopes.launch_scope(stream_holder, timing=log_info) as (self.last_compute_event, elapsed):
                    cusolverDn.set_stream(self.handle, stream_holder.ptr)
                    factorize_func(
                        self.handle,
                        self.uplo,
                        self.n,
                        self.lhs_pointers.data_ptr,  # type: ignore[union-attr]
                        self.lhs_layout.lda,
                        factorize_info_device.data_ptr,
                        self.batch_count,
                    )
            else:
                with (
                    self.device_workspace.allocate_perhaps(
                        stream_holder, get_last_event=lambda: self.last_compute_event
                    ) as device_ws,
                    self.host_workspace.allocate_perhaps(
                        stream_holder, get_last_event=lambda: self.last_compute_event
                    ) as host_ws,
                    scopes.launch_scope(stream_holder, timing=log_info) as (self.last_compute_event, elapsed),
                ):
                    cusolverDn.set_stream(self.handle, stream_holder.ptr)
                    if self.backend == SolverBackend.CUSOLVER_POTRF_POTRS:
                        factorize_func(
                            self.handle,
                            self.params,
                            self.uplo,
                            self.n,
                            self.cuda_dtype,
                            self.lhs.data_ptr,
                            self.lhs_layout.lda,
                            self.cuda_dtype,
                            device_ws.raw_ptr,
                            device_ws.size,
                            host_ws.raw_ptr,
                            host_ws.size,
                            factorize_info_device.data_ptr,
                        )
                    elif self.backend == SolverBackend.CUSOLVER_SYTRF_SYTRS:
                        assert self.factorize_pivot is not None and self.solve_pivot is not None, "Internal Error."
                        factorize_func(
                            self.handle,
                            self.uplo,
                            self.n,
                            self.lhs.data_ptr,
                            self.lhs_layout.lda,
                            self.factorize_pivot.data_ptr,
                            device_ws.raw_ptr,
                            self._factorize_lwork,  # in elements, not bytes
                            factorize_info_device.data_ptr,
                        )
                        # sytrf writes int32 pivots while Xsytrs reads int64 ones, and there
                        # is no Xsytrf to pair with, so widen them here.
                        if isinstance(self.factorize_pivot, NDBufferTensor):
                            # NDBufferTensor, which mirrors a NumPy operand, has no native
                            # cast, so work around it on the host.
                            host_pivots = self.factorize_pivot.to("cpu", stream_holder).asndbuffer().as_numpy()
                            self.solve_pivot.copy_(
                                tensor_wrapper.wrap_operand(host_pivots.astype(self.solve_pivot.dtype)),
                                stream_holder=stream_holder,
                            )
                        else:
                            # CuPy and PyTorch cast on assignment, ordered on this stream.
                            with stream_holder.ctx:
                                self.solve_pivot.tensor[...] = self.factorize_pivot.tensor
                    else:
                        factorize_func(
                            self.handle,
                            self.params,
                            self.n,
                            self.n,
                            self.cuda_dtype,
                            self.lhs.data_ptr,
                            self.lhs_layout.lda,
                            self.factorize_pivot.data_ptr,  # type: ignore[union-attr]
                            self.cuda_dtype,  # compute type
                            device_ws.raw_ptr,
                            device_ws.size,
                            host_ws.raw_ptr,
                            host_ws.size,
                            factorize_info_device.data_ptr,
                        )
            if release_workspace:
                self.device_workspace.release(self.last_compute_event)
                self.host_workspace.release(self.last_compute_event)

            # When inplace_a=True and the LHS operand lives on the execution space,
            # lhs_synced always remains True. Otherwise, GETRF/POTRF overwrites the internal
            # execution buffer with the factors, so it no longer matches the source LHS.
            self.lhs_synced = self.inplace_a and not self.copy_across_memspace

            if log_info and elapsed.data is not None:
                self.logger.info(f"The factorization phase took {elapsed.data:.3f} ms to complete.")

            if self.blocking:
                factorize_info.raise_if_failed(stream=stream)

            if self.inplace_a and self.copy_across_memspace:
                solver_utils.copy_operands(self.lhs_backup, self.lhs, stream_holder)
            if log_info:
                self.logger.info("Factorization has been completed.")
            self.solver_factorized = True
            return factorize_info

    @utils.precondition(_check_valid_solver)
    @utils.precondition(_check_valid_operands, "Solver Execution")
    @utils.precondition(_check_planned, "Solver Execution")
    @utils.precondition(_check_factorized, "Solver Execution")
    def solve(self, *, release_workspace: bool = False, stream: utils.AnyStream | int | None = None):
        """
        Solve the factorized system of equations, producing the solution ``x`` for
        :math:`a @ x = b` using the factor from the most recent :meth:`factorize` and
        the current right-hand side ``b``.

        Each call uses the RHS ``b`` currently held by the solver. To change
        the RHS values between calls, call :meth:`reset_operands` (or
        :meth:`reset_operands_unchecked`) with the new ``b``. Alternatively,
        when ``inplace_b=True`` and ``b`` is accessible from the execution
        space, users may directly modify ``b`` in place, for example with
        ``b[:] = b_new``. In that case, users are responsible for ensuring
        that ``b`` contains the intended RHS values before each call, since
        :meth:`solve` overwrites that operand with the solution.

        Args:
            release_workspace: {release_workspace}

            stream: {stream}

        Returns:
            {result}

        .. seealso::
            :meth:`plan`, :meth:`factorize`, :meth:`reset_operands`.
        """
        with self._device_scope:
            log_info = self.logger.isEnabledFor(logging.INFO)
            if log_info:
                self.logger.info("= SOLVER EXECUTION PHASE =")
                self.logger.info(self.call_prologue)

            scopes = self._cuda_scopes
            stream_holder = self._stream_resolver(stream)

            if self.rhs is None:
                if self.inplace_b:
                    raise RuntimeError("Internal error: inplace_b=True requires an active RHS operand.")
                self.rhs = self._create_empty_rhs(stream_holder)
                if self.requires_pointer_arrays:
                    solver_utils.update_operands_ptr_array(
                        self.rhs_pointers,  # type: ignore[arg-type]
                        self.rhs,
                        stream_holder,
                        self.rhs_batch_indices,
                        self.rhs_ptr_tiling,
                    )
            if not self.rhs_synced:
                # The execution RHS was overwritten by a previous solve. Refresh it
                # from the source RHS before the next solve. reset_operands(..., b=...)
                # also repopulates rhs and sets rhs_synced True.
                #
                # Example: same rhs, new lhs — only the lhs must be updated:
                #
                #   with DirectSolver(a0, b) as solver:
                #       solver.plan()
                #       solver.factorize()
                #       x0 = solver.solve()
                #       solver.reset_operands(a=a1)
                #       solver.factorize()
                #       x1 = solver.solve()
                solver_utils.copy_operands(self.rhs, self.rhs_backup, stream_holder)
                self.rhs_synced = True

            solve_func = self._solve_func
            assert solve_func is not None, "Internal error"

            getrs_info = None
            if self.backend == SolverBackend.CUSOLVER_SYTRF_SYTRS:
                assert self.solve_info_device is not None and self.solve_pivot is not None, "Internal Error."
                # Xsytrs is the only solve routine here that takes a workspace,
                # and it reuses the buffers sized in plan() to cover it and sytrf both.
                with (
                    self.device_workspace.allocate_perhaps(
                        stream_holder, get_last_event=lambda: self.last_compute_event
                    ) as device_ws,
                    self.host_workspace.allocate_perhaps(
                        stream_holder, get_last_event=lambda: self.last_compute_event
                    ) as host_ws,
                    scopes.launch_scope(stream_holder, timing=log_info) as (self.last_compute_event, elapsed),
                ):
                    cusolverDn.set_stream(self.handle, stream_holder.ptr)
                    solve_func(
                        self.handle,
                        self.uplo,
                        self.n,
                        self.nrhs,
                        self.cuda_dtype,
                        self.lhs.data_ptr,
                        self.lhs_layout.lda,
                        self.solve_pivot.data_ptr,
                        self.cuda_dtype,
                        self.rhs.data_ptr,
                        self.rhs_layout.ldb,
                        device_ws.raw_ptr,
                        device_ws.size,
                        host_ws.raw_ptr,
                        host_ws.size,
                        self.solve_info_device.data_ptr,
                    )
            else:
                with scopes.launch_scope(stream_holder, timing=log_info) as (self.last_compute_event, elapsed):
                    if not self.batched:
                        assert self.solve_info_device is not None
                        # From cusolverDn, regardless of whether b is a vector or a matrix,
                        # b is viewed as an F ordered matrix with shape (m, nrhs)
                        # with ldb = m When b is a vector, nrhs = 1
                        ldb = self.rhs_layout.ldb
                        cusolverDn.set_stream(self.handle, stream_holder.ptr)
                        if self.backend == SolverBackend.CUSOLVER_POTRF_POTRS:
                            solve_func(
                                self.handle,
                                self.params,
                                self.uplo,
                                self.n,
                                self.nrhs,
                                self.cuda_dtype,
                                self.lhs.data_ptr,
                                self.lhs_layout.lda,
                                self.cuda_dtype,
                                self.rhs.data_ptr,
                                ldb,
                                self.solve_info_device.data_ptr,
                            )
                        else:
                            solve_func(
                                self.handle,
                                self.params,
                                self.getrs_operation,
                                self.n,
                                self.nrhs,
                                self.cuda_dtype,
                                self.lhs.data_ptr,
                                self.lhs_layout.lda,
                                self.solve_pivot.data_ptr,  # type: ignore[union-attr]
                                self.cuda_dtype,
                                self.rhs.data_ptr,
                                ldb,
                                self.solve_info_device.data_ptr,
                            )
                    elif self.backend == SolverBackend.CUSOLVER_POTRF_POTRS_BATCHED:
                        assert self.solve_info_device is not None
                        cusolverDn.set_stream(self.handle, stream_holder.ptr)
                        # NOTE: potrsBatched only solves one right-hand side, so each
                        # column is passed as a batch entry of its own, against an LHS
                        # array that repeats every factor (see PointerTiling).
                        # Entries sharing a factor do write to it, mirroring the uplo
                        # triangle onto the other one, but all write the
                        # same values, so the aliased writes coincide.
                        solve_func(
                            self.handle,
                            self.uplo,
                            self.n,
                            1,
                            self.lhs_pointers.data_ptr,  # type: ignore[union-attr]
                            self.lhs_layout.lda,
                            self.rhs_pointers.data_ptr,  # type: ignore[union-attr]
                            self.rhs_layout.ldb,
                            self.solve_info_device.data_ptr,
                            self.batch_count * self.nrhs,
                        )
                    else:
                        assert self.backend == SolverBackend.CUBLAS_GETRF_GETRS_BATCHED, "Internal Error."
                        ldb = self.rhs_layout.ldb
                        getrs_info = np.empty(1, dtype=np.int32)
                        cublas.set_stream(self.handle, stream_holder.ptr)
                        solve_func(
                            self.handle,
                            self.getrs_operation,
                            self.n,
                            self.nrhs,
                            self.lhs_pointers.data_ptr,  # type: ignore[union-attr]
                            self.lhs_layout.lda,
                            self.solve_pivot.data_ptr,  # type: ignore[union-attr]
                            self.rhs_pointers.data_ptr,  # type: ignore[union-attr]
                            ldb,
                            get_numpy_ndarray_ptr(getrs_info),
                            self.batch_count,
                        )

            if release_workspace:
                self.device_workspace.release(self.last_compute_event)
                self.host_workspace.release(self.last_compute_event)

            # Check the solve info only in blocking mode, since inspecting it may require
            # synchronization. A nonzero value indicates an internal argument error.
            if self.blocking:
                solve_routine = self.backend.solve_routine_name
                if self.backend != SolverBackend.CUBLAS_GETRF_GETRS_BATCHED:
                    assert self.solve_info_device is not None
                    solve_info_host = self.solve_info_device.to("cpu", stream_holder)
                    info = solve_info_host.tensor.item()
                    assert info == 0, (
                        f"Internal error: {solve_routine} reported an invalid argument at position {-info} (info={info})."
                    )
                else:
                    # Check after the launch scope exits so any internal copy to
                    # getrs_info has completed before host access.
                    assert np.all(getrs_info == 0), (
                        f"Internal error: {solve_routine} reported an invalid argument (info={getrs_info})."
                    )

            if log_info and elapsed.data is not None:
                self.logger.info(f"The solver execution took {elapsed.data:.3f} ms to complete.")

            if log_info:
                if self.blocking:
                    self.logger.info("Solver execution has been completed.")
                else:
                    self.logger.info("Solver execution has been launched on the device.")

            # GETRS overwrites rhs with the solution. For device-resident inplace_b,
            # rhs is also the source allocation, so execution/source still match and
            # users are responsible for restoring intended RHS values. Otherwise,
            # the execution RHS no longer matches source until refreshed.
            self.rhs_synced = self.inplace_b and not self.copy_across_memspace

            if self.inplace_b:
                if self.copy_across_memspace:
                    solver_utils.copy_operands(self.rhs_backup, self.rhs, stream_holder)
                    rhs_return = self.rhs_backup
                else:
                    rhs_return = self.rhs
                if isinstance(rhs_return, Sequence):
                    return [o.tensor for o in rhs_return]
                return rhs_return.tensor
            elif self.copy_across_memspace:
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug("Copying the result to the input device id...")
                # return the result on the input device id
                if isinstance(self.rhs, Sequence):
                    return [o.to(self.input_device_id, stream_holder=stream_holder).tensor for o in self.rhs]
                else:
                    return self.rhs.to(self.input_device_id, stream_holder=stream_holder).tensor
            else:
                # return the ownership of the result to the caller
                if isinstance(self.rhs, Sequence):
                    out = [o.tensor for o in self.rhs]
                else:
                    out = self.rhs.tensor
                self.rhs = None
                return out

    def free(self):
        """Free :class:`DirectSolver` resources.

        It is recommended that the object be used as a context manager; if that is
        not possible, call this method explicitly when the object is no longer needed.
        """
        if not self.valid_state:
            return
        with self._device_scope:
            try:
                self.device_workspace.release(self.last_compute_event)
                self.host_workspace.release(self.last_compute_event)
                if self.last_compute_event is not None:
                    streams = {
                        self.lhs_mirror_stream,
                        self.rhs_mirror_stream,
                        self.resource_alloc_stream,
                    }

                    for stream in streams:
                        if stream is not None:
                            stream.wait(self.last_compute_event)

                    self.lhs_mirror_stream = None
                    self.rhs_mirror_stream = None
                    self.resource_alloc_stream = None
                    self.last_compute_event = None

                # Free cusolverDn params if it exists.
                if self.params is not None:
                    cusolverDn.destroy_params(self.params)
                    self.params = None

                # Free handle if we own it.
                if self.handle is not None and self.own_handle:
                    cusolverDn.destroy(self.handle)
                    self.handle, self.own_handle = None, False

                # Set all attributes to None except for logger and valid_state
                _keep = {"logger", "valid_state"}
                for attr in list(vars(self)):
                    if attr not in _keep:
                        setattr(self, attr, None)

            except Exception as e:
                self.logger.critical("Internal error: only part of the DirectSolver object's resources have been released.")
                self.logger.critical(str(e))
                raise e
            finally:
                self.valid_state = False

            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("The DirectSolver object's resources have been released.")

    def __enter__(self):
        """
        Return ``self`` for a ``with`` block; the matching :meth:`__exit__` calls
        :meth:`free` so resources are always released.
        """
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Call :meth:`free` (context manager ``__exit__`` protocol).
        """
        self.free()


@utils.docstring_decorator(GENERIC_DIRECT_SOLVER_DOCUMENTATION, skip_missing=False)
def direct_solver(
    a: AnyTensor,
    b: AnyTensor,
    *,
    qualifiers: MatrixQualifier | None = None,
    options: DirectSolverOptions | dict[str, Any] | None = None,
    execution: ExecutionCUDA | str | dict[str, Any] | None = None,
    stream: utils.AnyStream | int | None = None,
    return_info: bool = False,
):
    r"""
    Solve :math:`a @ x = b` for :math:`x`. This function-form API is a wrapper around the
    stateful :class:`DirectSolver` object APIs and is meant for *single* use (for example,
    when the user needs to perform just one dense direct linear solve), in which case
    there is no possibility of amortizing preparatory costs (such as :meth:`DirectSolver.plan`
    and :meth:`DirectSolver.factorize` before :meth:`DirectSolver.solve`).

    Use :class:`DirectSolver` when reusing a factorization or performing many solves for the
    same problem size and layout, or when using :class:`DirectSolverOptions` in a long-lived
    way (for example a logger or a custom handle).

    Args:
        a: {a}
        b: {b}
        qualifiers: {qualifiers}
        options: {options}
        execution: {execution}
        stream: {stream}
        return_info: {return_info}

    Returns:
        {direct_solver_returns}

    Semantics:
        {semantics}

    {direct_solver_note}

    {factorize_return_info_note}

    Examples:

        A single :func:`~nvmath.linalg.direct_solver` call (equivalent to :meth:`DirectSolver.plan` followed
        by :meth:`DirectSolver.factorize` and :meth:`DirectSolver.solve` on a stateful
        object) with NumPy CPU operands, which the implementation executes on the
        default CUDA device:

        >>> import numpy as np
        >>> import nvmath.linalg as la
        >>>
        >>> n = 4
        >>> rng = np.random.default_rng(0)
        >>> a = rng.standard_normal((n, n), dtype=np.float64) + n * np.eye(n, dtype=np.float64)
        >>> b = np.ones(n, dtype=np.float64)
        >>>
        >>> x = la.direct_solver(a, b)
        >>> x.shape
        (4,)

        For ``options``, ``stream``, and batching, see the **Semantics** section. More
        examples (batching, :meth:`~DirectSolver.reset_operands`, streams) are in
        `generic direct solver examples
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/linalg/generic/direct_solver>`_
        on GitHub.
    """  # noqa: W505
    with DirectSolver(a, b, options=options, execution=execution, qualifiers=qualifiers, stream=stream) as solver:
        solver.plan(stream=stream)
        factorize_info = solver.factorize(stream=stream)
        result = solver.solve(stream=stream)
        if return_info:
            return result, factorize_info
        return result
