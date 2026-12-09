# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, TypeVar

import cuda.bindings.runtime as cbr
import numpy as np

from nvmath import memory
from nvmath._internal._strides_helpers import compute_strides
from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes
from nvmath._internal.stream.resolution import StatefulCudaStreamResolver
from nvmath._internal.utils import check_no_lazy_conjugation
from nvmath._internal.workspace import HostMemoryManager, Workspace, get_pinned_memory_resource
from nvmath.bindings import cusolverMp  # type: ignore[attr-defined]
from nvmath.distributed._internal import tensor_wrapper
from nvmath.distributed.distribution import Distribution, ProcessGrid
from nvmath.internal import utils
from nvmath.internal.tensor_ifc import TensorHolder
from nvmath.internal.tensor_ifc_ndbuffer import NDBufferTensor
from nvmath.internal.tensor_ifc_numpy import CudaTensor, NumpyTensor

from ...process_group import ReductionOp
from ._caching import _grid_cache, get_handle, grid_mapping
from ._problem_spec import (
    OperandInput,
    ReducibleOptions,
    ReducibleProblemSpec,
    _RuntimeContext,
    collective_problem_spec,
    resolve_runtime_context,
)

if TYPE_CHECKING:
    from cuda.core import Event

    from nvmath.internal.package_ifc import StreamHolder


# Minimum supported cuSOLVERMp version (800 == 0.8.0).
_MIN_CUSOLVERMP_VERSION = 800
_GRID_CACHE_MIN_VERSION = 1000  # 0.10.0


# cuSOLVERMp workflow -> code map
# (https://docs.nvidia.com/cuda/cusolvermp/getting_started/index.html#workflow)
#
# The workflow is split between this generic engine
# (grids/descriptors/workspaces/planning/launch/teardown) and the concrete op's
# routine hooks (which cuSOLVERMp routine to call). Steps below name the engine
# method plus, where the routine is op-specific, the hook it drives (e.g. getrf/getrs
# for an op factorizing with LU, potrf/potrs for one using Cholesky).
#
#   1. NCCL initialization
#        resolve_runtime_context() (_problem_spec.py) -- verifies the NCCL comm (the comm
#        itself is created externally by nvmath.distributed.initialize); called from
#        DistributedOp.__init__.
#   2. cusolverMpCreate (library handle)
#        _create_resources() -- via get_handle() (cached, _caching.py)
#        or a user-supplied options.handle.
#   3. cusolverMpCreateDeviceGrid
#        _create_grids() -- cached on cuSOLVERMp 0.10 and later.
#   4. cusolverMpCreateMatrixDesc
#        _create_descriptors() (via create_matrix_desc_for()).
#   5. query host/device buffer sizes
#        method: plan() -- delegates to the op's _compute_workspace_sizes hook (e.g.
#        getrf/getrs or potrf/potrs buffer-size queries); one (device, host) entry
#        per routine.
#   6. allocate host/device workspace
#        per launch via _routine_call_ctx() (Workspace.allocate_perhaps). The Workspace
#        objects are created unsized during construction in _create_workspaces();
#        plan() stashes each routine's size and _routine_call_ctx() re-asserts it on the
#        shared grow-only buffer right before that routine launches.
#   7. execute the routine
#        method: the op's own phase methods, each issuing its routine inside
#        _routine_call_ctx() (e.g. DirectSolver.factorize() -> getrf/potrf, then
#        DirectSolver.solve() -> getrs/potrs).
#   8. synchronize the local stream
#        method: the op's factorize() (_sync_and_check_info_collectively -> blocking sync
#        + cross-rank info check) / its consuming method (its own stream sync before
#        returning).
#   9. deallocate host/device workspace
#        method: free() -> _release_internal_resources(). The Workspace
#        context-manager exit in _routine_call_ctx() keeps the buffer for reuse instead: it
#        releases only on the exception path (or when a later, larger request grows it).
#   teardown: cusolverMp{DestroyMatrixDesc, DestroyGrid, Destroy}
#        free() -> _release_internal_resources() destroys descriptors and any
#        solver-owned grids. The distributed runtime finalizes cached resources.


def operand_lld(o: TensorHolder, fallback_local_rows: int) -> int:
    """Compute the cuSOLVERMp descriptor ``lld`` (in elements) for ``o``."""
    if any(d == 0 for d in o.shape):
        return max(fallback_local_rows, 1)
    if len(o.shape) == 1:
        return int(o.shape[0])
    # For cols <= 1 the column stride is degenerate (the size-1 axis allows any
    # stride); the descriptor still requires lld >= local rows, and no padding
    # is possible with a single column, so lld == rows.
    if o.shape[1] <= 1:
        return int(o.shape[0])
    return int(o.strides[1])


def local_shape_fits(operand: TensorHolder, expected_local_extents: tuple[int, int]) -> bool:
    """Whether the user's local buffer has at least the numroc-prescribed extents.

    Pure per-rank predicate (no raise); the caller reduces the verdict across
    ranks so a too-small buffer fails construction on every rank.
    """
    rows = operand.shape[0]
    cols = operand.shape[1] if len(operand.shape) >= 2 else 1
    return rows >= expected_local_extents[0] and cols >= expected_local_extents[1]


def create_matrix_desc_for(
    grid: int, cuda_dtype: Any, global_extents: tuple[int, int], block_sizes: tuple[int, int], lld: int
) -> int:
    """Create the cuSOLVERMp matrix descriptor for one resolved operand.

    ``rsrc`` / ``csrc`` are pinned to 0: cuSOLVERMp only supports a ``(0, 0)``
    first process, already enforced upstream by the block-cyclic requirements
    check (with a message in nvmath's own vocabulary).
    """
    return cusolverMp.create_matrix_desc(
        grid,
        cuda_dtype,
        global_extents[0],
        global_extents[1],
        block_sizes[0],
        block_sizes[1],
        0,
        0,
        lld,
    )


@dataclass(frozen=True, slots=True)
class OperandResetInvariants:
    """Per-rank operand properties captured at build time that must remain
    invariant across any subsequent ``reset_operands`` call."""

    name: str
    dtype_name: str
    local_shape: tuple[int, ...]
    local_strides: tuple[int, ...]
    package: str
    device_id: int | Literal["cpu"]

    def check(self, wrapped: TensorHolder) -> None:
        check_no_lazy_conjugation(wrapped, name=f"operand '{self.name}'")
        if wrapped.name != self.package:
            raise ValueError(f"The package for '{self.name}' ({wrapped.name}) must match the original one ({self.package}).")
        if wrapped.device_id != self.device_id:
            raise ValueError(
                f"The device id for '{self.name}' ({wrapped.device_id}) must match the original one "
                f"({self.device_id}), which is also where the distributed runtime is bound on this rank."
            )
        if wrapped.dtype != self.dtype_name:
            raise ValueError(f"The dtype for '{self.name}' ({wrapped.dtype}) must match the original one ({self.dtype_name}).")

        utils.check_attribute_match(self.local_shape, tuple(wrapped.shape), f"local shape of operand '{self.name}'")
        utils.check_attribute_match(self.local_strides, tuple(wrapped.strides), f"local strides of operand '{self.name}'")


@dataclass(frozen=True, slots=True)
class ResolvedSpec:
    """
    Immutable, op-agnostic description of the problem, resolved once from the
    reduced spec.

    Attributes are per-operand, indexed by the op's declared operand order, so
    any operand count works. Holds only the *derived* facts.

    "Resolved" means post-reduction and finalized, not identical on every rank:
    most facts are cross-rank-identical, but ``grid_coords`` / ``local_extents`` /
    ``reset_invariants`` are deliberately this rank's own.
    """

    package: str
    stream_package: str
    memory_space: Literal["cuda", "cpu"]
    execution_space: Literal["cuda"]
    compute_cuda_dtype: Any
    compute_dtype_name: str
    # per-operand facts, indexed by operand position (see class docstring)
    cuda_dtype: tuple[Any, ...]
    distribution: tuple[Distribution, ...]
    process_grid: tuple[ProcessGrid, ...]
    grid_shape: tuple[tuple[int, int], ...]
    grid_coords: tuple[tuple[int, int], ...]
    block_sizes: tuple[tuple[int, int], ...]
    local_extents: tuple[tuple[int, int], ...]
    global_extents: tuple[tuple[int, int], ...]
    # 1-based ``(ia, ja)`` sub-descriptor origin; currently always ``(1, 1)``.
    submatrix_iaja: tuple[tuple[int, int], ...]
    need_mirror: tuple[bool, ...]
    inplace: tuple[bool, ...]
    reset_invariants: tuple[OperandResetInvariants, ...]


def _validate_cusolvermp_version(*, handle: int, logger: logging.Logger) -> int:
    """Validate the local cuSOLVERMp library version against the minimum."""
    assert handle is not None, "_validate_cusolvermp_version requires a cuSOLVERMp handle"
    version = int(cusolverMp.get_version(handle))
    if version < _MIN_CUSOLVERMP_VERSION:
        raise RuntimeError(f"cuSOLVERMp version {version} is below the required minimum {_MIN_CUSOLVERMP_VERSION}.")
    logger.info("cuSOLVERMp version %d validated.", version)
    return version


def _device_view(ptr: int, count: int, dtype: str, *, owner: object):
    """Wrap a raw device pointer as an nccl.core buffer with the *correct* device.

    nccl.core's public collectives infer a buffer's pointer, count, dtype, and
    CUDA device from the object passed in. Our info word lives in an ``NDBuffer``,
    which exports no such protocol, so we build the buffer object ourselves.

    A bare ``__cuda_array_interface__`` object does not work: CAI v3 has no device
    field, so cuda.core resolves the device via
    ``cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL)``, which the
    cuda-python bindings return as 0 for every pointer (a binding read/write field
    mismatch; see https://github.com/NVIDIA/cuda-python/pull/2752). With device 0,
    nccl.core's device check passes only on rank 0 and every other rank raises
    ``NcclInvalid`` and deadlocks the grouped collective.

    A ``cuda.core.Buffer`` avoids the query: it carries the device explicitly and
    exposes it via DLPack (``__dlpack_device__``). We wrap the pointer as a
    *non-owning* Buffer (``owner`` keeps the allocation alive).
    """
    from cuda.core import Buffer  # type: ignore
    from cuda.core.utils import StridedMemoryView  # type: ignore

    np_dtype = np.dtype(dtype)
    buf = Buffer.from_handle(ptr, count * np_dtype.itemsize, owner=owner)
    return StridedMemoryView.from_buffer(buf, (count,), dtype=np_dtype)


class _InfoState:
    """
    The ``info`` word cuSOLVERMp routines write, plus its cross-rank reduce slots.
    """

    _INFO_DTYPE: Final[str] = "int32"

    __slots__ = ("_alloc_stream", "_info_d", "_info_h", "_send_view", "_vmax_view", "_vmin_view")

    def __init__(self, *, device_id: int, stream_holder: StreamHolder) -> None:
        self._alloc_stream = stream_holder.obj

        # Element 0 holds the info word and feeds the cross-rank check; elements 1
        # and 2 receive its MAX and MIN reductions.
        #
        # Every routine is handed that same element 0, which is safe because the work is
        # enqueued in order on a single stream and the reduce reads element 0 while
        # writing elements 1 and 2: a routine launched later cannot corrupt a reduce
        # already enqueued ahead of it, only overwrite a word that reduce has stopped
        # depending on. This holds whether or not the enqueuing method goes on to block;
        # ordering against work on another stream is the caller's responsibility.
        self._info_h = NumpyTensor.empty((3,), dtype=self._INFO_DTYPE)
        self._info_d = CudaTensor.empty((3,), device_id, dtype=self._INFO_DTYPE, stream_holder=stream_holder)

        # The info allocation's device pointer is stable for this object's lifetime, so
        # build the nccl.core buffer views (send + the MAX/MIN reduce slots) once here
        # rather than on every collective.
        info_ptr = self._info_d.data_ptr
        itemsize = self._info_d.itemsize
        self._send_view = _device_view(info_ptr, 1, self._INFO_DTYPE, owner=self._info_d)
        self._vmax_view = _device_view(info_ptr + itemsize, 1, self._INFO_DTYPE, owner=self._info_d)
        self._vmin_view = _device_view(info_ptr + 2 * itemsize, 1, self._INFO_DTYPE, owner=self._info_d)

    @property
    def info_device_ptr(self) -> int:
        return self._info_d.data_ptr

    def reset_info_device(self, stream_holder: StreamHolder) -> None:
        """Stream-ordered zero of the shared info word."""
        (status,) = cbr.cudaMemsetAsync(self._info_d.data_ptr, 0, np.dtype(self._INFO_DTYPE).itemsize, stream_holder.ptr)
        if status != cbr.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaMemsetAsync on the info word failed with status {status!r}")

    def sync_and_check_collectively(
        self,
        stream_holder: StreamHolder,
        *,
        nccl_comm,
        positive_info_message: Callable[[int], str] | None = None,
    ) -> None:
        """Sync, reduce the per-rank ``info`` word across ranks, and raise.

        ``info`` semantics: 0 = success, <0 = illegal argument (always a
        solver-internal bug -> ``AssertionError``), >0 = routine-specific and raised as
        ``positive_info_message(info)``. Omit when a routine does not
        define a positive value.
        """
        assert nccl_comm is not None  # should have been enforced at engine init
        multi_rank = nccl_comm.nranks > 1
        if multi_rank:
            # MAX alone misses negatives (max(-3, 0) == 0), MIN alone misses
            # positives; do both, grouped into one NCCL launch writing distinct
            # outputs. The device-explicit buffer views (see _device_view) are built
            # once in __init__ and reused here.
            import nccl.core as nccl  # type: ignore

            with nccl.group():
                nccl_comm.allreduce(self._send_view, self._vmax_view, nccl.MAX, stream=stream_holder.ptr)
                nccl_comm.allreduce(self._send_view, self._vmin_view, nccl.MIN, stream=stream_holder.ptr)

        # copy_ is blocking here.
        self._info_h.copy_(self._info_d, stream_holder)
        if multi_rank:
            vmax = self._info_h.tensor[1]
            vmin = self._info_h.tensor[2]
        else:
            vmax = vmin = self._info_h.tensor[0]

        # Check the illegal-argument case first (via AssertionError, to survive
        # ``python -O``) so an internal bug still surfaces even when another rank
        # also flags a positive-info failure.
        if vmin < 0:
            raise AssertionError(f"Internal error: cuSOLVERMp reported an illegal argument at position {-vmin} (info={vmin}).")
        if positive_info_message is not None and vmax > 0:
            raise RuntimeError(positive_info_message(int(vmax)))

    def sync_and_read_locally(self, stream_holder: StreamHolder) -> int:
        """Sync and read this rank's ``info`` word, without reducing it.

        For classifying what a routine just did locally -- which failure did it hit? --
        rather than deciding the op's outcome, so it adds no collective and is safe on a
        path a rank may reach alone. Turning a word into the op's verdict belongs to
        :meth:`sync_and_check_collectively`, which reduces across ranks first.
        """
        # copy_ is blocking here.
        self._info_h.copy_(self._info_d, stream_holder)
        return int(self._info_h.tensor[0])

    def free(self, last_compute_event: Event | None = None) -> None:
        if last_compute_event is not None and self._alloc_stream is not None:
            self._alloc_stream.wait(last_compute_event)
        # Drop the cached views first: each holds the info tensor alive via its
        # non-owning Buffer's ``owner``, so they must go before (or with) _info_d.
        self._send_view = None
        self._vmax_view = None
        self._vmin_view = None
        self._info_h = None
        self._info_d = None


@dataclass
class _OperandResources:
    """
    Per-operand mutable resource state owned by DistributedOp.
    Constructed knowing only ``name`` and ``user``; every other field
    starts empty and is bound by the construction steps.
    """

    name: str

    # The user's operand wrapper, retained only while a mirror is in use: it is the
    # copy-back / ``release_operands`` handle while ``compute`` holds the mirror. For an
    # operand that needs no mirror (cuda + inplace), the wrapper is moved into
    # ``compute`` and this is reset to None -- so in steady state ``user`` is non-None
    # iff ``self._resolved_spec.need_mirror[i]``. The None default also keeps the
    # partial-init rollback safe.
    user: TensorHolder | None

    # The active buffer handed to cuSOLVERMp as ``data_ptr``: a device mirror when one
    # is needed, else the user's GPU tensor itself (cuda + inplace). Bound during
    # construction and always a real compute-space buffer thereafter, hence the
    # non-optional type despite the None the record starts life with (nothing reads it
    # before construction binds it, the rollback path included).
    compute: TensorHolder = None  # type: ignore[assignment]

    desc: int | None = None
    grid: int | None = None
    grid_cached: bool = False
    lld: int = 0

    # Whether ``compute`` currently holds a faithful copy of ``user`` (no refresh needed
    # before the next routine): True after the initial staging copy and after
    # ``reset_operands``; set False once a routine mutates ``compute``, whether it leaves a
    # result there (the factors from getrf/potrf, the solution from getrs/potrs) or only
    # scrap a later call must not re-read. Lets both steps skip the H2D/D2D refresh copy
    # when the buffer is already in sync (e.g. the first use after construction/reset),
    # and makes a repeated factorize() re-read the pristine input rather than
    # re-factorizing the previous factors.
    synced: bool = True


def create_compute_mirror(
    src: TensorHolder,
    *,
    device_id: int,
    same_space: bool,
    stream_holder,
) -> TensorHolder:
    """Allocate a fresh execution-space mirror for ``src`` and copy its data in.

    Two implementations behind one signature:

    * Cross-space (cpu operand, cuda execution, ``same_space=False``):
      ``TensorHolder.to`` handles the allocation and the H2D copy in one call.
    * Same-space (cuda operand, cuda execution, ``same_space=True``): allocate a
      fresh same-device dense (column-major, tight ``lld``) buffer via
      ``TensorHolder.empty`` and ``copy_`` D2D. We must not reuse
      ``src.to(device_id)`` here -- a same-device ``.to`` is a no-op that returns
      ``self`` and would alias the user's tensor instead of cloning it. Laying
      the mirror out with tight F-strides also avoids sizing an allocation for a
      padded (sliced) source, which ``TensorHolder.empty`` cannot represent.
    """
    if same_space:
        dst = src.__class__.empty(
            shape=src.shape,
            device_id=device_id,
            dtype=src.dtype,
            strides=compute_strides(src.shape, "F"),
            stream_holder=stream_holder,
        )
        dst.copy_(src, stream_holder=stream_holder)
        return dst
    return src.to(device_id, stream_holder)


# ###########################################################################
# ``DistributedOp``
# ###########################################################################


class InvalidDistributedOpState(Exception):
    """Raised when a public method is called after :meth:`DistributedOp.free`."""


# __enter__ returns self, and this makes its annotation say "whatever class the caller
# actually built", so `with Subclass(...) as op` types op as Subclass, not DistributedOp.
# TODO: typing.Self spells this in one line, but it needs the floor to be 3.11.
_DistributedOpT = TypeVar("_DistributedOpT", bound="DistributedOp")


class DistributedOp(ABC):
    """
    Base class for stateful distributed dense operations built on cuSOLVERMp.

    When implementing a derived class:

    * Implement the abstract methods defined below.

    * Enter ``self._device_scope`` in public methods around CUDA work, including
      calls to private helpers that access CUDA resources::

          class MyOp(DistributedOp):
              def reset_operands_unchecked(self, *, a=None, b=None, stream=None):
                  with self._device_scope:
                      self._reset_operands_unchecked((a, b), stream=stream)

    * Public base methods, such as ``super().release_operands()``, must be called
      without entering the device scope because they handle their own checks,
      early exits, and device selection and the device scope is not reentrant::

          class MyOp(DistributedOp):
              def release_operands(self):
                  super().release_operands()

    * Implement private CUDA hooks and helpers assuming the caller holds the
      scope; do not enter it again::

          class MyOp(DistributedOp):
              def _allocate_aux(self, stream_holder):
                  # Called by the base class with the device scope active.
                  ...

      Metadata-only helpers need no device scope.
    """

    __slots__ = (
        # Immutable, cross-rank-consistent derived spec; runtime / distributed context.
        "_resolved_spec",
        "_runtime",
        # Cached cuda scopes and device scope.
        "_cuda_scopes",
        "_device_scope",
        # Resolver every ``stream=`` argument goes through.
        "_stream_resolver",
        # Lifecycle flags.
        "_valid_state",
        "_planned",
        "_operands_released",
        # cuSOLVERMp resources.
        "_handle",
        "_version",
        "_planned_sizes",
        "_device_workspace",
        "_host_workspace",
        "_last_compute_event",
        "_info",
        "_aux",
        "_aux_alloc_stream",
        # Operand identity and state.
        "_operand_names",
        "_operands",
        # Misc.
        "_options",
        "_logger",
    )

    # Type annotations for attributes assigned during construction, not in this class
    # body: the op's __init__ binds ``_options`` / ``_logger``, :meth:`__init__` here
    # binds ``_runtime``, and :meth:`_resolve_problem` / :meth:`_create_resources`
    # bind the remaining attributes.
    # Declared rather than pre-set to ``None`` so they stay non-Optional; what
    # ``_init_teardown_safe_defaults`` pre-sets is inferred and omitted. ``_options`` is
    # ``Any`` because each op brings its own options dataclass; the engine only touches
    # the shared ``blocking`` and ``handle`` fields.
    _options: Any
    _logger: logging.Logger
    _runtime: _RuntimeContext
    _resolved_spec: ResolvedSpec
    # Typed as the concrete resolver rather than the ``StreamResolver`` protocol: every
    # op here executes on the GPU, so a real CUDA stream always applies and the returned
    # holder is never the protocol's ``None``.
    _stream_resolver: StatefulCudaStreamResolver
    _operand_names: tuple[str, ...]

    # ------------------------------------------------------------------
    # Subclass hooks.
    # ------------------------------------------------------------------

    @abstractmethod
    def _reducible_options(self) -> ReducibleOptions:
        """
        Build the op's serialisable subset of options that must agree across ranks.

        Called in step 1 of :meth:`_resolve_problem`, which
        cross-checks it collectively.
        """
        raise NotImplementedError

    @abstractmethod
    def _resolve_spec(self, merged_spec: ReducibleProblemSpec, wrapped_operands: tuple[TensorHolder, ...]) -> ResolvedSpec:
        """
        Derive the immutable resolved spec from the reduced problem spec.

        Called in step 2 of :meth:`_resolve_problem`, once the
        reduction has agreed the spec and the options across ranks.
        ``wrapped_operands`` are this rank's wrapped operands, in declared operand order.
        This hook must only resolve metadata; resource creation follows separately.
        """
        raise NotImplementedError

    def _allocate_aux(self, stream_holder: StreamHolder) -> None:  # noqa: B027
        """
        Allocate the op's auxiliary device buffers into ``self._aux``, keyed by the
        op's own names.

        Called at the end of :meth:`_create_resources`, with the device scope active.
        Empty by default (deliberately non-abstract): ops needing no scratch beyond the
        workspaces leave it alone.
        """

    @abstractmethod
    def _compute_workspace_sizes(self, stream_holder) -> dict[str, tuple[int, int]]:
        """
        Compute the (device, host) workspace bytes for each of the op's fixed-shape
        cuSOLVERMp routines, keyed by a routine name the op chooses.

        Called once by :meth:`plan`, which stashes the per-routine sizes.
        The device scope is active when this hook is called.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Construction.
    # ------------------------------------------------------------------

    def __init__(
        self,
        *,
        operand_inputs: Sequence[OperandInput],
        distributions: Sequence[Distribution],
        stream,
    ) -> None:
        """
        Run the construction sequence shared by every op: teardown-safe defaults
        -> runtime context -> problem resolution -> scopes -> resource creation
        (rollback-guarded).

        Call this from a concrete op's ``__init__`` once ``_options`` and ``_logger``
        are bound since this method uses them, and pass the ``operand_inputs`` /
        ``distributions`` that describe the problem.
        See :class:`DirectSolver` for a worked example.
        """
        # Default-initialize every slot so the rollback cleanup can work safely.
        self._init_teardown_safe_defaults()

        self._logger.info("= SPECIFICATION PHASE =")

        # Resolve the runtime context (verify the NCCL communicator and capture
        # rank/device).
        self._runtime = resolve_runtime_context()

        self._resolve_problem(operand_inputs=operand_inputs, distributions=distributions)

        blocking = self._options.blocking is True or self._resolved_spec.memory_space != self._resolved_spec.execution_space
        # Instances stay on their creating thread, so cache its scopes once.
        self._cuda_scopes = ThreadLocalCudaScopes(self._runtime.device_id, blocking=blocking).local
        # Cached too: every *public* method enters this scope.
        self._device_scope = self._cuda_scopes.device_scope

        # Keep partial-init rollback inside the same device scope as resource creation.
        with self._device_scope:
            try:
                self._create_resources(stream)
            except BaseException:
                # Construction failed partway through; release whatever was already built.
                # Call _release_internal_resources() directly rather than free() because
                # _valid_state is still False, so free() would short-circuit to a no-op.
                # _release_internal_resources() tolerates partial init (each resource is
                # guarded by an is-not-None check).
                try:
                    self._release_internal_resources()
                except Exception:
                    self._logger.exception("%s: error during partial-init rollback", type(self).__name__)
                raise

        self._valid_state = True
        self._logger.info("The %s instance has been created.", type(self).__name__)

    def _init_teardown_safe_defaults(self) -> None:
        """
        Pre-initialize every slot the rollback / release paths guard so a
        partial-init failure can walk them safely.

        Called as the first line of :meth:`__init__`, so ``__init__``'s
        rollback path can read these slots without raising. Subclasses
        that add rollback-guarded slots of their own extend this hook
        chaining through ``super()``.
        """
        # Unannotated, unlike its siblings: __init__ flips it to True and comes first in
        # source order, so mypy binds the type there and reads an annotation as a redef.
        self._valid_state = False
        self._planned: bool = False
        # Per-routine workspace sizes (dev, host) queried once by plan(); empty until then.
        self._planned_sizes: dict[str, tuple[int, int]] = {}
        self._operands_released: bool = False

        self._handle: int | None = None
        self._version: int | None = None

        # One record per declared operand, in that order; a tuple because the operand
        # set never changes -- only the fields inside each record do.
        self._operands: tuple[_OperandResources, ...] = ()
        self._aux: dict[str, NDBufferTensor] = {}
        self._aux_alloc_stream = None
        self._info: _InfoState | None = None

        self._device_workspace: Workspace | None = None
        self._host_workspace: Workspace | None = None
        self._last_compute_event = None

        # ``self._resolved_spec`` / ``_runtime`` are declared as class-level annotations
        # (see the top of the class) and bound during construction; they are
        # deliberately NOT pre-set to None here. The only rollback reader
        # (``_release_internal_resources``) reaches ``_runtime`` through
        # ``getattr(self, "_runtime", None)`` and never touches ``self._resolved_spec``.

    def _resolve_problem(
        self,
        *,
        operand_inputs: Sequence[OperandInput],
        distributions: Sequence[Distribution],
    ) -> None:
        """
        Collectively validate inputs, resolve the spec, and prepare operand records.
        This phase must not allocate solver-owned CUDA resources.
        """
        # The declared operand order is deduced from the ``operand_inputs``.
        # Stash it (their ``.name``, in order) so downstream state can
        # address operands by position, and every position still has
        # a name to put in a message.
        self._operand_names = tuple(o.name for o in operand_inputs)

        # ---- step 1: collective problem spec ----
        # Build this rank's leaf spec and reduce it across ranks. Wrapping
        # runs inside the collective driver (not here) so a failed wrap on
        # any rank raises symmetrically -- keeping ``allreduce_object``
        # deadlock-free; the driver hands this rank's wrapped operands back
        # as a local we thread into resolve + the operand records below.
        merged_spec: ReducibleProblemSpec
        merged_spec, wrapped_operands = collective_problem_spec(
            operand_inputs=operand_inputs,
            distributions=distributions,
            options=self._reducible_options(),
            runtime=self._runtime,
        )

        # ---- step 2: resolved spec ----
        # Once the problem spec has been agreed across ranks, derive the resolved spec.
        # That agreement covers the options too, which is what makes this the first
        # point at which an op may bind state dispatching on them.
        self._resolved_spec = self._resolve_spec(merged_spec, wrapped_operands)

        # ---- step 3: per-operand resource records ----
        # Build the per-operand resource records from the wrapped operands. Their
        # order matches the resolved spec's per-operand tuples (both are the op's
        # declared operand order); the facts live on ``self._resolved_spec.<field>[i]``.
        self._operands = tuple(
            _OperandResources(name=name, user=wrapped)
            for name, wrapped in zip(self._operand_names, wrapped_operands, strict=True)
        )

        # ---- step 4: collective buffer-fit validation ----
        # Enforce per-rank buffer-fit collectively (symmetric raise) before
        # any per-rank-failable resource allocation.
        self._check_local_shapes_collective()

    def _create_resources(self, stream) -> None:
        """
        The caller must hold the device scope; :meth:`__init__` owns partial-init rollback.
        """
        self._stream_resolver = StatefulCudaStreamResolver(self._resolved_spec.stream_package, self._runtime.device_id)
        stream_holder = self._stream_resolver(stream)
        self._logger.info("Resource allocation stream: %s", stream_holder)

        if self._options.handle is not None:
            self._handle = self._options.handle
        else:
            self._handle = get_handle(self._runtime.device_id, stream_holder.ptr)

        self._version = _validate_cusolvermp_version(handle=self._handle, logger=self._logger)

        # stream_holder holds the stream resolved from the solver constructor's
        # stream argument. Bind it here so cuSOLVERMp uses it during setup.
        # The caller must order dependent work when using multiple streams
        # stated explicitly in our API contract.
        cusolverMp.set_stream(self._handle, stream_holder.ptr)
        setup_failed = np.zeros(1, dtype=np.int32) if self._runtime.nranks > 1 else None

        # Complete collective grid creation before rank-local operand and descriptor setup.
        self._create_grids()
        setup_error = None
        try:
            self._resolve_active_operand_buffers(stream_holder)
            self._resolve_active_local_ld()
            self._create_descriptors()
            self._create_workspaces(stream_holder)
            self._allocate_aux(stream_holder)
        except BaseException as e:
            if setup_failed is None:
                raise
            setup_failed[0] = 1
            setup_error = e

        if setup_failed is not None:
            # Share setup failures before any rank can enter another solver collective.
            self._runtime.process_group.allreduce_buffer(setup_failed, op=ReductionOp.MAX)
            if setup_error is not None:
                raise setup_error
            if setup_failed[0]:
                raise RuntimeError("cuSOLVERMp resource setup failed on another rank.")

    def _check_local_shapes_collective(self) -> None:
        """Reduce the per-rank buffer-fit verdicts so a too-small local buffer on
        any rank fails construction on every rank."""
        rank = self._runtime.rank
        too_small_flags = []
        too_small_here = []
        for i, operand in enumerate(self._operands):
            assert operand.user is not None
            fits = local_shape_fits(operand.user, self._resolved_spec.local_extents[i])
            too_small_flags.append(0 if fits else 1)
            if not fits:
                too_small_here.append(operand.name)

        if too_small_here:
            self._logger.error(
                "rank=%d local operand buffer(s) %s too small for the BlockCyclic distribution; "
                "cuSOLVERMp would read past the buffer.",
                rank,
                too_small_here,
            )

        flags = np.array(too_small_flags, dtype=np.int32)
        if self._runtime.nranks > 1:
            self._runtime.process_group.allreduce_buffer(flags, op=ReductionOp.MAX)

        too_small_anywhere = [name for name, flag in zip(self._operand_names, flags, strict=True) if flag]
        if too_small_anywhere:
            raise ValueError(
                f"Local operand buffer(s) {too_small_anywhere} are smaller than the BlockCyclic distribution prescribes on at "
                f"least one rank. Pass local operands sized consistently with the distribution."
            )

    def _resolve_active_operand_buffers(self, stream_holder) -> None:
        """Bind each operand's active compute buffer: a mirror when needed, else
        the user's tensor itself (which then vacates the user slot)."""
        same_space = self._resolved_spec.memory_space == self._resolved_spec.execution_space
        mirrored = []
        for i, operand in enumerate(self._operands):
            assert operand.user is not None
            if self._resolved_spec.need_mirror[i]:
                operand.compute = create_compute_mirror(
                    operand.user, device_id=self._runtime.device_id, same_space=same_space, stream_holder=stream_holder
                )
                mirrored.append(operand.name)
            else:
                operand.compute = operand.user
                operand.user = None
        if mirrored:
            self._logger.info(
                "rank=%d; staged operands %s into a separate device buffer (memory_space=%s, execution_space=%s).",
                self._runtime.rank,
                mirrored,
                self._resolved_spec.memory_space,
                self._resolved_spec.execution_space,
            )

    def _resolve_active_local_ld(self) -> None:
        """Set each operand's descriptor ``lld`` from its active compute buffer."""
        for i, operand in enumerate(self._operands):
            operand.lld = operand_lld(operand.compute, self._resolved_spec.local_extents[i][0])
        if self._logger.isEnabledFor(logging.INFO):
            self._logger.info(
                "rank=%d; llds=%s (memory_space=%s)",
                self._runtime.rank,
                {operand.name: operand.lld for operand in self._operands},
                self._resolved_spec.memory_space,
            )

    def _create_grids(self) -> None:
        assert self._handle is not None
        assert self._version is not None
        nccl_comm = self._runtime.distributed_ctx.nccl_comm
        assert nccl_comm is not None  # enforced by resolve_runtime_context

        for operand, shape, process_grid in zip(
            self._operands, self._resolved_spec.grid_shape, self._resolved_spec.process_grid, strict=True
        ):
            if self._version >= _GRID_CACHE_MIN_VERSION:
                operand.grid = _grid_cache.get_library_process_grid(
                    process_grid, self._runtime.device_id, nccl_comm, handle=self._handle
                )
                operand.grid_cached = True
            else:
                operand.grid = cusolverMp.create_device_grid(self._handle, nccl_comm.ptr, *shape, grid_mapping(process_grid))

    def _create_descriptors(self) -> None:
        for i, operand in enumerate(self._operands):
            assert operand.grid is not None
            operand.desc = create_matrix_desc_for(
                operand.grid,
                self._resolved_spec.cuda_dtype[i],
                self._resolved_spec.global_extents[i],
                self._resolved_spec.block_sizes[i],
                operand.lld,
            )
            self._logger.debug("cuSOLVERMp %s grid=%d desc=%d", operand.name, operand.grid, operand.desc)

    def _create_workspaces(self, stream_holder) -> None:
        self._info = _InfoState(device_id=self._runtime.device_id, stream_holder=stream_holder)

        # Device scratch from the operand package's pool (no user allocator; this
        # is likely to move to NCCL symmetric memory later).
        device_allocator = memory._MEMORY_MANAGER[self._resolved_spec.stream_package](self._runtime.device_id, self._logger)
        self._device_workspace = Workspace(device_allocator, self._logger, label="cuSOLVERMp device workspace")

        # Pageable host memory (not pinned): sidesteps a cuSOLVERMp 0.8.0 bug with
        # pinned host workspace, and there is no async overlap to accelerate since
        # every op's routines are host-blocking today.
        if self._version == 800:
            self._host_workspace = Workspace(
                HostMemoryManager(logger=self._logger),
                self._logger,
                label="cuSOLVERMp host workspace",
            )
        else:
            self._host_workspace = Workspace(
                get_pinned_memory_resource(self._runtime.device_id),
                self._logger,
                device_id=self._runtime.device_id,
                label="cuSOLVERMp host workspace",
            )

    # ------------------------------------------------------------------
    # Execution helpers, shared by every routine an op launches.
    # ------------------------------------------------------------------

    def _refresh_compute_operand_if_stale(self, index: int, stream_holder) -> None:
        """Re-stage an operand's mirror from the user's current values when it is no
        longer in sync.

        A routine that mutates its operand leaves the mirror holding whatever it wrote, so
        a repeated call must re-read the user's operand rather than run on that; ``synced``
        skips the copy when the mirror is already current. With no mirror (gpu + inplace)
        the user's tensor IS the live buffer, so this is a no-op.
        """
        operand = self._operands[index]
        if not self._resolved_spec.need_mirror[index] or operand.synced:
            return
        assert operand.user is not None, f"'{operand.name}' mirror expected but no user handle is held"
        same_space = self._resolved_spec.memory_space == self._resolved_spec.execution_space
        if operand.compute.tensor is None:
            operand.compute = create_compute_mirror(
                operand.user, device_id=self._runtime.device_id, same_space=same_space, stream_holder=stream_holder
            )
        else:
            operand.compute.copy_(operand.user, stream_holder=stream_holder)
        operand.synced = True

    def _copy_to_user_operand_if_inplace(self, index: int, stream_holder) -> None:
        """Copy an operand's compute buffer back into the user's tensor when in place.

        The counterpart to :meth:`_refresh_compute_operand_if_stale`: a routine that ran
        on a mirror left its output there, so an operand the user asked to be written in
        place needs that output copied home. With no mirror (gpu + inplace) the user's
        tensor IS the buffer the routine wrote, so this is a no-op.

        Call this only once the output is known good: a routine that failed has still
        written the buffer, and copying that home would destroy the user's input.
        """
        if not (self._resolved_spec.need_mirror[index] and self._resolved_spec.inplace[index]):
            return
        operand = self._operands[index]
        assert operand.user is not None
        operand.user.copy_(operand.compute, stream_holder=stream_holder)

    def _sync_and_check_info_collectively(
        self, stream_holder, *, positive_info_message: Callable[[int], str] | None = None
    ) -> None:
        """Sync + cross-rank reduce a routine's ``info`` word and raise on failure.

        Every cuSOLVERMp routine returns an ``info`` word: the caller supplies
        ``positive_info_message`` for a routine that defines a positive-info failure,
        and omits it for one that does not. It checks the shared info word held by
        ``self._info``, i.e. whatever the routine that just ran wrote there.
        """
        assert self._info is not None
        self._info.sync_and_check_collectively(
            stream_holder,
            nccl_comm=self._runtime.distributed_ctx.nccl_comm,
            positive_info_message=positive_info_message,
        )

    @contextmanager
    def _routine_call_ctx(self, stream_holder, *, target_index: int | None, sizes_key: str | None):
        """Scope one routine call that mutates an operand: stage, size, then invalidate.

        ``target_index`` is the operand the routine reads and then mutates or None
        for a routine that mutates no declared operand. ``sizes_key`` names the routine's
        own :meth:`_compute_workspace_sizes` entry, or None for a routine taking no
        workspace. The caller must hold the device scope.

        Normal exit records a completion event without synchronizing the host.
        The caller decides whether and when to wait.
        """
        if target_index is not None:
            self._refresh_compute_operand_if_stale(target_index, stream_holder)

        device_workspace, host_workspace = self._device_workspace, self._host_workspace
        assert device_workspace is not None and host_workspace is not None
        # ``Workspace`` never shrinks the held buffer, so a smaller request after a larger
        # one just reuses the existing allocation; the correct size is set here, before
        # yielding for the routine to run, so it runs at its own queried size.
        device_bytes, host_bytes = self._planned_sizes[sizes_key] if sizes_key is not None else (0, 0)
        device_workspace.set_size(device_bytes)
        host_workspace.set_size(host_bytes)

        # Always call the launch scope with blocking=False here, leaving it to
        # the caller to decide if/when to synchronize, including after any
        # further work on the same stream.
        # The completion event is still recorded for workspace lifetime tracking.
        with (
            device_workspace.allocate_perhaps(stream_holder, get_last_event=lambda: self._last_compute_event) as device_wsp,
            host_workspace.allocate_perhaps(stream_holder, get_last_event=lambda: self._last_compute_event) as host_wsp,
            self._cuda_scopes.launch_scope(stream_holder, timing=False, blocking=False) as (event, _),
        ):
            self._last_compute_event = event
            cusolverMp.set_stream(self._handle, stream_holder.ptr)
            yield device_wsp, host_wsp

        if target_index is not None:
            self._operands[target_index].synced = not self._resolved_spec.need_mirror[target_index]

    # ------------------------------------------------------------------
    # Preconditions.
    # ------------------------------------------------------------------

    def _check_valid(self, *args, **kwargs):
        if not self._valid_state:
            # Use type(self).__name__ so that it pritns the specific op's own name
            # rather than printing "The DistributedOp object ...".
            raise InvalidDistributedOpState(f"The {type(self).__name__} object cannot be used after resources are freed")

    def _check_planned(self, *args, **kwargs):
        what = kwargs["what"]
        if not self._planned:
            raise RuntimeError(f"{what} cannot be performed before plan() has been called.")

    def _check_valid_operands(self, *args, **kwargs):
        what = kwargs["what"]
        if self._operands_released:
            raise RuntimeError(
                f"{what} cannot be performed after the operands have been released. "
                f"Use reset_operands() to provide new operands before performing the {what.lower()}."
            )

    # ------------------------------------------------------------------
    # Planning (generic: query every routine's workspace once).
    # ------------------------------------------------------------------

    # Preconditions are referenced by bare name (not ``DistributedOp._check_*``):
    # the class isn't bound yet while its own body executes, but the check functions
    # already are (defined just above).
    @utils.precondition(_check_valid)
    @utils.precondition(_check_valid_operands, "Planning")
    def plan(self, *, stream: utils.AnyStream | int | None = None) -> None:
        """Query every fixed-shape routine's workspace size once and stash the
        per-routine sizes; each routine's size is restored on the shared, grow-only
        workspace right before that routine launches.

        Common to every stateful op: it merely asks the op -- via
        :meth:`_compute_workspace_sizes` -- for each of its routines' sizes
        and stashes them, so any op that launches cuSOLVERMp routines
        plans the same way.

        Idempotent: a repeat call after a successful plan is a logged no-op.
        """
        if self._planned:
            self._logger.info("Skipping planning since it has already been performed in a previous call.")
            return
        self._logger.info("= PLANNING PHASE =")

        with self._device_scope:
            stream_holder = self._stream_resolver(stream)
            self._logger.info("The specified stream for plan is %s.", stream_holder)

            # *_buffer_size queries launch no kernels; set the stream for consistency.
            cusolverMp.set_stream(self._handle, stream_holder.ptr)
            workspace_sizes = self._compute_workspace_sizes(stream_holder)

            # Only stash the per-routine sizes: each routine's size is restored on the
            # shared grow-only workspace right before that routine launches (and any
            # future call-time routine would size itself likewise). plan() deliberately
            # does NOT pre-size the workspace to any aggregate -- a max here would
            # just be overwritten before the first allocation ever happens.
            self._planned_sizes = workspace_sizes
            if self._logger.isEnabledFor(logging.INFO):
                self._logger.info(
                    "Planned cuSOLVERMp workspaces (routines: %s).",
                    ", ".join(
                        f"{routine}=dev{device_bytes}/host{host_bytes}"
                        for routine, (device_bytes, host_bytes) in workspace_sizes.items()
                    ),
                )
            self._planned = True

    # ------------------------------------------------------------------
    # reset / release / free lifecycle (generic over operands).
    # ------------------------------------------------------------------

    def _on_operand_reset(self, index: int) -> None:  # noqa: B027
        """
        Subclass hook to let each op react, if needed, to the operand at ``index``
        being reset (e.g. invalidate results cached from an operand
        whose value just changed). ``index`` is its position in declared operand order,
        and the new tensor is already in place, so the hook may read it.
        This is intentionally non-abstract, ops holding no such state leave this alone.
        """

    def _reset_operands_impl(self, replacements: Sequence[TensorHolder | None], *, stream) -> None:
        same_space = self._resolved_spec.memory_space == self._resolved_spec.execution_space
        stream_holder = None
        for i, replacement in enumerate(replacements):
            if replacement is None:
                continue
            operand = self._operands[i]
            if not self._resolved_spec.need_mirror[i]:
                # cuda + inplace: alias the user's GPU tensor.
                operand.compute.tensor = replacement.tensor
            else:
                if stream_holder is None:
                    stream_holder = self._stream_resolver(stream)
                if self._operands_released or operand.compute.tensor is None:
                    # No live mirror to copy into (released, or a prior routine
                    # handed the buffer to the user). Allocate a fresh one.
                    operand.compute = create_compute_mirror(
                        replacement, device_id=self._runtime.device_id, same_space=same_space, stream_holder=stream_holder
                    )
                else:
                    operand.compute.copy_(replacement, stream_holder=stream_holder)
                operand.user = replacement
            # The mirror (or the live buffer, no-mirror case) now holds the freshly
            # pushed operand, so the op's next routine can skip the refresh copy.
            operand.synced = True
            # Notify per operand as it lands rather than once after the loop: a later
            # operand's copy can still fail, and this one's buffer has already changed.
            self._on_operand_reset(i)

        self._operands_released = False

    def _reset_operands(self, operands: Sequence[Any], *, stream) -> None:
        """
        ``operands`` is positional and covers every declared operand: entry ``i`` is
        the new tensor for operand ``i``, or ``None`` to keep the current one.
        The caller must hold the device scope.
        """
        assert len(operands) == len(self._operand_names), "one entry per declared operand is required"

        if self._operands_released:
            missing = [name for name, value in zip(self._operand_names, operands, strict=True) if value is None]
            if missing:
                raise ValueError(
                    f"After release_operands(), all operands must be provided to reset_operands(); missing {missing}."
                )
        elif all(value is None for value in operands):
            raise ValueError("reset_operands() requires at least one operand to be provided.")

        # Wrapping preserves position (and the ``None`` holes) so every index below
        # still lines up with ``_operand_names`` / ``_operands`` / the resolved spec.
        replacements: list[TensorHolder | None] = [
            None if value is None else tensor_wrapper.wrap_operand(value) for value in operands
        ]
        for i, replacement in enumerate(replacements):
            if replacement is not None:
                self._resolved_spec.reset_invariants[i].check(replacement)

        self._reset_operands_impl(replacements, stream=stream)

        for name, replacement in zip(self._operand_names, replacements, strict=True):
            if replacement is not None:
                self._logger.info("User-provided operand %s has been reset on rank %d.", name, self._runtime.rank)

    def _reset_operands_unchecked(self, operands: Sequence[Any], *, stream) -> None:
        """
        Unchecked version of ``reset_operands``. The caller must hold the device scope.
        """
        replacements: list[TensorHolder | None] = [
            None if value is None else tensor_wrapper.wrap_operand(value) for value in operands
        ]
        self._reset_operands_impl(replacements, stream=stream)

    @utils.precondition(_check_valid)
    def release_operands(self) -> None:
        """Release the operand device memory while keeping the plan/resources."""
        if self._operands_released:
            self._logger.info("Operands have already been released; nothing to do.")
            return

        with self._device_scope:
            # ``user`` is held only for a mirrored operand; ``compute`` is always bound (a
            # mirror or, with no mirror, the user's tensor that moved into it).
            for i, operand in enumerate(self._operands):
                operand.compute.tensor = None
                if self._resolved_spec.need_mirror[i]:
                    assert operand.user is not None
                    operand.user.tensor = None

            self._operands_released = True
            self._logger.info("User-provided operands have been released.")

    def _release_internal_resources(self) -> None:
        """Resource cleanup. Safe on partial init and on repeat calls (every
        resource below is guarded by an is-not-None check); the user-facing :meth:`free`
        wraps this with the ``_valid_state`` short-circuit. The caller must hold the
        device scope, including during constructor rollback.

        NCCL communicator teardown is intentionally NOT done here because the comm is
        owned by ``nvmath.distributed`` and outlives individual op instances.
        """
        if self._device_workspace is not None:
            self._device_workspace.release(self._last_compute_event)
            self._device_workspace = None
        if self._host_workspace is not None:
            self._host_workspace.release(self._last_compute_event)
            self._host_workspace = None

        # Release the info state, ordering its stream-ordered free after the last
        # compute event (mirrors the workspace release above) so teardown stays safe
        # even if execution ever goes non-blocking. Done before nulling
        # _last_compute_event.
        if self._info is not None:
            self._info.free(self._last_compute_event)
            self._info = None

        # Aux buffers: order their stream-ordered free after the last compute event,
        # mirroring the workspace release above.
        if self._aux:
            if self._last_compute_event is not None and self._aux_alloc_stream is not None:
                self._aux_alloc_stream.wait(self._last_compute_event)
            self._aux = {}
        self._aux_alloc_stream = None

        self._last_compute_event = None

        # Matrix descriptors and any solver-owned grids. ``_runtime`` is
        # set before the construction try, so it's present on any rollback; getattr keeps
        # this defensive if cleanup ever runs before it was assigned.
        runtime = getattr(self, "_runtime", None)
        if runtime is not None and self._operands:
            for operand in self._operands:
                if operand.desc is not None:
                    cusolverMp.destroy_matrix_desc(operand.desc)
                    operand.desc = None
                if operand.grid is not None:
                    if not operand.grid_cached:
                        cusolverMp.destroy_grid(operand.grid)
                    operand.grid = None
        # Handles are owned by the distributed runtime or by the caller.
        self._handle = None
        self._operands = ()

    def free(self) -> None:
        """Free the object's cuSOLVERMp resources. Idempotent."""
        if not self._valid_state:
            return
        try:
            with self._device_scope:
                self._release_internal_resources()
        except Exception:
            self._logger.critical("Internal error: only part of the object's resources have been released.")
            raise
        finally:
            self._valid_state = False
        self._logger.info("The object's resources have been released.")

    def __enter__(self: _DistributedOpT) -> _DistributedOpT:
        """Enter the context manager, returning this instance."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.free()
