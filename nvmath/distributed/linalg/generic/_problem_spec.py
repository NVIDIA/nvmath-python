# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
The per-rank problem specification and the cross-rank reducer that merges it
into the form each op's resolve step consumes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

import nvmath.distributed
from nvmath._internal.utils import check_no_lazy_conjugation
from nvmath.distributed._internal import tensor_wrapper
from nvmath.distributed.distribution import BlockCyclic, ProcessGrid

if TYPE_CHECKING:
    from nvmath.distributed.process_group import ProcessGroup
    from nvmath.internal.tensor_ifc import TensorHolder


# ----------------------------------------------------------------------
# Distributed-runtime facts.
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _RuntimeContext:
    """Per-rank distributed-runtime facts (rank / device differ across ranks).

    ``distributed_ctx`` is the single source of truth; the accessors delegate to it.
    """

    distributed_ctx: nvmath.distributed.DistributedContext

    @property
    def process_group(self) -> ProcessGroup:
        return self.distributed_ctx.process_group

    @property
    def rank(self) -> int:
        return self.process_group.rank

    @property
    def nranks(self) -> int:
        return self.process_group.nranks

    @property
    def device_id(self) -> int:
        return self.distributed_ctx.device_id


def resolve_runtime_context() -> _RuntimeContext:
    """Verify the NCCL communicator and snapshot the distributed context."""
    distributed_ctx = nvmath.distributed.get_context()
    if distributed_ctx is None:
        raise RuntimeError("nvmath.distributed runtime is not initialized; call nvmath.distributed.initialize(...) first.")
    if distributed_ctx.nccl_comm is None:
        raise RuntimeError(
            "The distributed dense engine requires the NCCL backend to be active on the "
            "distributed runtime; re-initialize nvmath.distributed with NCCL."
        )
    return _RuntimeContext(distributed_ctx=distributed_ctx)


# ----------------------------------------------------------------------
# Grid coordinates, operand traits, options, and the reducible problem spec.
# ----------------------------------------------------------------------


def _grid_coords(grid: ProcessGrid, rank: int) -> tuple[int, int]:
    """Return ``(myprow, mypcol)`` of ``rank`` inside a 2-D ``ProcessGrid``.

    Mirrors :meth:`BlockCyclic._calc_local_shape`:
      - COL_MAJOR: ``(r % nprow, r // nprow)``
      - ROW_MAJOR: ``(r // npcol, r % npcol)``

    Custom ``process_array`` grids are not handled.
    """
    nprow, npcol = grid.shape
    if grid.layout == ProcessGrid.Layout.COL_MAJOR:
        return rank % nprow, rank // nprow
    return rank // npcol, rank % npcol


def _is_col_major(o: TensorHolder) -> bool:
    """Return True if ``o``'s local layout is column-major (Fortran).

    Generalised F-order check with padded leading-dim allowance, of any ndim.
    For 2-D this matches cuSOLVERMp's matrix-descriptor constraint: unit stride
    down a column (``strides[0] == 1``) and a column-to-column stride at least
    ``shape[0]`` (the descriptor's ``lld``, which lets the user pass a slice of
    a larger allocation, e.g. ``A_buf[:, :n]`` from an ``(m, N)`` buffer with
    ``N > n``).

    Empty operands (any zero-sized dim) have degenerate strides on NumPy /
    CuPy -- we short-circuit to True so ranks that legitimately own no data
    don't fail the check.
    """
    # NOTE: ``o.strides`` is in elements (not bytes); see TensorHolder.strides.
    if any(d == 0 for d in o.shape):
        return True
    expected = 1
    for k in range(len(o.shape)):
        if o.shape[k] <= 1:
            continue
        # A single local row may still have padding between columns.
        if k == 0:
            if o.strides[k] != 1:
                return False
        elif o.strides[k] < expected:
            return False
        expected = o.shape[k] * o.strides[k]
    return True


@dataclass(frozen=True, slots=True)
class OperandInput:
    """
    Internal only: how a specific op declares one of its operands to
    ``DistributedOp``.
    """

    # The operand's name in the op's own API ("a", "b", ...).
    name: str

    # The unwrapped tensor the user passed.
    raw_user_tensor: Any

    # The local-array dimensionalities this operand accepts, checked on each
    # process against the array passed there: e.g. ``(2,)`` admits only
    # a 2-D tile, ``(1, 2)`` also admits a 1-D vector.
    ndim_allowed: tuple[int, ...]

    # May arrive 1-D and be promoted to 2-D ``(rows, 1)`` post-cross-rank (the
    # single-RHS 'b'), which is why its block-cyclic checks wait for that
    # promotion. Non-promotable operands are always 2-D, checked pre-cross-rank.
    promotable: bool = False


class ReducibleOptions:
    """Base for an op's cross-rank-meaningful options subset.

    Deliberately hard-codes **no** fields since these are op-specific, so
    each op defines its own subclass holding only the serialisable
    fields that MUST agree across ranks.
    Per-rank / unpicklable fields are excluded.

    This base supplies just the comparison *mechanism*: the instance rides inside
    :class:`ReducibleProblemSpec` and the reducer calls
    :meth:`raise_if_mismatch` (via :func:`_cross_check_options`)
    to raise on any inconsistency.
    """

    __slots__ = ()

    # Name the mismatch messages report. Every subclass must set it to the public
    # options class the user actually passed, since its own name is internal.
    options_class_name: ClassVar[str]

    # Replacement messages for fields whose name or value would mean nothing to the user
    # (e.g. a field derived from a public option), keyed by field name.
    mismatch_messages: ClassVar[dict[str, str]] = {}

    def raise_if_mismatch(self, other: ReducibleOptions) -> None:
        """Raise if any dataclass field differs from ``other`` (same subclass)."""
        for f in fields(self):  # type: ignore[arg-type]  # subclasses are dataclasses
            v1 = getattr(self, f.name)
            v2 = getattr(other, f.name)
            if self._values_differ(v1, v2):
                message = self.mismatch_messages.get(f.name)
                if message is None:
                    message = f"{self.options_class_name}.{f.name} is inconsistent across processes: {v1!r} != {v2!r}"
                raise ValueError(message)

    @staticmethod
    def _values_differ(v1: Any, v2: Any) -> bool:
        if v1 is v2:
            return False
        try:
            if isinstance(v1, np.ndarray) or isinstance(v2, np.ndarray):
                return not np.array_equal(v1, v2)
            return bool(v1 != v2)
        except Exception:
            return True


@dataclass(slots=True)
class ReducibleProblemSpec:
    """
    The reducible per-rank problem spec fed through ``allreduce_object``.
    We use ``list`` here because the reducer rewrites entries in place.
    """

    # ---- cross-rank-meaningful field ----
    #
    # The position -> name map every other per-operand field is indexed against,
    # and the one field the reducer compares before anything positional (see
    # :func:`_cross_check_operand_names`).

    operand_names: tuple[str, ...]

    # Op-declared per-operand constraints (identical on every rank; read only by
    # the leaf checks). Stored as flat per-operand sequences -- like ``shapes`` /
    # ``dtypes`` -- rather than bundled in an ``OperandInput``, for consistency
    # with the rest of the spec. ``ndim_allowed`` lists the local ndims each
    # operand accepts; ``promotable`` marks the 1-D-promotable RHS. The op
    # declares these on each ``OperandInput`` it passes to
    # :func:`collective_problem_spec`; they are flattened into these lists at build
    # time (see :meth:`from_data`).
    ndim_allowed: list[tuple[int, ...]]
    promotable: list[bool]

    # local shapes per operand as supplied by the caller
    shapes: list[list[int]]

    # dtype name per operand as supplied by the caller
    dtypes: list[str]

    packages: list[str]
    memory_spaces: list[Literal["cuda", "cpu"]]

    # We type this as ``list[Any]`` because the element type changes
    # mid-life and neither end of the range works as a single static
    # annotation. At construction each element is an arbitrary ``Distribution``
    # (which the reducer replaces with its 2-D analog when a 1-D promotable
    # operand is promoted); the op's resolve step then reassigns the elements in
    # place to ``BlockCyclic``, after which downstream code
    # reads ``BlockCyclic``-only attributes off the elements. ``Distribution`` is
    # too loose for those read sites, ``BlockCyclic`` is too tight for the
    # construction site, and mypy can't track the in-place narrowing, so we use
    # ``Any`` to avoid scattering ``cast(BlockCyclic, ...)`` at every
    # post-conversion read. The elements are always the spec's own copies of what the
    # caller passed (see ``collective_problem_spec``), so rewriting them is safe.
    distributions: list[Any]

    # The op's cross-rank-meaningful options subset (a ``ReducibleOptions``
    # subclass built from the op's own options).
    # ``None`` skips the options cross-check -- e.g. the per-call companion path,
    # whose blocking / handle were already fixed (and checked) at construction.
    options: ReducibleOptions | None

    nranks: int

    # is_leaf=True means this spec hasn't yet been merged with another.
    is_leaf: bool = True

    # ---- leaf-only fields only meaningful while is_leaf=True; the
    # reducer does not preserve any cross-rank meaning for them ----

    # column-major flags per operand
    is_F: list[bool] = field(default_factory=list)

    # int device id per operand (or "cpu")
    device_ids: list[int | str] = field(default_factory=list)

    # distributed runtime's device on this rank
    runtime_device_id: int = -1

    rank: int = -1

    @classmethod
    def from_data(
        cls,
        *,
        operand_inputs: Sequence[OperandInput],
        wrapped_operands: tuple[TensorHolder, ...],
        distributions: Sequence,
        options: ReducibleOptions | None,
        runtime_device_id: int,
        nranks: int,
        rank: int,
    ) -> ReducibleProblemSpec:
        """
        Assemble this rank's reducible leaf spec from its declared operands.
        """
        operand_names = tuple(o.name for o in operand_inputs)

        # the count check below can raise safely, without risk of deadlock, even though
        # the mismatch is detected only on this rank: this function issues no collective,
        # and its caller collective_problem_spec catches the exception and passes it to
        # allreduce_object as this rank's contribution. _op_spec_reducer keeps an exception
        # as the reduced value, so the collective returns it on every rank and
        # collective_problem_spec raises it on all of them.
        operand_distributions = list(distributions)
        if len(operand_distributions) != len(operand_names):
            raise ValueError(
                f"Expected {len(operand_names)} distributions (for {', '.join(map(repr, operand_names))}) on rank "
                f"{rank}; got {len(operand_distributions)}."
            )

        return cls(
            operand_names=operand_names,
            ndim_allowed=[o.ndim_allowed for o in operand_inputs],
            promotable=[o.promotable for o in operand_inputs],
            shapes=[list(w.shape) for w in wrapped_operands],
            dtypes=[w.dtype for w in wrapped_operands],
            packages=[w.name for w in wrapped_operands],
            memory_spaces=[w.device for w in wrapped_operands],
            distributions=operand_distributions,
            is_F=[_is_col_major(w) for w in wrapped_operands],
            device_ids=[w.device_id for w in wrapped_operands],
            options=options,
            runtime_device_id=runtime_device_id,
            nranks=nranks,
            rank=rank,
        )


# ----------------------------------------------------------------------
# Leaf checks (per-rank preconditions; run once per leaf inside the reducer).
# ----------------------------------------------------------------------


def _leaf_check_operands_ndim(p: ReducibleProblemSpec) -> None:
    """
    Validate operand dimensionality against each operand's ``ndim_allowed``
    (e.g. 'a' is 2-D; 'b' is 1-D (single RHS) or 2-D (one or more RHS)). Per-axis
    extents are not checked here -- concrete extent constraints (e.g.
    ``a.cols == b.rows``) need the post-allreduce global shape and are validated
    in each op's resolve step.
    """
    assert p.is_leaf, "p.is_leaf must be True"

    for i, name in enumerate(p.operand_names):
        ndim = len(p.shapes[i])
        allowed = p.ndim_allowed[i]
        if ndim not in allowed:
            allowed_str = " or ".join(f"{d}-D" for d in allowed)
            raise ValueError(f"Operand '{name}' on rank {p.rank} must be {allowed_str} (got {ndim}-D).")


def _leaf_check_operands_layout(p: ReducibleProblemSpec) -> None:
    """Per-rank column-major (Fortran) layout check.

    Runs inside the reducer so a non-F layout on *any* rank is raised collectively
    on *every* rank (init-time validation must raise symmetrically to keep the
    downstream collectives deadlock-free). Dtype-combination support is *not*
    checked here -- each op gates its own dtype matrix in ``_resolve_spec`` (safe
    because dtypes are cross-rank-identical post-reduction), keeping that matrix
    with the op rather than on the spec.
    """
    assert p.is_leaf, "p.is_leaf must be True"

    for i, name in enumerate(p.operand_names):
        if not p.is_F[i]:
            raise ValueError(
                f"Operand '{name}' on rank {p.rank} must be column-major (unit row stride; leading dimension >= local rows)."
            )


def _leaf_check_operands_placement(p: ReducibleProblemSpec) -> None:
    """
    Validate package/memory/device consistency and that the
    operands sit on the same device as the distributed runtime on this rank.
    """
    assert p.is_leaf, "p.is_leaf must be True"

    # Already one entry per operand, in operand order -- read the fields directly.
    packages = p.packages
    memory_spaces = p.memory_spaces
    device_ids = p.device_ids

    if len(set(packages)) != 1:
        raise ValueError(f"All operands on process {p.rank} must belong to the same package; got {packages}.")
    if len(set(memory_spaces)) != 1:
        raise ValueError(f"The operands on process {p.rank} are not in the same memory space: got {memory_spaces}.")
    if len(set(device_ids)) != 1:
        raise ValueError(f"All operands on process {p.rank} must be on the same device id; got {device_ids}.")

    if memory_spaces[0] != "cpu" and device_ids[0] != p.runtime_device_id:
        raise RuntimeError(
            f"The operands are not on the same device as the one assigned to the distributed runtime on process "
            f"{p.rank}: operand device ID is {device_ids[0]} and the runtime device ID is {p.runtime_device_id}"
        )


# ----------------------------------------------------------------------
# Distribution contract
# ----------------------------------------------------------------------
#
# An op supplies one distribution per operand, in declared operand order
# (LU: ``(a, b)``). cuSOLVERMp wants a 2-D block-cyclic layout
# (https://docs.nvidia.com/cuda/cusolvermp/getting_started/index.html#introduction),
# so whichever user-facing type the caller picked -- ``Slab`` or ``BlockCyclic``
# -- is converted to ``BlockCyclic`` and the converted objects
# are used for cuSOLVERMp. "Convert" transforms the distribution *object's type*
# (there is no reshaping of the operand).
#
# Once a distribution is 2-D, ``_check_block_cyclic_requirements`` enforces the
# cuSOLVERMp-specific requirements: ``first_process == (0, 0)`` (RSRC_A / CSRC_A
# must be 0, see
# https://docs.nvidia.com/cuda/cusolvermp/usage/functions.html#cusolvermpcreatematrixdesc)
# and a ``COL_MAJOR`` / ``ROW_MAJOR`` process-grid layout.
#
# Whether an operand may be passed 1-D is the ``promotable`` trait each op
# declares on its ``OperandInput``: a *promotable* operand (e.g. LU's single-RHS 'b')
# may be passed 1-D and is promoted to a 2-D ``(rows, 1)`` layout post-cross-rank;
# a *non-promotable* operand (e.g. LU's 'a') is always 2-D.
# That trait is why the two are checked at different stages (see the
# staging note below).
#
# Legend:
#   shape ndim -- ndim of the local operand array the caller passed.
#   dist ndim  -- ndim declared by the distribution (``None`` for a ``Slab``
#                 with no explicit ``ndim``, which then adopts the operand's ndim).
#   promote    -- re-express the distribution as its 2-D analog and reshape the
#                 local operand to ``(rows, 1)``.
#   widen      -- re-express the distribution as its 2-D analog, leaving the local
#                 operand as it is.
#
#   Operand (trait)      shape ndim   dist ndim   distribution handling
#   ---------------      ----------   ---------   --------------------------------
#   a  (non-promotable)  2            2           none
#   a  (non-promotable)  2            1           widen (to its 2-D analog)
#   b  (promotable)      2            2           none
#   b  (promotable)      1            1           promote
#   b  (promotable)      1            2           reject in _leaf_check_distribution_ndim
#   b  (promotable)      2            1           widen (to (nprow, 1))
#
# The table lists explicitly-dimensioned distributions. A ``Slab`` with no explicit
# ``ndim`` has ``dist ndim = None``: it adopts the operand's shape ndim, so it
# behaves like the row whose ``dist ndim`` equals ``shape ndim``, except that it needs
# no promotion of its own -- only the operand reshape.
#
# A distribution with ``ndim`` outside the supported set ``{1, 2}`` -- e.g. a
# ``BlockCyclic`` over a 3-D ``ProcessGrid`` -- is rejected by the supported-ndim
# guard in ``_leaf_check_distribution_ndim``.
#
# The pipeline is split across the leaf / cross-rank stages because a promotable
# operand's 1-D -> 2-D promotion can only run *after* ``_cross_check_operands_ndim``
# confirms every rank agrees on that operand's ndim (otherwise a 1-D operand on one
# rank and a 2-D one on another would be silently equalized to the same 2-D shape):
#
#   1. _leaf_check_distribution_ndim                 (per-rank, pre-cross-rank;
#                                                    inspects only)
#   2. cross-rank checks                             (incl. _cross_check_operands_ndim;
#                                                    inspects only)
#   3. _leaf_promote_1d_operands_and_widen_1d_distributions
#                                                    (promotes a 1-D promotable operand
#                                                    to 2-D, and widens every 1-D
#                                                    distribution to its 2-D analog)
#   4. global-shape reduction                        (the distributions' own hooks)
#
# Converting to ``BlockCyclic`` and checking its cuSOLVERMp requirements happen later
# still, in the op's resolve step: a conversion may need the global shape, which only
# exists once the reduction has run. Step 3 is not such a conversion -- it preserves the
# distribution's type and consults nothing global -- and it has to precede the reduction,
# since ``BlockCyclic`` reduces 2-D distributions only.


def _check_block_cyclic_requirements(operand_name: str, dist: BlockCyclic, rank: int) -> None:
    # cusolverMpCreateDeviceGrid only accepts a COL_MAJOR or ROW_MAJOR mapping enum,
    # see https://docs.nvidia.com/cuda/cusolvermp/usage/types.html#cusolvermpgridmapping-t
    if dist.process_grid.layout not in (ProcessGrid.Layout.COL_MAJOR, ProcessGrid.Layout.ROW_MAJOR):
        raise ValueError(
            f"A COL_MAJOR or ROW_MAJOR process grid is required for '{operand_name}' (got layout {dist.process_grid.layout})."
        )

    if dist.replication_factor > 1:
        raise ValueError(
            f"Operand distribution with replication_factor > 1 is not supported "
            f"for '{operand_name}' (got replication factor {dist.replication_factor})"
        )

    # cusolverMpCreateMatrixDesc itself requires the descriptor's
    # first-process pair (RSRC_A / CSRC_A) to be (0, 0) -- the docs
    # state "Only the value of 0 is currently supported" for both:
    # https://docs.nvidia.com/cuda/cusolvermp/usage/functions.html#cusolvermpcreatematrixdesc
    if dist.first_process != (0, 0):
        raise ValueError(
            f"first_process for '{operand_name}' on rank {rank} must be (0, 0); got {dist.first_process}. "
            f"This most likely means you set a non-origin first_process when building the "
            f"distribution (the first_process= argument of BlockCyclic). "
            f"Note a 1-D distribution is promoted to 2-D, so a 1-D first_process like (1,) "
            f"shows up here as (1, 0). Check the first_process you passed."
        )

    assert dist.ndim == 2, f"distribution for '{operand_name}' on rank {rank} should be 2-D; got ndim={dist.ndim}"


def _leaf_check_distribution_ndim(p: ReducibleProblemSpec) -> None:
    """Reject a distribution whose dimensionality can't describe its operand."""
    assert p.is_leaf, "p.is_leaf must be True"

    for i, name in enumerate(p.operand_names):
        d = p.distributions[i]
        if d.ndim is None:
            # A Slab has no ndim of its own to check, but it still implicitly defines an
            # axis the operand may not have: Slab.Y partitions axis 1 and a 1-D operand
            # has none. We want that to raise here: the promotion later in
            # the pipeline appends the axis Slab.Y partitions, and the mismatch is gone.
            # Asking the Slab to adopt the operand's ndim raises in exactly that case;
            # only the raise matters, so the copy it returns is discarded.
            d.to(type(d), ndim=len(p.shapes[i]))
        else:
            # The distribution declares an ndim of its own, so check it directly.
            if d.ndim not in (1, 2):
                raise ValueError(
                    f"Distribution for '{name}' on rank {p.rank} is {d.ndim}-D. A 1-D or 2-D distribution is required."
                )

            # Only a promotable operand reaches the 1-D case; _leaf_check_operands_ndim
            # already rejected every other operand that isn't 2-D. A 2-D grid is refused
            # for it because it could split the operand's single column across
            # process-columns. The mirror case, a 2-D operand with a 1-D dist, is fine:
            # that dist is a row-only partition.
            if len(p.shapes[i]) == 1 and d.ndim == 2:
                raise ValueError(
                    f"Distribution for '{name}' on rank {p.rank} is 2-D, but '{name}' is 1-D. Either pass '{name}' "
                    f"as a 2-D (rows, 1) array (and keep the 2-D distribution), or use a 1-D distribution."
                )


# ----------------------------------------------------------------------
# Cross-rank checks (pairwise; each side may be a leaf or an already-merged spec).
# ----------------------------------------------------------------------


def _cross_check_operand_names(p1: ReducibleProblemSpec, p2: ReducibleProblemSpec) -> None:
    """Raise unless both sides describe the same operands in the same order.

    Must run before every other cross-check, because they all pair the two sides
    up *by position*: a divergent operand set would have them silently compare
    unrelated operands, or index past the end of the shorter side.
    """
    if p1.operand_names != p2.operand_names:
        raise ValueError(
            f"The operands are inconsistent across processes: {list(p1.operand_names)} != "
            f"{list(p2.operand_names)}. Every process must set up the same operation, "
            f"declaring the same operands in the same order."
        )


def _cross_check_operands_ndim(p1: ReducibleProblemSpec, p2: ReducibleProblemSpec) -> None:
    """
    Raise if any operand's number of dimensions disagrees across ranks.
    Must run before :func:`_leaf_promote_1d_operands_and_widen_1d_distributions` so a
    1-D promotable operand on one rank and a 2-D one on another surfaces as an
    explicit ndim mismatch instead of being silently normalized to the same
    2-D shape.
    """
    for i, name in enumerate(p1.operand_names):
        if len(p1.shapes[i]) != len(p2.shapes[i]):
            raise ValueError(
                f"The number of dimensions of operand '{name}' is inconsistent across processes: "
                f"{len(p1.shapes[i])} != {len(p2.shapes[i])}"
            )


def _cross_check_operands_dtypes(p1: ReducibleProblemSpec, p2: ReducibleProblemSpec) -> None:
    for i, name in enumerate(p1.operand_names):
        if p1.dtypes[i] != p2.dtypes[i]:
            raise ValueError(f"Operand '{name}' dtype does not match across processes: {p1.dtypes[i]} != {p2.dtypes[i]}")


def _cross_check_operands_placement(p1: ReducibleProblemSpec, p2: ReducibleProblemSpec) -> None:
    # :func:`_leaf_check_operands_placement` already proved that every operand on a
    # rank shares one package and one memory space, so the first operand speaks for
    # all of them and one comparison per property is enough.
    if p1.packages[0] != p2.packages[0]:
        raise ValueError(f"Operands do not belong to the same package on all processes: {p1.packages[0]} != {p2.packages[0]}")
    if p1.memory_spaces[0] != p2.memory_spaces[0]:
        raise ValueError(
            f'Operands are not in the same memory space ("cpu", "cuda") on all processes: '
            f"{p1.memory_spaces[0]} != {p2.memory_spaces[0]}"
        )


def _cross_check_options(p1: ReducibleProblemSpec, p2: ReducibleProblemSpec) -> None:
    """
    Field-by-field cross-rank check of the op's reducible options.
    Generic: the fields are whatever the op's ``ReducibleOptions`` subclass
    declares, so no option semantics are hard-coded here.
    """
    if p1.options is None or p2.options is None:
        return
    p1.options.raise_if_mismatch(p2.options)


def _cross_check_distributions(p1: ReducibleProblemSpec, p2: ReducibleProblemSpec) -> None:
    for i, name in enumerate(p1.operand_names):
        d1, d2 = p1.distributions[i], p2.distributions[i]
        if d1 != d2:
            raise ValueError(f"Distribution for '{name}' doesn't match across processes: {d1} != {d2}")


# ----------------------------------------------------------------------
# Post-cross-rank operand promotion and distribution widening.
# ----------------------------------------------------------------------


def _leaf_promote_1d_operands_and_widen_1d_distributions(p: ReducibleProblemSpec) -> None:
    """
    Read a 1-D promotable operand as its 2-D ``(rows, 1)`` equivalent, and a
    distribution that declares a 1-D ``ndim`` as its 2-D analog. A distribution with no
    explicit ``ndim`` (``Slab``) is left alone: it adopts the operand's ndim in the
    global-shape reduction prologue.

    Users may pass such an operand as a 1-D array of length ``rows``, e.g. LU's 'b'
    with a single right-hand side, as shorthand for its 2-D form. Rewriting it here
    means the global-shape reduction and the op's resolve step both see a (rows, 1)
    operand.

    Why post-cross-rank: this must wait for :func:`_cross_check_operands_ndim` to
    confirm every rank agrees the operand is 1-D, otherwise a 1-D operand on one rank
    and a 2-D one on another would be silently normalized to the same 2-D shape. That
    is also why it can't join the leaf checks, which only inspect what the user passed.
    """
    assert p.is_leaf, "p.is_leaf must be True"

    # A bound distribution is widened like any other: ``to`` rebinds it, and the op's
    # resolve step reports the mismatch against the reduced global shape,
    # providinng a more helpful error than anything this early could give.
    for i in range(len(p.operand_names)):
        shape = p.shapes[i]
        dist = p.distributions[i]

        # The 1-D shorthand: a single-RHS 'b' passed as a length-rows vector instead of
        # (rows, 1), with a 1-D dist (or a Slab, which carries no ndim of its own).
        if p.promotable[i] and len(shape) == 1:
            assert dist.ndim in (None, 1), "1-D operand paired with a 2-D dist should have been rejected"
            if dist.ndim is not None:
                # Widening: naming the source type leaves the type unchanged,
                # and appending a size-1 axis restates the same ownership
                # rather than changing it.
                p.distributions[i] = dist.to(type(dist), ndim=2)
            # The appended axis has size 1, so it isn't partitioned: every rank owns
            # its full extent, which makes the local operand (rows, 1).
            p.shapes[i] = [shape[0], 1]

        # A matrix described by a 1-D grid, e.g. a 2-D 'a' with BlockCyclic over
        # ProcessGrid(shape=(nranks,)): a row-only partition, which
        # _leaf_check_distribution_ndim deliberately admits.
        elif len(shape) == 2 and dist.ndim == 1:
            # The operand is already 2-D and stays untouched, but the distribution still
            # has to be widened, because the global-shape reduction that follows handles
            # a 2-D BlockCyclic only.
            p.distributions[i] = dist.to(type(dist), ndim=2)


def _op_spec_reducer(p1, p2) -> ReducibleProblemSpec | Exception:
    """
    Pairwise reduction op for ``allreduce_object`` over the problem spec.

    Running inside this reducer means every check above happens during the
    ``allreduce_object`` collective: a failure on any rank becomes an
    ``Exception``, so every rank raises the same error.
    """
    # IMPORTANT: the order below matters since some checks depend on others
    # do not change it before understanding the dependencies.

    # NOTE: This is a reduction function used as part of ProcessGroup.allreduce_object()
    # and *must NOT* raise exceptions. The mpi4py `allreduce` implementation doesn't
    # propagate exceptions to all processes and can deadlock. Instead, exceptions are
    # propagated explicitly inside this function by *returning* them, and the
    # `allreduce_object` caller on each process must check if the result is an
    # Exception and then raise it.

    try:
        # Early exit on an ``Exception`` from an earlier merge or local build.
        if isinstance(p1, Exception):
            return p1
        if isinstance(p2, Exception):
            return p2

        # Establish that both sides agree on the operand set and its order before
        # anything reads the two specs' per-operand sequences against each other:
        # every cross-check below pairs them up by position.
        _cross_check_operand_names(p1, p2)

        for p in (p1, p2):
            if p.is_leaf:
                _leaf_check_operands_ndim(p)
                _leaf_check_operands_layout(p)
                _leaf_check_operands_placement(p)
                _leaf_check_distribution_ndim(p)

        _cross_check_operands_ndim(p1, p2)
        _cross_check_operands_dtypes(p1, p2)
        _cross_check_operands_placement(p1, p2)
        _cross_check_options(p1, p2)
        _cross_check_distributions(p1, p2)

        for p in (p1, p2):
            if p.is_leaf:
                _leaf_promote_1d_operands_and_widen_1d_distributions(p)

                # Must follow the promotion above: the prologue rejects a non-2-D
                # BlockCyclic, and it reads the local shape that promotion rewrote.
                for d, shape in zip(p.distributions, p.shapes, strict=True):
                    d._global_shape_reduction_prologue(p.rank, shape)

        # The accumulator lives on the distributions, so ``shapes`` still holds local
        # values afterwards; ``collective_problem_spec`` reads the epilogue once the
        # collective returns.
        for d1, d2 in zip(p1.distributions, p2.distributions, strict=True):
            d1._global_shape_reduction(d2)

    except Exception as e:
        return e

    p1.is_leaf = False
    return p1


def collective_problem_spec(
    *,
    operand_inputs: Sequence[OperandInput],
    distributions: Sequence,
    options: ReducibleOptions | None,
    runtime: _RuntimeContext,
) -> tuple[ReducibleProblemSpec, tuple[TensorHolder, ...]]:
    """Build the per-rank spec from this rank's local data plus the arguments the op
    handed it, then reduce it across ranks within the process group.

    Collective so the ranks can be cross-checked (dtypes, placements, distributions and
    options must agree) and so the reduction can accumulate their per-rank shapes into the
    global shape. Nothing here raises on purpose -- a raise on one rank would strand
    the others in the allreduce -- so a failure travels through the reduction
    as an ``Exception``, re-raised on every rank.

    Generic across ops: nothing in the arguments names the calling op.
    The end result is a merged spec identical on every rank, which is what lets
    an op defer its own semantic validation (legal global shapes, supported dtypes,
    block sizes) to ``_resolve_spec``, where a check raises symmetrically with
    no collective-safety wrapping needed.
    """
    local_spec: ReducibleProblemSpec | Exception
    wrapped_operands: tuple[TensorHolder, ...] = ()
    try:
        # ``operand_inputs`` is an ordered tuple, so it defines the operand set/order;
        # wrap each one here (wrapping must run inside the collective try) into a
        # tuple in that same order, and hand both to ``from_data``.
        wrapped_operands = tuple(tensor_wrapper.wrap_operand(o.raw_user_tensor) for o in operand_inputs)
        # PyTorch lazy conjugation can't be honored (a raise here travels through the
        # reduction, so all ranks fail together).
        for o, wrapped in zip(operand_inputs, wrapped_operands, strict=True):
            check_no_lazy_conjugation(wrapped, name=f"operand '{o.name}'")
        local_spec = ReducibleProblemSpec.from_data(
            operand_inputs=operand_inputs,
            wrapped_operands=wrapped_operands,
            # Make a copy of the distributions, because the reduction mutates
            # them (accumulating the global shape, promoting to 2-D) and
            # we must not mutate what the user handed us.
            distributions=[d.copy() for d in distributions],
            options=options,
            runtime_device_id=runtime.device_id,
            nranks=runtime.nranks,
            rank=runtime.rank,
        )
    except Exception as e:
        local_spec = e

    if runtime.nranks > 1:
        merged_or_exception = runtime.process_group.allreduce_object(local_spec, op=_op_spec_reducer)
    else:
        # nranks==1: run the leaf-only checks once and unwrap uniformly.
        merged_or_exception = _op_spec_reducer(local_spec, local_spec)

    if isinstance(merged_or_exception, Exception):
        raise merged_or_exception

    # The reduction accumulates each operand's global shape on its distribution, so
    # read it back here: callers get a spec whose ``shapes`` are global, and no op has
    # to know that the accumulator lived somewhere else for the duration.
    for i, d in enumerate(merged_or_exception.distributions):
        merged_or_exception.shapes[i] = list(d._global_shape_reduction_epilogue())

    return merged_or_exception, wrapped_operands
