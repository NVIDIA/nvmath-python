# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["CollectiveTensorLayout"]

from nvmath._internal._strides_helpers import compute_axis_order


def _linear_extension(constraints, ndim):
    """Deterministic topological ordering of all ``ndim`` axes subject to
    ``constraints`` (a set of ``(faster, slower)`` axis pairs): Kahn's
    algorithm, always picking the smallest available axis index
    (Fortran-preferred when nothing else is known).

    Raises ValueError if the constraints contain a cycle, i.e. the per-rank
    stride orders are mutually contradictory.
    """
    preds = [set() for _ in range(ndim)]
    succs = [set() for _ in range(ndim)]
    for faster, slower in constraints:
        if faster == slower:
            raise ValueError(f"axis order contradiction: axis {faster} ordered before itself")
        preds[slower].add(faster)
        succs[faster].add(slower)
    ready = [i for i in range(ndim) if not preds[i]]
    order = []
    while ready:
        ready.sort()
        axis = ready.pop(0)
        order.append(axis)
        for slower in succs[axis]:
            preds[slower].discard(axis)
            if not preds[slower]:
                ready.append(slower)
    if len(order) != ndim:
        raise ValueError(
            "stride-based axis order doesn't match across processes: "
            f"contradictory stride-order constraints {sorted(constraints)}"
        )
    return tuple(order)


class CollectiveTensorLayout:
    """Per-rank layout info, reduced across ranks into a global axis order
    (and, when all non-empty ranks agree, the common strides).

    All-ranks reduction of the fields:
      - is_f_contiguous:    AND reduction
      - strides:            the common tuple if every non-empty rank has the
                            same strides, else None. Non-empty ranks are ranks
                            with number of elements > 0
      - _axis_constraints:  union of per-rank "faster-before-slower" pairs;
                            post_reduction() turns this into axis_order

    axis_order convention: FASTEST axis first (ascending stride). This is the
    REVERSE of StridedLayout's stride_order / dense() tuple convention, where
    the LAST element is the stride-1 axis -- reverse it before passing it to
    StridedLayout.dense().
    """

    def __init__(self, shape, strides):
        from nvmath.internal._layout import StridedLayout

        if len(shape) != len(strides):
            raise ValueError(f"shape and strides must have the same length: {shape} vs {strides}")
        self.ndim = len(shape)
        self.strides = tuple(strides)

        # A rank with a zero extent owns no data. Its strides are a degenerate
        # placeholder (e.g. NumPy returns all zero strides) and carry
        # no layout information: such a rank is the identity for every
        # reduced field.
        self.is_empty = any(x == 0 for x in shape)

        # cuTENSORMp requirement for the elementStride passed to the tensor
        # descriptor:
        # - elementStride=null means compact Fortran layout
        # - elementStride!=null requires each stride to be > 0 and the same across
        #   *all* ranks (including empty ranks)
        if not self.is_empty and not all(x > 0 for x in self.strides):
            raise ValueError(f"Operand strides must be strictly positive (> 0): {self.strides}")

        # is_contiguous_f is True for empty ranks (StridedLayout short-circuits
        # on volume == 0), so this can be reduced with AND across all ranks always.
        self.is_f_contiguous = StridedLayout(shape, self.strides, 1).is_contiguous_f

        if self.is_empty:
            self._axis_constraints = frozenset()
        else:
            # Only extents > 1 carry ordering information (extent 1: the
            # stride is unused).
            valid_axes = [i for i, x in enumerate(shape) if x > 1]
            valid_strides = tuple(self.strides[i] for i in valid_axes)
            axis_order = tuple(valid_axes[i] for i in compute_axis_order(valid_strides))  # fastest first
            # Consecutive pairs of the local total order generate the same
            # transitive closure as all pairs.
            self._axis_constraints = frozenset(zip(axis_order, axis_order[1:], strict=False))

    def reduce(self, other: "CollectiveTensorLayout") -> "CollectiveTensorLayout":
        self.is_f_contiguous &= other.is_f_contiguous

        if self.ndim != other.ndim:
            raise ValueError(f"CollectiveTensorLayout ndim mismatch across processes: {self.ndim} != {other.ndim}")

        # An empty rank owns no data: its placeholder strides must not
        # participate in the agreement check.
        if self.is_empty:
            self.strides = other.strides  # adopt the non-empty side
        elif not other.is_empty and self.strides != other.strides:
            self.strides = None
        self.is_empty &= other.is_empty

        # Only the constraint union happens during the reduction; the order is
        # never consulted by the merge, so it is materialized once, by
        # post_reduction(), after the full allreduce has completed.
        self._axis_constraints |= other._axis_constraints
        return self

    def post_reduction(self):
        """Finalize the global axis order.

        CONTRACT: must be called unconditionally and symmetrically on every
        rank, immediately after the cross-rank allreduce, before the reduced
        spec is used or any further collective is issued. All ranks operate
        on the identical reduced object, so this either produces the same
        axis_order on every rank, or raises the same ValueError on every
        rank (contradictory stride orders) -- no rank desyncs. Idempotent.

        After this call:
          - axis_order: the deterministic (smallest-axis-first, i.e.
            Fortran-preferred) linear extension of the union of all ranks'
            faster-before-slower constraints, over all ndim axes. It extends
            every rank's local order. Axes that are unconstrained (unit on
            every rank, or no rank has a pair of them non-unit) are placed
            by the tie-break; that choice is memory-irrelevant or a
            Fortran-preferred convention, respectively.
          - strides: the common strides tuple if every non-empty rank had the
            same strides, else None.
          - is_f_contiguous: True iff every rank is dense Fortran.

        If the contract is violated (skipped, or called on only some ranks),
        axis_order remains the local order of whichever rank's object
        survived the merge chain, and order contradictions go undetected.
        """
        if self.is_empty:
            raise ValueError("This global tensor has no elements")
        self.axis_order = _linear_extension(self._axis_constraints, self.ndim)
