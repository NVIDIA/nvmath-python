# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations  # allows typehint of class methods to return the self class

import copy
import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import IntEnum
from typing import cast

import numpy as np

import nvmath.distributed as dist
from nvmath.bindings import cufftMp  # type: ignore

__all__ = [
    "ProcessGrid",
    "Distribution",
    "FullyReplicated",
    "Slab",
    "Box",
    "BlockCyclic",
    "BlockNonCyclic",
    "BindDistributionError",
    "ConvertDistributionError",
]


class ProcessGrid:
    """
    N-dimensional grid of processes used by the
    :class:`BlockCyclic <nvmath.distributed.distribution.BlockCyclic>` distribution.

    Example 2D process grid of 4 processes, with processes arranged in column-major order:
    ``ProcessGrid(shape=(2, 2), layout=ProcessGrid.Layout.COL_MAJOR)``::

        ---------
        | 0 | 2 |
        ---------
        | 1 | 3 |
        ---------

    Args:
        shape: Shape of the process grid (ignoring replication).
            The following must be true: ``prod(shape) * replication_factor == nranks``.

            ``shape`` is required when ``process_array=None``, otherwise it can
            be omitted (shape taken from ``process_array``).

        layout: Layout of the process grid (column-major or row-major). This is
            optional for grid that partitions on a single dimension or for full
            replication, and must be ``None`` when a custom grid is provided.

        replication_factor: The number of processes that hold the same shard (partition)
            of the global tensor; ``1`` means no replication. The grid can be viewed as an
            *extended grid* of shape ``(replication_factor,) + shape``, where the leading
            axis is the replica index and the remaining axes give the grid coordinate that
            determines the shard.

            - With ``process_array=None``, replication is the outermost (slowest-varying)
              dimension of the grid, whatever the ``layout``: process ``rank`` belongs to
              replica ``rank // prod(shape)``, so processes ``r * prod(shape) + k`` over all
              replicas ``r`` hold the same shard.
            - With ``process_array`` when ``replication_factor > 1``, the leading index of
              the array is the replica, i.e. ``process_array[r, i1, ..., in]`` is the
              process at grid coordinate ``(i1, ..., in)`` in replica ``r``.

            See :ref:`distribution-process-grid-replication` for the full mapping, with
            examples.

            .. versionadded:: 1.1

        process_array: Optional ndarray specifying custom arrangement of processes.
            If replication factor > 1, its shape must be ``(replication_factor,) + shape``,
            otherwise it is the grid shape without replication.

            .. versionchanged:: 1.1
                Custom grid layouts now determine how processes map to grid
                coordinates. Also, ``replication_factor > 1`` is supported,
                in which case the first dimension of the array must be the
                replication factor.
    """

    class Layout(IntEnum):
        """Process grid layout (how processes are laid out on the grid)."""

        COL_MAJOR = 0
        ROW_MAJOR = 1

    _layout: Layout | None

    def __init__(
        self,
        *,
        shape: Sequence[int] | None = None,
        layout: ProcessGrid.Layout | None = None,
        replication_factor: int = 1,
        process_array: np.ndarray | None = None,
    ):
        self._nranks = _get_process_group().nranks

        if not isinstance(replication_factor, int) or replication_factor < 1:
            raise ValueError(f"replication_factor must be integer >= 1, got {replication_factor}.")
        self._replication_factor = replication_factor

        if process_array is None:
            if shape is None:
                raise ValueError("shape must be provided when process_array=None")
            self._shape = tuple(shape)
            if layout is None:
                if self._is_1d_distribution() or self._is_fully_replicated():
                    layout = ProcessGrid.Layout.ROW_MAJOR  # layout doesn't matter in this case.
                else:
                    raise ValueError("layout must be provided when process_array=None and partitioning on multiple dimensions")
            if not isinstance(layout, ProcessGrid.Layout):
                raise TypeError(f"layout must be of type ProcessGrid.Layout, got {layout}")
            self._layout = layout
            self._process_array = None
            self._extended_shape = (self._replication_factor,) + self._shape
        else:
            if not isinstance(process_array, np.ndarray):
                raise TypeError("process_array is not a numpy ndarray")
            if not np.issubdtype(process_array.dtype, np.integer):
                raise TypeError("process_array must have integer dtype")
            if replication_factor > 1:
                if process_array.shape[0] != replication_factor:
                    raise ValueError(
                        f"Replication factor must be the first dimension of the custom process grid "
                        f"when passing process_array and replication_factor > 1, but got "
                        f"process_array.shape={process_array.shape} and replication_factor={replication_factor}."
                    )
                self._shape = tuple(process_array.shape[1:])
                self._extended_shape = tuple(process_array.shape)
            else:
                self._shape = tuple(process_array.shape)
                self._extended_shape = (1,) + self._shape
            if shape is not None and self._shape != tuple(shape):
                raise ValueError(
                    f"shape argument {shape} and shape derived from process_array.shape {self._shape} don't match."
                )
            if layout is not None:
                raise ValueError("layout must be None when providing a process array")
            self._layout = None
            self._process_array = process_array

        if math.prod(self._extended_shape) != self._nranks:
            raise ValueError(
                f"Number of grid elements ({math.prod(self._shape)}) times replication "
                f"factor ({replication_factor}) must equal the number of processes "
                f"(is {self._nranks})."
            )

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the process grid (ignoring replication)."""
        return self._shape

    @property
    def replication_factor(self) -> int:
        """The number of processes holding the same shard of the global tensor.

        Replication is always the outermost (slowest-varying) dimension of the grid, so
        process ``rank`` belongs to replica ``rank // prod(shape)``, and, for a custom
        ``process_array``, the leading index of the array is the replica index.

        See :ref:`distribution-process-grid-replication` for the full mapping, with
        examples.

        .. versionadded:: 1.1
        """
        return self._replication_factor

    @property
    def layout(self) -> ProcessGrid.Layout | None:
        """
        Layout of process grid if row-major or column-major, or ``None`` for custom
        process grid.
        """
        return self._layout

    @property
    def process_array(self) -> np.ndarray | None:
        """
        ndarray specifying custom arrangement of processes, if provided at creation time,
        otherwise ``None``.
        """
        return self._process_array

    def __str__(self):
        layout_str = self._layout.name if self._layout is not None else "None"
        return (
            f"{self.__class__.__name__}(shape={self._shape}, layout={layout_str}, "
            f"replication_factor={self._replication_factor}, "
            f"process_array={self._process_array})"
        )

    def __hash__(self):
        # NOTE: The layout isn't considered for the hash, to allow process grids
        # partitioned on a single dimension with the same shape but different layout
        # to have the same dictionary key.
        return hash(self._extended_shape)

    def __eq__(self, other):
        if not isinstance(other, ProcessGrid):
            return False
        if self._process_array is None and other._process_array is None:
            if self._extended_shape == other._extended_shape:
                # The layout doesn't matter if only partitioning on one dimension or if
                # fully replicated, otherwise also check that the layout matches.
                return self._is_1d_distribution() or self._is_fully_replicated() or self._layout == other._layout
            return False
        elif self._process_array is not None and other._process_array is not None:
            return self._extended_shape == other._extended_shape and np.array_equal(self._process_array, other.process_array)
        return False

    def _is_fully_replicated(self) -> bool:
        # Fully replicated if the extended shape is (nranks, 1, ..., 1)
        return math.prod(self._shape) == 1

    def _is_1d_distribution(self) -> bool:
        """True if process grid partitions on a single dimension."""
        return self._nranks // self._replication_factor in self._shape

    def _is_row_wise(self) -> bool:
        """True if 2D process grid partitioned only on rows."""
        return self._shape == (self._nranks // self._replication_factor, 1)

    def _is_col_wise(self) -> bool:
        """True if 2D process grid partitioned only on columns."""
        return self._shape == (1, self._nranks // self._replication_factor)

    def _get_process_index(self, rank) -> tuple[int, ...]:
        """
        Returns index of rank in the extended shape (R, x1, ..., xn) where R is the
        replication factor and (x1, ..., xn) is the ProcessGrid.shape.
        The first element in the returned index is thus the replica ID of the given rank.
        """
        if self._process_array is not None:
            indices = np.argwhere(self._process_array == rank)
            if len(indices) == 0:
                raise ValueError(f"Rank {rank} is not in this process grid.")
            process_index = tuple(int(v) for v in indices[0])
            if self._replication_factor == 1:
                return (0,) + process_index
            return process_index

        if rank < 0:
            raise ValueError(f"rank must be a positive integer, got {rank}.")

        if rank >= self._nranks:
            raise ValueError(f"Rank {rank} is not in this process grid.")

        is_row_major = self._layout == ProcessGrid.Layout.ROW_MAJOR
        if not is_row_major and self._layout != ProcessGrid.Layout.COL_MAJOR:
            raise NotImplementedError(
                "_get_process_index() requires row-major or column-major process layout with process_array=None"
            )

        extended_shape = (
            (self._replication_factor,) + self._shape if is_row_major else self._shape + (self._replication_factor,)
        )
        ndim = len(extended_shape)

        active_rank = rank
        index = [0] * ndim
        seq = range(ndim) if not is_row_major else reversed(range(ndim))
        for i in seq:
            index[i] = active_rank % extended_shape[i]
            active_rank //= extended_shape[i]

        if not is_row_major:
            # move replication_factor to first dimension
            return tuple(index[-1:] + index[:-1])
        return tuple(index)


class BindDistributionError(Exception):
    pass


class ConvertDistributionError(Exception):
    """Errors converting a distribution instance to another distribution type"""

    pass


class Distribution(ABC):
    """Specifies how a tensor is distributed across processes."""

    def __init__(self):
        self._bound = False

    @property
    @abstractmethod
    def ndim(self) -> int | None:
        """The number of dimensions of a distributed tensor for which this distribution
        applies; None if it doesn't apply to any specific number of dimensions."""
        raise NotImplementedError

    @abstractmethod
    def shape(self, rank: int, global_shape: Sequence[int] | None = None) -> tuple[int, ...]:
        """Get the local shape of data on the given rank according to this distribution.

        Args:
            rank: the process rank for which to calculate the local shape.

            global_shape: Global shape of data. Required if the distribution is
                not bound to a global shape, otherwise not required.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def replication_factor(self) -> int:
        """The number of processes holding the same shard of the global tensor, or ``1``
        if the data is not replicated.

        .. versionadded:: 1.1
        """
        raise NotImplementedError

    @abstractmethod
    def to(
        self,
        cls: type[Distribution],
        /,
        *,
        ndim: int | None = None,
        copy: bool = False,
    ) -> Distribution:
        """Convert this distribution object to an equivalent distribution of the given type.

        Args:
            cls: the target distribution type.

            ndim: dimensionality of the target distribution. It must be greater than or
                equal to the source dimensionality; it can never be smaller. When it is
                larger, the distribution is promoted by appending trailing size-1
                dimensions. Providing ``ndim`` is required when the
                source distribution has no associated dimensionality of its own.

            copy: Returns a copy if the source and target type are the same.

        Raises:
            ConvertDistributionError: if the conversion is not possible.
        """
        raise NotImplementedError

    def _to_checks(self, cls: type[Distribution], ndim: int | None) -> None:
        if cls is Distribution or not issubclass(cls, Distribution):
            raise ValueError(f"{cls} is not a valid distribution")
        if ndim is not None and self.ndim is not None and ndim < self.ndim:
            raise ValueError(f"ndim argument ({ndim}) must be >= the distribution's dimensionality ({self.ndim})")

    @abstractmethod
    def _bind(
        self,
        global_shape: Sequence[int],
        *,
        shape: Sequence[int] | None = None,
    ) -> Distribution:
        """Binds this distribution object to a global shape, which determines how a
        distributed tensor with that shape must be partitioned among processes (the local
        shape on each process). You can also provide the local shape on this process to
        check if it fits the distribution (the function will raise an exception if not).
        **The exception may be raised on some ranks but not others (it's up to the caller
        to handle this)**.

        Args:
            global_shape: global shape of the data.

            shape: shape of the data on this process.

        Returns:
            self

        Raises:
            BindDistributionError: if distribution is already bound or local shape doesn't
            fit the distribution.
        """
        raise NotImplementedError

    def _binding_str(self):
        return f"[bound: global_shape={self._data_global_shape}, shape={self._data_shape}]" if self._bound else ""

    def copy(self) -> Distribution:
        """This is a common implementation for those distributions that only require
        a shallow copy."""
        return copy.copy(self)

    def _local_shape_checks(self, rank: int, nranks: int, global_shape: Sequence[int] | None = None):
        if not isinstance(rank, int):
            raise ValueError(f"rank must be an integer, got {rank}")

        if rank < 0 or rank > nranks - 1:
            raise ValueError(f"This is not a valid process rank: got rank={rank} with nranks={nranks}")

        if global_shape is None and not self._bound:
            raise RuntimeError("This distribution is unbound: please specify a global shape")

        if global_shape is not None and self._bound and tuple(global_shape) != self._data_global_shape:  # type: ignore
            raise ValueError(
                "This distribution is already bound to a different global shape: provided "
                f"{global_shape}, bound to {self._data_global_shape}"  # type: ignore
            )

    # ------------------------------------------------------------------------------------
    # Methods to infer global shape of an operand that is distributed according
    # to this distribution. This is intended to be used in a ProcessGroup.allreduce_object()
    # reduction (or equivalent type of reduction) in the following manner:
    # - self refers to the distribution instance that is part of the reduction.
    # - self._global_shape_reduction_prologue() is called at the start of the reduction on
    #   each process (in other words, at the reduction tree leaves).
    # - self._global_shape_reduction() is called at every step of the reduction.
    # - _global_shape_reduction_epilogue() is called after the reduction completes, and
    #   returns the global shape of the operand.
    # IMPORTANT: This only calculates the global shape of *one operand*. If the
    # operation has multiple operands, you must provide a separate distribution
    # instance for each operand (even if the distribution characteristics are the same).

    @abstractmethod
    def _global_shape_reduction_prologue(self, rank: int, local_shape: Sequence[int]) -> None:
        """Initialize the global shape reduction.

        Args:
            rank: rank of this process

            local_shape: local shape of operand on this process.
        """
        raise NotImplementedError

    @abstractmethod
    def _global_shape_reduction(self, other: Distribution) -> None:
        raise NotImplementedError

    @abstractmethod
    def _global_shape_reduction_epilogue(self) -> tuple[int, ...]:
        """Return inferred global shape (to be called after the reduction completes"""
        raise NotImplementedError


class FullyReplicated(Distribution):
    """
    This distribution indicates that the data is not partitioned across processes
    and instead each process holds a copy of the same data.

    .. versionadded:: 1.1
    """

    def __init__(
        self,
    ):
        super().__init__()
        self._ndim = None

    def __eq__(self, other):
        if not isinstance(other, FullyReplicated):
            return False
        if self._ndim is None or other._ndim is None:
            return True
        return self._ndim == other._ndim

    def __hash__(self):
        return hash(self.__class__.__name__)

    def __str__(self):
        return self.__class__.__name__ + self._binding_str()

    @property
    def ndim(self) -> int | None:
        return self._ndim

    def shape(self, rank: int, global_shape: Sequence[int] | None = None) -> tuple[int, ...]:
        self._local_shape_checks(rank, _get_process_group().nranks, global_shape)
        if global_shape is None:
            global_shape = self._data_global_shape
        return tuple(global_shape)

    @property
    def replication_factor(self) -> int:
        """The number of processes in the process group, since every process holds a
        copy of the entire global operand.

        .. versionadded:: 1.1
        """
        return _get_process_group().nranks

    def _bind(self, global_shape, *, shape=None) -> FullyReplicated:
        if self._bound:
            raise BindDistributionError(f"{self} is already bound")

        if self._ndim is not None and len(global_shape) != self._ndim:
            raise ValueError(f"The given shape doesn't have the same dimensionality as this {self} distribution")

        if shape is not None and tuple(shape) != tuple(global_shape):
            raise BindDistributionError(
                f"The local shape ({shape}) and global shape ({global_shape}) "
                f"must be the same when using FullyReplicated distribution."
            )

        self._ndim = len(global_shape)
        self._data_shape = self._data_global_shape = tuple(global_shape)
        self._bound = True
        return self

    def to(self, cls, /, *, ndim=None, copy=False):
        super()._to_checks(cls, ndim)
        nranks = _get_process_group().nranks

        if ndim is None:
            ndim = self._ndim

        if cls is FullyReplicated:
            if ndim is not None and ndim != self._ndim:
                d = FullyReplicated()
                d._ndim = ndim
                if self._bound:
                    d._bind(self._data_global_shape + (1,) * (ndim - self._ndim))
                return d
            elif copy:
                d = cast(FullyReplicated, self.copy())
                d._ndim = ndim
                return d
            return self
        elif cls is Slab:
            raise ConvertDistributionError("FullyReplicated distribution isn't compatible with Slab")
        elif issubclass(cls, BlockCyclic):
            if ndim is None:
                raise ConvertDistributionError(
                    "Can't convert FullyReplicated distribution to BlockCyclic: unknown dimensionality"
                )

            process_grid = ProcessGrid(shape=(1,) * ndim, replication_factor=nranks)

            if not self._bound:
                return BlockCyclic(process_grid, block_sizes=None)
            else:
                data_global_shape = self._data_global_shape + (1,) * (ndim - self._ndim)
                data_shape = self._data_shape + (1,) * (ndim - self._ndim)
                b = BlockCyclic(process_grid, block_sizes=tuple(data_global_shape))
                return b._bind(data_global_shape, shape=data_shape)
        raise NotImplementedError

    def _global_shape_reduction_prologue(self, rank: int, local_shape: Sequence[int]) -> None:
        if self._ndim is not None and self._ndim != len(local_shape):
            raise ValueError(
                f"The dimensionality of {self} doesn't match the dimensionality of the local operand ({len(local_shape)})"
            )
        self._ndim = len(local_shape)
        self._global_shape = tuple(local_shape)

    def _global_shape_reduction(self, other: Distribution) -> None:
        if self is other:
            return

        if self != other:
            raise ValueError(f"The distribution is inconsistent across processes: {self} != {other}")

        if self._global_shape != other._global_shape:  # type: ignore[attr-defined]
            raise ValueError("FullyReplicated requires operand shape to be the same on all processes")

    def _global_shape_reduction_epilogue(self) -> tuple[int, ...]:
        return self._global_shape


def _calculate_local_box(global_shape, partition_dim, rank, nranks):
    """Given a global shape of data that is partitioned across ranks along the
    `partition_dim` dimension according to the Slab distribution, return
    the local box of this rank (as lower and upper coordinates in the global shape).
    """
    lower = [0] * len(global_shape)
    N = nranks
    S = global_shape[partition_dim]

    num_ranks_with_remainder = S % N
    num_preceding_ranks_with_remainder = min(num_ranks_with_remainder, rank)
    num_preceding_ranks_without_remainder = rank - num_preceding_ranks_with_remainder

    lower[partition_dim] = num_preceding_ranks_with_remainder * (S // N + 1) + num_preceding_ranks_without_remainder * (S // N)
    upper = list(global_shape)
    upper[partition_dim] = lower[partition_dim] + (S // N + 1 if rank < num_ranks_with_remainder else S // N)

    return lower, upper


class Slab(Distribution):
    """
    Slab distribution

    Data is partitioned across processes on a single axis, such that:

    - The shape of the slab on the first s_p % P processes is
      (s_0, ..., s_p // P + 1, ..., s_{n-1})
    - The shape of the slab on the remaining processes is (s_0, ..., s_p // P, ..., s_{n-1})
    - Process 0 owns the first slab according to the global index order, process 1 owns
      the second slab and so on.

    where:

    - s_i is the size of dimension i of the global array
    - p is the partition dimension
    - n is the number of dimensions of the array
    - P is the number of processes
    """

    X: Slab
    """Slab distribution on axis 0."""

    Y: Slab
    """Slab distribution on axis 1."""

    Z: Slab
    """Slab distribution on axis 2."""

    def __init__(
        self,
        partition_dim: int,
        ndim: int | None = None,
    ):
        super().__init__()
        if not isinstance(partition_dim, int) or partition_dim < 0:
            raise ValueError(f"partition_dim must be integer >= 0, got {partition_dim}")

        if ndim is not None:
            if not isinstance(ndim, int) or ndim < 1:
                raise ValueError(f"ndim must be integer >= 1, got {ndim}")
            if partition_dim >= ndim:
                raise ValueError("partition_dim must be < ndim")

        self._partition_dim = partition_dim
        self._ndim = ndim

    def __eq__(self, other):
        if not isinstance(other, Slab):
            return False
        if self._partition_dim != other._partition_dim:
            return False
        if self._ndim is None or other._ndim is None:
            return True
        return self._ndim == other._ndim

    def __hash__(self):
        return self._partition_dim

    def __str__(self):
        return f"Slab(partition_dim={self._partition_dim}, ndim={self._ndim})" + self._binding_str()

    @property
    def name(self) -> str:
        match self._partition_dim:
            case 0:
                return "Slab.X"
            case 1:
                return "Slab.Y"
            case 2:
                return "Slab.Z"
            case _:
                return "Slab"

    @property
    def partition_dim(self) -> int:
        """Slab partition dimension"""
        return self._partition_dim

    @property
    def ndim(self) -> int | None:
        return self._ndim

    def shape(self, rank: int, global_shape: Sequence[int] | None = None) -> tuple[int, ...]:
        n = _get_process_group().nranks
        self._local_shape_checks(rank, n, global_shape)
        if global_shape is None:
            global_shape = self._data_global_shape

        S = global_shape[self._partition_dim]
        partition_dim_local_size = S // n + bool(rank < S % n)
        slab_shape = list(global_shape)
        slab_shape[self._partition_dim] = partition_dim_local_size
        return tuple(slab_shape)

    @property
    def replication_factor(self) -> int:
        """Always ``1`` because replication isn't supported for Slab (each slab is held
        by exactly one process).

        .. versionadded:: 1.1
        """
        # TODO: support Slab with replication_factor > 1 (adding it as optional
        # argument to ctor).
        return 1

    @property
    def _cufftmp_value(self):
        if self._partition_dim not in (0, 1):
            raise TypeError(f"Unsupported distribution {self} for cuFFTMp: partition dimension must be X or Y")
        return cufftMp.XtSubFormat.FORMAT_INPLACE if self._partition_dim == 0 else cufftMp.XtSubFormat.FORMAT_INPLACE_SHUFFLED

    def _bind(self, global_shape, *, shape=None) -> Slab:
        if self._bound:
            raise BindDistributionError(f"{self} is already bound")

        if self._ndim is not None and len(global_shape) != self._ndim:
            raise ValueError(f"The given shape doesn't have the same dimensionality as this {self} distribution")

        if self._partition_dim >= len(global_shape):
            raise ValueError("partition_dim must be < ndim")

        rank = _get_process_group().rank
        slab_shape = self.shape(rank, global_shape)

        if shape is not None and tuple(shape) != slab_shape:
            raise BindDistributionError(
                f"The given shapes (global_shape={global_shape}, shape={shape}) don't fit distribution {str(self)}"
            )

        self._ndim = len(global_shape)
        self._data_global_shape = tuple(global_shape)
        self._data_shape = slab_shape
        self._bound = True
        return self

    def to(self, cls, /, *, ndim=None, copy=False):
        super()._to_checks(cls, ndim)
        process_group = _get_process_group()
        rank, nranks = process_group.rank, process_group.nranks

        if ndim is None:
            ndim = self._ndim
        elif self._partition_dim >= ndim:
            raise ValueError(f"ndim ({ndim}) must be greater than the partition dimension ({self._partition_dim})")

        if cls is Slab:
            if ndim is not None and ndim != self._ndim:
                d = Slab(partition_dim=self._partition_dim, ndim=ndim)
                if self._bound:
                    d._bind(self._data_global_shape + (1,) * (ndim - self._ndim))
                return d
            elif copy:
                d = cast(Slab, self.copy())
                d._ndim = ndim
                return d
            return self
        elif issubclass(cls, BlockCyclic):
            if ndim is None:
                raise ConvertDistributionError("Can't convert Slab distribution to BlockCyclic: unknown dimensionality")

            process_grid_shape = tuple(1 if x != self._partition_dim else nranks for x in range(ndim))
            # layout doesn't matter when partitioning on a single axis.
            process_grid = ProcessGrid(shape=process_grid_shape, layout=ProcessGrid.Layout.ROW_MAJOR)
            if not self._bound:
                return BlockCyclic(process_grid, block_sizes=None)
            else:
                data_global_shape = self._data_global_shape + (1,) * (ndim - self._ndim)
                data_shape = self._data_shape + (1,) * (ndim - self._ndim)
                b = BlockCyclic(process_grid, block_sizes=None)
                try:
                    return b._bind(data_global_shape, shape=data_shape)
                except ValueError as e:
                    raise ConvertDistributionError(f"Can't convert this Slab distribution to BlockCyclic: {e}") from e
        elif cls is Box:
            if not self._bound:
                raise ConvertDistributionError("Unbound Slab distribution can't be converted to Box.")

            data_global_shape = self._data_global_shape + (1,) * (ndim - self._ndim)
            lower, upper = _calculate_local_box(data_global_shape, self._partition_dim, rank, nranks)
            return Box(lower, upper)._bind(data_global_shape)
        elif cls is FullyReplicated:
            raise ConvertDistributionError("Slab distribution isn't compatible with FullyReplicated.")
        raise NotImplementedError

    def _global_shape_reduction_prologue(self, rank: int, local_shape: Sequence[int]) -> None:
        if self.ndim is not None and self.ndim != len(local_shape):
            raise ValueError(
                f"The dimensionality of {self} doesn't match the dimensionality of the local operand ({len(local_shape)})"
            )
        self._ndim = len(local_shape)
        self._global_shape = list(local_shape)  # this is the actual reduction variable

    def _global_shape_reduction(self, other: Distribution) -> None:
        if self is other:
            return

        if self != other:  # partition_dim and dimensionality must match
            raise ValueError(f"The distribution is inconsistent across processes: {self} != {other}")

        ndim = self.ndim
        assert ndim is not None, "Internal error"
        if any(self._global_shape[i] != other._global_shape[i] for i in range(ndim) if i != self._partition_dim):  # type: ignore[attr-defined]
            raise ValueError("The problem size is inconsistent across processes")

        self._global_shape[self._partition_dim] += other._global_shape[self._partition_dim]  # type: ignore[attr-defined]

    def _global_shape_reduction_epilogue(self) -> tuple[int, ...]:
        return tuple(self._global_shape)


# Define alternate forms for the user to specify Slab on X, Y or Z.
# NOTE: dimensionality is left unspecified when using these (but will be set when the
# distribution is bound to data).
Slab.X = Slab(0)
Slab.Y = Slab(1)
Slab.Z = Slab(2)


class Box(Distribution):
    """Box distribution"""

    def __init__(
        self,
        lower: Sequence[int],
        upper: Sequence[int],
    ):
        super().__init__()
        if len(lower) != len(upper):
            raise ValueError("lower and upper coordinates must have the same dimensionality")
        for coords in (lower, upper):
            if not all(isinstance(x, int) for x in coords):
                raise ValueError("lower and upper coordinates must be integer")
        if not all(upper[i] > lower[i] for i in range(len(upper))):
            raise ValueError(
                f"The upper coordinates must be larger than the lower coordinates, but got lower={lower} upper={upper}"
            )
        self._lower = tuple(lower)
        self._upper = tuple(upper)

    @property
    def lower(self) -> tuple[int, ...]:
        """Box lower coordinates"""
        return self._lower

    @property
    def upper(self) -> tuple[int, ...]:
        """Box upper coordinates (exclusive)"""
        return self._upper

    @property
    def ndim(self) -> int:
        return len(self._lower)

    @property
    def box_shape(self) -> tuple[int, ...]:
        return tuple(self._upper[i] - self._lower[i] for i in range(self.ndim))

    def shape(self, rank: int, global_shape: Sequence[int] | None = None) -> tuple[int, ...]:
        process_group = _get_process_group()
        if rank != process_group.rank:
            raise RuntimeError("Can't calculate local shape of peer process with Box distribution")
        nranks = process_group.nranks
        self._local_shape_checks(rank, nranks, global_shape)
        return tuple(self._upper[i] - self._lower[i] for i in range(self.ndim))

    @property
    def replication_factor(self) -> int:
        """Always ``1`` because replication isn't supported for Box.

        .. versionadded:: 1.1
        """
        return 1

    def __str__(self):
        return f"Box(lower={self._lower}, upper={self._upper})" + self._binding_str()

    def __eq__(self, other):
        if not isinstance(other, Box):
            return False
        return self._lower == other._lower and self._upper == other._upper

    def __hash__(self):
        return hash((self._lower, self._upper))

    def __iter__(self):
        # To allow unpacking
        yield self._lower
        yield self._upper

    def __getitem__(self, index):
        if index not in (0, 1):
            return IndexError(f"Index must be 0 or 1, got {index}")
        return self._lower if index == 0 else self._upper

    def _bind(self, global_shape, *, shape=None) -> Distribution:
        if self._bound:
            raise BindDistributionError(f"{self} is already bound")
        my_shape = tuple(self._upper[i] - self._lower[i] for i in range(self.ndim))
        if shape is not None and tuple(shape) != my_shape:
            raise BindDistributionError(
                f"The given shapes don't fit this Box distribution: {global_shape} "
                f"and {shape}, lower={self._lower} upper={self._upper}"
            )
        self._data_global_shape = tuple(global_shape)
        self._data_shape = my_shape
        self._bound = True
        return self

    def to(self, cls, /, *, ndim=None, copy=False):
        super()._to_checks(cls, ndim)
        if cls is Box:
            if ndim is not None and ndim > self.ndim:
                # Promote to higher dimensionality, assuming that the size of appended
                # dimensions is 1.
                new_lower = self._lower + (0,) * (ndim - self.ndim)
                new_upper = self._upper + (1,) * (ndim - self.ndim)
                d = Box(new_lower, new_upper)
                if self._bound:
                    d._bind(self._data_global_shape + (1,) * (ndim - self.ndim))
                return d
            return self.copy() if copy else self
        raise NotImplementedError

    def _global_shape_reduction_prologue(self, rank: int, local_shape: Sequence[int]) -> None:
        if self.ndim != len(local_shape):
            raise ValueError(
                f"The dimensionality of {self} doesn't match the dimensionality of the local operand ({len(local_shape)})"
            )
        if self.box_shape != tuple(local_shape):
            raise ValueError(f"The operand shape {local_shape} does not match the box shape {self.box_shape}")

    def _global_shape_reduction(self, other: Distribution) -> None:
        if type(other) is not Box:
            raise ValueError(f"Inconsistent distribution type across processes: {type(self)} != {type(other)}")
        # This calculates the smallest box that encompasses the box of `self` and the
        # box of `other`.
        self._lower = tuple(np.minimum(np.array(self._lower), np.array(other._lower)).tolist())  # type: ignore
        self._upper = tuple(np.maximum(np.array(self._upper), np.array(other._upper)).tolist())  # type: ignore

    def _global_shape_reduction_epilogue(self) -> tuple[int, ...]:
        global_shape = self.box_shape
        return global_shape


def _numroc(n: int, nb: int, iproc: int, isrcproc: int, nprocs: int) -> int:
    """Computes the number of rows or columns of a matrix distributed with BlockCyclic
    distribution, owned by the process indicated by iproc argument."""

    # Figure PROC's distance from source process
    mydist = (nprocs + iproc - isrcproc) % nprocs

    # Figure the total number of whole NB blocks N is split up into
    nblocks = n // nb

    # Figure the minimum number of rows/cols a process can have
    numroc = (nblocks // nprocs) * nb

    # See if there are any extra blocks
    extrablks = nblocks % nprocs

    if mydist < extrablks:
        # If I have extra blocks
        return numroc + nb
    elif mydist == extrablks:
        # If I have the last block, it may be a partial block
        return numroc + (n % nb)
    else:
        # first M-1 blocks are full blocks
        return numroc


class BlockCyclic(Distribution):
    """Block-cyclic distribution

    Args:
        process_grid: The block-cyclic distribution process grid.

        block_sizes: Block size of each dimension. If block_sizes is None,
            the distribution will infer block sizes on providing a global
            shape, assigning a single contiguous block of the global data to
            each process (this requires that the global data can be evenly
            divided across processes on the partition axes).

            .. versionchanged:: 1.1
                ``block_sizes=None`` is now supported.

        first_process: Index in the process grid of the process who owns the
            first block of the distributed tensor. By default this is
            coordinate 0.
    """

    def __init__(
        self,
        process_grid: ProcessGrid,
        block_sizes: Sequence[int] | None,
        *,
        first_process: Sequence[int] | None = None,
    ):
        super().__init__()

        if not isinstance(process_grid, ProcessGrid):
            raise TypeError("process_grid must be a ProcessGrid instance")
        self._process_grid = process_grid

        if block_sizes is None:
            self._block_sizes_inferred = True
            self._block_sizes = None
        else:
            if not all(isinstance(x, int) for x in block_sizes):
                raise ValueError(f"Must provide a sequence of integer block sizes, got {block_sizes}")

            if any(x <= 0 for x in block_sizes):
                raise ValueError(f"Block sizes must be positive integers, got {block_sizes}")

            if len(block_sizes) != len(process_grid.shape):
                raise ValueError(
                    f"Number of block sizes ({len(block_sizes)}) doesn't match dimensionality ({len(process_grid.shape)})"
                )

            self._block_sizes_inferred = False
            self._block_sizes = tuple(block_sizes)

        if first_process is None:
            self._first_process = (0,) * self.ndim
        else:
            if not all(isinstance(x, int) for x in first_process):
                raise ValueError(f"first_process must be a sequence of integer coordinates, got {first_process}")
            for i, x in enumerate(first_process):
                if x < 0 or x >= process_grid.shape[i]:
                    raise ValueError(
                        f"first_process {first_process} is not a valid index into the process grid of "
                        f"shape {process_grid.shape}"
                    )
            self._first_process = tuple(first_process)

    @property
    def process_grid(self) -> ProcessGrid:
        """The process grid of this BlockCyclic distribution"""
        return self._process_grid

    @property
    def ndim(self) -> int:
        return len(self._process_grid.shape)

    @property
    def block_sizes(self) -> tuple[int, ...] | None:
        """
        The block sizes of this BlockCyclic distribution. If None, the block sizes
        will be inferred when a global shape is provided (e.g. when binding the
        distribution), assigning a single contiguous block of the global data to
        each process.

        .. versionchanged:: 1.1
            It can now return ``None``, meaning the block sizes will be inferred.
        """
        return self._block_sizes

    @property
    def block_sizes_inferred(self) -> bool:
        """
        True if the distribution infers block sizes. Block sizes are inferred when
        a global shape is provided (e.g. when binding the distribution), assigning
        a single contiguous block of the global data to each process.

        .. versionadded:: 1.1
        """
        return self._block_sizes_inferred

    @property
    def first_process(self) -> tuple[int, ...]:
        """Index in the process grid of the process who owns the first block of the
        distributed tensor."""
        return self._first_process

    @property
    def replication_factor(self) -> int:
        """The replication factor of the process grid, i.e. the number of processes
        holding the same blocks of the global tensor.

        See :ref:`distribution-process-grid-replication` for how replicas map to
        processes.

        .. versionadded:: 1.1
        """
        return self._process_grid.replication_factor

    def __str__(self):
        return (
            f"{self.__class__.__name__}(process_grid={self._process_grid}, block_sizes={self._block_sizes})"
            + self._binding_str()
        )

    def __eq__(self, other):
        if not isinstance(other, BlockCyclic):
            return False

        return (
            self._process_grid == other._process_grid
            and self._block_sizes == other._block_sizes
            and self._first_process == other._first_process
        )

    def __hash__(self):
        return hash(self._process_grid)

    def _is_1d_distribution(self) -> bool:
        """True if process grid partitions on a single dimension."""
        return self._process_grid._is_1d_distribution()

    def _is_row_wise(self) -> bool:
        """True if 2D process grid partitioned only on rows."""
        return self._process_grid._is_row_wise()

    def _is_col_wise(self) -> bool:
        """True if 2D process grid partitioned only on columns."""
        return self._process_grid._is_col_wise()

    def shape(self, rank: int, global_shape: Sequence[int] | None = None) -> tuple[int, ...]:
        self._local_shape_checks(rank, self._process_grid._nranks, global_shape)
        if global_shape is None:
            global_shape = self._data_global_shape
        if self._block_sizes is None:
            block_sizes = self._infer_block_sizes(global_shape)
        else:
            block_sizes = self._block_sizes
        return self._calc_local_shape(rank, block_sizes, global_shape)

    def _infer_block_sizes(self, global_shape):
        assert self._block_sizes is None and self._block_sizes_inferred, "Internal error."
        if all(x % self._process_grid._shape[i] == 0 for i, x in enumerate(global_shape)):
            block_sizes = tuple(x // self._process_grid._shape[i] for i, x in enumerate(global_shape))
        else:
            # The logic to bind this global shape to this distribution isn't implemented yet
            # (which doesn't necessarily mean that it isn't possible to fit the data to this
            # distribution).
            raise ValueError(
                f"Inferring block sizes is currently only implemented for uniform partition sizes. "
                f"If you want to fit the distribution to the global shape {global_shape}, use "
                f"BlockCyclic with explicit block sizes instead."
            )
        return block_sizes

    def _calc_local_shape(self, rank, block_sizes, global_shape):
        if self._process_grid._is_fully_replicated():
            return tuple(global_shape)

        index = self._process_grid._get_process_index(rank)
        index = index[1:]  # ignore first dimension (replica ID)
        shape = tuple(
            _numroc(global_shape[i], block_sizes[i], index[i], self._first_process[i], self._process_grid.shape[i])
            for i in range(self.ndim)
        )
        return shape

    def _bind(self, global_shape, *, shape=None) -> Distribution:
        if self._bound:
            raise BindDistributionError(f"{self} is already bound")

        if len(global_shape) != self.ndim:
            raise ValueError(
                f"Dimensionality of shapes ({len(global_shape)}) doesn't match dimensionality "
                f"of this distribution ({self.ndim})"
            )

        if self._block_sizes is None:
            # Now we assign block sizes to this distribution based on the shape of the data.
            # NOTE: For dimensions that aren't partitioned, there are multiple blocks sizes
            # that are valid and still fit the BlockCyclic model. This is because, in
            # addition to block size being the full length L of the dimension, any L//N is
            # also a valid block size (so a single block in that dimension is equivalent to
            # N contiguous blocks in that dimension). The importance of this is that
            # cuBLASMp actually requires configurations with these block sizes, since block
            # sizes have to match across matrices A, B and C but they might be distributed
            # differently. In other words, for distributed matmul with inferred block sizes,
            # block sizes have to be inferred jointly with matrices A, B and C, but that is
            # outside the scope of this method.
            self._block_sizes = self._infer_block_sizes(global_shape)

        rank = _get_process_group().rank
        expected_shape = self._calc_local_shape(rank, self._block_sizes, global_shape)
        if shape is not None and tuple(shape) != expected_shape:
            raise BindDistributionError(
                f"The local shape {shape} on process {rank} is not the expected one based "
                f"on the global shape {global_shape}, process grid {self._process_grid} and "
                f"block sizes {self._block_sizes}: expected shape is {expected_shape}"
            )

        self._data_global_shape = tuple(global_shape)
        self._data_shape = expected_shape
        self._bound = True
        return self

    def to(self, cls, /, *, ndim=None, copy=False):
        super()._to_checks(cls, ndim)
        nranks = _get_process_group().nranks
        if ndim is None:
            ndim = self.ndim
        if issubclass(cls, BlockCyclic):
            if ndim > self.ndim:
                if self._process_grid.process_array is not None:
                    raise NotImplementedError
                d = self.copy()
                d._process_grid = ProcessGrid(
                    shape=self._process_grid.shape + (1,) * (ndim - self.ndim),
                    layout=self._process_grid.layout,
                    replication_factor=self._process_grid.replication_factor,
                )
                d._first_process += (0,) * (ndim - self.ndim)
                if self._block_sizes is not None:
                    d._block_sizes += (1,) * (ndim - self.ndim)
                if self._bound:
                    d._bound = False
                    d._bind(self._data_global_shape + (1,) * (ndim - self.ndim))
                return d
            return self.copy() if copy else self
        elif cls is FullyReplicated:
            if self._process_grid._extended_shape == (nranks,) + (1,) * self.ndim:
                d = FullyReplicated()
                if self._bound:
                    data_global_shape = tuple(self._data_global_shape) + (1,) * (ndim - self.ndim)
                    return d._bind(data_global_shape)
                return d
            raise ConvertDistributionError(
                f"This distribution is not compatible with FullyReplicated: "
                f"replication_factor ({self.replication_factor}) != nranks"
            )
        elif cls is Slab:
            if not self._is_1d_distribution():
                raise ConvertDistributionError(
                    "Can't convert this block distribution to Slab: partitioning must be on a single dimension"
                )

            if self._process_grid._replication_factor > 1:
                raise ConvertDistributionError(
                    "Can't convert this distribution to Slab: Slab with replicas is not currently supported"
                )

            if self._first_process != (0,) * self.ndim:
                raise ConvertDistributionError(
                    f"Can't convert this block distribution to Slab: first_process must be the origin "
                    f"(got {self._first_process}) (a Slab always assigns the first slab to process 0)."
                )

            # Data must be divisible on partition_dim and the block size must correspond
            # to the slab size.
            partition_dim = self._process_grid.shape.index(nranks)

            if self._bound:
                if self._data_global_shape[partition_dim] % nranks != 0:
                    raise ConvertDistributionError(
                        "Can't convert this distribution to Slab: data doesn't divide evenly on partition dimension."
                        f" Global shape is {self._data_global_shape}, partition dimension is "
                        f"{partition_dim} and number of processes is {nranks}."
                    )

                if self._block_sizes[partition_dim] != self._data_global_shape[partition_dim] // nranks:
                    raise ConvertDistributionError(
                        "This distribution can't be converted to Slab, because the block size in the "
                        f"partition dimension {partition_dim} is not a factor of the global extent in "
                        f"that dimension {self._data_global_shape[partition_dim]}"
                    )

                data_global_shape = self._data_global_shape + (1,) * (ndim - self.ndim)
                data_shape = self._data_shape + (1,) * (ndim - self.ndim)
                d = Slab(partition_dim, ndim=ndim)
                return d._bind(data_global_shape, shape=data_shape)
            elif self._block_sizes is None:
                # For unbound with inferred block sizes, we'll allow the conversion and
                # let Slab._bind() catch any potential errors later.
                return Slab(partition_dim, ndim=ndim)
            else:
                # Without binding, it's a stretch to assume that this is compatible with
                # Slab (the "cyclic" nature means that it's much more likely that it isn't).
                raise ConvertDistributionError(
                    "Unbound BlockCyclic distribution with explicit block sizes can't be converted to Slab."
                )

        elif cls is Box:
            # TODO: conversion to Box for non-1D distribution, and non-uniform partition
            # sizes.
            # Note that Box doesn't support cyclic.
            if self._bound:
                try:
                    slab = self.to(Slab, ndim=ndim)
                except ConvertDistributionError:
                    raise NotImplementedError from None
                return slab.to(Box)
            raise NotImplementedError
        raise NotImplementedError

    def _global_shape_reduction_prologue(self, rank: int, local_shape: Sequence[int]) -> None:
        ndim = self.ndim
        self._global_shape = list(local_shape)
        my_index = self._process_grid._get_process_index(rank)
        replica_id, my_index = my_index[0], my_index[1:]
        if replica_id > 0:
            for i in range(ndim):
                if self._process_grid.shape[i] == 1:
                    # This dimension is not partitioned (size is already global).
                    # See handling of non-partitioned dimensions in
                    # _global_shape_reduction().
                    continue
                else:
                    # This is a replica, ignore for global shape calculation.
                    self._global_shape[i] = 0
        else:
            # To calculate the global shape (via a reduction that aggregates the
            # local extents), we only consider a process' local extent for a given
            # dimension if the index of the process (in the process grid) for the
            # other dimensions is 0.
            for i in range(ndim):
                if self._process_grid.shape[i] == 1:
                    # This dimension is not partitioned (size is already global).
                    # See handling of non-partitioned dimensions in
                    # _global_shape_reduction().
                    continue

                # if j != i is 0 I can contribute to i
                for j in range(ndim):
                    if j != i and my_index[j] != 0:
                        self._global_shape[i] = 0
                        break

    def _global_shape_reduction(self, other: Distribution) -> None:
        if self is other:
            return

        # This only compares the BlockCyclic spec, which must be the same on all processes.
        if self != other:
            raise ValueError(f"The distribution is inconsistent across processes: {self} != {other}")

        for i in range(self.ndim):
            if self._process_grid.shape[i] == 1:
                # This dimension is not partitioned.
                if self._global_shape[i] != other._global_shape[i]:  # type: ignore[attr-defined]
                    raise ValueError(
                        "The problem size is inconsistent across processes:"
                        + str(self._global_shape)
                        + " vs "
                        + str(other._global_shape)  # type: ignore[attr-defined]
                    )
            else:
                # Reduce the partitioned dimension to get the global size.
                self._global_shape[i] += other._global_shape[i]  # type: ignore[attr-defined]

    def _global_shape_reduction_epilogue(self) -> tuple[int, ...]:
        return tuple(self._global_shape)


class BlockNonCyclic(BlockCyclic):
    def __init__(self, process_grid, *, first_process=None):
        warnings.warn("BlockNonCyclic is deprecated; use BlockCyclic with block_sizes=None", DeprecationWarning, stacklevel=2)
        super().__init__(process_grid, None, first_process=first_process)


def _get_process_group():
    distributed_ctx = dist.get_context()
    if distributed_ctx is None:
        raise RuntimeError(
            "nvmath.distributed has not been initialized. Refer to "
            "https://docs.nvidia.com/cuda/nvmath-python/latest/distributed-apis/runtime.html"
            " for more information."
        )
    return distributed_ctx.process_group
