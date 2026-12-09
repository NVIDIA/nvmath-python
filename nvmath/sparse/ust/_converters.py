# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
This module implements converters for the Universal Sparse Tensor (UST).
"""

__all__ = []

from collections.abc import Sequence

import numpy as np

from nvmath.internal import utils
from nvmath.internal.tensor_wrapper import wrap_operand
from nvmath.internal.typemaps import NAME_TO_ITEM_SIZE

from ._utils import (
    compress_metadata,
    get_data_on_host,
    level_uses_crd,
    level_uses_pos,
    np_enveloping_type,
    print_metadata,
    put_data_back,
    resolve_stream,
    type_bits,
)
from .tensor_format import Add, LevelExpr, LevelFormat, Subtract, is_unique


def _level_specs(tensor_format):
    """Returns a (key, format, property) triple per level (property is None if implicit)."""
    specs = []
    for k, fmt in tensor_format.levels.items():
        prop = None
        if isinstance(fmt, Sequence):
            fmt, prop = fmt
        specs.append((k, fmt, prop))
    return specs


def _fast_csr_to_delta(source, target, stream_holder):
    """
    Fast path for CSR to Delta format conversion.

    Args:
        source: Source UST in CSR format
        target: Target UST in Delta format (partially constructed)
        stream_holder: stream used for device-to-host transfers

    Returns:
        Tuple of (pos, crd, val) dictionaries if conversion was performed,
        None if not applicable
    """

    # Must be CSR -> Delta conversion.
    sformat = source.tensor_format
    tformat = target.tensor_format
    if sformat.name != "CSR" or not tformat.name.startswith("Delta"):
        return None

    # Extract delta bits from target format.
    levels = list(tformat.levels.values())
    if len(levels) != 2 or not isinstance(levels[1], tuple) or levels[1][0] != LevelFormat.DELTA:
        raise ValueError("Unexpected levels in delta compressions: {levels}")
    delta_bits = levels[1][1]
    max_delta = (1 << delta_bits) - 1

    # Get source CSR components.
    row_ptr_np = get_data_on_host(source._pos.get(1), stream_holder)
    col_idx_np = get_data_on_host(source._crd.get(1), stream_holder)
    values_np = get_data_on_host(source._val, stream_holder)
    m = len(row_ptr_np) - 1  # number of rows
    nnz = len(col_idx_np)

    # For each row, set prev_cols for all but the first element
    prev_cols = np.full(nnz, -1, dtype=col_idx_np.dtype)
    for i in range(m):
        row_start = row_ptr_np[i]
        row_end = row_ptr_np[i + 1]
        if row_end - row_start > 1:
            prev_cols[row_start + 1 : row_end] = col_idx_np[row_start : row_end - 1]

    # Compute all deltas at once.
    deltas = col_idx_np - prev_cols - 1

    # Count how many padding entries each element needs.
    num_padding = deltas // (max_delta + 1)
    final_deltas = deltas % (max_delta + 1)

    # Compute new positions accounting for padding.
    expansion = 1 + num_padding
    total_size = np.sum(expansion)

    # Fill output arrays efficiently.
    delta_cols = np.empty(total_size, dtype=target.index_type)
    delta_vals = np.empty(total_size, dtype=np_enveloping_type(target.dtype))
    out_pos = 0
    for i in range(nnz):
        n_pad = num_padding[i]
        # Insert padding (max_delta with value 0)
        if n_pad > 0:
            delta_cols[out_pos : out_pos + n_pad] = max_delta
            delta_vals[out_pos : out_pos + n_pad] = 0
            out_pos += n_pad
        # Insert actual value
        delta_cols[out_pos] = final_deltas[i]
        delta_vals[out_pos] = values_np[i]
        out_pos += 1

    # Compute new row pointers.
    new_row_ptr = np.empty(m + 1, dtype=target.index_type)
    new_row_ptr[0] = 0
    for i in range(m):
        row_start = row_ptr_np[i]
        row_end = row_ptr_np[i + 1]
        new_row_ptr[i + 1] = new_row_ptr[i] + np.sum(expansion[row_start:row_end])

    # Return pos, crd, val dictionaries (same format as slow path).
    return {1: new_row_ptr}, {1: delta_cols}, delta_vals


def _fast_dense_to_24(source, target, stream_holder):
    # Must be Dense -> 2:4 conversion, on CUDA.
    sformat = source.tensor_format
    tformat = target.tensor_format
    if sformat.name != "DensedRight" or tformat.name != "Structured2:4":
        return None
    if source.device_id is None or source.device_id == "cpu":
        return None

    # Get source matrix properties.
    m, n = source.extents
    if n % 4 != 0:
        raise ValueError("Matrix A must have multiple of four columns")
    nse = (m * n) >> 1

    # Import required modules.
    try:
        from cuda.bindings import runtime as cudart

        from nvmath.bindings import cusparse as cs
        from nvmath.bindings import cusparseLt
    except ImportError as e:
        raise ImportError(f"Required library not available: {e}") from None

    # Must be a supported data type.
    dtype_map = {
        "float16": cudart.cudaDataType.CUDA_R_16F,
        "float32": cudart.cudaDataType.CUDA_R_32F,
        "bfloat16": cudart.cudaDataType.CUDA_R_16BF,
    }
    if source.dtype not in dtype_map:
        raise NotImplementedError(f"Unsupported data types: {source.dtype}")
    cuda_dtype = dtype_map[source.dtype]

    # Proper multiples for rows and columns.
    multiple = 32 // NAME_TO_ITEM_SIZE[source.dtype]
    if m % multiple != 0:
        raise NotImplementedError(
            f"The number of rows of a binary 2:4 matrix ({m}) must be a multiple of {multiple} for {source.dtype}"
        )
    if n % multiple != 0:
        raise NotImplementedError(
            f"The number of columns of a binary 2:4 matrix ({n}) must be a multiple of {multiple} for {source.dtype}"
        )

    # Initialize cuSparseLt handle and 2:4 structured descriptor.
    handle = cusparseLt.init()
    mat_desc = cusparseLt.structured_descriptor_init(
        handle, m, n, n, 16, cuda_dtype, cs.Order.ROW, cusparseLt.Sparsity.SPARSITY_50_PERCENT
    )

    # Prune the matrix to 2:4 sparsity.
    cusparseLt.sp_mma_prune2(
        handle,
        mat_desc,
        1,
        cs.Operation.NON_TRANSPOSE,
        source._val.data_ptr,
        source._val.data_ptr,
        cusparseLt.PruneAlg.SPMMA_STRIP,
        stream_holder.ptr,
    )

    # Allocate buffers using the UST package.
    compressed_size, compressed_buffer_size = cusparseLt.sp_mma_compressed_size2(handle, mat_desc)
    package = source._dense_tensorholder_type
    compressed = utils.create_empty_tensor(
        package, (compressed_size,), "uint8", source.device_id, stream_holder, verify_strides=False
    )
    compress_buffer = utils.create_empty_tensor(
        package, (compressed_buffer_size,), "uint8", source.device_id, stream_holder, verify_strides=False
    )

    # Compress the pruned matrix.
    cusparseLt.sp_mma_compress2(
        handle,
        mat_desc,
        1,
        cs.Operation.NON_TRANSPOSE,
        source._val.data_ptr,
        compressed.data_ptr,
        compress_buffer.data_ptr,
        stream_holder.ptr,
    )
    # TODO: remove this synchronization after checking cusparseLt handle can be destroyed in
    #   stream order.
    stream_holder.obj.sync()

    # Debug.
    if False:
        byte_sz = type_bits(source.dtype) // 8
        print_metadata(compressed.tensor[: nse * byte_sz], data_bits=16, encoded_bits=16)
        print_metadata(compressed.tensor[nse * byte_sz :], data_bits=8, encoded_bits=4)

    # Clean up.
    cusparseLt.mat_descriptor_destroy(mat_desc)
    cusparseLt.destroy(handle)

    # Return empty pos, crd, val dictionaries to indicate success.
    # The actual compressed data is stored in _metadata.
    target._binary_metadata = compressed
    return {}, {}, np.empty(0, dtype=np_enveloping_type(target.dtype))


def _try_fast_path(source, target, stream_holder, binary):
    # CSR to Delta works for [non]binary.
    result = _fast_csr_to_delta(source, target, stream_holder)
    if result is not None:
        return result
    # Dense to 24 only works for binary.
    if binary:
        result = _fast_dense_to_24(source, target, stream_holder)
        if result is not None:
            return result
    return None


class TensorDecomposer:
    """
    A class that traverses a Universal Sparse Tensor and calls a functor for every
    stored element. The traversal can be used for conversions and debugging but may
    not necessarily provide the most efficient way of implementing a traversal.

    Also see set_kernel and run_kernel for JITting on-device traversals.

    Args:
    tensor: the UST tensor for traversal
    functor: a function of the form `def visit(dims, val)`
    stream_holder: stream for device-to-host transfers (default: current stream of the
        tensor's package)
    """

    def __init__(self, tensor, functor, stream_holder=None):
        if tensor._binary_metadata is not None:
            raise NotImplementedError("Unsupported binary metadata")

        self._functor = functor

        self._num_levels = tensor.num_levels
        self._extents = tensor.extents
        self._levels = tensor.levels

        self._dimensions = tensor.tensor_format.dimensions
        self._lvl2dim = tensor.tensor_format.lvl2dim

        self._lvls = [0] * tensor.num_levels  # pre-populate levels

        # Pre-extract format and property for each level.
        self._formats = _level_specs(tensor.tensor_format)

        # Prefetch data to host to avoid per-item cpu-gpu traffic.
        self._pos, self._crd = {}, {}
        for idx in range(tensor.num_levels):
            if tensor._pos.get(idx) is not None:
                self._pos[idx] = get_data_on_host(tensor._pos.get(idx), stream_holder)
            if tensor._crd.get(idx) is not None:
                self._crd[idx] = get_data_on_host(tensor._crd.get(idx), stream_holder)
        self._values = get_data_on_host(tensor._val, stream_holder)

    def run(self):
        self._iterate(0, 0, None)

    def _iterate(self, idx, p, lasta):
        # All levels exhausted?
        if idx == self._num_levels:
            assert lasta is None  # consumed add/sub in range
            self._functor(self._lvl2dim(self._lvls), self._values[p])
            return
        # Inspect level.
        k, fmt, prop = self._formats[idx]
        if fmt in (LevelFormat.DENSE, LevelFormat.BATCH):
            sz = self._levels[idx]
            for i in range(sz):
                self._lvls[idx] = i
                self._iterate(idx + 1, p * sz + i, lasta)
        elif fmt == LevelFormat.COMPRESSED:
            if isinstance(k, LevelExpr) and isinstance(k.operator, (Add, Subtract)):
                assert lasta is None  # no add/sub nesting
                lasta = idx  # record last add/sub
            pos, crd = self._pos[idx], self._crd[idx]
            adjust = 0
            if pos.ndim > 1:
                # This only happens for prior BATCH. Correct the higher-dimensions in
                # both pos and crd buffers and adjust position by #nnz per batch.
                batch_indices = tuple(self._lvls[i] for i in range(idx - 1))
                pos = pos[batch_indices]
                crd = crd[batch_indices]
                adjust = pos[-1] * (p - self._lvls[idx - 1]) // self._levels[idx - 1]
                p = self._lvls[idx - 1]
            for i in range(pos[p], pos[p + 1]):
                self._lvls[idx] = crd[i]
                self._iterate(idx + 1, i + adjust, lasta)
        elif fmt == LevelFormat.SINGLETON:
            crd = self._crd[idx]
            self._lvls[idx] = crd[p]
            self._iterate(idx + 1, p, lasta)
        elif fmt == LevelFormat.RANGE:
            assert lasta is not None  # single add/sub-range relation
            add, _, _ = self._formats[lasta]
            isI = k == add.expression2
            di = self._dimensions.index(k)
            dj = self._dimensions.index(add.expression1 if isI else add.expression2)
            szi = self._extents[di]
            szj = self._extents[dj]
            lsz = self._lvls[lasta]
            if isinstance(add.operator, Add):
                off = lsz
                lo = max(0, off - szj + 1)
                hi = min(szi, off + 1)
            else:
                off = -lsz if isI else lsz
                lo = max(0, off)
                hi = min(szi, szj + off)
            # Padded: full size diagonals. Unpadded: pos holds the base of each diagonal.
            base = p * szi if prop else int(self._pos[idx][p])
            for i in range(lo, hi):
                self._lvls[idx] = i
                self._iterate(idx + 1, base + i, None)
        elif fmt == LevelFormat.DELTA:
            assert isinstance(prop, int)  # bits in the property
            pos, crd = self._pos[idx], self._crd[idx]
            corig = 0
            for i in range(pos[p], pos[p + 1]):
                corig += crd[i]
                self._lvls[idx] = corig
                self._iterate(idx + 1, i, lasta)
                corig += 1
        elif fmt == LevelFormat.STRUCTURED:
            assert isinstance(prop, int)  # n in the property
            crd = self._crd[idx]
            lo = p * prop
            hi = lo + prop
            for i in range(lo, hi):
                self._lvls[idx] = crd[i]
                self._iterate(idx + 1, i, lasta)
        elif fmt in (LevelFormat.CONST_OFFSET, LevelFormat.VAR_OFFSET):
            pos = self._pos[idx]
            if fmt == LevelFormat.CONST_OFFSET:
                assert isinstance(prop, int)  # offset in the property
                off = prop
            else:
                crd = self._crd[idx]
                off = crd[p]
            for i in range(pos[p], pos[p + 1]):
                self._lvls[idx] = off
                self._iterate(idx + 1, i, lasta)
                off += 1
        else:
            raise AssertionError(f"Unsupported: {fmt}")


class TensorComposer:
    """
    A class to build a Universal Sparse Tensor from a coordinate list. This is a convenience
    class for composing UST objects, expected to run on the host, and does not necessarily
    provide the most efficient way of building a UST. Since the builder takes unordered
    dimension indices together with values, it can also function as an intermediate step
    for tensor format conversions.

    Args:
        source: source tensor
        target: target tensor
        indices: a 2-dim array of shape (dim,nse) with dimension indices (on CPU)
        values: a 1-dim array of shape (nse,) with the stored numerical values (on CPU)
        is_sorted: whether coordinate list is lexicographically sorted
    """

    def __init__(self, source, target, indices, values, is_sorted=False):
        assert len(indices.shape) == 2 and len(values.shape) == 1, "Internal error."

        fmt = target.tensor_format
        dim, nse = indices.shape
        assert dim == fmt.num_dimensions and nse == values.shape[0]
        lvl = fmt.num_levels

        # Translate dimension indices to level indices.
        if not fmt.is_identity:
            lindices = np.empty((lvl, nse), dtype=indices.dtype)
            for i in range(nse):
                lindices[:, i] = fmt.dim2lvl(indices[:, i])
            indices = lindices
            is_sorted = False

        # Apply lexicographical sort on level indices.
        if not is_sorted:
            sorted_indices = np.lexsort(indices[::-1])
            indices = indices[:, sorted_indices]
            values = values[sorted_indices]

        # Bookkeeping.
        self._target = target
        self._lvl = lvl
        self._indices = indices
        self._values = values
        self._pos_sz = np.zeros((lvl,), dtype=indices.dtype)
        self._crd_sz = np.zeros((lvl,), dtype=indices.dtype)
        self._val_sz = 0
        self._range_end = np.zeros((lvl,), dtype=indices.dtype)  # end of last unpadded diagonal

        # Pre-extract format and property for each level.
        self._formats = _level_specs(fmt)

        # Locate the add/sub level related to each RANGE level (single add/sub-range
        # relation). The coordinate of that level selects the diagonal of an unpadded
        # RANGE level, so it is tracked while building (in case a missing parent segment
        # must still be filled by an unpadded diagonal).
        self._radd = {}
        self._track = [False] * lvl
        self._cur = [0] * lvl
        for idx, (k, fmt, prop) in enumerate(self._formats):
            if fmt == LevelFormat.RANGE:
                assert isinstance(prop, int)  # padding in the property
                self._radd[idx] = self._find_add_sub(k)
                self._track[self._radd[idx]] = not prop

    def run(self):
        dim, nse = self._indices.shape

        # Scan data to find sizes. Note that for some forms (like COO and CSR), all sizes
        # can easily be computed deterministically without a first scan. For simplicity,
        # we use the scan for both analysis and insertion, however.
        self._insert_builder(0, lo=0, hi=nse, is_insert=False)

        # Pre-allocate and reset sizes.
        self._pos, self._crd = {}, {}

        # Only levels whose format uses pos/crd get the array.
        for idx in range(self._lvl):
            _, fmt, prop = self._formats[idx]
            if level_uses_pos((fmt, prop)):
                self._pos[idx] = np.empty((self._pos_sz[idx],), dtype=self._target.index_type)
            self._pos_sz[idx] = 0
            self._range_end[idx] = 0
            if level_uses_crd((fmt, prop)):
                self._crd[idx] = np.empty((self._crd_sz[idx],), dtype=self._target.index_type)
            self._crd_sz[idx] = 0
        self._val = np.empty((self._val_sz,), dtype=self._target.dtype)
        self._val_sz = 0

        # Scan to perform the actual insertion.
        self._insert_builder(0, lo=0, hi=nse, is_insert=True)

        return (self._pos, self._crd, self._val)

    def _find_add_sub(self, k):
        # Locate the add/sub level related to dimension k (single add/sub-range relation).
        for i, (kk, _, _) in enumerate(self._formats):
            if isinstance(kk, LevelExpr) and isinstance(kk.operator, (Add, Subtract)) and k in (kk.expression1, kk.expression2):
                return i
        raise AssertionError("single add/sub-range relation")

    def _range_bounds(self, idx, dia):
        # Returns (lo, hi, szi): the valid range [lo, hi) of the RANGE coordinate of level
        # idx on diagonal number dia, and the extent szi of the RANGE dimension. Mirrors
        # the RANGE handling in TensorDecomposer._iterate.
        k = self._formats[idx][0]
        add, _, _ = self._formats[self._radd[idx]]
        dims = self._target.tensor_format.dimensions
        extents = self._target.extents
        isI = k == add.expression2
        szi = extents[dims.index(k)]
        szj = extents[dims.index(add.expression1 if isI else add.expression2)]
        if isinstance(add.operator, Add):
            lo = max(0, dia - szj + 1)
            hi = min(szi, dia + 1)
        else:
            off = -dia if isI else dia
            lo = max(0, off)
            hi = min(szi, szj + off)
        return lo, hi, szi

    def _insert_builder(self, idx, lo, hi, is_insert):
        # All levels exhausted?
        if idx == self._lvl:
            assert lo < hi
            self._append_val(self._values[lo], 1, is_insert)
            return
        # Handle segments.
        k, fmt, prop = self._formats[idx]
        rng, full, diap = hi - lo, 0, 0
        while lo < hi:
            # Find segment.
            crd = self._indices[idx][lo]
            seg = lo + 1
            if is_unique(prop):
                while seg < hi and self._indices[idx][seg] == crd:
                    seg += 1
            if self._track[idx]:
                self._cur[idx] = crd
            # Handle level format.
            if fmt == LevelFormat.DENSE:
                assert crd >= full
                if crd > full:
                    # Need to fill [full,crd) first.
                    self._segment_builder(idx + 1, 0, crd - full, is_insert)
            elif fmt == LevelFormat.RANGE:
                if not prop and full == 0:
                    # Unpadded storage: trim the padding on both sides of the range. Derive
                    # the trim from the add/sub expression that produced this range's
                    # diagonal number, together with the true extents of the two dimensions
                    # it relates.
                    lor, hir, szi = self._range_bounds(idx, self._indices[self._radd[idx]][lo])
                    full = lor
                    diap = szi - hir
                    self._append_range_base(idx, lor, hir, is_insert)
                assert crd >= full
                if crd > full:
                    # Need to fill [full,crd) first.
                    self._segment_builder(idx + 1, 0, crd - full, is_insert)
            elif fmt in (LevelFormat.COMPRESSED, LevelFormat.SINGLETON):
                self._append_crd(idx, crd, 1, is_insert)
            elif fmt == LevelFormat.DELTA:
                assert isinstance(prop, int)  # bits in the property
                mDelta = (1 << prop) - 1
                delta = crd - full
                while delta > mDelta:
                    self._append_crd(idx, mDelta, 1, is_insert)
                    self._append_val(0, 1, is_insert)
                    delta -= mDelta + 1
                self._append_crd(idx, delta, 1, is_insert)
            elif fmt == LevelFormat.STRUCTURED:
                # Pre-correction of N:M strip.
                assert isinstance(prop, int)  # n in the property
                if rng > prop:
                    raise AssertionError(f"Not structured: more than {prop} nonzero elements in a strip")
                while rng < prop and full < crd:
                    self._append_crd(idx, full, 1, is_insert)
                    self._append_val(0, 1, is_insert)
                    rng += 1
                    full += 1
                self._append_crd(idx, crd, 1, is_insert)  # strip insertion
            elif fmt == LevelFormat.CONST_OFFSET:
                assert isinstance(prop, int)  # offset in the property
                if crd < prop:
                    raise AssertionError(f"Coordinate {crd} out of range for constant offset {prop}")
                assert crd >= full
                if crd > full:
                    # Need to fill [full,crd) first.
                    if full == 0:
                        # From last prop onward.
                        self._segment_builder(idx + 1, 0, crd - prop, is_insert)
                    else:
                        # From last crd onward.
                        self._segment_builder(idx + 1, 0, crd - full, is_insert)
            elif fmt == LevelFormat.VAR_OFFSET:
                if full == 0:
                    # First coordinate sets the variable offset.
                    self._append_crd(idx, crd, 1, is_insert)
                elif crd > full:
                    # Need to fill [full,crd) first.
                    self._segment_builder(idx + 1, 0, crd - full, is_insert)
            else:
                # TODO: BATCH
                raise NotImplementedError(f"Unsupported: {fmt}")
            full = crd + 1
            self._insert_builder(idx + 1, lo, seg, is_insert)
            lo = seg  # next segment
        # Post-correction of N:M strip.
        if fmt == LevelFormat.STRUCTURED:
            if rng > prop:
                raise AssertionError(f"Not structured: more than {prop} nonzero elements in a strip")
            while rng < prop:
                self._append_crd(idx, full, 1, is_insert)
                self._append_val(0, 1, is_insert)
                rng += 1
                full += 1
        # Done with segments.
        self._segment_builder(idx, full, 1, is_insert, diap)

    def _segment_builder(self, idx, full, repeat, is_insert, diap=0):
        # All levels exhausted?
        if idx == self._lvl:
            self._append_val(0, repeat, is_insert)
            return
        # Handle level format.
        k, fmt, prop = self._formats[idx]
        if fmt == LevelFormat.RANGE and not prop and full == 0:
            # Missing parent of an unpadded diagonal: store the whole trimmed diagonal.
            lor, hir, _ = self._range_bounds(idx, self._cur[self._radd[idx]])
            for _r in range(repeat):
                self._append_range_base(idx, lor, hir, is_insert)
            self._segment_builder(idx + 1, 0, repeat * (hir - lor), is_insert)
        elif fmt in (LevelFormat.DENSE, LevelFormat.RANGE):
            # Handles DENSE, padded RANGE, and unpadded RANGE with full != 0 (where diap
            # trims the tail so that sz is the end of the diagonal's stored range).
            sz = self._target.levels[idx] - diap
            assert sz >= full
            self._segment_builder(idx + 1, 0, repeat * (sz - full), is_insert)
        elif fmt in (LevelFormat.COMPRESSED, LevelFormat.DELTA):
            # Set the position, based on coordinate size.
            self._append_pos(idx, self._crd_sz[idx], repeat, is_insert)
        elif fmt == LevelFormat.SINGLETON:
            # TODO: ELL
            pass  # nothing to do for singleton
        elif fmt == LevelFormat.STRUCTURED:
            # Correction for all N:M strips that were completely missed.
            if full == 0:
                for _r in range(repeat):
                    for c in range(prop):
                        self._append_crd(idx, c, 1, is_insert)
                        self._append_val(0, 1, is_insert)
        elif fmt in (LevelFormat.CONST_OFFSET, LevelFormat.VAR_OFFSET):
            # Each missing parent gets a dummy start offset.
            if fmt == LevelFormat.VAR_OFFSET and full == 0:
                self._append_crd(idx, 0, repeat, is_insert)
            # Set the position, based on values size.
            if idx == self._lvl - 1:
                self._append_pos(idx, self._val_sz, repeat, is_insert)
            else:
                _, fmtp, _ = self._formats[idx + 1]
                # TODO: generalize?
                if fmtp not in (LevelFormat.CONST_OFFSET, LevelFormat.VAR_OFFSET):
                    raise NotImplementedError(f"Unsupported next level format: {fmtp}")
                self._append_pos(idx, self._pos_sz[idx + 1] - 1, repeat, is_insert)
        else:
            # TODO: BATCH
            raise NotImplementedError(f"Unsupported: {fmt}")

    def _append_pos(self, idx, pos, repeat, is_insert):
        if self._pos_sz[idx] == 0:  # append initial 0 at start
            if is_insert:
                self._pos[idx][0] = 0
            self._pos_sz[idx] = 1
        if is_insert:
            start = self._pos_sz[idx]
            self._pos[idx][start : start + repeat] = pos
        self._pos_sz[idx] += repeat

    def _append_range_base(self, idx, lo, hi, is_insert):
        # Records the base of an unpadded diagonal [lo, hi) in pos, such that coordinate c
        # is stored at position base + c (the start of the diagonal minus lo). The
        # diagonals are stored back to back.
        if is_insert:
            self._pos[idx][self._pos_sz[idx]] = self._range_end[idx] - lo
        self._pos_sz[idx] += 1
        self._range_end[idx] += hi - lo

    def _append_crd(self, idx, crd, repeat, is_insert):
        if is_insert:
            start = self._crd_sz[idx]
            self._crd[idx][start : start + repeat] = crd
        self._crd_sz[idx] += repeat

    def _append_val(self, val, repeat, is_insert):
        if is_insert:
            start = self._val_sz
            self._val[start : start + repeat] = val
        self._val_sz += repeat


class TensorConverter:
    """
    Converts a tensor from one format to another (using the [de]composer). The tensor
    converter reduces the O(n^2) conversion problem into a O(n) problem by using a
    [de]composer that converts to an intermediate coordinate list on the CPU first.
    This class is provided to enable conversions between any UST formats. However,
    this does not necessarily provide the most efficient way of implementing a
    conversion. Fast paths (or library dispatches) can be used for efficiency.

              CSR\\         //CSR
              CSC \\       // CSC
          UST ...   > COO <   ... UST
              ELL //  on   \\ ELL
              DIA//   CPU   \\DIA

    Args:
        source: source tensor
        target: target tensor (partially constructed)
    """

    def __init__(self, source, target):
        dim = source.num_dimensions
        nse = source.nse
        # Set fields.
        self._source = source
        self._target = target
        self._indices = np.empty((dim, nse), dtype=target.index_type)
        container_tp = np_enveloping_type(source.dtype)
        self._values = np.empty((nse,), dtype=container_tp)
        self._pos = 0

    def run(self, binary, stream):
        # print(
        #     f"{self._source.tensor_format.name} -> {self._target.tensor_format.name} "
        #     f"{self._source.extents} {self._source.dtype} binary={binary}"
        # )
        package = self._source._dense_tensorholder_type
        device_id = self._source.device_id
        stream_holder = resolve_stream(stream, self._source)
        # First try fast path for specific conversions.
        fast_result = _try_fast_path(self._source, self._target, stream_holder, binary)
        if fast_result is not None:
            pos, crd, val = fast_result
        else:
            # Intermediate COO is sorted if source format is sorted
            # and uses an identity mapping. This may skip sorted
            # if the target format has the same properties.
            sformat = self._source.tensor_format
            is_sorted = sformat.is_ordered and sformat.is_identity

            # Run the decomposer and composer.
            TensorDecomposer(self._source, self._visit, stream_holder).run()
            pos, crd, val = TensorComposer(
                self._source, self._target, self._indices[:, : self._pos], self._values[: self._pos], is_sorted
            ).run()

        # Set directly (converter knows about UST conventions).
        # Note that convert() does not support device migration.
        # Levels that do not use pos/crd are left unmapped.
        for idx in range(self._target.num_levels):
            p = pos.get(idx)
            if p is not None:
                self._target._pos[idx] = wrap_operand(
                    utils.create_empty_tensor(
                        package,
                        extents=(p.size,),
                        dtype=self._target.index_type,
                        device_id=device_id,
                        stream_holder=stream_holder,
                        verify_strides=False,
                    )
                )
                put_data_back(self._target._pos[idx], p, stream_holder)
            c = crd.get(idx)
            if c is not None:
                self._target._crd[idx] = wrap_operand(
                    utils.create_empty_tensor(
                        package,
                        extents=(c.size,),
                        dtype=self._target.index_type,
                        device_id=device_id,
                        stream_holder=stream_holder,
                        verify_strides=False,
                    )
                )
                put_data_back(self._target._crd[idx], c, stream_holder)
        self._target._val = wrap_operand(
            utils.create_empty_tensor(
                package,
                extents=(val.size,),
                dtype=self._target.dtype,
                device_id=device_id,
                stream_holder=stream_holder,
                verify_strides=False,
            )
        )
        put_data_back(self._target._val, val, stream_holder)

        # Deal with binary request.
        if binary:
            if self._target.tensor_format.name.startswith("Delta"):
                dbits = type_bits(self._target.index_type)
                ebits = list(self._target.tensor_format.levels.values())[1][1]
                crd = self._target._crd.get(1).tensor
                assert crd.ndim == 1
                self._target._binary_metadata = compress_metadata(
                    crd, data_bits=dbits, encoded_bits=ebits, stream_holder=stream_holder
                )
                if False:
                    print_metadata(crd, data_bits=dbits, encoded_bits=ebits)
            elif self._target.tensor_format.name == "Structured2:4":
                if fast_result is None:
                    raise NotImplementedError("Cannot construct binary 2:4 on slow path")
            else:
                raise NotImplementedError(f"Cannot construct binary format for {self._target.tensor_format.name}")

    def _visit(self, dims, val):
        if val == 0:
            return  # drop zeros (e.g. from dense or padding)
        pos = self._pos
        self._pos += 1
        self._indices[:, pos] = dims[:]
        self._values[pos] = val
