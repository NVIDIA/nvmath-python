# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
CPU LZ4 block compression and decompression for the nvCOMPDx GPU/CPU interoperability
examples.

nvCOMPDx produces and consumes raw LZ4 blocks (no frame header). The ``lz4`` Python package
(``pip install lz4``) is used when it is installed. Otherwise a small, slow, pure Python
implementation of the LZ4 block format is used, so the examples run without extra
dependencies.
"""

try:
    import lz4.block as _lz4_block  # type: ignore[import-not-found]
except ImportError:
    _lz4_block = None

MIN_MATCH = 4
# The last match must start at least 12 bytes before the end of the block, and the last
# 5 bytes are always literals (see the LZ4 block format specification).
MF_LIMIT = 12
LAST_LITERALS = 5
MAX_OFFSET = 65535


def implementation() -> str:
    return "python-lz4" if _lz4_block is not None else "pure Python"


def compress_bound(size: int) -> int:
    """Maximum size of an LZ4 block for ``size`` bytes of input (``LZ4_compressBound``)."""
    return size + size // 255 + 16


def compress(data: bytes) -> bytes:
    """Compress ``data`` into a raw LZ4 block."""
    if _lz4_block is not None:
        return _lz4_block.compress(data, mode="high_compression", compression=12, store_size=False)
    return _compress_python(data)


def decompress(block: bytes, uncompressed_size: int) -> bytes:
    """Decompress a raw LZ4 block of ``uncompressed_size`` bytes."""
    if _lz4_block is not None:
        return _lz4_block.decompress(block, uncompressed_size=uncompressed_size)
    data = _decompress_python(block)
    if len(data) != uncompressed_size:
        raise ValueError(f"LZ4 block decompressed to {len(data)} bytes, expected {uncompressed_size}")
    return data


def _write_length(out: bytearray, length: int) -> None:
    while length >= 255:
        out.append(255)
        length -= 255
    out.append(length)


def _write_sequence(out: bytearray, literals: bytes, offset: int = 0, match_length: int = 0) -> None:
    literal_length = len(literals)
    match_code = match_length - MIN_MATCH if match_length else 0
    out.append((min(literal_length, 15) << 4) | min(match_code, 15))
    if literal_length >= 15:
        _write_length(out, literal_length - 15)
    out += literals
    if match_length:
        out += offset.to_bytes(2, "little")
        if match_code >= 15:
            _write_length(out, match_code - 15)


def _compress_python(data: bytes) -> bytes:
    """Greedy LZ4 compression, remembering the last position of every 4-byte sequence."""
    n = len(data)
    out = bytearray()
    positions: dict[bytes, int] = {}
    anchor = 0
    i = 0
    while i < n - MF_LIMIT:
        key = data[i : i + MIN_MATCH]
        candidate = positions.get(key)
        positions[key] = i
        if candidate is None or i - candidate > MAX_OFFSET:
            i += 1
            continue
        match_length = MIN_MATCH
        max_length = n - LAST_LITERALS - i
        while match_length < max_length and data[candidate + match_length] == data[i + match_length]:
            match_length += 1
        _write_sequence(out, data[anchor:i], i - candidate, match_length)
        i += match_length
        anchor = i
    _write_sequence(out, data[anchor:])
    return bytes(out)


def _read_length(block: bytes, i: int, length: int) -> tuple[int, int]:
    if length == 15:
        while True:
            byte = block[i]
            i += 1
            length += byte
            if byte != 255:
                break
    return length, i


def _decompress_python(block: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(block):
        token = block[i]
        i += 1
        literal_length, i = _read_length(block, i, token >> 4)
        out += block[i : i + literal_length]
        i += literal_length
        if i >= len(block):
            break  # The last sequence has literals only.
        offset = int.from_bytes(block[i : i + 2], "little")
        i += 2
        match_length, i = _read_length(block, i, token & 15)
        match_length += MIN_MATCH
        start = len(out) - offset
        if offset == 0 or start < 0:
            raise ValueError("Invalid LZ4 block: bad match offset")
        # Copy byte by byte: the match may overlap the bytes it produces.
        for k in range(match_length):
            out.append(out[start + k])
    return bytes(out)
