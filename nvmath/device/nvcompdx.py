# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["Compressor", "compile_compressor_execute", "get_compressor_universal_fatbin"]

from collections.abc import Sequence
from functools import cached_property
from typing import Any

import numpy as np

from nvmath.bindings import mathdx
from nvmath.internal.utils import docstring_decorator

from .common import (
    SHARED_DEVICE_DOCSTRINGS,
    check_code_type,
    parse_code_type,
    parse_sm,
)
from .common_backend import get_isa_version, get_lto
from .common_cuda import Code, ComputeCapability, Dim3
from .nvcompdx_backend import (
    ALGORITHM_DATA_TYPES,
    NVCOMPDX_MAX_UNCOMP_CHUNK_SIZE,
    NVCOMPDX_MIN_CTK_MAJOR,
    NVCOMPDX_MIN_LIBMATHDX_VERSION,
    NVCOMPDX_MIN_SUPPORTED_CC,
    SUPPORTED_EXECUTIONS,
    check_nvcompdx_support,
    generate_code,
    generate_compressor,
    get_int_trait,
    get_int_traits,
    get_str_trait,
    get_universal_fatbin,
    validate,
)


def _literals(values) -> str:
    return ", ".join(f"``'{v}'``" for v in values)


def _data_types(algorithm: str) -> str:
    return ", ".join(f"``numpy.{t.__name__}``" for t in ALGORITHM_DATA_TYPES[algorithm])


NVCOMPDX_DOCSTRING = SHARED_DEVICE_DOCSTRINGS.copy()
NVCOMPDX_DOCSTRING.update(
    {
        "algorithm": f"""\
A string specifying the compression algorithm, can be {_literals(ALGORITHM_DATA_TYPES)}.""".replace("\n", " "),
        #
        "data_type": f"""\
The type of the uncompressed data specified as a numpy dtype. ``'lz4'`` supports {_data_types("lz4")};
``'ans'`` supports {_data_types("ans")}.""".replace("\n", " "),
        #
        "direction": """\
A string specifying the direction, can be ``'compress'`` or ``'decompress'``.""".replace("\n", " "),
        #
        "execution": f"""\
A string specifying the execution method, can be {_literals(SUPPORTED_EXECUTIONS)}.""".replace("\n", " "),
        #
        "max_uncomp_chunk_size": f"""\
The maximum size of an uncompressed chunk in bytes. Required for compression, optional for decompression. Must
be in the range ``[data_type itemsize, {NVCOMPDX_MAX_UNCOMP_CHUNK_SIZE}]``.""".replace("\n", " "),
        #
        "block_dim": """\
The block dimensions the device function is executed with, as a sequence of 1 to 3 positive integers with at least
32 threads in total. Only valid for ``'Block'`` execution and mutually exclusive with ``block_warp``.""".replace("\n", " "),
        #
        "block_warp": """\
A ``(num_warps, complete)`` pair describing the block by its number of participating warps. If ``complete`` is
``True`` the block must consist of exactly ``num_warps`` warps, otherwise it may contain more. Only valid for
``'Block'`` execution and mutually exclusive with ``block_dim``.""".replace("\n", " "),
        #
        "algorithm_values": _literals(ALGORITHM_DATA_TYPES),
        "execution_values": _literals(SUPPORTED_EXECUTIONS),
        #
        "min_libmathdx_version": ".".join(map(str, NVCOMPDX_MIN_LIBMATHDX_VERSION)),
        "min_ctk_major": str(NVCOMPDX_MIN_CTK_MAJOR),
    }
)


@docstring_decorator(NVCOMPDX_DOCSTRING, skip_missing=False)
class Compressor:
    """
    A class that encapsulates an nvCOMPDx compression or decompression device function.

    Args:
        algorithm (str): {algorithm}

        data_type (type[np.number]): {data_type}

        direction (str): {direction}

        execution (str): {execution}

        max_uncomp_chunk_size (int): {max_uncomp_chunk_size}

        sm (ComputeCapability): {sm}

        block_dim (Sequence[int]): {block_dim}

        block_warp (tuple[int, bool]): {block_warp}

    .. note::
        nvCOMPDx is supported only with CUDA {min_ctk_major} and requires libmathdx
        {min_libmathdx_version} or newer.

    .. note::
        Exactly one of ``block_dim`` or ``block_warp`` must be provided for ``'Block'``
        execution. Neither can be provided for ``'Warp'`` execution.

    .. seealso::
        The attributes of this class provide a 1:1 mapping with the CUDA C++ nvCOMPDx APIs.
        For further details, please refer to :nvcompdx_doc:`nvCOMPDx documentation
        <index.html>`.
    """

    # Sections of the attributes in the API reference, mirroring the nvCOMPDx traits
    # (https://docs.nvidia.com/cuda/nvcompdx/api/traits.html) and other methods
    # (https://docs.nvidia.com/cuda/nvcompdx/api/methods_other.html); see
    # docs/sphinx/_ext/attribute_groups.py.
    _doc_attribute_groups = (
        ("Description traits", ("direction", "algorithm", "data_type", "max_uncomp_chunk_size", "sm")),
        ("Execution traits", ("execution", "block_dim", "block_warp")),
        (
            "Other methods",
            (
                "max_comp_chunk_size",
                "shmem_size_group",
                "tmp_size_group",
                "shmem_alignment",
                "tmp_alignment",
                "input_alignment",
                "output_alignment",
            ),
        ),
    )

    def __init__(
        self,
        algorithm: str,
        data_type: Any,
        direction: str,
        execution: str,
        *,
        max_uncomp_chunk_size: int | None = None,
        sm: ComputeCapability | int | None = None,
        block_dim: Sequence[int] | None = None,
        block_warp: tuple[int, bool] | None = None,
    ):
        check_nvcompdx_support()

        sm = parse_sm(sm)

        validate(
            algorithm=algorithm,
            data_type=data_type,
            direction=direction,
            execution=execution,
            max_uncomp_chunk_size=max_uncomp_chunk_size,
            sm=sm,
            block_dim=block_dim,
            block_warp=block_warp,
        )

        self._algorithm = algorithm
        self._data_type = np.dtype(data_type).type
        self._direction = direction
        self._execution = execution
        self._max_uncomp_chunk_size = None if max_uncomp_chunk_size is None else int(max_uncomp_chunk_size)
        self._sm = sm
        self._block_dim = None if block_dim is None else Dim3(*(int(d) for d in block_dim))
        self._block_warp = None if block_warp is None else (int(block_warp[0]), bool(block_warp[1]))

    @property
    def algorithm(self) -> str:
        """The compression algorithm, one of {algorithm_values}."""
        return self._algorithm

    @property
    def data_type(self) -> type[np.number]:
        """The type of the uncompressed data."""
        return self._data_type

    @property
    def direction(self) -> str:
        """The direction of the operation, ``'compress'`` or ``'decompress'``."""
        return self._direction

    @property
    def execution(self) -> str:
        """The execution method, one of {execution_values}."""
        return self._execution

    @property
    def max_uncomp_chunk_size(self) -> int | None:
        """
        The maximum size of an uncompressed chunk in bytes. ``None`` if not provided, which
        is allowed only for decompression; see the ``max_uncomp_chunk_size`` argument of
        :class:`Compressor`.
        """
        return self._max_uncomp_chunk_size

    @property
    def sm(self) -> ComputeCapability:
        """The target compute capability."""
        return self._sm

    @property
    def block_dim(self) -> Dim3 | None:
        """
        The block dimensions, if the block is described with ``block_dim``. ``None`` for
        ``'Warp'`` execution or when the block is described with ``block_warp``.
        """
        return self._block_dim

    @cached_property
    def _traits(self):
        return _CompressorTraits(self)

    @property
    def block_warp(self) -> tuple[int, bool] | None:
        """
        The ``(num_warps, complete)`` block configuration for ``'Block'`` execution, derived
        from ``block_dim`` if the block is described with it. ``None`` for ``'Warp'``
        execution; see the ``block_warp`` argument of :class:`Compressor`.
        """
        return self._traits.block_warp

    #
    # Traits
    #

    @property
    def shmem_size_group(self) -> int:
        """
        The size in bytes of the shared memory scratch buffer required by one group
        (warp or block, depending on the execution).
        """
        return self._traits.shmem_size_group

    @property
    def tmp_size_group(self) -> int:
        """
        The size in bytes of the global memory scratch buffer required by one group
        (warp or block, depending on the execution).
        """
        return self._traits.tmp_size_group

    @property
    def max_comp_chunk_size(self) -> int:
        """
        The maximum size in bytes of a compressed chunk. Only available for compression.
        """
        if self._direction != "compress":
            raise ValueError("max_comp_chunk_size is only available for direction 'compress'")
        return self._traits.max_comp_chunk_size

    @property
    def shmem_alignment(self) -> int:
        """The alignment in bytes required for the shared memory scratch buffer."""
        return self._traits.shmem_alignment

    @property
    def tmp_alignment(self) -> int:
        """The alignment in bytes required for the global memory scratch buffer."""
        return self._traits.tmp_alignment

    @property
    def input_alignment(self) -> int:
        """The alignment in bytes required for the input buffer."""
        return self._traits.input_alignment

    @property
    def output_alignment(self) -> int:
        """The alignment in bytes required for the output buffer."""
        return self._traits.output_alignment

    def execute(
        self,
        input: Any,
        output: Any,
        input_size: Any,
        output_size: Any,
        shmem: Any = None,
        tmp: Any = None,
    ) -> None:
        """
        Compresses or decompresses a single chunk. It maps to the :nvcompdx_doc:`nvCOMPDx
        C++ execute method <api/methods.html#the-execute-method>` and must be called by all
        threads of the warp or block, depending on the execution.

        Args:
            input: The input chunk (``const void*`` in C++).

            output: The output chunk (``void*`` in C++). For decompression it may be
                ``None`` to only retrieve the decompressed size.

            input_size (int): The size of the input chunk in bytes (``unsigned long long``
                in C++).

            output_size: A 64-bit unsigned integer buffer whose first element receives
                the size of the output chunk in bytes (``unsigned long long*`` in C++).

            shmem: The shared memory scratch buffer (``unsigned char*`` in C++), of at
                least :attr:`shmem_size_group` bytes. Defaults to ``None`` (``nullptr``),
                which is allowed only if :attr:`shmem_size_group` is zero.

            tmp: The global memory scratch buffer (``unsigned char*`` in C++), of at least
                :attr:`tmp_size_group` bytes. Defaults to ``None`` (``nullptr``), which is
                allowed only if :attr:`tmp_size_group` is zero.

        .. note::
            The output size is written by the first thread of the warp or block only.
            Synchronize the warp or block before other threads read it, or before the
            output chunk is used.
        """
        raise RuntimeError("execute should not be called directly outside of a jitted kernel.")

    #
    # Private implementations
    #

    @property
    def _descriptor(self) -> int:
        return _generate(self).descriptor


def _generate(compressor: Compressor):
    return generate_compressor(
        algorithm=compressor._algorithm,
        data_type=compressor._data_type,
        direction=compressor._direction,
        execution=compressor._execution,
        max_uncomp_chunk_size=compressor._max_uncomp_chunk_size,
        sm=compressor._sm,
        block_dim=compressor._block_dim,
        block_warp=compressor._block_warp,
    )


class _CompressorTraits:
    def __init__(self, compressor: Compressor):
        h = _generate(compressor).descriptor

        self.shmem_size_group = get_int_trait(h, mathdx.NvcompdxTraitType.SHMEM_SIZE_GROUP)
        self.tmp_size_group = get_int_trait(h, mathdx.NvcompdxTraitType.TMP_SIZE_GROUP)
        self.shmem_alignment = get_int_trait(h, mathdx.NvcompdxTraitType.SHMEM_ALIGNMENT)
        self.tmp_alignment = get_int_trait(h, mathdx.NvcompdxTraitType.TMP_ALIGNMENT)
        self.input_alignment = get_int_trait(h, mathdx.NvcompdxTraitType.INPUT_ALIGNMENT)
        self.output_alignment = get_int_trait(h, mathdx.NvcompdxTraitType.OUTPUT_ALIGNMENT)

        self.max_comp_chunk_size: int | None = None
        if compressor.direction == "compress":
            self.max_comp_chunk_size = get_int_trait(h, mathdx.NvcompdxTraitType.MAX_COMP_CHUNK_SIZE)

        self.block_warp: tuple[int, bool] | None = None
        if compressor.execution == "Block":
            num_warps, complete = get_int_traits(h, mathdx.NvcompdxTraitType.BLOCK_WARP, 2)
            self.block_warp = (num_warps, complete == mathdx.NvcompdxBlockWarpCompleteness.COMPLETE)


@docstring_decorator(NVCOMPDX_DOCSTRING, skip_missing=False)
def compile_compressor_execute(
    compressor: Compressor,
    code_type: Any,
) -> tuple[Code, str]:
    """
    Compiles the device function that compresses or decompresses a chunk of data, depending
    on the direction of the :class:`Compressor`, to LTO-IR for the given code type.

    The device function wraps the :nvcompdx_doc:`nvCOMPDx C++ execute method
    <api/methods.html#the-execute-method>`. Its signature for both directions is
    ``void symbol(const void* input, void* output, const unsigned long long* input_size,
    unsigned long long* output_size, unsigned char* shmem, unsigned char* tmp)``.

    Args:
        compressor (Compressor): The compressor to compile.

        code_type (CodeType): {code_type}

    Returns:
        A tuple with the :class:`Code` object and the name of the device function symbol.

    .. note::
        The LTO-IR calls into pre-compiled nvCOMPDx algorithm implementations. Link it
        together with the fatbin returned by :func:`get_compressor_universal_fatbin`.
    """
    code_type = parse_code_type(code_type)
    check_code_type(code_type, "nvCOMPDx")
    if code_type.cc < NVCOMPDX_MIN_SUPPORTED_CC:
        raise RuntimeError(
            f"Minimum compute capability {NVCOMPDX_MIN_SUPPORTED_CC} is required by nvCOMPDx, got {code_type.cc}"
        )

    h = compressor._descriptor

    code = generate_code(h, code_type.cc)

    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)
    symbol = get_str_trait(h, mathdx.NvcompdxTraitType.SYMBOL_NAME)

    return Code(code_type, isa_version, lto_fn), symbol


def get_compressor_universal_fatbin() -> bytes:
    """
    Return the universal nvCOMPDx fatbin.

    The LTO-IR generated by :func:`compile_compressor_execute` calls into pre-compiled
    algorithm implementations (LZ4, ANS, ...) that libmathdx ships in this fatbin, so a
    third-party compiler must link the fatbin together with the LTO-IR. The fatbin is the
    same for every :class:`Compressor`, so it needs to be linked only once per program.

    Returns:
        The fatbin as ``bytes``.

    Example::

        comp = Compressor("lz4", np.uint8, "compress", "Warp", max_uncomp_chunk_size=65536)
        code, symbol = compile_compressor_execute(comp, code_type=current_device_lto())
        # Link both with the third-party compiler or linker (e.g. nvJitLink).
        link_inputs = [code.data, get_compressor_universal_fatbin()]
    """
    check_nvcompdx_support()
    return get_universal_fatbin()
