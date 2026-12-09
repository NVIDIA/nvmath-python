# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["FFT", "compile_fft_execute"]
from functools import cached_property
from typing import Any

import numpy as np

from nvmath.bindings import mathdx
from nvmath.internal.utils import docstring_decorator

from ._deprecated import deprecated
from .common import (
    SHARED_DEVICE_DOCSTRINGS,
    check_code_type,
    parse_code_type,
    parse_sm,
)
from .common_backend import MATHDX_TYPES_TO_NP, get_isa_version, get_lto
from .common_cuda import (
    Code,
    ComputeCapability,
    Dim3,
)
from .cufftdx_backend import (
    generate_code,
    generate_FFT,
    get_data_type_trait,
    get_int_trait,
    get_int_traits,
    get_knobs,
    get_str_trait,
    validate,
    validate_execute_api,
)
from .types import Complex, Vector

CUFFTDX_DATABASE = None

FFTDX_DOCSTRING = SHARED_DEVICE_DOCSTRINGS.copy()
FFTDX_DOCSTRING.update(
    {
        "size": """\
The size of the FFT to calculate.""".replace("\n", " "),
        #
        "fft_type": """\
A string specifying the type of FFT operation, can be ``'c2c'``, ``'c2r'`` or ``'r2c'``.""".replace("\n", " "),
        #
        "direction": """\
A string specifying the direction of FFT, can be ``'forward'`` or ``'inverse'``. Required for ``'c2c'`` FFTs. If not
provided, will be ``'forward'`` for real-to-complex FFTs and ``'inverse'`` for complex-to-real FFTs.""".replace("\n", " "),
        #
        "ffts_per_block": """\
The number of FFTs calculated per CUDA block, optional. The default is 1. Alternatively, if provided as ``'suggested'``,
will be set to a suggested value.""".replace("\n", " "),
        #
        "elements_per_thread": """\
The number of elements per thread, optional. If not provided, the default value selected by cuFFTDx is used.
Alternatively, if provided as ``'suggested'``, will be set to a suggested value.""".replace("\n", " "),
        #
        "real_fft_options": """\
A dictionary specifying the options for real FFT operation, optional.""".replace("\n", " "),
    }
)


@docstring_decorator(FFTDX_DOCSTRING, skip_missing=False)
class FFT:
    """
    A class that encapsulates an FFT device function. Optional knobs (such as
    ``ffts_per_block`` or ``elements_per_thread``) can be set to ``'suggested'`` to use the
    values suggested by cuFFTDx for performance.

    .. versionchanged:: 0.7.0
        ``FFT`` has replaced ``FFTOptions`` and ``FFTOptionsComplete``.

    Args:
        size (int): {size}

        precision (type[np.floating]): {precision}

        fft_type (str): {fft_type}

        execution (str): {execution}

        sm (ComputeCapability): {sm}

        direction (str): {direction}

        ffts_per_block (int | Literal["suggested"]): {ffts_per_block}

        elements_per_thread (int | Literal["suggested"]): {elements_per_thread}

        real_fft_options (dict): {real_fft_options} The dictionary must contain both of
            these keys:

            - ``'complex_layout'``, currently supports ``'natural'``, ``'packed'``, and
              ``'full'``.
            - ``'real_mode'``, currently supports ``'normal'`` and ``'folded'``.

    .. seealso::
        The attributes of this class provide a 1:1 mapping with the CUDA C++ cuFFTDx APIs.
        For further details, please refer to :cufftdx_doc:`cuFFTDx documentation
        <index.html>`.
    """

    # Sections of the attributes in the API reference, mirroring the cuFFTDx traits
    # (https://docs.nvidia.com/cuda/cufftdx/api/traits.html).
    _doc_attribute_groups = (
        ("Description traits", ("size", "fft_type", "direction", "precision", "real_fft_options")),
        (
            "Execution traits",
            (
                "execution",
                "value_type",
                "input_type",
                "output_type",
                "implicit_type_batching",
                "elements_per_thread",
                "storage_size",
                "stride",
                "ffts_per_block",
                "shared_memory_size",
                "block_dim",
            ),
        ),
        ("Other traits", ("sm",)),
    )

    def __init__(
        self,
        size: int,
        precision,
        fft_type: str,
        execution: str,
        *,
        sm: ComputeCapability | int | None = None,
        direction: str | None = None,
        ffts_per_block=None,
        elements_per_thread=None,
        real_fft_options: dict[str, str] | None = None,
    ):
        sm = parse_sm(sm)

        #
        # Check that the knobs are, individually, valid
        #

        validate(
            size=size,
            precision=precision,
            fft_type=fft_type,
            sm=sm,
            execution=execution,
            direction=direction,
            ffts_per_block=ffts_per_block,
            elements_per_thread=elements_per_thread,
            real_fft_options=real_fft_options,
        )

        if direction is None and fft_type == "r2c":
            direction = "forward"
        elif direction is None and fft_type == "c2r":
            direction = "inverse"

        #
        # Traits set by input
        #

        self._precision = precision
        self._fft_type = fft_type
        self._direction = direction
        self._size = size
        self._execution = execution
        self._ffts_per_block = ffts_per_block
        self._elements_per_thread = elements_per_thread
        self._real_fft_options = real_fft_options
        self._sm = sm

        #
        # Update suggested traits
        #

        if elements_per_thread == "suggested":
            self._elements_per_thread = self._suggested_elements_per_thread

        if ffts_per_block == "suggested":
            self._ffts_per_block = self._suggested_ffts_per_block

    @cached_property
    def _traits(self):
        return _FFTTraits(self)

    @property
    def elements_per_thread(self) -> int:
        """
        The number of FFT elements each thread computes. Resolved by cuFFTDx if not
        provided; see the ``elements_per_thread`` argument of :class:`FFT`.
        """
        if self._elements_per_thread is None:
            return self._traits.elements_per_thread
        return self._elements_per_thread

    @property
    def precision(self) -> type[np.floating]:
        """The floating-point precision of the FFT."""
        return self._precision

    @property
    def ffts_per_block(self) -> int | None:
        """
        The number of FFTs computed per CUDA block. ``None`` for ``'Thread'``
        execution; see the ``ffts_per_block`` argument of :class:`FFT`.
        """
        if self._ffts_per_block is None:
            return self._traits.ffts_per_block
        return self._ffts_per_block

    @property
    def fft_type(self) -> str:
        """The type of the FFT, one of ``'c2c'``, ``'c2r'`` or ``'r2c'``."""
        return self._fft_type

    @property
    def direction(self) -> str | None:
        """The direction of the FFT, ``'forward'`` or ``'inverse'``."""
        return self._direction

    @property
    def size(self) -> int:
        """The size of the FFT."""
        return self._size

    @property
    def execution(self) -> str:
        """The execution method of the FFT, ``'Block'`` or ``'Thread'``."""
        return self._execution

    @property
    def real_fft_options(self) -> dict[str, str] | None:
        """
        The complex layout and real mode of a real FFT; see the ``real_fft_options``
        argument of :class:`FFT`.
        """
        return self._real_fft_options

    @property
    def sm(self) -> ComputeCapability:
        """The target compute capability of the FFT."""
        return self._sm

    #
    # Extensions
    #

    def valid(self, *knobs: str) -> list[tuple[int, ...]]:
        """
        Return the valid values of the given knobs for this FFT.

        Args:
            knobs (str): The knobs to query, the arguments ``ffts_per_block`` and
                ``elements_per_thread`` of this class.

        Returns:
            A list of tuples, one per valid combination, with one value per knob in the
            order given.
        """
        if not (set(knobs) <= {"ffts_per_block", "elements_per_thread"}):
            raise ValueError(f"Unsupported knob. Only valid knobs are ffts_per_block and elements_per_thread but got {knobs}")

        return self._get_knobs(*knobs)

    @property
    def value_type(self) -> Complex | Vector:
        """The type of the values the FFT computes on."""
        return self._traits.value_type

    @property
    def input_type(self) -> type[np.floating] | Complex | Vector:
        """The type of the input values."""
        return self._traits.input_type

    @property
    def output_type(self) -> type[np.floating] | Complex | Vector:
        """The type of the output values."""
        return self._traits.output_type

    @property
    def storage_size(self) -> int:
        """The number of :attr:`value_type` elements each thread holds in registers."""
        return self._traits.storage_size

    @property
    def shared_memory_size(self) -> int | None:
        """
        The shared memory size in bytes the FFT needs. ``None`` for ``'Thread'``
        execution.
        """
        return self._traits.shared_memory_size

    @property
    def stride(self) -> int:
        """The stride between the elements a thread holds."""
        return self._traits.stride

    @property
    def block_dim(self) -> Dim3 | None:
        """
        The CUDA block dimensions the FFT runs with. ``None`` for ``'Thread'``
        execution.
        """
        return self._traits.block_dim

    @property
    def implicit_type_batching(self) -> int:
        """The number of FFTs computed together in one :attr:`value_type` value."""
        return self._traits.implicit_type_batching

    @property
    @deprecated("FFT.extensions is deprecated and will be removed in future versions. It was never implemented.")
    def extensions(self):
        """
        Not supported; accessing it raises :class:`NotImplementedError`.

        .. deprecated:: 1.1.0
            Unused placeholder for the Numba ``extensions`` argument, never implemented.
        """
        raise NotImplementedError("Extensions not supported yet")

    def execute(*args) -> None:
        """
        Executes the FFT. It maps to the :cufftdx_doc:`cuFFTDx C++ execute method
        <api/methods.html>` and can be called only inside a kernel.

        It has two forms:

        - ``execute(thread_data)``: ``'Thread'`` execution with the data in registers,
          or ``'Block'`` execution with the data in shared memory.
        - ``execute(thread_data, smem)``: ``'Block'`` execution with the data in
          registers and ``smem`` as the shared memory workspace of
          :attr:`shared_memory_size` bytes.

        Args:
            thread_data: The FFT data, an array of :attr:`value_type` values.

            smem: The shared memory workspace, an array of :attr:`value_type` values.
        """
        raise RuntimeError("execute should not be called directly outside of a jitted kernel.")

    #
    # Private implementations
    #

    def _suggested(self, what):
        # Generate full PTX
        h = generate_FFT(
            size=self._size,
            precision=self._precision,
            fft_type=self._fft_type,
            direction=self._direction,
            ffts_per_block=(None if self._ffts_per_block == "suggested" else self._ffts_per_block),
            elements_per_thread=(None if self._elements_per_thread == "suggested" else self._elements_per_thread),
            real_fft_options=frozenset(self._real_fft_options.items()) if self._real_fft_options else None,
            sm=self._sm,
            execution=self._execution,
        )

        if what == "elements_per_thread":
            return get_int_trait(h.descriptor, mathdx.CufftdxTraitType.ELEMENTS_PER_THREAD)

        if what == "suggested_ffts_per_block":
            return get_int_trait(h.descriptor, mathdx.CufftdxTraitType.SUGGESTED_FFTS_PER_BLOCK)

        raise Exception(f"Unknown suggested option '{what}'")

    @cached_property
    def _suggested_ffts_per_block(self):
        return self._suggested("suggested_ffts_per_block")

    @cached_property
    def _suggested_elements_per_thread(self):
        return self._suggested("elements_per_thread")

    def _get_knobs(self, *knobs):
        if not (set(knobs) <= {"ffts_per_block", "elements_per_thread"}):
            raise ValueError(f"Unsupported knob. Only valid knobs are ffts_per_block and elements_per_thread but got {knobs}")

        h = generate_FFT(
            size=self._size,
            precision=self._precision,
            fft_type=self._fft_type,
            direction=self._direction,
            ffts_per_block=self._ffts_per_block,
            elements_per_thread=self._elements_per_thread,
            real_fft_options=frozenset(self._real_fft_options.items()) if self._real_fft_options else None,
            sm=self._sm,
            execution=self._execution,
        )

        return get_knobs(h.descriptor, knobs)


class _FFTTraits:
    def __init__(self, FFT: FFT):
        h = generate_FFT(
            size=FFT._size,
            precision=FFT._precision,
            fft_type=FFT._fft_type,
            direction=FFT._direction,
            sm=FFT._sm,
            execution=FFT._execution,
            ffts_per_block=FFT._ffts_per_block if FFT._execution == "Block" else None,
            elements_per_thread=FFT._elements_per_thread if FFT._execution == "Block" else None,
            real_fft_options=frozenset(FFT._real_fft_options.items()) if FFT._real_fft_options else None,
        ).descriptor

        self.value_type = MATHDX_TYPES_TO_NP[get_data_type_trait(h, mathdx.CufftdxTraitType.VALUE_TYPE)]
        self.input_type = MATHDX_TYPES_TO_NP[get_data_type_trait(h, mathdx.CufftdxTraitType.INPUT_TYPE)]
        self.output_type = MATHDX_TYPES_TO_NP[get_data_type_trait(h, mathdx.CufftdxTraitType.OUTPUT_TYPE)]

        self.storage_size = get_int_trait(h, mathdx.CufftdxTraitType.STORAGE_SIZE)
        self.stride = get_int_trait(h, mathdx.CufftdxTraitType.STRIDE)
        self.elements_per_thread = get_int_trait(h, mathdx.CufftdxTraitType.ELEMENTS_PER_THREAD)
        self.implicit_type_batching = get_int_trait(h, mathdx.CufftdxTraitType.IMPLICIT_TYPE_BATCHING)

        if FFT.execution == "Block":
            self.block_dim: Dim3 | None = Dim3(*get_int_traits(h, mathdx.CufftdxTraitType.BLOCK_DIM, 3))
            self.shared_memory_size: int | None = get_int_trait(h, mathdx.CufftdxTraitType.SHARED_MEMORY_SIZE)
            self.ffts_per_block: int | None = get_int_trait(h, mathdx.CufftdxTraitType.FFTS_PER_BLOCK)
        else:
            self.block_dim = None
            self.shared_memory_size = None
            self.ffts_per_block = None


def compile_fft_execute(
    fft: FFT,
    code_type: Any,
    execute_api: str | None = None,
) -> tuple[Code, str]:
    """
    Compiles the device function that executes the FFT to LTO-IR for the given code type.

    The device function wraps the :cufftdx_doc:`cuFFTDx C++ execute method
    <api/methods.html>`. ``T`` is the C++ type of :attr:`FFT.value_type`. It takes the FFT
    data, and a shared memory workspace only for ``'Block'`` execution with
    ``execute_api='register_memory'``:

    - ``void symbol(T* thread_data, void* smem)``: ``'Block'`` execution with
      ``execute_api='register_memory'``, the data in registers and ``smem`` as the
      workspace of :attr:`FFT.shared_memory_size` bytes.
    - ``void symbol(T* data)``: ``'Thread'`` execution with the data in registers, or
      ``execute_api='shared_memory'`` with the data in shared memory.

    Args:
        fft (FFT): The FFT device function to compile.

        code_type (CodeType): The target code type, an instance of
            :py:class:`nvmath.device.CodeType` or a compatible 2-tuple.

        execute_api (str, optional): The execute API, ``'register_memory'`` or
            ``'shared_memory'``. Supported only with ``'Block'`` execution, where it
            defaults to ``'register_memory'``.

    Returns:
        A tuple of the compiled :py:class:`nvmath.device.Code` and the ``extern "C"``
        symbol name of the device function.
    """
    code_type = parse_code_type(code_type)
    check_code_type(code_type, "cuFFTDx")
    validate_execute_api(fft.execution, execute_api)

    h = generate_FFT(
        size=fft._size,
        precision=fft._precision,
        fft_type=fft._fft_type,
        direction=fft._direction,
        sm=fft._sm,
        execution=fft._execution,
        ffts_per_block=fft._ffts_per_block if fft._execution == "Block" else None,
        elements_per_thread=fft._elements_per_thread if fft._execution == "Block" else None,
        real_fft_options=frozenset(fft._real_fft_options.items()) if fft._real_fft_options else None,
        execute_api=execute_api,
    ).descriptor

    code = generate_code(h, code_type.cc)

    # Compile
    lto_fn = get_lto(code.descriptor)
    isa_version = get_isa_version(code.descriptor)

    symbol = get_str_trait(h, mathdx.CufftdxTraitType.SYMBOL_NAME)

    return Code(code_type, isa_version, lto_fn), symbol
