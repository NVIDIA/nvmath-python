# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Interface to Torch operations.
"""

__all__ = ["TorchPackage"]

import threading

import torch

from .package_ifc import Package

_TORCH_VERSION = tuple(int(p) for p in torch.__version__.split(".")[:2])

# Goal: return the raw ``cudaStream_t`` int for the current stream on a
# given device. ``torch.cuda.current_stream(device=...).cuda_stream``
# does this but allocates a fresh ``torch.cuda.Stream`` Python wrapper
# just to read one ``int`` off it. As an alternative, torch's C
# bindings expose ``torch._C._cuda_getCurrentRawStream``, which returns
# the raw int directly. Being a private symbol it is not guaranteed
# on every torch build, so we guard with ``hasattr`` and fall back
# to the other path when absent.
# This is resolved once at import time, not per call.
if hasattr(torch._C, "_cuda_getCurrentRawStream"):
    _get_current_stream_ptr = torch._C._cuda_getCurrentRawStream
else:
    # Parameter is named ``device_id`` to match ``Package.get_current_stream_ptr``;
    # the ``# type: ignore[misc]`` silences mypy's redefinition warning, since
    # torch's typed signature for ``_cuda_getCurrentRawStream`` calls the
    # argument ``device`` rather than ``device_id``. The runtime call is
    # positional, so the name disagreement is purely a typing artifact.
    def _get_current_stream_ptr(device_id: int) -> int:  # type: ignore[misc]
        return torch.cuda.current_stream(device=device_id).cuda_stream


class _StreamContext(torch.cuda.StreamContext):
    """
    Drop-in ``torch.cuda.StreamContext`` that can be nested and shared across
    threads.

    ``torch.cuda.StreamContext`` saves the previous stream on the instance, so
    entering the same instance twice (nested, or from two threads) restores the
    wrong stream. This class saves it on a per-thread stack instead.

    It subclasses ``torch.cuda.StreamContext`` only to keep the type. It does not
    use any of the parent's attributes, which are torch internals, and its own
    attributes use ``__`` names so they cannot clash with the parent's.

    Limit: all instances on a thread share one stack, so they must exit in reverse
    order of entry. A ``with`` block paused by ``yield`` or ``await`` can break this
    order, and then each exit restores another context's stream. Closing a paused
    generator on another thread raises ``AttributeError``.
    """

    # One stack per thread of the streams to restore. ``with`` blocks on a thread
    # always exit in reverse order, so one stack serves all instances.
    __saved = threading.local()

    # NOTE:
    # In the future, to reject nested use of the same instance instead of supporting
    # it, track a depth per thread on the instance. It must be per thread, because
    # cached holders share one instance across threads and concurrent use is fine:
    #
    #   def __init__(self, stream):
    #       ...
    #       self.__depth = threading.local()
    #
    #   def __enter__(self):
    #       if getattr(self.__depth, "level", 0):
    #           raise RuntimeError("stream context entered again before exiting")
    #       self.__depth.level = 1
    #       ...
    #
    #   def __exit__(self, *exc):
    #       self.__depth.level = 0
    #       ...

    def __init__(self, stream: torch.cuda.Stream):
        super().__init__(stream)
        self.__stream = stream

    def __enter__(self):
        # Like torch, a None stream is a no-op.
        stream = self.__stream
        if stream is None:
            return
        # Like torch, save the current stream, and if ``stream`` is on another device,
        # that device's current stream too.
        prev = torch.cuda.current_stream()
        prev_on_target = None
        # Compare handles, not wrappers: wrappers made from a raw pointer get their own
        # stream id, so ``==`` is False for the same CUDA stream. Handles like 0 repeat
        # across devices, so compare the device too.
        # If ``stream`` is already current, skip the switch but still save ``prev``:
        # code in the block (e.g. a user allocator) may change the stream, and
        # __exit__ must restore it like torch does.
        if prev.cuda_stream != stream.cuda_stream or prev.device_index != stream.device_index:
            if prev.device_index != stream.device_index:
                prev_on_target = torch.cuda.current_stream(stream.device_index)
            torch.cuda.set_stream(stream)
        stack = getattr(_StreamContext.__saved, "stack", None)
        if stack is None:
            stack = _StreamContext.__saved.stack = []
        stack.append((prev, prev_on_target))

    def __exit__(self, *exc):
        if self.__stream is None:
            return
        prev, prev_on_target = _StreamContext.__saved.stack.pop()
        if prev_on_target is not None:
            torch.cuda.set_stream(prev_on_target)
        torch.cuda.set_stream(prev)


class TorchPackage(Package[torch.cuda.Stream]):
    @staticmethod
    def get_current_stream(device_id: int) -> torch.cuda.Stream:
        return torch.cuda.current_stream(device=device_id)

    @staticmethod
    def to_stream_pointer(stream: torch.cuda.Stream) -> int:
        return stream.cuda_stream

    # Same ``device`` vs ``device_id`` parameter-name disagreement as above:
    # torch's typed signature uses ``device``, but ``Package`` declares
    # ``device_id``. Runtime calls are positional, so this is type-only noise.
    get_current_stream_ptr = staticmethod(_get_current_stream_ptr)  # type: ignore[assignment]

    @staticmethod
    def to_stream_context(stream: torch.cuda.Stream) -> torch.cuda.StreamContext:
        return _StreamContext(stream)

    @staticmethod
    def create_external_stream(device_id: int, stream_ptr: int) -> torch.cuda.Stream:
        # Issue: ``torch.cuda.ExternalStream(0, ...)`` does not wrap handle
        # ``0x0`` (= the device default stream). Its C++ ctor treats
        # ``stream_ptr == 0`` as "no ptr supplied" and silently returns a
        # fresh pooled stream instead.
        #
        # Use ``torch.cuda.get_stream_from_external`` (first shipped in
        # torch 2.7), which routes through a different C++ path and faithfully
        # wraps any handle, including ``0x0``. On older torch we leave the
        # pre-existing buggy behavior in place.
        if _TORCH_VERSION >= (2, 7):
            return torch.cuda.get_stream_from_external(stream_ptr, device=device_id)
        return torch.cuda.ExternalStream(stream_ptr, device=device_id)
