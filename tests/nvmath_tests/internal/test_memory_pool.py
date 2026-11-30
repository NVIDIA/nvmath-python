# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Guards for nvmath.internal.memory pool helpers that skip resources without a handle."""

from nvmath.internal import memory as mem


class _SynchronousLikeResource:
    """Stand-in for cuda.core SynchronousMemoryResource: no ``.handle``."""


def test_free_reserved_memory_skips_resources_without_handle(monkeypatch):
    monkeypatch.setattr(mem._thread_local, "mem_resources", [_SynchronousLikeResource()], raising=False)
    mem.free_reserved_memory()
    mem.free_reserved_memory(sync=False)
