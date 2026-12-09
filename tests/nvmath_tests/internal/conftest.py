# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for tests/nvmath_tests/internal/."""

import weakref

import pytest


@pytest.fixture
def np_empty_spy(monkeypatch):
    """Capture a weakref to every ndarray HostMemoryManager backs an allocation with.

    HostMemoryManager doesn't expose the backing array (it's captured by the finalizer
    closure, not stored anywhere public), so this is how tests prove a freed buffer's
    backing memory actually becomes collectable rather than just "looking freed"."""
    import nvmath._internal.workspace as workspace_module

    refs: list[weakref.ReferenceType] = []
    real_empty = workspace_module.np.empty

    def _spy(*args, **kwargs):
        arr = real_empty(*args, **kwargs)
        refs.append(weakref.ref(arr))
        return arr

    monkeypatch.setattr(workspace_module.np, "empty", _spy)
    return refs
