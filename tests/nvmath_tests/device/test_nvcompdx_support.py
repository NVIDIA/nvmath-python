# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Tests for the nvCOMPDx environment check. These run regardless of whether the
current environment supports nvCOMPDx (e.g. also on CUDA 12).
"""

import numpy as np
import pytest

from nvmath.device import Compressor, get_compressor_universal_fatbin, nvcompdx_backend
from nvmath.device.nvcompdx_backend import check_nvcompdx_support

from .helpers import has_nvcompdx_support


def make_compressor():
    return Compressor("lz4", np.uint8, "compress", "Warp", max_uncomp_chunk_size=1 << 16, sm=80)


@pytest.fixture
def clear_support_cache():
    check_nvcompdx_support.cache_clear()
    yield
    check_nvcompdx_support.cache_clear()


@pytest.mark.parametrize(
    "libmathdx_version, ctk_version",
    [
        ((0, 3, 1), (12, 9, 0)),  # cu12
        ((0, 4, 2), (12, 9, 0)),  # CUDA 12 toolkit
        ((0, 4, 1), (13, 0, 0)),  # libmathdx too old
        ((0, 3, 1), (13, 0, 0)),
    ],
)
def test_unsupported_environment(monkeypatch, clear_support_cache, libmathdx_version, ctk_version):
    monkeypatch.setattr(nvcompdx_backend, "get_libmathdx_version", lambda: libmathdx_version)
    monkeypatch.setattr(nvcompdx_backend, "get_nvrtc_version", lambda: ctk_version)

    with pytest.raises(RuntimeError, match=r"only with CUDA 13 and libmathdx >= 0\.4\.2"):
        make_compressor()
    with pytest.raises(RuntimeError, match=r"only with CUDA 13 and libmathdx >= 0\.4\.2"):
        get_compressor_universal_fatbin()


@pytest.mark.parametrize(
    "libmathdx_version, ctk_version",
    [
        ((0, 4, 2), (13, 0, 0)),
        ((0, 5, 0), (13, 2, 0)),
    ],
)
def test_supported_environment(monkeypatch, clear_support_cache, libmathdx_version, ctk_version):
    monkeypatch.setattr(nvcompdx_backend, "get_libmathdx_version", lambda: libmathdx_version)
    monkeypatch.setattr(nvcompdx_backend, "get_nvrtc_version", lambda: ctk_version)

    check_nvcompdx_support()


@pytest.mark.skipif(has_nvcompdx_support(), reason="current environment supports nvCOMPDx")
def test_unsupported_current_environment():
    with pytest.raises(RuntimeError, match="only with CUDA 13"):
        make_compressor()
