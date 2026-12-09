# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from .utils.utils import is_known_linker_error


# nvJitLinkError derives directly from Exception, so narrow pytest.raises(...) checks
# in tests can't swallow it before it reaches this hook.
@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except Exception as e:
        if is_known_linker_error(str(e)):
            pytest.skip("CUDA linker error: duplicate __half/__nv_bfloat16 symbol (CTK 12.x issue).")
        raise
