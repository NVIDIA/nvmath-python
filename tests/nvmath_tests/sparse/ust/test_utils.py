# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from nvmath.internal.ndbuffer import NDBuffer
from nvmath.sparse.ust._utils import Cache, as_external_tensor


class _Freeable:
    def __init__(self):
        self.free_calls = 0

    def free(self):
        self.free_calls += 1


def test_cache_context_manager_frees_cached_objects():
    cache = Cache()
    objects = [_Freeable(), _Freeable()]
    cache.update(enumerate(objects))

    with cache as entered_cache:
        assert entered_cache is cache

    assert [obj.free_calls for obj in objects] == [1, 1]


def test_as_external_tensor_converts_cpu_ndbuffer_to_numpy_view():
    source = np.arange(6, dtype=np.float32).reshape(2, 3)
    tensor = NDBuffer.from_numpy(source)

    result = as_external_tensor(tensor, stream_holder=None)

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, source)
    assert np.shares_memory(result, source)
