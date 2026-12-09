# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os

import numpy as np
import pytest

try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


@pytest.fixture
def seeder(request: pytest.FixtureRequest) -> int:
    base_seed = os.environ.get("RANDOM_SEED", "")
    seed = int(hashlib.md5(f"{base_seed}:{request.node.nodeid}".encode()).hexdigest()[:8], 16)

    np.random.seed(seed)
    if HAS_CUPY:
        for device_id in range(cp.cuda.runtime.getDeviceCount()):
            with cp.cuda.Device(device_id):
                cp.random.seed(seed)

    print(f"Random seed: {seed} (RANDOM_SEED={base_seed or '<unset>'})")
    return seed
