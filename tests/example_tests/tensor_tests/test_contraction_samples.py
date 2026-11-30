# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import glob
import os

import pytest

from nvmath.bindings import cutensor
from nvmath.bindings._internal.utils import FunctionNotFoundError, NotSupportedError

from ..test_utils import cc, run_sample, sample_ids

try:
    cutensor.get_version()
    HAS_CUTENSOR = True
except (NotSupportedError, FunctionNotFoundError, RuntimeError):
    HAS_CUTENSOR = False

samples_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples", "tensor", "contraction")
sample_files = glob.glob(samples_path + "**/*.py", recursive=True)


@pytest.mark.skipif(not HAS_CUTENSOR, reason="cuTensor is not available")
@pytest.mark.skipif(cc <= (7, 0), reason="cuTensor 2.3.1+ requires compute capability > 7.0")
@pytest.mark.parametrize("sample", sample_files, ids=sample_ids(samples_path))
class TestContractionSamples:
    def test_sample(self, sample):
        run_sample(samples_path, sample)
