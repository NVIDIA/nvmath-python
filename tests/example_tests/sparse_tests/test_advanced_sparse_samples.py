# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import glob
import os

import pytest

from ..test_utils import run_sample, sample_ids

samples_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples", "sparse", "advanced", "direct_solver")
sample_files = glob.glob(os.path.join(samples_path, "**", "*.py"), recursive=True)


@pytest.mark.parametrize("sample", sample_files, ids=sample_ids(samples_path))
class TestMatmulSamples:
    def test_sample(self, sample):
        run_sample(samples_path, sample)
