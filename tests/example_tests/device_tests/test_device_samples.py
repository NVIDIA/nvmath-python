# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import glob
import os

import pytest
from nvmath_tests.device.helpers import has_nvcompdx_support, skip_if_pipeline_unsupported

from nvmath._utils import get_nvrtc_version
from nvmath.device.common_cuda import ComputeCapability, get_current_device_cc

from ..test_utils import DEVICE_COUNT, run_sample, sample_ids

samples_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples", "device")
sample_files = glob.glob(os.path.join(samples_path, "**", "cu*.py"), recursive=True)
sample_files += glob.glob(os.path.join(samples_path, "**", "nvcompdx*.py"), recursive=True)

if DEVICE_COUNT < 1:
    pytest.skip(allow_module_level=True, reason="Device examples require at least one CUDA device.")


@pytest.mark.parametrize("sample", sample_files, ids=sample_ids(samples_path))
class TestDeviceSamples:
    def test_sample(self, sample):
        ctk_version = get_nvrtc_version()
        filename = os.path.basename(sample)

        is_cutedsl = os.sep + "cutedsl" + os.sep in sample
        if is_cutedsl:
            pytest.importorskip("cutlass.cute", reason="CuTe DSL examples require the nvidia-cutlass-dsl package")
            if get_current_device_cc() < ComputeCapability(8, 0):
                pytest.skip("CuTe DSL requires compute capability 8.0 or newer")

        if filename == "cublasdx_fp64_emulation.py":
            # TODO: Uncomment once issue with LTO IR version resolved
            # spec = importlib.util.find_spec("cuda.cccl")
            # if spec is None:
            pytest.skip("Skipping test for cublasdx_fp64_emulation.py, requires cuda.cccl module")
        # TODO: figure out if the bug was fixed in 12.9 update
        if filename == "cublasdx_gemm_fft_fp16.py" and ctk_version < (13, 0, 0):
            pytest.skip("NVBug 5218000")

        # Skip pipeline tests for CTK < 13.0 and SM 100+ & CTK < 13.1
        if "pipeline" in filename:
            skip_if_pipeline_unsupported()

        if "cusolverdx" in filename and ctk_version < (12, 6, 85):
            pytest.skip(
                f"Skipping cuSolverDx test {filename}, requires "
                "CTK >= 12.6 Update 3 "
                f"(current: {ctk_version[0]}.{ctk_version[1]}.{ctk_version[2]})"
            )

        if filename.startswith("nvcompdx") and not has_nvcompdx_support():
            pytest.skip(f"Skipping nvCOMPDx test {filename}, requires CUDA 13 and libmathdx >= 0.4.2")

        # CuTe DSL compiles kernels from their source file, which exec() does not provide.
        run_sample(samples_path, sample, {"__name__": "__main__"}, use_subprocess=is_cutedsl)
