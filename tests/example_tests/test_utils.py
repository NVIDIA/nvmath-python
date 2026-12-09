# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import gc
import logging
import os
import re
import subprocess
import sys

from cuda.core import Device, system
from cuda.core._utils.cuda_utils import CUDAError

try:
    import cupy as cp
except ImportError:
    cp = None

try:
    import matplotlib
except ImportError:
    matplotlib = None
else:
    # disable plot windows from popping out when testing locally
    matplotlib.use("Agg")
import pytest

try:
    DEVICE_COUNT = system.get_num_devices()
except CUDAError:
    DEVICE_COUNT = 0

try:
    cc = tuple(Device().compute_capability)
except RuntimeError:
    cc = (0, 0)


class SampleTestError(Exception):
    pass


def parse_python_script(filepath):
    if filepath.endswith(".py"):
        with open(filepath, encoding="utf-8") as f:
            script = f.read()
    else:
        raise ValueError(f"{filepath} not supported")
    return script


def sample_ids(samples_path):
    """Test IDs for example files: the file path relative to ``samples_path``.

    pytest >= 9.2 replaces auto-generated IDs longer than 100 characters (absolute
    paths on CI) with ``argname+index``, which breaks the ``-k`` filters on example
    paths used by the CI scripts. Explicit IDs are kept as they are.
    """
    return lambda path: os.path.relpath(path, samples_path)


def run_sample(samples_path, filename, env=None, use_subprocess=False, use_mpi=False):
    requires_mgpu = filename.endswith("_mgpu.py")
    if DEVICE_COUNT == 0 and "cpu_execution" not in filename:
        pytest.skip(f"Sample ({filename}) skipped because 0 CUDA devices were found.")
    if requires_mgpu and DEVICE_COUNT == 1:
        pytest.skip(f"Sample ({filename}) skipped due to limited device counts : ({DEVICE_COUNT})")
    fullpath = os.path.join(samples_path, filename)
    script = parse_python_script(fullpath)

    if env is None:
        env = {}
    # Set __file__ so that example scripts can resolve relative paths
    # (e.g., to the common directory)
    env["__file__"] = fullpath

    try:
        old_argv = sys.argv
        sys.argv = [fullpath]
        SYS_PATH_BACKUP = sys.path.copy()
        sys.path.append(samples_path)
        ROOT_LOG_LEVEL_BACKUP = logging.getLogger().level
        if use_mpi:
            assert use_subprocess
            # Check if the filename indicates with how many processes to run, for example:
            # `example_something_4p.py` is to be run with 4 processes.
            m = re.search(r".*_(\d+)p.py$", filename)
            uses_nccl = (
                "distributed/linalg/advanced/matmul" in fullpath
                or "distributed/linalg/generic/direct_solver" in fullpath
                or "distributed/tensor/contraction" in fullpath
                # There are two redistribute examples that don't use NCCL, but
                # this is kept like this for simplicity.
                or "distributed/redistribute" in fullpath
                or "nccl" in filename
            )
            if m:
                num_procs = m.group(1)
                if uses_nccl and int(num_procs) > DEVICE_COUNT:
                    pytest.skip(
                        f"This test requires {num_procs} processes but NCCL only allows one "
                        f"process per GPU and there are {DEVICE_COUNT} GPUs"
                    )
            elif uses_nccl:
                # For NCCL we can't have more processes than GPUs. And don't use more
                # than 4 processes since the distributed examples aren't designed
                # to run with more.
                num_procs = str(min(4, DEVICE_COUNT))
            else:
                # Run with 2 processes by default.
                num_procs = "2"
            cmd = ["mpiexec", "-n", num_procs, sys.executable, fullpath]
        else:
            cmd = [sys.executable, fullpath]
        if use_subprocess:
            result = subprocess.run(cmd, capture_output=True, text=True, env=os.environ)
            if result.returncode != 0:
                if "ModuleNotFoundError" in result.stderr:
                    raise ModuleNotFoundError(result.stderr)
                else:
                    raise RuntimeError(f"Subprocess failed: {result.stderr}")
        else:
            exec(script, env)
    except ImportError as e:
        # for samples requiring any of optional dependencies
        for m in ("torch", "cupy"):
            if f"No module named '{m}'" in str(e):
                pytest.skip(f"{m} uninstalled, skipping related tests")
                break
        else:
            raise
    except Exception as e:
        if str(e) == "libcudadevrt.a not found":
            pytest.skip(f"Skipping test {filename} since libcudadevrt.a is not found.")
        elif "requires libmathdx 0.4.2" in str(e):
            pytest.skip(f"Skipping test {filename}: {e}")
        else:
            msg = "\n"
            msg += f"Got error ({filename}):\n"
            msg += str(e)
            raise SampleTestError(msg) from e
    finally:
        sys.path = SYS_PATH_BACKUP
        sys.argv = old_argv
        logging.getLogger().setLevel(ROOT_LOG_LEVEL_BACKUP)
        # further reduce the memory watermark
        gc.collect()
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
