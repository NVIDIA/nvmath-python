# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

# The following configs are needed to deselect/ignore collected tests for
# various reasons, see pytest-dev/pytest#3730. In particular, this strategy
# is borrowed from https://github.com/pytest-dev/pytest/issues/3730#issuecomment-567142496.

import datetime
import os
from collections.abc import Iterable

import hypothesis
import pytest

ci_phases = [
    hypothesis.Phase.explicit,
    # Skip reuse phase on CI because runners do not cache previous runs
    hypothesis.Phase.generate,
    hypothesis.Phase.target,
    hypothesis.Phase.shrink,
]
hypothesis.settings.register_profile(
    "nightly",
    deadline=datetime.timedelta(seconds=10),
    derandomize=False,
    max_examples=10_000,
    print_blob=True,
    verbosity=hypothesis.Verbosity.normal,
    phases=ci_phases,
)
hypothesis.settings.register_profile(
    "merge",
    deadline=datetime.timedelta(seconds=10),
    derandomize=False,
    max_examples=1_000,
    print_blob=True,
    verbosity=hypothesis.Verbosity.normal,
    phases=ci_phases,
)
hypothesis.settings.register_profile(
    "local",
    deadline=datetime.timedelta(seconds=10),
    derandomize=False,
    max_examples=100,
    phases=[
        hypothesis.Phase.explicit,
        hypothesis.Phase.reuse,
        hypothesis.Phase.generate,
        hypothesis.Phase.target,
        hypothesis.Phase.shrink,
        # https://github.com/HypothesisWorks/hypothesis/issues/4339
        # hypothesis.Phase.explain,
    ],
    print_blob=True,
    verbosity=hypothesis.Verbosity.normal,
)
if os.environ.get("NVMATH_NIGHTLY", default="").lower() == "true":
    hypothesis.settings.load_profile("nightly")
elif os.environ.get("CI", default="").lower() == "true":
    hypothesis.settings.load_profile("merge")
else:
    hypothesis.settings.load_profile("local")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "uncollect_if(*, func): function to unselect tests from parametrization",
    )


def pytest_collection_modifyitems(config, items):
    removed = []
    kept = []
    for item in items:
        is_removed = False
        m = item.get_closest_marker("uncollect_if")
        if m:
            funcs = m.kwargs["func"]
            if not isinstance(funcs, Iterable):
                funcs = (funcs,)
            # loops over all deselect requirements
            for func in funcs:
                if func(**item.callspec.params):
                    removed.append(item)
                    is_removed = True
                    break
        if not is_removed:
            kept.append(item)
    # Sharded CI jobs (TEST_SHARD_INDEX of TEST_SHARD_COUNT) each run every count-th test.
    shard_count = int(os.environ.get("TEST_SHARD_COUNT") or 1)
    if shard_count > 1:
        shard_index = int(os.environ.get("TEST_SHARD_INDEX") or 0)
        had_tests = bool(kept)
        removed += [item for i, item in enumerate(kept) if i % shard_count != shard_index]
        kept = kept[shard_index::shard_count]
        # Only a nonempty collection that sharding emptied counts; collecting nothing
        # at all is still an error.
        config.stash[_shard_drew_none] = had_tests and not kept
    if removed:
        config.hook.pytest_deselected(items=removed)
        items[:] = kept


_shard_drew_none = pytest.StashKey[bool]()


# pytest-xdist sizes "-n auto" from the CPU count only. Each worker holds its own CUDA
# context and JIT-compiled kernels; device tests and examples peak at about 3 GB of host
# memory per worker. On a host with many cores and little memory (e.g. 24 CPUs and 31 GB)
# the workers exhaust the memory and get killed ("node down: Not properly terminated").
# Cap the worker count by the memory available when the session starts.
_GiB = 1024**3
# Expected peak host memory per worker, with headroom over the observed ~3 GB.
_WORKER_MEMORY_GB = float(os.environ.get("NVMATH_TEST_WORKER_MEMORY_GB") or 3.5)
# Memory kept free for the controller process, the OS, and other tenants.
_RESERVED_MEMORY_GB = float(os.environ.get("NVMATH_TEST_RESERVED_MEMORY_GB") or 2.0)

_xdist_workers_header = pytest.StashKey[str]()


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config):
    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"):
        return None  # an explicit override: let xdist apply it
    import psutil  # installed with pytest-xdist[psutil]; works on Linux and Windows
    from xdist.plugin import pytest_xdist_auto_num_workers as cpu_based_num_workers

    cpu_workers = cpu_based_num_workers(config)
    # Physical memory that can be given to new processes without swapping:
    # free memory plus reclaimable page cache.
    available = psutil.virtual_memory().available
    memory_workers = max(1, int((available / _GiB - _RESERVED_MEMORY_GB) // _WORKER_MEMORY_GB))
    workers = min(cpu_workers, memory_workers)
    config.stash[_xdist_workers_header] = (
        f"xdist workers: {workers} (CPU-based {cpu_workers}, memory-based {memory_workers}: "
        f"{available / _GiB:.1f} GiB available, {_RESERVED_MEMORY_GB:g} GiB reserved, "
        f"{_WORKER_MEMORY_GB:g} GiB per worker)"
    )
    return workers


def pytest_report_header(config):
    header = config.stash.get(_xdist_workers_header, None)
    return [header] if header else []


def pytest_sessionfinish(session, exitstatus):
    # A shard that drew none of this invocation's tests (from a nonempty collection)
    # passes instead of failing with "no tests collected".
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED and session.config.stash.get(_shard_drew_none, False):
        session.exitstatus = pytest.ExitCode.OK


_mempool = None


@pytest.fixture(autouse=True)
def free_cupy_mempool(request):
    """Force the cupy mempool to release all memory after each test."""
    yield

    global _mempool
    if _mempool is None:
        # we interact with cupy only if the test imported cupy anyway
        import sys

        if "cupy" in sys.modules:
            import cupy

            _mempool = cupy.get_default_memory_pool()
    if _mempool is not None:
        _mempool.free_all_blocks()
