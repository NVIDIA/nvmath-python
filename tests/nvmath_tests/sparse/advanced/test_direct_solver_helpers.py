# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import importlib
import logging
from types import SimpleNamespace

import pytest

direct_solver_module = importlib.import_module("nvmath.sparse.advanced.direct_solver")


def test_dense_tensor_layout_checks_batch_and_vector_strides():
    assert not direct_solver_module.check_dense_tensor_layout((2, 3, 4), (12, 4, 1), explicitly_batched=True)
    assert direct_solver_module.check_dense_tensor_layout((2, 3), (1, 2), explicitly_batched=True)
    assert direct_solver_module.check_dense_tensor_layout((2, 3), (1, 4), explicitly_batched=True)
    assert direct_solver_module.check_dense_tensor_layout((3, 2, 3), (12, 1, 4), explicitly_batched=False)
    assert direct_solver_module.check_dense_tensor_layout((2, 1, 3), (3, 3, 1), explicitly_batched=False)
    assert not direct_solver_module.check_dense_tensor_layout((2, 3), (1, 1), explicitly_batched=True)
    assert not direct_solver_module.check_dense_tensor_layout((3, 2, 3), (12, 1, 1), explicitly_batched=False)
    assert not direct_solver_module.check_dense_tensor_layout((2, 1, 3), (3, 3, 0), explicitly_batched=False)
    assert direct_solver_module.check_dense_tensor_layout((3,), (1,), explicitly_batched=False)
    assert direct_solver_module.check_dense_tensor_layout((1,), (2,), explicitly_batched=False)
    assert not direct_solver_module.check_dense_tensor_layout((3,), (2,), explicitly_batched=False)


@pytest.mark.parametrize(
    ("pools_supported", "set_result", "expected", "expected_message"),
    [
        pytest.param(False, None, False, "does not support memory pools", id="unsupported"),
        pytest.param(True, False, False, "already has a custom allocator set", id="already-set"),
        pytest.param(True, True, True, "async workspace allocator has been set", id="set"),
    ],
)
@pytest.mark.parametrize("log_level", [logging.INFO, logging.WARNING], ids=["info", "warning"])
def test_set_async_workspace_allocator(monkeypatch, caplog, pools_supported, set_result, expected, expected_message, log_level):
    logger = logging.getLogger("direct-solver-helper-test")
    logger.setLevel(log_level)
    caplog.set_level(log_level, logger=logger.name)

    calls = []

    def set_allocator(handle, pool):
        calls.append((handle, pool))
        return set_result

    monkeypatch.setattr(direct_solver_module, "get_device_memory_resource", lambda device_id: SimpleNamespace(handle=1234))
    monkeypatch.setattr(direct_solver_module, "cudss", SimpleNamespace(set_async_workspace_allocator=set_allocator))
    device = SimpleNamespace(device_id=2, properties=SimpleNamespace(memory_pools_supported=pools_supported))

    assert direct_solver_module.set_async_workspace_allocator(11, device, logger) is expected

    assert calls == ([(11, 1234)] if pools_supported else [])
    if log_level == logging.INFO:
        assert expected_message in caplog.text
    else:
        assert caplog.text == ""
