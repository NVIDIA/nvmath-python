# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Test nvmath.distributed initialization and parameter validation.
"""

import re

import numpy as np
import pytest
from cuda.core import Device, system

import nvmath.distributed
from nvmath.internal.utils import device_ctx


@pytest.fixture(scope="module", autouse=True)
def create_device_context(process_group):
    """Make sure the device context for this process is created"""
    old_device = Device()
    device_id = process_group.rank % system.get_num_devices()
    device = Device(device_id)
    device.set_current()
    old_device.set_current()


def test_initialize_invalid_device_id_type(process_group):
    """Test that initialize raises TypeError when device_id is not an integer"""

    # Test with string
    with pytest.raises(
        TypeError,
        match=re.escape(
            "The device ID used to initialize the nvmath.distributed module "
            "must be an integer. The provided device ID is invalid_device."
        ),
    ):
        nvmath.distributed.initialize("invalid_device", process_group, backends=["nvshmem"])

    # Test with None
    with pytest.raises(
        TypeError,
        match=re.escape(
            "The device ID used to initialize the nvmath.distributed module must be an integer. The provided device ID is None."
        ),
    ):
        nvmath.distributed.initialize(None, process_group, backends=["nvshmem"])


def test_initialize_invalid_backend(process_group):
    """Test that initialize raises ValueError when an invalid backend is specified"""

    with pytest.raises(ValueError, match=re.escape("backend must be one of ('nvshmem', 'nccl'), got invalid_backend")):
        nvmath.distributed.initialize(0, process_group, backends=["invalid_backend"])

    # Test with empty backends list
    with pytest.raises(
        ValueError, match=re.escape("Need to specify at least one of ('nvshmem', 'nccl') communication backends")
    ):
        nvmath.distributed.initialize(0, process_group, backends=[])


def test_initialize_invalid_communicator_type():
    """Test that initialize raises TypeError when communicator is not a ProcessGroup"""
    # Test with string
    with pytest.raises(
        TypeError,
        match=re.escape(
            "Unrecognized process group type (not_a_communicator). Need nvmath.distributed.ProcessGroup or mpi4py communicator."
        ),
    ):
        nvmath.distributed.initialize(0, "not_a_communicator", backends=["nvshmem"])


def test_initialize_already_initialized(process_group):
    """Test that initialize raises RuntimeError when called twice"""

    device_id = process_group.rank % system.get_num_devices()

    # First initialization should succeed
    nvmath.distributed.initialize(device_id, process_group, backends=["nvshmem"])

    try:
        # Second initialization should fail
        with pytest.raises(RuntimeError, match=re.escape("nvmath.distributed has already been initialized")):
            nvmath.distributed.initialize(device_id, process_group, backends=["nvshmem"])
    finally:
        # Clean up
        nvmath.distributed.finalize()


def _skip_if_more_procs_than_gpus(process_group):
    # NCCL doesn't allow more than one process on the same GPU.
    if process_group.nranks > system.get_num_devices():
        pytest.skip("Need at least one GPU per process to create NCCL communicators")


def _create_nccl_communicator(process_group, device_id):
    """Create a new NCCL communicator spanning the processes of the process group."""
    import nccl.core as nccl

    with device_ctx(device_id):
        unique_id = nccl.get_unique_id()
        process_group.broadcast_buffer(unique_id.as_ndarray.view(np.int8), root=0)
        return nccl.Communicator.init(nranks=process_group.nranks, rank=process_group.rank, unique_id=unique_id)


def test_initialize_nccl_comm_without_nccl_backend(process_group):
    """Test that passing nccl_comm without the 'nccl' backend raises ValueError"""

    with pytest.raises(ValueError, match=re.escape("The nccl_comm parameter is only valid if the 'nccl' backend is selected.")):
        nvmath.distributed.initialize(0, process_group, backends=["nvshmem"], nccl_comm=object())


def test_initialize_nccl_comm_invalid_type(process_group):
    """Test that initialize raises TypeError when nccl_comm is not an
    nccl.core.Communicator"""

    device_id = process_group.rank % system.get_num_devices()

    with pytest.raises(TypeError, match=re.escape("The nccl_comm parameter must be an nccl.core.Communicator.")):
        nvmath.distributed.initialize(device_id, process_group, backends=["nccl"], nccl_comm=object())


def test_initialize_with_preexisting_nccl_comm(process_group):
    """Test that initialize uses a user-provided NCCL communicator and that
    finalize doesn't destroy it since the runtime doesn't own it."""

    _skip_if_more_procs_than_gpus(process_group)
    device_id = process_group.rank % system.get_num_devices()

    nccl_comm = _create_nccl_communicator(process_group, device_id)
    try:
        nvmath.distributed.initialize(device_id, process_group, backends=["nccl"], nccl_comm=nccl_comm)
        ctx = nvmath.distributed.get_context()
        assert ctx is not None
        assert ctx.nccl_comm is nccl_comm
        assert ctx.owns_nccl_comm is False

        # finalize must not destroy the user-provided communicator.
        nvmath.distributed.finalize()
        assert nccl_comm.is_valid
    finally:
        if nvmath.distributed.get_context() is not None:
            nvmath.distributed.finalize()
        if nccl_comm.is_valid:
            nccl_comm.finalize()
            nccl_comm.destroy()


def test_initialize_created_nccl_comm_is_owned(process_group):
    """Test that a communicator created by initialize is owned by the runtime
    and destroyed by finalize."""

    _skip_if_more_procs_than_gpus(process_group)
    device_id = process_group.rank % system.get_num_devices()

    nvmath.distributed.initialize(device_id, process_group, backends=["nccl"])
    try:
        ctx = nvmath.distributed.get_context()
        assert ctx is not None
        assert ctx.nccl_comm is not None
        assert ctx.owns_nccl_comm is True
    finally:
        # Clean up
        nvmath.distributed.finalize()

    # finalize must have destroyed the runtime-owned communicator.
    assert not ctx.nccl_comm.is_valid


def test_initialize_nccl_comm_rank_mismatch(process_group):
    """Test that a communicator spanning different processes than the process
    group is rejected."""

    if process_group.nranks < 2:
        pytest.skip("Need at least 2 processes to test rank mismatch")
    _skip_if_more_procs_than_gpus(process_group)

    import nccl.core as nccl

    device_id = process_group.rank % system.get_num_devices()

    # Create a 1-rank communicator on this process only.
    with device_ctx(device_id):
        nccl_comm = nccl.Communicator.init(nranks=1, rank=0, unique_id=nccl.get_unique_id())

    try:
        with pytest.raises(
            ValueError,
            match=re.escape("The provided NCCL communicator doesn't span the same processes as the process group"),
        ):
            nvmath.distributed.initialize(device_id, process_group, backends=["nccl"], nccl_comm=nccl_comm)
    finally:
        # Clean up
        if nccl_comm.is_valid:
            nccl_comm.finalize()
            nccl_comm.destroy()


def test_initialize_nccl_comm_destroyed(process_group):
    """Test that initialize rejects a communicator that has already been destroyed"""

    _skip_if_more_procs_than_gpus(process_group)
    device_id = process_group.rank % system.get_num_devices()

    nccl_comm = _create_nccl_communicator(process_group, device_id)
    nccl_comm.finalize()
    nccl_comm.destroy()

    with pytest.raises(
        ValueError,
        match=re.escape("The provided NCCL communicator is not valid. It must be initialized and not destroyed."),
    ):
        nvmath.distributed.initialize(device_id, process_group, backends=["nccl"], nccl_comm=nccl_comm)


def test_initialize_nccl_comm_device_mismatch(process_group):
    """Test that a communicator associated with a different CUDA device than the
    runtime's device is rejected."""

    num_devices = system.get_num_devices()
    if num_devices < 2:
        pytest.skip("Need at least 2 devices to test device mismatch")
    _skip_if_more_procs_than_gpus(process_group)

    device_id = process_group.rank % num_devices
    other_device_id = (process_group.rank + 1) % num_devices

    nccl_comm = _create_nccl_communicator(process_group, device_id)
    try:
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"The provided NCCL communicator is associated with CUDA device {device_id}, "
                f"but the nvmath.distributed runtime is being initialized on device {other_device_id}."
            ),
        ):
            nvmath.distributed.initialize(other_device_id, process_group, backends=["nccl"], nccl_comm=nccl_comm)
    finally:
        # Clean up
        if nccl_comm.is_valid:
            nccl_comm.finalize()
            nccl_comm.destroy()
