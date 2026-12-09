# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from nvmath.internal.utils import get_or_create_stream

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("torch CUDA not available", allow_module_level=True)

from nvmath.internal.tensor_ifc_torch import TorchTensor  # noqa: E402


@pytest.fixture(params=("current_stream", "explicit_stream"))
def upload_stream(request):
    upload = torch.cuda.Stream()
    if request.param == "current_stream":
        with torch.cuda.stream(upload):
            yield upload, None
    else:
        yield upload, get_or_create_stream(upload.device_index, upload, "torch")


def test_to_finishes_strided_cpu_to_cuda_copy(upload_stream):
    upload, stream_holder = upload_stream
    n = 2048
    # Column-major with padding between columns.
    values = torch.empty_strided((n, n), stride=(1, n + 7), dtype=torch.float32, device="cpu")
    cpu_source = TorchTensor(values.uniform_())

    # Run one copy as a warm-up.
    cpu_source.to(upload.device_index, stream_holder=stream_holder)
    upload.synchronize()
    # run again
    result = cpu_source.to(upload.device_index, stream_holder=stream_holder)
    # The GPU tensor must be ready when to() returns. query() checks the upload
    # stream without waiting and returns False if the copy is still running.
    assert upload.query(), "TorchTensor.to() returned with a GPU copy still pending"

    assert result.device_id == upload.device_index
    assert torch.equal(result.tensor.cpu(), cpu_source.tensor)


def test_copy_finishes_strided_cpu_to_existing_cuda_buffer(upload_stream):
    upload, stream_holder = upload_stream
    n = 2048
    # We use a padded CPU source and an unpadded GPU destination because this
    # mimics what our APIs do when copying from a user's CPU matrix into the
    # existing column-major GPU buffer during reset_operands().
    values = torch.empty_strided((n, n), stride=(1, n + 7), dtype=torch.float32, device="cpu")
    cpu_source = TorchTensor(values.uniform_())

    destination = TorchTensor.empty((n, n), upload.device_index, strides=(1, n), stream_holder=stream_holder)
    original_buffer = destination.tensor
    destination.copy_(cpu_source, stream_holder=stream_holder)
    upload.synchronize()

    cpu_source.tensor.add_(1)
    destination.copy_(cpu_source, stream_holder=stream_holder)
    assert upload.query(), "TorchTensor.copy_() returned with a GPU copy still pending"
    assert torch.equal(original_buffer.cpu(), cpu_source.tensor)
