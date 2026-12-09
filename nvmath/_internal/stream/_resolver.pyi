# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from typing import final

from nvmath.internal.package_ifc import AnyStream, StreamHolder

@final
class StatefulCudaStreamResolver:
    def __init__(self, package: str, device_id: int) -> None: ...
    def __call__(self, stream: AnyStream | int | None = None) -> StreamHolder: ...
