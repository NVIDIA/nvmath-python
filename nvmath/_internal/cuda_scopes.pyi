# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from types import TracebackType
from typing import final

from cuda.core import Device, Event, Stream

from nvmath.internal.package_ifc import AnyStream, StreamHolder
from nvmath.internal.utils import Value

@final
class _DeviceScope:
    @property
    def device(self) -> Device: ...
    def __init__(self, device_id: int) -> None: ...
    def __enter__(self) -> Device: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None: ...

@final
class _NoTimingValue:
    @property
    def data(self) -> None: ...

@final
class _EventScope:
    def __init__(self, stream: Stream, yielded: tuple[Event, _NoTimingValue], blocking: bool) -> None: ...
    def __enter__(self) -> tuple[Event, _NoTimingValue]: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None: ...

@final
class _TimedEventScope:
    def __init__(self, stream: Stream, start: Event, end: Event) -> None: ...
    def __enter__(self) -> tuple[Event, Value]: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None: ...

@final
class _Scopes:
    @property
    def device_scope(self) -> _DeviceScope: ...
    def __init__(self, device_id: int, blocking: bool) -> None: ...
    def launch_scope(
        self, stream_holder: StreamHolder[AnyStream], timing: bool, blocking: int = -1
    ) -> _EventScope | _TimedEventScope: ...

@final
class ThreadLocalCudaScopes:
    def __init__(self, device_id: int, blocking: bool) -> None: ...
    @property
    def local(self) -> _Scopes: ...
