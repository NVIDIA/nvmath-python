# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
import pkgutil

# nvmath.tile is a PEP 420 namespace package that other distributions install
# their modules into, so no distribution ships nvmath/tile/__init__.py (see
# nvmath/tile/README.md). Wheel installs all land in one site-packages/nvmath
# directory, but editable installs keep separate source trees; extend_path adds
# every other `nvmath` directory on sys.path so those portions are found as well.
__path__ = pkgutil.extend_path(__path__, __name__)


# Attempt to preload libraries.  Fail silently if preload fails.
def _force_lib_load():
    from nvmath._utils import module_init_force_cupy_lib_load

    module_init_force_cupy_lib_load()


_force_lib_load()

from nvmath import (  # noqa: E402
    bindings,  # noqa: E402
    fft,
    linalg,
    sparse,
    tensor,
)
from nvmath._utils import (  # noqa: E402
    ComputeType,
    CudaDataType,
    LibraryPropertyType,
)
from nvmath.memory import BaseCUDAMemoryManager, BaseCUDAMemoryManagerAsync, MemoryPointer  # noqa: E402

__all__ = [
    "BaseCUDAMemoryManager",
    "BaseCUDAMemoryManagerAsync",
    "bindings",
    "ComputeType",
    "CudaDataType",
    "fft",
    "LibraryPropertyType",
    "linalg",
    "MemoryPointer",
    "sparse",
    "tensor",
]

__version__ = importlib.metadata.version("nvmath-python")
