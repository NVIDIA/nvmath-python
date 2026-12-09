# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from nvmath.device.common import _HAS_NUMBA

collect_ignore = []

if not _HAS_NUMBA:
    # These modules only test numba-cuda and import numba-cuda-only APIs at module scope
    # (e.g. ``numba.cuda.CUSource``, or the vector types ``nvmath.device`` only exports when
    # numba-cuda is installed), so they cannot be imported without it. Modules that also
    # test numba-cuda-mlir must not be listed here; skip their numba-cuda tests instead.
    collect_ignore += ["test_vector_types_numba_cuda.py"]
