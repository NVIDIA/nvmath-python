# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""
Interface classes to encapsulate low-level calls to get or set configuration information.
"""

__all__ = ["ContractionPlanPreference"]


import weakref

from nvmath.bindings import cutensorMp


class ContractionPlanPreference:
    """
    An interface to configure :meth:`nvmath.distributed.tensor.BinaryContraction.plan`.

    Note: This class is internal for now (it is not re-exported by
    ``nvmath.distributed.tensor.__all__``). It becomes part of the public API once
    cuTENSORMp offers APIs to query/set plan preference attributes.

    Note: cuTENSORMp doesn't currently have APIs to query/set attributes of a plan
    preference, so this class doesn't have getters/setters yet, and all supported
    attributes are set at creation time.
    """

    def __init__(self, contraction):
        """
        ctor for internal use only.
        """
        workspace_limit_device = contraction.memory_limit
        workspace_limit_host = 0  # Don't set any limit for host memory (cuTENSORMp selects)
        self._plan_preference_ptr = cutensorMp.create_plan_preference(
            contraction.handle.ptr,
            cutensorMp.Algo.DEFAULT,
            workspace_limit_device,
            workspace_limit_host,
        )
        self._finalizer = weakref.finalize(self, cutensorMp.destroy_plan_preference, self._plan_preference_ptr)
