# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0


__all__ = [
    "direct_solver",
    "DirectSolver",
    "DirectSolverReorderingAlg",
    "DirectSolverFactorizationAlg",
    "DirectSolverSolveAlg",
    "DirectSolverPivotEpsilonAlg",
    "DirectSolverMatchingAlg",
    "DirectSolverFactorizationConfig",
    "DirectSolverFactorizationInfo",
    "DirectSolverPlanConfig",
    "DirectSolverPlanInfo",
    "DirectSolverSolutionConfig",
    "DirectSolverPlanPreferences",
    "DirectSolverFactorizationPreferences",
    "DirectSolverSolutionPreferences",
]

import ctypes
import glob
import itertools
import logging
import math
import os
import sys
import threading
from collections.abc import Sequence
from dataclasses import fields, replace
from typing import Any, TypeAlias, cast

from cuda import pathfinder
from cuda.core import Device

from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes
from nvmath._internal.stream.resolution import StatefulCudaStreamResolver, create_stream_resolver_for_stateful_api
from nvmath._internal.utils import check_no_lazy_conjugation
from nvmath._utils import PLATFORM_WIN
from nvmath.bindings import cudss
from nvmath.internal import formatters, tensor_wrapper, utils
from nvmath.internal.memory import get_device_memory_resource
from nvmath.internal.package_wrapper import StreamHolder
from nvmath.internal.typemaps import NAME_TO_DATA_TYPE
from nvmath.sparse._internal import common_utils as sp_utils
from nvmath.sparse._internal import cudss_config_ifc, cudss_data_ifc, cudss_utils
from nvmath.sparse.advanced._configuration import (
    DirectSolverFactorizationPreferences,
    DirectSolverOptions,
    DirectSolverPlanPreferences,
    DirectSolverSolutionPreferences,
    ExecutionCUDA,
    ExecutionHybrid,
    HybridMemoryModeOptions,
)

VALID_INDEX_TYPES = ("int32", "int64")

VALID_DTYPES = ("float32", "float64", "complex64", "complex128")

# Qualified names for public export.
DirectSolverPlanConfig: TypeAlias = cudss_config_ifc.PlanConfig
DirectSolverFactorizationConfig: TypeAlias = cudss_config_ifc.FactorizationConfig
DirectSolverSolutionConfig: TypeAlias = cudss_config_ifc.SolutionConfig
DirectSolverPlanInfo: TypeAlias = cudss_data_ifc.PlanInfo
DirectSolverFactorizationInfo: TypeAlias = cudss_data_ifc.FactorizationInfo
DirectSolverReorderingAlg: TypeAlias = cudss.ReorderingAlg
DirectSolverFactorizationAlg: TypeAlias = cudss.FactorizationAlg
DirectSolverSolveAlg: TypeAlias = cudss.SolveAlg
DirectSolverPivotEpsilonAlg: TypeAlias = cudss.PivotEpsilonAlg
DirectSolverMatchingAlg: TypeAlias = cudss.MatchingAlg


def _find_threading_lib_with_pathfinder():
    """
    Locate the cuDSS multithreading layer library using the location of the cuDSS library
    found by cuda-pathfinder. Return the absolute path, or None if it cannot be found.
    """
    try:
        cudss_path = pathfinder.load_nvidia_dynamic_lib("cudss").abs_path
    except Exception:
        return None
    if cudss_path is None:
        return None
    lib_dir = os.path.dirname(cudss_path)
    pattern = "cudss_mtlayer_*.dll" if sys.platform.startswith("win") else "libcudss_mtlayer_gomp.so*"
    matches = sorted(glob.glob(os.path.join(lib_dir, pattern)))
    return os.path.abspath(matches[0]) if matches else None


def get_threading_lib(library=None):
    """
    Return the threading library: the explicit ``library`` argument if provided, otherwise
    the library found from the cuDSS located using cuda-pathfinder. An existing file is
    returned as an absolute path; a bare filename that is not an existing file is returned
    as is, for the loader to search for.
    Return None if no valid library is found.
    """
    if library is None:
        # Undocumented override.
        library = os.getenv("CUDSS_THREADING_LIB")
    if library is None:
        return _find_threading_lib_with_pathfinder()
    if os.path.isfile(library):
        return os.path.abspath(library)
    if library and os.path.basename(library) == library:
        # A bare filename that isn't a file here is left to the loader's own search
        # (e.g. PATH).
        return library
    return None


_PINNED_THREADING_LIBS: dict[str, ctypes.CDLL] = {}
_PINNED_THREADING_LIBS_LOCK = threading.Lock()


def _loaded_module_path(dll: ctypes.CDLL) -> str:
    """Return the absolute path of the module that was actually loaded for ``dll``."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.GetModuleFileNameW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32)
    kernel32.GetModuleFileNameW.restype = ctypes.c_uint32
    buf = ctypes.create_unicode_buffer(32768)
    if not kernel32.GetModuleFileNameW(dll._handle, buf, len(buf)):
        raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]
    return os.path.normcase(os.path.abspath(buf.value))


def _pin_threading_lib(library: str, logger: logging.Logger) -> str | None:
    """Keep a reference to the cuDSS multithreading backend, so that calling cudssDestroy
    does not delete the only reference while it's still in use.

    Return the absolute path of the library that was actually loaded (the key in the
    cache), however ``library`` was specified. On non-Windows platforms, return ``library``
    unchanged. Return None if it cannot be loaded on Windows, so that cuDSS is never given
    a library that is not pinned.
    """
    if not PLATFORM_WIN:
        return library
    with _PINNED_THREADING_LIBS_LOCK:
        try:
            # winmode=0 uses the same search order as cuDSS's LoadLibrary (including PATH).
            dll = ctypes.WinDLL(library, winmode=0)  # type: ignore[attr-defined]
            path = _loaded_module_path(dll)
        except OSError as e:
            logger.warning(f"Could not keep the cuDSS multithreading library '{library}' loaded: {e}")
            return None
        _PINNED_THREADING_LIBS.setdefault(path, dll)
        return path


def set_async_workspace_allocator(handle: int, device: Device, logger: logging.Logger):
    """
    By default, cuDSS allocates workspace memory using synchronous cudaMalloc/cudaFree.
    This call sets a custom allocator that forwards the alloc/dealloc calls to cuda
    stream-aware device memory pool.
    """
    # The caller has already entered its device scope.
    device_id = device.device_id
    if device.properties.memory_pools_supported:
        pool = get_device_memory_resource(device_id)
        if cudss.set_async_workspace_allocator(handle, int(pool.handle)):
            if logger.isEnabledFor(logging.INFO):
                logger.info("An async workspace allocator has been set for the provided handle.")
            return True
        else:
            if logger.isEnabledFor(logging.INFO):
                logger.info(
                    f"Could not set async workspace allocator for handle {handle} "
                    f"on device {device_id}. The provided handle already has "
                    f"a custom allocator set."
                )
    else:
        if logger.isEnabledFor(logging.INFO):
            logger.info(
                f"The device {device_id} does not support memory pools. "
                f"Workspace memory will be allocated using synchronous cudaMalloc/cudaFree."
            )
    return False


def check_dense_tensor_layout(shape: Sequence[int], strides: Sequence[int], *, explicitly_batched=None):
    """
    Check that the dense vector or matrix (each sample matrix in a N-D tensor) is
    in col-major format.
    """

    num_dimensions = len(shape)
    assert explicitly_batched is not None and len(strides) == num_dimensions, "Internal Error."

    # For explicitly batched matrices, each sample must be a matrix or vector.
    if explicitly_batched and num_dimensions > 2:
        return False

    if num_dimensions <= 1:
        return num_dimensions == 1 and (strides[0] == 1 or shape[0] == 1)

    # Strides on singleton axes are unused. Columns may have padding.
    return (shape[-2] == 1 or strides[-2] == 1) and (shape[-1] == 1 or strides[-1] >= shape[-2])


def check_rhs_sequence_layout(
    shape: Sequence[Sequence[int]],
    strides: Sequence[Sequence[int]],
):
    return all(check_dense_tensor_layout(s, d, explicitly_batched=True) for s, d in zip(shape, strides, strict=True))


# TODO: unify to tensor_wrapper.to() and the axis utilities below.
def copy_single_or_sequence(operands, device_id, stream_holder):
    if isinstance(operands, Sequence):
        return tuple(o.to(device_id, stream_holder) for o in operands)

    return operands.to(device_id, stream_holder)


def update_config_with_preferences(config, preferences):
    """
    Update the configuration with the provided preferences
    """
    if isinstance(config, DirectSolverPlanConfig):
        preferences = utils.check_or_create_options(DirectSolverPlanPreferences, preferences, "plan preferences")
    elif isinstance(config, DirectSolverFactorizationConfig):
        preferences = utils.check_or_create_options(
            DirectSolverFactorizationPreferences, preferences, "factorization preferences"
        )
    elif isinstance(config, DirectSolverSolutionConfig):
        preferences = utils.check_or_create_options(DirectSolverSolutionPreferences, preferences, "solution preferences")
    else:
        raise ValueError(f"Invalid config type: {type(config)}")
    for field in fields(preferences):
        value = getattr(preferences, field.name)
        if value is not None:
            setattr(config, field.name, value)
    return


def wrap_cudss_supported_lhs(lhs):
    try:
        lhs = sp_utils.wrap_sparse_operands(lhs)
    except Exception as e:
        raise TypeError(
            "The LHS must be an N-D sparse CSR array/tensor or a sequence of 2D "
            "sparse CSR array/tensor from one of the supported packages: CuPy, PyTorch, or SciPy."
        ) from e
    if isinstance(lhs, Sequence):
        # the sp_utils enforces all operands to have the same sparse format
        # (and there's at least one), so we use just the first one to verify the format
        format_name = lhs[0].format_name
    else:
        format_name = lhs.format_name
    if format_name != "CSR":
        raise TypeError(
            f"DirectSolver does not support {format_name} sparse format. "
            f"The LHS must be an N-D sparse CSR array/tensor or a sequence of 2D sparse CSR "
            f"array/tensor from one of the supported packages: CuPy, PyTorch, or SciPy."
        )
    # PyTorch has no lazy conjugation for sparse tensors (yet); reject it if it appears.
    check_no_lazy_conjugation(
        [x.values for x in lhs] if isinstance(lhs, Sequence) else lhs.values,
        name="operand 'a'",
    )
    return lhs


SHARED_DSS_DOCUMENTATION = utils.COMMON_SHARED_DOC_MAP.copy()
SHARED_DSS_DOCUMENTATION.update(
    {
        "a": """\
The sparse operand (or sequence of operands) representing the left-hand side (LHS) of the system of equations. The LHS
operand may be a (sequence of) :class:`scipy.sparse.csr_matrix`, :class:`scipy.sparse.csr_array`,
:class:`cupyx.scipy.sparse.csr_matrix`, or :py:func:`torch.sparse_csr_tensor`. That is, the LHS is a sparse matrix or
tensor in Compressed Sparse Row (CSR) format from one of the supported packages: SciPy, CuPy, PyTorch. Refer to the
:ref:`semantics <Semantics>` section for details.
""".replace("\n", " "),
        #
        "b": """\
The ndarray/tensor or (sequence of ndarray/tensors) representing the dense right-hand side (RHS) of the system of equations.
The RHS operand may be a (sequence of) :class:`numpy.ndarray`, :class:`cupy.ndarray`, and :class:`torch.Tensor`. Refer to the
:ref:`semantics <Semantics>` section for details.
""".replace("\n", " "),
        #
        "options": """\
Specify options for the direct sparse solver as a :class:`DirectSolverOptions` object. Alternatively, a `dict` containing
the parameters for the ``DirectSolverOptions`` constructor can also be provided. If not specified, the value will be set
to the default-constructed ``DirectSolverOptions`` object.""".replace("\n", " "),
        #
        "execution": """\
Specify execution space options for the direct solver as a :class:`ExecutionCUDA` or :class:`ExecutionHybrid` object.
Alternatively, a string ('cuda' or 'hybrid'), or a `dict` with the 'name' key set to 'cuda' or 'hybrid' and optional
parameters relevant to the given execution space. The default execution space is 'cuda' and the corresponding
:class:`ExecutionCUDA` object will be default-constructed.""".replace("\n", " "),
        #
        "result": """\
The result of the specified sparse direct solve, which has the same shape, remains on the same device, and belongs to the
same package as the RHS ``b``. If ``b`` is a sequence, the result ``x`` is also a sequence of ndarray/tensor, each of which
has the same shape as the corresponding tensor in ``b``.
""".replace("\n", " "),
        #
        "semantics": r"""\
        The sparse direct solver solves :math:`a @ x = b` for ``x`` given the left-hand side (LHS) ``a`` and the right-hand side
        (RHS) ``b``.

        * In the simplest version with no batching, ``a`` is sparse (square) matrix of size ``n`` in Compressed Sparse Row (CSR)
          format, and ``b`` is a dense vector or matrix. A matrix (2D ndarray or tensor) in the RHS is treated as multiple
          column vectors corresponding to multiple solution vectors (i.e. ``x`` is the same shape as the RHS) to solve for.

          .. important:: Currently, only column-major (Fortran) layout is supported for the RHS.

        * Batching can be specified either **explicitly** or **implicitly**.

          * An **explicitly-batched** LHS is provided as a Python sequence of sparse CSR matrices :math:`[a_0, a_1, ..., a_n]`.
            Likewise an explicitly-batched RHS is provided as a sequence of vectors or matrices :math:`[b_0, b_1, ..., b_n]`.
            The solver will solve all :math:`n` systems :math:`a_i @ x_i = b_i` for the solution sequence :math:`x_i`.
            Each sample in explicit batching can be of a different size, with the only constraint being that a given
            LHS size is consistent with that of its corresponding RHS.

          * An **implicitly-batched** LHS is provided as a higher-dimensional :math:`N \geq 3D` sparse tensor in CSR format,
            where the leading :math:`N - 2` dimensions are the batch dimensions, and the last two dimensions correspond to that
            of the :math:`n \times n` sparse system. Currently, only PyTorch supports higher-dimensional sparse CSR tensors.
            Likewise, an implicitly-batched RHS is provided as a :math:`N \geq 3D` dense ndarray/tensor, where the leading
            :math:`N - 2` dimensions are the batch dimensions, and the last two dimensions correspond to the :math:`n \times 1`
            vector or :math:`n \times m` matrix for each sample. The solver solves :math:`a_i @ x_i = b_i` for each sample
            :math:`i` in the batch, and the solution ``x`` has the same shape as the RHS ``b``.

          * Each sample :math:`a_i` and :math:`b_i` in the (explicitly- or implicitly-specified) batch are essentially
            treated as, and subject to, the same rules as the case with no batching.

          * The LHS and RHS batch specification is independent: for example, the LHS can be explicitly-batched while the
            RHS is implicitly-batched (or vice-versa). The same batch specification can be used for both as well.

          * The solution ``x`` always has the same form as the RHS ``b``. It is a sequence of matrices or vectors if
            ``b`` is explicitly-batched, or a higher-dimensional ndarray/tensor if ``b`` is implicitly-batched.

        .. tip::  For a description of the CSR sparse format, see
           `here <https://docs.nvidia.com/nvpl/latest/sparse/storage_format/sparse_matrix.html#compressed-sparse-row-csr>`_
           for example.
""".strip(),
        #
        "plan_preferences": """\
Specify plan preferences as a :class:`DirectSolverPlanPreferences` object. Alternatively, a `dict` containing
the parameters for the ``DirectSolverPlanPreferences`` constructor can also be provided. If not specified,
the default cuDSS plan configuration will be used.""".replace("\n", " "),
        #
        "factorization_preferences": """\
Specify factorization preferences as a :class:`DirectSolverFactorizationPreferences` object.
Alternatively, a `dict` containing the parameters for the ``DirectSolverFactorizationPreferences`` constructor can
also be provided. If not specified, the default cuDSS factorization configuration will be used.""".replace("\n", " "),
        #
        "solution_preferences": """\
Specify solution preferences as a :class:`DirectSolverSolutionPreferences` object.
Alternatively, a `dict` containing the parameters for the ``DirectSolverSolutionPreferences`` constructor
can also be provided. If not specified, the default cuDSS solution configuration will be used.""".replace("\n", " "),
        #
        "reset_operands_unchecked": utils._reset_operand_unchecked_docstring(True, experimental=False),
        #
        "release_operands": utils._release_operand_docstring(
            True, version_added="0.9.0", execution_methods=("factorize", "solve")
        ),
        #
        "stream": """\
Provide the CUDA stream to use for executing the operation. Acceptable inputs include
``cudaStream_t`` (as Python :class:`int`), :class:`cupy.cuda.Stream`, and
:class:`torch.cuda.Stream`. If a stream is not provided, the current stream for the
operand device will be queried from the dense RHS operand ``b`` package.""".replace("\n", " "),
    }
)


class InvalidDirectSolverState(Exception):
    pass


def _check_cudss_version():
    required_major, required_minor = 1, 0
    available = cudss.get_property(0), cudss.get_property(1)
    if available[0] != required_major or available[1] < required_minor:
        raise RuntimeError(
            f"nvmath-python requires cuDSS version >= {required_major}.{required_minor}, < {required_major + 1}, while you "
            f"have cuDSS version {'.'.join(str(i) for i in available)}."
        )


@utils.docstring_decorator(SHARED_DSS_DOCUMENTATION, skip_missing=False)
class DirectSolver:
    """
    Create a stateful object that encapsulates the specified sparse direct solver
    computations and required resources. This object ensures the validity of resources
    during use and releases them when they are no longer needed to prevent misuse.

    This object encompasses all functionalities of function-form API :func:`direct_solver`,
    which is a convenience wrapper around it.  The stateful object also allows for the
    amortization of preparatory costs when the same solve operation is to be performed
    with different left-hand side (LHS) and right-hand side (RHS) with the same problem
    specification (see :meth:`reset_operands` for more details).

    Using the stateful object typically involves the following steps:

    1. **Problem Specification**: Initialize the object with the defined operation and
       options.
    2. **Preparation**: Use :meth:`plan` for reordering to minimize fill-in and
       symbolic factorization for this specific direct sparse solver operation.
    3. **Execution**: Factorize and solve the system.
    4. **Resource Management**: Ensure all resources are released either by explicitly
       calling :meth:`free` or by managing the stateful object within a context manager.

    Detailed information on each step described above can be obtained by passing in a
    :class:`logging.Logger` object to :class:`DirectSolverOptions` or by setting the
    appropriate options in the root logger object, which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    Args:
        a: {a}

        b: {b}

        options: {options}

        execution: {execution}

        stream: {stream}

    Semantics:
        {semantics}

    Thread Safety:
        A :class:`DirectSolver` instance should only be used by its creating thread; it is
        not safe to use concurrently from multiple threads. The free function
        :func:`direct_solver` creates a fresh instance per call and is safe to call
        concurrently from multiple threads.

    .. note::
        PyTorch lazy flags, including conjugation (e.g., ``b.conj()``), are not supported
        for the right-hand side `b` and must be resolved by the caller (see
        :ref:`pytorch-lazy-flags`).

    .. seealso::
        :class:`DirectSolverPlanConfig`, :class:`DirectSolverFactorizationConfig`,
        :class:`DirectSolverSolutionConfig`, :class:`DirectSolverPlanInfo`,
        :class:`DirectSolverFactorizationInfo`, :class:`DirectSolverOptions`,
        :class:`ExecutionCUDA`, :class:`ExecutionHybrid`, :meth:`plan`,
        :meth:`release_operands`, :meth:`reset_operands`,
        :meth:`factorize`, :meth:`solve`.

    Examples:

        >>> import numpy as np
        >>> import scipy.sparse as sp
        >>> import nvmath

        Create a sparse float64 ndarray in CSR format on the CPU for the LHS.

        >>> n = 16
        >>> a = sp.random_array((n, n), density=0.5, format="csr", dtype="float64")

        Ensure that the randomly-generated LHS is not singular.

        >>> a += sp.diags_array([2.0] * n, format="csr", dtype="float64")

        The RHS can be a vector or matrix. Here we create a random vector.

        >>> b = np.random.rand(n).astype(dtype="float64")

        We will define a sparse direct solver operation for solving the system a @ x = b
        using the specialized sparse direct solver interface.

        >>> solver = nvmath.sparse.advanced.DirectSolver(a, b)

        Options can be provided above to control the behavior of the operation using the
        `options` argument (see :class:`DirectSolverOptions`).

        Next, plan the operation. The planning operation can be configured through
        the :class:`DirectSolverPlanConfig` interface, which is accessed through
        :attr:`plan_config`.

        >>> plan_config = solver.plan_config

        Here we set the reordering algorithm to choice 1.

        >>> ReorderingAlg = nvmath.sparse.advanced.DirectSolverReorderingAlg
        >>> plan_config.reordering_algorithm = ReorderingAlg.NESTED_DISSECTION

        Plan the operation, which reorders the system to minimize fill-in and performs the
        symbolic factorization. Planning returns a :class:`DirectSolverPlanInfo` object,
        whose attributes (such as row or column permutation) can be queried.

        >>> plan_info = solver.plan()
        >>> plan_info.col_permutation
        array([ 5,  4, 15, 13,  8, 12, 11,  9,  0, 14,  6,  3, 10,  2,  1,  7],
              dtype=int32)

        The next step is to perform the numerical factorization of the system using
        :meth:`factorize`. Similar to planning, the numerical factorization step can
        also be configured if desired.

        >>> fac_config = solver.factorization_config

        Here we set the pivot epsilon value to ``1e-14``, instead of the default ``1e-13``.

        >>> fac_config.pivot_eps = 1e-14

        Factorize the system, which returns a :class:`DirectSolverFactorizationInfo` object,
        whose attributes can be inspected. We print the Sylvester inertia here.

        >>> fac_info = solver.factorize()
        >>> fac_info.inertia
        array([0, 0], dtype=int32)

        Now solve the factorized system, and obtain the result `x` as a NumPy ndarray on
        the CPU.

        >>> x = solver.solve()

        Finally, free the object's resources. To avoid having to explicitly make this
        call, it's recommended to use the DirectSolver object as a context manager as
        shown below, if possible.

        >>> solver.free()

        .. note:: All :class:`DirectSolver` methods execute on the package current stream
            by default. Alternatively, the `stream` argument can be used to run a method on
            a specified stream.

        Let's now look at a batched solve with PyTorch operands on the GPU.

        Create a 3D complex128 PyTorch sparse tensor on the GPU representing the LHS, along
        with the corresponding RHS:

        >>> import torch
        >>> n = 8
        >>> batch = 2
        >>> device_id = 0

        Prepare sample input data. Create a diagonally-dominant random CSR matrix.

        >>> a = torch.rand(n, n, dtype=torch.complex128) + torch.diag(torch.tensor([2.0] * n))
        >>> a = torch.stack([a] * batch, dim=0)
        >>> a = a.to_sparse_csr()

        .. important:: PyTorch uses int64 for index buffers, whereas cuDSS currently
            requires int32. So we'll have to convert the indices.

        >>> a = torch.sparse_csr_tensor(
        ...     a.crow_indices().to(dtype=torch.int32),
        ...     a.col_indices().to(dtype=torch.int32),
        ...     a.values(),
        ...     size=a.size(),
        ...     device=device_id,
        ... )

        Create the RHS, which can be a matrix or vector in column-major layout.

        >>> b = torch.ones(batch, 3, n, dtype=torch.complex128, device=device_id)
        >>> b = b.permute(0, 2, 1)

        Create a :class:`DirectSolver` object encapsulating the problem specification
        described earlier and use it as a context manager.

        >>> with nvmath.sparse.advanced.DirectSolver(a, b) as solver:
        ...     plan_info = solver.plan()
        ...
        ...     # Factorize the system.
        ...     fac_info = solver.factorize()
        ...
        ...     # Solve the factorized system.
        ...     x1 = solver.solve()
        ...
        ...     # Update the RHS b in-place (see reset_operands() for an alternative).
        ...     b[...] = torch.rand(*b.shape, dtype=torch.complex128, device=device_id)
        ...
        ...     # Solve again to get the new result.
        ...     x2 = solver.solve()

        All the resources used by the object are released at the end of the block.

        Batching can be implicitly-specified as shown above, or explicitly-specified as
        a sequence for both the LHS and the RHS. This, as well as other options and
        usage patterns, are illustrated in the examples found in the
        `nvmath/examples/sparse/advanced/direct_solver
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/sparse/advanced/direct_solver>`_
        directory.
    """  # noqa: W505

    def __init__(
        self,
        a,
        b,
        *,
        options: DirectSolverOptions | dict[str, Any] | None = None,
        execution: ExecutionCUDA | ExecutionHybrid | str | dict[str, Any] | None = None,
        stream: utils.AnyStream | int | None = None,
    ):
        # Check if the required cuDSS version is available.
        _check_cudss_version()

        # Process options.
        self.options: DirectSolverOptions = utils.check_or_create_options(
            DirectSolverOptions, options, "sparse direct solver options"
        )  # type: ignore[assignment]

        # Process execution options. The default execution space is CUDA.
        self.execution_options = utils.check_or_create_one_of_options(
            (ExecutionCUDA, ExecutionHybrid), execution, "execution options", default_name="cuda"
        )
        if self.execution_options.name == "cuda":
            self.execution_options = replace(
                self.execution_options,
                hybrid_memory_mode_options=utils.check_or_create_options(
                    HybridMemoryModeOptions,
                    self.execution_options.hybrid_memory_mode_options,
                    "hybrid memory mode options",
                ),
            )

        self.logger = self.options.logger if self.options.logger is not None else logging.getLogger()
        log_info = self.logger.isEnabledFor(logging.INFO)
        log_debug = self.logger.isEnabledFor(logging.DEBUG)
        if log_info:
            self.logger.info("= SPECIFICATION PHASE =")

        # Wrap the LHS.
        self.a = wrap_cudss_supported_lhs(a)

        # The LHS can be implicitly (N-D CSR tensor) or explicitly batched (provided as a
        # sequence of CSR matrices).
        self.implicitly_batched_lhs = False
        self.explicitly_batched_lhs = isinstance(self.a, Sequence)
        if not self.explicitly_batched_lhs:
            self.implicitly_batched_lhs = self.a.num_dimensions > 2

        # For explicitly batched LHS, check that all operands are matrices.
        if self.explicitly_batched_lhs and any(a.num_dimensions > 2 for a in self.a):
            raise TypeError(
                f"""Every operator in the batched LHS provided as a sequence (explicit batching) must be a CSR matrix.
The specified LHS sequence = {a}."""
            )

        # The determination of a batched solve is purely based on the LHS. The RHS for each
        # sample in the batch for explicit batching can be a vector or matrix, with the
        # latter being considered multiple-RHS vectors as opposed to a batch. An
        # implicitly-batched RHS is always 3D or higher dimension (implicitly-batched
        # vectors are batched matrices with the last dimension of unit extent).
        self.batched = self.explicitly_batched_lhs or self.implicitly_batched_lhs

        # The LHS batch shape should be empty for explicit batching.
        self.lhs_batch_shape = None if self.explicitly_batched_lhs else tuple(self.a.shape[:-2])

        # Set the LHS package.
        if self.explicitly_batched_lhs:
            # The package is the same for explicitly batched LHS since we've have
            # successfully wrapped them.
            self.lhs_package = utils.infer_object_package(self.a[0].tensor)
        else:  # Single or implicitly-batched LHS.
            self.lhs_package = utils.infer_object_package(self.a.tensor)

        # Determine the batch count and batch indices.
        self.batch_count = 0
        self.batch_indices = None  # Needed only for implicit batching.
        if self.explicitly_batched_lhs:
            self.batch_count = len(self.a)
        elif self.implicitly_batched_lhs:
            self.batch_count = math.prod(self.lhs_batch_shape)  # type: ignore[arg-type]
            # Create the sequence of batch coordinates to use for creating batched CSR
            # matrix type.
            self.batch_indices = tuple(itertools.product(*list(map(range, self.lhs_batch_shape))))  # type: ignore

        if log_info:
            self.logger.info(f"The LHS package is {self.lhs_package}.")
        if self.explicitly_batched_lhs:
            if log_info:
                self.logger.info(f"The LHS is explicitly batched, with a batch count of {self.batch_count}.")
        elif self.implicitly_batched_lhs:
            if log_info:
                self.logger.info(
                    f"The LHS is implicitly batched with shape = {self.a.shape}, dtype = {self.a.dtype}, \
and index type = {self.a.index_type}."
                )
                self.logger.info(f"The LHS batch shape is {self.lhs_batch_shape}, with a batch count of  {self.batch_count}.")
            if log_debug:
                self.logger.debug(f"The batch indices (generated from the LHS) are: {self.batch_indices}.")

        # Wrap the RHS. It can be a N-D tensor or a sequence of matrices or vectors.
        self.rhs_batch_shape = ()
        self.implicitly_batched_rhs = self.explicitly_batched_rhs = False
        if isinstance(b, Sequence):
            self.explicitly_batched_rhs = True
            self.b: Any = tensor_wrapper.wrap_operands(b)
            # For explicitly batched RHS, check that all operands are vectors or matrices.
            if any(len(r.shape) > 2 for r in self.b):
                raise TypeError(
                    f"""Every RHS object in the batched RHS provided as a sequence (explicit batching) must be a dense matrix
or vector. The specified RHS sequence = {b}."""
                )
            rhs_batch_count = len(self.b)
        else:
            self.b = tensor_wrapper.wrap_operand(b)  # type:ignore
            self.implicitly_batched_rhs = len(self.b.shape) > 2
            self.rhs_batch_shape = tuple(self.b.shape[:-2])  # type: ignore
            if self.implicitly_batched_lhs and self.lhs_batch_shape != self.rhs_batch_shape:
                raise TypeError(
                    f"The batch shapes for the LHS {self.lhs_batch_shape} and RHS {self.rhs_batch_shape} must match."
                )
            rhs_batch_count = math.prod(self.rhs_batch_shape) if self.rhs_batch_shape else 0
            if self.batch_indices is None:
                # Create the sequence of batch coordinates to use for creating batched dense
                # matrix type.
                self.batch_indices = tuple(itertools.product(*list(map(range, self.rhs_batch_shape))))
                if log_debug:
                    self.logger.debug(f"The batch indices (generated from the RHS) are: {self.batch_indices}.")

        # cuDSS cannot apply PyTorch's lazy conjugation flag. Reject it even when the RHS is
        # copied, so that behavior doesn't depend on the memory space.
        check_no_lazy_conjugation(self.b, name="operand 'b'")

        # The LHS can be implicitly or explicitly batched, independent from how the RHS is
        # batched. So we need to check that the batch counts match.
        if rhs_batch_count != self.batch_count:
            raise TypeError(f"The batch count for the LHS {self.batch_count} and RHS {rhs_batch_count} must match.")

        # Set the RHS package.
        if self.explicitly_batched_rhs:
            # The package is the same for explicitly batched RHS since we've have
            # successfully wrapped them.
            self.rhs_package = utils.infer_object_package(self.b[0].tensor)
        else:  # Single or implicitly-batched RHS
            self.rhs_package = utils.infer_object_package(self.b.tensor)

        if log_info:
            self.logger.info(f"The RHS package is {self.rhs_package}.")
            if self.explicitly_batched_rhs:
                self.logger.info(f"The RHS is explicitly batched, with a batch count of {rhs_batch_count}.")
            elif self.implicitly_batched_rhs:
                self.logger.info(f"The RHS is implicitly batched with shape = {self.b.shape} and dtype = {self.b.dtype}")
                self.logger.info(f"The RHS batch shape is {self.rhs_batch_shape}, with a batch count of  {rhs_batch_count}.")

        # Note that while the LHS and RHS packages can be different they must be compatible
        # (such as scipy-numpy, cupyx-cupy).
        if (self.lhs_package, self.rhs_package) not in cudss_utils.COMPATIBLE_LHS_RHS_PACKAGES:
            raise TypeError(
                f"""The LHS package {self.lhs_package} and RHS package {self.rhs_package} are not part of the
compatible choices: {cudss_utils.COMPATIBLE_LHS_RHS_PACKAGES}."""
            )

        # Get key LHS attributes and perform more basic checks.
        if self.explicitly_batched_lhs:
            # For sequence, the get_[attribute]() functions check for consistency within
            # the sequence.
            self.device_id = utils.get_operands_device_id(self.a)
            self.value_type = utils.get_operands_dtype(self.a)
            self.index_type = sp_utils.get_operands_index_type(self.a)
            self.lhs_shape = shapes = tuple(o.shape for o in self.a)
            if any(len(s) != 2 or s[0] != s[1] for s in shapes):
                raise TypeError("Each object in an explicitly-batched LHS must be a CSR matrix of shape (N, N).")
            self._N = tuple(s[0] for s in shapes)
            self.lhs_nnz = tuple(o.values.size for o in self.a)
        else:  # Single or implicitly-batched LHS
            self.device_id = self.a.device_id
            self.value_type = self.a.dtype
            self.index_type = self.a.index_type
            rows, cols = self.a.shape[-2:]
            if self.a.num_dimensions < 2 or rows != cols:
                raise TypeError(
                    f"The LHS of type {type(self.a.tensor)} with shape {self.a.shape} must be a CSR matrix "
                    f"of shape (N, N) or CSR tensor with shape (..., N, N)."
                )
            self.lhs_shape = self.a.shape
            self._N = rows
            self.lhs_nnz = self.a.values.size

        # Note that torch by default uses int64 which doesn't seem to give correct results
        # for batched solves. SciPy and CuPy adapt the index type based on the dimension.
        if self.index_type not in VALID_INDEX_TYPES:
            raise TypeError(
                f"The index type {self.index_type} is not supported. The supported index types are {VALID_INDEX_TYPES}."
            )

        if self.index_type == "int64" and self.batch_count > 1:
            raise RuntimeError(
                "The index type 'int64' is not supported for batched solve. The supported index types are: "
                f"{', '.join(set(VALID_INDEX_TYPES) - {'int64'})}"
            )

        if self.value_type not in VALID_DTYPES:
            raise TypeError(
                f"The dtype (value type) {self.value_type} is not supported. The supported dtypes are {VALID_DTYPES}."
            )

        # Get key RHS attributes and perform more basic checks.
        if self.explicitly_batched_rhs:
            # For a sequence, the get_attribute functions check for consistency within
            # the sequence.
            rhs_device_id = utils.get_operands_device_id(self.b)
            rhs_value_type = utils.get_operands_dtype(self.b)
            self.rhs_shape = tuple(o.shape for o in self.b)
            self.rhs_strides = tuple(o.strides for o in self.b)
            if not check_rhs_sequence_layout(self.rhs_shape, self.rhs_strides):
                raise TypeError(
                    f"Each object in an explicitly-batched RHS {[o.tensor for o in self.b]} must be a dense matrix or vector \
with col-major layout."
                )
            # Capture the RHS solution extent for compatibility check with the LHS.
            self.rhs_n = tuple(s[0] for s in self.rhs_shape)  # sample is not batched.
        else:  # Single or implicitly-batched RHS
            rhs_device_id = self.b.device_id
            rhs_value_type = self.b.dtype
            self.rhs_shape = self.b.shape
            self.rhs_strides = self.b.strides
            if not check_dense_tensor_layout(self.rhs_shape, self.rhs_strides, explicitly_batched=False):
                raise TypeError(
                    f"The RHS of type {type(self.b.tensor)} with shape {self.b.shape} must be a matrix or vector "
                    "with col-major layout, and for implicitly-batched RHS (N-D >= 3), each matrix sample must have "
                    "non-overlapping columns and unit row stride if it has more than one row."
                )
            self.rhs_n = self.rhs_shape[-2] if len(self.rhs_shape) > 1 else self.rhs_shape[-1]

        # Consistency within LHS and RHS sequence has been checked at this point.
        # Now check that the extents match between a and b in Ax = b.
        message = "The extent N corresponding to the number of equations is not consistent between the LHS and RHS."
        if self.explicitly_batched_lhs:
            if self.explicitly_batched_rhs:
                if not all(x == y for (x, y) in zip(self._N, self.rhs_n, strict=True)):
                    raise TypeError(message)
            elif self.implicitly_batched_rhs:
                if not all(x == self.rhs_n for x in self._N):
                    raise TypeError(message)
            else:
                raise TypeError("The RHS is not batched, but the LHS is.")
        elif self.implicitly_batched_lhs:
            if self.explicitly_batched_rhs:
                if not all(x == self._N for x in self.rhs_n):
                    raise TypeError(message)
            elif self.implicitly_batched_rhs:
                if self.rhs_n != self._N:
                    raise TypeError(message)
            else:
                raise TypeError("The RHS is not batched, but the LHS is.")
        else:
            if self.rhs_n != self._N:
                raise TypeError(message)

        if self.device_id != rhs_device_id:
            raise TypeError(f"The LHS device ID {self.device_id} does not match the RHS device ID {rhs_device_id}.")

        if self.value_type != rhs_value_type:
            raise TypeError(f"The LHS dtype {self.value_type} does not match the RHS dtype {rhs_value_type}.")

        # The RHS index type is currently always set to int32.

        # The value types must currently be the same between a, x, and b.
        self.result_data_type = self.value_type

        if log_info:
            self.logger.info(f"The device_id={self.device_id}, dtype = {self.value_type}, index type = {self.index_type}.")
            self.logger.info(f"The number of equations = {self._N}.")
        if log_debug:
            self.logger.debug(f"The LHS shape = {self.lhs_shape}.")
            self.logger.debug(f"The RHS shape = {self.rhs_shape}, strides = {self.rhs_strides}.")

        # Currently the value and index types must match between the LHS and RHS.
        self.cuda_value_type = NAME_TO_DATA_TYPE[self.value_type]
        self.cuda_index_type = NAME_TO_DATA_TYPE[self.index_type]

        # For batched LHS and RHS check package, device_id, dtype, index_type is the same.
        # Check consistency between LHS and RHS (same attributes, numpy -> scipy)
        # Check that the size (_N) of each sample is consistent between LHS and RHS.

        # Set the memory space "cuda" or "cpu".
        self.memory_space = self.a[0].device if self.explicitly_batched_lhs else self.a.device

        # Set the execution space "cuda" or "hybrid".
        self.execution_space = self.execution_options.name

        # Note #1: The device ID of the result is the same as that of the operands for
        # hybrid execution since we don't copy them. Capture the original device here
        # before it's potentially changed below. Also see note #3.
        self.result_device_id = self.device_id

        # Track potential issue with copying NumPy ndarray to GPU.
        # TODO: This should be fixed when we use cuda.core for copying across memspace.
        rhs_layout_flag = self.rhs_package == "numpy" and len(self.rhs_shape) > 2 and self.implicitly_batched_rhs

        if self.device_id == "cpu":
            # For CPU operands, set the device ID based on the execution options.
            self.device_id = self.execution_options.device_id

        # Set blocking or non-blocking behavior.
        self.blocking = self.options.blocking is True or self.memory_space == "cpu"
        if self.blocking:
            self.call_prologue = "This call is blocking and will return only after the operation is complete."
        else:
            self.call_prologue = (
                "This call is non-blocking and will return immediately after the operation is launched on the device."
            )

        # As long as we restrict a stateful DirectSolver object to be used only by its
        # creating thread (see Thread Safety section in the docstring),
        # we can cache `ThreadLocalCudaScopes(...).local` here once on the
        # constructing thread, so that it always resolves to the same
        # per-thread `_Scopes`.
        self._cuda_scopes = ThreadLocalCudaScopes(self.device_id, self.blocking).local
        self._device_scope = self._cuda_scopes.device_scope

        with self._device_scope as device:
            if log_info:
                self.logger.info(
                    f"The operands' memory space is {self.memory_space}, and the execution space is on device {self.device_id}."
                )

            self.copy_across_memspace = False
            if self.execution_space == "hybrid":
                # No need to copy CPU operands.
                if self.batched:
                    raise TypeError(f"Batching is not supported for hybrid execution: {self.execution_options}.")

                # For non-batched b, matrix (multiple-RHS) is not supported for CPU memory
                # space (seems to be ignored for CUDA as well).
                if len(self.b.shape) > 1:
                    raise TypeError(
                        f"Matrix RHS (multiple RHS) is not supported for hybrid execution: {self.execution_options}."
                    )
            else:  # execute in the CUDA space.
                # The operands must be on the GPU even for *hybrid memory* mode for CUDA
                # execution.
                self.copy_across_memspace = self.memory_space != "cuda"
                # Note #3: For CUDA execution, the result's device ID should be that of the
                # execution device (self.device_id), where the operands also reside
                # (may or may not be copied, depending on their original memspace).
                # Also see note #1.
                self.result_device_id = self.device_id

            # Flag whether to copy CPU operands to GPU or not, based on execution option.
            #   - if hybrid execution, check not batched and nrhs==1. Accept CPU or GPU
            #     operands.
            #   - if hybrid memory and CUDA execution, need to copy to GPU.

            # Create the stream holder using the appropriate package for stream operations.
            # The stream-capable package is the RHS (dense) one, since the LHS package is a
            # sparse container ("scipy"/"cupyx") with no stream interface. For the execution
            # space we pass the attribute set above, which is either "cuda" or "hybrid".
            # DirectSolver only supports ExecutionCUDA and ExecutionHybrid, and the
            # factory treats "hybrid" exactly like "cuda", so it always returns a
            # StatefulCudaStreamResolver, whose __call__ returns a StreamHolder rather
            # than the protocol's StreamHolder | None. Casting once here lets mypy treat
            # every resolver call as non-optional, so we can avoid having to
            # use `type: ignore` or a None check. Relax if/when CPU execution is added.
            self._stream_resolver = cast(
                StatefulCudaStreamResolver,
                create_stream_resolver_for_stateful_api(
                    operand_package=self.rhs_package,
                    operand_device_id=self.device_id if self.memory_space == "cuda" else "cpu",
                    execution_space=self.execution_space,
                    execution_device_id=self.device_id,
                    logger=self.logger,
                ),
            )

            stream_holder = self._stream_resolver(stream)
            if log_info:
                self.logger.info(f"The specified stream for the DirectSolver ctor is {stream_holder}.")

            # cupy.asarray() doesn't preserve layout for > 2D arrays when copying from CPU
            # to GPU.
            if self.copy_across_memspace and rhs_layout_flag:
                raise TypeError(
                    f"Implicit RHS batching for NumPy ndarrays is currently not supported with CUDA execution \
since the layout cannot be preserved when copying to the GPU (shape = {self.rhs_shape}, strides = {self.rhs_strides})."
                )

            # Copy operands to device if needed.
            if self.copy_across_memspace:
                self.a = copy_single_or_sequence(self.a, self.device_id, stream_holder)
                self.b = copy_single_or_sequence(self.b, self.device_id, stream_holder)
                # PyTorch can change the layout of a strided batch during the copy.
                if (
                    self.rhs_package == "torch"
                    and self.implicitly_batched_rhs
                    and not check_dense_tensor_layout(self.b.shape, self.b.strides, explicitly_batched=False)
                ):
                    raise TypeError(
                        "The batched PyTorch RHS lost its column-major layout during the copy to the GPU. "
                        "One way to fix this is to pack the RHS on the CPU into a dense batch of "
                        "column-major matrices before passing it to the solver. "
                        f"The GPU copy has shape {self.b.shape} and strides {self.b.strides}."
                    )

            # Create (batched or not, CSR or dense) matrix pointers for the LHS and RHS.
            # The create wrappers return (dims, ptrs, matrix_ptr) where:
            #   dims: metadata arrays (shape/size) that don't change on update
            #   ptrs: device pointer arrays whose contents are updated in place
            #         inside reset_operands() / solve()
            # For non-batched cases, both dims and ptrs are empty lists.
            # The dense wrapper also returns the strides used by the descriptor.
            self.resources_a_dims, self.resources_a_ptrs, self.a_ptr = cudss_utils.create_cudss_csr_wrapper(
                self.cuda_index_type,
                self.cuda_value_type,
                self.index_type,
                self.options.sparse_system_type,
                self.options.sparse_system_view,
                self.batch_indices,
                self.a,
                stream_holder,
            )
            self.resources_b_dims, self.resources_b_ptrs, self.b_ptr, _ = cudss_utils.create_cudss_dense_wrapper(
                self.cuda_index_type, self.cuda_value_type, self.index_type, self.batch_indices, self.b, stream_holder
            )

            # Use `b` for creating the (potentially explicitly or implicitly batched)
            # solution matrix or vector. The pointers will be updated later in execute.
            (
                self.resources_x_dims,
                self.resources_x_ptrs,
                self.x_ptr,
                self.result_strides,
            ) = cudss_utils.create_cudss_dense_wrapper(
                self.cuda_index_type,
                self.cuda_value_type,
                self.index_type,
                self.batch_indices,
                self.b,
                stream_holder,
                make_compact=True,
            )

            # Track the allocation stream for pointer arrays so we can ensure proper
            # ordering before releasing them in free() (dropping references triggers
            # stream-ordered deallocation).
            self.resources_ptrs_alloc_stream = (
                stream_holder.obj if (self.resources_a_ptrs or self.resources_b_ptrs or self.resources_x_ptrs) else None
            )

            # Create or set handle, and create config and data pointers.
            if self.options.handle is not None:
                self.own_handle = False
                self.handle = self.options.handle
                if log_info:
                    self.logger.info(f"The library handle has been set to the specified value: {self.handle}.")
            else:
                self.own_handle = True
                self.handle = cudss.create()
                if log_info:
                    self.logger.info(f"The library handle has been created: {self.handle}.")

            self.config_ptr = cudss.config_create()
            self.data_ptr = cudss.data_create(self.handle)

            # Create the config interfaces for the various phases.
            self._plan_config = cudss_config_ifc.PlanConfig(self)
            self._factorization_config = cudss_config_ifc.FactorizationConfig(self)
            self._solution_config = cudss_config_ifc.SolutionConfig(self)

            # Create the data interfaces for the various phases.
            self._plan_info = cudss_data_ifc.PlanInfo(self)
            self._factorization_info = cudss_data_ifc.FactorizationInfo(self)

            # Set the threading layer, if available.
            threading_lib = get_threading_lib(self.options.multithreading_lib)
            if threading_lib is not None:
                threading_lib = _pin_threading_lib(threading_lib, self.logger)
            if threading_lib is not None:
                cudss.set_threading_layer(self.handle, threading_lib)
            else:
                self.logger.warning(
                    "No cuDSS multithreading library was found. Specify one using \
DirectSolverOptions.multithreading_lib. The performance of CPU operations like planning \
will be significantly lower than if you provide a multithreading library."
                )

            # This doesn't guarantee that the library is usable, just that it is present.
            self.multithreading = threading_lib is not None

            # Set private attributes based on the options.
            self._internal_config = cudss_config_ifc.InternalConfig(self)

            # Set hybrid execution options. We have already checked that for batching and
            # matrix RHS, which are not currently supported.
            if self.execution_space == "hybrid":
                self._internal_config.hybrid_execute_mode = 1
                num_threads = self.execution_options.num_threads
                if num_threads is not None:
                    if num_threads > 1 and threading_lib is None:
                        raise ValueError(
                            "The threading library must be specified if the number of threads is more than 1 "
                            f"(num_threads = {num_threads})."
                        )
                    self._internal_config.host_nthreads = num_threads

            # Set CUDA execution options (including hybrid memory mode).
            if self.execution_space == "cuda":
                hmo = self.execution_options.hybrid_memory_mode_options
                self._internal_config.hybrid_memory_mode = hmo.hybrid_memory_mode
                # Set device memory limit for hybrid memory.
                if hmo.hybrid_device_memory_limit is not None:
                    memory_limit = utils.get_memory_limit_from_device_id(hmo.hybrid_device_memory_limit, self.device_id)
                    if log_info:
                        self.logger.info(f"The hybrid memory limit is {formatters.MemoryStr(memory_limit)}.")
                    self._internal_config.hybrid_device_memory_limit = memory_limit
                self._internal_config.use_cuda_register_memory = hmo.register_cuda_memory

            # State tracking attributes.
            self.solver_planned = False
            self.solver_factorized = False

            # Attribute to track the last compute event needed
            # inside free() for stream ordering.
            self.last_compute_event = None

            # Track whether the user has called release_operands().
            self._operands_released = False

            if not self.blocking:
                set_async_workspace_allocator(self.handle, device, self.logger)

            # The result (solution) class is that of the wrapped RHS.
            self.result_class = self.b[0].__class__ if self.explicitly_batched_rhs else self.b.__class__

            # The result shape is a single value or a sequence, depending on whether the RHS
            # is explicitly or implicitly batched as set above.
            self.result_shape = self.rhs_shape

            self.valid_state = True
            if log_info:
                self.logger.info("The sparse direct solver operation has been created.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.free()

    def _check_valid_solver(self, *args, **kwargs):
        """
        Check if the DirectSolver object is alive and well.
        """
        if not self.valid_state:
            raise InvalidDirectSolverState("The DirectSolver object cannot be used after resources are free'd")

    def _check_valid_operands(self, *args, **kwargs):
        """
        Check if the operands are available for the operation.
        """
        what = kwargs["what"]
        if self._operands_released:
            raise RuntimeError(
                f"{what} cannot be performed after the operands have been released. "
                f"Use reset_operands() to provide new operands before performing the {what.lower()}."
            )

    def _check_planned(self, *args, **kwargs):
        what = kwargs["what"]
        if not self.solver_planned:
            raise RuntimeError(f"{what} cannot be performed before plan() has been called.")

    def _check_factorized(self, *args, **kwargs):
        what = kwargs["what"]
        if not self.solver_factorized:
            raise RuntimeError(f"{what} cannot be performed before factorize() has been called.")

    def _allocate_single_result(self, stream_holder: StreamHolder | None, log_debug):
        if log_debug:
            self.logger.debug("Beginning output (empty) tensor creation...")
            self.logger.debug(
                f"""The output tensor shape = {self.result_shape}, with strides = {self.result_strides}
                and data type '{self.result_data_type}'."""
            )
        result = utils.create_empty_tensor(
            self.result_class,
            self.result_shape,
            self.result_data_type,
            self.result_device_id,  # see notes #1.
            stream_holder=None if self.result_device_id == "cpu" else stream_holder,
            verify_strides=False,  # the strides are computed so that they are contiguous
            strides=self.result_strides,
        )
        if log_debug:
            self.logger.debug("The output (empty) tensor has been created.")
        return result

    def _allocate_batched_result(self, stream_holder: StreamHolder | None, log_debug):
        if log_debug:
            self.logger.debug("Beginning output tensor sequence creation...")
            self.logger.debug(
                f"""The output tensor sequence shape = {self.result_shape}, with strides = {self.result_strides}
                and data type '{self.result_data_type}'."""
            )
        result = tuple(
            utils.create_empty_tensor(
                self.result_class,
                shape,
                self.result_data_type,
                self.result_device_id,  # see notes #1.
                stream_holder=None if self.result_device_id == "cpu" else stream_holder,
                verify_strides=False,  # the strides are computed so that they are contiguous
                strides=strides,
            )
            for (shape, strides) in zip(self.result_shape, self.result_strides, strict=True)
        )

        if log_debug:
            self.logger.debug("The output tensor sequence has been created.")
        return result

    @property
    def plan_config(self):
        """
        An accessor to configure or query the solver planning phase attributes.

        Returns:
            A :class:`DirectSolverPlanConfig` object, whose attributes can be set (or
            queried) to configure the planning phase.

        .. seealso::
            :class:`DirectSolverPlanConfig`, :meth:`plan`.
        """
        return self._plan_config

    @property
    def factorization_config(self):
        """
        An accessor to configure or query the solver factorization phase attributes.

        Returns:
            A :class:`DirectSolverFactorizationConfig` object, whose attributes can be set
            (or queried) to configure the factorization phase.

        .. seealso::
            :class:`DirectSolverFactorizationConfig`, :meth:`factorize`.
        """
        return self._factorization_config

    @property
    def solution_config(self):
        """
        An accessor to configure or query the solver solution phase attributes.

        Returns:
            A :class:`DirectSolverSolutionConfig` object, whose attributes can be set
            (or queried) to configure the factorization phase.

        .. seealso::
            :class:`DirectSolverSolutionConfig`, :meth:`solve`.
        """
        return self._solution_config

    @property
    def plan_info(self):
        """
        An accessor to get information about the solver planning phase.

        Returns:
            A :class:`DirectSolverPlanInfo` object, whose attributes can be queried for
            information regarding the planning phase.

        .. seealso::
            :class:`DirectSolverPlanInfo`, :meth:`plan`.
        """
        return self._plan_info

    @property
    def factorization_info(self):
        """
        Query solver factorization information
        (see :class:`nvmath.sparse.advanced.DirectSolverFactorizationInfo`).
        An accessor to get information about the solver factorization phase.

        Returns:
            A :class:`DirectSolverFactorizationInfo` object, whose attributes can be
            queried for information regarding the factorization phase.

        .. seealso::
            :class:`DirectSolverFactorizationInfo`, :meth:`factorize`.
        """
        return self._factorization_info

    @utils.precondition(_check_valid_solver)
    def reset_operands(
        self,
        *,
        a=None,
        b=None,
        stream: utils.AnyStream | int | None = None,
    ):
        """
        Reset one or both operands held by this :class:`DirectSolver` instance.

        .. versionchanged:: 0.9
            All parameters are now keyword-only.

        Args:
            a: {a}

            b: {b}

            stream: {stream}

        Semantics:
            - Only the operands explicitly passed are updated. At least one operand
              is required (all of them after :meth:`release_operands`), otherwise
              a :class:`ValueError` is raised.

            - This method will perform various checks on the new operands to make sure:

              - The shapes, index and data types match those of the old ones.
              - The packages that the operands belong to match those of the old ones.
              - If input tensors are on GPU, the device must match.
              - The number of stored elements in ``a`` matches the original count.
                For an explicitly batched input, the count must match for each matrix.
              - The strides of ``b`` match the original strides.

            - After replacing ``a``, call :meth:`plan` and :meth:`factorize` again
              if ``a`` is on the GPU, if execution is hybrid, or if the operands
              were released with :meth:`release_operands`. A change to the sparsity
              pattern also requires both calls.

            - With CPU operands and CUDA execution, the plan can be reused when the
              solver reuses its GPU buffers and the sparsity pattern is unchanged.
              See :meth:`factorize` for when the factors must be recomputed.

        Examples:

            >>> import cupy as cp
            >>> import cupyx.scipy.sparse as sp
            >>> import nvmath

            Prepare sample input data.

            >>> n = 8
            >>> a = sp.random(n, n, density=0.15, format="csr", dtype="float64")
            >>> a += sp.diags([2.0] * n, format="csr", dtype="float64")

            Create the RHS, which can be a matrix or vector in column-major layout.

            >>> b = cp.ones((n,), dtype="float64")

            Specify, plan, factorize and solve a @ x = b. Use the stateful object as a
            context manager to automatically release resources.

            >>> with nvmath.sparse.advanced.DirectSolver(a, b) as solver:
            ...     # Plan the operation.
            ...     plan_info = solver.plan()
            ...
            ...     # Factorize the system.
            ...     fac_info = solver.factorize()
            ...
            ...     # Solve the factorized system for the first result.
            ...     x1 = solver.solve()
            ...
            ...     # Reset the RHS to a new CuPy ndarray.
            ...     c = cp.random.rand(n, dtype="float64")
            ...     solver.reset_operands(b=c)
            ...
            ...     # Solve for the second result corresponding to the updated operands.
            ...     x2 = solver.solve()

            .. tip:: If only a subset of operands are reset, the operands that are not
                reset hold their original values.

            Resetting only the RHS reuses the plan and factorization.

            For the particular example above, the operands are on the GPU, so
            calling :meth:`reset_operands` only updates internal references
            and is efficient. An alternative for that case would be to modify the
            the operand `b` in-place, i.e, replacing ``solver.reset_operands(b=c)``
            with ``b[:]=c``, but doing so triggers a copy of the data and
            has performance implications.

            .. danger:: Updating the operand in-place can only yield the expected result
                under the additional constraints below:

                - The operand is on the GPU (more precisely, the operand memory space should
                  be accessible from the execution space).

                - The user has called :meth:`factorize` if needed (they are not relying on
                  iterative refinement for example)

            For more details, please refer to `the reset operand example
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/sparse/advanced/direct_solver/example05_reset_operands.py>`_.
        """
        # If operands have been released, all required operands must be provided.
        if self._operands_released:
            if a is None or b is None:
                raise ValueError("After release_operands(), both 'a' and 'b' must be provided to reset_operands().")
        elif a is None and b is None:
            # All arguments are None: there is nothing to update, so reject the call.
            raise ValueError("reset_operands() requires at least one operand to be provided.")

        # Reject a lazily conjugated RHS before the LHS is updated.
        if b is not None:
            check_no_lazy_conjugation(
                tensor_wrapper.wrap_operands(b) if isinstance(b, Sequence) else tensor_wrapper.wrap_operand(b),
                name="operand 'b'",
            )

        with self._device_scope:
            stream_holder = self._stream_resolver(stream)

            # Update LHS.
            if a is not None:
                if isinstance(a, Sequence) and not self.explicitly_batched_lhs:
                    raise TypeError(
                        f"The specified type for 'a' is a sequence while the original type is {type(self.a.tensor)}."
                    )

                # Wrap A.
                a = wrap_cudss_supported_lhs(a)

                explicitly_batched = isinstance(a, Sequence)
                if explicitly_batched:
                    # Successfully wrapping A means that these package is the same for all
                    # sparse operands.
                    lhs_package = utils.infer_object_package(a[0].tensor)
                    # The get_() helpers ensure that the attributes are the same for all
                    # operands.
                    device_id = utils.get_operands_device_id(a)
                    memory_space = a[0].device
                    value_type = utils.get_operands_dtype(a)
                    index_type = sp_utils.get_operands_index_type(a)

                    shape = tuple(o.shape for o in a)
                    nnz = tuple(o.values.size for o in a)

                else:  # Single or implicitly-batched LHS
                    lhs_package = utils.infer_object_package(a.tensor)
                    device_id = a.device_id
                    memory_space = a.device
                    value_type = a.dtype
                    index_type = a.index_type

                    shape = a.shape
                    nnz = a.values.size

                # Check package, device ID, dtype, and index type.
                if lhs_package != self.lhs_package:
                    raise TypeError(f"The package for 'a' ({lhs_package}) doesn't match the original one ({self.lhs_package}).")

                if memory_space != self.memory_space:
                    raise TypeError(
                        f"The memory space for 'a' ({memory_space}) doesn't match the original one ({self.memory_space})."
                    )

                if device_id != "cpu" and device_id != self.device_id:
                    raise TypeError(f"The device id for 'a' ({device_id}) doesn't match the original one ({self.device_id}).")

                if value_type != self.value_type:
                    raise TypeError(f"The dtype for 'a' ({value_type}) doesn't match the original one ({self.value_type}).")

                if index_type != self.index_type:
                    raise TypeError(
                        f"The index type for 'a' ({index_type}) doesn't match the original one ({self.index_type})."
                    )

                # Checking that the shape is consistent also checks the batch count for both
                # implicit and explicit batching.
                if shape != self.lhs_shape:
                    raise TypeError(f"The shape of 'a' ({shape}) doesn't match the original one ({self.lhs_shape}).")

                if nnz != self.lhs_nnz:
                    raise TypeError(f"The number of non-zeros of 'a' ({nnz}) doesn't match the original one ({self.lhs_nnz}).")

                # Copy operand if needed, and replace object reference.
                if self.copy_across_memspace:
                    # Copy operand into original buffer if it exists or create new ones.
                    log_warning = False
                    if explicitly_batched:
                        if not self._operands_released:
                            for x, y in zip(self.a, a, strict=True):
                                x.copy_(y, stream_holder)
                        else:
                            self.a = [x.to(self.device_id, stream_holder) for x in a]
                            log_warning = True
                    else:
                        if not self._operands_released:
                            self.a.copy_(a, stream_holder)
                        else:
                            self.a = a.to(self.device_id, stream_holder)
                            log_warning = True
                    if log_warning:
                        self.logger.warning(
                            "The LHS buffer pointers have changed when copying between CPU-GPU, which requires calling \
plan() and factorize() again even if the sparsity structure is identical."
                        )
                else:
                    # Invalidate the plan, since the buffer pointers could have changed.
                    self.solver_planned = self.solver_factorized = False
                    self.logger.warning(
                        "The specified LHS may have different buffers for the compressed row or column "
                        "indices or values, which requires calling plan() and factorize() again even if the "
                        "sparsity structure is identical. To avoid this, it is recommended to update the "
                        "values in place and refactorize if needed."
                    )
                    self.a = a

                # Update the pointer values in the existing device buffers.
                cudss_utils.update_cudss_csr_ptr_wrapper(
                    existing_ptrs=self.resources_a_ptrs,
                    lhs_ptr=self.a_ptr,
                    batch_indices=self.batch_indices,
                    new_lhs=self.a,
                    stream_holder=stream_holder,
                )

                self.logger.warning(
                    "Resetting the LHS 'a' typically requires calling factorize() again. An exception is the use of \
iterative refinement during solve(), but it's the user's responsibility to check that the solution has converged."
                )

            # Update RHS.
            if b is not None:
                # Wrap b.
                explicitly_batched = isinstance(b, Sequence)
                if explicitly_batched:
                    b = tensor_wrapper.wrap_operands(b)
                    rhs_package = utils.get_operands_package(b)

                    # The get_() helpers ensure that the attributes are the same for all
                    # operands.
                    device_id = utils.get_operands_device_id(b)
                    memory_space = b[0].device
                    value_type = utils.get_operands_dtype(b)
                    shape = tuple(o.shape for o in b)
                    strides = tuple(o.strides for o in b)
                else:  # Single or implicitly-batched RHS
                    b = tensor_wrapper.wrap_operand(b)
                    rhs_package = utils.infer_object_package(b.tensor)

                    device_id = b.device_id
                    memory_space = b.device
                    value_type = b.dtype
                    shape = b.shape
                    strides = b.strides

                # Check package, device ID, shape, strides, and dtype.
                if rhs_package != self.rhs_package:
                    raise TypeError(f"The package for 'b' ({rhs_package}) doesn't match the original one ({self.rhs_package}).")

                if memory_space != self.memory_space:
                    raise TypeError(
                        f"The memory space for 'b' ({memory_space}) doesn't match the original one ({self.memory_space})."
                    )

                if device_id != "cpu" and device_id != self.device_id:
                    raise TypeError(f"The device id for 'b' ({device_id}) doesn't match the original one ({self.device_id}).")

                if value_type != self.value_type:
                    raise TypeError(f"The dtype for 'b' ({value_type}) doesn't match the original one ({self.value_type}).")

                # Checking that the shape is consistent also checks the batch count for both
                # implicit and explicit batching.
                if shape != self.rhs_shape:
                    raise TypeError(f"The shape of 'b' ({shape}) doesn't match the original one ({self.rhs_shape}).")

                if strides != self.rhs_strides:
                    raise TypeError(f"The strides of 'b' ({strides}) don't match the original one ({self.rhs_strides}).")

                # Copy operand if needed, and replace object reference.
                if self.copy_across_memspace:
                    # Copy operand into original buffer if it exists or create new ones.
                    if explicitly_batched:
                        if not self._operands_released:
                            for x, y in zip(self.b, b, strict=True):
                                x.copy_(y, stream_holder)
                        else:
                            self.b = [x.to(self.device_id, stream_holder) for x in b]
                    else:
                        if not self._operands_released:
                            self.b.copy_(b, stream_holder)
                        else:
                            self.b = b.to(self.device_id, stream_holder)
                else:
                    self.b = b

                # Update the pointer values in the existing device buffers.
                cudss_utils.update_cudss_dense_ptr_wrapper(
                    existing_ptrs=self.resources_b_ptrs,
                    rhs_ptr=self.b_ptr,
                    batch_indices=self.batch_indices,
                    new_rhs=self.b,
                    stream_holder=stream_holder,
                )

            # Clear the operands released flag
            self._operands_released = False

    def _reset_operands_unchecked_cross_memspace(self, a, b, stream):
        """
        (private) Reset operands unchecked for cross-memspace scenario,
        i.e., when a copy across memory spaces is required.
        """
        # We need to create a stream holder here because for this
        # cross-memspace scenario, we need to copy the operands across memory spaces.
        stream_holder = self._stream_resolver(stream)

        if a is not None:
            a = sp_utils.wrap_sparse_operands(a)
            if self.explicitly_batched_lhs:
                if not self._operands_released:
                    for x, y in zip(self.a, a, strict=True):
                        x.copy_(y, stream_holder)
                else:
                    self.a = [x.to(self.device_id, stream_holder) for x in a]
            else:
                if not self._operands_released:
                    self.a.copy_(a, stream_holder)
                else:
                    self.a = a.to(self.device_id, stream_holder)

            cudss_utils.update_cudss_csr_ptr_wrapper(
                existing_ptrs=self.resources_a_ptrs,
                lhs_ptr=self.a_ptr,
                batch_indices=self.batch_indices,
                new_lhs=self.a,
                stream_holder=stream_holder,
            )

        if b is not None:
            b = tensor_wrapper.wrap_operands(b) if self.explicitly_batched_rhs else tensor_wrapper.wrap_operand(b)
            if self.explicitly_batched_rhs:
                if not self._operands_released:
                    for x, y in zip(self.b, b, strict=True):
                        x.copy_(y, stream_holder)
                else:
                    self.b = [x.to(self.device_id, stream_holder) for x in b]
            else:
                if not self._operands_released:
                    self.b.copy_(b, stream_holder)
                else:
                    self.b = b.to(self.device_id, stream_holder)

            cudss_utils.update_cudss_dense_ptr_wrapper(
                existing_ptrs=self.resources_b_ptrs,
                rhs_ptr=self.b_ptr,
                batch_indices=self.batch_indices,
                new_rhs=self.b,
                stream_holder=stream_holder,
            )

    def _reset_operands_unchecked_same_memspace(self, a, b, stream):
        """
        (private) Reset operands unchecked for not cross-memspace scenario,
        i.e., when no copy across memory spaces is required and we can
        directly reference the user-provided operands.
        """
        # The stream holder is created lazily because the non-batched paths
        # (update_cudss_*_matrix_ptr inside cudss_utils.update_cudss_*_ptr_wrapper)
        # do not need one, so avoid it if we can, since it has non-trivial overhead.
        stream_holder = None
        if self.batched:
            stream_holder = self._stream_resolver(stream)

        if a is not None:
            if self.explicitly_batched_lhs:
                for ai_wrapper, ai_raw in zip(self.a, a, strict=True):
                    ai_wrapper.reset_unchecked_keeping_shell(ai_raw)
            else:
                self.a.reset_unchecked_keeping_shell(a)

            cudss_utils.update_cudss_csr_ptr_wrapper(
                existing_ptrs=self.resources_a_ptrs,
                lhs_ptr=self.a_ptr,
                batch_indices=self.batch_indices,
                new_lhs=self.a,
                stream_holder=stream_holder,
            )
            self.solver_planned = self.solver_factorized = False

        if b is not None:
            if self.explicitly_batched_rhs:
                for bi_wrapper, bi_raw in zip(self.b, b, strict=True):
                    bi_wrapper.tensor = bi_raw
            else:
                self.b.tensor = b

            cudss_utils.update_cudss_dense_ptr_wrapper(
                existing_ptrs=self.resources_b_ptrs,
                rhs_ptr=self.b_ptr,
                batch_indices=self.batch_indices,
                new_rhs=self.b,
                stream_holder=stream_holder,
            )

    def reset_operands_unchecked(
        self,
        *,
        a=None,
        b=None,
        stream: utils.AnyStream | int | None = None,
    ):
        """
        {reset_operands_unchecked}
        """
        with self._device_scope:
            if self.copy_across_memspace:
                self._reset_operands_unchecked_cross_memspace(a, b, stream)
            else:
                self._reset_operands_unchecked_same_memspace(a, b, stream)

            self._operands_released = False

    @utils.precondition(_check_valid_solver)
    def release_operands(self):
        """
        {release_operands}
        """
        if self._operands_released:
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("Operands have already been released; nothing to do.")
            return

        with self._device_scope:
            # When copy_across_memspace is False
            # (CUDA execution with GPU operands, or hybrid execution), self.a
            # and self.b hold direct references to user-provided tensors.
            # When copy_across_memspace is True (CUDA execution with CPU operands),
            # self.a and self.b hold internal device mirrors.
            # In both cases, for both a and b, we release the tensor references
            # held by the wrapper objects while keeping the wrapper alive.
            # This achieves the desired effect while preserving any metadata
            # (shape, device, etc.) so that reset_operands_unchecked can reuse.

            if self.explicitly_batched_lhs:
                for ai in self.a:
                    ai.release_keeping_shell()
            else:
                self.a.release_keeping_shell()

            if self.explicitly_batched_rhs:
                for bi in self.b:
                    bi.tensor = None
            else:
                self.b.tensor = None

            self._operands_released = True
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("User-provided operands have been released.")

    @utils.precondition(_check_valid_solver)
    @utils.precondition(_check_valid_operands, "Planning")
    def plan(self, *, stream: utils.AnyStream | int | None = None):
        """
        Plan the sparse direct solve (reordering to minimize fill-in, and symbolic
        factorization). The planning phase can be optionally configured through
        the property :attr:`plan_config` (an object of type
        :class:`DirectSolverPlanConfig`). Planning returns a :class:`DirectSolverPlanInfo`
        object, which can also be accessed through the property :attr:`plan_info`.

        Args:
            stream: {stream}

        Returns:
            A :class:`DirectSolverPlanInfo` object, whose attributes can be queried for
            information regarding the plan.

        .. seealso::
            :attr:`plan_config`, :class:`DirectSolverPlanConfig`,
            :class:`DirectSolverPlanInfo`.

        Examples:

            >>> import cupy as cp
            >>> import cupyx.scipy.sparse as sp
            >>> import nvmath

            Prepare sample input data.

            >>> n = 8
            >>> a = sp.random(n, n, density=0.5, format="csr", dtype="float64")
            >>> a += sp.diags([2.0] * n, format="csr", dtype="float64")

            Create the RHS, which can be a matrix or vector in column-major layout.

            >>> b = cp.ones((n,), dtype="float64")

            Specify, configure, and plan a @ x = b. Use the stateful object as a context
            manager to automatically release resources.

            >>> with nvmath.sparse.advanced.DirectSolver(a, b) as solver:
            ...     # Configure the reordering algorithm for the plan.
            ...     plan_config = solver.plan_config
            ...     plan_config.reordering_algorithm = (
            ...         nvmath.sparse.advanced.DirectSolverReorderingAlg.NESTED_DISSECTION
            ...     )
            ...     # Plan the operation using the specified plan configuration, which
            ...     # returns a DirectSolverPlanInfo object.
            ...     plan_info = solver.plan()
            ...     # Query the column permutation, memory estimates, ...
            ...     col_perm = plan_info.col_permutation

        Further examples can be found in the `nvmath/examples/sparse/advanced/direct_solver
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/sparse/advanced/direct_solver>`_
        directory.
        """  # noqa: W505
        with self._device_scope:
            r = self._execute(phase=cudss.Phase.ANALYSIS, stream=stream)
            self.solver_planned = True
            return r

    @utils.precondition(_check_valid_solver)
    @utils.precondition(_check_planned, "Factorization")
    @utils.precondition(_check_valid_operands, "Factorization")
    def factorize(self, *, stream: utils.AnyStream | int | None = None):
        """
        Factorize the system of equations. Numerical factorization is required each time
        the values in the LHS change, unless (for example) iterative refinement is used
        during the solve and it converges (see :attr:`solution_config`).

        This phase can be optionally configured through the property
        :attr:`factorization_config` (an object of type
        :class:`DirectSolverFactorizationConfig`). Factorization returns a
        :class:`DirectSolverFactorizationInfo` object, which can also be accessed through
        the property :attr:`factorization_info`.

        Args:
            stream: {stream}

        Returns:
            A :class:`DirectSolverFactorizationInfo` object, whose attributes can be
            queried for information regarding the numerical factorization.

        .. seealso::
            :attr:`factorization_config`, :class:`DirectSolverFactorizationConfig`,
            :class:`DirectSolverFactorizationInfo`.

        Examples:

            >>> import cupy as cp
            >>> import cupyx.scipy.sparse as sp
            >>> import nvmath

            Prepare sample input data.

            >>> n = 8
            >>> a = sp.random(n, n, density=0.25, format="csr", dtype="float64")
            >>> a += sp.diags([2.0] * n, format="csr", dtype="float64")

            Create the RHS, which can be a matrix or vector in column-major layout.

            >>> b = cp.ones((n, 2), dtype="float64", order="F")

            Specify, plan, and factorize a @ x = b. Use the stateful object as a context
            manager to automatically release resources.

            >>> with nvmath.sparse.advanced.DirectSolver(a, b) as solver:
            ...     # Plan the operation (configure if desired).
            ...     plan_info = solver.plan()
            ...     # (Optionally) configure the factorization.
            ...     fac_config = solver.factorization_config
            ...     fac_config.pivot_eps = 1e-14
            ...     # Factorize using the specified factorization configuration, which
            ...     # returns a DirectSolverFactorizationInfo object.
            ...     fac_info = solver.factorize()
            ...     # Query the number of non-zeros, inertia, ...
            ...     fac_info.lu_nnz
            40

        Further examples can be found in the `nvmath/examples/sparse/advanced/direct_solver
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/sparse/advanced/direct_solver>`_
        directory.
        """
        with self._device_scope:
            r = self._execute(phase=cudss.Phase.FACTORIZATION, stream=stream)
            self.solver_factorized = True
            return r

    @utils.precondition(_check_valid_solver)
    @utils.precondition(_check_planned, "Solver")
    @utils.precondition(_check_factorized, "Solver")
    @utils.precondition(_check_valid_operands, "Solver")
    def solve(self, *, stream: utils.AnyStream | int | None = None):
        """
        Solve the factorized system of equations.

        This phase can be optionally configured through the property
        :attr:`solution_config` (an object of type
        :class:`DirectSolverSolutionConfig`).

        Args:
            stream: {stream}

        Returns:
           {result}

        .. seealso::
            :attr:`solution_config`, :class:`DirectSolverSolutionConfig`.

        Examples:

            >>> import cupy as cp
            >>> import cupyx.scipy.sparse as sp
            >>> import nvmath

            Prepare sample input data.

            >>> n = 8
            >>> a = sp.random(n, n, density=0.25, format="csr", dtype="float64")
            >>> a += sp.diags([2.0] * n, format="csr", dtype="float64")

            Create the RHS, which can be a matrix or vector in column-major layout.

            >>> b = cp.ones((n, 2), dtype="float64", order="F")

            Specify, plan, factorize, and solve a @ x = b for x. Use the stateful
            object as a context manager to automatically release resources.

            >>> with nvmath.sparse.advanced.DirectSolver(a, b) as solver:
            ...     # Plan the operation (configure if desired).
            ...     plan_info = solver.plan()
            ...     # Factorize the system (configure if desired).
            ...     fac_info = solver.factorize()
            ...     # (Optionally) configure the solve.
            ...     solution_config = solver.solution_config
            ...     solution_config.ir_num_steps = 10
            ...     # Solve the system based on the solution configuration set above.
            ...     x = solver.solve()

        Further examples can be found in the `nvmath/examples/sparse/advanced/direct_solver
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/sparse/advanced/direct_solver>`_
        directory.
        """
        with self._device_scope:
            return self._execute(phase=cudss.Phase.SOLVE, stream=stream)

    def _execute(self, *, phase: cudss.Phase, stream=None):
        """
        For internal use only. Execute the specified operation (reordering, factorization,
        and solve).

        Args:
            phase: The operation phase (as Python `int` or enumeration of type Phase).

            stream: {stream}

        Returns:
            {plan|factorization]_info object for reordering and factorization, and the
            solution in the expected memory space for solve.
        """

        assert phase in (cudss.Phase.ANALYSIS, cudss.Phase.FACTORIZATION, cudss.Phase.SOLVE), "Internal error."

        log_info = self.logger.isEnabledFor(logging.INFO)

        scopes = self._cuda_scopes
        # The public phase method already holds the device scope.
        stream_holder = self._stream_resolver(stream)
        cudss.set_stream(self.handle, stream_holder.ptr)

        # Allocate result for only the solve phase and update the pointer.
        result = None
        if phase == cudss.Phase.SOLVE:
            # The result can be either a single tensor or a sequence of tensors,
            # depending on whether the RHS is explicitly batched.
            result_allocator = self._allocate_batched_result if self.explicitly_batched_rhs else self._allocate_single_result
            result = result_allocator(stream_holder, self.logger.isEnabledFor(logging.DEBUG))

            # Update the pointer values in the existing device buffers.
            cudss_utils.update_cudss_dense_ptr_wrapper(
                existing_ptrs=self.resources_x_ptrs,
                rhs_ptr=self.x_ptr,
                batch_indices=self.batch_indices,
                new_rhs=result,
                stream_holder=stream_holder,
            )

        if log_info:
            self.logger.info(f"Starting solver phase {phase.name}...")
            self.logger.info(f"{self.call_prologue}")

        with scopes.launch_scope(stream_holder, timing=log_info) as (
            self.last_compute_event,
            elapsed,
        ):
            cudss.execute(self.handle, phase, self.config_ptr, self.data_ptr, self.a_ptr, self.x_ptr, self.b_ptr)

        if log_info and elapsed.data is not None:
            self.logger.info(f"The solver phase {phase.name} took {elapsed.data:.3f} ms to complete.")

        if phase == cudss.Phase.ANALYSIS:
            return self.plan_info

        if phase == cudss.Phase.FACTORIZATION:
            return self.factorization_info

        assert result is not None, "Internal Error."

        # Ideally, we should set the x_ptr to 0, but this adds overhead for the batched
        # case.

        # Copy result to required memory spaces if needed.
        if self.copy_across_memspace:
            result = copy_single_or_sequence(result, "cpu", stream_holder)

        # Extract the result tensor from the wrapped result for the solution phase.
        if isinstance(result, Sequence):
            out = tuple(r.tensor for r in result)
        else:
            out = result.tensor

        return out

    def free(self):
        """Free DirectSolver resources.

        It is recommended that the :class:`DirectSolver` object be used within a context,
        but if it is not possible then this method must be called explicitly to ensure
        that the sparse direct solver resources (especially internal library objects) are
        properly cleaned up.
        """

        if not self.valid_state:
            return
        with self._device_scope:
            try:
                # Ensure ordering with respect to the last computation
                # to avoid race conditions when releasing internal resources.
                if self.last_compute_event is not None:
                    if self.resources_ptrs_alloc_stream is not None:
                        self.resources_ptrs_alloc_stream.wait(self.last_compute_event)
                    self.last_compute_event = None

                # Currently, workspace is allocated internally by the library.

                # Release internal resource references.
                self.resources_a_dims = self.resources_a_ptrs = None
                self.resources_b_dims = self.resources_b_ptrs = None
                self.resources_x_dims = self.resources_x_ptrs = None
                self.resources_ptrs_alloc_stream = None
                self.a = self.b = None

                # Free matrix pointers.
                cudss.matrix_destroy(self.x_ptr)
                cudss.matrix_destroy(self.b_ptr)
                cudss.matrix_destroy(self.a_ptr)
                self.x_ptr = self.b_ptr = self.a_ptr = None

                # Free config and data pointers.
                cudss.data_destroy(self.handle, self.data_ptr)
                cudss.config_destroy(self.config_ptr)
                self.data_ptr = self.config_ptr = None

                # Free handle if we own it.
                if self.handle is not None and self.own_handle:
                    cudss.destroy(self.handle)
                    self.handle, self.own_handle = None, False

                # Set all attributes to None except for logger and valid_state.
                for attr in list(vars(self)):
                    if attr not in {"logger", "valid_state"}:
                        setattr(self, attr, None)

            except Exception as e:
                self.logger.critical("Internal error: only part of the DirectSolver object's resources have been released.")
                self.logger.critical(str(e))
                raise e
            finally:
                self.valid_state = False

            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("The DirectSolver object's resources have been released.")


@utils.docstring_decorator(SHARED_DSS_DOCUMENTATION, skip_missing=False)
def direct_solver(
    a,
    b,
    /,
    *,
    options: DirectSolverOptions | dict[str, Any] | None = None,
    plan_preferences: DirectSolverPlanPreferences | None = None,
    factorization_preferences: DirectSolverFactorizationPreferences | None = None,
    solution_preferences: DirectSolverSolutionPreferences | None = None,
    execution: ExecutionCUDA | ExecutionHybrid | str | dict[str, Any] | None = None,
    stream: utils.AnyStream | int | None = None,
):
    """
    Solve :math:`a @ x = b` for :math:`x`. This function-form API is a wrapper around the
    stateful :class:`DirectSolver` object APIs and is meant for *single* use (the user needs
    to perform just one sparse direct solve, for example), in which case there is no
    possibility of amortizing preparatory costs.

    Detailed information on what's happening within this function can be obtained by passing
    in a :class:`logging.Logger` object to :class:`DirectSolverOptions` or by setting the
    appropriate options in the root logger object, which is used by default:

    >>> import logging
    >>> logging.basicConfig(
    ...     level=logging.INFO,
    ...     format="%(asctime)s %(levelname)-8s %(message)s",
    ...     datefmt="%m-%d %H:%M:%S",
    ... )

    A user can select the desired logging level and, in general, take advantage of all of
    the functionality offered by the Python :mod:`logging` module.

    Args:
        a: {a}

        b: {b}

        options: {options}

        plan_preferences: {plan_preferences}

        factorization_preferences: {factorization_preferences}

        solution_preferences: {solution_preferences}

        execution: {execution}

        stream: {stream}

    Returns:
        {result}

    .. _Semantics:

    Semantics:
        {semantics}

    .. seealso::
        :class:`DirectSolver`, :class:`DirectSolverOptions`, :class:`ExecutionCUDA`,
        :class:`ExecutionHybrid`.

    Examples:

        >>> import cupy as cp
        >>> import cupyx.scipy.sparse as sp
        >>> import nvmath

        Create a sparse float32 ndarray in CSR format on the CPU for the LHS.

        >>> n = 16
        >>> a = sp.random(n, n, density=0.5, format="csr", dtype="float32")

        Ensure that the randomly-generated LHS is not singular.

        >>> a += sp.diags([2.0] * n, format="csr", dtype="float32")

        The RHS can be a vector or matrix. Here we create a random matrix with 4 columns
        (indicating 4 vectors to be solved for) in column-major format.

        >>> b = cp.random.rand(4, n, dtype="float32").T

        Solve a @ x = b for x.

        >>> x = nvmath.sparse.advanced.direct_solver(a, b)

        Batching can be specified, explicitly or implicitly, following the semantics
        described above. Here we explicitly batch the LHS since CuPy doesn't support 3D CSR,
        while we implicitly batch the RHS.

        Create an explicit batch of two CSR matrices:

        >>> batch = 2
        >>> a = [a] * batch
        >>> a[1] *= 10.0

        Create a 3D ndarray, with each sample in the batch having column-major layout.

        >>> b = cp.random.rand(batch, 4, n, dtype="float32").transpose(0, 2, 1)

        Solve the batched system a @ x = b for x, where x has the same shape as b.

        >>> x = nvmath.sparse.advanced.direct_solver(a, b)

        Options can be provided to the sparse direct solver using
        :class:`DirectSolverOptions`, and the execution space can be specified using the
        ``execution`` option. Refer to :class:`DirectSolver` and the GitHub link below for
        examples.

    Notes:

        - This function is a convenience wrapper around :class:`DirectSolver` and is
          specifically meant for *single* use.

    Further examples can be found in the `nvmath/examples/sparse/advanced/direct_solver
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/sparse/advanced/direct_solver>`_
    directory.
    """

    with DirectSolver(
        a,
        b,
        options=options,
        execution=execution,
        stream=stream,
    ) as solver:
        # Update the configurations with the provided preferences if any.
        if plan_preferences is not None:
            update_config_with_preferences(solver.plan_config, plan_preferences)
        if factorization_preferences is not None:
            update_config_with_preferences(solver.factorization_config, factorization_preferences)
        if solution_preferences is not None:
            update_config_with_preferences(solver.solution_config, solution_preferences)

        # Planning and factorization information cannot be returned without making copies
        # because of scope (the interfaces need the solver object, which is released when
        # the function returns).
        solver.plan(stream=stream)

        solver.factorize(stream=stream)

        r = solver.solve(stream=stream)

    return r
