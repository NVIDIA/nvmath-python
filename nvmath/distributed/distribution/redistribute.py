# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = ["Redistribute", "redistribute"]

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

import nvmath.distributed
from nvmath import memory
from nvmath._internal._strides_helpers import compute_strides
from nvmath._internal.cuda_scopes import ThreadLocalCudaScopes
from nvmath._internal.stream.resolution import StatefulCudaStreamResolver, create_stream_resolver_for_stateful_api
from nvmath._internal.utils import check_no_lazy_conjugation, lazy_conjugation_error
from nvmath._internal.workspace import Workspace, get_pinned_memory_resource
from nvmath.bindings import (
    cufftMp,  # type: ignore
    nvshmem,  # type: ignore
)
from nvmath.distributed._internal import tensor_wrapper
from nvmath.distributed._internal.nvshmem import NvshmemMemoryManager
from nvmath.distributed._internal.tensor_ifc import DistributedTensor
from nvmath.distributed.distribution import (
    BlockCyclic,
    Box,
    ConvertDistributionError,
    Distribution,
)
from nvmath.distributed.process_group import ReductionOp
from nvmath.distributed.tensor._internal.collective_tensor_layout import CollectiveTensorLayout
from nvmath.internal import utils
from nvmath.internal.package_wrapper import AnyStream

from ._configuration import RedistributeOptions

# cuTENSORMp wrappers.
from ._internal.wrappers import Handle, RedistributionDescriptor, RedistributionPlan, TensorDescriptor


@dataclass
class TensorLayout:
    """An internal data class for capturing the tensor layout."""

    shape: Sequence[int]
    strides: Sequence[int]


@dataclass
class _ProblemSpec:
    """This is used in a custom reduction to check that the Redistribute problem
    specification is consistent across processes, and to infer global information
    (e.g shape and memory layout)."""

    @dataclass
    class Options:
        """
        This is used for _ProblemSpec instead of ._configuration.RedistributeOptions
        because it's going to be serialized as part of the custom reduction of the
        _ProblemSpec, and we want to control which fields are included (for example
        we don't need the logger).
        """

        def __init__(self, options: RedistributeOptions):
            self.blocking = options.blocking
            self.result_layout = options.result_layout  # type: ignore

        blocking: Literal[True, "auto"]
        result_layout: Literal["auto", "C", "F"] | tuple[int, ...]

    shape: tuple[int, ...]  # operand local shape
    tensor_layout: CollectiveTensorLayout
    operand_dtype: str  # str because TensorHolder.dtype returns str
    package: Literal["numpy", "cupy", "torch"]  # operand package
    memory_space: Literal["cuda", "cpu"]  # operand memory space
    input_distribution: Distribution
    output_distribution: Distribution
    options: Options  # Redistribute options
    rank: int  # only valid if is_leaf=True

    # Global number of elements in the operand (calculated as part of the reduction).
    global_size: int = 0
    # is_leaf=True means that this is the _ProblemSpec of a process before reducing
    # with that of another process.
    is_leaf: bool = True


SHARED_REDISTRIBUTE_DOCUMENTATION = utils.COMMON_SHARED_DOC_MAP.copy()
SHARED_REDISTRIBUTE_DOCUMENTATION.update(
    {
        "operand": SHARED_REDISTRIBUTE_DOCUMENTATION["operand"],
        #
        "options": """\
Specify options for Redistribute as a :class:`RedistributeOptions` object. Alternatively, a `dict`
containing the parameters for the ``RedistributeOptions`` constructor can also be provided. If not
specified, the value will be set to the default-constructed ``RedistributeOptions`` object.""".replace("\n", " "),
        #
        "input_distribution": """\
The distribution of the input operand across processes, determining which portion of
the global array each process holds.""".replace("\n", " "),
        #
        "output_distribution": """\
The desired distribution of the result across processes, where each process
specifies which portion of the global array it will hold after reshaping.""".replace("\n", " "),
        #
        "sync_symmetric_memory": """\
This only applies when the input operand is on NVSHMEM symmetric memory:
indicates whether to issue a symmetric memory synchronization operation on the execute stream
before the redistribute operation. Note that before Redistribute starts executing, it is
required that the source operand be ready on all processes. A symmetric memory synchronization
ensures completion and visibility by all processes of previously issued local stores to
symmetric memory. Advanced users who choose to manage the synchronization on their own using
the appropriate NVSHMEM API, or who know that GPUs are already synchronized on the source operand,
can set this to False.""".replace("\n", " "),
        #
        "function_signature": """\
operand,
input_distribution: Distribution,
output_distribution: Distribution,
sync_symmetric_memory: bool = True,
options: RedistributeOptions | dict[str, Any] | None = None,
stream: AnyStream | None = None
""".replace("\n", " "),
        #
        "reset_operand_unchecked": utils._reset_operand_unchecked_docstring(
            False,
            validation_examples="package match, data type match, shape/strides match",
            experimental=False,
            sheap_invariant=True,
        ),
    }
)


def _alloc_and_copy_to_exespace_mirror_or_identity(
    user_operand: DistributedTensor,
    stream_holder,
    execution_space,
    memory_space,
    device_id: int | Literal["cpu"],
    symmetric_memory: Literal["nvshmem"] | None,
) -> tuple[DistributedTensor, DistributedTensor | None]:
    """
    Allocate the exespace mirror for the given execution/memory space, or
    return the user operand as-is (identity) when no mirror is needed.

    Returns ``(operand, operand_backup)`` where:
      - Same-space: ``operand`` is the user operand itself, ``operand_backup``
        is ``None`` (no mirror needed).
      - Cross-space: ``operand`` is the newly allocated device-side mirror,
        ``operand_backup`` is the original user operand (for result copy-back).
    """
    if execution_space == memory_space:
        return user_operand, None
    assert execution_space == "cuda"
    mirror = user_operand.to(device_id, stream_holder, symmetric_memory=symmetric_memory)
    return mirror, user_operand


def _problem_spec_reducer(p1: _ProblemSpec | Exception, p2: _ProblemSpec | Exception):
    # NOTE: This is a reduction function used as part of ProcessGroup.allreduce_object()
    # and *must NOT* raise exceptions. The mpi4py `allreduce` implementation doesn't
    # propagate exceptions to all processes and can deadlock. Instead, exceptions are
    # propagated explicitly inside this function by *returning* them, and the
    # `allreduce_object` caller on each process must check if the result is an
    # Exception and then raise it.
    try:
        if isinstance(p1, Exception):
            return p1  # propagate exception

        if isinstance(p2, Exception):
            return p2  # propagate exception

        if len(p1.shape) != len(p2.shape):
            return ValueError("The number of dimensions of the input operand is inconsistent across processes")

        if p1.operand_dtype != p2.operand_dtype:
            return ValueError("The operand dtype is inconsistent across processes")

        if p1.package != p2.package:
            return ValueError("operand doesn't belong to the same package on all processes")

        if p1.memory_space != p2.memory_space:
            return ValueError('operand is not on the same memory space ("cpu", "cuda") on all processes')

        if p1.options != p2.options:
            return ValueError(f"options are inconsistent across processes: {p1.options} != {p2.options}")

        p1.tensor_layout.reduce(p2.tensor_layout)

        if type(p1.input_distribution) is not type(p2.input_distribution):
            return ValueError(
                f"input distribution types are inconsistent across processes: "
                f"{type(p1.input_distribution)} != {type(p2.input_distribution)}"
            )

        if type(p1.output_distribution) is not type(p2.output_distribution):
            return ValueError(
                f"output distribution types are inconsistent across processes: "
                f"{type(p1.output_distribution)} != {type(p2.output_distribution)}"
            )

        for p_spec in (p1, p2):
            if p_spec.is_leaf:
                if p_spec.options.result_layout not in ("auto", "C", "F"):
                    axis_order = p_spec.options.result_layout
                    if sorted(axis_order) != list(range(len(p_spec.shape))):
                        raise ValueError(
                            f"options.result_layout axis order is not a permutation of range(ndim), got {axis_order}"
                        )

                p_spec.input_distribution._global_shape_reduction_prologue(p_spec.rank, p_spec.shape)
                if isinstance(p_spec.output_distribution, Box):
                    # This allows checking (after the reduction) that the output boxes
                    # are valid.
                    p_spec.output_distribution._global_shape_reduction_prologue(
                        p_spec.rank, p_spec.output_distribution.box_shape
                    )

        p1.input_distribution._global_shape_reduction(p2.input_distribution)
        if isinstance(p1.output_distribution, Box):
            p1.output_distribution._global_shape_reduction(p2.output_distribution)
        elif p1.output_distribution != p2.output_distribution:
            return ValueError(
                f"output distribution types are inconsistent across processes: "
                f"{p1.output_distribution} != {p2.output_distribution}"
            )

        if p1 is not p2:  # with nranks=1 p1 is p2
            p1.global_size += p2.global_size

    except Exception as e:
        return e
    p1.is_leaf = False
    return p1


class InvalidRedistributeState(Exception):
    pass


# Data types supported by cuTENSORMp for redistribution. Since this dtype support
# matrix is simple with little room for change, we maintain it here for better
# error reporting UX in Python.
# See cuTENSORMp's single-source dtype dispatch (CUTENSORMP_FOR_EACH_DTYPE) for
# source (note that it rejects any other dtypes such as integer types).
# Note that the cuFFTMp path has a different support matrix: it supports any data
# type whose element size is in (4, 8, 16) bytes.
_CUTENSORMP_SUPPORTED_DTYPES = (
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
)


@utils.docstring_decorator(SHARED_REDISTRIBUTE_DOCUMENTATION, skip_missing=False)
class Redistribute:
    """
    Create a stateful object that encapsulates the specified Redistribute operation
    and required resources. This object ensures the validity of resources during use and
    releases them when they are no longer needed to prevent misuse.

    This object encompasses all functionalities of the function-form API
    :func:`redistribute`, which is a convenience wrapper around it. The stateful object
    also allows for the amortization of preparatory costs when the same Redistribute
    operation is to be performed on multiple operands with the same problem specification
    (see :meth:`reset_operand` for more details).

    Using the stateful object typically involves the following steps:

    1. **Problem Specification**: Initialize the object with a defined operation and
       options.
    2. **Preparation**: Use :meth:`plan` to determine the best distributed algorithmic
       implementation for this specific Redistribute operation.
    3. **Execution**: Perform the redistribution with :meth:`execute`.
    4. **Resource Management**: Ensure all resources are released either by explicitly
       calling :meth:`free` or by managing the stateful object within a context manager.

    Detailed information on each step described above can be obtained by passing in a
    :class:`logging.Logger` object to :class:`RedistributeOptions` or by setting the
    appropriate options in the root logger object, which is used by default:

        >>> import logging
        >>> logging.basicConfig(
        ...     level=logging.INFO,
        ...     format="%(asctime)s %(levelname)-8s %(message)s",
        ...     datefmt="%m-%d %H:%M:%S",
        ... )

    .. versionchanged:: 1.0
         This class was previously ``nvmath.distributed.reshape.Reshape``.

    .. versionchanged:: 1.1
         Redistribute now supports the BlockCyclic distribution, including
         distributions with a replication factor greater than one. The input
         layout requirement is relaxed, and the result layout can be chosen with
         :attr:`~nvmath.distributed.distribution.RedistributeOptions.result_layout`.

    Args:
        operand: {operand}

        input_distribution: {input_distribution}

        output_distribution: {output_distribution}

        options: {options}

        stream: {stream}

    Thread Safety:
        A :class:`Redistribute` instance should only be used by its creating thread; it is
        not safe to use concurrently from multiple threads.

    .. note::
        PyTorch lazy flags, including conjugation (e.g., ``x.conj()``), are not supported
        and must be resolved by the caller (see :ref:`pytorch-lazy-flags`).

    .. seealso::
        :meth:`plan`, :meth:`reset_operand`, :meth:`execute`,
        :meth:`release_operand`

    Examples:

        >>> import cupy as cp
        >>> import nvmath.distributed
        >>> from nvmath.distributed.distribution import Slab

        Get process group used to initialize nvmath.distributed (for information on
        initializing nvmath.distributed, you can refer to the documentation or to the
        Redistribute examples in `nvmath/examples/distributed/redistribute
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/redistribute>`_):

        >>> process_group = nvmath.distributed.get_context().process_group
        >>> rank = process_group.rank

        Let's create a 3D floating-point ndarray on GPU, distributed across a certain number
        of processes, according to the Slab distribution with partitioning on the X axis.

        >>> global_shape = (128, 128, 128)
        >>> shape = Slab.X.shape(rank, global_shape)
        >>> device_id = nvmath.distributed.get_context().device_id
        >>> with cp.cuda.Device(device_id):
        ...     a = cp.random.rand(*shape)

        With Redistribute, we will change how the ndarray is distributed, by specifying
        the input distribution and the desired output distribution. In this example,
        we redistribute from Slab.X to Slab.Y.

        Create a Redistribute object encapsulating the problem specification above:

        >>> r = nvmath.distributed.distribution.Redistribute(a, Slab.X, Slab.Y)

        Options can be provided above to control the behavior of the operation using the
        `options` argument (see :class:`RedistributeOptions`).

        Next, plan the Redistribute:

        >>> r.plan()

        Now execute the Redistribute, and obtain the result `b` as a CuPy ndarray.
        Redistribute always performs the distributed operation on the GPU.

        NOTE: If the input is on NVSHMEM symmetric memory, the output will also be
        allocated on symmetric memory, and the user is responsible for explicitly
        freeing it (for example by calling ``nvmath.distributed.free_symmetric_memory()``).

        >>> b = r.execute()

        Finally, free the Redistribute object's resources. To avoid this explicit call, it's
        recommended to use the Redistribute object as a context manager as shown below, if
        possible.

        >>> r.free()

        Note that all :class:`Redistribute` methods execute on the current stream by
        default. Alternatively, the `stream` argument can be used to run a method on
        a specified stream.

        Let's now look at the same problem with NumPy ndarrays on the CPU.

        >>> import numpy as np
        >>> a = np.random.rand(*shape)  # each process holds a different section

        Create a Redistribute object encapsulating the problem specification described
        earlier and use it as a context manager.

        >>> with nvmath.distributed.distribution.Redistribute(a, Slab.X, Slab.Y) as r:
        ...     r.plan()
        ...
        ...     # Execute the Redistribute to redistribute the ndarray.
        ...     b = r.execute()

        All the resources used by the object are released at the end of the block.

        Redistribute always executes on the GPU. In this case, because ``a`` resides in host
        memory, the NumPy array is temporarily copied to device memory, re-distributed on
        the GPU, and the result is copied to host memory as a NumPy array.

        Further examples can be found in the `nvmath/examples/distributed/redistribute
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/redistribute>`_
        directory.
    """

    def _free_internal_sheap(self, exception: Exception | None = None) -> bool:
        # This is a fail-safe to free NVSHMEM internal memory in case of invalid
        # state (Redistribute constructor fails). Since we might call nvshmem_free here,
        # we're assuming that all processes equally failed in the ctor, which might not
        # be true, but if it weren't true they would end up in deadlock most likely anyway.
        if (
            hasattr(self, "memory_space")
            and self.memory_space == "cpu"
            and self.operand is not None
            and self.operand.device == "cuda"
            and self._use_cuFFTMp
        ):
            with self._cuda_scopes.device_scope:
                self.operand.free_symmetric()
        return True

    @utils.atomic(_free_internal_sheap, method=True)
    def __init__(
        self,
        operand,
        /,
        input_distribution: Distribution,
        output_distribution: Distribution,
        *,
        options: RedistributeOptions | dict[str, Any] | None = None,
        stream: AnyStream | None = None,
    ):
        distributed_ctx = nvmath.distributed.get_context()
        if distributed_ctx is None:
            raise RuntimeError(
                "nvmath.distributed has not been initialized. Refer to "
                "https://docs.nvidia.com/cuda/nvmath-python/latest/distributed-apis/runtime.html"
                " for more information."
            )
        self.process_group = distributed_ctx.process_group
        rank = self.process_group.rank
        nranks = self.process_group.nranks

        self.operand = operand = tensor_wrapper.wrap_operand(operand)
        self.options = options = cast(
            RedistributeOptions, utils.check_or_create_options(RedistributeOptions, options, "Redistribute options")
        )
        self.package = operand.name

        input_distribution = input_distribution.copy()
        output_distribution = output_distribution.copy()

        # Get the execution device strides. This will be asserted below on the
        # device mirror.
        device_strides = operand.to_strides(distributed_ctx.device_id)

        # Merge the problem specification across processes to make sure that there are no
        # inconsistencies and to calculate the global shape and collective memory layout
        # information. Importantly, this also does collective error checking of the
        # Redistribute input parameters, to ensure that all processes fail on error of
        # any one process, thus preventing deadlock.
        # Redistribute cannot apply PyTorch's lazy conjugation flag, so a lazily conjugated
        # operand is such an error as well, even when it is copied (consistent behavior
        # across memory spaces).
        problem_spec = lazy_conjugation_error(operand, name="the operand") or _ProblemSpec(
            input_distribution=input_distribution,
            output_distribution=output_distribution,
            shape=tuple(operand.shape),
            tensor_layout=CollectiveTensorLayout(operand.shape, device_strides),
            operand_dtype=operand.dtype,
            options=_ProblemSpec.Options(options),
            package=self.package,
            memory_space=operand.device,
            global_size=math.prod(operand.shape),
            rank=rank,
        )
        if nranks > 1:
            problem_spec = self.process_group.allreduce_object(problem_spec, op=_problem_spec_reducer)
        else:
            # Ensure we error-check with one rank.
            problem_spec = _problem_spec_reducer(problem_spec, problem_spec)
        if isinstance(problem_spec, Exception):
            # There is an error or inconsistency in the problem spec across processes.
            # Note that since this comes from an allreduce, all processes will have
            # received the same exception.
            raise problem_spec

        # Compute the global axis order that extends all local orders.
        # This raises if the stride-based axis order is contradictory across processes.
        problem_spec.tensor_layout.post_reduction()
        self._collective_operand_layout = problem_spec.tensor_layout

        self.operand_dim = len(operand.shape)

        self.logger = options.logger if options.logger is not None else logging.getLogger()
        log_info = self.logger.isEnabledFor(logging.INFO)

        # Infer the global shape from the input distribution.
        global_shape = problem_spec.input_distribution._global_shape_reduction_epilogue()
        if log_info:
            self.logger.info(f"The global shape of the operand is {global_shape}.")

        if isinstance(output_distribution, Box):
            global_shape_out = problem_spec.output_distribution._global_shape_reduction_epilogue()
            # The merged (global) output box must have the same shape as the
            # global input operand.
            if global_shape != global_shape_out:
                raise ValueError(
                    "The global shape derived from the input and output distributions doesn't match: "
                    f"{global_shape} != {global_shape_out}"
                )

        # The global number of elements must be compatible with the global shape.
        if problem_spec.global_size != math.prod(global_shape) * input_distribution.replication_factor:
            raise ValueError(f"The global number of elements is incompatible with the inferred global shape {global_shape}")

        self._use_cuFFTMp = False
        self._use_cuTENSORMp = False

        # Bind can't throw error since the local operand shape was already checked
        # against the distribution in the ProblemSpec reducer.
        input_distribution._bind(global_shape, shape=operand.shape)
        output_distribution._bind(global_shape)

        def convert_distribution_or_none(from_distribution, to_distribution_type):
            try:
                return from_distribution.to(to_distribution_type)
            except (ConvertDistributionError, NotImplementedError):
                return None

        input_block_cyclic = convert_distribution_or_none(input_distribution, BlockCyclic)
        output_block_cyclic = convert_distribution_or_none(output_distribution, BlockCyclic)

        # cuTENSORMp supports BlockCyclic only and requires NCCL.
        self._use_cuTENSORMp = (
            input_block_cyclic is not None and output_block_cyclic is not None and distributed_ctx.nccl_comm is not None
        )

        # cuFFTMp supports Box only and requires NVSHMEM.
        if not self._use_cuTENSORMp:
            # cuFFTMp reshape implementation only supports up to 3D tensors.
            valid_ndim = len(operand.shape) > 0 and len(operand.shape) <= 3
            input_box = convert_distribution_or_none(input_distribution, Box)
            output_box = convert_distribution_or_none(output_distribution, Box)
            self._use_cuFFTMp = (
                valid_ndim
                and input_box is not None
                and output_box is not None
                and distributed_ctx.nvshmem_available
                and (operand.device_id == "cpu" or operand.is_symmetric_memory)
            )

        if not self._use_cuTENSORMp and not self._use_cuFFTMp:
            if input_block_cyclic is not None and output_block_cyclic is not None:
                raise RuntimeError("NCCL backend is required for this redistribution (using BlockCyclic distributions).")

            if input_box is not None and output_box is not None:
                if not distributed_ctx.nvshmem_available:
                    raise RuntimeError("NVSHMEM backend is required for this redistribution (using Box distributions).")
                if operand.device_id != "cpu" and not operand.is_symmetric_memory:
                    raise RuntimeError("Redistribution with Box distributions requires GPU operand to be on symmetric memory")
                if not valid_ndim:
                    raise ValueError(
                        "Redistribution with Box distributions currently only supports 1-D, 2-D and 3-D tensors."
                        f" The number of dimensions of the operand is {len(operand.shape)}."
                    )

            raise RuntimeError(
                "Input and output distributions must be (i) both compatible with BlockCyclic or (ii) both compatible with Box."
            )

        self._input_memory_order = self._collective_operand_layout.axis_order
        f_order = tuple(range(self.operand_dim))
        c_order = tuple(reversed(range(self.operand_dim)))

        if self.options.result_layout == "auto":
            self._result_memory_order = self._input_memory_order
        elif self.options.result_layout == "C":
            self._result_memory_order = c_order
        elif self.options.result_layout == "F":
            self._result_memory_order = f_order
        else:
            self._result_memory_order = tuple(self.options.result_layout)

        # Capture operand layout for consistency checks when resetting operands.
        self.operand_layout = TensorLayout(shape=operand.shape, strides=operand.strides)
        self.operand_data_type = operand.dtype

        if self._use_cuFFTMp:
            if self._input_memory_order != f_order and self._input_memory_order != c_order:
                raise ValueError("Redistribution with Box distributions requires C or Fortran memory order.")

            # See note in _plan_cufftmp on why this restriction is necessary.
            if self._input_memory_order != self._result_memory_order:
                raise ValueError(
                    f"Redistribution with Box distributions requires the same C or Fortran "
                    f"memory order for input and output: got input memory order "
                    f"'{self._input_memory_order}' and output memory order "
                    f"'{self._result_memory_order}'"
                )

            if operand.itemsize not in (4, 8, 16):
                raise ValueError(
                    f"Redistribute only supports element sizes in (4, 8, 16) bytes. "
                    f"The operand's element size is {operand.itemsize}"
                )

            # Local result layout.
            lower_output, upper_output = output_box
            result_local_shape = tuple(upper_output[i] - lower_output[i] for i in range(self.operand_dim))
            result_strides = compute_strides(result_local_shape, self._result_memory_order)
            self.result_layout = TensorLayout(shape=result_local_shape, strides=result_strides)

            # Store the local input and output box.
            self.input_box: Box = input_box
            self.output_box: Box = output_box
        else:
            # cuTENSORMp only supports a fixed set of data types for redistribution,
            # unlike the cuFFTMp path which supports any data type whose element size
            # is in (4, 8, 16) bytes.
            if self.operand_data_type not in _CUTENSORMP_SUPPORTED_DTYPES:
                raise ValueError(
                    f"Redistribute only supports the data types {', '.join(_CUTENSORMP_SUPPORTED_DTYPES)}. "
                    f"The operand's data type is '{self.operand_data_type}'."
                )

            # NOTE: cuTENSORMp has *special* requirements for local strides, see
            # TensorDescriptor docstring.
            # For the input operand, we already have everything we need in
            # self._collective_operand_layout to meet these requirements.
            # For the result, we compute below.

            if not self._collective_operand_layout.is_f_contiguous and self._collective_operand_layout.strides is None:
                raise ValueError(
                    "For non-compact F layout, cuTENSORMp requires explicit strides that match "
                    "across processes. The operand doesn't meet these requirements."
                )

            # Local result layout.
            result_local_shape = output_block_cyclic.shape(rank)
            result_strides = compute_strides(result_local_shape, self._result_memory_order)
            result_layout = TensorLayout(shape=result_local_shape, strides=result_strides)

            if self._result_memory_order != f_order:
                # Since result memory layout is not compact F, we need to pass explicit
                # strides and they need to match across ranks. Empty ranks (if any) need
                # to use the strides of non-empty ranks.

                def reducer(l1, l2):
                    # The below exception handling is just future-proofing:
                    # With the current implementation, CollectiveTensorLayout.reduce() won't
                    # raise exceptions (ndim at this point is guaranteed to be the same
                    # across ranks).
                    try:
                        if isinstance(l1, Exception):
                            return l1
                        if isinstance(l2, Exception):
                            return l2
                        return l1.reduce(l2)
                    except Exception as e:
                        return e

                collective_result_layout = CollectiveTensorLayout(result_local_shape, result_strides)
                collective_result_layout = self.process_group.allreduce_object(collective_result_layout, op=reducer)
                if isinstance(collective_result_layout, Exception):
                    raise collective_result_layout
                collective_result_layout.post_reduction()
                if collective_result_layout.strides is None:
                    raise ValueError(
                        "For non-compact F layout, cuTENSORMp requires explicit strides that match "
                        "across processes. The result doesn't meet these requirements."
                    )
                self._collective_result_layout = collective_result_layout
            else:
                # Don't need to do a reduction since we won't pass explicit strides to
                # cuTENSORMp in this case.
                self._collective_result_layout = CollectiveTensorLayout(result_local_shape, result_strides)

            self._plan = None
            self.result_layout = result_layout
            self.input_block_cyclic: BlockCyclic = input_block_cyclic
            self.output_block_cyclic: BlockCyclic = output_block_cyclic

        if log_info:
            self.logger.info(f"The Redistribute data type is {self.operand_data_type}.")

            def axis_order_to_str(axis_order):
                if axis_order == f_order:
                    return "'F'"
                elif axis_order == c_order:
                    return "'C'"
                return str(axis_order)

            self.logger.info(
                f"The input memory order is {axis_order_to_str(self._input_memory_order)}. "
                f"The result memory order is {axis_order_to_str(self._result_memory_order)}."
            )

        # Infer execution and memory space.
        execution_device_id: int = distributed_ctx.device_id
        if operand.device_id != "cpu":  # exec space matches the mem space
            self.memory_space: Literal["cuda", "cpu"] = "cuda"
            self.device_id = operand.device_id
            assert operand.device_id == execution_device_id
        else:  # we need to move inputs cpu -> gpu and outputs gpu -> cpu
            self.memory_space = "cpu"
            self.device_id = execution_device_id
        # Redistribute always executes on CUDA for now
        self.execution_space: Literal["cuda"] = "cuda"
        self.operand_device_id = operand.device_id

        # Set blocking or non-blocking behavior.
        self.blocking = self.options.blocking is True or self.memory_space == "cpu"
        if self.blocking:
            self.call_prologue = "This call is blocking and will return only after the operation is complete."
        else:
            self.call_prologue = (
                "This call is non-blocking and will return immediately after the operation is launched on the device."
            )

        # As long as we restrict a stateful Redistribute object to be used only by
        # its creating thread, we can cache `ThreadLocalCudaScopes(...).local` here
        # once, so device_scope/launch_scope always resolve to the same per-thread
        # `_Scopes`.
        self._cuda_scopes = ThreadLocalCudaScopes(self.device_id, self.blocking).local

        with self._cuda_scopes.device_scope:
            # Redistribute only supports CUDA execution for now, so the factory
            # always returns a StatefulCudaStreamResolver, whose __call__
            # returns a StreamHolder rather than the protocol's StreamHolder | None.
            # Casting once here lets mypy treat every resolver call as non-optional,
            # so we can avoid having to use `type: ignore` or a None check.
            # Relax if/when CPU execution is added.
            self._stream_resolver = cast(
                StatefulCudaStreamResolver,
                create_stream_resolver_for_stateful_api(
                    operand_package=self.package,
                    operand_device_id=self.operand_device_id,
                    execution_space=self.execution_space,
                    execution_device_id=execution_device_id,
                    logger=self.logger,
                ),
            )
            stream_holder = self._stream_resolver(stream)

            if log_info:
                self.logger.info(
                    f"The input tensor's memory space is {self.memory_space}, and the execution space "
                    f"is {self.execution_space}, with device {self.device_id}."
                )

                self.logger.info(f"The specified stream for the Redistribute ctor is {stream_holder}")

            # Copy the operand to execution_space's device if needed.
            self.operand, self.operand_backup = _alloc_and_copy_to_exespace_mirror_or_identity(
                operand,
                stream_holder,
                self.execution_space,
                self.memory_space,
                self.device_id,
                "nvshmem" if self._use_cuFFTMp else None,
            )
            operand = self.operand

            if self.memory_space == "cpu":
                # H2D copy must be dense layout with same stride order (see device_strides
                # above).
                ok = np.array([int(operand.strides == device_strides)], np.int32)
                self.process_group.allreduce_buffer(ok, op=ReductionOp.MIN)
                assert bool(ok[0]), "The CPU operand was not copied to device with the expected memory layout."

            self._set_result_sheap_flag()

            # Memory type (NVSHMEM symmetric heap or not) of the operand provided at
            # construction. reset_operand() requires the new operand to match it, and
            # reset_operand_unchecked() does not check this.
            self._operand_on_symmetric_heap: bool = self.memory_space == "cuda" and operand.is_symmetric_memory

            self.result_class: DistributedTensor = operand.__class__
            self.result_data_type = operand.dtype

            # Create handle.
            if self._use_cuFFTMp:
                self.handle = cufftMp.create_reshape()
            else:
                assert distributed_ctx.nccl_comm.device.device_id == distributed_ctx.device_id, "Internal error."  # type: ignore
                self.handle = Handle(distributed_ctx.nccl_comm, stream_holder)  # type: ignore[arg-type]

            self.redistribute_planned = False

            self._device_workspace: Workspace
            self._host_workspace: Workspace | None
            if self._use_cuFFTMp:
                self._device_workspace = Workspace(
                    NvshmemMemoryManager(self.device_id, self.logger),
                    self.logger,
                    label="redistribute workspace",
                )
                self._host_workspace = None
            else:
                memory_package = "cuda" if self.package == "numpy" else self.package
                allocator = memory._MEMORY_MANAGER[memory_package](self.device_id, self.logger)
                self._device_workspace = Workspace(
                    allocator,
                    self.logger,
                    label="redistribute device workspace",
                )

                host_mr = get_pinned_memory_resource(self.device_id)
                self._host_workspace = Workspace(
                    host_mr, device_id=self.device_id, logger=self.logger, label="redistribute host workspace"
                )

            self.last_compute_event = None

            # Track whether the user has called release_operand(). This flag is
            # checked in _check_valid_operand to prevent execution after the user
            # has released their operand. It is cleared by reset_operand().
            self._operand_released = False

            self.valid_state = True
            if log_info:
                self.logger.info("The Redistribute operation has been created.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.free()

    def _check_valid_redistribute(self, *args, **kwargs):
        """
        Check if Redistribute object is alive and well.
        """
        if not self.valid_state:
            raise InvalidRedistributeState("The Redistribute object cannot be used after resources are free'd")

    def _free_plan_resources(self) -> bool:
        """
        Free resources allocated in planning. The device scope must already be active.
        """
        self.redistribute_planned = False
        if self._use_cuTENSORMp:
            self._plan = None
        return True

    def _rollback_plan_resources(self, exception: Exception | None = None) -> bool:
        # atomic invokes rollback after plan's device scope has exited.
        with self._cuda_scopes.device_scope:
            return self._free_plan_resources()

    def _set_result_sheap_flag(self):
        # This refers to NVSHMEM symmetric memory.
        self._result_on_symmetric_memory = False
        if self.operand.is_symmetric_memory:
            if self.memory_space == "cuda" and self.logger.isEnabledFor(logging.INFO):
                self.logger.info("Input operand is on symmetric memory. Result will be allocated on symmetric memory.")
            self._result_on_symmetric_memory = True

    def _allocate_result_operand(self, exec_stream_holder, log_debug):
        if log_debug:
            self.logger.debug("Beginning output (empty) tensor creation...")
            self.logger.debug(
                f"The output tensor shape = {self.result_layout.shape} with strides = "
                f"{self.result_layout.strides} and data type '{self.result_data_type}'."
            )
        result = utils.create_empty_tensor(
            self.result_class,
            self.result_layout.shape,
            self.result_data_type,
            self.device_id,
            exec_stream_holder,
            verify_strides=False,
            strides=self.result_layout.strides,
            symmetric_memory="nvshmem" if self._result_on_symmetric_memory else None,
            make_symmetric=self._result_on_symmetric_memory,
            logger=self.logger,
        )
        if log_debug:
            self.logger.debug("The output (empty) tensor has been created.")
        return result

    @utils.precondition(_check_valid_redistribute)
    @utils.atomic(_rollback_plan_resources, method=True)
    def plan(self, stream: AnyStream | None = None):
        """Plan the Redistribute.

        Args:
            stream: {stream}
        """
        log_info = self.logger.isEnabledFor(logging.INFO)

        if self.redistribute_planned:
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug("The Redistribute has already been planned, and redoing the plan is not supported.")
            return

        if log_info:
            self.logger.info("Starting Redistribute planning...")

        # Make the execution device current for the planning work below.
        with self._cuda_scopes.device_scope:
            if self._use_cuFFTMp:
                self._plan_cufftmp(log_info)
            else:
                stream_holder = self._stream_resolver(stream)
                self._plan_cutensormp(stream_holder, log_info)

        self.redistribute_planned = True

    def _plan_cufftmp(self, log_info):
        lower_input, upper_input = self.input_box
        lower_output, upper_output = self.output_box

        input_local_shape = tuple(upper_input[i] - lower_input[i] for i in range(self.operand_dim))
        output_local_shape = tuple(upper_output[i] - lower_output[i] for i in range(self.operand_dim))
        strides_input = self.operand.strides
        strides_output = self.result_layout.strides

        if self.operand_dim < 3:
            # cufftMp.make_reshape only supports 3D, so we broadcast the local operands.
            N = 3 - self.operand_dim
            lower_input = tuple(lower_input) + (0,) * N
            upper_input = tuple(upper_input) + (1,) * N
            lower_output = tuple(lower_output) + (0,) * N
            upper_output = tuple(upper_output) + (1,) * N

            strides_input = self.operand.reshape(input_local_shape + (1,) * N, copy=False).strides
            if self._result_memory_order == tuple(range(self.operand_dim)):  # if Fortran order
                strides_output = compute_strides(output_local_shape + (1,) * N, (0, 1, 2))
            else:
                strides_output = compute_strides(output_local_shape + (1,) * N, (2, 1, 0))

        # cuFFTMp only supports decreasing strides. To support increasing strides, we'll
        # pass the required metadata to cuFFTMp with axes transposed (but won't touch
        # the data).
        # NOTE: This trick transposes the global shape, and since the global shape is given
        # to cuFFTMp implicitly by the input and output boxes, and the global shape of the
        # input and output must be the same, this restricts the cuFFTMp path to use the
        # same memory order for input and output.
        assert self._input_memory_order == self._result_memory_order, "Internal error."
        if self._input_memory_order == tuple(range(self.operand_dim)):  # if Fortran order
            lower_input = tuple(reversed(lower_input))
            upper_input = tuple(reversed(upper_input))
            strides_input = tuple(reversed(strides_input))
            lower_output = tuple(reversed(lower_output))
            upper_output = tuple(reversed(upper_output))
            strides_output = tuple(reversed(strides_output))

        with utils.host_call_ctx(timing=log_info) as elapsed:
            nullptr = 0
            cufftMp.make_reshape(
                self.handle,
                # TODO: change to `operand.dtype.itemsize` once operand is StridedMemoryView
                self.operand.itemsize,
                3,
                lower_input,
                upper_input,
                strides_input,
                lower_output,
                upper_output,
                strides_output,
                nullptr,
                cufftMp.MpCommType.COMM_NONE,
            )
            self._device_workspace.set_size(cufftMp.get_reshape_size(self.handle))

        if log_info and elapsed.data is not None:
            self.logger.info(f"The Redistribute planning phase took {elapsed.data:.3f} ms to complete.")

    def _plan_cutensormp(self, stream_holder, log_info):
        # ------ Create input and output distributed tensor descriptors ------
        # Note: empty ranks have to use the same explicit strides as every other rank,
        # so we get the common strides from the collective tensor layout.
        explicit_strides = None if self._collective_operand_layout.is_f_contiguous else self._collective_operand_layout.strides
        input_desc = TensorDescriptor.from_tensor_holder(
            self.handle,
            self.operand,
            self.input_block_cyclic,
            explicit_strides,
        )

        explicit_strides = None if self._collective_result_layout.is_f_contiguous else self._collective_result_layout.strides
        output_desc = TensorDescriptor(
            self.handle,
            self.result_layout.shape,
            self.output_block_cyclic,
            self.operand_data_type,
            self.result_layout.strides,
            explicit_strides=explicit_strides,
        )

        # ------ Create redistribution operation ------
        # TODO: to support permute need to extend the nvmath-python Redistribute API.
        modes = tuple(range(self.operand_dim))
        operation_desc = RedistributionDescriptor(
            self.handle,
            input_desc,
            modes,
            output_desc,
            modes,
        )

        # ------ Plan the operation ------
        with self._cuda_scopes.launch_scope(stream_holder, timing=log_info) as (
            self.last_compute_event,
            elapsed,
        ):
            self._plan = RedistributionPlan(self.handle, operation_desc, stream_holder)
            self._host_workspace.set_size(self._plan.required_workspace_host_size)
            self._device_workspace.set_size(self._plan.required_workspace_device_size)

        if log_info and elapsed.data is not None:
            self.logger.info(f"The Redistribute planning phase took {elapsed.data:.3f} ms to complete.")

    def _validate_reset_operand(self, operand) -> DistributedTensor:
        """
        (private) Validate operand for reset_operand performing
        all precondition checks without any side effects.

        This method does **not** mutate any instance state.
        """
        # First wrap operand.
        wrapped = tensor_wrapper.wrap_operand(operand)

        # Check package match.
        package = utils.infer_object_package(wrapped.tensor)
        if self.package != package:
            message = f"Library package mismatch: '{self.package}' => '{package}'"
            raise TypeError(message)

        check_no_lazy_conjugation(wrapped, name="the operand")

        # Check the dtype.
        utils.check_attribute_match(self.operand_data_type, wrapped.dtype, "data type")

        # In principle, we could support memory_space change,
        # but to handle it properly we need to update self.memory_space and
        # some dependent properties, like self.blocking, which may be error-prone
        # from the user perspective. It would prevent inplace optimizations as well.
        operand_device_id = wrapped.device_id
        if operand_device_id != self.operand_device_id:

            def device_str(device_id: int | Literal["cpu"]) -> str:
                return f"cuda:{device_id}" if isinstance(device_id, int) else f"{device_id}"

            raise ValueError(
                f"The new operand must be on the same device as the original one. "
                f"The new operand's device is {device_str(operand_device_id)}, "
                f"the original device is {device_str(self.operand_device_id)}"
            )

        if self._use_cuFFTMp and self.memory_space == "cuda" and not wrapped.is_symmetric_memory:
            raise TypeError("This redistribution uses cuFFTMp and therefore requires GPU operand to be on symmetric memory")

        # The new operand must have the same allocation type (NVSHMEM symmetric heap or
        # regular device memory) as the original one, since the result is allocated on
        # the symmetric heap only when the operand is. This is only checked in the
        # validated reset path, reset_operand().
        if self.memory_space == "cuda" and self._operand_on_symmetric_heap != wrapped.is_symmetric_memory:
            raise TypeError(
                f"The original operand {'is' if self._operand_on_symmetric_heap else 'is not'} on NVSHMEM symmetric "
                f"memory, so the new operand must {'also be' if self._operand_on_symmetric_heap else 'not be'} on "
                "NVSHMEM symmetric memory."
            )

        # The plan was made for a specific input box and strides, so the new operand must
        # match.
        if wrapped.shape != self.operand_layout.shape:
            raise ValueError(
                f"The shape of the new operand ({wrapped.shape}) does not match "
                f"the original shape ({self.operand_layout.shape})."
            )
        if wrapped.strides != self.operand_layout.strides:
            raise ValueError(
                f"The strides of the new operand ({wrapped.strides}) do not match "
                f"the original strides ({self.operand_layout.strides})."
            )
        return wrapped

    def _apply_reset_operand(self, operand, stream: AnyStream | None, operand_wrapped: DistributedTensor | None = None):
        """
        (private) Perform the actual operand swap.

        Receives the raw (unwrapped) user operand. For the cross-space
        (CPU) path the operand is wrapped if not already provided via
        *operand_wrapped*; for the same-space (GPU) path the raw tensor
        is stored directly.
        """
        if self.memory_space == "cpu":
            stream_holder = self._stream_resolver(stream)
            if operand_wrapped is None:
                operand_wrapped = tensor_wrapper.wrap_operand(operand)
            if self._operand_released:
                new_mirror = operand_wrapped.to(
                    self.device_id, stream_holder, symmetric_memory="nvshmem" if self._use_cuFFTMp else None
                )
                self.operand.tensor = new_mirror.tensor
            else:
                self.operand.copy_(operand_wrapped, stream_holder=stream_holder)
            self.operand_backup.tensor = operand_wrapped.tensor  # type: ignore[union-attr]
        else:
            self.operand.tensor = operand

        self._operand_released = False

    @utils.precondition(_check_valid_redistribute)
    def reset_operand(self, operand, *, stream: AnyStream | None = None):
        """
        Reset the operand held by this :class:`Redistribute` instance. This method is used
        to provide a new operand for execution.

        Args:
            operand: A tensor (ndarray-like object) compatible with the previous one.
                The new operand is considered compatible if all the following properties
                match with the previous one:

                - The operand distribution.
                - The package that the new operand belongs to.
                - The dtype of the new operand.
                - The shape and strides of the new operand.
                - The memory space of the new operand (CPU or GPU).
                - The device that new operand belongs to if it is on GPU.
                - {reset_operand_sheap_invariant}

            stream: {stream}

        .. seealso::
            :meth:`release_operand`

        Examples:

            >>> import cupy as cp
            >>> import nvmath.distributed

            Get process group used to initialize nvmath.distributed (for information on
            initializing nvmath.distributed, you can refer to the documentation or to the
            Redistribute examples in `nvmath/examples/distributed/redistribute
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/redistribute>`_):

            >>> process_group = nvmath.distributed.get_context().process_group
            >>> nranks = process_group.nranks

            Create a 3-D complex128 ndarray on GPU symmetric memory, initially partitioned
            on the X axis (the global shape is (128, 128, 128)):

            >>> shape = 128 // nranks, 128, 128
            >>> dtype = cp.complex128
            >>> a = nvmath.distributed.allocate_symmetric_memory(shape, cp, dtype=dtype)
            >>> device_id = nvmath.distributed.get_context().device_id
            >>> with cp.cuda.Device(device_id):
            ...     a[:] = cp.random.rand(*shape) + 1j * cp.random.rand(*shape)

            Create a Redistribute object as a context manager

            >>> from nvmath.distributed.distribution import Redistribute, Slab
            >>> with Redistribute(a, Slab.X, Slab.Y) as r:
            ...     # Plan the Redistribute
            ...     r.plan()
            ...
            ...     # Execute the Redistribute to get the first result.
            ...     result1 = r.execute()
            ...
            ...     # Reset the operand to a new CuPy ndarray.
            ...     b = nvmath.distributed.allocate_symmetric_memory(shape, cp, dtype=dtype)
            ...     with cp.cuda.Device(device_id):
            ...         b[:] = cp.random.rand(*shape) + 1j * cp.random.rand(*shape)
            ...     r.reset_operand(b)
            ...
            ...     # Execute to get the new result corresponding to the updated operand.
            ...     result2 = r.execute()

            With :meth:`reset_operand`, minimal overhead is achieved as problem
            specification and planning are only performed once.

            For the particular example above, explicitly calling :meth:`reset_operand` is
            equivalent to updating the operand in-place, i.e, replacing
            ``r.reset_operand(b)`` with ``a[:]=b``. Note that updating the operand in-place
            should be adopted with caution as it can only yield the expected result and
            incur no additional copies under the additional constraints below:

            - The operand's distribution is the same.
            - The operand is on the GPU (more precisely, the operand memory space should
              be accessible from the execution space).

            For more details, please refer to `inplace update example
            <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/redistribute/example05_stateful_reset_inplace.py>`_.
        """
        # Make the device current for the validation and mirror copy below.
        with self._cuda_scopes.device_scope:
            log_info = self.logger.isEnabledFor(logging.INFO)
            if log_info:
                self.logger.info("Resetting operand...")

            if operand is None:
                raise ValueError("reset_operand() requires a valid operand.")

            operand_wrapped = self._validate_reset_operand(operand)
            self._apply_reset_operand(operand, stream, operand_wrapped=operand_wrapped)
            if log_info:
                self.logger.info(
                    f"The reset operand shape = {self.operand_layout.shape}, and strides = {self.operand_layout.strides}."
                )
                self.logger.info("The operand has been reset to the specified operand.")

    def reset_operand_unchecked(self, operand, *, stream: AnyStream | None = None):
        """
        {reset_operand_unchecked}
        """
        with self._cuda_scopes.device_scope:
            self._apply_reset_operand(operand, stream)

    @utils.precondition(_check_valid_redistribute)
    def release_operand(self):
        """
        {release_operand}
        """
        if self._operand_released:
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("Operand has already been released; nothing to do.")
            return

        # Make the device current for the (possible) symmetric-memory free below.
        with self._cuda_scopes.device_scope:
            # Keep the DistributedTensor wrappers alive and only release the
            # internal tensor reference. This is useful when
            # resetting operands subsequently because it can reuse the
            # existing wrappers, saving overhead.
            if self.memory_space == self.execution_space:
                # Same-space (GPU input): self.operand is the user's tensor.
                self.operand.tensor = None
            else:
                # Cross-space (CPU input): self.operand_backup is the user's tensor,
                # self.operand is an internal nvshmem device mirror.
                # Release user reference and free the nvshmem mirror.
                # Cross-space execution is always blocking, so no synchronization
                # is needed before freeing.
                self.operand_backup.tensor = None
                if self._use_cuFFTMp:
                    self.operand.free_symmetric()
                self.operand.tensor = None

            self._operand_released = True
            if self.logger.isEnabledFor(logging.INFO):
                self.logger.info("User-provided operand has been released.")

    def _check_planned(self, *args, **kwargs):
        """ """
        what = kwargs["what"]
        if not self.redistribute_planned:
            raise RuntimeError(f"{what} cannot be performed before plan() has been called.")

    def _check_valid_operand(self, *args, **kwargs):
        """ """
        what = kwargs["what"]
        if self._operand_released:
            raise RuntimeError(
                f"{what} cannot be performed after the operand has been released. Use reset_operand() to provide a new "
                f"operand before performing the {what.lower()}."
            )

    @utils.precondition(_check_valid_redistribute)
    @utils.precondition(_check_planned, "Execution")
    @utils.precondition(_check_valid_operand, "Execution")
    def execute(self, stream: AnyStream | None = None, release_workspace: bool = False, sync_symmetric_memory: bool = True):
        """
        Execute the Redistribute operation.

        Args:
            stream: {stream}

            release_workspace: A value of `True` specifies that the Redistribute object
                should release workspace memory on function return, while a value of
                `False` specifies that the object should retain the memory. This option
                may be set to `True` if the application performs other operations that
                consume a lot of memory between successive calls to the (same or
                different) :meth:`execute` API, but incurs an overhead due to obtaining
                and releasing workspace memory on every call. The default is `False`.
                **NOTE: All processes must use the same value or the application can
                deadlock.**

            sync_symmetric_memory: {sync_symmetric_memory}

        Returns:
            The redistributed operand, which remains on the same device and utilizes the
            same package as the input operand. For GPU operands on NVSHMEM symmetric
            memory, the result will also be on symmetric memory, and the user is
            responsible for explicitly deallocating it (for example, using
            ``nvmath.distributed.free_symmetric_memory(tensor)``).
        """

        log_info = self.logger.isEnabledFor(logging.INFO)

        # Make the execution device current for the result allocation, the
        # redistribution launch, and any cross-space copy/free below.
        with self._cuda_scopes.device_scope:
            stream_holder = self._stream_resolver(stream)

            # Allocate output operand.
            result = self._allocate_result_operand(stream_holder, self.logger.isEnabledFor(logging.DEBUG))

            if log_info:
                self.logger.info("Starting Redistribute...")
                self.logger.info(f"{self.call_prologue}")

            if self._use_cuFFTMp:
                self._execute_cufftmp(stream_holder, log_info, release_workspace, sync_symmetric_memory, result)
            else:
                self._execute_cutensormp(stream_holder, log_info, release_workspace, result)

            if self.memory_space == "cpu":
                out = result.to("cpu", stream_holder=stream_holder).tensor
                if self._use_cuFFTMp:
                    # Since the execution when user passes CPU operands is blocking, it's
                    # safe to call nvshmem_free here without additional synchronization.
                    result.free_symmetric()
            else:
                out = result.tensor

        return out

    def _execute_cufftmp(self, stream_holder, log_info, release_workspace, sync_symmetric_memory, result):
        with self._device_workspace.allocate_perhaps(
            stream_holder,
            get_last_event=lambda: self.last_compute_event,
        ) as ws:
            with self._cuda_scopes.launch_scope(stream_holder, timing=log_info) as (
                self.last_compute_event,
                elapsed,
            ):
                if sync_symmetric_memory:
                    nvshmem.sync_all_on_stream(stream_holder.ptr)
                    if log_info:
                        self.logger.info(
                            "sync_symmetric_memory is enabled (this may incur redundant multi-GPU "
                            "synchronization, please refer to the documentation for more information)"
                        )
                elif log_info:
                    self.logger.info("sync_symmetric_memory is disabled")
                cufftMp.exec_reshape_async(self.handle, result.data_ptr, self.operand.data_ptr, ws.raw_ptr, stream_holder.ptr)

            if log_info and elapsed.data is not None:
                self.logger.info(f"The Redistribute took {elapsed.data:.3f} ms to complete.")

            if release_workspace:
                ws.release(self.last_compute_event)
                self.last_compute_event = None

    def _execute_cutensormp(self, stream_holder, log_info, release_workspace, result):
        with (
            self._device_workspace.allocate_perhaps(stream_holder, get_last_event=lambda: self.last_compute_event) as device_ws,
            self._host_workspace.allocate_perhaps(stream_holder, get_last_event=lambda: self.last_compute_event) as host_ws,
        ):
            with self._cuda_scopes.launch_scope(stream_holder, timing=log_info) as (
                self.last_compute_event,
                elapsed,
            ):
                self._plan.execute(self.operand, result, host_ws, device_ws, stream_holder)

            if log_info and elapsed.data is not None:
                self.logger.info(f"The Redistribute took {elapsed.data:.3f} ms to complete.")

            if release_workspace:
                device_ws.release(self.last_compute_event)
                host_ws.release(self.last_compute_event)
                self.last_compute_event = None

    def free(self):
        """Free Redistribute resources.

        It is recommended that the :class:`Redistribute` object be used within a context,
        but if it's not possible then this method must be called explicitly to ensure that
        the Redistribute resources (especially internal library objects) are properly
        cleaned up.
        """

        if not self.valid_state:
            return

        try:
            with self._cuda_scopes.device_scope:
                self._device_workspace.release(self.last_compute_event)
                if self._host_workspace is not None:
                    self._host_workspace.release(self.last_compute_event)
                self.last_compute_event = None

                self._free_plan_resources()

                if self.handle is not None and self._use_cuFFTMp:
                    cufftMp.destroy_reshape(self.handle)
                self.handle = None

                if self.memory_space == "cpu" and not self._operand_released and self._use_cuFFTMp:
                    # In this case, self.operand is an internal GPU operand owned by
                    # Redistribute. Since the execution when user passes CPU operands is
                    # blocking, it's safe to call nvshmem_free here without additional
                    # synchronization.
                    self.operand.free_symmetric()

                # Set all attributes to None except for logger and valid_state
                _keep = {"logger", "valid_state"}
                for attr in list(vars(self)):
                    if attr not in _keep:
                        setattr(self, attr, None)

        except Exception as e:
            self.logger.critical("Internal error: only part of the Redistribute object's resources have been released.")
            self.logger.critical(str(e))
            raise e
        finally:
            self.valid_state = False

        if self.logger.isEnabledFor(logging.INFO):
            self.logger.info("The Redistribute object's resources have been released.")


@utils.docstring_decorator(SHARED_REDISTRIBUTE_DOCUMENTATION, skip_missing=False)
def redistribute(
    operand,
    /,
    input_distribution: Distribution,
    output_distribution: Distribution,
    *,
    sync_symmetric_memory: bool = True,
    options: RedistributeOptions | dict[str, Any] | None = None,
    stream: AnyStream | None = None,
):
    r"""
    redistribute({function_signature})

    Perform a redistribute operation on the provided operand to change its distribution
    across processes.

    .. versionchanged:: 1.0
         This function was previously ``nvmath.distributed.reshape.reshape``.

    .. versionchanged:: 1.1
         Redistribute now supports the BlockCyclic distribution, including
         distributions with a replication factor greater than one. The input
         layout requirement is relaxed, and the result layout can be chosen with
         :attr:`~nvmath.distributed.distribution.RedistributeOptions.result_layout`.

    Args:
        operand: {operand}

        input_distribution: {input_distribution}

        output_distribution: {output_distribution}

        sync_symmetric_memory: {sync_symmetric_memory}

        options: {options}

        stream: {stream}

    Returns:
        A tensor that remains on the same device and belongs to the same package as
        the input operand, with shape on each process according to the output
        distribution. For GPU operands on NVSHMEM symmetric memory, the result will
        also be on symmetric memory, and the user is responsible for explicitly
        deallocating it (for example, using
        ``nvmath.distributed.free_symmetric_memory(tensor)``)

    .. seealso::
        :class:`Redistribute`.

    Examples:

        >>> import cupy as cp
        >>> import nvmath.distributed
        >>> from nvmath.distributed.distribution import Slab

        Get process group used to initialize nvmath.distributed (for information on
        initializing nvmath.distributed, you can refer to the documentation or to the
        Redistribute examples in `nvmath/examples/distributed/redistribute
        <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/redistribute>`_):

        >>> process_group = nvmath.distributed.get_context().process_group
        >>> rank = process_group.rank

        Let's create a 3D floating-point ndarray on GPU, distributed across a certain number
        of processes, according to the Slab distribution with partitioning on the X axis.

        >>> global_shape = (128, 128, 128)
        >>> shape = Slab.X.shape(rank, global_shape)
        >>> device_id = nvmath.distributed.get_context().device_id
        >>> with cp.cuda.Device(device_id):
        ...     a = cp.random.rand(*shape)

        With Redistribute, we will change how the ndarray is distributed, by specifying
        the input distribution and the desired output distribution. In this example,
        we redistribute from Slab.X to Slab.Y.

        Perform the redistribute operation using :func:`redistribute`:

        >>> r = nvmath.distributed.distribution.redistribute(a, Slab.X, Slab.Y)

        NOTE: If the input is on NVSHMEM symmetric memory, the output will also be
        allocated on symmetric memory.

        See :class:`RedistributeOptions` for the complete list of available options.

        The package current stream is used by default, but a stream can be explicitly
        provided to the Redistribute operation. This can be done if the Redistribute
        operand is computed on a different stream, for example:

        >>> with cp.cuda.Device(device_id):
        ...     s = cp.cuda.Stream()
        ...     with s:
        ...         a = cp.random.rand(*shape)
        >>> r = nvmath.distributed.distribution.redistribute(a, Slab.X, Slab.Y, stream=s)

        The operation above runs on stream `s` and is ordered with respect to the input
        computation.

        Create a NumPy ndarray on the CPU.

        >>> import numpy as np
        >>> b = np.random.rand(*shape)

        Provide the NumPy ndarray to :func:`redistribute`, with the result also being
        a NumPy ndarray:

        >>> r = nvmath.distributed.distribution.redistribute(b, Slab.X, Slab.Y)

    Notes:
        - This function is a convenience wrapper around :class:`Redistribute` and is
          specifically meant for *single* use. The same computation can be performed
          with the stateful API.

    Further examples can be found in the `nvmath/examples/distributed/redistribute
    <https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/redistribute>`_
    directory.
    """

    with Redistribute(operand, input_distribution, output_distribution, options=options, stream=stream) as redistribute_obj:
        # Plan the Redistribute.
        redistribute_obj.plan(stream=stream)

        # Execute the Redistribute.
        result = redistribute_obj.execute(sync_symmetric_memory=sync_symmetric_memory, stream=stream)

    return result
