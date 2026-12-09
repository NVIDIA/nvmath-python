# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import logging
import math
import sys
from collections.abc import Sequence

import pytest

from nvmath.linalg import DirectSolver, FactorizeInfo

from ....helpers import check_freed_after, record_event, requires_cupy, requires_torch, use_stream, wait_event
from .params import ALL_FRAMEWORKS, BATCH_FORMAT_COMBINATIONS
from .solver_utils import create_solver_operands, verify_solution


def _small_numpy_cpu_operands(
    *,
    batch_shape=None,
    lhs_batch_format=None,
    rhs_batch_format=None,
):
    """Small fixed-size CPU problem for fast precondition tests."""
    return create_solver_operands(
        "numpy",
        "float32",
        4,
        2,
        use_cuda=False,
        batch_shape=batch_shape,
        lhs_batch_format=lhs_batch_format,
        rhs_batch_format=rhs_batch_format,
    )


class TestDirectSolverStatefulAPI:
    """State transitions, stream ordering, and operand-lifecycle rules."""

    @requires_torch
    @pytest.mark.parametrize("operand_name", ("a", "b"))
    def test_non_inplace_rejects_torch_lazy_conjugation(self, operand_name):
        """PyTorch's lazy conjugation is rejected even when the operand is copied."""
        a, b = create_solver_operands("torch", "complex64", 4, 2, use_cuda=True)
        operands = {"a": a, "b": b}
        operands[operand_name] = operands[operand_name].conj()
        assert operands[operand_name].is_conj()

        with pytest.raises(ValueError, match=rf"lazy conjugation of operand '{operand_name}'"):
            DirectSolver(**operands)

    @requires_torch
    @pytest.mark.parametrize("operand_name", ("a", "b"))
    @pytest.mark.parametrize("during_reset", (False, True))
    def test_inplace_rejects_torch_lazy_conjugation(self, operand_name, during_reset):
        """Raw in-place pointers cannot represent PyTorch's lazy conjugation."""
        a, b = create_solver_operands("torch", "complex64", 4, 2, use_cuda=True)
        # Both in-place operands need column-major matrix layouts.
        a = a.mT.contiguous().mT
        b = b.mT.contiguous().mT
        option_name = f"inplace_{operand_name}"
        options = {option_name: True}
        match = rf"lazy conjugation of operand '{operand_name}'"

        if during_reset:
            with DirectSolver(a, b, options=options) as solver:
                new_operand = (a if operand_name == "a" else b).clone().conj()
                with pytest.raises(ValueError, match=match):
                    solver.reset_operands(**{operand_name: new_operand})
        else:
            operand = a if operand_name == "a" else b
            operands = {"a": a, "b": b, operand_name: operand.conj()}
            with pytest.raises(ValueError, match=match):
                DirectSolver(**operands, options=options)

    def test_factorize_rejected_before_plan(self):
        """factorize() is rejected before plan()."""
        a, b = _small_numpy_cpu_operands()
        with (
            DirectSolver(a, b) as solver,
            pytest.raises(
                RuntimeError,
                match=r"Factorization cannot be performed before plan\(\) has been called\.",
            ),
        ):
            solver.factorize()

    def test_solve_rejected_before_factorize(self):
        """solve() is rejected before factorize()."""
        a, b = _small_numpy_cpu_operands()
        with DirectSolver(a, b) as solver:
            solver.plan()
            with pytest.raises(
                RuntimeError,
                match=r"Solver Execution cannot be performed before factorize\(\) has been called\.",
            ):
                solver.solve()

    @pytest.mark.parametrize("release_method", ("factorize", "solve"))
    @pytest.mark.parametrize("release_workspace", (False, True))
    def test_release_workspace(self, release_method, release_workspace):
        """Released workspace is reallocated; retained workspace is reused."""
        from nvmath.memory import _MEMORY_MANAGER

        class CountingAllocator(_MEMORY_MANAGER["cuda"]):
            def __init__(self, device_id, logger):
                super().__init__(device_id, logger)
                self.num_allocations = 0

            def memalloc_async(self, size, stream, *args, **kwargs):
                self.num_allocations += 1
                return super().memalloc_async(size, stream, *args, **kwargs)

        a, b = _small_numpy_cpu_operands()
        allocator = CountingAllocator(0, logging.getLogger())
        with DirectSolver(a, b, options={"allocator": allocator}) as solver:
            solver.plan()
            for iteration in range(2):
                info = solver.factorize(release_workspace=release_workspace if release_method == "factorize" else False)
                info.raise_if_failed()
                x = solver.solve(release_workspace=release_workspace if release_method == "solve" else False)
                verify_solution(a, b, x)
                if iteration == 0:
                    solver.reset_operands(a=a)

        assert allocator.num_allocations == 1 + release_workspace

    @ALL_FRAMEWORKS
    @pytest.mark.parametrize("planned", (False, True))
    def test_release_operands_before_compute(self, framework, use_cuda, planned):
        """Operands can be released even when no compute event has been recorded."""
        a, b = create_solver_operands(framework, "float32", 4, 2, use_cuda=use_cuda)
        with DirectSolver(a, b) as solver:
            if planned:
                solver.plan()
            solver.release_operands()
            solver.reset_operands(a=a, b=b)
            solver.plan()
            solver.factorize().raise_if_failed()
            verify_solution(a, b, solver.solve())

    @pytest.mark.parametrize("method", ("plan", "factorize", "solve"))
    def test_release_operands_then_execute_fails(self, method):
        """
        plan / factorize / solve cannot run after release_operands() until
        reset_operands().
        """
        a, b = _small_numpy_cpu_operands()
        with DirectSolver(a, b) as solver:
            solver.plan()
            solver.factorize()
            solver.solve()
            solver.release_operands()
            with pytest.raises(
                RuntimeError,
                match="cannot be performed after the operands have been released",
            ):
                getattr(solver, method)()

    @pytest.mark.parametrize("which", ("a", "b"))
    def test_release_operands_reset_requires_both_operands(self, which):
        """
        After release_operands(), reset_operands must receive both ``a`` and ``b``.
        """
        a0, b0 = _small_numpy_cpu_operands()
        a1, b1 = _small_numpy_cpu_operands()
        with DirectSolver(a0, b0) as solver:
            solver.plan()
            solver.factorize()
            solver.solve()
            solver.release_operands()
            with pytest.raises(
                ValueError,
                match="both 'a' and 'b' must be provided to reset_operands",
            ):
                if which == "a":
                    solver.reset_operands(a=a1)
                else:
                    solver.reset_operands(b=b1)

    @BATCH_FORMAT_COMBINATIONS
    def test_reset_lhs_invalidates_factorization(self, batch_shape, lhs_batch_format, rhs_batch_format):
        """After reset_operands(a=...), solve() requires factorize() again."""
        a0, b0 = _small_numpy_cpu_operands(
            batch_shape=batch_shape,
            lhs_batch_format=lhs_batch_format,
            rhs_batch_format=rhs_batch_format,
        )
        a1, _ = _small_numpy_cpu_operands(
            batch_shape=batch_shape,
            lhs_batch_format=lhs_batch_format,
            rhs_batch_format=rhs_batch_format,
        )
        with DirectSolver(a0, b0) as solver:
            solver.plan()
            solver.factorize()
            solver.solve()
            solver.reset_operands(a=a1)
            with pytest.raises(
                RuntimeError,
                match=r"cannot be performed before factorize\(\) has been called\.",
            ):
                solver.solve()

    @requires_cupy
    @BATCH_FORMAT_COMBINATIONS
    def test_factorize_info(self, batch_shape, lhs_batch_format, rhs_batch_format):
        framework = "cupy"
        cupy = pytest.importorskip(framework)
        a0, b0 = create_solver_operands(
            framework,
            "float32",
            32,
            8,
            use_cuda=True,
            batch_shape=batch_shape,
            lhs_batch_format=lhs_batch_format,
            rhs_batch_format=rhs_batch_format,
        )

        status_stream = cupy.cuda.Stream(non_blocking=True)
        current_stream = cupy.cuda.get_current_stream()

        with DirectSolver(a0, b0) as solver:
            solver.plan()
            info = solver.factorize()
            factorize_event = current_stream.record()
            x0 = solver.solve()
            assert isinstance(info, FactorizeInfo)

            # Seed the host-side status storage with a failure sentinel. The status
            # check must retrieve and use the successful status produced on the device.
            info._info_host.tensor[:] = 1
            status_stream.wait_event(factorize_event)
            info.raise_if_failed(stream=status_stream)
            info_value = info.get_value()
            if batch_shape is None:
                size = 1
            else:
                size = math.prod(batch_shape)
            assert info_value.size == size
            assert (info_value == 0).all()
            verify_solution(a0, b0, x0)

    @BATCH_FORMAT_COMBINATIONS
    @pytest.mark.parametrize("framework", ("torch", "cupy"))
    def test_stream_ordering(self, framework, batch_shape, lhs_batch_format, rhs_batch_format):
        """Chain asynchronous solver operations across two event-ordered streams."""
        module = pytest.importorskip(framework)

        kwargs = {"non_blocking": True} if framework == "cupy" else {}

        s0 = module.cuda.Stream(**kwargs)
        s1 = module.cuda.Stream(**kwargs)

        n, nrhs = 128, 4
        dtype = "float32"

        with use_stream(s0):
            # Omitting ``stream`` uses the package's current stream, ``s0``. Ignore
            # factorization status so no status retrieval synchronizes execution.
            a0, b0 = create_solver_operands(
                framework,
                dtype,
                n,
                nrhs,
                use_cuda=True,
                batch_shape=batch_shape,
                lhs_batch_format=lhs_batch_format,
                rhs_batch_format=rhs_batch_format,
            )

            with DirectSolver(a0, b0) as solver:
                solver.plan()
                solver.factorize()
                solver.solve()

                # Create replacement operands on ``s1``, then order their consumption
                # on ``s0`` without synchronizing the host.
                with use_stream(s1):
                    a1, b1 = create_solver_operands(
                        framework,
                        dtype,
                        n,
                        nrhs,
                        use_cuda=True,
                        batch_shape=batch_shape,
                        lhs_batch_format=lhs_batch_format,
                        rhs_batch_format=rhs_batch_format,
                    )
                    event = record_event(s1)

                wait_event(s0, event)
                solver.reset_operands_unchecked(a=a1, b=b1)
                solver.factorize()
                x1 = solver.solve()

                # Order validation on ``s1`` after the second solve on ``s0``.
                event = record_event(s0)
                wait_event(s1, event)

                with use_stream(s1):
                    verify_solution(a1, b1, x1)


@ALL_FRAMEWORKS
@BATCH_FORMAT_COMBINATIONS
class TestDirectSolverReferenceCount:
    """Refcount checks across frameworks and batching layouts."""

    def test_reference_count(self, framework, use_cuda, batch_shape, lhs_batch_format, rhs_batch_format):
        """
        After the context exits, user tensors ``a`` and ``b`` refcount matches
        pre-solver.
        """
        dtype = "float32"
        a, b = create_solver_operands(
            framework,
            dtype,
            4,
            2,
            use_cuda,
            batch_shape=batch_shape,
            lhs_batch_format=lhs_batch_format,
            rhs_batch_format=rhs_batch_format,
        )
        initial_refcount_a = sys.getrefcount(a)
        initial_refcount_b = sys.getrefcount(b)
        with DirectSolver(a, b) as solver:
            solver.plan()
            solver.factorize()
            x = solver.solve()
            verify_solution(a, b, x)
            if not isinstance(x, Sequence):
                # check_freed_after does not work for Sequence types
                with check_freed_after(x, "post op: x should have sole ownership"):
                    del x

        assert sys.getrefcount(a) == initial_refcount_a, "post op: a refcount changed"
        assert sys.getrefcount(b) == initial_refcount_b, "post op: b refcount changed"

        if lhs_batch_format != "explicit":
            with check_freed_after(a, "post op: a should have sole ownership"):
                del a
        if rhs_batch_format != "explicit":
            with check_freed_after(b, "post op: b should have sole ownership"):
                del b

    def test_release_operands_ref_count(self, framework, use_cuda, batch_shape, lhs_batch_format, rhs_batch_format):
        dtype = "float32"
        a, b = create_solver_operands(
            framework,
            dtype,
            4,
            2,
            use_cuda,
            batch_shape=batch_shape,
            lhs_batch_format=lhs_batch_format,
            rhs_batch_format=rhs_batch_format,
        )
        initial_refcount_a = sys.getrefcount(a)
        initial_refcount_b = sys.getrefcount(b)
        with DirectSolver(a, b) as solver:
            solver.plan()
            solver.factorize()
            solver.solve()
            solver.release_operands()
            assert sys.getrefcount(a) == initial_refcount_a, "post op: a refcount changed"
            assert sys.getrefcount(b) == initial_refcount_b, "post op: b refcount changed"

            if lhs_batch_format != "explicit":
                with check_freed_after(a, "post op: a should have sole ownership"):
                    del a
            if rhs_batch_format != "explicit":
                with check_freed_after(b, "post op: b should have sole ownership"):
                    del b
