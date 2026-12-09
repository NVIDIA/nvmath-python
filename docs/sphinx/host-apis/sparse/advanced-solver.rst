Advanced Direct Solver (:mod:`nvmath.sparse.advanced`)
======================================================

.. module:: nvmath.sparse.advanced

The specialized sparse linear algebra module provides a direct solver for sparse linear
systems ``a @ x = b``, built on the `cuDSS library <https://docs.nvidia.com/cuda/cudss/>`_.
It exposes the stages of the solve (reordering, symbolic and numeric factorization, and
the solve itself) through configuration and preference objects, along with information
about each stage and memory estimates. Execution can be CUDA-only or hybrid
(CPU-GPU, see :class:`~nvmath.sparse.advanced.ExecutionHybrid`). Both a function-form
(:func:`~nvmath.sparse.advanced.direct_solver`) and a stateful class-form
(:class:`~nvmath.sparse.advanced.DirectSolver`) API are available; the stateful form
amortizes the cost of planning and factorization across repeated solves.

.. autosummary::
   :toctree: generated/

   direct_solver
   DirectSolver
   DirectSolverFactorizationConfig
   DirectSolverFactorizationInfo
   DirectSolverPlanConfig
   DirectSolverPlanInfo
   DirectSolverSolutionConfig
   memory_estimates_dtype

.. autosummary::
   :toctree: generated/
   :template: dataclass

   DirectSolverReorderingAlg
   DirectSolverFactorizationAlg
   DirectSolverSolveAlg
   DirectSolverPivotEpsilonAlg
   DirectSolverMatchingAlg
   DirectSolverMatrixType
   DirectSolverMatrixViewType
   DirectSolverOptions
   ExecutionCUDA
   ExecutionHybrid
   HybridMemoryModeOptions
   DirectSolverPlanPreferences
   DirectSolverFactorizationPreferences
   DirectSolverSolutionPreferences
