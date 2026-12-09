Generic Matrix Multiplication
=============================

.. currentmodule:: nvmath.sparse

The sparse matrix multiplication API accepts operands in any sparse format that can be
expressed as a :ref:`UST <ust-description>` (as well as the sparse and dense tensors that
interoperate with them) and executes on CUDA. Each operation is dispatched to cuSPARSE or
cuSPARSELt when a suitable library implementation exists, and otherwise to a kernel that is
generated for the operands and compiled just-in-time, so that any combination of formats
is supported. Matrix qualifiers can specify transpose or Hermitian operations on the
operands, and user-defined prolog, epilog, add, and multiply operations can optionally be
compiled and supplied to customize the computation (see
:ref:`compiling-python-functions`). Both a function-form (:func:`~nvmath.sparse.matmul`)
and a stateful class-form (:class:`~nvmath.sparse.Matmul`) API are available.

.. autosummary::
   :toctree: generated/

   matmul_matrix_qualifiers_dtype
   compile_matmul_prolog
   compile_matmul_epilog
   compile_matmul_add
   compile_matmul_atomic_add
   compile_matmul_mul
   Matmul
   matmul
   ComputeType
   MatmulBackend

.. autosummary::
   :toctree: generated/
   :template: dataclass

   ExecutionCUDA
   MatmulOptions
