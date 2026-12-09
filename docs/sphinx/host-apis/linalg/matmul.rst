Matrix Multiplication
=====================

.. currentmodule:: nvmath.linalg

Accepts structured matrices via :ref:`matrix qualifiers <matrix-tensor-qualifiers>`
(general, triangular, symmetric, Hermitian, diagonal) in addition to dense full
matrices. Runs on either CPU or CUDA execution.

.. autosummary::
   :toctree: generated/

   matmul
   Matmul
   matrix_qualifiers_dtype
   ComputeType
   DiagonalMatrixQualifier
   GeneralMatrixQualifier
   HermitianMatrixQualifier
   InvalidMatmulState
   SymmetricMatrixQualifier
   TriangularMatrixQualifier
   SideMode
   FillMode
   DiagType

.. autosummary::
   :toctree: generated/
   :template: dataclass

   MatmulOptions
