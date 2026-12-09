**************************
Distributed Linear Algebra
**************************

The distributed Linear Algebra APIs in nvmath-python leverage NVIDIA's high-performance
distributed math libraries to perform dense linear algebra on multi-node multi-GPU systems
at scale, directly from host code. They currently provide:

* :ref:`Matrix multiplication <distributed-linalg-matmul>`, built on the NVIDIA
  cuBLASMp library.
* :ref:`Direct linear solver <distributed-linalg-solver>`, built on the NVIDIA
  cuSOLVERMp library.

Each operation offers both stateless function-form APIs and stateful class-form APIs. As
with all distributed APIs, the operands on each process are the **local partition** of the
global operands, and the user specifies the **distribution**.

**Operand distribution.** These APIs natively use the block-cyclic distribution
(see :ref:`distribution-block-cyclic`), so the distribution you specify for each
operand must be compatible with it. The supported choices are
:ref:`distribution-block-cyclic` and :ref:`distribution-slab` (latter with
uniform partition sizes).

**Memory layout.** cuBLASMp and cuSOLVERMp require operands to use Fortran-order memory
layout, while Python libraries such as NumPy and PyTorch use C-order by default.
See :ref:`distribution-mem-layout` for guidelines on memory layout conversion
for distributed operands and potential implications on distribution.

API Reference
=============

.. module:: nvmath.distributed.linalg

.. toctree::
   :maxdepth: 1

   Advanced Matrix Multiplication <advanced-matmul>
   Direct Linear Solver <direct-solver>
