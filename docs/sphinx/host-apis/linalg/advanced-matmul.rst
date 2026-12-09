Specialized Linear Algebra APIs (:mod:`nvmath.linalg.advanced`)
===============================================================

.. module:: nvmath.linalg.advanced

The specialized linear algebra module includes a matrix multiplication API which only
accepts general matrices, but provides extra functionality such as epilog functions, more
options and controls over computational precision, and control over algorithm selection and
planning.

.. autosummary::
   :toctree: generated/

   matmul
   matrix_qualifiers_dtype
   Algorithm
   Matmul
   MatmulComputeType
   MatmulEpilog
   MatmulInnerShape
   MatmulNumericalImplFlags
   MatmulReductionScheme

.. autosummary::
   :toctree: generated/
   :template: dataclass

   MatmulEpilogPreferences
   MatmulOptions
   MatmulPlanPreferences
   MatmulQuantizationScales

Helpers
-------

The Specialized Linear Algebra helpers module :mod:`nvmath.linalg.advanced.helpers`
provides helper functions to facilitate working with some of the complex features of
:mod:`nvmath.linalg.advanced` module.

Matmul Helpers (:mod:`nvmath.linalg.advanced.helpers.matmul`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. module:: nvmath.linalg.advanced.helpers.matmul

.. autosummary::
   :toctree: generated/

   BlockScalingFormat
   create_mxfp8_scale
   invert_mxfp8_scale
   apply_mxfp8_scale
   quantize_to_fp4
   unpack_fp4
   get_block_scale_offset
   to_block_scale
   expand_block_scale
