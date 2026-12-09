.. module:: nvmath.bindings.cutensorMp

cuTENSORMp (:mod:`nvmath.bindings.cutensorMp`)
==============================================

For detailed documentation on the original C APIs, refer to the `cuTENSORMp documentation
<https://docs.nvidia.com/cuda/cutensor/latest/api/cutensorMp.html>`_.

Enums and constants
*******************

.. autosummary::
   :toctree: generated/

   Algo
   PlanAttribute
   TensorDescriptorAttribute
   cuTENSORMpError

Functions
*********

.. autosummary::
   :toctree: generated/

   create
   destroy
   clear_operation_cache
   create_tensor_descriptor
   tensor_descriptor_get_attribute
   get_tensor_descriptor_attribute_dtype
   destroy_tensor_descriptor
   create_contraction
   create_redistribution
   create_unfolding
   create_folding
   destroy_operation_descriptor
   create_plan_preference
   destroy_plan_preference
   create_plan
   destroy_plan
   set_stream
   get_plan_attribute_dtype
   plan_get_attribute
   contract
   redistribute
   unfold
   fold
