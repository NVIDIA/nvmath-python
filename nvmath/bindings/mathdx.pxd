# This code was automatically generated across versions from 0.3.1 to 0.4.2. Do not modify it directly.



# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport intptr_t


# <<<< END OF PREAMBLE CONTENT >>>>

from .cymathdx cimport *


###############################################################################
# Types
###############################################################################




###############################################################################
# Enum
###############################################################################

ctypedef commondxValueType _CommondxValueType
ctypedef commondxStatusType _CommondxStatusType
ctypedef commondxPrecision _CommondxPrecision
ctypedef commondxArchModifier _CommondxArchModifier
ctypedef commondxOption _CommondxOption
ctypedef commondxExecution _CommondxExecution
ctypedef commondxCodeContainer _CommondxCodeContainer
ctypedef cublasdxApi _CublasdxApi
ctypedef cublasdxDevicePipelineType _CublasdxDevicePipelineType
ctypedef cublasdxTilePipelineType _CublasdxTilePipelineType
ctypedef cublasdxBlockSizeStrategy _CublasdxBlockSizeStrategy
ctypedef cublasdxType _CublasdxType
ctypedef cublasdxMemorySpace _CublasdxMemorySpace
ctypedef cublasdxTransposeMode _CublasdxTransposeMode
ctypedef cublasdxArrangement _CublasdxArrangement
ctypedef cublasdxFunction _CublasdxFunction
ctypedef cublasdxOperatorType _CublasdxOperatorType
ctypedef cublasdxTraitType _CublasdxTraitType
ctypedef cublasdxTensorType _CublasdxTensorType
ctypedef cublasdxTensorOption _CublasdxTensorOption
ctypedef cublasdxTensorTrait _CublasdxTensorTrait
ctypedef cublasdxPipelineTrait _CublasdxPipelineTrait
ctypedef cublasdxDeviceFunctionTrait _CublasdxDeviceFunctionTrait
ctypedef cublasdxDeviceFunctionOption _CublasdxDeviceFunctionOption
ctypedef cublasdxDeviceFunctionType _CublasdxDeviceFunctionType
ctypedef cufftdxApi _CufftdxApi
ctypedef cufftdxType _CufftdxType
ctypedef cufftdxDirection _CufftdxDirection
ctypedef cufftdxComplexLayout _CufftdxComplexLayout
ctypedef cufftdxRealMode _CufftdxRealMode
ctypedef cufftdxCodeType _CufftdxCodeType
ctypedef cufftdxOperatorType _CufftdxOperatorType
ctypedef cufftdxKnobType _CufftdxKnobType
ctypedef cufftdxTraitType _CufftdxTraitType
ctypedef cusolverdxApi _CusolverdxApi
ctypedef cusolverdxType _CusolverdxType
ctypedef cusolverdxFunction _CusolverdxFunction
ctypedef cusolverdxArrangement _CusolverdxArrangement
ctypedef cusolverdxTransposeMode _CusolverdxTransposeMode
ctypedef cusolverdxFillMode _CusolverdxFillMode
ctypedef cusolverdxSide _CusolverdxSide
ctypedef cusolverdxDiag _CusolverdxDiag
ctypedef cusolverdxOperatorType _CusolverdxOperatorType
ctypedef cusolverdxTraitType _CusolverdxTraitType
ctypedef curanddxDistribution _CuranddxDistribution
ctypedef curanddxNormalMethod _CuranddxNormalMethod
ctypedef curanddxGenerateMethod _CuranddxGenerateMethod
ctypedef curanddxGenerator _CuranddxGenerator
ctypedef curanddxOperatorType _CuranddxOperatorType
ctypedef curanddxDeviceFunctionType _CuranddxDeviceFunctionType
ctypedef curanddxTraitType _CuranddxTraitType
ctypedef commondxFunctionAbi _CommondxFunctionAbi
ctypedef commondxCodeType _CommondxCodeType
ctypedef cublasdxFillMode _CublasdxFillMode
ctypedef cublasdxSide _CublasdxSide
ctypedef cublasdxDiag _CublasdxDiag
ctypedef cublasdxStaticBlockDim _CublasdxStaticBlockDim
ctypedef cublasdxInputStreaming _CublasdxInputStreaming
ctypedef cublasdxWithPipeline _CublasdxWithPipeline
ctypedef cufftdxDeviceFunctionType _CufftdxDeviceFunctionType
ctypedef cufftdxThreadLinearization _CufftdxThreadLinearization
ctypedef cufftdxTransposition _CufftdxTransposition
ctypedef cufftdxThreadLayout _CufftdxThreadLayout
ctypedef cusolverdxJob _CusolverdxJob
ctypedef nvcompdxAlgorithm _NvcompdxAlgorithm
ctypedef nvcompdxDirection _NvcompdxDirection
ctypedef nvcompdxBlockWarpCompleteness _NvcompdxBlockWarpCompleteness
ctypedef nvcompdxOperatorType _NvcompdxOperatorType
ctypedef nvcompdxTraitType _NvcompdxTraitType


###############################################################################
# Functions
###############################################################################

cpdef long long int commondx_create_code() except? 0
cpdef commondx_set_code_option_int64(long long int code, int option, long long int value)
cpdef commondx_set_code_option_int64s(long long int code, int option, size_t count, values)
cpdef commondx_set_code_option_str(long long int code, int option, value)
cpdef long long int commondx_get_code_option_int64(long long int code, int option) except? 0
cpdef commondx_get_code_options_int64s(long long int code, int option, size_t size, array)
cpdef size_t commondx_get_code_ltoir_size(long long int code) except? 0
cpdef commondx_get_code_ltoir(long long int code, size_t size, out)
cpdef size_t commondx_get_code_num_ltoirs(long long int code) except? 0
cpdef commondx_get_code_ltoir_sizes(long long int code, size_t size, out)
cpdef commondx_get_code_ltoirs(long long int code, size_t size, out)
cpdef commondx_destroy_code(long long int code)
cpdef str commondx_status_to_str(int status)
cpdef int get_version() except? 0
cpdef tuple get_version_ex()
cpdef long long int cublasdx_create_descriptor() except? 0
cpdef cublasdx_set_option_str(long long int handle, int option, value)
cpdef cublasdx_set_operator_int64(long long int handle, int op, long long int value)
cpdef cublasdx_set_operator_int64s(long long int handle, int op, size_t count, array)
cpdef long long int cublasdx_create_tensor(long long int handle, int tensor_type) except? 0
cpdef long long int cublasdx_create_tensor_strided(int memory_space, int value_type, intptr_t ptr, long long int rank, shape, stride) except? 0
cpdef long long int cublasdx_make_tensor_like(long long int input, int value_type) except? 0
cpdef cublasdx_destroy_tensor(long long int tensor)
cpdef cublasdx_destroy_pipeline(long long int pipeline)
cpdef long long int cublasdx_create_device_pipeline(long long int handle, int device_pipeline_type, long long int pipeline_depth, int block_size_strategy, long long int tensor_a, long long int tensor_b) except? 0
cpdef long long int cublasdx_create_tile_pipeline(long long int handle, int tile_pipeline_type, long long int device_pipeline) except? 0
cpdef cublasdx_set_tensor_option_int64(long long int tensor, int option, long long int value)
cpdef cublasdx_finalize_tensors(size_t count, array)
cpdef cublasdx_finalize_pipelines(size_t count, array)
cpdef cublasdx_finalize(size_t count_tensors, tensors, size_t count_pipelines, pipelines)
cpdef long long int cublasdx_get_tensor_trait_int64(long long int tensor, int trait) except? 0
cpdef long long int cublasdx_get_pipeline_trait_int64(long long int pipeline, int trait) except? 0
cpdef cublasdx_get_pipeline_trait_int64s(long long int pipeline, int trait, size_t count, array)
cpdef size_t cublasdx_get_tensor_trait_str_size(long long int tensor, int trait) except? 0
cpdef size_t cublasdx_get_pipeline_trait_str_size(long long int pipeline, int trait) except? 0
cpdef cublasdx_get_tensor_trait_str(long long int tensor, int trait, size_t size, value)
cpdef cublasdx_get_pipeline_trait_str(long long int pipeline, int trait, size_t size, value)
cpdef long long int cublasdx_create_device_function(long long int handle, int device_function_type, size_t count, array) except? 0
cpdef cublasdx_destroy_device_function(long long int device_function)
cpdef long long int cublasdx_create_device_function_with_pipelines(long long int handle, int device_function_type, size_t tensor_count, tensors, size_t pipeline_count, pipelines) except? 0
cpdef cublasdx_finalize_device_functions(long long int code, size_t count, array)
cpdef size_t cublasdx_get_device_function_trait_str_size(long long int device_function, int trait) except? 0
cpdef cublasdx_get_device_function_trait_str(long long int device_function, int trait, size_t size, value)
cpdef size_t cublasdx_get_ltoir_size(long long int handle) except? 0
cpdef cublasdx_get_ltoir(long long int handle, size_t size, lto)
cpdef size_t cublasdx_get_trait_str_size(long long int handle, int trait) except? 0
cpdef cublasdx_get_trait_str(long long int handle, int trait, size_t size, value)
cpdef long long int cublasdx_get_trait_int64(long long int handle, int trait) except? 0
cpdef cublasdx_get_trait_int64s(long long int handle, int trait, size_t count, array)
cpdef str cublasdx_operator_type_to_str(int op)
cpdef str cublasdx_trait_type_to_str(int trait)
cpdef cublasdx_finalize_code(long long int code, long long int handle)
cpdef cublasdx_destroy_descriptor(long long int handle)
cpdef long long int cufftdx_create_descriptor() except? 0
cpdef cufftdx_set_option_str(long long int handle, int opt, value)
cpdef size_t cufftdx_get_knob_int64size(long long int handle, size_t num_knobs, knobs_ptr) except? 0
cpdef cufftdx_get_knob_int64s(long long int handle, size_t num_knobs, knobs_ptr, size_t size, intptr_t values)
cpdef cufftdx_set_operator_int64(long long int handle, int op, long long int value)
cpdef cufftdx_set_operator_int64s(long long int handle, int op, size_t count, array)
cpdef size_t cufftdx_get_ltoir_size(long long int handle) except? 0
cpdef cufftdx_get_ltoir(long long int handle, size_t size, lto)
cpdef size_t cufftdx_get_trait_str_size(long long int handle, int trait) except? 0
cpdef cufftdx_get_trait_str(long long int handle, int trait, size_t size, value)
cpdef long long int cufftdx_get_trait_int64(long long int handle, int trait) except? 0
cpdef cufftdx_get_trait_int64s(long long int handle, int trait, size_t count, array)
cpdef int cufftdx_get_trait_commondx_data_type(long long int handle, int trait) except? -1
cpdef cufftdx_finalize_code(long long int code, long long int handle)
cpdef cufftdx_destroy_descriptor(long long int handle)
cpdef str cufftdx_operator_type_to_str(int op)
cpdef str cufftdx_trait_type_to_str(int op)
cpdef long long int cusolverdx_create_descriptor() except? 0
cpdef cusolverdx_set_option_str(long long int handle, int opt, value)
cpdef cusolverdx_set_operator_int64(long long int handle, int op, long long int value)
cpdef cusolverdx_set_operator_int64s(long long int handle, int op, size_t count, array)
cpdef size_t cusolverdx_get_ltoir_size(long long int handle) except? 0
cpdef cusolverdx_get_ltoir(long long int handle, size_t size, lto)
cpdef size_t cusolverdx_get_universal_fatbin_size(long long int handle) except? 0
cpdef cusolverdx_get_universal_fatbin(long long int handle, size_t fatbin_size, fatbin)
cpdef size_t cusolverdx_get_trait_str_size(long long int handle, int trait) except? 0
cpdef cusolverdx_get_trait_str(long long int handle, int trait, size_t size, value)
cpdef long long int cusolverdx_get_trait_int64(long long int handle, int trait) except? 0
cpdef cusolverdx_get_trait_int64s(long long int handle, int trait, size_t count, values)
cpdef cusolverdx_finalize_code(long long int code, long long int handle)
cpdef cusolverdx_destroy_descriptor(long long int handle)
cpdef str cusolverdx_operator_type_to_str(int op)
cpdef str cusolverdx_trait_type_to_str(int trait)
cpdef tuple curanddx_get_version()
cpdef long long int curanddx_create_descriptor() except? 0
cpdef curanddx_set_option_str(long long int handle, int opt, value)
cpdef curanddx_set_operator_int64(long long int handle, int op, long long int value)
cpdef curanddx_set_operator_doubles(long long int handle, int op, size_t count, values)
cpdef size_t curanddx_get_trait_str_size(long long int handle, int trait) except? 0
cpdef curanddx_get_trait_str(long long int handle, int trait, size_t size, value)
cpdef long long int curanddx_get_trait_int64(long long int handle, int trait) except? 0
cpdef curanddx_finalize_code(long long int code, long long int handle)
cpdef curanddx_destroy_descriptor(long long int handle)
cpdef str curanddx_operator_type_to_str(int op)
cpdef str curanddx_distribution_to_str(int dist)
cpdef str curanddx_generator_to_str(int generator)
cpdef str curanddx_generate_method_to_str(int generate_method)
cpdef str curanddx_normal_method_to_str(int normal_method)
cpdef str curanddx_trait_type_to_str(int trait)
cpdef size_t commondx_get_code_ptx_size(long long int code) except? 0
cpdef commondx_get_code_ptx(long long int code, size_t size, out)
cpdef size_t cublasdx_get_universal_fatbin_size(long long int handle) except? 0
cpdef cublasdx_get_universal_fatbin(long long int handle, size_t fatbin_size, fatbin)
cpdef cublasdx_finalize_codes(long long int code, size_t count, handles)
cpdef cufftdx_finalize_codes(long long int code, size_t count, handles)
cpdef cusolverdx_finalize_codes(long long int code, size_t count, handles)
cpdef curanddx_finalize_codes(long long int code, size_t count, handles)
cpdef tuple nvcompdx_get_version()
cpdef long long int nvcompdx_create_descriptor() except? 0
cpdef nvcompdx_set_operator_int64(long long int handle, int op, long long int value)
cpdef nvcompdx_set_operator_int64s(long long int handle, int op, size_t count, array)
cpdef nvcompdx_set_option_str(long long int handle, int opt, value)
cpdef long long int nvcompdx_get_trait_int64(long long int handle, int trait) except? 0
cpdef nvcompdx_get_trait_int64s(long long int handle, int trait, size_t count, values)
cpdef size_t nvcompdx_get_trait_str_size(long long int handle, int trait) except? 0
cpdef nvcompdx_get_trait_str(long long int handle, int trait, size_t size, value)
cpdef size_t nvcompdx_get_ltoir_size(long long int handle) except? 0
cpdef nvcompdx_get_ltoir(long long int handle, size_t size, lto)
cpdef size_t nvcompdx_get_universal_fatbin_size(long long int handle) except? 0
cpdef nvcompdx_get_universal_fatbin(long long int handle, size_t fatbin_size, fatbin)
cpdef nvcompdx_finalize_code(long long int code, long long int handle)
cpdef nvcompdx_finalize_codes(long long int code, size_t count, handles)
cpdef nvcompdx_destroy_descriptor(long long int handle)
cpdef str nvcompdx_operator_type_to_str(int op)
cpdef str nvcompdx_trait_type_to_str(int trait)
cpdef str nvcompdx_algorithm_to_str(int algo)
cpdef str nvcompdx_direction_to_str(int dir)
