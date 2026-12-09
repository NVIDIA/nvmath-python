# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests specific to the FFT key APIs: :meth:`nvmath.fft.FFT.create_key` and the
matching :meth:`nvmath.fft.FFT.get_key` instance method."""

import sys

import numpy as np
import pytest

import nvmath
from nvmath.internal import tensor_wrapper

from .utils.common_axes import (
    DType,
    Framework,
    MemBackend,
)
from .utils.input_fixtures import (
    get_random_input_data,
    init_assert_exec_backend_specified,
)
from .utils.support_matrix import multi_gpu_only, supported_backends

# DO NOT REMOVE, this call creates a fixture that enforces
# specifying execution option to the FFT calls in tests
# defined in this file
assert_exec_backend_specified = init_assert_exec_backend_specified()

# Metadata keys need the operand's package: tests without a live operand use NumPy on the
# host and CuPy on the GPU.
_PACKAGE = {"cpu": "numpy", "cuda": "cupy"}


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "shape", "ndim", "axes"),
    [
        (
            framework,
            exec_backend,
            mem_backend,
            shape,
            ndim,
            axes,
        )
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for shape, ndim, axes in [
            ((128,), 1, (0,)),
            ((128,), 1, (-1,)),
            ((64, 128), 2, (1,)),
            ((64, 128), 2, (0, 1)),
            ((64, 128), 2, (-1,)),
        ]
    ],
)
@pytest.mark.parametrize("inplace", [False, True])
def test_key_from_init_matches_create_key(
    seeder,
    framework,
    exec_backend,
    mem_backend,
    shape,
    ndim,
    axes,
    inplace,
):
    """
    This test verifies that using the same data to create an FFT object and
    calling get_key() on the object produces the same key as calling
    the static create_key() method.
    """

    dtype = DType.complex64

    # Generate random operand
    signal = get_random_input_data(framework, shape, dtype, mem_backend)

    # Create FFT object and get key from instance method
    options = {"inplace": inplace}
    with nvmath.fft.FFT(signal, axes=axes, options=options, execution=exec_backend.nvname) as f:
        f.plan()
        key_from_instance = f.get_key()

    # Get key from static method
    key_from_static = nvmath.fft.FFT.create_key(signal, axes=axes, options=options, execution=exec_backend.nvname)

    # Verify they match
    assert key_from_instance == key_from_static, (
        f"Keys do not match for ndim={ndim}, axes={axes}\nInstance key: {key_from_instance}\nStatic key: {key_from_static}"
    )


@pytest.mark.parametrize("exec_backend", supported_backends.exec)
@pytest.mark.parametrize("shape, axes", [((128,), None), ((8, 16), None), ((8, 16), (1,)), ((8, 16), (0, 1))])
@pytest.mark.parametrize("options_type", [dict, nvmath.fft.FFTOptions])
def test_inplace_mode_is_part_of_key(exec_backend, shape, axes, options_type):
    """Identical backend plan arguments must not collide across in-place modes."""
    signal = np.ones(shape, dtype=np.complex64)
    keys = []
    for inplace in (False, True):
        options = options_type(inplace=inplace)
        key = nvmath.fft.FFT.create_key(signal, axes=axes, options=options, execution=exec_backend.nvname)
        metadata_key = nvmath.fft.FFT.create_key_from_metadata(
            "numpy", shape, "complex64", "cpu", axes=axes, options=options, execution=exec_backend.nvname
        )
        assert key == metadata_key
        assert key[-1][0] is inplace
        keys.append(key)

    assert keys[0][:-1] == keys[1][:-1]
    assert len(set(keys)) == 2


def test_key_operation_spec():
    """The key's operation_spec separates the effective blocking, a custom workspace
    allocator (by identity), and the result-layout policy when it applies."""

    def key(memory_space="cuda", shape=(8,), strides=None, axes=None, **options):
        return nvmath.fft.FFT.create_key_from_metadata(
            _PACKAGE[memory_space],
            shape,
            "complex64",
            memory_space,
            strides=strides,
            axes=axes,
            options=options,
            execution="cuda",
        )

    # Only a GPU operand can run non-blocking; a host operand always blocks.
    assert key(blocking=True) != key(blocking="auto")
    assert key("cpu", blocking=True) == key("cpu", blocking="auto")
    # The same allocator object gives the same key; another allocator, or none, does not.
    alloc1, alloc2 = object(), object()
    assert key(allocator=alloc1) == key(allocator=alloc1)
    assert key(allocator=alloc1) != key(allocator=alloc2)
    assert key(allocator=alloc1) != key()
    # The result-layout policy counts only when a batch axis sits inside the sample. With
    # the batch already outer, both policies share a key.
    assert key(shape=(8, 16), axes=(1,), result_layout="natural") == key(shape=(8, 16), axes=(1,), result_layout="optimized")
    # Overlapping windows with tied strides: these keys were equal without the policy.
    assert key(shape=(2, 2, 1), strides=(1, 1, 0), axes=(1,), result_layout="natural") != key(
        shape=(1, 2, 2), strides=(0, 1, 1), axes=(1,), result_layout="optimized"
    )


@pytest.mark.parametrize("exec_backend", supported_backends.exec)
@pytest.mark.parametrize(
    "shape, order, axes",
    [
        ((4, 4, 8), "F", (0, 2)),
        ((4, 8, 16), "C", (0, 2)),
        ((16, 8), "C", (0,)),
        ((8, 16), "C", (1,)),
    ],
)
def test_inplace_ignores_result_layout(exec_backend, shape, order, axes):
    """result_layout is ignored in place: 'natural' must not reject a layout that
    'optimized' accepts, and both policies share a key and give the same result."""
    rng = np.random.default_rng(42)
    data = (rng.random(shape) + 1j * rng.random(shape)).astype(np.complex64)
    reference = np.fft.fftn(data, axes=axes)
    keys = []
    for result_layout in ("natural", "optimized"):
        signal = np.array(data, order=order)
        options = {"inplace": True, "result_layout": result_layout}
        key = nvmath.fft.FFT.create_key(signal, axes=axes, options=options, execution=exec_backend.nvname)
        with nvmath.fft.FFT(signal, axes=axes, options=options, execution=exec_backend.nvname) as f:
            f.plan()
            assert f.get_key() == key
            f.execute()
        np.testing.assert_allclose(signal, reference, rtol=1e-4, atol=1e-4)
        keys.append(key)
    assert keys[0] == keys[1]


@pytest.mark.parametrize("exec_backend", supported_backends.exec)
def test_key_operand_spec(exec_backend):
    """The key's operand_spec separates the operand's package and the GPU holding it."""

    def key(package, memory_space, **kwargs):
        return nvmath.fft.FFT.create_key_from_metadata(
            package, (8,), "complex64", memory_space, execution=exec_backend.nvname, **kwargs
        )

    # Same layout and device, different packages.
    assert key("numpy", "cpu") != key("torch", "cpu")
    assert key("cupy", "cuda") != key("torch", "cuda")
    # A GPU operand on another device. Compare operand_spec (key[3]) directly: with CUDA
    # execution, the execution part (key[2]) also names the GPU.
    assert key("cupy", 0)[3] != key("cupy", 1)[3]


@pytest.mark.parametrize("exec_backend", supported_backends.exec)
@pytest.mark.parametrize("shape", [(128,), (8, 16)])
@pytest.mark.parametrize("options", [None, {}])
def test_default_options_key_matches_explicit_out_of_place(exec_backend, shape, options):
    """Default-option specializations preserve the out-of-place key."""
    memory_space = exec_backend.mem.name
    package = _PACKAGE[memory_space]
    default_key = nvmath.fft.FFT.create_key_from_metadata(package, shape, "complex64", memory_space, options=options)
    explicit_key = nvmath.fft.FFT.create_key_from_metadata(
        package, shape, "complex64", memory_space, options={"inplace": False}, execution=exec_backend.nvname
    )
    assert default_key == explicit_key
    assert default_key[-1][0] is False


@pytest.mark.parametrize("exec_backend", supported_backends.exec)
@pytest.mark.parametrize("dtype_name", ["complex64", "complex128", "float32", "float64"])
def test_create_key_from_metadata_numpy_dtype(exec_backend, dtype_name):
    """A numpy.dtype or NumPy scalar type yields the same key as the dtype name."""
    memory_space = exec_backend.mem.name
    keys = [
        nvmath.fft.FFT.create_key_from_metadata(
            _PACKAGE[memory_space], (8, 16), dtype, memory_space, execution=exec_backend.nvname
        )
        for dtype in (dtype_name, np.dtype(dtype_name), np.dtype(dtype_name).type)
    ]
    assert keys[0] == keys[1] == keys[2]


@pytest.mark.parametrize("exec_backend", supported_backends.exec)
def test_inplace_rejected_for_non_c2c(exec_backend):
    """In-place is only valid for C2C; the static key API must reject R2C/C2R."""
    with pytest.raises(ValueError, match="complex-to-complex"):
        nvmath.fft.FFT.create_key_from_metadata(
            _PACKAGE[exec_backend.mem.name],
            (128,),
            "float32",
            exec_backend.mem.name,
            options={"inplace": True},
            execution=exec_backend.nvname,
        )


@pytest.mark.parametrize("exec_backend", supported_backends.exec)
def test_key_cross_device_strided_operand(exec_backend):
    """
    create_key() and get_key() should return the same key for cross-device execution
    with a strided (non-contiguous) NumPy array as user-provided operand.
    """

    base_shape = 10, 30, 40
    a = np.arange(np.prod(base_shape), dtype=np.float32).reshape(base_shape)
    # Create a strided (non-contiguous) array via slicing
    a = a[4:, 3:, 1:]

    axes = (-2, -1)
    options = {"fft_type": "R2C"}

    # Get key from static method (computes from user's original operand)
    key_from_static = nvmath.fft.FFT.create_key(a, axes=axes, options=options, execution=exec_backend.nvname)

    # Create FFT object and get key from instance method
    with nvmath.fft.FFT(a, axes=axes, options=options, execution=exec_backend.nvname) as fft:
        fft.plan()
        key_from_instance = fft.get_key()

    # Verify they match
    assert key_from_instance == key_from_static, (
        f"Keys do not match for cross-device strided operand.\nInstance key: {key_from_instance}\nStatic key: {key_from_static}"
    )


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "shape1", "shape2", "axes"),
    [
        (framework, exec_backend, mem_backend, shape1, shape2, axes)
        for framework in Framework.enabled()
        for exec_backend in supported_backends.exec
        for mem_backend in supported_backends.framework_mem[framework]
        for shape1, shape2, axes in [
            # 1D FFT with rearranged batch dims
            ((2, 3, 64), (3, 2, 64), (2,)),
            ((4, 2, 32), (2, 4, 32), (2,)),
            # 2D FFT with rearranged batch dims
            ((2, 3, 16, 32), (3, 2, 16, 32), (2, 3)),
            ((5, 2, 8, 16), (2, 5, 8, 16), (2, 3)),
        ]
    ],
)
def test_rearranged_batch_dims_produce_same_key(framework, exec_backend, mem_backend, shape1, shape2, axes):
    """
    Verify that rearranging batch dimensions produces the same FFT key
    for both 1D and 2D FFTs.
    This is the premise for test_reset_operand_with_rearranged_batch_dims.

    For the 1D case with shape1=(2,3,64), shape2=(3,2,64), axes=(2,):

                            Operand 1           Operand 2
                            ---------           ---------
    shape                   (2, 3, 64)          (3, 2, 64)          <- different
    strides                 (192, 64, 1)        (128, 64, 1)        <- different

    FFT axis (2):
      stride                1                   1                   <- same
      size                  64                  64                  <- same

    Batch axes (0, 1):
      batch_size            2 x 3 = 6           3 x 2 = 6           <- same
      sorted batch strides  (64, 192)           (64, 128)           <- different

    cuFFT plan parameters, the full key includes all of these:
      istride               1                   1                   <- same
      idistance             64 (min batch str)  64 (min batch str)  <- same
      ostride               1                   1                   <- same
      odistance             64                  64                  <- same
      fft_batch_size        6                   6                   <- same
      embedding_shape       (64,)               (64,)               <- same
      fft_in/out_shape      (64,)               (64,)               <- same
      data types            all identical                           <- same

    cuFFT treats batches as a flat sequence with a single distance
    parameter; it does not see the multi-dimensional batch layout.
    Since all key components match, the key is the same.
    """
    dtype = DType.complex64
    operand1 = get_random_input_data(framework, shape1, dtype, mem_backend)
    operand2 = get_random_input_data(framework, shape2, dtype, mem_backend)

    key1 = nvmath.fft.FFT.create_key(operand1, axes=axes, execution=exec_backend.nvname)
    key2 = nvmath.fft.FFT.create_key(operand2, axes=axes, execution=exec_backend.nvname)
    assert key1 == key2, (
        f"Expected matching keys for rearranged batch dims.\n"
        f"  shape1={shape1}, shape2={shape2}, axes={axes}\n"
        f"  key1={key1}\n  key2={key2}"
    )


@pytest.mark.parametrize(
    ("shape", "transpose_axes", "fft_axes"),
    [
        # 1D FFT: transpose batch dims of a (3,2,64) source to get (2,3,64)
        # with non-contiguous strides
        ((3, 2, 64), (1, 0, 2), (2,)),
        # 2D FFT: transpose batch dims
        ((3, 2, 16, 32), (1, 0, 2, 3), (2, 3)),
    ],
)
def test_transposed_strides_produce_same_key(shape, transpose_axes, fft_axes):
    """
    Verify that a contiguous operand and a transposed view with the same
    shape but different strides produce the same FFT key.
    This is the premise for test_reset_operand_with_transposed_strides.

    For the 1D case with shape=(3,2,64), transpose_axes=(1,0,2),
    fft_axes=(2,):

                            Operand 1           Operand 2
                            ---------           ---------
    shape                   (2, 3, 64)          (2, 3, 64)          <- same
    strides                 (192, 64, 1)        (64, 128, 1)        <- different

    FFT axis (2):
      stride                1                   1                   <- same
      size                  64                  64                  <- same

    Batch axes (0, 1):
      batch_size            2 x 3 = 6           2 x 3 = 6           <- same
      sorted batch strides  (64, 192)           (64, 128)           <- different

    cuFFT plan parameters, the full key includes all of these:
      istride               1                   1                   <- same
      idistance             64 (min batch str)  64 (min batch str)  <- same
      ostride               1                   1                   <- same
      odistance             64 (min result      64 (min result      <- same
                              batch stride)       batch stride)
      fft_batch_size        6                   6                   <- same
      embedding_shape       (64,)               (64,)               <- same
      fft_in/out_shape      (64,)               (64,)               <- same
      data types            all identical                           <- same

    cuFFT treats batches as a flat sequence with a single distance
    parameter; it does not see the multi-dimensional batch layout.
    Since all key components match, the key should be the same.
    """
    operand1_shape = tuple(shape[a] for a in transpose_axes)

    dtype = np.complex64
    operand1 = np.random.rand(*operand1_shape).astype(dtype)
    operand2 = np.random.rand(*shape).astype(dtype).transpose(transpose_axes)

    assert operand1.shape == operand2.shape
    assert operand1.strides != operand2.strides

    key1 = nvmath.fft.FFT.create_key(operand1, axes=fft_axes, execution="cuda")
    key2 = nvmath.fft.FFT.create_key(operand2, axes=fft_axes, execution="cuda")
    assert key1 == key2, (
        f"Expected matching keys for same shape with different strides.\n"
        f"  shape={operand1.shape}\n"
        f"  operand1 strides={operand1.strides}, operand2 strides={operand2.strides}\n"
        f"  key1={key1}\n  key2={key2}"
    )


def _metadata_equivalence_cases(dtypes):
    """(framework, exec_backend, mem_backend, dtype) cases where the operand device
    matches the execution space, so operand- and metadata-derived keys must agree."""
    cases = []
    for framework in Framework.enabled():
        for exec_backend in supported_backends.exec:
            mem_backend = exec_backend.mem
            if mem_backend not in supported_backends.framework_mem[framework]:
                continue
            for dtype in dtypes:
                cases.append((framework, exec_backend, mem_backend, dtype))
    return cases


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "dtype"),
    _metadata_equivalence_cases([DType.complex64, DType.float32]),
)
def test_create_key_metadata_matches_operand_contiguous(seeder, framework, exec_backend, mem_backend, dtype):
    """A key built from shape/dtype matches the one built from a contiguous operand."""
    shape = (8, 16)
    axes = (0, 1)
    a = get_random_input_data(framework, shape, dtype, mem_backend)
    k_array = nvmath.fft.FFT.create_key(a, axes=axes, execution=exec_backend.nvname)
    k_meta = nvmath.fft.FFT.create_key_from_metadata(
        framework.name, shape, dtype.name, axes=axes, memory_space=mem_backend.name, execution=exec_backend.nvname
    )
    assert k_array == k_meta


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "dtype"),
    _metadata_equivalence_cases([DType.complex64]),
)
def test_create_key_metadata_matches_operand_strided(seeder, framework, exec_backend, mem_backend, dtype):
    """A key built from shape/dtype/strides matches a non-contiguous operand's key."""
    batch, n = 4, 16
    base = get_random_input_data(framework, (2 * batch, n), dtype, mem_backend)
    # Strided in the batch dimension, contiguous in the (last) transformed axis.
    a = base[::2]
    elem_strides = tuple(tensor_wrapper.wrap_operand(a).strides)
    k_array = nvmath.fft.FFT.create_key(a, axes=(1,), execution=exec_backend.nvname)
    k_meta = nvmath.fft.FFT.create_key_from_metadata(
        framework.name,
        tuple(a.shape),
        dtype.name,
        strides=elem_strides,
        axes=(1,),
        memory_space=mem_backend.name,
        execution=exec_backend.nvname,
    )
    assert k_array == k_meta


@pytest.mark.parametrize(
    ("framework", "exec_backend", "mem_backend", "dtype"),
    _metadata_equivalence_cases([DType.complex64]),
)
@pytest.mark.parametrize("options", [{"result_layout": "natural"}, {"result_layout": "optimized"}, {"blocking": True}])
def test_get_key_matches_create_key_operation_spec(seeder, framework, exec_backend, mem_backend, dtype, options):
    """get_key() matches create_key() when FFT.__init__ builds operation_spec itself (an
    operand already on the execution device), with interleaved samples so that
    result_layout applies."""
    a = get_random_input_data(framework, (8, 16), dtype, mem_backend)  # axis 0: interleaved
    with nvmath.fft.FFT(a, axes=(0,), options=options, execution=exec_backend.nvname) as f:
        f.plan()
        assert f.get_key() == nvmath.fft.FFT.create_key(a, axes=(0,), options=options, execution=exec_backend.nvname)


@pytest.mark.parametrize("shape", [(8,), (8, 16)])
def test_metadata_key_names_execution_gpu(shape):
    """With CUDA execution the key names the GPU the FFT runs on: the GPU holding the
    operand (`memory_space`), or for a host operand the GPU from the execution options."""

    def key(memory_space, **kwargs):
        package = "numpy" if memory_space == "cpu" else "cupy"
        return nvmath.fft.FFT.create_key_from_metadata(package, shape, "complex64", memory_space, **kwargs)

    on_gpu0 = key("cuda", execution="cuda")
    on_gpu1 = key(1, execution="cuda")
    assert key(0, execution="cuda") == on_gpu0
    assert on_gpu1 != on_gpu0
    # A GPU operand runs on its own GPU, so the options' device_id doesn't apply.
    for execution in (None, nvmath.fft.ExecutionCUDA(device_id=0), {"name": "cuda", "device_id": 0}):
        assert key(1, execution=execution) == on_gpu1
    # A host operand runs on the options' GPU.
    assert key("cpu", execution=nvmath.fft.ExecutionCUDA(device_id=1)) != key("cpu", execution="cuda")


@pytest.mark.parametrize(
    "framework",
    [framework for framework in Framework.enabled() if MemBackend.cuda in supported_backends.framework_mem[framework]],
)
@multi_gpu_only
def test_operand_key_names_operand_gpu(framework):
    """An operand on GPU 1 gets the same GPU 1 key from create_key,
    create_key_from_metadata, and get_key()."""
    shape = (8, 16)
    a = get_random_input_data(framework, shape, DType.complex64, MemBackend.cuda, device_id=1)
    key = nvmath.fft.FFT.create_key(a, execution="cuda")
    package = framework.name
    assert key == nvmath.fft.FFT.create_key_from_metadata(package, shape, "complex64", 1, execution="cuda")
    assert key != nvmath.fft.FFT.create_key_from_metadata(package, shape, "complex64", "cuda", execution="cuda")
    with nvmath.fft.FFT(a, execution="cuda") as f:
        f.plan()
        assert f.get_key() == key


def test_create_key_operand_scalar_rejected():
    """A 0-D (scalar) operand is rejected by create_key.

    The guard fires before any backend initialization, so no CPU/CUDA FFT library is
    required.
    """
    a = np.array(1.0, dtype=np.complex64)  # 0-D operand
    with pytest.raises(ValueError, match="FFT does not support a scalar"):
        nvmath.fft.FFT.create_key(a, execution="cuda")


def test_create_key_from_metadata_validation_errors():
    """Invalid metadata arguments raise ValueError.

    These are all rejected before any backend initialization, so no CPU/CUDA FFT
    library is required.
    """
    # Invalid memory space.
    with pytest.raises(ValueError, match="'memory_space' must be 'cpu' or 'cuda'"):
        nvmath.fft.FFT.create_key_from_metadata("cupy", (8,), "complex64", memory_space="gpu")

    # Scalar (0-D) shape is rejected, matching FFT.__init__.
    with pytest.raises(ValueError, match="FFT does not support a scalar"):
        nvmath.fft.FFT.create_key_from_metadata("cupy", (), "complex64", memory_space="cuda")

    # Unknown dtype name.
    with pytest.raises(ValueError, match="Unsupported or invalid 'dtype'"):
        nvmath.fft.FFT.create_key_from_metadata("cupy", (8,), "not_a_dtype", memory_space="cuda")

    # Strides length must match shape length.
    with pytest.raises(ValueError, match="Strides, if provided, must have the same length as shape"):
        nvmath.fft.FFT.create_key_from_metadata("cupy", (8, 4), "complex64", strides=(1,), memory_space="cuda")

    # Negative GPU device id.
    with pytest.raises(ValueError, match="'memory_space' must be 'cpu' or 'cuda', or a GPU device id"):
        nvmath.fft.FFT.create_key_from_metadata("cupy", (8,), "complex64", memory_space=-1)

    # Unknown package.
    with pytest.raises(ValueError, match="'package' must be 'numpy', 'cupy', or 'torch'"):
        nvmath.fft.FFT.create_key_from_metadata("jax", (8,), "complex64", "cuda")

    # A package in a memory space it doesn't support (a GPU device id is 'cuda').
    with pytest.raises(ValueError, match="package 'numpy' doesn't support memory_space 'cuda'"):
        nvmath.fft.FFT.create_key_from_metadata("numpy", (8,), "complex64", "cuda")
    with pytest.raises(ValueError, match="package 'numpy' doesn't support memory_space 1"):
        nvmath.fft.FFT.create_key_from_metadata("numpy", (8,), "complex64", 1)
    with pytest.raises(ValueError, match="package 'cupy' doesn't support memory_space 'cpu'"):
        nvmath.fft.FFT.create_key_from_metadata("cupy", (8,), "complex64", "cpu")


@pytest.mark.parametrize("slot", ["prolog", "epilog"])
def test_callback_key_uses_ltoir_address_and_size(slot):
    """Callbacks are keyed by the LTO-IR address and size (and user data)."""
    # dummy bytes standing for LTO-IR; keys don't compile it
    code = bytes(range(256)) * 8
    buf = np.frombuffer(code, dtype=np.uint8).copy()

    def key(callback):
        return nvmath.fft.FFT.create_key_from_metadata("cupy", (8,), "complex64", "cuda", execution="cuda", **{slot: callback})

    # Pointer: the same address and size give the same key, another size doesn't.
    from_pointer = key({"ltoir": buf.ctypes.data, "size": buf.nbytes})
    assert key({"ltoir": buf.ctypes.data, "size": buf.nbytes}) == from_pointer
    assert key({"ltoir": buf.ctypes.data, "size": buf.nbytes - 1}) != from_pointer

    # Bytes: the same object gives the same key, and the key holds a reference to it, so
    # its address can't be reused for other code while the key exists.
    refs = sys.getrefcount(code)
    from_bytes = key({"ltoir": code})
    assert sys.getrefcount(code) == refs + 1
    assert key({"ltoir": code}) == from_bytes
