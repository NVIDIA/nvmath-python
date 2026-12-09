# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

__all__ = [
    "curandStatesTest",
    "curandStatesXORWOW",
    "curandStatesMRG32k3a",
    "curandStatesSobol32",
    "curandStatesScrambledSobol32",
    "curandStatesSobol64",
    "curandStatesScrambledSobol64",
    "curandStatesPhilox4_32_10",
]

import numpy as np
from cuda.core import Device

xorwow_dtype = np.dtype(
    [
        ("d", np.uint32),
        ("v", np.uint32, (5,)),
        ("boxmuller_flag", np.int32),
        ("boxmuller_flag_double", np.int32),
        ("boxmuller_extra", np.float32),
        ("boxmuller_extra_double", np.float64),
    ],
    align=True,
)
test_dtype = np.dtype([("v", np.uint32)], align=True)
mrg32k3a_dtype = np.dtype(
    [
        ("s1", np.uint32, (3,)),
        ("s2", np.uint32, (3,)),
        ("boxmuller_flag", np.int32),
        ("boxmuller_flag_double", np.int32),
        ("boxmuller_extra", np.float32),
        ("boxmuller_extra_double", np.float64),
    ],
    align=True,
)
sobol32_dtype = np.dtype(
    [("i", np.uint32), ("x", np.uint32), ("c", np.uint32), ("direction_vectors", np.int32, (32,))], align=True
)
scrambled_sobol32_dtype = np.dtype(
    [("i", np.uint32), ("x", np.uint32), ("c", np.uint32), ("direction_vectors", np.int32, (32,))], align=True
)
sobol64_dtype = np.dtype(
    [("i", np.uint64), ("x", np.uint64), ("c", np.uint64), ("direction_vectors", np.int64, (64,))], align=True
)
scrambled_sobol64_dtype = np.dtype(
    [("i", np.uint64), ("x", np.uint64), ("c", np.uint64), ("direction_vectors", np.int64, (64,))], align=True
)
philox4_32_10_dtype = np.dtype(
    [
        ("ctr", np.uint32, (4,)),
        ("output", np.uint32, (4,)),
        ("key", np.uint32, (2,)),
        ("STATE", np.uint32),
        ("boxmuller_flag", np.int32),
        ("boxmuller_flag_double", np.int32),
        ("boxmuller_extra", np.float32),
        ("boxmuller_extra_double", np.float64),
    ],
    align=True,
)

NP_DTYPES = {
    "curandStateXORWOW": xorwow_dtype,
    "curandStateTest": test_dtype,
    "curandStateMRG32k3a": mrg32k3a_dtype,
    "curandStateSobol32": sobol32_dtype,
    "curandStateScrambledSobol32": scrambled_sobol32_dtype,
    "curandStateSobol64": sobol64_dtype,
    "curandStateScrambledSobol64": scrambled_sobol64_dtype,
    "curandStatePhilox4_32_10": philox4_32_10_dtype,
}


def _device_buffer(nbytes):
    device = Device()
    device.set_current()
    stream = device.default_stream

    buffer = device.allocate(nbytes, stream=stream)
    stream.sync()

    return buffer


def make_curand_states(curand_state_name: str):
    """Create a boxed curand states object to represent an array of curand state."""

    curand_states_name = curand_state_name.replace("State", "States")

    # cuRAND state type as a NumPy dtype - this mirrors the state defined in
    # curand_kernel.h. Can be used to inspect the state through the device buffer
    # held by CurandStates.

    curandStateDtype = NP_DTYPES[curand_state_name]

    # Hold an array of cuRAND states - somewhat analogous to a curandState* in
    # C/C++.

    class CurandStates:
        state_name = curand_state_name
        dtype = curandStateDtype

        def __init__(self, n):
            self._buffer = _device_buffer(n * curandStateDtype.itemsize)

        @property
        def data(self):
            """The device pointer to the states, as an integer."""
            return int(self._buffer.handle)

    CurandStates.__name__ = curand_states_name
    CurandStates.__qualname__ = curand_states_name

    return CurandStates


curandStatesTest = make_curand_states("curandStateTest")
curandStatesXORWOW = make_curand_states("curandStateXORWOW")
curandStatesMRG32k3a = make_curand_states("curandStateMRG32k3a")
curandStatesSobol32 = make_curand_states("curandStateSobol32")
curandStatesScrambledSobol32 = make_curand_states("curandStateScrambledSobol32")
curandStatesSobol64 = make_curand_states("curandStateSobol64")
curandStatesScrambledSobol64 = make_curand_states("curandStateScrambledSobol64")
curandStatesPhilox4_32_10 = make_curand_states("curandStatePhilox4_32_10")
# Require additional type parsing of mtgp32_params_fast and mtgp32_kernel_params
# curandStatesMtgp32 = make_curand_states("curandStateMtgp32")
