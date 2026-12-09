# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib
import math
from collections.abc import Sequence
from typing import Union

import numpy as np
from cuda.core import Stream

try:
    import cupy

    CP_NDARRAY = cupy.ndarray
except ImportError:
    cupy = CP_NDARRAY = None

try:
    import torch
except ImportError:
    torch = None


from nvmath.internal import tensor_wrapper
from nvmath.tensor import ComputeDesc, Operator
from nvmath_tests.helpers import use_stream

from .axes_utils import TORCH_TENSOR


def get_contraction_ref(
    eq: str,
    a: np.ndarray | CP_NDARRAY | TORCH_TENSOR,
    b: np.ndarray | CP_NDARRAY | TORCH_TENSOR,
    *,
    c: np.ndarray | CP_NDARRAY | TORCH_TENSOR | None = None,
    d: np.ndarray | CP_NDARRAY | TORCH_TENSOR | None = None,
    alpha: float = 1.0,
    beta: float | None = None,
    qualifiers: Sequence[Operator] = [],
    stream: Union[Stream, "cupy.cuda.Stream", "torch.cuda.Stream"] | None = None,
):
    num_inputs = eq.count(",") + 1
    if len(qualifiers) == 0:
        qualifiers = [Operator.OP_IDENTITY] * (num_inputs + 1)
    else:
        assert len(qualifiers) == num_inputs + 1, f"The qualifiers must be a sequence of length {num_inputs + 1}"
    if num_inputs == 2:
        iterator = zip([a, b], qualifiers[:num_inputs], strict=False)
        if c is None and beta is not None:
            raise ValueError("beta can only be set if c is specified in a binary contraction")
        elif c is not None and beta is None:
            raise ValueError("beta must be set when c is specified in a binary contraction")
    else:
        iterator = zip([a, b, c], qualifiers[:num_inputs], strict=False)
        if d is None and beta is not None:
            raise ValueError("beta can only be set if d is specified in a ternary contraction")
        elif d is not None and beta is None:
            raise ValueError("beta must be set when d is specified in a ternary contraction")
    operands = []
    for op, qualifier in iterator:
        if qualifier not in {Operator.OP_IDENTITY, Operator.OP_CONJ}:
            raise ValueError(f"Invalid operator: {qualifier}")
        if op is not None:
            if qualifier == Operator.OP_CONJ:
                op = op.conj()
            operands.append(op)

    offset = None
    match num_inputs:
        case 2:
            offset = c
            assert d is None, "d cannot be set for binary contractions"
        case 3:
            assert c is not None, "c must be set for ternary contractions"
            offset = d
        case _:
            raise ValueError(f"Invalid number of inputs: {num_inputs}")

    # make sure operands are compatible (package, device_id)
    wrapped_operands = tensor_wrapper.wrap_operands(operands)
    package = wrapped_operands[0].name
    module = importlib.import_module(package)

    with use_stream(stream):
        output = module.einsum(eq, *operands) * alpha
        if offset is not None:
            output = output + offset * beta
    return output


dtype_names = [
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
]
# NumPy has no bfloat16 dtype, so np.finfo() can't be used; use
# bfloat16's machine epsilon (2**-7) directly instead.
machine_epsilon_values = [2.0**-7 if dtype == "bfloat16" else np.finfo(dtype).eps for dtype in dtype_names]

# The tolerances are computed in the narrow data type of ``machine_epsilon_values`` and
# then widened to Python floats: the values stay exactly as measured, while consumers and
# any further scaling (see get_contraction_norm_tolerance) do their arithmetic in double
# precision instead of, say, float16.
rtol_mapper = dict(zip(dtype_names, [float(np.sqrt(m_eps)) for m_eps in machine_epsilon_values], strict=False))

atol_mapper = dict(zip(dtype_names, [float(10 * m_eps) for m_eps in machine_epsilon_values], strict=False))


def get_contraction_tolerance(dtype_name, compute_type):
    if compute_type == ComputeDesc.COMPUTE_32F() and dtype_name in {"float64", "complex128"}:
        return {"atol": atol_mapper["float32"], "rtol": rtol_mapper["float32"]}
    elif compute_type in {ComputeDesc.COMPUTE_16F(), ComputeDesc.COMPUTE_16BF(), ComputeDesc.COMPUTE_4X16F()}:
        return {"atol": atol_mapper["float16"], "rtol": rtol_mapper["float16"]}
    else:
        tolerance = {"atol": atol_mapper[dtype_name], "rtol": rtol_mapper[dtype_name]}
        if compute_type in {ComputeDesc.COMPUTE_TF32(), ComputeDesc.COMPUTE_3XTF32()}:
            tolerance["rtol"] *= 100
            tolerance["atol"] *= 100
        return tolerance


def assert_all_close(a, b, rtol, atol):
    if isinstance(a, np.ndarray):
        return np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    elif CP_NDARRAY is not None and isinstance(a, CP_NDARRAY):
        assert a.device.id == b.device.id
        return cupy.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    elif TORCH_TENSOR is not None and isinstance(a, TORCH_TENSOR):
        return torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
    else:
        raise ValueError(f"Unknown array type {a}")


# Normwise (vector 2-norm) relative tolerances, calibrated for the default compute type
# of each data type.
#
# For the 32- and 64-bit types these are far tighter than the elementwise rtol_mapper
# values, because the rounding error of a contraction largely cancels inside a norm. For
# float16 and bfloat16 they instead sit at the elementwise rounding level.
# The absolute floor of atol_mapper covers the cases where that cancellation does not
# hold: long reductions, whose error grows with the reduction length, and results whose
# norm is small or exactly zero. It is widened by sqrt(num_elements) only where that floor
# stays small next to rtol * ||b||_2, see NORM_ATOL_UNSCALED_DTYPES.
norm_rtol_mapper = {
    "float16": 1e-2,
    "bfloat16": 1e-1,
    "float32": 1e-5,
    "float64": 1e-13,
    "complex64": 1e-5,
    "complex128": 1e-13,
}
assert set(norm_rtol_mapper) == set(dtype_names), (
    f"norm_rtol_mapper and dtype_names disagree: {sorted(set(norm_rtol_mapper) ^ set(dtype_names))}"
)

# Data types whose normwise atol keeps the elementwise floor, without the sqrt(num_elements)
# widening. atol_mapper is 10 * machine epsilon, i.e. already 1% of a unit-scale value for
# float16 and 8% for bfloat16, and both atol and ||b||_2 grow as sqrt(num_elements) for
# typical data: widening it would give the absolute floor most of the tolerance budget.
NORM_ATOL_UNSCALED_DTYPES = {"float16", "bfloat16"}


def get_contraction_norm_tolerance(dtype_name, num_elements):
    """
    Tolerance for assert_norm_close(), i.e. for ||a - b||_2 <= rtol * ||b||_2 + atol.

    ``rtol`` is independent of the problem size (see norm_rtol_mapper). ``atol`` is the
    elementwise absolute floor widened by sqrt(num_elements), which keeps a contraction
    whose reference norm is small or exactly zero meaningfully checked; float16 and
    bfloat16 keep the floor un-widened (see NORM_ATOL_UNSCALED_DTYPES).
    """
    atol_scale = 1.0 if dtype_name in NORM_ATOL_UNSCALED_DTYPES else math.sqrt(num_elements)
    return {
        "rtol": norm_rtol_mapper[dtype_name],
        "atol": atol_mapper[dtype_name] * atol_scale,
    }


def _widen_flat(module, a):
    """
    ``a`` flattened and cast to module.float64 (complex128 when complex), on its device.

    A complex array keeps a complex dtype, because numpy, cupy and torch all cast a
    complex array to a real one by dropping the imaginary part. Narrow arrays widen
    along with it, so that the difference of two of them cannot overflow. The caller
    provides the device context, and the module owning ``a`` (see assert_norm_close).
    """
    flat = a.reshape(-1)
    is_complex = flat.dtype.is_complex if module is torch else flat.dtype.kind == "c"
    wide_dtype = module.complex128 if is_complex else module.float64
    return flat.to(wide_dtype) if module is torch else flat.astype(wide_dtype)


def _l2_norm(module, flat):
    """Vector 2-norm of a widened, flattened array; device arrays reduce on their own."""
    if module is torch:
        # Not a cast to a real dtype, which would drop the imaginary part of a complex
        # array: vector_norm sums the squared magnitude of both parts.
        return float(torch.linalg.vector_norm(flat))
    return float(module.linalg.norm(flat))


def assert_norm_close(a, b, rtol, atol):
    """
    Assert ||a - b||_2 <= rtol * ||b||_2 + atol over all elements of both arrays.

    ``b`` is the reference, and the caller passes the tolerance measured for its data
    type (see get_contraction_norm_tolerance). Both arrays must be of the same package,
    shape and data type, and every element of both must be finite: a NaN or an inf makes
    the norm meaningless, so the assertion fails even when both sides carry the same
    non-finite value.
    """
    assert type(a) is type(b), f"comparing {type(a)} with {type(b)}"
    assert a.shape == b.shape, f"{a.shape} != {b.shape}"
    assert a.dtype == b.dtype, f"comparing {a.dtype} with {b.dtype}"

    is_cupy = CP_NDARRAY is not None and isinstance(a, CP_NDARRAY)
    is_torch = TORCH_TENSOR is not None and isinstance(a, TORCH_TENSOR)
    assert is_cupy or is_torch or isinstance(a, np.ndarray), f"Unknown array type {a}"
    module = torch if is_torch else (cupy if is_cupy else np)

    if is_cupy:
        assert a.device.id == b.device.id
    elif is_torch:
        assert a.device == b.device, f"{a.device} != {b.device}"

    with a.device if is_cupy else contextlib.nullcontext():
        actual, ref = _widen_flat(module, a), _widen_flat(module, b)
        # Checked before the norms, so that a non-finite element is reported as itself and
        # not as a non-finite norm. Widening preserves NaN and inf, and ``where`` keeps the
        # offending mask in a real data type, which argmax refuses on a boolean one.
        finite = module.isfinite(actual) & module.isfinite(ref)
        if not bool(finite.all()):
            index = int(module.argmax(module.where(finite, 0.0, 1.0)))
            raise AssertionError(
                f"Non-finite element in comparison at flat index {index}: {actual[index].item()} "
                f"(actual) vs {ref[index].item()} (reference) (rtol={rtol}, atol={atol}). Every "
                "element must be finite for a norm to mean anything, so a non-finite value fails "
                "even when it is the same on both sides."
            )
        diff_norm, ref_norm = _l2_norm(module, actual - ref), _l2_norm(module, ref)
        if not (math.isfinite(diff_norm) and math.isfinite(ref_norm)):
            raise AssertionError(
                f"Non-finite norm over finite data: ||a - b||_2 = {diff_norm}, ||b||_2 = {ref_norm} "
                f"(rtol={rtol}, atol={atol}). Either the difference or the sum of squares overflowed, "
                "so this comparison cannot be made in double precision: scale the operands down and "
                "compare again."
            )

        allowed = rtol * ref_norm + atol
        if diff_norm <= allowed:
            return
        # A normwise failure says how much the tensors differ, but not where, so name the
        # worst element to start the investigation at.
        index = int(module.argmax(module.abs(actual - ref)))
        a_value, b_value = actual[index].item(), ref[index].item()
    raise AssertionError(
        f"Tensors are not norm-close: ||a - b||_2 = {diff_norm} > rtol * ||b||_2 + atol = {allowed} "
        f"(rtol={rtol}, atol={atol}, ||b||_2 = {ref_norm}). Largest elementwise difference at flat "
        f"index {index}: {a_value} (actual) vs {b_value} (reference), |diff| = {abs(a_value - b_value)}."
    )
