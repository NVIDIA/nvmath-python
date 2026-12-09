# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from nvmath.sparse.ust import _kernel


@pytest.mark.parametrize(
    ("user_code", "expected_src", "expected_obj"),
    [
        ("return value;", ["return value;"], []),
        (b"lto-ir", [], [b"lto-ir"]),
    ],
)
def test_user_code_is_routed_to_the_matching_compile_input(user_code, expected_src, expected_obj):
    src_code_list = []
    obj_code_list = []

    result = _kernel._set_user_or_default_code(
        user_code=user_code,
        default_code="default operation",
        default_prolog="using CTP = float;",
        src_code_list=src_code_list,
        obj_code_list=obj_code_list,
    )

    assert result == (expected_src, expected_obj)


def test_user_code_rejects_unsupported_types():
    with pytest.raises(AssertionError, match="Internal error"):
        _kernel._set_user_or_default_code(
            user_code=object(),
            default_code="default operation",
            default_prolog="using CTP = float;",
            src_code_list=[],
            obj_code_list=[],
        )


def _tensor_stub(format_name, dtype="float8_e4m3fn"):
    return SimpleNamespace(
        tensor_format=SimpleNamespace(name=format_name),
        dtype=dtype,
        index_type="int32",
        _binary_metadata=None,
    )


def test_fp8_kernel_generation_uses_default_prologs_and_debug_output(monkeypatch, capsys):
    compile_calls = []
    kernel_object = object()

    def compile_stub(**kwargs):
        compile_calls.append(kwargs)
        return kernel_object

    monkeypatch.setattr(_kernel, "compile_cpp_and_link", compile_stub)
    monkeypatch.setattr(
        _kernel,
        "pathfinder",
        SimpleNamespace(find_nvidia_header_directory=lambda name: f"/{name}"),
    )

    generated = _kernel.KernelGen(debug=True).generate_matmul(
        _tensor_stub("DIAI"),
        _tensor_stub("DenseVector"),
        _tensor_stub("DenseVector"),
        compute_type="float32",
        arch="sm_90",
    )

    assert generated == (kernel_object, ([(_kernel.Index.FREE, 0)], True))
    assert len(compile_calls) == 1
    compile_call = compile_calls[0]
    assert compile_call["function_name"] == "matmul_kernel"
    assert compile_call["src_code"][0].startswith("#include <cuda_fp8.h>")
    assert "using CTP = float;" in compile_call["src_code"][0]
    assert compile_call["compiler_options"]["arch"] == "sm_90"
    assert compile_call["compiler_options"]["include_path"] == ["/cccl", "/cudart"]

    output = capsys.readouterr().out
    assert "==> Compiling matmul" in output
    assert "<== Compiled matmul in" in output
