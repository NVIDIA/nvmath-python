# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")

from nvmath.sparse.ust import NamedFormats  # noqa: E402
from nvmath.sparse.ust.interfaces.torch_interface import TorchUST, _matmul, prune_model, reformat_model  # noqa: E402
from nvmath_tests.helpers import requires_cusparselt  # noqa: E402
from nvmath_tests.linalg.utils import assert_tensors_equal  # noqa: E402


def test_like():
    a = (1.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    a_u = TorchUST.from_torch(a)

    z = torch.zeros_like(a_u)
    o = torch.ones_like(a_u)
    e = torch.empty_like(a_u)

    assert torch.equal(torch.zeros(8, 8).cuda(), z)
    assert torch.equal(torch.ones(8, 8).cuda(), o)
    assert e.shape == (8, 8)


def test_dot():
    x = (1.0 + torch.arange(32)).cuda()
    y = (2.0 + torch.arange(32)).cuda()
    z = torch.dot(x, y)

    xu = TorchUST.from_torch(x)
    z1 = torch.dot(xu, y)
    assert torch.equal(z, z1)
    z2 = torch.dot(xu.t(), y)
    assert torch.equal(z, z2)

    yu = TorchUST.from_torch(y)
    z3 = torch.dot(x, yu)
    assert torch.equal(z, z3)
    z4 = torch.dot(x, yu.t())
    assert torch.equal(z, z4)


def test_mv():
    A = (1.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    x = (2.0 + torch.arange(8)).cuda()
    zd = torch.mv(A, x)
    zt = torch.mv(A.t(), x)
    assert zd.ndim == 1
    assert zt.ndim == 1

    A_U = TorchUST.from_torch(A)
    z1 = torch.mv(A_U, x)
    assert z1.ndim == 1
    assert torch.equal(zd, z1)
    z2 = torch.mv(A_U.t(), x)
    assert z2.ndim == 1
    assert torch.equal(zt, z2)

    xu = TorchUST.from_torch(x)
    z3 = torch.mv(A, xu)
    assert z3.ndim == 1
    assert torch.equal(zd, z3)
    z4 = torch.mv(A, xu.t())
    assert z4.ndim == 1
    assert torch.equal(zd, z4)


@pytest.mark.parametrize("alpha,beta", [(1, 1), (3, 2), (0.5, -0.25), (0, 2), (3, 0)])
def test_addmv(alpha, beta):
    A = (1.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    x = (2.0 + torch.arange(8)).cuda()
    y = (3.0 + torch.arange(8)).cuda()
    if beta == 0:
        y.fill_(float("nan"))
    z = torch.addmv(y, A, x, alpha=alpha, beta=beta)

    A_U = TorchUST.from_torch(A)
    z1 = torch.addmv(y, A_U, x, alpha=alpha, beta=beta)
    assert torch.equal(z, z1)


def test_mm():
    A = (1.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    B = (2.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    Z1 = torch.mm(A, B)
    Z2 = torch.mm(A.t(), B)
    Z3 = torch.mm(A, B.t())
    assert Z1.ndim == 2
    assert Z2.ndim == 2
    assert Z3.ndim == 2

    A_U = TorchUST.from_torch(A)
    C1 = torch.mm(A_U, B)
    assert C1.ndim == 2
    assert torch.equal(Z1, C1)
    C2 = torch.mm(A_U.t(), B)
    assert C2.ndim == 2
    assert torch.equal(Z2, C2)
    C3 = torch.mm(A_U.t().T, B)
    assert C3.ndim == 2
    assert torch.equal(Z1, C3)

    B_U = TorchUST.from_torch(B)
    D1 = torch.mm(A, B_U)
    assert D1.ndim == 2
    assert torch.equal(Z1, D1)
    D2 = torch.mm(A, B_U.t())
    assert D2.ndim == 2
    assert torch.equal(Z3, D2)
    D3 = torch.mm(A, B_U.T.T.T)
    assert D3.ndim == 2
    assert torch.equal(Z3, D3)


@pytest.mark.parametrize("alpha,beta", [(1, 1), (3, 2), (0.5, -0.25), (0, 2), (3, 0)])
def test_addmm(alpha, beta):
    A = (1.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    B = (2.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    C = (3.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    if beta == 0:
        C.fill_(float("nan"))
    Z = torch.addmm(C, A, B, alpha=alpha, beta=beta)

    A_U = TorchUST.from_torch(A)
    E = torch.addmm(C, A_U, B, alpha=alpha, beta=beta)
    assert torch.equal(E, Z)


def test_matmul():
    A = (1.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    B = (2.0 + torch.arange(8 * 8)).reshape(8, 8).cuda()
    Z = torch.matmul(A, B)

    A_U = TorchUST.from_torch(A)
    E = torch.matmul(A_U, B)
    assert torch.equal(E, Z)


def test_linear():
    torch.manual_seed(0)
    linear = torch.nn.Linear(20, 30).cuda()
    A1 = (1.0 + torch.arange(20)).cuda()
    A2 = (2.0 + torch.arange(128 * 20)).reshape(128, 20).cuda()
    A3 = (3.0 + torch.arange(4 * 128 * 20)).reshape(4, 128, 20).cuda()

    with torch.no_grad():
        O1 = linear(A1)
        O2 = linear(A2)
        O3 = linear(A3)

    assert O1.ndim == 1
    assert O2.ndim == 2
    assert O3.ndim == 3

    def func1(weight):
        return TorchUST.from_torch(weight)

    def func2(weight):
        return TorchUST.from_torch(weight.to_sparse())

    def func3(weight):
        return TorchUST.from_torch(weight.to_sparse_csr())

    def func4(weight):
        return TorchUST.from_torch(weight.to_sparse_csc())

    def func5(weight):
        return TorchUST.from_torch(weight.to_sparse_bsr(blocksize=(2, 2)))

    def func6(weight):
        return TorchUST.from_torch(weight.to_sparse_bsc(blocksize=(2, 2)))

    save_weight = linear.weight
    for f in [func1, func2, func3, func4, func5, func6]:
        linear.weight = save_weight

        reformat_model(linear, func=f)

        with torch.no_grad():
            X1 = linear(A1)
            X2 = linear(A2)
            X3 = linear(A3)

        assert X1.ndim == 1
        assert X2.ndim == 2
        assert X3.ndim == 3

        assert torch.allclose(O1, X1, atol=1e-04)
        assert torch.allclose(O2, X2, atol=1e-03)
        assert torch.allclose(O3, X3, atol=1e-03)

        # Outside inference mode aten.linear is decomposed into t + mm before reaching
        # TorchUST; in inference mode it is dispatched to TorchUST's linear directly.
        with torch.inference_mode():
            Y1 = linear(A1)
            Y2 = linear(A2)
            Y3 = linear(A3)

        assert torch.allclose(O1, Y1, atol=1e-04)
        assert torch.allclose(O2, Y2, atol=1e-03)
        assert torch.allclose(O3, Y3, atol=1e-03)


def test_linear_chain():
    # Consecutive layers of the same shape use the same cached matmul. The result
    # of one layer is the input of the next, so it must not alias the buffer that
    # is cached with the plan, which the next matmul zeroes and reuses.
    weights = [torch.nn.functional.normalize(torch.randn(16, 16, device="cuda"), dim=1) for _ in range(3)]
    x = y = torch.randn(4, 16, device="cuda")
    for w in weights:
        x = torch.nn.functional.linear(x, w)
        y = torch.nn.functional.linear(y, TorchUST.from_torch(w.to_sparse_csr()))
    assert torch.allclose(x, y, rtol=1e-4, atol=1e-5)


def test_bmm():
    A = (1.0 + torch.arange(4 * 3 * 7)).reshape(4, 3, 7).cuda()
    B = (2.0 + torch.arange(4 * 7 * 5)).reshape(4, 7, 5).cuda()
    C = torch.bmm(A, B)

    A_U = TorchUST.from_torch(A)
    D = torch.bmm(A_U, B)
    assert torch.equal(C, D)


def test_addbmm():
    A = (1.0 + torch.arange(4 * 3 * 7)).reshape(4, 3, 7).cuda()
    B = (2.0 + torch.arange(4 * 7 * 5)).reshape(4, 7, 5).cuda()
    X = (3.0 + torch.arange(3 * 5)).reshape(3, 5).cuda()
    C = torch.addbmm(X, A, B)

    # NOTE: addbmm yields 2-D output (sums the batches);
    #       there is currently no TorchUST support for that.
    assert C.ndim == 2


@pytest.mark.parametrize("alpha,beta", [(1, 1), (3, 2), (0.5, -0.25), (0, 2), (3, 0)])
def test_baddbmm(alpha, beta):
    A = (1.0 + torch.arange(4 * 3 * 7)).reshape(4, 3, 7).cuda()
    B = (2.0 + torch.arange(4 * 7 * 5)).reshape(4, 7, 5).cuda()
    X = (3.0 + torch.arange(4 * 3 * 5)).reshape(4, 3, 5).cuda()
    if beta == 0:
        X.fill_(float("nan"))
    C = torch.baddbmm(X, A, B, alpha=alpha, beta=beta)

    # NOTE: baddbmm yields 3-D output (independent batches).
    assert C.ndim == 3
    A_U = TorchUST.from_torch(A)
    D = torch.baddbmm(X, A_U, B, alpha=alpha, beta=beta)
    assert torch.equal(C, D)


def test_mul_inplace():
    A1 = (1.0 + torch.arange(4 * 3 * 7)).reshape(4, 3, 7).cuda()
    A1.mul_(2)
    A2 = (1.0 + torch.arange(4 * 3 * 7)).reshape(4, 3, 7).cuda()
    A_U = TorchUST.from_torch(A2)
    A_U.mul_(2)
    assert A1.ndim == 3
    assert A2.ndim == 3
    assert torch.equal(A1, A2)


@pytest.mark.parametrize("target", [torch.float32, "cuda"])
@pytest.mark.parametrize("transposed", [False, True])
def test_to_copy_is_independent(target, transposed):
    original = (1.0 + torch.arange(3 * 4)).reshape(3, 4).cuda()
    A_U = TorchUST.from_torch(original)
    if transposed:
        A_U = A_U.t()

    assert A_U.to(target) is A_U
    copied = A_U.to(target, copy=True)
    assert copied is not A_U
    assert copied.shape == A_U.shape
    assert copied.transposed == A_U.transposed
    torch.testing.assert_close(copied.ust.to_package(), original)

    copied.mul_(2)
    torch.testing.assert_close(copied.ust.to_package(), original * 2)
    torch.testing.assert_close(A_U.ust.to_package(), original)


@pytest.mark.parametrize("target", [torch.float64, "cpu"])
def test_to_rejects_unsupported_conversion(target):
    A_U = TorchUST.from_torch(torch.ones(3, 4).cuda())
    with pytest.raises(NotImplementedError, match="dtype and device conversion"):
        A_U.to(target)


def test_to_copy_after_stream_switch():
    """Copy observes prior updates queued on the caller's current CUDA stream."""
    source = torch.ones((3, 4), device="cuda")
    A_U = TorchUST.from_torch(source)
    A_U.mul_(1)
    A_U.to(torch.float32, copy=True).ust.to_package().clone()
    torch.cuda.synchronize(source.device)
    stream = torch.cuda.Stream(device=source.device)
    stream.wait_stream(torch.cuda.current_stream(source.device))

    with torch.cuda.stream(stream):
        # Keep the update pending while a copy on the old stream could race it.
        torch.cuda._sleep(100_000_000)
        A_U.mul_(2)
        copied = A_U.to(torch.float32, copy=True)
        result = copied.ust.to_package().clone()

    torch.cuda.synchronize(source.device)
    torch.testing.assert_close(result, torch.full_like(source, 2))


def test_matmul_different_nnz():
    matrices = (
        [[1.0, 0.0], [0.0, 0.0]],
        [[1.0, 0.0], [2.0, 0.0]],
        [[1.0, 0.0], [2.0, 3.0]],
        [[0.0, 4.0], [0.0, 0.0]],
    )
    B = torch.ones((2, 2), device="cuda")

    for matrix in matrices:
        A = torch.tensor(matrix, device="cuda")
        A_U = TorchUST.from_torch(A.to_sparse().coalesce())
        C = A_U @ B
        assert_tensors_equal(C, A @ B)


def test_matmul_different_dtype_b():
    A_U = TorchUST.from_torch(torch.tensor([[1.0, 0.0], [2.0, 3.0]], device="cuda").to_sparse().coalesce())
    B = torch.ones((2, 2), device="cuda")
    A_U @ B  # caches a float32 matmul

    # The same shapes with another dtype for B must not reuse the cached matmul.
    with pytest.raises(NotImplementedError, match="dtype"):
        A_U @ B.half()


@requires_cusparselt
def test_gemm24_torch_injection():
    A = torch.randn(128, 128, dtype=torch.float16, device="cuda")
    B = torch.randn(128, 64, dtype=torch.float16, device="cuda")
    A_t = TorchUST.from_torch(A, tensor_format=NamedFormats.Structured(2, 4), binary=True)
    E = torch.mm(A, B)  # A was pruned in place
    C = torch.mm(A_t, B)
    assert_tensors_equal(C, E)


@requires_cusparselt
def test_gemv24_torch_injection():
    A = torch.randn(128, 128, dtype=torch.float16, device="cuda")
    x = torch.randn(128, dtype=torch.float16, device="cuda")  # vector needs padding
    A_t = TorchUST.from_torch(A, tensor_format=NamedFormats.Structured(2, 4), binary=True)
    E = torch.mv(A, x)  # A was pruned in place
    y = torch.mv(A_t, x)
    assert_tensors_equal(y, E)


@requires_cusparselt
def test_gemm24_batched_dense_rejected():
    A = torch.randn(64, 64, dtype=torch.float16, device="cuda")
    A_t = TorchUST.from_torch(A, tensor_format=NamedFormats.Structured(2, 4), binary=True)
    B = torch.randn(3, 64, 16, dtype=torch.float16, device="cuda")
    with pytest.raises(NotImplementedError, match="Batched dense"):
        _matmul(A_t, B, (3, 64, 16))


def test_reformat_model_func_none_keeps_weight():
    model = torch.nn.Linear(4, 2, bias=False, device="cuda")
    w = model.weight
    reformat_model(model, func=lambda w: None)
    assert model.weight is w


@pytest.mark.parametrize("requires_grad", [False, True])
@pytest.mark.parametrize("use_func", [False, True])
def test_reformat_model_preserves_requires_grad(requires_grad, use_func):
    model = torch.nn.Linear(4, 2, bias=False, device="cuda")
    model.weight.requires_grad_(requires_grad)
    func = (lambda w: TorchUST.from_torch(w)) if use_func else None
    reformat_model(model, func=func)
    assert isinstance(model.weight.data, TorchUST)
    assert model.weight.requires_grad == requires_grad


def test_reformat_model_warns_on_shared_weight():
    a = torch.nn.Linear(4, 4, bias=False, device="cuda")
    b = torch.nn.Linear(4, 4, bias=False, device="cuda")
    b.weight = a.weight
    model = torch.nn.Sequential(a, b)
    with pytest.warns(UserWarning, match="shared"):
        reformat_model(model)


def test_reformat_model_no_warning_for_shared_weight_not_replaced():
    import warnings

    a = torch.nn.Linear(4, 4, bias=False, device="cuda")
    b = torch.nn.Linear(4, 4, bias=False, device="cuda")
    b.weight = a.weight
    model = torch.nn.Sequential(a, b)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reformat_model(model, func=lambda w: None)
    assert a.weight is b.weight


def test_reformat_model_no_warning_for_unshared_weights_replaced():
    import warnings

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=False, device="cuda"), torch.nn.Linear(4, 4, bias=False, device="cuda")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reformat_model(model)
    assert all(isinstance(m.weight.data, TorchUST) for m in model)


def test_str_shows_ust():
    A_U = TorchUST.from_torch((1.0 + torch.arange(3 * 4)).reshape(3, 4).cuda())
    assert str(A_U) == str(A_U.ust)


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        pytest.param(lambda u: u.view(-1), "view: Unexpected operand", id="view"),
        pytest.param(lambda u: u.permute(0, 1), "transpose: Unexpected operand", id="permute"),
        pytest.param(lambda u: u.mul_(torch.ones(3, 4).cuda()), "mul: Unexpected operands", id="mul-tensor"),
        pytest.param(lambda u: u + 1, "only supports a specific set of operations", id="unsupported-op"),
        pytest.param(
            lambda u: u.addcdiv_(torch.ones(3, 4).cuda(), torch.ones(3, 4).cuda(), value=0.5),
            "no inplace addcdiv",
            id="addcdiv",
        ),
    ],
)
def test_unsupported_operations(operation, message):
    A_U = TorchUST.from_torch((1.0 + torch.arange(3 * 4)).reshape(3, 4).cuda())
    with pytest.raises(NotImplementedError, match=message):
        operation(A_U)


def test_transpose_rejects_3d():
    A_U = TorchUST.from_torch(torch.ones(2, 3, 4).cuda())
    with pytest.raises(NotImplementedError, match="transpose: Unexpected operand"):
        A_U.t()


def test_addcdiv_inplace_default_value():
    A_U = TorchUST.from_torch((1.0 + torch.arange(3 * 4)).reshape(3, 4).cuda())
    with pytest.raises(NotImplementedError, match="no inplace addcdiv"):
        A_U.addcdiv_(torch.ones(3, 4).cuda(), torch.ones(3, 4).cuda())


def test_addcdiv_inplace_zero_value_preserves_input():
    x = (1.0 + torch.arange(3 * 4)).reshape(3, 4).cuda()
    A_U = TorchUST.from_torch(x.clone())
    out = A_U.addcdiv_(torch.ones(3, 4).cuda(), torch.ones(3, 4).cuda(), value=0)
    assert out is A_U
    for i, j in [(0, 0), (1, 2), (2, 3)]:
        assert A_U.ust.get_value((i, j)) == x[i, j].item()


def test_custom_dispatch_table():
    class CustomUST(TorchUST):
        SPARSE_DISPATCH = None

    calls = []

    def custom_add(func, types, args, kwargs):
        calls.append(func._overloadpacket)
        return args[0]

    CustomUST._load_dispatch_table({torch.ops.aten.add: custom_add})
    TorchUST._load_dispatch_table()
    assert CustomUST.SPARSE_DISPATCH is not TorchUST.SPARSE_DISPATCH
    assert torch.ops.aten.add not in TorchUST.SPARSE_DISPATCH

    A_U = CustomUST.from_torch((1.0 + torch.arange(3 * 4)).reshape(3, 4).cuda())
    assert torch.add(A_U, 1) is A_U
    assert calls == [torch.ops.aten.add]


def _two_layer_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 6), torch.nn.ReLU(), torch.nn.Linear(6, 4)).cuda()


def _linear_layers(model):
    return [module for module in model.modules() if isinstance(module, torch.nn.Linear)]


def test_prune_model_local():
    model = _two_layer_model()
    prune_model(model, amount=0.5)
    for layer in _linear_layers(model):
        assert int((layer.weight == 0).sum()) == layer.weight.numel() // 2


def test_prune_model_global():
    model = _two_layer_model()
    prune_model(model, local=False, amount=0.5)
    weights = [layer.weight for layer in _linear_layers(model)]
    num_zeros = sum(int((w == 0).sum()) for w in weights)
    assert num_zeros == sum(w.numel() for w in weights) // 2


def test_reformat_pruned_model_into_coo():
    model = _two_layer_model()
    prune_model(model, amount=0.5)
    x = (1.0 + torch.arange(3 * 8, dtype=torch.float32)).reshape(3, 8).cuda()
    first, second = _linear_layers(model)
    with torch.no_grad():
        hidden = torch.relu(x @ first.weight.t().contiguous() + first.bias)
        expected = hidden @ second.weight.t().contiguous() + second.bias

    with pytest.warns(UserWarning, match="Making pruning in '0' permanent prior to reformatting"):
        reformat_model(model)

    for layer in _linear_layers(model):
        assert isinstance(layer.weight.data, TorchUST)
        assert layer.weight.data.ust.tensor_format.name == "COO"
    with torch.no_grad():
        assert torch.allclose(model(x), expected, atol=1e-04)
