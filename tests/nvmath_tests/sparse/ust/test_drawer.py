# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sps

from nvmath.sparse.ust import Tensor
from nvmath.sparse.ust import tensor as ust_tensor
from nvmath.sparse.ust._drawer import RequiredPackageError, draw_network, draw_tensor


def _assert_rgb_image(image, size):
    assert image.mode == "RGB"
    assert image.size == size


@pytest.mark.parametrize(
    ("array", "image_size"),
    [
        (np.arange(1, 4), (152, 88)),
        (np.arange(1, 7).reshape(2, 3), (152, 120)),
        (np.arange(1, 25).reshape(2, 3, 4), (328, 152)),
    ],
)
def test_draw_tensor_ranks_and_save(array, image_size, tmp_path):
    image_module = pytest.importorskip("PIL.Image")
    tensor = Tensor.from_package(array)
    output = tmp_path / "tensor.png"

    try:
        image = tensor.draw(name=output)
        _assert_rgb_image(image, image_size)
        with image_module.open(output) as saved_image:
            _assert_rgb_image(saved_image, image_size)
    finally:
        output.unlink(missing_ok=True)


def test_draw_sparse_tensor_and_storage(tmp_path):
    pytest.importorskip("PIL.Image")
    matrix = sps.csr_matrix(np.array([[0, 2, 0], [3, 0, 4]], dtype=np.float32))
    tensor = Tensor.from_package(matrix)

    storage_path = tmp_path / "storage.png"
    try:
        content_image = tensor.draw()
        storage_image = tensor.draw_storage(name=storage_path)
        _assert_rgb_image(content_image, (152, 120))
        # CSR storage draws three rows: row pointers, column indices, and values.
        _assert_rgb_image(storage_image, (184, 152))
        assert storage_path.is_file()
    finally:
        storage_path.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("array", "image_size"),
    [
        (np.ones((2, 3), dtype=np.float32), (3, 2)),
        (np.ones((2, 3, 4), dtype=np.float32), (2, 4)),
    ],
)
def test_draw_raw_tensor_ranks(array, image_size):
    pytest.importorskip("PIL.Image")
    image = Tensor.from_package(array).draw_raw()

    _assert_rgb_image(image, image_size)


def test_draw_methods_reject_unsupported_ranks():
    pytest.importorskip("PIL.Image")
    four_dimensional = Tensor.from_package(np.ones((2, 2, 2, 2), dtype=np.float32))
    vector = Tensor.from_package(np.ones(2, dtype=np.float32))

    with pytest.raises(TypeError, match="Cannot draw 4-dimensional tensor"):
        four_dimensional.draw()
    with pytest.raises(TypeError, match="Cannot draw raw 1-dimensional tensor"):
        vector.draw_raw()


def test_draw_reports_missing_pillow(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def import_without_pillow(name, *args, **kwargs):
        if name == "PIL":
            raise ImportError("Pillow unavailable for this test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_pillow)
    with pytest.raises(RequiredPackageError, match="PIL package is required"):
        draw_tensor(Tensor.from_package(np.ones(2, dtype=np.float32)))


def test_animate_tensor_saves_gif(tmp_path):
    pytest.importorskip("matplotlib.animation")
    pytest.importorskip("IPython.display")
    image_module = pytest.importorskip("PIL.Image")
    volume = Tensor.from_package(np.ones((2, 2, 2), dtype=np.float32))
    output = tmp_path / "volume.gif"

    try:
        assert volume.animate(name=output) is None
        with image_module.open(output) as gif:
            assert gif.format == "GIF"
            assert gif.n_frames > 1
    finally:
        output.unlink(missing_ok=True)

    matrix = Tensor.from_package(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(TypeError, match="Cannot animate 2-dimensional tensor"):
        matrix.animate()


def test_draw_network():
    pytest.importorskip("PIL.Image")
    layers = [
        SimpleNamespace(
            shape=(2, 3),
            ust=Tensor.from_package(np.arange(1, 7, dtype=np.float32).reshape(2, 3)),
            transposed=False,
        ),
        SimpleNamespace(
            shape=(3, 2),
            ust=Tensor.from_package(np.arange(1, 7, dtype=np.float32).reshape(2, 3)),
            transposed=True,
        ),
    ]
    network_image = draw_network(layers)

    _assert_rgb_image(network_image, (240, 112))


def test_animate_forwards_name_and_stream(monkeypatch):
    tensor = Tensor.from_package(np.arange(3, dtype=np.float32))
    stream = object()
    html = object()
    calls = []

    def animate_stub(actual_tensor, name, *, stream):
        calls.append((actual_tensor, name, stream))
        return html

    monkeypatch.setattr(ust_tensor, "animate_tensor", animate_stub)

    assert tensor.animate("tensor.gif", stream=stream) is html
    assert calls == [(tensor, "tensor.gif", stream)]
