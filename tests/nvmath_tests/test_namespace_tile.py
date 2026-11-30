# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that nvmath.tile is a PEP 420 namespace package.

Other distributions install their own modules into the same nvmath/tile/
directory. That only works while no distribution ships
nvmath/tile/__init__.py; the moment one appears, every other distribution's
modules stop being importable. nvmath itself must stay a regular package: it
owns nvmath/__init__.py (version, lazy exports, library preload), and a second
copy anywhere would make import order decide which one runs.
"""

import subprocess
import sys
import tempfile
import textwrap


def _run(code: str) -> str:
    # A fresh, isolated interpreter from a neutral directory: the in-tree
    # nvmath/ source must not shadow the installed package (CI pytest cwd is
    # the source checkout), and the package kind is fixed at first import.
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [sys.executable, "-I", "-c", textwrap.dedent(code)],
            check=False,
            capture_output=True,
            text=True,
            cwd=tmp,
        )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_tile_is_pep420_namespace_package():
    # CPython attaches NamespaceLoader only when it found no __init__.py for
    # the package anywhere on the parent's __path__ (PEP 420); nothing else
    # produces it, so this is both necessary and sufficient.
    #
    # nvmath-python ships no files under nvmath/tile/ (wheels cannot carry an
    # empty directory), so with no other distribution installed there is no
    # portion at all and the import fails. That is the intended state and
    # leaves nothing to check; the assertions apply whenever a portion exists.
    status = _run(
        """
        import importlib.machinery
        import nvmath

        try:
            import nvmath.tile
        except ModuleNotFoundError as exc:
            if exc.name != "nvmath.tile":
                raise
            print("absent")
            raise SystemExit(0)

        try:
            NamespaceLoader = importlib.machinery.NamespaceLoader  # 3.11+
        except AttributeError:
            from importlib._bootstrap_external import _NamespaceLoader as NamespaceLoader

        spec = nvmath.tile.__spec__
        assert isinstance(spec.loader, NamespaceLoader), type(spec.loader)
        assert spec.origin is None, spec.origin
        assert getattr(nvmath.tile, "__file__", None) is None
        print("ok")
        """
    )
    assert status in ("ok", "absent"), status


def test_nvmath_stays_regular_package():
    status = _run(
        """
        import importlib.machinery
        import nvmath

        assert isinstance(nvmath.__spec__.loader, importlib.machinery.SourceFileLoader)
        assert nvmath.__file__.endswith("__init__.py"), nvmath.__file__
        print("ok")
        """
    )
    assert status == "ok"
