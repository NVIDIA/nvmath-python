# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import functools
import importlib
import inspect
import json
import os
import re
import sys
import tempfile
import tomllib
from datetime import datetime
from enum import Enum

import reno.formatter as _reno_formatter

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("_ext"))
import warnings

import docutils.nodes as nodes
import numpy as np
from attribute_groups import AttributeGroups  # local module in docs/sphinx/_ext
from docutils.transforms import Transform
from enum_tools.autoenum import EnumDocumenter
from sphinx.ext.autodoc import AttributeDocumenter
from sphinx.util.docutils import SphinxDirective
from sphinx.util.typing import stringify_annotation
from sphinx.writers.html import HTMLTranslator

try:
    import nvmath
    from nvmath.internal.enum_utils import snake_to_camel
except ImportError:
    warnings.warn(
        "\n\n\n"
        "*************************************************************\n"
        "* Cannot import nvmath-python, some documentation might     *\n"
        "* not be rendered correctly.                                *\n"
        "*************************************************************\n\n"
    )
    nvmath = snake_to_camel = None


current_year = datetime.now().year

# -- Project information -----------------------------------------------------

project = "nvmath-python"
copyright = f"2024-{current_year}, NVIDIA Corporation & Affiliates"
author = "NVIDIA Corporation & Affiliates"

# The version info for the project you're documenting, acts as replacement for
# |version| and |release|, also used in various other places throughout the
# built documents.
with open("../../pyproject.toml", "rb") as f:
    nvmath_py_ver = tomllib.load(f)["project"]["version"]

# The short X.Y version.
version = nvmath_py_ver

# The full version, including alpha/beta/rc tags.
release = nvmath_py_ver

# Component versions from NVIDIA MathDx Package
# Source of truth: https://docs.nvidia.com/cuda/mathdx/index.html#components
# libmathdx: https://docs.nvidia.com/cuda/libmathdx/0.4.2/index.html#versioning
mathdx_versions = {
    "libmathdx": "0.4.2",
    "mathdx": "26.03.0",
    "cublasdx": "0.6.0",
    "cufftdx": "1.7.0",
    "cusolverdx": "0.5.0",
    "curanddx": "0.2.3",
    "nvcompdx": "0.2.0",
}

rst_replacements = {
    "nvmath-python_version": nvmath_py_ver,
}

rst_replacements.update({f"{k}_version": v for k, v in mathdx_versions.items()})

# Common replacements
# To use a replacement in a code block, add :substitutions: at the top of the block.
rst_prolog = "\n".join(f".. |{k}| replace:: {v}" for k, v in rst_replacements.items()) + "\n"

# Single source of the MathDx Tile (nvmath.tile) documentation link; reference it as
# `MathDx Tile`_ from any page, including release notes.
rst_prolog += "\n.. _MathDx Tile: https://docs.nvidia.com/cuda/mathdx_tile/getting_started.html#installation\n"

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
# Patch reno's formatter so version headings in `.. release-notes::` output read
# "nvmath-python vX.Y.Z" instead of the bare tag. Reno has no config knob for
# this (reno/formatter.py emits `version` verbatim as the heading), so we wrap
# format_report and rewrite the version-line + RST underline in its output.

_orig_reno_format_report = _reno_formatter.format_report


def _format_report_with_project_prefix(loader, config, versions_to_include, title=None, branch=None):
    text = _orig_reno_format_report(loader, config, versions_to_include, title=title, branch=branch)

    def _repl(m):
        new_title = f"nvmath-python {m.group('ver')}"
        return f"{new_title}\n{'=' * len(new_title)}"

    return re.sub(
        r"^(?P<ver>v\d+\.\d+\.\d+(?:(?:a|b|c|rc)\d+)?)\n=+$",
        _repl,
        text,
        flags=re.MULTILINE,
    )


_reno_formatter.format_report = _format_report_with_project_prefix

extensions = [
    # 'sphinx.ext.imgmath',
    "sphinx.ext.ifconfig",
    #'breathe',
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.doctest",  # test example codes in docs
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    #'sphinx.ext.mathjax',
    "sphinx.ext.napoleon",  # support google/numpy style docstrings
    "sphinx.ext.linkcode",
    "enum_tools.autoenum",  # for pretty-print Python enums
    "myst_parser",  # for including markdown files
    #'sphinxcontrib.autoprogram',
    "sphinxcontrib.programoutput",
    "sphinx_favicon",
    "nbsphinx",
    "nbsphinx_link",
    "sphinx_substitution_extensions",  # for using rst substitutions in code blocks
    "sphinx_tabs.tabs",
    "reno.sphinxext",
    "experimental",  # local extension in docs/sphinx/_ext
]

extlinks = {
    "cufftmp_hw": (
        "https://docs.nvidia.com/cuda/cufftmp/usage/requirements.html#hardware-%s",
        "p2p or GPUDirect RDMA over IB %s",
    ),
    "cufftmp_doc": (
        "https://docs.nvidia.com/cuda/cufftmp/%s",
        "%s",
    ),
    "cublasdx_doc": (
        f"https://docs.nvidia.com/cuda/cublasdx/{mathdx_versions['cublasdx']}/%s",
        "%s",
    ),
    "cufftdx_doc": (
        f"https://docs.nvidia.com/cuda/cufftdx/{mathdx_versions['cufftdx']}/%s",
        "%s",
    ),
    "cusolverdx_doc": (
        f"https://docs.nvidia.com/cuda/cusolverdx/{mathdx_versions['cusolverdx']}/%s",
        "%s",
    ),
    "nvcompdx_doc": (
        f"https://docs.nvidia.com/cuda/nvcompdx/{mathdx_versions['nvcompdx']}/%s",
        "%s",
    ),
    "cuda_doc": (
        "https://docs.nvidia.com/cuda/cuda-programming-guide/%s",
        "%s",
    ),
}

imgmath_latex_preamble = r"\usepackage{braket}"

imgmath_image_format = "svg"
imgmath_font_size = 14
# imgmath_dvipng_args = ['-gamma', '1.5', '-D', '110', '-bg', 'Transparent']

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# Silence a warning about unpicklable value
nbsphinx_custom_formats = {}

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
#
# source_suffix = ['.rst', '.md']
source_suffix = ".rst"

# The master toctree document.
master_doc = "index"

# The language for content autogenerated by Sphinx. Refer to documentation
# for a list of supported languages.
#
# This is also used if you do content translation via gettext catalogs.
# Usually you set "language" from the command line for these cases.
language = "en"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

if tags.has("exclude-nvmath-distributed"):  # noqa: F821
    exclude_patterns += ["distributed-apis"]

# The reST default role (used for this markup: `text`) to use for all documents.
default_role = "cpp:any"  # cpp:any

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

highlight_language = "python3"

# autosummary is buggy: this must be py instead of cpp so that the domain setting
# can be propagated to the autogen'd rst files.
primary_domain = "py"

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = "nvidia_sphinx_theme"

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
html_theme_options = {
    "switcher": {
        # This path should work for both for docs.nvidia.com and local `inv docs-view`
        "json_url": "/cuda/nvmath-python/latest/_static/switcher.json",
        "version_match": version,
    },
    "navbar_start": ["navbar-logo"],
    "public_docs_features": os.environ.get("CI", "").lower() not in ("", "0", "false"),
    # https://pydata-sphinx-theme.readthedocs.io/en/stable/user_guide/announcements.html#version-warning-banners
    "show_version_warning_banner": True,
    "sticky_banners": True,
}
html_show_sphinx = False
# We do not need the raw sources (or links to them) in the published docs.
html_copy_source = False
html_show_sourcelink = False

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

favicons = [
    {"rel": "apple-touch-icon", "href": "nvmath-python-apple-touch-icon.png"},
    "nvmath-python-favicon-32x32.png",
]

# Output file base name for HTML help builder.
htmlhelp_basename = "nvmath-python-doc"

# If we need to generate docs that point to examples on GitHub that haven't been
# published yet, add the links that we want to ignore here (so as not to break
# docs build).
# Example of URL ignore pattern:
# "https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/fft/.*"
# NOTE: remove ignore patterns once examples are published.
linkcheck_ignore = [
    "https://github.com/NVIDIA/nvmath-python/tree/main/examples/device/cutedsl/compression.*",
    "https://github.com/NVIDIA/nvmath-python/tree/main/examples/device/numba_cuda_mlir/compression.*",
    "https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/linalg/generic/direct_solver/.*",
    "https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/redistribute/.*",
    "https://github.com/NVIDIA/nvmath-python/tree/main/examples/distributed/tensor/contraction/.*",
    "https://github.com/NVIDIA/nvmath-python/tree/main/examples/linalg/generic/direct_solver/.*",
]


def autodoc_process_docstring(app, what, name, obj, options, lines):
    if snake_to_camel is None:
        return

    # there's no way we can touch the docstrings of np.dtype objects, so we
    # need to do post-processing here
    if isinstance(obj, np.dtype):
        docs = {}
        from nvmath.linalg.qualifiers import MM_QUALIFIERS_DOCUMENTATION, matrix_qualifiers_dtype
        from nvmath.sparse._internal.cudss_data_ifc import memory_estimates_dtype

        # TODO: find better way to declare docs in the source code.
        if obj == memory_estimates_dtype:
            docs = {
                "permanent_device_memory": "permanent device memory",
                "peak_device_memory": "peak device memory",
                "permanent_host_memory": "permanent host memory",
                "peak_host_memory": "peak host memory",
                "hybrid_min_device_memory": "(if in hybrid memory mode) minimum device memory for the hybrid memory mode",
                "hybrid_max_device_memory": "(if in hybrid memory mode) maximum host memory for the hybrid memory mode",
                "reserved": "reserved for future use",
            }
        elif obj == matrix_qualifiers_dtype:
            docs = {
                "abbreviation": MM_QUALIFIERS_DOCUMENTATION["abbreviation"],
                "conjugate": MM_QUALIFIERS_DOCUMENTATION["conjugate"],
                "uplo": MM_QUALIFIERS_DOCUMENTATION["uplo"],
                "diag": MM_QUALIFIERS_DOCUMENTATION["diag"],
                "incx": MM_QUALIFIERS_DOCUMENTATION["incx"],
                "properties": MM_QUALIFIERS_DOCUMENTATION["properties"],
            }

        # Generate the main description line
        if obj == matrix_qualifiers_dtype:
            line = "A NumPy custom dtype which describes a structured matrix.\n"
        else:
            _, *mod, struct = name.split(".")
            mod = ".".join(mod)
            if mod == "bindings":
                # handle bindings
                struct = snake_to_camel([mod] + struct.split("_")[:-1])
                line = f"NumPy dtype object that represents the `{struct}` struct.\n"
            else:
                # handle dtype in high-level Pythonic APIs
                struct = " ".join(struct.split("_")[:-1])
                line = f"NumPy dtype object that encapsulates the {struct} in {mod}.\n"

        lines.clear()
        lines.append(line)
        lines.append("\n")

        # Add seealso section for matrix_qualifiers_dtype
        if obj == matrix_qualifiers_dtype:
            lines.append(".. seealso::\n")
            lines.append("    :class:`GeneralMatrixQualifier`, :class:`HermitianMatrixQualifier`,\n")
            lines.append("    :class:`SymmetricMatrixQualifier`, :class:`TriangularMatrixQualifier`,\n")
            lines.append("    :class:`DiagonalMatrixQualifier`\n")
            lines.append("\n")

        for k in obj.fields:
            docs_value = docs.get(k, "")
            lines.append(f":param {k}: {docs_value}\n")
    else:
        match_numba_dtype = re.search(r"nvmath.device.(float|uint|int)\d+x\d+_type", name)
        if match_numba_dtype:
            lines.append(f"Numba type of :class:`~{name.removesuffix('_type')}`.\n")


def _class_dict_entry_docstring(entry):
    """Docstring of a ``__dict__`` entry, or None if it is a plain value."""
    if isinstance(entry, property):
        return getattr(entry.fget, "__doc__", None)
    if isinstance(entry, (classmethod, staticmethod)):
        return getattr(entry.__func__, "__doc__", None)
    if isinstance(entry, functools.cached_property):
        return getattr(entry.func, "__doc__", None)
    if inspect.isfunction(entry):
        return entry.__doc__
    return None


def fill_inherited_member_docstring(app, what, name, obj, options, lines):
    """Give an undocumented member override the docstring of its base class.

    autodoc only looks up the MRO for docstrings on the member-scan path, not for the
    explicit ``.. autoattribute::`` directives emitted by the autosummary class
    template, so a subclass that overrides a documented property without writing its
    own docstring renders an empty entry (for example ``BlockCyclic.ndim``).
    Members whose docstring is genuinely absent stay empty.
    """
    if what not in ("property", "attribute") or lines:
        return

    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        try:
            owner = importlib.import_module(".".join(parts[:i]))
        except Exception:
            continue
        for part in parts[i:-1]:
            owner = getattr(owner, part, None)
        if owner is None:
            return
        # vars(), not getattr(), so that the __doc__ of a plain attribute value is
        # never mistaken for the docstring of the attribute itself.
        for base in getattr(owner, "__mro__", [])[1:]:
            doc = _class_dict_entry_docstring(vars(base).get(parts[-1]))
            if doc:
                lines.extend(inspect.cleandoc(doc).splitlines())
                return
        return


class PatchedEnumDocumenter(EnumDocumenter):
    """
    Add missing newline to fix "Member Type" rendering for autoenum.
    """

    def generate(self, *args, **kwargs):
        super().generate(*args, **kwargs)
        for i in range(1, len(self.directive.result)):
            if self.directive.result[i - 1].startswith("   alias of"):  # noqa: SIM102
                if self.directive.result[i].startswith("   :Member Type:"):
                    self.directive.result.insert(i, "", "")


class PropertyTypeAttributeDocumenter(AttributeDocumenter):
    """
    Show the type of properties (and cached properties) documented with ``autoattribute``.

    The autosummary class template documents properties with ``autoattribute`` (it cannot
    tell them apart from plain attributes), and AttributeDocumenter only reads types from
    the class annotations, so it never shows a property's getter return annotation. Add it
    as ``:type:``, rewriting ``nvmath.device.<submodule>.X`` to the documented
    ``nvmath.device.X`` so that the types link.
    """

    def add_directive_header(self, sig):
        super().add_directive_header(sig)
        if not isinstance(self.object, property | functools.cached_property):
            return
        if self.config.autodoc_typehints == "none":
            return
        getter = self.object.fget if isinstance(self.object, property) else self.object.func
        try:
            annotation = inspect.signature(getter).return_annotation
        except (TypeError, ValueError):
            return
        if annotation is inspect.Signature.empty:
            return
        import nvmath.device

        def public_device_name(m):
            return f"nvmath.device.{m[1]}" if hasattr(nvmath.device, m[1]) else m[0]

        objrepr = stringify_annotation(annotation, "smart")
        objrepr = re.sub(r"nvmath\.device\.[a-z_]+\.(\w+)", public_device_name, objrepr)
        self.add_line("   :type: " + objrepr, self.get_sourcename())


class CurrentClassDirective(SphinxDirective):
    """
    ``.. currentclass:: Name`` sets the Python class context, like ``currentmodule`` does
    for the module, so that members documented outside the class directive (e.g. under
    section headings, which cannot be nested in it) resolve and render unqualified. Without
    an argument it clears the context.
    """

    optional_arguments = 1

    def run(self):
        # The Python domain restores "py:class" from the "py:classes" stack after each
        # member directive, so the stack has to be set too.
        classes = [self.arguments[0]] if self.arguments else []
        self.env.ref_context["py:classes"] = classes
        self.env.ref_context["py:class"] = classes[-1] if classes else None
        return []


class DotBreakHtmlTranslator(HTMLTranslator):
    """
    Allow breaking long.qualified.function.names at dots to avoid overflows and random wraps
    """

    def should_break_at_dots(self, text):
        return re.match(r"nvmath\.[A-Za-z0-9._]+", text) is not None

    def visit_Text(self, node: nodes.Text) -> None:
        text = node.astext()
        if self.should_break_at_dots(text):
            self.body.append(text.replace(".", ".<wbr/>"))
        else:
            super().visit_Text(nodes.Text(text))


class UnqualifiedTitlesTransform(Transform):
    """
    Make nvmath.* titles unqualified to make them fit the line length
    """

    def apply(self):
        class Visitor(nodes.GenericNodeVisitor):
            def visit_title(self, node: nodes.Node):
                t = node.children[0].astext()
                if t.startswith("nvmath.") and " " not in t:
                    node.children[0] = nodes.Text(t.split(".")[-1])

            def default_visit(self, node):
                pass

            def default_departure(self, node):
                pass

        self.document.walk(Visitor(self.document))

    default_priority = 800


class NotebookHandler:
    def __init__(self):
        self.tmpdir = tempfile.mkdtemp()

    def __del__(self):
        os.unlink(self.tmpdir)

    def remove_notebook_copyright(self, app, docname, content):
        if os.path.exists(os.path.join("sphinx", docname + ".nblink")):
            link = json.loads(content[0])
            notebook_path = os.path.join("sphinx", os.path.dirname(docname), link["path"])

            with open(notebook_path) as original_notebook_file:
                notebook_content = json.load(original_notebook_file)
                copyright_regex = (
                    r"\s*Copyright \(c\) [0-9-]+, NVIDIA CORPORATION & AFFILIATES\s*SPDX-License-Identifier: BSD-3-Clause\s*"
                )
                if re.match(copyright_regex, "".join(notebook_content["cells"][0]["source"])):
                    # Remove first cell if it's a copyright notice
                    notebook_content["cells"] = notebook_content["cells"][1:]

            new_notebook_path = os.path.join(self.tmpdir, docname.replace(".nblink", ".ipynb").replace("/", "__"))
            with open(new_notebook_path, "w") as new_notebook_file:
                json.dump(notebook_content, new_notebook_file)

            link["path"] = os.path.relpath(new_notebook_path, os.path.join("sphinx", os.path.dirname(docname)))
            content[0] = json.dumps(link)


notebook_handler = NotebookHandler()


def setup(app):
    fixup_internal_alias()
    fixup_cuda_core_module()
    app.add_css_file("nvmath_override.css")
    app.connect("autodoc-process-docstring", autodoc_process_docstring)
    # Priority below napoleon's own listener (500) so that the docstrings copied from
    # base classes are still converted by napoleon.
    app.connect("autodoc-process-docstring", fill_inherited_member_docstring, priority=400)
    app.connect("source-read", lambda *args, **kwargs: notebook_handler.remove_notebook_copyright(*args, **kwargs))

    app.set_translator("html", DotBreakHtmlTranslator)
    app.add_autodocumenter(PatchedEnumDocumenter, override=True)
    app.add_autodocumenter(PropertyTypeAttributeDocumenter, override=True)
    app.add_directive("currentclass", CurrentClassDirective)
    app.add_post_transform(UnqualifiedTitlesTransform)


def fixup_cuda_core_module():
    # Show the public name cuda.core.MemoryResource in rendered type annotations instead of
    # the private module where it is defined (cuda.core._memory._buffer). The class is an
    # immutable type, so its __module__ can't be changed; rewrite the rendered annotation.
    # The attribute types in the "Attributes:" sections come from napoleon, which binds its
    # own copy of stringify_annotation.
    import sphinx.ext.napoleon.docstring as napoleon_docstring

    stringify_annotation = napoleon_docstring.stringify_annotation

    def _stringify_annotation(*args, **kwargs):
        text = stringify_annotation(*args, **kwargs)
        return text.replace("cuda.core._memory._buffer.MemoryResource", "cuda.core.MemoryResource")

    napoleon_docstring.stringify_annotation = _stringify_annotation


def fixup_internal_alias():
    from nvmath.sparse._internal import cudss_config_ifc, cudss_data_ifc

    cudss_config_ifc.PlanConfig.__name__ = "DirectSolverPlanConfig"
    cudss_data_ifc.PlanInfo.__name__ = "DirectSolverPlanInfo"
    cudss_config_ifc.FactorizationConfig.__name__ = "DirectSolverFactorizationConfig"
    cudss_config_ifc.SolutionConfig.__name__ = "DirectSolverSolutionConfig"
    cudss_data_ifc.FactorizationInfo.__name__ = "DirectSolverFactorizationInfo"


# -- Other options -------------------------------------------------

autosummary_generate = True

# Nested classes are not part of the ``attributes``/``methods`` lists that Sphinx puts in
# the autosummary class-template namespace, so the class template (see
# ``_templates/autosummary/class.rst``) can only document them if they are listed here.
# Keys are the fully qualified name of the parent class, values the nested classes to
# document on its page; autodoc renders an enum with its enum member table. Requires
# sphinx >= 8.1 (``autosummary_context``).
autosummary_context = {
    "nested_classes": {
        "nvmath.distributed.distribution.ProcessGrid": ["Layout"],
    },
    # Optional section grouping of a class's attributes, read from its
    # ``_doc_attribute_groups`` attribute (see _ext/attribute_groups.py).
    "attribute_groups": AttributeGroups(),
}

autosummary_filename_map = {
    # avoid name clash with the fft func
    "nvmath.fft.FFT": "nvmath.fft.FFT-class",
    "nvmath.device.FFT": "nvmath.device.FFT-class",
    "nvmath.device.Matmul": "nvmath.device.Matmul-class",
    "nvmath.linalg.advanced.Matmul": "nvmath.linalg.advanced.Matmul-class",
    "nvmath.linalg.Matmul": "nvmath.linalg.Matmul-class",
    "nvmath.sparse.Matmul": "nvmath.sparse.Matmul-class",
    "nvmath.distributed.linalg.advanced.Matmul": "nvmath.distributed.linalg.advanced.Matmul-class",
    "nvmath.distributed.fft.FFT": "nvmath.distributed.fft.FFT-class",
    "nvmath.distributed.distribution.Redistribute": "nvmath.distributed.distribution.Redistribute-class",
}

intersphinx_mapping = {
    "cublas": ("https://docs.nvidia.com/cuda/cublas/", None),
    "cuda-bindings": ("https://nvidia.github.io/cuda-python/cuda-bindings/latest/", None),
    "cuda-core": ("https://nvidia.github.io/cuda-python/cuda-core/latest/", None),
    "cudss": ("https://docs.nvidia.com/cuda/cudss/", None),
    "cufft": ("https://docs.nvidia.com/cuda/cufft/", None),
    "cupy": ("https://docs.cupy.dev/en/stable/", None),
    "cuquantum": ("https://docs.nvidia.com/cuda/cuquantum/latest/", None),
    # curand is not using sphinx yet - June, 2025
    # "curand": ("https://docs.nvidia.com/cuda/curand/", None),
    "cusolver": ("https://docs.nvidia.com/cuda/cusolver/", None),
    "cusparse": ("https://docs.nvidia.com/cuda/cusparse/", None),
    "numba": ("https://numba.readthedocs.io/en/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "python": ("https://docs.python.org/3/", None),
    "scipy": (
        "https://docs.scipy.org/doc/scipy/",
        (None, "https://web.archive.org/web/29991231235959id_/https://docs.scipy.org/doc/scipy/objects.inv"),
    ),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
}

napoleon_google_docstring = True
napoleon_numpy_docstring = False
autosectionlabel_prefix_document = True
# sweetspot value determined by trial & error to suppress all warnings
autosectionlabel_maxdepth = 2

show_warning_types = True
suppress_warnings = [
    "config.cache",  # nbsphinx_link makes nbsphinx_custom_formats unpicklable
]

doctest_global_setup = """
import numpy as np
import cupy as cp
try:
    import torch
except ImportError:
    torch = None
np.random.seed(0)
cp.random.seed(100)
"""


# ======== Below are code added to enable sphinx.ext.linkcode ========


def _import_object_from_name(module_name, fullname):
    obj = sys.modules.get(module_name)
    if obj is None:
        return None
    for comp in fullname.split("."):
        try:
            obj = getattr(obj, comp)
        except:
            return None
    return obj


_top_modules = ["nvmath"]
_source_root = None


def _find_source_root(source_abs_path):
    global _source_root
    if _source_root is not None and source_abs_path.startswith(_source_root):
        return _source_root

    dirname = os.path.dirname(source_abs_path)
    while True:
        parent = os.path.dirname(dirname)
        if os.path.basename(dirname) in _top_modules:
            _source_root = parent
            return _source_root
        if len(parent) == len(dirname):
            raise RuntimeError(f"Couldn't parse root directory from source file: {source_abs_path}")
        dirname = parent


def _get_source_relative_path(source_abs_path):
    return os.path.relpath(source_abs_path, _find_source_root(source_abs_path))


def _get_pyx_file(obj):
    try:
        filename = inspect.getfile(obj)
    except:
        # enum types (ex: Pauli) would not reach here, but enum values (ex:
        # Pauli.I) would, and it's a problem. Since the enum types would have
        # a url, let's avoid duplications here.
        if issubclass(type(obj), Enum):
            return None

        # inspect also fails with cpdef functions
        if hasattr(obj, "__module__") and "bindings" in obj.__module__:
            filename = obj.__module__.replace(".", "/") + ".pyx"
        else:
            raise
        assert filename.endswith("pyx")
        return filename
    else:
        # inspect succeeds with Python Enums
        for ext in importlib.machinery.EXTENSION_SUFFIXES:
            if filename.endswith(ext):
                filename = filename[: -len(ext)] + ".pyx"
                return filename
    return None


# Hook required by sphinx.ext.linkcode. Heavily influenced by
#   - CuPy:  https://github.com/cupy/cupy/blob/main/docs/source/conf.py
#   - NumPy: https://github.com/numpy/numpy/blob/main/doc/source/conf.py
#   - SciPy: https://github.com/scipy/scipy/blob/main/doc/source/conf.py
# For pure Python files, this should work just fine.
# For Cython files, the line number currently cannot be inferred due to Cython
# limitation (no information available for inspect to parse).
#
# Note for team: This function is designed to work for the public release.
# If you generate the docs with an internal build, the rendered docs likely
# will link to an unexpected place. In this case you should not inspect the docs,
# but simply check if the generated url points to the correct internal file
# (for both Python/Cython) and if the line number (for pure Python) is correct.


def linkcode_resolve(domain, info):
    if nvmath is None:
        return None

    if domain != "py" or not info["module"]:
        return None

    # Import the object from module path
    obj = _import_object_from_name(info["module"], info["fullname"])

    # If it's not defined in the internal module, return None.
    mod = inspect.getmodule(obj)
    if mod is None:
        return None
    if mod.__name__.split(".")[0] not in _top_modules:
        return None

    # If it's wrapped (by `contextlib.contextmanager` for example), unwrap it
    try:
        obj = inspect.unwrap(obj)
    except ValueError as e:
        # FIXME: This is a temporary fix for curand functions which have f.__wrapped__ == f.
        if "wrapper loop when unwrapping" in str(e):
            return None
        raise e

    # Get the source file name and line number at which obj is defined.
    try:
        filename = inspect.getsourcefile(obj)
    except TypeError:
        # obj is not a module, class, function, ..etc.
        filename = None

    # `inspect.getsourcefile` returns None for C-extension objects
    if filename is None:
        try:
            filename = _get_pyx_file(obj)
        except TypeError:
            return None
        else:
            if filename is None:
                return None
        linenum = None
    else:
        # Get the source line number
        try:
            _, linenum = inspect.getsourcelines(obj)
        except Exception:
            linenum = None
    assert filename is not None

    filename = os.path.realpath(filename)
    relpath = _get_source_relative_path(filename)

    fragment = "" if linenum is None else f"#L{linenum}"

    # link to the exact version of the code
    return f"https://github.com/NVIDIA/nvmath-python/blob/v{nvmath_py_ver}/{relpath}{fragment}"
