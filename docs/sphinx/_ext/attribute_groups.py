# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

"""Section grouping of class attributes, defined next to the class in the source code.

A class opts in with a private ``_doc_attribute_groups`` attribute, a sequence of
``(section title, attribute names)`` pairs::

    class FFT:
        _doc_attribute_groups = (
            ("Description traits", ("size", "fft_type")),
            ("Execution traits", ("value_type", "block_dim")),
        )

``_templates/autosummary/class.rst`` then renders each group as a section (listed in the
"On this page" sidebar); attributes not listed go into a trailing "Other attributes"
section. ``conf.py`` passes an :class:`AttributeGroups` instance to the template as
``attribute_groups`` via ``autosummary_context``.
"""

from sphinx.ext.autosummary import ImportExceptionGroup, import_by_name


class AttributeGroups:
    """Looks up ``_doc_attribute_groups`` of a class by its documented full name.

    An object (not a function) defined in an importable module, so that Sphinx can pickle
    the ``autosummary_context`` config value that holds it.
    """

    attribute = "_doc_attribute_groups"

    def get(self, fullname, default=()):
        try:
            _, obj, _, _ = import_by_name(fullname)
        except (ImportError, ImportExceptionGroup):
            return default
        if not isinstance(obj, type):
            return default
        # Only the class's own groups: subclasses may add attributes the groups miss.
        return obj.__dict__.get(self.attribute, default)

    def __eq__(self, other):
        # Lets Sphinx see the config value as unchanged between incremental builds.
        return isinstance(other, AttributeGroups)

    def __hash__(self):
        return hash(AttributeGroups)
