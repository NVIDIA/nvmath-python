{# This template replaces the default autosummary Sphinx template

   - The default template does not show all methods and attributes on one page.
   - Attributes are listed before methods
   - __init__ is skipped because the function signature is already shown
   - Nested classes are documented by name through the autoclass :members: option, from
     the nested_classes mapping in the conf.py autosummary_context, since Sphinx does not
     expose them to the template itself. The trailing "Classes" rubric labels those
     members: autodoc emits the directive content first and the members last, so the
     rubric ends up directly above them. Note that the option block must follow the
     autoclass marker directly: a blank or even whitespace-only line in between makes
     docutils read it as content instead of options, and autodoc then documents nothing
     without warning. The ``{%-`` whitespace control below keeps that line away.
   - Attributes can be split into titled sections by a ``_doc_attribute_groups`` class
     attribute (see _ext/attribute_groups.py). Grouped classes use real section headings
     (so the groups show up in the "On this page" sidebar) placed after the class body,
     because sections cannot be nested inside the ``autoclass`` directive. The
     ``currentclass`` directive (conf.py) keeps the members' signatures unqualified, as
     inside the class.
#}{% set nested = (nested_classes | default({})).get(fullname, []) %}
{{ fullname | escape | underline}}

.. currentmodule:: {{ module }}

{% set groups = attribute_groups.get(fullname, []) %}
{% if groups %}
.. autoclass:: {{ objname }}

.. currentclass:: {{ objname }}

{% set ns = namespace(grouped=[]) %}
{% for title, names in groups %}
{% if names | select("in", attributes) | list %}
{{ title | underline('-') }}

{% for item in names if item in attributes %}
.. autoattribute:: {{ item }}
{%- endfor %}
{% endif %}
{% set ns.grouped = ns.grouped + (names | list) %}

{% endfor %}
{% set rest = attributes | reject("in", ns.grouped) | list %}
{% if rest %}
{{ _('Other attributes') | underline('-') }}

{% for item in rest %}
.. autoattribute:: {{ item }}
{%- endfor %}

{% endif %}
{% set public_methods = methods | reject("equalto", "__init__") | list %}
{% if public_methods %}
{{ _('Methods') | underline('-') }}

{% for item in public_methods %}
.. automethod:: {{ item }}
{%- endfor %}

{% endif %}
.. currentclass::
{% else %}
.. autoclass:: {{ objname }}
{%- if nested %}
   :members: {{ nested | join(', ') }}
{%- endif %}

   {% block attributes %}
   {% if attributes %}
   .. rubric:: {{ _('Attributes') }}

   {% for item in attributes %}
   .. autoattribute:: {{ item }}
   {%- endfor %}

   {% endif %}
   {% endblock %}

   {% block methods %}
   {% if methods %}
   .. rubric:: {{ _('Methods') }}

   {% for item in methods %}
   {% if item != '__init__' %}
   .. automethod:: {{ item }}
   {% endif %}
   {%- endfor %}

   {% endif %}
   {% endblock %}
{%- if nested %}

   .. rubric:: {{ _('Classes') }}
{%- endif %}
{% endif %}
