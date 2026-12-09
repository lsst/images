"""Sphinx configuration file for an LSST stack package.

This configuration only affects single-package Sphinx documenation builds.
"""
# ruff: noqa: F403, F405

import re
from fnmatch import fnmatch
from pathlib import Path

from documenteer.conf.guide import *
from sphinx_automodapi.utils import find_mod_objs
from tadpl.schema_docs import generate_schema_docs


exclude_patterns.append("changes/*")

autodoc_pydantic_model_show_config_summary = False
autodoc_pydantic_settings_show_config_summary = False
autodoc_pydantic_settings_show_json = False
autodoc_pydantic_model_show_json = False

# Generate one page per frozen JSON schema so that the canonical schema URLs
# (https://images.lsst.io/schemas/{name}-{version}) resolve, and stage the raw
# JSON files for publication alongside the pages.
_doc_dir = Path(__file__).parent
generate_schema_docs(
    schema_dir=_doc_dir.parent / "schemas",
    page_dir=_doc_dir / "schemas",
    extra_dir=_doc_dir / "_extra",
)
html_extra_path = ["_extra"]

# Pages that are really a wall of type-mapping tables need more horizontal
# space, and the left sidebar isn't very useful for the only one of those we
# have at present.  So we drop that sidebar and use csome custom CSS to
# grow the central part of that layout.
#
# This is *not* something documenteer supports, and a major documenteer upgrade
# might break it.  But hopefully that would also give us a better option.
WIDE_TABLE_PAGES = ("user-guide/for-afw-users",)

html_static_path.append("_static")
for _page in WIDE_TABLE_PAGES:
    html_sidebars[_page] = []


def _skip_names_documented_elsewhere(app, docname, source):
    """Leave the names that a module imports from another package out of its
    ``automodapi`` listing.

    ``automodapi`` generates a page only for the objects that this package
    defines, but its summary tables list every public name in the module.
    The names that ``lsst.images`` imports from ``tadpl`` are documented by
    ``tadpl``.
    """

    def add_skip(match):
        listed = find_mod_objs(match["module"])[0]
        documented = find_mod_objs(match["module"], onlylocals=["lsst.images"])[0]
        skip = sorted(set(listed) - set(documented))
        return match[0] + (f"\n   :skip: {', '.join(skip)}" if skip else "")

    source[0] = re.sub(r"^\.\. automodapi:: (?P<module>\S+)$", add_skip, source[0], flags=re.MULTILINE)


def setup(app):
    """Link the wide-table layout on the pages that need it, and adjust the
    ``automodapi`` directives before that extension reads them.
    """

    def add_wide_table_css(app, pagename, templatename, context, doctree):
        if any(fnmatch(pagename, pattern) for pattern in WIDE_TABLE_PAGES):
            context["css_files"].append("_static/wide-tables.css")

    app.connect("html-page-context", add_wide_table_css)
    app.connect("source-read", _skip_names_documented_elsewhere, priority=400)
