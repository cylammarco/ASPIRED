# -*- coding: utf-8 -*-
# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import ast
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def get_package_metadata():
    metadata_file = (
        Path(__file__).parents[2] / "src" / "aspired" / "__init__.py"
    )
    metadata_tree = ast.parse(metadata_file.read_text(encoding="utf-8"))
    metadata = {}

    for node in metadata_tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id.startswith("__")
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            metadata[node.targets[0].id] = node.value.value

    return metadata


package_metadata = get_package_metadata()

# -- Project information -----------------------------------------------------

project = package_metadata["__project__"]
project_copyright = package_metadata["__copyright__"]
author = package_metadata["__author__"]

# The full version, including alpha/beta/rc tags
version = package_metadata["__version__"]
release = package_metadata["__version__"]

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.coverage",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# The suffix of source filenames.
source_suffix = ".rst"

# The encoding of source files.
source_encoding = "utf-8-sig"

# Produce API reference automatically for every public and private methods
apidoc_args = [
    "--force",  # Overwrite existing files
    "--no-toc",  # Don't create a table of contents file
    "--output-dir=.",  # Directory to place all output
]

autodoc_mock_imports = [
    "aspired._extraction",
    "astropy",
    "astroscrappy",
    "ccdproc",
    "numpy",
    "rascal",
    "plotly",
    "scipy",
    "spectresc",
    "specutils",
    "statsmodels",
]

autoclass_content = "both"

mathjax_path = (
    "https://cdn.mathjax.org/mathjax/latest/MathJax.js?"
    + "config=TeX-AMS-MML_HTMLorMML"
)

# -- Options for HTML output -------------------------------------------------

# Readthedocs.
master_doc = "index"

on_rtd = os.environ.get("READTHEDOCS", None) == "True"
if on_rtd:  # only import and set the theme if we're building docs locally
    import sphinx_rtd_theme

    html_theme = "sphinx_rtd_theme"
    html_theme_path = [sphinx_rtd_theme.get_html_theme_path()]
    html_static_path = ["_static"]
else:
    html_theme = "alabaster"
    html_static_path = ["_static"]
