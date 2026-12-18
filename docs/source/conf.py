"""Build the API reference from the installed TensoNent package."""

from importlib import metadata

project = "TensoNent"
author = "Milad Sadeghi.DM"
copyright = "2019, TensoNent"
version = release = metadata.version("tensonent")

extensions = ["sphinx.ext.autodoc", "sphinx.ext.doctest"]
autodoc_typehints = "none"
html_theme = "alabaster"
