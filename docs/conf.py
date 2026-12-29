project = "obsastro"
copyright = "2026, Patricio Rojo"
author = "Patricio Rojo"
release = "0.1.0"

# AutoAPI parses the selected source file instead of importing application modules.
extensions = ["autoapi.extension", "sphinx.ext.napoleon"]
autoapi_type = "python"
autoapi_dirs = ["../obsastro"]
autoapi_file_patterns = ["nightly.py"]
autoapi_root = "autoapi"
autoapi_options = ["members", "show-inheritance", "show-module-summary", "special-members"]
autoapi_python_class_content = "both"
autoapi_add_toctree_entry = True
napoleon_google_docstring = True
napoleon_numpy_docstring = True
suppress_warnings = ["autoapi.python_import_resolution"]
templates_path = []
exclude_patterns = ["_build"]
root_doc = "index"
language = "en"

html_theme = "sphinx_rtd_theme"
html_static_path = []
html_logo = "_static/obsastro-logo.png"
html_favicon = "_static/obsastro-favicon.ico"