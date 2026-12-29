Installation
============

Requirements
------------

The project requires Python 3.13 or newer. Runtime dependencies include
Astropy, Astroquery, Matplotlib, Cartopy, pandas, SciPy, and cache libraries;
the first environment sync can therefore take longer than a small pure-Python
package. The project is developed from a source checkout and uses ``uv.lock``
to pin its environment.

Install from the repository
---------------------------

Install `uv <https://docs.astral.sh/uv/>`_, then clone the source repository
and sync its locked environment:

.. code-block:: console

   git clone https://github.com/duckrojo/obsastro.git
   cd obsastro
   uv sync

``uv sync`` installs the project into the environment in editable mode. Run
project Python commands there with ``uv run``. For example, from the repository
root:

.. code-block:: console

   uv run python -c "import obsastro; print(obsastro.__file__)"

Build a wheel and source distribution from the repository root with:

.. code-block:: console

   uv build

The distributions are written to ``dist/``. Install a built wheel into an
environment with ``uv pip install dist/obsastro-0.0.1-py3-none-any.whl``.

The import package and project distribution are both named ``obsastro``. This
build configuration does not imply that a release is available on PyPI; use
the repository checkout unless a release source has been independently
confirmed.

Runtime considerations
----------------------

Many workflows query remote services such as NASA's Exoplanet Archive or JPL
Horizons. First requests need network access; successful results may be cached
locally by the application. Plotting examples use Matplotlib. Interactive
``Obsrv`` plots need a GUI-capable Matplotlib backend (the example script uses
TkAgg and therefore needs Tk); non-interactive use should select a backend
suitable for the environment. Solar-system map rendering may download map
data, and movie formats other than GIF can require an external encoder such as
FFmpeg.

Astropy observatory names are resolved through its site registry. If a site
cannot be resolved in a new or offline environment, check the installed
Astropy data and registry configuration before treating it as an
``obsastro`` calculation failure.

Build the documentation locally
-------------------------------

From the repository root, install the documentation requirements into the
project environment and build the HTML site:

.. code-block:: console

   uv sync
   uv pip install -r docs/requirements.txt
   uv run --no-sync python -m sphinx -b html -W --keep-going docs docs/_build/html

Open ``docs/_build/html/index.html`` in a browser. ``uv sync`` can remove
packages not declared in the project environment, so repeat the documentation
requirements installation if needed after syncing.