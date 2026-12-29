# obsastro

Tools for planning and visualizing astronomical observations, including exoplanet
transits and solar-system ephemerides.

The Python import package is `obsastro`. To use the current source checkout, see
the [installation guide](docs/installation.rst).
The project metadata currently names the distribution `procastro`; this README
does not assume that a package with either name is published on PyPI.

## Getting started

The project requires Python 3.13 or newer. From a clone of this repository, use
`uv sync` to create the locked development environment. The
[workflow guide](docs/workflows.rst) has examples for transit planning and JPL
Horizons queries, including their network and plotting requirements.

## Documentation

Read the [guides](docs/index.rst) for installation, configuration, example
workflows, and an overview of the public API. The documentation is configured
for deployment to Read the Docs; the installation guide also explains how to
build it locally.