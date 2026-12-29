Orbital phase coverage
======================

``ExoPlanet`` computes observable parts of an orbit over a date range. An
integer ``timespan`` means a calendar year; a date range can also be supplied
as ``"start/end"``. ``shade`` marks the phase interval of interest, with phase
values expressed from 0 to 1.

.. code-block:: python

   from obsastro.exoplanet import ExoPlanet

   planet = ExoPlanet("wasp-76 b", "2025-05-01/2026-04-30", site="ctio")
   planet.plot_phases(shade=[0.17, 0.31], show=True)

The phase workflow first looks for transit ephemeris in the per-user
``exoplanet`` configuration's ``transit_file`` (initialized from the bundled
``transits.txt`` file). If the file does not provide a complete epoch, period,
and duration, it queries the Exoplanet Archive. Resolving a target name and
observatory can also depend on external catalog/site data. An interactive
plotting backend is needed when ``show=True``.

.. figure:: ../_static/workflows/phases-wasp-76b-2025-2026.png
   :alt: Twenty-day crop of WASP-76 b phase coverage from September 23 through October 13, 2025
   :width: 100%

   A 20-day crop of the annual phase-coverage result, zoomed for readability.
   SIMBAD returned HTTP 404 during capture, so the target coordinates were
   taken from the NASA Exoplanet Archive; the example above still uses the
   normal name resolver.