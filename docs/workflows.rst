Example workflows
=================

Exoplanet transit planning for a night
--------------------------------------

``Nightly`` queries the exoplanet database when it is initialized, filters
transits against the selected observatory and observing constraints, and can
plot the remaining candidates. This workflow needs network access on a cache
miss and a working Matplotlib backend.

.. code-block:: python

   from obsastro.exoplanet import Nightly

   night = Nightly(observatory="lasilla")
   night.plot("2026-11-27")
   night.savefig("nightly.png")

The constructor accepts observing constraints such as minimum altitude,
twilight angle, Moon separation, target magnitudes, and transit coverage. Its
defaults are defined by ``Nightly`` in ``obsastro.exoplanet.nightly``.
The generated :doc:`Nightly API reference
<autoapi/obsastro/exoplanet/nightly/index>` documents the class parameters and
public methods.

.. figure:: _static/workflows/nightly-2026-11-27.png
   :alt: Nightly transit visibility chart for La Silla on 2026-11-27
   :width: 650 px

   Captured ``Nightly`` output for the documented observatory and date. The
   candidate list and plotted values can change as the source catalog is
   updated.

Interactive transit view
------------------------

``Obsrv`` displays an interactive overview and a detailed plot for a selected
transit. Keep the instance in a variable while the window is open so its event
handlers remain alive. The optional backend selection must happen before
importing ``obsastro.exoplanet`` or ``matplotlib.pyplot``.

.. code-block:: python

   import matplotlib
   matplotlib.use("TkAgg")  # Requires Tk; choose another GUI backend if needed.

   from obsastro.exoplanet import Obsrv

   view = Obsrv("wasp-49 b", timespan=2026, site="lasilla",
                harvard_mirror=True)

Construction queries transit and coordinate data, so network and service
availability matter. For a non-interactive or headless environment, use a
non-interactive plotting backend or another workflow.

.. figure:: _static/workflows/obsrv-wasp-49b-2026.png
   :alt: WASP-49 b yearly transit overview with the September 8, 2026 transit selected
   :width: 100%

   Static capture of the overview and selected-transit detail. SIMBAD returned
   HTTP 504 during capture, so the target coordinates were taken from the
   NASA Exoplanet Archive; the example above still uses the normal name
   resolver.

Orbital phase coverage
----------------------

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

.. figure:: _static/workflows/phases-wasp-76b-2025-2026.png
   :alt: Twenty-day crop of WASP-76 b phase coverage from September 23 through October 13, 2025
   :width: 100%

   A 20-day crop of the annual phase-coverage result, zoomed for readability.
   SIMBAD returned HTTP 404 during capture, so the target coordinates were
   taken from the NASA Exoplanet Archive; the example above still uses the
   normal name resolver.

JPL Horizons ephemerides
------------------------

``HorizonsInterface.path_from_jpl`` is a convenience method for requesting a
body's ephemeris from JPL Horizons for a named observatory and one or more
Astropy times. The request is remote; allow network access and expect service
availability to affect the result.

.. code-block:: python

   from astropy.time import Time
   from obsastro.solar_system.horizons import HorizonsInterface

   ephemeris = HorizonsInterface.path_from_jpl(
       "mars", "lasilla", Time(["2026-07-26", "2026-07-27"])
   )
   coordinates = ephemeris["skycoord"]
   print(coordinates.to_string("hmsdms"))

Captured console output:

.. code-block:: text

   ['05h10m30.97s +22d57m42.5s', '05h13m27.93s +23d01m53s']

The lower-level ``jpl_body_from_str``, ``jpl_times_from_time``, and
``jpl_observer_from_location`` helpers can be combined with ``read_jpl`` when
you need to customize a request.

Solar-system body maps
----------------------

``body_map`` draws a static view for one time or creates an animation for an
array of times. The example below requests two frames and saves a GIF. Map
assets and ephemerides can require network access; cached data may be reused
on later runs.

.. code-block:: python

   from astropy.time import Time
   from obsastro.solar_system.map import body_map

   times = Time(["2026-07-26", "2026-07-27"])
   body_map("mars", "lasilla", times, filename="mars.gif")

.. figure:: _static/workflows/body-map-mars-2026.gif
   :alt: Two-frame Mars body-map animation for 2026-07-26 and 2026-07-27
   :width: 500 px

   Captured two-frame animation from the documented dates and location. The
   map selection and ephemeris values can vary when remote data are updated.

The function accepts named locations on the body using ``locations`` and can
filter map alternatives with ``detail``. GIF output uses Matplotlib's Pillow
writer; MPEG/MP4 output uses FFmpeg.
