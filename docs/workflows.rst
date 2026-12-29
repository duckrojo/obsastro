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

The function accepts named locations on the body using ``locations`` and can
filter map alternatives with ``detail``. GIF output uses Matplotlib's Pillow
writer; MPEG/MP4 output uses FFmpeg.
