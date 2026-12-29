JPL Horizons ephemerides
========================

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