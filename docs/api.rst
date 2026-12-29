API overview
============

This overview is maintained manually. The detailed Nightly reference is
generated from source docstrings by static parsing, so the Sphinx build does
not import application modules or initialize caches.

Exoplanet tools
---------------

``obsastro.exoplanet`` exposes the principal exoplanet workflow classes:

* ``Nightly`` — query and plot transit candidates for an observatory and
  observing date. See the generated :doc:`Nightly API reference
  <autoapi/obsastro/exoplanet/nightly/index>` for constructor options,
  constraints, and public methods.
* ``Obsrv`` — interactive transit and airmass visualization for a target.
  It accepts target/time/site options and additional options documented in
  ``obsastro.exoplanet.obsrv``.
* ``ExoPlanet`` — compute daily visibility and orbital phase coverage for a
  target across a date range. Use ``plot_phases`` to draw the result.
* ``query_full_exoplanet_db(query_id, force=False)`` — query the exoplanet
  archive and return a pandas DataFrame; ``query_id`` is used for cache
  hashing.

.. toctree::
   :hidden:

   autoapi/obsastro/exoplanet/nightly/index

Solar-system tools
------------------

* ``obsastro.solar_system.horizons.HorizonsInterface.read_jpl(specification)``
  fetches and parses a JPL Horizons request into an Astropy table.
* ``HorizonsInterface.path_from_jpl(body, observer, times)`` makes a path
  request and adds a ``skycoord`` column to the result.
* ``obsastro.solar_system.map.body_map(body, observer, time, ...)`` draws a
  static map or saves an animation when ``time`` is an array.

These operations may request remote Horizons or map data. Their cache and
network requirements are described in :doc:`configuration` and
:doc:`workflows`.

Configuration and lower-level services
---------------------------------------

``obsastro.config`` exports ``config_user``, ``config_save``, and
``config_update_file`` for user configuration. ``obsastro.api_provider``
contains the lower-level ``ApiService``/``ApiResult`` abstractions and
provider exceptions used by application workflows.
``obsastro.cache.cache.AstroCache`` supports disk-backed or in-memory caching.

The package root ``obsastro`` currently has no convenience re-exports; import
the APIs from the module paths shown above.