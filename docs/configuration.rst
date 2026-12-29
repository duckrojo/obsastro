Configuration and caches
========================

Configuration files and cache directories are created under the per-user
locations selected by `platformdirs <https://platformdirs.readthedocs.io/>`_.
The project does not require a repository-local configuration file. On first
use, ``config_user`` creates the user configuration directory and initializes
the requested section from a bundled default when one exists.

The bundled sections include:

* ``exoplanet`` — points to a per-user ``transits.txt`` file and an
  exoplanet cache directory.
* ``obsrv`` — cache directory for transit-observing data.
* ``USGSmap`` — cache directory for solar-system map data.

Inspect or update configuration from Python:

.. code-block:: python

   from obsastro import config

   exoplanet_settings = config.config_user("exoplanet")
   print(exoplanet_settings)

   # Update a top-level setting and persist it in the user's TOML file.
   config.config_update_file("exoplanet", "cache_dir", "path/to/cache")

``config_user(section, default=None, read_default=False)`` returns a
dictionary. ``config_update_file(section, key, value)`` persists a setting;
use a dot-separated key for a nested TOML value. Since these functions write
to the current user's configuration area, take care when changing paths or
sharing examples across machines.

The ``AstroCache`` utility supports disk-backed and in-memory caches. Several
network-backed package workflows use disk caches so repeated requests can be
reused. A cached result may be stale relative to a remote service; some calls
provide a force/reload option. Clearing a cache is not required for normal
operation and should only be done when you understand which data will be
re-fetched.

Documentation builds do not call these configuration functions, create user
cache files, or query external astronomy services.