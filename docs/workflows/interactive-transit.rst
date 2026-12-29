Interactive transit view
========================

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

.. figure:: ../_static/workflows/obsrv-wasp-49b-2026.png
   :alt: WASP-49 b yearly transit overview with the September 8, 2026 transit selected
   :width: 100%

   Static capture of the overview and selected-transit detail. SIMBAD returned
   HTTP 504 during capture, so the target coordinates were taken from the
   NASA Exoplanet Archive; the example above still uses the normal name
   resolver.