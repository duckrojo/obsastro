Solar-system body maps
======================

``body_map`` draws a static view for one time or creates an animation for an
array of times. The example below requests two frames and saves a GIF. Map
assets and ephemerides can require network access; cached data may be reused
on later runs.

.. code-block:: python

   from astropy.time import Time
   from obsastro.solar_system.map import body_map

   times = Time(["2026-07-26", "2026-07-27"])
   body_map("mars", "lasilla", times, filename="mars.gif")

.. figure:: ../_static/workflows/body-map-mars-2026.gif
   :alt: Two-frame Mars body-map animation for 2026-07-26 and 2026-07-27
   :width: 500 px

   Captured two-frame animation from the documented dates and location. The
   map selection and ephemeris values can vary when remote data are updated.

The function accepts named locations on the body using ``locations`` and can
filter map alternatives with ``detail``. GIF output uses Matplotlib's Pillow
writer; MPEG/MP4 output uses FFmpeg.