Exoplanet transit planning for a night
======================================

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
<../autoapi/obsastro/exoplanet/nightly/index>` documents the class parameters
and public methods.

.. figure:: ../_static/workflows/nightly-2026-11-27.png
   :alt: Nightly transit visibility chart for La Silla on 2026-11-27
   :width: 650 px

   Captured ``Nightly`` output for the documented observatory and date. The
   candidate list and plotted values can change as the source catalog is
   updated.