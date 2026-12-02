import obsastro.exoplanet as oae
import matplotlib
matplotlib.use('TkAgg')

# it is important to assign the following to a variable, otherwise plot will not be interactive due to
# garbage collection of event handler
a = oae.Obsrv("wasp-49 b", timespan=2026, harvard_mirror=True)
