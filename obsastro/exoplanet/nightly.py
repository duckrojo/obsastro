#
# Copyright (C) 2023 Patricio Rojo
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of version 2 of the GNU General
# Public License as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, write to the Free Software
# Foundation, Inc., 51 Franklin Street, Fifth Floor,
# Boston, MA  02110-1301, USA.
#
# Contributors: Pablo Cañas
#
"""Select and plot exoplanet transit candidates for an observing night."""

from pathlib import Path

from obsastro.api_provider.api_service import ApiResult, ApiService
import numpy as np
import pandas as pd
from typing import Union, Optional, Tuple

import astropy.coordinates as apc
import astropy.time as apt
import astropy.units as u
from astropy.coordinates import GCRS

import matplotlib.pyplot as plt
import matplotlib.axes
from matplotlib import figure
import matplotlib as mpl

from obsastro.cache.cache import AstroCache
from obsastro.definitions import observatories
from obsastro.utils.coordinates import hour_angle_for_altitude

TwoTuple = Tuple[float, float]

__all__ = ['query_full_exoplanet_db', 'Nightly']

exoplanet_cache = AstroCache(max_cache=int(1e12),
                             lifetime=7,
                             verbose= False,
                             force = False,
                             label_on_disk='exoplanet',
                             )


@exoplanet_cache
def query_full_exoplanet_db(query_id: str, force:bool= False):
    """
    Query the NASA Exoplanet Archive for planets with transit ephemerides.

    The query selects planet names, coordinates, orbital periods, transit
    midpoints and durations, discovery facilities, proper motions, and
    magnitudes from the ``pscomppars`` table. Results are cached on disk for
    seven days; ``force=True`` bypasses the cache.

    Args:
        query_id: Identifier included in the cache key. It does not alter the
            remote query.
        force: If true, bypass the cache and query the archive again.

    Returns:
        A pandas DataFrame containing the selected archive columns.

    Raises:
        Exception: If the archive query fails.
    """

    api_service = ApiService(verbose=True)
    result: ApiResult = api_service.query_exoplanet(
            table="pscomppars",
            select="pl_name,ra,dec,pl_orbper,pl_tranmid,disc_facility,pl_trandur,sy_pmra,sy_pmdec,sy_vmag,sy_gmag",
            where="pl_tranmid!=0.0 and pl_orbper!=0.0"
    )
    if result.success:
        return result.data.to_pandas()
    else:
        raise Exception(f"Error querying the exoplanet database: {result.error_message}")


def _choose(dataframe: pd.DataFrame,
            field1: str,
            field2: Union[str, float],
            return_max: bool = True
            ) -> list:
    """Choose the maximum or minimum between two columns or between a column and a scalar"""
    ret = dataframe[field1].copy()
    if isinstance(field2, (int, float)):
        field2 = np.ones(len(ret)) * field2
    else:
        field2 = dataframe[field2]
    two_over_one = dataframe[field1] < field2
    if return_max:
        ret.mask(two_over_one, field2[two_over_one], inplace=True)
    else:
        ret.mask(~two_over_one, field2[~two_over_one], inplace=True)

    return list(ret)


class Nightly:
    """Filter transit candidates and visualize their visibility for one night.

    The figure from the most recent :meth:`plot` call is available as
    :attr:`figure`.
    """

    def __init__(self,
                 observatory="lasilla",
                 altitude_min=25,

                 # observing constraints
                 night_angle=-12,
                 moon_separation_min=10,
                 vmag_min=10,
                 vmag_max=15,

                 # transiting constraints
                 transit_percent_min=0.999,
                 baseline_min=0.2,
                 baseline_max=1,
                 baseline_both=True,

                 # defaults for transits
                 default_duration=2,

                 # DB paprameter
                 force_reload=False,
                 reload_days=7,
                 ):
        """Load transit candidates and configure observing constraints.

        Construction queries the full NASA Exoplanet Archive transit catalog.
        The result is disk-cached for seven days; set ``force_reload`` to
        bypass the cache. ``reload_days`` is accepted for compatibility but is
        currently unused and does not change the cache lifetime.

        Args:
            observatory: An Astropy EarthLocation site name. ``"lasilla"``
                and ``"paranal"`` are recognized aliases for display names;
                other values are passed to Astropy's site registry.
            altitude_min: Minimum target altitude in degrees.
            night_angle: Solar-altitude threshold in degrees used to define
                the night (normally a negative twilight angle).
            moon_separation_min: Minimum target-to-Moon angular separation in
                degrees.
            vmag_min: Strict lower bound for the catalog V magnitude filter.
            vmag_max: Strict upper bound for the catalog V magnitude filter.
            transit_percent_min: Minimum observable fraction of a transit, as
                a fraction from 0 to 1 (the filter uses a strict comparison).
            baseline_min: Minimum baseline on a qualifying side, in hours.
            baseline_max: Maximum baseline requested on either side of a
                transit, in hours.
            baseline_both: Selects the baseline filter's join rule. ``True``
                accepts a candidate when either side meets ``baseline_min``;
                ``False`` requires both sides to meet it.
            default_duration: Duration in hours substituted when the catalog
                has a zero or missing transit duration.
            force_reload: If true, bypass the cached archive result.
            reload_days: Accepted but currently unused; the cache lifetime is
                configured independently as seven days.

        Raises:
            Exception: If the archive query fails.
            astropy.coordinates.UnknownSiteError: If Astropy cannot resolve
                the requested observatory.
        """
        self._sunset = None
        self._sunrise = None
        self.figure = None
        self._sidereal_at_sets = None
        self._moon_coord = None
        self._constraints = {}
        self._observatory = None
        self._observatory_name = None
        self._start_night = None
        self._end_night = None
        self._date = None
        self._civil_midday = None
        self._observatory = None

        self._stage = 0  # processing stage... 0:no filter, 1:pre-ephem filter, 2:post-ephem filter
        self._planets = None
        self._planets_after_pre_filter = None

        # create Dataframe and update missing magnitude
        # TODO: Check the type of the return parameters!!!
        planets = query_full_exoplanet_db("Full exoplanet database. This text is only for the cache's hashing",
                                          force=force_reload)
        no_filter_data = planets['sy_vmag'] == 0
        planets.loc[:, 'sy_vmag'] = planets['sy_vmag'].where(~no_filter_data, other=planets['sy_gmag'][no_filter_data])
        self._planets_all = planets

        self.observatory(observatory)
        self.constraints(altitude_min=altitude_min,
                         night_angle=night_angle,
                         moon_separation_min=moon_separation_min,
                         vmag_min=vmag_min,
                         vmag_max=vmag_max,
                         transit_percent_min=transit_percent_min,
                         baseline_max=baseline_max,
                         baseline_min=baseline_min,
                         baseline_both=baseline_both,
                         default_duration=default_duration,
                         )

    #################################
    #
    # DEFINE PARAMETERS

    def observatory(self,
                    observatory):
        """Set the observatory and reset the working candidate table.

        The supplied name is passed to Astropy's EarthLocation site registry.
        The aliases ``"lasilla"`` and ``"paranal"`` are displayed as La Silla
        and Paranal, respectively. Selecting a site restores the complete
        downloaded candidate table and resets the filter stage.

        Args:
            observatory: Astropy site name or one of the recognized aliases.
        """
        if observatory in observatories:
            self._observatory_name = observatories[observatory][0]
            if len(observatories[observatory]) > 1:
                if len(observatories[observatory]) == 3:  # if no height info
                    observatories[observatory].append(0)
                self._observatory = apc.EarthLocation(*observatories[observatory][1:])
            else:
                self._observatory = apc.EarthLocation.of_site(observatory)
        else:
            self._observatory_name = observatory
            self._observatory = apc.EarthLocation.of_site(observatory)
        self._planets = self._planets_all.copy()
        self._stage = 0

    def constraints(self,
                    # observatory parameters
                    altitude_min=None,
                    # observing constraints
                    night_angle=None, moon_separation_min=None,
                    vmag_min=None, vmag_max=None,
                    # transiting constraints
                    transit_percent_min=None,
                    baseline_min=None, baseline_max=None, baseline_both=None,
                    default_duration=None,
                    ):
        """Replace the stored transit and observing constraints.

        This method replaces the full constraint dictionary: omitted
        arguments are stored as ``None`` rather than retaining their previous
        values. It updates the filter stage when supplied values affect an
        earlier filtering stage, but does not itself run the filters; call
        :meth:`plot` to recompute and display candidates for a date.

        Args:
            altitude_min: Minimum target altitude, in degrees.
            night_angle: Solar-altitude threshold defining the night, in
                degrees.
            moon_separation_min: Minimum angular distance from the Moon, in
                degrees.
            vmag_min: Strict lower bound for catalog V magnitude.
            vmag_max: Strict upper bound for catalog V magnitude.
            transit_percent_min: Minimum observable transit fraction from 0
                to 1; the implementation compares strictly greater than this
                value.
            baseline_min: Minimum baseline, in hours.
            baseline_max: Maximum baseline requested around the transit, in
                hours.
            baseline_both: If true, the baseline filter accepts either side;
                if false, both sides must meet ``baseline_min``.
            default_duration: Fallback transit duration, in hours.
        """

        # check if any of the new constraints affect the pre-ephemeris filter
        if self._stage > 0 and (night_angle is not None or
                                vmag_min is not None or
                                vmag_max is not None or
                                default_duration is not None):
            self._stage = 0

        # check if any of the new constraints affect the post-ephemeris filter
        if self._stage > 1 and (altitude_min is not None or
                                moon_separation_min is not None or
                                transit_percent_min is not None or
                                baseline_max is not None or
                                baseline_min is not None or
                                baseline_both is not None):
            self._stage = 1

        self._constraints = {"altitude_min": altitude_min,

                             # observing constraints
                             "night_angle": night_angle,
                             "moon_separation_min": moon_separation_min,
                             "vmag_min": vmag_min,
                             "vmag_max": vmag_max,

                             # transiting constraints
                             "transit_percent_min": transit_percent_min,
                             "baseline_min": baseline_min,
                             "baseline_max": baseline_max,
                             'baseline_both': baseline_both,

                             # transit defaults
                             "default_duration": default_duration,
                             }

    def set_date(self, date,
                 n_points=1440,  # 30sec precision
                 equinox_db='J2000'):
        """Prepare night boundaries, Moon position, and candidate ephemerides.

        This must be called before :meth:`apply_filters_needed`; :meth:`plot`
        calls it automatically. Passing ``None`` is a no-op. The method
        prepares state for the requested date and does not return a value.

        Args:
            date: Date accepted by ``astropy.time.Time``.
            n_points: Number of samples used to locate solar twilight and
                sunrise/sunset over the date.
            equinox_db: Equinox passed to Astropy when constructing the
                catalog coordinates.
        """
        if date is None:
            return

        self._date = date
        self._civil_midday = apt.Time(date) + 12 * u.hour - (int(self._observatory.lon.degree / 15)) * u.hour
        the_day = self._civil_midday + np.linspace(0, 24, n_points) * u.hour
        sun_alt = np.array(apc.get_body("sun", the_day).transform_to(apc.AltAz(obstime=the_day, location=self._observatory)
                                                             ).alt.degree)

        above = list(sun_alt > self._constraints['night_angle'])
        start_night_idx = above.index(False)
        self._start_night = the_day[start_night_idx]
        self._end_night = the_day[above.index(True, start_night_idx + 1)]

        sunset_idx = np.where(sun_alt < 0)[0][0]
        self._sunrise = the_day[np.where(sun_alt[sunset_idx + 2:] > 0)[0][0] + sunset_idx + 2]
        self._sunset = the_day[sunset_idx]

        self._moon_coord = apc.get_body("moon", self._civil_midday + 12 * u.hour, location=self._observatory)
        times_at_lims = apt.Time([self._start_night, self._end_night])
        self._sidereal_at_sets = times_at_lims.sidereal_time('apparent', self._observatory).hourangle

        # update database values
        planets = self._planets
        closest_transit_n = (((self._civil_midday.jd + 0.5 - planets['pl_tranmid']) /
                              planets['pl_orbper']) + 0.5).astype('int')
        planets['closest_transit'] = planets['pl_tranmid'] + closest_transit_n * planets['pl_orbper']
        planets['pl_trandur'] = planets['pl_trandur'].mask(planets['pl_trandur'] == 0.0,
                                                                 other=self._constraints['default_duration'])
        planets['transit_i'] = planets['closest_transit'] - (planets['pl_trandur'] / 48)
        planets['transit_f'] = planets['closest_transit'] + (planets['pl_trandur'] / 48)

        planets.fillna({'pl_trandur': self._constraints['default_duration'],
                              'sy_pmra': 0, 'sy_pmdec':0},
                             inplace=True)

        pm_right_ascension = u.Quantity(planets['sy_pmra'], unit=u.mas / u.yr)
        pm_declination = u.Quantity(planets['sy_pmdec'], unit=u.mas / u.yr)
        coords = apc.SkyCoord(u.Quantity(planets['ra'], unit=u.deg),
                              u.Quantity(planets['dec'], unit=u.deg),
                              frame='icrs', pm_ra_cosdec=pm_right_ascension, pm_dec=pm_declination,
                              equinox=equinox_db)
        planets['star_coords'] = coords
        coords = coords.transform_to(GCRS(obstime=self._moon_coord.obstime,
                                          obsgeoloc=self._moon_coord.obsgeoloc,
                                          obsgeovel=self._moon_coord.obsgeovel,
                                          )
                                     )
        planets['moon_separation'] = np.array(self._moon_coord.separation(coords))
        self._planets = planets.copy()

        self._stage = 0

    ################################
    #
    # COMPUTATIONS

    def _rank_events(self):
        planets = self._planets.copy()
        planets.loc[:, 'rank'] = 10
        self._planets = planets.copy()

    def _hour_angle_for_altitude(self, skycoord, altitude):
        if isinstance(altitude, u.Quantity):
            altitude = altitude.to(u.degree).value

        return hour_angle_for_altitude(skycoord.dec.radian, self._observatory.lat.radian, altitude)

    def _ephemeris(self):
        planets = self._planets.copy()

        skycoords = apc.SkyCoord(list(planets['star_coords']))
        hour_angle_sets = self._hour_angle_for_altitude(skycoords, self._constraints['altitude_min'])
        # the following is for not filtering circumpolar stars
        hour_angle_sets[np.isnan(hour_angle_sets)] = 13 * u.hourangle

        delta_ra = skycoords.ra.hourangle - self._sidereal_at_sets[0]
        delta_ra[delta_ra < -12] += 24
        planets['starrise'] = (self._start_night + (delta_ra - hour_angle_sets.value)*u.sday/24).jd
        planets['starset'] = (self._start_night + (delta_ra + hour_angle_sets.value)*u.sday/24).jd

        planets['start_observation'] = planets['transit_i'] - self._constraints['baseline_max']/24
        planets['start_observation'] = _choose(planets, 'start_observation', self._start_night.jd, return_max=True)
        planets['start_observation'] = _choose(planets, 'start_observation', 'starrise', return_max=True)
        planets['end_observation'] = planets['transit_f'] + self._constraints['baseline_max']/24
        planets['end_observation'] = _choose(planets, 'end_observation', self._end_night.jd, return_max=False)
        planets['end_observation'] = _choose(planets, 'end_observation', 'starset', return_max=False)

        self._planets = planets.copy()

    # ###############################
    #
    # FILTERING

    def apply_filters_needed(self):
        """Run any pending candidate filters for the date set by :meth:`set_date`.

        Pre-ephemeris filters run before position-dependent filters, and the
        candidate table is updated in place. Call :meth:`set_date` first; this
        method does not return the table.
        """
        if self._stage == 0:
            self._filter_pre_ephemeris()
            self._ephemeris()
            self._planets_after_pre_filter = self._planets.copy()
            self._filter_post_ephemeris()

        if self._stage == 1:
            self._planets = self._planets_after_pre_filter.copy()
            self._filter_post_ephemeris()

        self._rank_events()

        self._stage = 2

    def _filter_post_ephemeris(self):
        """Filters to be applied that depend on stellar ephemeris for epoch"""
        self._transit_percent_altitude_filter()
        self._baseline_filter()
        self._moon_separation_filter()

    def _filter_pre_ephemeris(self):
        """Filters to be applied that do not depend on stellar ephemeris"""
        self._closest_transit_filter()
        self._vmag_filter()
        self._transit_percent_twilight_filter()
        self._max_altitude_filter()
        self._altitude_at_night_filter()

    def _altitude_at_night_filter(self) -> None:

        """Filters out those that never reach the minimum altitude during the night"""
        planets = self._planets
        night_length = (self._end_night - self._start_night).to(u.hour).value
        times_at_lims = apt.Time([self._start_night, self._end_night])
        planet_hour_angle = planets['ra']/15 - self._sidereal_at_sets[0]
        planet_hour_angle[planet_hour_angle < 0] += 24

        # Any star whose max altitude is reached during the night is a possible observation, otherwise they need
        # to be checked whether the min altitude is reached at sunset or sunrise. If so, upgrade them into possible.
        # Any other (reaching max altitude during daytime) is out
        stars_with_possibility = np.array(planet_hour_angle > night_length)
        to_be_checked = ~stars_with_possibility
        frame_with_uncertain = apc.AltAz(obstime=times_at_lims, location=self._observatory)
        star_coords = list(planets[to_be_checked]['star_coords'])
        night_start_altitude_of_uncertain = apc.SkyCoord(star_coords,
                                                         ).transform_to(frame_with_uncertain[0]).alt.degree
        night_end_altitude_of_uncertain = apc.SkyCoord(star_coords,
                                                       ).transform_to(frame_with_uncertain[1]).alt.degree
        possible = ((night_start_altitude_of_uncertain > self._constraints['altitude_min']) +
                    (night_end_altitude_of_uncertain > self._constraints['altitude_min']))

        stars_with_possibility[to_be_checked] = possible

        self._planets = planets[stars_with_possibility].copy()

    def _max_altitude_filter(self):
        """Filters out stars that never reach the minimum altitude"""
        latitude = self._observatory.lat.degree
        self._planets = self._planets[90 - np.abs(latitude - self._planets['dec']) > self._constraints['altitude_min']]

    def _baseline_filter(self):
        """Filter for enough baseline time, either in one or both sides"""
        planets = self._planets
        planets['delta_i_baseline'] = planets['transit_i'] - planets['start_observation']
        planets['delta_f_baseline'] = planets['end_observation'] - planets['transit_f']

        self._planets = planets.query(f'delta_i_baseline>@self._constraints["baseline_min"]/24'
                                      f' {"or" if self._constraints["baseline_both"] else "and"} '
                                      f'delta_f_baseline>@self._constraints["baseline_min"]/24'
                                      ).copy()

    def _closest_transit_filter(self):
        delta_transit_jd = self._planets['closest_transit'] - (self._civil_midday.jd + 0.5)
        self._planets = self._planets[np.abs(delta_transit_jd) <= 0.5]

    def _moon_separation_filter(self):
        self._planets = self._planets.query('moon_separation > @self._constraints["moon_separation_min"]'
                                            )

    def _vmag_filter(self):
        self._planets = self._planets.query('sy_vmag > @self._constraints["vmag_min"] and '
                                            'sy_vmag < @self._constraints["vmag_max"]'
                                            )

    def _transit_percent_twilight_filter(self):
        """filter for enough observable transit, considering only twilight"""
        planets = self._planets.copy()

        planets.query('transit_i < @self._end_night.jd', inplace=True)
        planets.query('transit_f > @self._start_night.jd', inplace=True)

        planets['transit_i_twi'] = _choose(planets, 'transit_i', self._start_night.jd, return_max=True)
        planets['transit_f_twi'] = _choose(planets, 'transit_f', self._end_night.jd, return_max=False)
        planets['transit_twilight_percent'] = (planets['transit_f_twi'] -
                                               planets['transit_i_twi']) / (planets['pl_trandur'] / 24)

        planets.query('transit_twilight_percent > @self._constraints["transit_percent_min"]',
                      inplace=True)
        self._planets = planets.copy()

    def _transit_percent_altitude_filter(self):
        """filter for enough observable transit, considering altitude and twilight"""
        planets = self._planets.copy()

        planets.query('transit_i < end_observation', inplace=True)
        planets.query('transit_f > start_observation', inplace=True)

        planets['transit_i_obs'] = _choose(planets.copy(), 'transit_i', 'start_observation', return_max=True)
        planets['transit_f_obs'] = _choose(planets.copy(), 'transit_f', 'end_observation', return_max=False)
        planets['transit_observable_ratio'] = (planets['transit_f_obs'] -
                                               planets['transit_i_obs']) / (planets['pl_trandur'] / 24)

        self._planets = planets.query('transit_observable_ratio > @self._constraints["transit_percent_min"]'
                                      ).copy()

    ############################
    #
    # PLOTTING

    def plot(self, date,
             precision: int = 150,
             extend: bool = True,
             altitude_separation: float = 60,
             ax: Union[matplotlib.axes.Axes, figure.Figure, int] = None,
             mark_ra: Optional[TwoTuple] = None,
             colorbar: bool = False,    # todo: enable this once rank is working
             save_dir: str = None,
             ):
        """
        Plot the target-altitude tracks and transit windows for one night.

        A new Matplotlib figure and axes are always created. The ``ax``
        argument is currently ignored. The date is stored on the instance,
        candidate filters are recomputed, and the figure is available as
        :attr:`figure` for subsequent display or saving.

        Args:
            date: Night date accepted by ``astropy.time.Time``. When
                ``save_dir`` is used, this must be a string.
            precision: Number of points sampled along each target's visible
                track.
            extend: If true, shade each target's full observable track in
                addition to its transit and baseline intervals.
            altitude_separation: Vertical offset in degrees between target
                tracks in the plot.
            ax: Accepted for compatibility, but currently ignored; a new
                axes is created regardless.
            mark_ra: Optional pair of hour values to shade on the top
                apparent-sidereal-time axis.
            colorbar: Whether to add the candidate-rank colorbar.
            save_dir: Optional existing directory in which to save the plot as
                ``<date>.png``. The directory is not created automatically.

        Returns:
            This ``Nightly`` instance, allowing calls to be chained.

        Raises:
            ValueError: If ``date`` is not specified.
        """
        self._planets = self._planets_all.copy()
        self.set_date(date)
        if not self._date:
            raise ValueError("No date specified for calculation")

        self.apply_filters_needed()
        filtered_planets = self._planets.sort_values('transit_i', axis=0)

        f = plt.figure(figsize=(10, 15))
        # 1. Main Title (bold, slightly larger, pushed near the top)
        f.suptitle(
            f"Planetary Transits at {self._observatory_name} Observatory",
            fontsize=15,
            fontweight="bold",
            y=0.96,  # Vertical position in figure coordinates (0 to 1)
        )

        # 2. Subtitle (regular weight, slightly smaller, placed just below suptitle)
        f.text(
            0.5,  # Horizontal center
            0.94,  # Vertical position just under suptitle
            f"Night after local {self._date} | Transit visibility with {self._constraints['baseline_max']}h "
            f"baseline & {self._constraints['altitude_min']}$^{{\\circ}}$ minimum elevation",
            ha="center",
            va="top",
            fontsize=11,
            color="#333333",
        )

        # 3. Adjust figure margins so the top x-axis label ("LAST") doesn't collide with the subtitle
        #    and left margin accommodates long names like "EPIC 220674823 b"
        f.subplots_adjust(
            top=0.89,  # Leave room for suptitle + subtitle + top x-axis
            bottom=0.05,  # Leave room for bottom x-axis + legend
            left=0.14,  # Prevent clipping y-axis target labels
            right=0.9,
        )

        ax = f.add_subplot(111)

        self.figure = f
        cum_altitude = 0  # cumulative offset
        cmap = mpl.cm.get_cmap(name='OrRd')
        grade_norm = mpl.colors.Normalize(vmin=0, vmax=10)
        scalar_mappable = mpl.cm.ScalarMappable(norm=grade_norm, cmap=cmap)

        for index, info in filtered_planets.iterrows():
            transit_time = apt.Time(info['starrise'], format='jd', scale='utc') \
                           + np.linspace(0, (info['starset'] - info['starrise']) * 24,
                                         precision) * u.hour
            local_frame = apc.AltAz(obstime=transit_time, location=self._observatory)

            altitudes = (info['star_coords'].transform_to(local_frame).alt.degree
                         - self._constraints['altitude_min'] + cum_altitude)
            jd = transit_time.jd

            transit_i_index = np.argmin(np.abs(jd - info['transit_i']))
            transit_f_index = np.argmin(np.abs(jd - info['transit_f']))
            baseline_i_index = np.argmin(np.abs(jd - (info['transit_i'] - self._constraints['baseline_max']/24)))
            baseline_f_index = np.argmin(np.abs(jd - (info['transit_f'] + self._constraints['baseline_max']/24)))

            if extend:
                ax.fill_between(jd, altitudes, cum_altitude, color='lightblue', alpha=0.5)

            ax.fill_between(jd[transit_i_index:transit_f_index], altitudes[transit_i_index:transit_f_index],
                            cum_altitude, color=cmap(info['rank']/10), alpha=0.8)
            if baseline_i_index < transit_i_index:
                ax.fill_between(jd[baseline_i_index:transit_i_index], altitudes[baseline_i_index:transit_i_index],
                                cum_altitude, color='#234E9B', alpha=0.8)
            if baseline_f_index > transit_f_index:
                ax.fill_between(jd[transit_f_index:baseline_f_index], altitudes[transit_f_index:baseline_f_index],
                                cum_altitude, color='#234E9B', alpha=0.8)

            if info['transit_observable_ratio'] < 0.99999:
                middle_index = (transit_i_index + transit_f_index)//2
                ax.text(jd[middle_index], cum_altitude,
                        f"{100 * info['transit_observable_ratio']:.0f}%",
                        fontsize=9, color='goldenrod', ha="center")
            ax.text(jd[baseline_f_index], cum_altitude,
                    s=f"{transit_time[baseline_f_index].iso[11:16]}",
                    fontsize=9)
            ax.text(self._sunset.jd - 0.015, cum_altitude + altitude_separation//2,
                    s=f"{info['pl_orbper']:.1f}d\n{info['moon_separation']:.0f}$^\\circ$",
                    fontsize=9, ha='left')
            ax.text(self._sunset.jd - 0.015, cum_altitude + altitude_separation//2,
                    s=f"$P=$\n$\\Delta L=$",
                    fontsize=9, ha='right')
            ax.text(jd[baseline_i_index], cum_altitude,
                    s=transit_time[baseline_i_index].iso[11:16],
                    fontsize=9, ha='right')

            cum_altitude += altitude_separation

        ax.text(self._sunset.jd - 0.015, cum_altitude + altitude_separation // 3,
                s=f"$P=$\n$\\Delta L=$",
                fontsize=9, ha='right')
        ax.text(self._sunset.jd - 0.015, cum_altitude + altitude_separation//3,
                s=f"\nOrbital period\nLunar separation",
                fontsize=9, ha='left')

        if colorbar:
            cax = f.add_axes([0.18, 0.55, 0.06, 0.3])
            f.colorbar(mappable=scalar_mappable, ticks=[0, 5, 10],
                       cax=cax, orientation='vertical', shrink=0.5,
                       )

        ax.set_xlabel(f'All times are UTC', fontsize=13, labelpad=-15,
                      bbox=dict(
                                boxstyle="round,pad=0.3",
                                facecolor="white",
                                edgecolor="black",
                                linewidth=1.0,
                               )
                      )
        delta_night = self._end_night.jd - self._start_night.jd
        ticks = [self._sunset.jd,
                 self._start_night.jd, self._end_night.jd,
                 self._sunrise.jd,
                 ]
        plot_xlims = [self._start_night.jd - 0.25 * delta_night,
                      self._end_night.jd + 0.2 * delta_night]
        ax.set_xticks(ticks)
        na = self._constraints['night_angle']
        twilight = 'Civil' if na == -6 else 'Nautical' if na == -12 else 'Astronomical' if na == -18 else str(na)+r"$^{\circ}$"
        ax.set_xticklabels(["",
                            str(self._start_night.value)[5:-7] + f"\n{twilight} Dusk",
                            str(self._end_night.value)[5:-7] + f"\n{twilight} Dawn",
                            ""])

        ax.axvline(ticks[1], color='grey', linestyle='--', alpha=0.5, zorder=-1)
        ax.axvline(ticks[2], color='grey', linestyle='--', alpha=0.5, zorder=-1)
        ax.axvspan(0, ticks[0], color='mistyrose', alpha=0.5, zorder=-1)
        ax.axvspan(ticks[3], plot_xlims[1], color='mistyrose', alpha=0.5, zorder=-1)

        ax.set_yticks(altitude_separation*np.arange(len(self._planets)+1))
        label_name = pd.concat([filtered_planets['pl_name'],
                                pd.Series(["Planet's Name"])], ignore_index=True)
        label_dec = pd.concat([filtered_planets['dec'].round(2).astype(str),
                               pd.Series(["Declination"])], ignore_index=True)
        label_mag = pd.concat([filtered_planets['sy_vmag'].round(2).astype(str),
                               pd.Series(["Magnitude"])], ignore_index=True)
        ax.set_yticklabels(r"$\mathbf{" +
                           label_name +
                           f"}}$\n$\\delta=$" +
                           label_dec +
                           "\n$M_V=$" +
                           label_mag,
                           fontdict={'fontsize': 10}
                           )
        ax.set_xlim(plot_xlims)
        plt.setp(ax.yaxis.get_majorticklabels(), rotation=5, va="bottom")
        ax.grid(visible=True, axis="y")
        ax2 = ax.twiny()
        lims = apt.Time(ax.get_xlim(), format='jd').sidereal_time("apparent", self._observatory).value
        if lims[1] < lims[0]:
            lims[1] += 24
        ax2.set_xlim(lims)
        ax2.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"{x % 24:g}$^h$"))
        ax2.set_xlabel("Local Apparent Sidereal Time (LAST)")

        if mark_ra is not None:
            ax2.axvspan(mark_ra[0], mark_ra[1], alpha=0.2, color='gray')

        if save_dir is not None:
            self.savefig(Path(save_dir)/(date+".png"))

        return self

    def __getitem__(self, item):
        """Return the current candidate rows for a planet name.

        Args:
            item: Planet name as it appears in the archive's ``pl_name``
                column.

        Returns:
            A pandas DataFrame containing matching candidate rows.

        Raises:
            ValueError: If the name is absent from the current candidate
                table.
        """
        if item not in self._planets['pl_name']:
            raise ValueError(f"Name '{item} not found in remaining dataset")
        return self._planets.loc[self._planets['pl_name'] == item]

    def show(self):
        """Display the figure from the most recent :meth:`plot` call.

        Call :meth:`plot` first to create :attr:`figure`.
        """
        self.figure.show()

    def savefig(self, filename):
        """Save the figure from the most recent :meth:`plot` call.

        Args:
            filename: Destination path accepted by Matplotlib's
                ``Figure.savefig``.

        Call :meth:`plot` first to create :attr:`figure`.
        """
        self.figure.savefig(filename)


if __name__ == '__main__':
    a = Nightly("lasilla")
    a.plot("2023-11-21",
           mark_ra=(8, 15),  # Highlighting a RA range can help identify TESS targets, among others
           )
