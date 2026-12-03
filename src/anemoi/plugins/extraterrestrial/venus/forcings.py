# SPDX-FileCopyrightText: 2026 Anemoi contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Venus forcings source for anemoi-datasets (ALERA-V grid).

Computes solar forcings on the ALERA-V Gaussian grid (128 x 64, ascending
latitudes, longitudes 0 to 357.1875 degrees east, the grid of
`anemoi.plugins.extraterrestrial.venus.catalogue`).  Two geometries are
offered and the user chooses by parameter name.

Model geometry (what AFES-Venus / ALERA-V actually uses)
--------------------------------------------------------
The model has no seasons: the sub-solar point stays on the equator, the
Sun-Venus distance is fixed, and the sub-solar longitude moves westward with
a solar day of 117.007 Earth days.  The phase was read from the ALEDAS-V
source code (observation preparation script, Zenodo 10.5281/zenodo.23386505)::

    lon_ss(h) = ((15.5 - (h + 16) / 21.93877551020408) * 2.8125) mod 360

with ``h`` the hours since 2018-09-01T00:00Z and ``lon_ss`` in degrees east in
the model (= data) longitude.  This gives 41.543 degrees east at
2018-09-01T00Z and 40.774 degrees east at 06Z.  The formula extrapolates
linearly to any date.  Local time is ``LT = (12 + (lon - lon_ss) / 15) mod 24``
Venus hours (east of the Sun is afternoon, because the Sun moves west).

Real orbit (real Venus, for reference or for models with seasons)
-----------------------------------------------------------------
The solar longitude ``Ls``, the Sun-Venus distance and the sub-solar latitude
come from Standish's J2000 mean elements of Venus (valid 1800-2050) and the IAU
2015 pole of Venus, checked against JPL Horizons to about 0.01 degrees in
sub-solar latitude and 1e-5 AU in distance.  ``Ls = 0`` when the Sun crosses
the Venus equator northwards; ``Ls = 90`` at the northern maximum of the
sub-solar latitude (about +2.64 degrees).  The AFES-Venus model has none of
this, so these parameters describe the real planet, not the model forcing.

Supported parameters
--------------------
==========================  ===================================================
Parameter                   Description
==========================  ===================================================
``cos_local_time``          cos(2 pi LT / 24), model local time
``sin_local_time``          sin(2 pi LT / 24), model local time
``insolation``              top-of-atmosphere flux (W m-2), model geometry:
                            ``S0 max(0, cos(lat) cos(lon - lon_ss))`` with
                            ``S0 = 1361 / 0.7233**2`` (about 2601 W m-2)
``cos_solar_longitude``     cos(Ls), real orbit
``sin_solar_longitude``     sin(Ls), real orbit
``insolation_orbital``      top-of-atmosphere flux (W m-2) with the real
                            sub-solar latitude ``dec`` and distance ``r`` (AU):
                            ``1361 / r**2 * max(0, sin(lat) sin(dec) +
                            cos(lat) cos(dec) cos(lon - lon_ss))``.  The hour
                            angle still uses the MODEL ``lon_ss``, so the day
                            and night pattern matches the ALERA-V fields.
==========================  ===================================================

Example YAML
------------
::

    input:
      join:
        - alerav:
            param: [t, u, v, sp]
        - venus_forcings:
            param:
              - cos_local_time
              - sin_local_time
              - insolation

With an ``alerav`` member list, pass the source as ``template`` so that the
forcings are repeated for every member::

    input:
      join:
        - alerav:
            member: [1, 2, 3]
            param: [t, sp]
        - venus_forcings:
            template: ${input.join.0.alerav}
            param: [cos_local_time, insolation]
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

import numpy as np
from anemoi.datasets.create.source import Source
from anemoi.datasets.create.types import DateList

from anemoi.plugins.extraterrestrial.venus import catalogue

LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
#: Nominal total solar irradiance at 1 AU in W m-2 (IAU 2015 Resolution B3).
SOLAR_CONSTANT_1AU = 1361.0

#: Sun-Venus distance (AU) assumed by the model geometry; semi-major axis of
#: Venus, 0.723 AU, as quoted in the AFES-Venus description.
MODEL_DISTANCE_AU = 0.7233

#: Representative top-of-atmosphere flux at normal incidence in the model
#: geometry (W m-2), about 2601.
S0_VENUS = SOLAR_CONSTANT_1AU / MODEL_DISTANCE_AU**2

#: Reference time of the model sun phase, the model clock origin (UTC).
MODEL_EPOCH = dt.datetime(2018, 9, 1, 0, 0, 0)

#: Model longitude step of the grid in degrees (360 / 128).
_MODEL_DLON_DEG = 360.0 / catalogue.NLON

#: Hours for the model sun to cross one grid cell (ALEDAS-V source, notes
#: section 6): 128 cells x 21.9388 h = 117.007 Earth days.
_MODEL_HOURS_PER_CELL = 21.93877551020408

#: Hours of offset in the model sun phase formula (ALEDAS-V source).
_MODEL_PHASE_OFFSET_H = 16.0

#: Grid index (0-based, fractional) of the sub-solar point at ``h = -16`` hours:
#: ``iq - 1`` with ``iq = 16 - ((it + 16) / 21.9388 - 0.5)``.
_MODEL_PHASE_CELL0 = 15.5

#: Model solar day in Earth days (128 cells x 21.93877551 h / 24).
MODEL_SOLAR_DAY_D = catalogue.NLON * _MODEL_HOURS_PER_CELL / 24.0

# Real orbit: Standish (1992/2013) mean J2000 elements of Venus, JPL
# "Keplerian Elements for Approximate Positions of the Major Planets"
# (valid 1800-2050).  Angles in degrees, distances in AU.
_JD_J2000 = 2451545.0
_VENUS_MEAN_LONGITUDE_J2000 = 181.97973
_VENUS_MEAN_LONGITUDE_RATE = 58517.8156  # degrees per Julian century
_VENUS_PERIHELION_LONGITUDE = 131.60247
_VENUS_ECCENTRICITY = 0.00677672
_VENUS_SEMI_MAJOR_AXIS_AU = 0.72333566
_VENUS_INCLINATION = 3.39467
_VENUS_ASCENDING_NODE = 76.67984

#: Mean obliquity of the ecliptic at J2000 (degrees), to move the IAU pole
#: (given in ICRF) into the ecliptic frame of the elements.
_ECLIPTIC_OBLIQUITY_J2000 = 23.4392911

#: IAU 2015 (WGCCRE) north pole of Venus, ICRF right ascension and declination.
_VENUS_POLE_RA = 272.76
_VENUS_POLE_DEC = 67.16


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------
def _as_naive_utc(date: dt.datetime | str | np.datetime64) -> dt.datetime:
    """Return ``date`` as a naive UTC `datetime.datetime`.

    Parameters
    ----------
    date : datetime.datetime, str or numpy.datetime64
        Time stamp.  Naive datetimes are taken to be UTC.

    Returns
    -------
    datetime.datetime
        Naive datetime in UTC.
    """
    if isinstance(date, np.datetime64):
        date = date.astype("datetime64[us]").astype(dt.datetime)
    elif not isinstance(date, dt.datetime):
        date = dt.datetime.fromisoformat(str(date))
    if date.tzinfo is not None:
        date = date.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return date


def _julian_date(date: dt.datetime) -> float:
    """Julian date (UTC scale) of a naive UTC datetime."""
    return _JD_J2000 + (date - dt.datetime(2000, 1, 1, 12, 0, 0)).total_seconds() / 86400.0


# ---------------------------------------------------------------------------
# Model geometry
# ---------------------------------------------------------------------------
def subsolar_longitude(date: dt.datetime | str | np.datetime64) -> float:
    """Model sub-solar longitude in degrees east, in ``[0, 360)``.

    Implements the ALEDAS-V phase ``lon_ss = ((15.5 - (h + 16) / 21.9388) *
    2.8125) mod 360`` with ``h`` the hours since 2018-09-01T00:00Z.  The Sun
    moves westward at 0.128199 degrees per hour (solar day 117.007 days) and
    the formula extrapolates to any date.

    Parameters
    ----------
    date : datetime.datetime, str or numpy.datetime64
        Valid time (UTC; naive datetimes are taken as UTC).

    Returns
    -------
    float
        Sub-solar longitude in degrees east.
    """
    hours = (_as_naive_utc(date) - MODEL_EPOCH).total_seconds() / 3600.0
    cell = _MODEL_PHASE_CELL0 - (hours + _MODEL_PHASE_OFFSET_H) / _MODEL_HOURS_PER_CELL
    return float((cell * _MODEL_DLON_DEG) % 360.0)


# ---------------------------------------------------------------------------
# Real orbit
# ---------------------------------------------------------------------------
def _solve_kepler(mean_anomaly: float, eccentricity: float) -> float:
    """Solve Kepler's equation for the eccentric anomaly (radians)."""
    ecc_anomaly = mean_anomaly + eccentricity * np.sin(mean_anomaly)
    for _ in range(20):
        delta = (ecc_anomaly - eccentricity * np.sin(ecc_anomaly) - mean_anomaly) / (
            1.0 - eccentricity * np.cos(ecc_anomaly)
        )
        ecc_anomaly -= delta
        if abs(delta) < 1e-13:
            break
    return float(ecc_anomaly)


def _orbit_geometry(date: dt.datetime | str | np.datetime64) -> tuple[float, float, float]:
    """Real-orbit solar geometry of Venus.

    Parameters
    ----------
    date : datetime.datetime, str or numpy.datetime64
        Valid time (UTC).

    Returns
    -------
    distance_au : float
        Sun-Venus distance in AU.
    ls_deg : float
        Solar longitude in ``[0, 360)`` degrees.
    declination_deg : float
        Sub-solar latitude in degrees (IAU Venus equator).
    """
    jd = _julian_date(_as_naive_utc(date))
    cent = (jd - _JD_J2000) / 36525.0

    # Heliocentric position of Venus in its orbital plane, then in the
    # J2000 ecliptic frame.
    mean_long = _VENUS_MEAN_LONGITUDE_J2000 + _VENUS_MEAN_LONGITUDE_RATE * cent
    mean_anom = np.deg2rad((mean_long - _VENUS_PERIHELION_LONGITUDE) % 360.0)
    ecc = _VENUS_ECCENTRICITY
    ecc_anom = _solve_kepler(mean_anom, ecc)
    true_anom = 2.0 * np.arctan2(
        np.sqrt(1.0 + ecc) * np.sin(ecc_anom / 2.0), np.sqrt(1.0 - ecc) * np.cos(ecc_anom / 2.0)
    )
    distance = _VENUS_SEMI_MAJOR_AXIS_AU * (1.0 - ecc * np.cos(ecc_anom))

    inc = np.deg2rad(_VENUS_INCLINATION)
    node = np.deg2rad(_VENUS_ASCENDING_NODE)
    arg_lat = true_anom + np.deg2rad(_VENUS_PERIHELION_LONGITUDE) - node
    venus = np.array(
        [
            np.cos(node) * np.cos(arg_lat) - np.sin(node) * np.sin(arg_lat) * np.cos(inc),
            np.sin(node) * np.cos(arg_lat) + np.cos(node) * np.sin(arg_lat) * np.cos(inc),
            np.sin(arg_lat) * np.sin(inc),
        ]
    )
    sun = -venus  # unit vector Venus -> Sun, ecliptic J2000

    # Orbit normal and IAU pole in the same frame.
    orbit_normal = np.array([np.sin(inc) * np.sin(node), -np.sin(inc) * np.cos(node), np.cos(inc)])
    ra, dec = np.deg2rad(_VENUS_POLE_RA), np.deg2rad(_VENUS_POLE_DEC)
    eps = np.deg2rad(_ECLIPTIC_OBLIQUITY_J2000)
    pole_icrf = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    pole = np.array(
        [
            pole_icrf[0],
            pole_icrf[1] * np.cos(eps) + pole_icrf[2] * np.sin(eps),
            -pole_icrf[1] * np.sin(eps) + pole_icrf[2] * np.cos(eps),
        ]
    )

    # Sub-solar latitude: the Sun's elevation above the Venus equator.
    declination = np.arcsin(np.clip(pole @ sun, -1.0, 1.0))

    # Solar longitude: in the orbital plane, with m the in-plane direction
    # closest to the pole and k = h x m, the Sun is s = -cos(Ls) k + sin(Ls) m,
    # so Ls = 0 when the Sun crosses the equator northwards.
    sin_alpha = np.linalg.norm(np.cross(orbit_normal, pole))
    in_plane_m = (pole - (pole @ orbit_normal) * orbit_normal) / sin_alpha
    in_plane_k = np.cross(orbit_normal, in_plane_m)
    ls = np.arctan2(sun @ in_plane_m, -(sun @ in_plane_k))

    return float(distance), float(np.rad2deg(ls) % 360.0), float(np.rad2deg(declination))


def solar_longitude(date: dt.datetime | str | np.datetime64) -> float:
    """Real-orbit solar longitude ``Ls`` of Venus in degrees, ``[0, 360)``.

    Parameters
    ----------
    date : datetime.datetime, str or numpy.datetime64
        Valid time (UTC).

    Returns
    -------
    float
        ``Ls`` in degrees; period about 224.70 days.
    """
    return _orbit_geometry(date)[1]


def heliocentric_distance(date: dt.datetime | str | np.datetime64) -> float:
    """Real-orbit Sun-Venus distance in AU.

    Parameters
    ----------
    date : datetime.datetime, str or numpy.datetime64
        Valid time (UTC).

    Returns
    -------
    float
        Distance in AU.
    """
    return _orbit_geometry(date)[0]


def subsolar_latitude(date: dt.datetime | str | np.datetime64) -> float:
    """Real-orbit sub-solar latitude (solar declination) in degrees.

    Parameters
    ----------
    date : datetime.datetime, str or numpy.datetime64
        Valid time (UTC).

    Returns
    -------
    float
        Latitude in degrees, within about +-2.65.
    """
    return _orbit_geometry(date)[2]


# ---------------------------------------------------------------------------
# Forcing computation
# ---------------------------------------------------------------------------
class VenusForcingMaker:
    """Computes Venus forcing fields on a flattened lat/lon grid.

    Parameters
    ----------
    latitudes : numpy.ndarray
        Latitudes in degrees, one per grid point.
    longitudes : numpy.ndarray
        Longitudes in degrees east (model longitude), one per grid point.
    """

    SUPPORTED = {
        "cos_local_time",
        "sin_local_time",
        "insolation",
        "cos_solar_longitude",
        "sin_solar_longitude",
        "insolation_orbital",
    }

    #: Units of the parameters (default ``dimensionless``).
    UNITS = {
        "insolation": "W m**-2",
        "insolation_orbital": "W m**-2",
    }

    def __init__(self, latitudes: np.ndarray, longitudes: np.ndarray) -> None:
        self.lat_deg = np.asarray(latitudes, dtype="float64")
        self.lon_deg = np.asarray(longitudes, dtype="float64")
        self.lat_rad = np.deg2rad(self.lat_deg)
        self.n_points = self.lat_deg.size

    # -- model geometry -------------------------------------------------------
    def local_time_hours(self, date: dt.datetime) -> np.ndarray:
        """Model local time in Venus hours, ``[0, 24)``."""
        return (12.0 + (self.lon_deg - subsolar_longitude(date)) / 15.0) % 24.0

    def cos_local_time(self, date: dt.datetime) -> np.ndarray:
        """cos(2 pi LT / 24) with the model local time ``LT``."""
        return np.cos(2.0 * np.pi * self.local_time_hours(date) / 24.0)

    def sin_local_time(self, date: dt.datetime) -> np.ndarray:
        """sin(2 pi LT / 24) with the model local time ``LT``."""
        return np.sin(2.0 * np.pi * self.local_time_hours(date) / 24.0)

    def _hour_angle_rad(self, date: dt.datetime) -> np.ndarray:
        return np.deg2rad(self.lon_deg - subsolar_longitude(date))

    def insolation(self, date: dt.datetime) -> np.ndarray:
        """Model-geometry top-of-atmosphere flux in W m-2.

        ``S0_VENUS * max(0, cos(lat) cos(lon - lon_ss))``: sub-solar point on
        the equator, fixed distance.
        """
        cos_zenith = np.cos(self.lat_rad) * np.cos(self._hour_angle_rad(date))
        return S0_VENUS * np.maximum(cos_zenith, 0.0)

    # -- real orbit -----------------------------------------------------------
    def cos_solar_longitude(self, date: dt.datetime) -> np.ndarray:
        """cos(Ls) of the real orbit, uniform over the grid."""
        return np.full(self.n_points, np.cos(np.deg2rad(solar_longitude(date))))

    def sin_solar_longitude(self, date: dt.datetime) -> np.ndarray:
        """sin(Ls) of the real orbit, uniform over the grid."""
        return np.full(self.n_points, np.sin(np.deg2rad(solar_longitude(date))))

    def insolation_orbital(self, date: dt.datetime) -> np.ndarray:
        """Top-of-atmosphere flux in W m-2 with the real sub-solar latitude and distance.

        ``1361 / r**2 * max(0, sin(lat) sin(dec) + cos(lat) cos(dec) cos(lon -
        lon_ss))``, with ``r`` (AU) and ``dec`` from the real orbit and
        ``lon_ss`` from the MODEL sun phase, so that day and night match the
        data grid.
        """
        distance, _, dec_deg = _orbit_geometry(date)
        dec = np.deg2rad(dec_deg)
        cos_zenith = np.sin(self.lat_rad) * np.sin(dec) + np.cos(self.lat_rad) * np.cos(dec) * np.cos(
            self._hour_angle_rad(date)
        )
        return SOLAR_CONSTANT_1AU / distance**2 * np.maximum(cos_zenith, 0.0)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------
def alerav_grid() -> tuple[np.ndarray, np.ndarray]:
    """Flattened ALERA-V grid, in the order of the `alerav` source fields.

    Returns
    -------
    latitudes, longitudes : numpy.ndarray
        Degrees, ascending latitude (south first), longitude fastest.
    """
    lat_grid, lon_grid = np.meshgrid(catalogue.LATITUDES, catalogue.LONGITUDES, indexing="ij")
    return lat_grid.ravel(), lon_grid.ravel()


def _template_grid_and_members(template: Any) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
    """Read the grid and the ensemble members of a template field list.

    Parameters
    ----------
    template : earthkit.data.FieldList
        Fields of another source, for example the ``alerav`` source.

    Returns
    -------
    latitudes, longitudes : numpy.ndarray
        Flattened grid of the first field, in degrees.
    members : list of str or None
        Ensemble members present in the template, as ``ensemble.member``
        values (strings, sorted by number).  ``[None]`` when the template has
        no members (deterministic fields).

    Raises
    ------
    ValueError
        If the template is empty.
    """
    if not hasattr(template, "unique") and hasattr(template, "to_fieldlist"):
        template = template.to_fieldlist()
    if len(template) == 0:
        raise ValueError("venus_forcings: the template has no fields")

    lats, lons = template[0].geography.latlons(flatten=True)

    found = template.unique("ensemble.member", squeeze=False, drop_none=True).get("ensemble.member", ())
    members: list[str | None] = sorted(
        (str(m) for m in found), key=lambda m: (not m.isdigit(), int(m) if m.isdigit() else 0, m)
    )
    return np.asarray(lats), np.asarray(lons), members or [None]


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------
class VenusForcingsSource(Source):
    """Anemoi-datasets source producing Venus forcings on the ALERA-V grid.

    Parameters
    ----------
    context : Any
        Pipeline context.
    param : str or list of str
        Forcings to compute, see `VenusForcingMaker.SUPPORTED`.
    dataset : str, optional
        Accepted for symmetry with ``mars_forcings``; only ``"alerav"`` (the
        default) is known.
    template : Any, optional
        Another source of the recipe, normally the ``alerav`` source
        (``template: ${input.join.0.alerav}``).  When given, the grid is taken
        from its fields and every forcing field is emitted once for each
        ensemble member found in it (``ensemble.member`` is set to the member
        value, a string such as ``"1"``), so that a ``join`` with an ``alerav``
        member list gives a complete cube.  Required for member lists; without
        it the grid comes from the catalogue and the fields carry no member.
    """

    emoji = "🟡"  # Venus

    def __init__(self, context: Any, param: str | list[str], dataset: str | None = None, template: Any = None) -> None:
        super().__init__(context)
        self.param = list(param) if isinstance(param, (list, tuple)) else [param]
        self.template = template

        if dataset is not None and str(dataset).lower() != "alerav":
            raise ValueError(f"Unknown venus_forcings dataset {dataset!r}: only 'alerav' is supported")

        unknown = sorted(set(self.param) - VenusForcingMaker.SUPPORTED)
        if unknown:
            raise ValueError(
                f"Unknown venus_forcings param(s): {unknown}.  Supported: {sorted(VenusForcingMaker.SUPPORTED)}"
            )

    def execute_valid_dates(self, dates: DateList) -> Any:
        """Compute the forcings for the requested dates.

        Parameters
        ----------
        dates : sequence of datetime.datetime
            Valid dates (UTC).

        Returns
        -------
        earthkit.data.FieldList
            One field per date and parameter, on the ALERA-V grid.
        """
        from anemoi.transform.fields import new_field_from_numpy
        from anemoi.transform.fields import new_fieldlist_from_list
        from earthkit.data import from_source

        dates = [_as_naive_utc(date) for date in dates]
        self.context.trace(self.emoji, f"venus_forcings({self.param})")

        members: list[str | None] = [None]
        if self.template is None:
            flat_lats, flat_lons = alerav_grid()
        else:
            flat_lats, flat_lons, members = _template_grid_and_members(self.template)
        maker = VenusForcingMaker(flat_lats, flat_lons)

        if not dates:
            return new_fieldlist_from_list([])

        template = from_source(
            "forcings",
            latitudes=flat_lats,
            longitudes=flat_lons,
            date=[dates[0]],
            param=["cos_latitude"],
        ).to_fieldlist()[0]

        result = []
        for date in dates:
            for param in self.param:
                field = new_field_from_numpy(
                    getattr(maker, param)(date),
                    template=template,
                    param=param,
                    valid_datetime=date,
                    units=VenusForcingMaker.UNITS.get(param, "dimensionless"),
                )
                for member in members:
                    result.append(field if member is None else field.set({"ensemble.member": member}))

        return new_fieldlist_from_list(result)
