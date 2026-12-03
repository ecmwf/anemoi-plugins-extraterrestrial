# SPDX-FileCopyrightText: 2026 Anemoi contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Grid and file catalogue for the ALERA-V Venus reanalysis.

This module is the single source of truth for the facts about the ALERA-V
v1.0.1 files (grid, vertical levels, time axis, file naming, variables).
Other modules in this package import from here and must not duplicate them.

The facts were read once from the header of
``alerav_v1.0.1_anal_mean_201809-201812.nc`` (CF-1.8 NetCDF4, uncompressed)
and are identical for every ``kind`` and ``member``.

Data licence: CC-BY-4.0.  Citation: Fujisawa et al. (2026), Geoscience Data
Journal 13(3), doi:10.1002/gdj3.70080.  Dataset: doi:10.5281/zenodo.23383461.
"""

from __future__ import annotations

import datetime

import numpy as np

#: Dataset version (v1.0 had wrong ``omg`` and ``ps``; only v1.0.1 is supported).
VERSION = "v1.0.1"

#: Period tag used in the file names.
PERIOD = "201809-201812"

#: Number of latitudes (Gaussian grid).
NLAT = 64

#: Number of longitudes.
NLON = 128

#: Gaussian latitudes in degrees, ascending (south to north).
LATITUDES: np.ndarray = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(NLAT)[0]))

#: Longitudes in degrees east, ``0`` to ``360 - 360 / NLON``.
LONGITUDES: np.ndarray = np.arange(NLON) * 360 / NLON

#: Pressure (Pa) of the 60 model levels, in file order: ``plev`` is positive
#: down, so index 0 is the deepest level (8.64e6 Pa) and index 59 the top.
LEVEL_PRESSURES_PA: tuple[float, ...] = (
    8640729.31,
    7588160.368,
    6643054.068,
    5796657.422,
    5040740.905,
    4367578.68,
    3769930.685,
    3241022.316,
    2774526.603,
    2364545.678,
    2005592.505,
    1692574.222,
    1420771.908,
    1185825.035,
    983715.4016,
    810748.8182,
    663539.1099,
    538995.7826,
    434376.7255,
    347278.9912,
    275487.8144,
    216904.4014,
    169569.2571,
    131628.3479,
    101357.0019,
    77287.05015,
    58236.53619,
    43252.44998,
    31574.74844,
    22596.70119,
    15814.02486,
    10802.40588,
    7197.546189,
    4677.853644,
    2967.534129,
    1840.142385,
    1117.906469,
    667.4798919,
    393.2798646,
    229.7537374,
    133.7345811,
    77.80095427,
    45.26119261,
    26.33098639,
    15.31821918,
    8.911472141,
    5.184305756,
    3.016002747,
    1.754578698,
    1.020737307,
    0.59382045,
    0.345458845,
    0.200972888,
    0.116917248,
    0.068017355,
    0.039569526,
    0.02301982,
    0.013391928,
    0.007790841,
    0.004634914,
)

#: Time step in hours.
FREQUENCY_H = 6

#: Epoch of the ``time`` coordinate (``hours since 2000-01-01 12:00:00``).
TIME_EPOCH = datetime.datetime(2000, 1, 1, 12, 0, 0)

#: First valid date (``time`` value 163626).
FIRST_DATE = TIME_EPOCH + datetime.timedelta(hours=163626)

#: Last valid date (``time`` value 166542).
LAST_DATE = TIME_EPOCH + datetime.timedelta(hours=166542)

#: Default base URL of the CPS server hosting the files (supports HTTP range requests).
DEFAULT_BASE_URL = "https://www.cps-jp.org/~akatsuki/pub/dataassim/alerav/alerav_v1.0.1/201809-201812/"

#: File name pattern.
FILE_PATTERN = "alerav_v1.0.1_{kind}_{member}_201809-201812.nc"

#: Data kinds: analysis, background (first guess) and free run.
KINDS = ("anal", "back", "free")

#: Number of ensemble members (``mb01`` to ``mb31``).
N_MEMBERS = 31

#: All member tokens: ensemble mean, ensemble spread and the 31 members.
MEMBERS = ("mean", "sprd", *(f"mb{i:02d}" for i in range(1, N_MEMBERS + 1)))

#: Variables on pressure levels (``plev``, ``lat``, ``lon``).
LEVEL_VARIABLES = ("u", "v", "temp", "omg", "gph")

#: Surface variables (``lat``, ``lon``).
SURFACE_VARIABLES = ("ps",)

#: Raw variable name -> (short name, units).
VARIABLES: dict[str, tuple[str, str]] = {
    "u": ("u", "m s-1"),
    "v": ("v", "m s-1"),
    "temp": ("t", "K"),
    "omg": ("w", "Pa s-1"),
    "gph": ("gh", "m"),
    "ps": ("sp", "Pa"),
}


def member_token(member: str | int) -> str:
    """Return the file name token of a member.

    Parameters
    ----------
    member : str or int
        ``"mean"``, ``"sprd"``, or an integer from 1 to 31 (``mb01`` to
        ``mb31``).  The strings ``"mb01"`` to ``"mb31"`` are accepted too.

    Returns
    -------
    str
        ``"mean"``, ``"sprd"`` or ``"mbNN"``.

    Raises
    ------
    ValueError
        If ``member`` is not a valid member.
    """
    if isinstance(member, str) and member in MEMBERS:
        return member
    if isinstance(member, (int, np.integer)) and not isinstance(member, bool):
        if 1 <= member <= N_MEMBERS:
            return f"mb{int(member):02d}"
    raise ValueError(f"Invalid ALERA-V member {member!r}: expected 'mean', 'sprd' or an integer from 1 to {N_MEMBERS}")


def filename(kind: str, member: str | int) -> str:
    """Return the file name for a data kind and member.

    Parameters
    ----------
    kind : str
        One of ``"anal"``, ``"back"`` or ``"free"``.
    member : str or int
        See `member_token`.

    Returns
    -------
    str
        For example ``"alerav_v1.0.1_anal_mean_201809-201812.nc"``.

    Raises
    ------
    ValueError
        If ``kind`` or ``member`` is invalid.
    """
    if kind not in KINDS:
        raise ValueError(f"Invalid ALERA-V kind {kind!r}: expected one of {', '.join(KINDS)}")
    return FILE_PATTERN.format(kind=kind, member=member_token(member))
