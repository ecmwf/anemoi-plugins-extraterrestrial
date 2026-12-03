# SPDX-FileCopyrightText: 2026 Anemoi contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Anemoi-datasets source for the ALERA-V Venus reanalysis.

ALERA-V v1.0.1 is an experimental objective analysis of the Venus atmosphere
(AFES-Venus + LETKF, assimilating Akatsuki UVI cloud-tracked winds) on a
T42L60 Gaussian grid (128 x 64), every 6 hours from 2018-09-01T06:00 to
2018-12-31T18:00 (Earth time, standard calendar).  Data licence: CC-BY-4.0.
Citation: Fujisawa et al. (2026), Geoscience Data Journal 13(3),
doi:10.1002/gdj3.70080; dataset doi:10.5281/zenodo.23383461.

One NetCDF file exists per ``kind`` (``anal``, ``back``, ``free``) and per
member (``mean``, ``sprd``, ``mb01`` to ``mb31``), about 9.6 GB each.  This
source reads them either remotely (``backend: remote``, HTTP range requests
against the CPS server, only the requested time steps are transferred) or from
a local directory of downloaded files (``backend: local``).

Variables
---------
=========  ========  =========  =========================================
File name  Short     Units      Description
=========  ========  =========  =========================================
``u``      ``u``     m s-1      Zonal wind
``v``      ``v``     m s-1      Meridional wind
``temp``   ``t``     K          Temperature
``omg``    ``w``     Pa s-1     Pressure vertical velocity
``gph``    ``gh``    m          Geopotential height (height, not m2 s-2)
``ps``     ``sp``    Pa         Surface pressure (no level)
=========  ========  =========  =========================================

Levels
------
The file coordinate ``plev`` (60 levels, Pa, positive down) is renamed
``level`` and replaced by the integers 1 to 60 in file order, so level 1 is
the deepest level (8.64e6 Pa) and level 60 the top (about 0.0046 Pa), and
anemoi variable names read ``t_1`` to ``t_60``.  The pressures are kept as the
non-index coordinate ``pressure`` (Pa) on the ``level`` dimension and are
listed in `anemoi.plugins.extraterrestrial.venus.catalogue.LEVEL_PRESSURES_PA`.

Ensemble members
----------------
``member`` is ``mean`` (default), ``sprd`` (ensemble spread), an integer from
1 to 31, or a list of integers.  A list opens one file per member and
concatenates them along a new ``number`` dimension (values are the member
integers), which anemoi-datasets treats as ensemble members.

Example YAML recipe
-------------------
::

    input:
      join:
        # Analysis ensemble mean, read over HTTP (default)
        - alerav:
            param: [t, u, v, sp]

        # Two analysis members from a local directory of downloaded files
        - alerav:
            kind: anal
            member: [1, 2]
            backend: local
            local_path: /data/alerav
            param: [t, u, v, sp]
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from anemoi.datasets.create.sources.xarray import XarraySourceBase
from anemoi.datasets.create.sources.xarray import load_one
from anemoi.datasets.create.types import DateList

from anemoi.plugins.extraterrestrial.venus import catalogue

if TYPE_CHECKING:
    import xarray as xr

LOG = logging.getLogger(__name__)

#: Environment variable holding the default directory of local files.
_LOCAL_ROOT_ENV = "ALERAV_LOCAL_ROOT"

#: Supported backends.
BACKENDS = ("remote", "local")

#: Default member.
DEFAULT_MEMBER = "mean"


# ---------------------------------------------------------------------------
# Option validation
# ---------------------------------------------------------------------------
def _is_int(value: Any) -> bool:
    """Return whether ``value`` is an integer (booleans excluded)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _normalise_members(member: Any) -> tuple[list[str | int], bool]:
    """Validate the ``member`` option.

    Parameters
    ----------
    member : str, int or list of int
        ``"mean"``, ``"sprd"``, an integer from 1 to 31, or a non-empty list of
        distinct integers from 1 to 31.

    Returns
    -------
    members : list of str or int
        The members to read, one file each.
    ensemble : bool
        True when ``member`` was a list (a ``number`` dimension is created).

    Raises
    ------
    ValueError
        If ``member`` is invalid.
    """
    if isinstance(member, (list, tuple)):
        if not member:
            raise ValueError("ALERA-V member list is empty")
        if not all(_is_int(m) for m in member):
            raise ValueError(
                f"ALERA-V member lists must contain integers from 1 to {catalogue.N_MEMBERS}, got {member!r}"
            )
        members = [int(m) for m in member]
        if len(set(members)) != len(members):
            raise ValueError(f"ALERA-V member list has duplicates: {members!r}")
        for m in members:
            catalogue.member_token(m)
        return members, True

    if isinstance(member, str) and member not in ("mean", "sprd"):
        raise ValueError(
            f"Invalid ALERA-V member {member!r}: expected 'mean', 'sprd', an integer from 1 to "
            f"{catalogue.N_MEMBERS} or a list of integers"
        )
    catalogue.member_token(member)  # raises ValueError
    return [member if isinstance(member, str) else int(member)], False


def _resolve_local_root(local_path: str | os.PathLike | None) -> Path:
    """Return the directory holding the local files.

    Parameters
    ----------
    local_path : str or path-like or None
        Directory with the downloaded files.  If None, ``$ALERAV_LOCAL_ROOT``
        is used.

    Returns
    -------
    pathlib.Path
        The directory.

    Raises
    ------
    ValueError
        If neither the argument nor the environment variable is set.
    """
    root = local_path if local_path is not None else os.environ.get(_LOCAL_ROOT_ENV)
    if not root:
        raise ValueError(f"backend 'local' needs `local_path` or the environment variable {_LOCAL_ROOT_ENV}")
    return Path(root).expanduser()


# ---------------------------------------------------------------------------
# Dataset handling
# ---------------------------------------------------------------------------
def _decode_time(ds: xr.Dataset) -> xr.Dataset:
    """Convert a raw ``time`` coordinate (hours since the epoch) to datetime64.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset opened with ``decode_times=False``.  A time coordinate that is
        already ``datetime64`` is left untouched.

    Returns
    -------
    xr.Dataset
        Dataset with a ``datetime64[ns]`` ``time`` coordinate.
    """
    time = ds["time"]
    if np.issubdtype(time.dtype, np.datetime64):
        return ds
    seconds = np.rint(np.asarray(time.values, dtype="float64") * 3600).astype("int64")
    epoch = np.datetime64(catalogue.TIME_EPOCH, "s")
    return ds.assign_coords(
        time=("time", (epoch + seconds.astype("timedelta64[s]")).astype("datetime64[ns]"), time.attrs)
    )


def _postprocess_dataset(ds: xr.Dataset) -> xr.Dataset:
    """Turn a raw ALERA-V dataset into the layout anemoi-datasets expects.

    Decodes ``time``, keeps and renames the known variables
    (see `catalogue.VARIABLES`), and renames ``plev`` to ``level`` with the
    integers 1 to N in file order, keeping the pressures (Pa) as the non-index
    coordinate ``pressure``.

    Parameters
    ----------
    ds : xr.Dataset
        Raw dataset as opened from an ALERA-V file.

    Returns
    -------
    xr.Dataset
        Post-processed dataset.
    """
    ds = _decode_time(ds)

    keep = [name for name in catalogue.VARIABLES if name in ds.data_vars]
    ds = ds[keep].rename({name: catalogue.VARIABLES[name][0] for name in keep})

    if "plev" in ds.dims:
        pressure = np.asarray(ds["plev"].values, dtype="float64")
        ds = ds.drop_vars("plev").rename({"plev": "level"})
        ds = ds.assign_coords(
            level=("level", np.arange(1, pressure.size + 1)),
            pressure=("level", pressure, {"units": "Pa", "long_name": "pressure of the level"}),
        )
    return ds


def _select_dates(ds: xr.Dataset, dates: DateList) -> xr.Dataset:
    """Select the requested times.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with a ``datetime64`` ``time`` coordinate.
    dates : sequence of datetime.datetime
        Requested valid dates.

    Returns
    -------
    xr.Dataset
        Dataset restricted to ``dates``.

    Raises
    ------
    ValueError
        If any date is not on the time axis of the dataset.
    """
    import pandas as pd

    wanted = pd.DatetimeIndex([np.datetime64(d, "ns") for d in dates])
    missing = wanted.difference(pd.DatetimeIndex(ds["time"].values))
    if len(missing):
        raise ValueError(
            f"ALERA-V has no data for {len(missing)} requested date(s): "
            f"{', '.join(str(m) for m in missing[:5])}{' ...' if len(missing) > 5 else ''} "
            f"(available {catalogue.FIRST_DATE.isoformat()} to {catalogue.LAST_DATE.isoformat()}, "
            f"every {catalogue.FREQUENCY_H} h)"
        )
    return ds.sel(time=wanted)


# ---------------------------------------------------------------------------
# Source class
# ---------------------------------------------------------------------------
class AleraVSource(XarraySourceBase):
    """Anemoi-datasets source for the ALERA-V v1.0.1 Venus reanalysis.

    Parameters
    ----------
    context : Any
        Pipeline context.
    *args : Any
        Additional positional arguments passed to the xarray field-list loader.
    kind : {"anal", "back", "free"}, optional
        Analysis (default), background (6 h forecast) or free run.
    member : str, int or list of int, optional
        ``"mean"`` (default), ``"sprd"``, an integer from 1 to 31, or a list of
        integers.  A list becomes the ensemble dimension ``number``.
    backend : {"remote", "local"}, optional
        ``"remote"`` (default) reads over HTTP with range requests,
        ``"local"`` reads downloaded files from ``local_path``.
    local_path : str, optional
        Directory containing the downloaded ``alerav_v1.0.1_*.nc`` files.  Only
        used with ``backend="local"``; falls back to ``$ALERAV_LOCAL_ROOT``.
    base_url : str, optional
        Base URL of the remote files; defaults to
        `catalogue.DEFAULT_BASE_URL`.  Only used with ``backend="remote"``.
    **kwargs : Any
        Additional keyword arguments passed to the xarray field-list loader
        (for example ``param`` and ``level``), plus ``flavour`` and ``patch``.
    """

    emoji = "🟡"  # Venus

    def __init__(
        self,
        context: Any,
        *args: Any,
        kind: str = "anal",
        member: str | int | list[int] = DEFAULT_MEMBER,
        backend: str = "remote",
        local_path: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.flavour = kwargs.pop("flavour", None)
        self.patch = kwargs.pop("patch", None)

        super().__init__(context, *args, **kwargs)

        if kind not in catalogue.KINDS:
            raise ValueError(f"Invalid ALERA-V kind {kind!r}: expected one of {', '.join(catalogue.KINDS)}")
        if backend not in BACKENDS:
            raise ValueError(f"Invalid ALERA-V backend {backend!r}: expected one of {', '.join(BACKENDS)}")

        self._kind = kind
        self._members, self._ensemble = _normalise_members(member)
        self._backend = backend
        self._local_root = _resolve_local_root(local_path) if backend == "local" else None
        base_url = base_url or catalogue.DEFAULT_BASE_URL
        self._base_url = base_url if base_url.endswith("/") else base_url + "/"

        self._datasets: dict[str | int, xr.Dataset] = {}  # lazy, per member
        self._files: list[Any] = []  # remote file handles, kept open while datasets are used

    # -- file locations -----------------------------------------------------
    def _location(self, member: str | int) -> str:
        """Return the path (local) or URL (remote) of a member file."""
        name = catalogue.filename(self._kind, member)
        if self._backend == "local":
            return str(self._local_root / name)
        return self._base_url + name

    # -- lazy opening ---------------------------------------------------------
    def _open_member(self, member: str | int) -> xr.Dataset:
        """Open (once) and post-process the file of one member, lazily."""
        if member in self._datasets:
            return self._datasets[member]

        import xarray as xr

        location = self._location(member)
        if self._backend == "local":
            if not Path(location).is_file():
                raise FileNotFoundError(f"ALERA-V file not found: {location}")
            LOG.info("Opening local ALERA-V file: %s", location)
            raw = xr.open_dataset(location, engine="h5netcdf", decode_times=False)
        else:
            import fsspec

            LOG.info("Opening remote ALERA-V file: %s", location)
            handle = fsspec.open(location, block_size=2**20).open()
            self._files.append(handle)
            raw = xr.open_dataset(handle, engine="h5netcdf", decode_times=False)

        ds = _postprocess_dataset(raw)
        self._datasets[member] = ds
        return ds

    def _get_dataset(
        self,
        dates: DateList | None = None,
        variables: list[str] | None = None,
        level: int | list[int] | None = None,
    ) -> xr.Dataset:
        """Return the dataset for the configured kind and member(s).

        Parameters
        ----------
        dates : sequence of datetime.datetime, optional
            If given, each member is restricted to these times and loaded into
            memory *before* members are concatenated.  Without it and with
            several members, the concatenation loads all the data, so always
            pass ``dates`` for member lists.
        variables : list of str, optional
            Short variable names to keep (unknown names are ignored).
        level : int or list of int, optional
            Levels (1 to 60) to keep.  Applied before loading, so that only the
            requested levels are read.  Variables without a level dimension are
            unaffected.  Levels missing from the data are left to the xarray
            loader, which handles them as it would without this option.

        Returns
        -------
        xr.Dataset
            Lazy dataset for a single member; for a member list the datasets
            are concatenated along a new ``number`` dimension.
        """
        parts = []
        for member in self._members:
            ds = self._open_member(member)
            if variables:
                selected = [name for name in variables if name in ds.data_vars]
                if not selected:
                    raise ValueError(
                        f"None of the variables {variables} is in ALERA-V; available: {list(ds.data_vars)}"
                    )
                ds = ds[selected]
            if level is not None:
                # Same selection as the xarray loader, but before ``compute`` so
                # that unwanted levels are never read. A scalar becomes a list
                # so that the level dimension survives for the loader.
                levels = list(level) if isinstance(level, (list, tuple, np.ndarray)) else [level]
                try:
                    ds = ds.sel(level=levels)
                except (KeyError, ValueError):
                    pass  # let the loader deal with it
            if dates is not None:
                ds = _select_dates(ds, dates).compute()
            parts.append(ds)

        if not self._ensemble:
            return parts[0]

        import xarray as xr

        return xr.concat(parts, dim=xr.DataArray(self._members, dims="number", name="number"), join="exact")

    # -- field loading ----------------------------------------------------------
    def execute_valid_dates(self, dates: DateList) -> Any:
        """Load fields for the requested Venus dates.

        Only the requested time steps (and the variables in ``param``, if
        given) are read, once per member, before the xarray loader builds the
        field list.

        Parameters
        ----------
        dates : sequence of datetime.datetime
            Valid dates (Earth time).

        Returns
        -------
        earthkit.data.FieldList
            The fields.

        Raises
        ------
        ValueError
            If a requested date is outside the data.
        """
        dates = list(dates)

        param = self.kwargs.get("param")
        variables = None if param is None else (list(param) if isinstance(param, (list, tuple)) else [param])

        level = self.kwargs.get("level", self.kwargs.get("levelist"))

        ds = self._get_dataset(dates, variables, level)
        ds_slice = _select_dates(ds, dates).compute()

        return load_one(
            self.emoji,
            self.context,
            dates,
            ds_slice,
            flavour=self.flavour,
            patch=self.patch,
            **self.kwargs,
        )
