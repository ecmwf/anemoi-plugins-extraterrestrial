# SPDX-FileCopyrightText: 2026 Anemoi contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Offline integration tests for the ``alerav`` and ``venus_forcings`` sources.

Two things are checked without touching the network:

* the fields of ``alerav`` and ``venus_forcings`` live on the same grid, in the
  same order (so that ``join`` can stack them);
* an anemoi-datasets recipe joining both sources builds a zarr dataset with
  the expected variables and ensemble size.

The ALERA-V files are replaced by small synthetic datasets with the real grid
(128 x 64), 3 levels and 4 time steps.  The recipes are built in-process with
the anemoi-datasets ``init``, ``load`` and ``finalise`` tasks (what
``anemoi-datasets create`` runs).  That needs the ``create`` dependencies of
anemoi-datasets (``fasteners``, ``cachetools``); the build tests are skipped
when they are missing.
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from anemoi.plugins.extraterrestrial.venus import catalogue
from anemoi.plugins.extraterrestrial.venus.forcings import VenusForcingMaker
from anemoi.plugins.extraterrestrial.venus.forcings import VenusForcingsSource
from anemoi.plugins.extraterrestrial.venus.forcings import alerav_grid
from anemoi.plugins.extraterrestrial.venus.source import AleraVSource
from anemoi.plugins.extraterrestrial.venus.source import _postprocess_dataset

from .test_source import DATES
from .test_source import NL
from .test_source import raw_dataset

#: One synthetic dataset per member (seeds differ so members are distinguishable).
MEMBER_SEEDS = {"mean": 10, 1: 1, 2: 2}

#: All forcings of both geometries.
MODEL_FORCINGS = ["cos_local_time", "sin_local_time", "insolation"]
ORBIT_FORCINGS = ["cos_solar_longitude", "sin_solar_longitude", "insolation_orbital"]

NPOINTS = catalogue.NLAT * catalogue.NLON

#: Dates of the recipes below: the first two steps of the data (``time`` index 0 and 1).
BUILD_DATES = [dt.datetime(2018, 9, 1, 6), dt.datetime(2018, 9, 1, 12)]


def synthetic_members() -> dict[str | int, xr.Dataset]:
    """Post-processed synthetic datasets, keyed like ``AleraVSource._members``."""
    return {member: _postprocess_dataset(raw_dataset(seed=seed)) for member, seed in MEMBER_SEEDS.items()}


def grid_of(field) -> tuple[np.ndarray, np.ndarray]:
    """Flattened latitudes and longitudes of a field."""
    lat, lon = field.geography.latlons(flatten=True)
    return np.asarray(lat), np.asarray(lon)


class TestSameGrid:
    """``alerav`` and ``venus_forcings`` fields share the grid and its order."""

    def test_flattened_lat_lon_identical(self):
        datasets = synthetic_members()
        full = xr.concat(
            [datasets[1], datasets[2]], dim=xr.DataArray([1, 2], dims="number", name="number"), join="exact"
        )

        source = AleraVSource(MagicMock(), member=[1, 2], param=["t", "sp"])
        with patch.object(AleraVSource, "_get_dataset", return_value=full):
            data_fields = source.execute_valid_dates(DATES)
        forcing_fields = VenusForcingsSource(MagicMock(), param=MODEL_FORCINGS + ORBIT_FORCINGS).execute_valid_dates(
            DATES
        )

        assert len(data_fields) == len(DATES) * (NL + 1) * 2
        assert len(forcing_fields) == len(DATES) * 6

        lat_grid, lon_grid = np.meshgrid(catalogue.LATITUDES, catalogue.LONGITUDES, indexing="ij")
        reference = grid_of(forcing_fields[0])
        np.testing.assert_allclose(reference[0], lat_grid.ravel())
        np.testing.assert_allclose(reference[1], lon_grid.ravel())

        for field in [*data_fields, *forcing_fields]:
            lat, lon = grid_of(field)
            assert lat.shape == lon.shape == (NPOINTS,)
            np.testing.assert_array_equal(lat, reference[0])
            np.testing.assert_array_equal(lon, reference[1])


# ---------------------------------------------------------------------------
# Offline recipe builds
# ---------------------------------------------------------------------------
RECIPE = """
name: alerav-integration-test
description: Offline integration test.
attribution: Fujisawa et al. (2026), doi:10.1002/gdj3.70080.
licence: CC-BY-4.0
dates:
  start: '2018-09-01T06:00:00'
  end: '2018-09-01T12:00:00'
  frequency: 6h
input:
  join:
    - alerav:
        member: {member}
        param: [t, sp]
{forcings}
"""

FORCINGS_BLOCK = """
    - venus_forcings:
{template}        param: {param}
"""

TEMPLATE_LINE = "        template: ${input.join.0.alerav}\n"


@pytest.fixture
def build(tmp_path):
    """Return a function building a recipe offline into a zarr and opening it."""
    pytest.importorskip("fasteners", reason="anemoi-datasets[create] is needed to build datasets")
    pytest.importorskip("cachetools", reason="anemoi-datasets[create] is needed to build datasets")

    from anemoi.datasets import open_dataset
    from anemoi.datasets.create.tasks import run_task

    members = synthetic_members()

    def open_member(self, member):
        return members[member]

    def run(member, forcings: list[str], template: bool = False):
        block = FORCINGS_BLOCK.format(param=forcings, template=TEMPLATE_LINE if template else "") if forcings else ""
        recipe = tmp_path / "recipe.yaml"
        recipe.write_text(RECIPE.format(member=member, forcings=block.strip("\n")))
        path = tmp_path / "alerav.zarr"

        # Only the opening of the NetCDF files is replaced; the real ``_get_dataset``
        # (member concatenation, date selection) and the field loading still run.
        with patch.object(AleraVSource, "_open_member", open_member):
            for task in ("init", "load", "finalise"):
                run_task(task, str(recipe), path=str(path))
        return open_dataset(str(path))

    return run


class TestOfflineBuild:
    """Build whole datasets from synthetic ALERA-V data."""

    def test_mean_with_both_forcing_families(self, build):
        ds = build("mean", MODEL_FORCINGS + ORBIT_FORCINGS)

        data_variables = [f"t_{level}" for level in (1, 2, 3)] + ["sp"]
        assert sorted(ds.variables) == sorted(data_variables + MODEL_FORCINGS + ORBIT_FORCINGS)
        assert ds.shape == (2, 10, 1, NPOINTS)  # dates, variables, ensemble, grid
        assert [str(d)[:16] for d in ds.dates] == ["2018-09-01T06:00", "2018-09-01T12:00"]

        lat_grid, lon_grid = alerav_grid()
        np.testing.assert_allclose(ds.latitudes, lat_grid)
        np.testing.assert_allclose(ds.longitudes, lon_grid)

        raw = raw_dataset(seed=MEMBER_SEEDS["mean"])
        maker = VenusForcingMaker(lat_grid, lon_grid)
        index = {name: i for i, name in enumerate(ds.variables)}
        for i, date in enumerate(BUILD_DATES):  # i is also the time index of the synthetic data
            np.testing.assert_allclose(ds[i, index["sp"], 0], raw["ps"].isel(time=i).values.ravel(), rtol=1e-6)
            np.testing.assert_allclose(
                ds[i, index["t_2"], 0], raw["temp"].isel(time=i, plev=1).values.ravel(), rtol=1e-6
            )
            for name in MODEL_FORCINGS + ORBIT_FORCINGS:
                np.testing.assert_allclose(
                    ds[i, index[name], 0], getattr(maker, name)(date), rtol=1e-5, atol=1e-6, err_msg=name
                )

    def test_ensemble_members(self, build):
        ds = build("[1, 2]", [])

        assert sorted(ds.variables) == ["sp", "t_1", "t_2", "t_3"]
        assert ds.shape == (2, 4, 2, NPOINTS)  # ensemble size 2

        index = {name: i for i, name in enumerate(ds.variables)}
        for member_index, member in enumerate((1, 2)):
            raw = raw_dataset(seed=MEMBER_SEEDS[member])
            np.testing.assert_allclose(
                ds[0, index["t_1"], member_index], raw["temp"].isel(time=0, plev=0).values.ravel(), rtol=1e-6
            )
            np.testing.assert_allclose(
                ds[1, index["sp"], member_index], raw["ps"].isel(time=1).values.ravel(), rtol=1e-6
            )
        assert not np.allclose(ds[0, index["sp"], 0], ds[0, index["sp"], 1])

    def test_ensemble_members_with_forcings(self, build):
        """``template: ${input.join.0.alerav}`` repeats the forcings for every member."""
        ds = build("[1, 2]", MODEL_FORCINGS + ORBIT_FORCINGS, template=True)

        data_variables = [f"t_{level}" for level in (1, 2, 3)] + ["sp"]
        assert sorted(ds.variables) == sorted(data_variables + MODEL_FORCINGS + ORBIT_FORCINGS)
        assert ds.shape == (2, 10, 2, NPOINTS)  # ensemble size 2

        lat_grid, lon_grid = alerav_grid()
        np.testing.assert_allclose(ds.latitudes, lat_grid)
        np.testing.assert_allclose(ds.longitudes, lon_grid)

        maker = VenusForcingMaker(lat_grid, lon_grid)
        index = {name: i for i, name in enumerate(ds.variables)}
        for member_index, member in enumerate((1, 2)):
            raw = raw_dataset(seed=MEMBER_SEEDS[member])
            for i, date in enumerate(BUILD_DATES):
                np.testing.assert_allclose(
                    ds[i, index["t_3"], member_index], raw["temp"].isel(time=i, plev=2).values.ravel(), rtol=1e-6
                )
                for name in MODEL_FORCINGS + ORBIT_FORCINGS:
                    np.testing.assert_allclose(
                        ds[i, index[name], member_index], getattr(maker, name)(date), rtol=1e-5, atol=1e-6, err_msg=name
                    )

    def test_ensemble_members_without_template_do_not_build(self, build):
        """Without ``template`` the forcings have no member, so the cube is incomplete."""
        with pytest.raises(ValueError, match="does not match number of available fields"):
            build("[1, 2]", MODEL_FORCINGS)


def test_build_dates_are_the_first_steps_of_the_data():
    """The recipe dates are time steps 0 and 1 of the real axis (guards the test data)."""
    step = dt.timedelta(hours=catalogue.FREQUENCY_H)
    assert BUILD_DATES == [catalogue.FIRST_DATE, catalogue.FIRST_DATE + step]
