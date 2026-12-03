# SPDX-FileCopyrightText: 2026 Anemoi contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``alerav`` source (``venus/source.py``).

The offline tests use small synthetic datasets with the real grid (128 x 64) and
a few time steps and levels; the local and ``file://`` "remote" backends read
temporary NetCDF files.  Tests marked ``network`` read the real CPS server and
are skipped by default (run with ``-m network``).
"""

from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from anemoi.plugins.extraterrestrial.venus import catalogue
from anemoi.plugins.extraterrestrial.venus.source import _LOCAL_ROOT_ENV
from anemoi.plugins.extraterrestrial.venus.source import AleraVSource
from anemoi.plugins.extraterrestrial.venus.source import _decode_time
from anemoi.plugins.extraterrestrial.venus.source import _normalise_members
from anemoi.plugins.extraterrestrial.venus.source import _postprocess_dataset
from anemoi.plugins.extraterrestrial.venus.source import _select_dates

#: Raw ``time`` value (hours since 2000-01-01 12:00) of the first date.
T0_HOURS = 163626
NT = 4
NL = 3
#: The first date of the data is 2018-09-01T06:00 (``T0_HOURS``); DATES are steps 0 and 2.
DATES = [dt.datetime(2018, 9, 1, 6), dt.datetime(2018, 9, 1, 18)]
DATE_HOURS = [T0_HOURS, T0_HOURS + 12.0]


def raw_dataset(seed: int = 0, nt: int = NT, nl: int = NL) -> xr.Dataset:
    """Build a synthetic dataset laid out like an ALERA-V file."""
    rng = np.random.default_rng(seed)
    nlat, nlon = catalogue.NLAT, catalogue.NLON
    return xr.Dataset(
        {
            "u": (("time", "plev", "lat", "lon"), rng.random((nt, nl, nlat, nlon)), {"units": "m s-1"}),
            "temp": (("time", "plev", "lat", "lon"), rng.random((nt, nl, nlat, nlon)), {"units": "K"}),
            "omg": (("time", "plev", "lat", "lon"), rng.random((nt, nl, nlat, nlon)), {"units": "Pa s-1"}),
            "gph": (("time", "plev", "lat", "lon"), rng.random((nt, nl, nlat, nlon)), {"units": "m"}),
            "ps": (("time", "lat", "lon"), rng.random((nt, nlat, nlon)), {"units": "Pa"}),
        },
        coords={
            "time": ("time", T0_HOURS + 6.0 * np.arange(nt), {"units": "hours since 2000-01-01 12:00:00"}),
            "plev": ("plev", np.array(catalogue.LEVEL_PRESSURES_PA[:nl]), {"units": "Pa"}),
            "lat": ("lat", catalogue.LATITUDES, {"units": "degrees_north"}),
            "lon": ("lon", catalogue.LONGITUDES, {"units": "degrees_east"}),
        },
    )


def make_source(**kwargs) -> AleraVSource:
    return AleraVSource(MagicMock(), **kwargs)


@pytest.fixture
def raw() -> xr.Dataset:
    return raw_dataset()


@pytest.fixture
def processed(raw) -> xr.Dataset:
    return _postprocess_dataset(raw)


class TestNormaliseMembers:
    """Validation of the ``member`` option."""

    @pytest.mark.parametrize("member", ["mean", "sprd"])
    def test_names(self, member):
        assert _normalise_members(member) == ([member], False)

    @pytest.mark.parametrize("member", [1, 17, 31, np.int64(5)])
    def test_single_int(self, member):
        assert _normalise_members(member) == ([int(member)], False)

    def test_list(self):
        assert _normalise_members([3, 1, 2]) == ([3, 1, 2], True)
        assert _normalise_members((4,)) == ([4], True)

    @pytest.mark.parametrize(
        "member",
        [0, 32, -1, True, 1.5, "mb01", "all", None, [], [1, 1], [0, 1], [1, "mean"], [1.0], [True]],
    )
    def test_invalid(self, member):
        with pytest.raises(ValueError, match="ALERA-V member|Invalid ALERA-V member"):
            _normalise_members(member)


class TestInit:
    """Constructor options and error messages."""

    def test_defaults(self):
        src = make_source()
        assert src._kind == "anal"
        assert src._members == ["mean"]
        assert src._backend == "remote"
        assert src._base_url == catalogue.DEFAULT_BASE_URL

    def test_no_io_at_construction(self):
        with patch("xarray.open_dataset") as opened, patch("fsspec.open") as fs_open:
            make_source(member=[1, 2])
        opened.assert_not_called()
        fs_open.assert_not_called()

    @pytest.mark.parametrize("kind", ["analysis", "ANAL", "", None])
    def test_bad_kind(self, kind):
        with pytest.raises(ValueError, match="Invalid ALERA-V kind"):
            make_source(kind=kind)

    @pytest.mark.parametrize("backend", ["hf", "http", "", None])
    def test_bad_backend(self, backend):
        with pytest.raises(ValueError, match="Invalid ALERA-V backend"):
            make_source(backend=backend)

    @pytest.mark.parametrize("member", ["mb40", 0, 32, [1, 99]])
    def test_bad_member(self, member):
        with pytest.raises(ValueError, match="member"):
            make_source(member=member)

    def test_local_needs_path(self, monkeypatch):
        monkeypatch.delenv(_LOCAL_ROOT_ENV, raising=False)
        with pytest.raises(ValueError, match=_LOCAL_ROOT_ENV):
            make_source(backend="local")

    def test_local_path_from_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv(_LOCAL_ROOT_ENV, str(tmp_path))
        src = make_source(backend="local", kind="back", member=3)
        assert src._location(3) == str(tmp_path / "alerav_v1.0.1_back_mb03_201809-201812.nc")

    def test_local_path_argument_beats_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv(_LOCAL_ROOT_ENV, str(tmp_path / "env"))
        src = make_source(backend="local", local_path=str(tmp_path / "arg"))
        assert src._location("mean") == str(tmp_path / "arg" / "alerav_v1.0.1_anal_mean_201809-201812.nc")

    def test_remote_url(self):
        src = make_source(kind="free", member="sprd")
        assert src._location("sprd") == catalogue.DEFAULT_BASE_URL + "alerav_v1.0.1_free_sprd_201809-201812.nc"

    def test_base_url_trailing_slash(self):
        src = make_source(base_url="https://example.org/data")
        assert src._location("mean") == "https://example.org/data/alerav_v1.0.1_anal_mean_201809-201812.nc"

    def test_flavour_and_patch_not_forwarded(self):
        src = make_source(flavour={"a": 1}, patch={"b": 2}, param=["t"])
        assert src.flavour == {"a": 1}
        assert src.patch == {"b": 2}
        assert src.kwargs == {"param": ["t"]}


class TestPostprocess:
    """Renaming, level handling and time decoding."""

    def test_variables_renamed(self, processed):
        assert set(processed.data_vars) == {"u", "t", "w", "gh", "sp"}
        for raw_name, (short, units) in catalogue.VARIABLES.items():
            if short in processed:
                assert processed[short].attrs["units"] == units
                if raw_name != short:
                    assert raw_name not in processed

    def test_unknown_variables_dropped(self, raw):
        raw["extra"] = raw["ps"] * 2
        assert "extra" not in _postprocess_dataset(raw)

    def test_levels_are_one_based_ints_in_file_order(self, processed):
        assert processed["level"].dims == ("level",)
        assert list(processed["level"].values) == [1, 2, 3]
        assert "plev" not in processed.variables
        assert processed["t"].dims == ("time", "level", "lat", "lon")
        assert processed["sp"].dims == ("time", "lat", "lon")

    def test_pressure_kept_as_non_index_coordinate(self, processed):
        pressure = processed["pressure"]
        assert pressure.dims == ("level",)
        assert "pressure" not in processed.indexes
        np.testing.assert_array_equal(pressure.values, catalogue.LEVEL_PRESSURES_PA[:NL])
        assert pressure.attrs["units"] == "Pa"
        # level 1 is the bottom (highest pressure)
        assert pressure.values[0] > pressure.values[-1]

    def test_full_60_levels(self):
        ds = _postprocess_dataset(raw_dataset(nl=60, nt=1))
        assert list(ds["level"].values) == list(range(1, 61))
        np.testing.assert_array_equal(ds["pressure"].values, catalogue.LEVEL_PRESSURES_PA)

    def test_time_decoded(self, processed):
        assert np.issubdtype(processed["time"].dtype, np.datetime64)
        assert processed["time"].values[0] == np.datetime64(catalogue.FIRST_DATE, "ns")
        assert processed["time"].values[1] == np.datetime64(dt.datetime(2018, 9, 1, 12), "ns")

    def test_decode_time_idempotent(self, processed):
        again = _decode_time(processed)
        np.testing.assert_array_equal(again["time"].values, processed["time"].values)

    def test_values_untouched(self, raw, processed):
        np.testing.assert_array_equal(processed["t"].values, raw["temp"].values)
        np.testing.assert_array_equal(processed["sp"].values, raw["ps"].values)


class TestSelectDates:
    """Time selection and the missing-date error."""

    def test_select(self, processed):
        ds = _select_dates(processed, DATES)
        assert ds.sizes["time"] == 2

    def test_missing_date(self, processed):
        with pytest.raises(ValueError, match="no data for 1 requested date"):
            _select_dates(processed, [dt.datetime(2018, 9, 1, 6), dt.datetime(2019, 1, 1)])

    def test_off_grid_date(self, processed):
        with pytest.raises(ValueError, match="2018-09-01 03:00"):
            _select_dates(processed, [dt.datetime(2018, 9, 1, 3)])


class TestGetDataset:
    """Lazy opening and member handling (opener patched)."""

    def test_single_member_has_no_number_dim(self):
        src = make_source()
        src._datasets["mean"] = _postprocess_dataset(raw_dataset())
        ds = src._get_dataset()
        assert "number" not in ds.dims
        assert ds["t"].dims == ("time", "level", "lat", "lon")

    def test_member_list_becomes_number_dim(self):
        src = make_source(member=[3, 1])
        for m in (3, 1):
            src._datasets[m] = _postprocess_dataset(raw_dataset(seed=m))
        ds = src._get_dataset(DATES)
        assert ds.sizes["number"] == 2
        assert list(ds["number"].values) == [3, 1]
        assert ds["t"].dims == ("number", "time", "level", "lat", "lon")
        assert ds["sp"].dims == ("number", "time", "lat", "lon")
        # member order and content preserved
        expected = _postprocess_dataset(raw_dataset(seed=3))["t"].sel(time=np.datetime64(DATES[0], "ns"))
        np.testing.assert_array_equal(
            ds["t"].isel(number=0).sel(time=np.datetime64(DATES[0], "ns")).values, expected.values
        )

    def test_member_opened_once(self, tmp_path):
        src = make_source(member=[1, 2], backend="local", local_path=str(tmp_path))
        calls = []

        def fake_open(location, **kwargs):
            calls.append(location)
            return raw_dataset()

        with patch("xarray.open_dataset", side_effect=fake_open), patch("pathlib.Path.is_file", return_value=True):
            src._get_dataset(DATES)
            src._get_dataset(DATES)
        assert len(calls) == 2

    def test_variables_selection(self):
        src = make_source()
        src._datasets["mean"] = _postprocess_dataset(raw_dataset())
        ds = src._get_dataset(DATES, ["t", "nope"])
        assert set(ds.data_vars) == {"t"}

    def test_level_selection(self):
        src = make_source()
        src._datasets["mean"] = _postprocess_dataset(raw_dataset())
        ds = src._get_dataset(DATES, level=[3, 1])
        assert list(ds["level"].values) == [3, 1]
        assert list(ds["pressure"].values) == [catalogue.LEVEL_PRESSURES_PA[2], catalogue.LEVEL_PRESSURES_PA[0]]
        assert ds["sp"].dims == ("time", "lat", "lon")  # surface variable unaffected
        assert ds.sizes["time"] == len(DATES)

    def test_level_selection_scalar_keeps_dimension(self):
        src = make_source()
        src._datasets["mean"] = _postprocess_dataset(raw_dataset())
        ds = src._get_dataset(DATES, level=2)
        assert ds["t"].dims == ("time", "level", "lat", "lon")
        assert list(ds["level"].values) == [2]

    def test_level_selection_with_members(self):
        src = make_source(member=[3, 1])
        for m in (3, 1):
            src._datasets[m] = _postprocess_dataset(raw_dataset(seed=m))
        ds = src._get_dataset(DATES, level=[1, 2])
        assert ds["t"].dims == ("number", "time", "level", "lat", "lon")
        assert ds.sizes["level"] == 2

    def test_unknown_level_left_to_loader(self):
        src = make_source()
        full = _postprocess_dataset(raw_dataset())
        src._datasets["mean"] = full
        ds = src._get_dataset(DATES, level=[1, 59])
        assert list(ds["level"].values) == list(full["level"].values)

    def test_variables_none_available(self):
        src = make_source()
        src._datasets["mean"] = _postprocess_dataset(raw_dataset())
        with pytest.raises(ValueError, match="None of the variables"):
            src._get_dataset(DATES, ["nope"])


@pytest.fixture
def files(tmp_path):
    """Write synthetic NetCDF files for anal/mean, anal/mb01, anal/mb02 and back/mean."""
    for kind, member, seed in [("anal", "mean", 0), ("anal", 1, 1), ("anal", 2, 2), ("back", "mean", 9)]:
        name = catalogue.filename(kind, member)
        raw_dataset(seed=seed).to_netcdf(tmp_path / name, engine="h5netcdf")
    return tmp_path


class TestLocalBackend:
    """Local backend reading real NetCDF files."""

    def test_opens_and_postprocesses(self, files):
        src = make_source(backend="local", local_path=str(files))
        ds = src._get_dataset()
        assert set(ds.data_vars) == {"u", "t", "w", "gh", "sp"}
        assert list(ds["level"].values) == [1, 2, 3]
        assert ds["time"].values[0] == np.datetime64(catalogue.FIRST_DATE, "ns")
        np.testing.assert_array_equal(ds["t"].values, raw_dataset(seed=0)["temp"].values)

    def test_lazy_until_needed(self, files):
        src = make_source(backend="local", local_path=str(files), member=[1, 2])
        assert src._datasets == {}
        src._get_dataset(DATES)
        assert set(src._datasets) == {1, 2}

    def test_kind_selects_file(self, files):
        ds = make_source(backend="local", local_path=str(files), kind="back")._get_dataset()
        np.testing.assert_array_equal(ds["t"].values, raw_dataset(seed=9)["temp"].values)

    def test_member_list_reads_each_file(self, files):
        src = make_source(backend="local", local_path=str(files), member=[2, 1])
        ds = src._get_dataset(DATES)
        assert list(ds["number"].values) == [2, 1]
        t0 = np.datetime64(DATES[0], "ns")
        for i, seed in enumerate((2, 1)):
            expected = raw_dataset(seed=seed)["temp"].sel(time=T0_HOURS).values
            np.testing.assert_array_equal(ds["t"].isel(number=i).sel(time=t0).values, expected)

    def test_missing_file(self, files):
        src = make_source(backend="local", local_path=str(files), member=7)
        with pytest.raises(FileNotFoundError, match="alerav_v1.0.1_anal_mb07_201809-201812.nc"):
            src._get_dataset()

    def test_execute_valid_dates_from_files(self, files):
        src = make_source(backend="local", local_path=str(files), param=["t", "sp"])
        result = src.execute_valid_dates(DATES)
        assert len(result) == len(DATES) * (NL + 1)
        assert {f.get("parameter.variable") for f in result} == {"t", "sp"}


class TestRemoteBackendWithFileUrl:
    """The remote code path (fsspec + h5netcdf), served from a ``file://`` URL."""

    def test_opens_through_fsspec(self, files):
        src = make_source(base_url=files.as_uri())
        ds = src._get_dataset(DATES)
        assert len(src._files) == 1
        assert ds.sizes["time"] == 2
        np.testing.assert_array_equal(ds["sp"].values, raw_dataset(seed=0)["ps"].sel(time=DATE_HOURS).values)

    def test_execute_valid_dates(self, files):
        src = make_source(base_url=files.as_uri(), member=[1, 2], param=["t"])
        result = src.execute_valid_dates(DATES)
        assert len(result) == len(DATES) * NL * 2
        assert {f.get("ensemble.member") for f in result} == {"1", "2"}


class TestExecuteValidDates:
    """Run ``AleraVSource.execute_valid_dates`` through the real ``load_one``.

    Only ``_get_dataset`` is mocked, so the anemoi-datasets xarray loader and
    the earthkit-data 1.x xarray reader are exercised for real.
    """

    @pytest.fixture
    def dataset(self):
        return _postprocess_dataset(raw_dataset())

    def _run(self, dataset, dates=DATES, **kwargs):
        ctx = MagicMock()
        src = AleraVSource(ctx, **kwargs)
        with patch.object(AleraVSource, "_get_dataset", return_value=dataset):
            return ctx, src.execute_valid_dates(dates)

    def test_names_levels_dates(self, dataset):
        ctx, result = self._run(dataset)

        ctx.trace.assert_called()
        # u, t, w, gh on 3 levels plus sp, for each date
        assert len(result) == len(DATES) * (4 * NL + 1)
        got = {(f.get("parameter.variable"), f.get("vertical.level"), f.get("time.valid_datetime")) for f in result}
        expected = {
            (var, level, date)
            for date in DATES
            for var, level in [("sp", None)] + [(v, lev) for v in ("u", "t", "w", "gh") for lev in (1, 2, 3)]
        }
        assert got == expected

    def test_anemoi_style_names(self, dataset):
        _, result = self._run(dataset, param=["t", "sp"])
        names = {
            (
                f.get("parameter.variable")
                if f.get("vertical.level") is None
                else f"{f.get('parameter.variable')}_{int(f.get('vertical.level'))}"
            )
            for f in result
        }
        assert names == {"t_1", "t_2", "t_3", "sp"}

    def test_param_and_level_selection(self, dataset):
        _, result = self._run(dataset, param=["t"], level=[1, 3])
        assert len(result) == len(DATES) * 2
        assert {f.get("vertical.level") for f in result} == {1, 3}
        assert [f.get("time.valid_datetime") for f in result if f.get("vertical.level") == 1] == DATES

    def test_geography_values_and_units(self, dataset):
        _, result = self._run(dataset)

        lat_grid, lon_grid = np.meshgrid(catalogue.LATITUDES, catalogue.LONGITUDES, indexing="ij")
        units = {short: unit for short, unit in catalogue.VARIABLES.values()}
        pint_units = {"u": "meter / second", "t": "kelvin", "w": "pascal / second", "gh": "meter", "sp": "pascal"}

        for field in result:
            variable = field.get("parameter.variable")
            date = field.get("time.valid_datetime")
            level = field.get("vertical.level")

            lat, lon = field.geography.latlons(flatten=True)
            np.testing.assert_allclose(lat, lat_grid.ravel())  # ascending: south first
            np.testing.assert_allclose(lon, lon_grid.ravel())

            sel = {"time": np.datetime64(date, "ns")}
            if variable != "sp":
                sel["level"] = int(level)
            np.testing.assert_allclose(field.to_numpy(flatten=True), dataset[variable].sel(**sel).values.ravel())

            assert field.get("labels.units") == units[variable]
            assert str(field.get("parameter.units")) == pint_units[variable]

    def test_member_list_gives_ensemble_members(self):
        datasets = {m: _postprocess_dataset(raw_dataset(seed=m)) for m in (4, 9)}
        full = xr.concat(
            [datasets[m] for m in (4, 9)], dim=xr.DataArray([4, 9], dims="number", name="number"), join="exact"
        )
        _, result = self._run(full, member=[4, 9], param=["t", "sp"])

        assert len(result) == len(DATES) * (NL + 1) * 2
        assert {f.get("ensemble.member") for f in result} == {"4", "9"}
        for field in result:
            member = int(field.get("ensemble.member"))
            date = np.datetime64(field.get("time.valid_datetime"), "ns")
            if field.get("parameter.variable") == "sp":
                expected = datasets[member]["sp"].sel(time=date).values
            else:
                expected = datasets[member]["t"].sel(time=date, level=int(field.get("vertical.level"))).values
            np.testing.assert_allclose(field.to_numpy(flatten=True), expected.ravel())

    def test_dates_passed_to_get_dataset(self, dataset):
        src = AleraVSource(MagicMock(), param=["t"])
        with patch.object(AleraVSource, "_get_dataset", return_value=dataset) as get:
            src.execute_valid_dates(iter(DATES))
        get.assert_called_once_with(DATES, ["t"], None)

    def test_level_passed_to_get_dataset(self, dataset):
        src = AleraVSource(MagicMock(), param=["t"], level=[1, 3])
        with patch.object(AleraVSource, "_get_dataset", return_value=dataset) as get:
            src.execute_valid_dates(DATES)
        get.assert_called_once_with(DATES, ["t"], [1, 3])

    @pytest.mark.parametrize("level", [[1, 3], 2])
    def test_only_requested_levels_are_computed(self, level):
        """The level selection happens before ``compute``; the fields are unchanged."""
        full = _postprocess_dataset(raw_dataset())
        src = AleraVSource(MagicMock(), level=level)
        src._datasets["mean"] = full

        computed = []
        original = xr.Dataset.compute

        def spy(self, **kwargs):
            computed.append(self.sizes.get("level"))
            return original(self, **kwargs)

        with patch.object(xr.Dataset, "compute", spy):
            result = src.execute_valid_dates(DATES)

        wanted = [level] if isinstance(level, int) else level
        assert computed and all(size == len(wanted) for size in computed)

        # Same fields and values as selecting the levels afterwards
        assert len(result) == len(DATES) * (4 * len(wanted) + 1)  # surface field sp is unaffected
        assert {f.get("vertical.level") for f in result if f.get("parameter.variable") != "sp"} == set(wanted)
        for field in result:
            variable = field.get("parameter.variable")
            sel = {"time": np.datetime64(field.get("time.valid_datetime"), "ns")}
            if variable != "sp":
                sel["level"] = int(field.get("vertical.level"))
            np.testing.assert_array_equal(field.to_numpy(flatten=True), full[variable].sel(**sel).values.ravel())

    def test_missing_date_error(self, dataset):
        with pytest.raises(ValueError, match="no data for 1 requested date"):
            self._run(dataset, dates=[dt.datetime(2018, 9, 1, 6), dt.datetime(2020, 1, 1)])


@pytest.mark.network
class TestNetwork:
    """Read one time step of the real analysis mean from the CPS server."""

    def test_one_step_two_variables(self):
        date = dt.datetime(2018, 9, 1, 6)
        src = AleraVSource(MagicMock(), kind="anal", member="mean", param=["u", "sp"])
        result = src.execute_valid_dates([date])

        assert len(result) == 60 + 1
        names = {f.get("parameter.variable") for f in result}
        assert names == {"u", "sp"}
        levels = sorted(f.get("vertical.level") for f in result if f.get("parameter.variable") == "u")
        assert levels == list(range(1, 61))
        assert {f.get("time.valid_datetime") for f in result} == {date}

        lat_grid, lon_grid = np.meshgrid(catalogue.LATITUDES, catalogue.LONGITUDES, indexing="ij")
        for field in result:
            assert field.to_numpy(flatten=True).shape == (catalogue.NLAT * catalogue.NLON,)
            lat, lon = field.geography.latlons(flatten=True)
            np.testing.assert_allclose(lat, lat_grid.ravel(), atol=1e-6)
            np.testing.assert_allclose(lon, lon_grid.ravel(), atol=1e-6)
            assert np.isfinite(field.to_numpy(flatten=True)).all()

        sp = next(f for f in result if f.get("parameter.variable") == "sp")
        assert 1e6 < sp.to_numpy().mean() < 1e8  # Venus surface pressure ~9.2e6 Pa
        assert str(sp.get("parameter.units")) == "pascal"
