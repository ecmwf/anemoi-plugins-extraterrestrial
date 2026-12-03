# SPDX-FileCopyrightText: 2026 Anemoi contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Venus forcings source.

No network access is needed.
"""

import datetime as dt
from unittest.mock import MagicMock

import numpy as np
import pytest

from anemoi.plugins.extraterrestrial.venus import catalogue
from anemoi.plugins.extraterrestrial.venus.forcings import MODEL_EPOCH
from anemoi.plugins.extraterrestrial.venus.forcings import MODEL_SOLAR_DAY_D
from anemoi.plugins.extraterrestrial.venus.forcings import S0_VENUS
from anemoi.plugins.extraterrestrial.venus.forcings import SOLAR_CONSTANT_1AU
from anemoi.plugins.extraterrestrial.venus.forcings import VenusForcingMaker
from anemoi.plugins.extraterrestrial.venus.forcings import VenusForcingsSource
from anemoi.plugins.extraterrestrial.venus.forcings import heliocentric_distance
from anemoi.plugins.extraterrestrial.venus.forcings import solar_longitude
from anemoi.plugins.extraterrestrial.venus.forcings import subsolar_latitude
from anemoi.plugins.extraterrestrial.venus.forcings import subsolar_longitude

T0 = dt.datetime(2018, 9, 1, 0)
T6 = dt.datetime(2018, 9, 1, 6)
ALL_PARAMS = sorted(VenusForcingMaker.SUPPORTED)


def _angle_diff(a, b):
    """Smallest absolute difference between two angles in degrees."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


class TestSubsolarLongitude:
    """Model sun phase from the ALEDAS-V source."""

    def test_reference_values(self):
        assert subsolar_longitude(T0) == pytest.approx(41.543, abs=1e-3)
        assert subsolar_longitude(T6) == pytest.approx(40.774, abs=1e-3)

    def test_westward_rate(self):
        step = subsolar_longitude(T0) - subsolar_longitude(T0 + dt.timedelta(hours=1))
        assert step == pytest.approx(0.128199, abs=5e-6)  # exactly 2.8125 / 21.93877551 = 0.1281977
        assert step == pytest.approx(2.8125 / 21.93877551020408, abs=1e-12)

    def test_period_is_solar_day(self):
        assert MODEL_SOLAR_DAY_D == pytest.approx(117.007, abs=1e-3)
        later = T0 + dt.timedelta(days=MODEL_SOLAR_DAY_D)
        assert _angle_diff(subsolar_longitude(later), subsolar_longitude(T0)) < 1e-6

    def test_in_range_and_extrapolates(self):
        for date in (dt.datetime(2000, 1, 1), dt.datetime(2018, 12, 31, 18), dt.datetime(2050, 6, 1, 7)):
            assert 0.0 <= subsolar_longitude(date) < 360.0

    def test_accepts_str_numpy_and_aware_datetimes(self):
        expected = subsolar_longitude(T6)
        assert subsolar_longitude("2018-09-01T06:00:00") == pytest.approx(expected)
        assert subsolar_longitude(np.datetime64("2018-09-01T06:00:00")) == pytest.approx(expected)
        aware = dt.datetime(2018, 9, 1, 8, tzinfo=dt.timezone(dt.timedelta(hours=2)))
        assert subsolar_longitude(aware) == pytest.approx(expected)

    def test_epoch(self):
        assert MODEL_EPOCH == T0


class TestModelGeometry:
    """Local time and model insolation."""

    @pytest.fixture
    def maker(self):
        return VenusForcingMaker(np.array([0.0, 0.0, 45.0, -45.0]), np.array([10.0, 100.0, 200.0, 200.0]))

    def test_local_time_period(self):
        maker = VenusForcingMaker(np.array([0.0]), np.array([77.0]))
        period = dt.timedelta(days=MODEL_SOLAR_DAY_D)
        date = dt.datetime(2018, 10, 5, 3)
        np.testing.assert_allclose(maker.cos_local_time(date), maker.cos_local_time(date + period), atol=1e-9)
        np.testing.assert_allclose(maker.sin_local_time(date), maker.sin_local_time(date + period), atol=1e-9)
        # Half a solar day later the local time differs by 12 h.
        half = date + period / 2
        np.testing.assert_allclose(maker.cos_local_time(half), -maker.cos_local_time(date), atol=1e-9)

    def test_noon_at_subsolar_point(self):
        lon_ss = subsolar_longitude(T6)
        maker = VenusForcingMaker(np.zeros(2), np.array([lon_ss, lon_ss + 90.0]))
        np.testing.assert_allclose(maker.local_time_hours(T6), [12.0, 18.0], atol=1e-9)
        np.testing.assert_allclose(maker.cos_local_time(T6), [-1.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(maker.sin_local_time(T6), [0.0, -1.0], atol=1e-9)

    def test_east_of_sun_is_afternoon(self):
        """The Sun moves west, so points east of it are in the afternoon."""
        lon_ss = subsolar_longitude(T6)
        maker = VenusForcingMaker(np.zeros(1), np.array([lon_ss + 15.0]))
        assert maker.local_time_hours(T6)[0] == pytest.approx(13.0)
        # The Sun drifts west by 0.128 deg/h, so the local time of a fixed point
        # advances by 24 * 0.128198 / 15 = 0.205 Venus hours per Earth day.
        later = T6 + dt.timedelta(hours=24)
        assert maker.local_time_hours(later)[0] == pytest.approx(13.0 + 24 * 0.1281977 / 15.0, abs=1e-4)

    def test_trig_identity(self, maker):
        date = dt.datetime(2018, 11, 3, 5)
        np.testing.assert_allclose(maker.cos_local_time(date) ** 2 + maker.sin_local_time(date) ** 2, 1.0)

    def test_insolation_maximum_and_night(self):
        lon_ss = subsolar_longitude(T6)
        lats = np.array([0.0, 0.0, 0.0, 0.0, 60.0])
        lons = np.array([lon_ss, lon_ss + 90.0, lon_ss + 180.0, lon_ss - 120.0, lon_ss])
        values = VenusForcingMaker(lats, lons).insolation(T6)
        assert values[0] == pytest.approx(S0_VENUS)
        assert values[1] == pytest.approx(0.0, abs=1e-9)  # terminator
        assert values[2] == 0.0  # midnight
        assert values[3] == 0.0  # night side
        assert values[4] == pytest.approx(S0_VENUS * 0.5)
        assert S0_VENUS == pytest.approx(1361.0 / 0.7233**2)
        assert 2600 < S0_VENUS < 2603

    def test_insolation_range_and_hemispheric_symmetry(self):
        lats = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(8)[0]))
        lat_grid, lon_grid = np.meshgrid(lats, np.arange(0, 360, 22.5), indexing="ij")
        date = dt.datetime(2018, 10, 20, 11)
        values = VenusForcingMaker(lat_grid.ravel(), lon_grid.ravel()).insolation(date).reshape(lat_grid.shape)
        assert values.min() >= 0.0
        assert values.max() <= S0_VENUS
        np.testing.assert_allclose(values, values[::-1], atol=1e-9)

    def test_insolation_independent_of_season(self):
        """No seasons in the model: the same pattern one orbit later in the solar day phase."""
        maker = VenusForcingMaker(np.array([20.0, -30.0]), np.array([50.0, 300.0]))
        a = dt.datetime(2018, 9, 15, 6)
        b = a + dt.timedelta(days=MODEL_SOLAR_DAY_D)
        np.testing.assert_allclose(maker.insolation(a), maker.insolation(b), atol=1e-6)


class TestRealOrbit:
    """Solar longitude, distance, declination."""

    def test_horizons_check_values(self):
        """JPL Horizons, 2018-09-01T06Z: sub-solar latitude 2.433 deg, r = 0.728212 AU."""
        assert subsolar_latitude(T6) == pytest.approx(2.433, abs=0.01)
        assert heliocentric_distance(T6) == pytest.approx(0.728212, abs=5e-5)

    def test_ls_period(self):
        period = 224.70079922  # days, orbital sidereal period
        for start in (dt.datetime(2018, 1, 1), dt.datetime(2018, 9, 1, 6)):
            assert _angle_diff(solar_longitude(start), solar_longitude(start + dt.timedelta(days=period))) < 0.05
            # A quarter of the way round Ls has moved by about 90 degrees.
            quarter = _angle_diff(solar_longitude(start + dt.timedelta(days=period / 4)), solar_longitude(start))
            assert quarter == pytest.approx(90.0, abs=6.0)

    def test_ls_value_and_rate(self):
        """Hand check from the geometry notes: Ls ~ 67.7 deg (+-0.5) at 2018-09-01T06Z, +1.60 deg/day."""
        assert solar_longitude(T6) == pytest.approx(67.7, abs=1.0)
        rate = solar_longitude(T6 + dt.timedelta(days=1)) - solar_longitude(T6)
        assert rate == pytest.approx(1.602, abs=0.03)

    def test_declination_follows_ls(self):
        """sin(dec) = sin(alpha) sin(Ls) with alpha the angle between pole and orbit normal."""
        sin_alpha = np.sin(np.deg2rad(2.65))
        for days in range(0, 225, 15):
            date = dt.datetime(2018, 1, 1) + dt.timedelta(days=days)
            dec = np.sin(np.deg2rad(subsolar_latitude(date)))
            assert dec == pytest.approx(sin_alpha * np.sin(np.deg2rad(solar_longitude(date))), abs=2e-3)
            assert abs(subsolar_latitude(date)) < 2.7

    def test_distance_range(self):
        dates = [dt.datetime(2018, 1, 1) + dt.timedelta(days=d) for d in range(0, 450, 5)]
        r = np.array([heliocentric_distance(d) for d in dates])
        a, e = 0.72333566, 0.00677672
        assert r.min() >= a * (1 - e) - 1e-6
        assert r.max() <= a * (1 + e) + 1e-6
        assert r.max() - r.min() > 0.9 * 2 * a * e

    def test_trig_identity_and_uniform(self):
        maker = VenusForcingMaker(np.array([0.0, 45.0, -60.0]), np.array([0.0, 90.0, 270.0]))
        for days in range(0, 300, 37):
            date = dt.datetime(2018, 3, 1) + dt.timedelta(days=days)
            cos_ls, sin_ls = maker.cos_solar_longitude(date), maker.sin_solar_longitude(date)
            np.testing.assert_allclose(cos_ls**2 + sin_ls**2, 1.0)
            assert np.all(cos_ls == cos_ls[0])
            assert np.all(sin_ls == sin_ls[0])

    def test_insolation_orbital_uses_distance_and_declination(self):
        lon_ss = subsolar_longitude(T6)
        # Sub-solar longitude on the equator: cos(zenith) = cos(dec).
        maker = VenusForcingMaker(np.array([0.0, 0.0]), np.array([lon_ss, lon_ss + 180.0]))
        r = heliocentric_distance(T6)
        dec = np.deg2rad(subsolar_latitude(T6))
        values = maker.insolation_orbital(T6)
        assert values[0] == pytest.approx(SOLAR_CONSTANT_1AU / r**2 * np.cos(dec))
        assert values[1] == 0.0
        # Relative to the model insolation at the same point.
        ratio = values[0] / maker.insolation(T6)[0]
        assert ratio == pytest.approx((0.7233 / r) ** 2 * np.cos(dec))
        assert ratio != pytest.approx(1.0, abs=1e-3)

    def test_insolation_orbital_hemispheres_differ_by_declination(self):
        """With the Sun in the northern hemisphere, a northern point gets more than its southern mirror."""
        lon_ss = subsolar_longitude(T6)
        maker = VenusForcingMaker(np.array([80.0, -80.0]), np.array([lon_ss, lon_ss]))
        north, south = maker.insolation_orbital(T6)
        assert subsolar_latitude(T6) > 0
        assert north > south >= 0.0
        # The model insolation is symmetric.
        model_n, model_s = maker.insolation(T6)
        assert model_n == pytest.approx(model_s)

    def test_insolation_orbital_nonnegative(self):
        lat_grid, lon_grid = np.meshgrid(np.linspace(-90, 90, 19), np.arange(0, 360, 30.0), indexing="ij")
        maker = VenusForcingMaker(lat_grid.ravel(), lon_grid.ravel())
        values = maker.insolation_orbital(dt.datetime(2018, 12, 1))
        assert values.min() >= 0.0
        assert values.max() < 2700.0


class TestSourceValidation:
    def test_supported_set(self):
        assert VenusForcingMaker.SUPPORTED == {
            "cos_local_time",
            "sin_local_time",
            "insolation",
            "cos_solar_longitude",
            "sin_solar_longitude",
            "insolation_orbital",
        }

    def test_unknown_param(self):
        with pytest.raises(ValueError, match="Unknown venus_forcings param") as exc:
            VenusForcingsSource(MagicMock(), param=["cos_local_time", "cos_sol_of_year"])
        message = str(exc.value)
        assert "cos_sol_of_year" in message
        for name in ALL_PARAMS:
            assert name in message

    def test_unknown_dataset(self):
        with pytest.raises(ValueError, match="only 'alerav'"):
            VenusForcingsSource(MagicMock(), param=["insolation"], dataset="macda")

    def test_dataset_alerav_and_string_param(self):
        source = VenusForcingsSource(MagicMock(), param="insolation", dataset="alerav")
        assert source.param == ["insolation"]


class TestSourceExecute:
    DATES = [dt.datetime(2018, 9, 1, 6), dt.datetime(2018, 9, 1, 12)]

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls):
        source = VenusForcingsSource(MagicMock(), param=ALL_PARAMS)
        return source.execute_valid_dates(cls.DATES)

    def test_all_params_and_dates(self, result):
        assert len(result) == len(self.DATES) * len(ALL_PARAMS)
        pairs = [(f.get("time.valid_datetime"), f.get("parameter.variable")) for f in result]
        assert pairs == [(d, p) for d in self.DATES for p in ALL_PARAMS]

    def test_grid_matches_alerav_source_order(self, result):
        """Same flattened order as AleraVSource fields: ascending latitude, longitude fastest."""
        lat_grid, lon_grid = np.meshgrid(catalogue.LATITUDES, catalogue.LONGITUDES, indexing="ij")
        for field in result:
            lat, lon = field.geography.latlons(flatten=True)
            np.testing.assert_allclose(lat, lat_grid.ravel())
            np.testing.assert_allclose(lon, lon_grid.ravel())
            assert field.to_numpy(flatten=True).shape == (catalogue.NLAT * catalogue.NLON,)

    def test_values_match_maker(self, result):
        lat_grid, lon_grid = np.meshgrid(catalogue.LATITUDES, catalogue.LONGITUDES, indexing="ij")
        maker = VenusForcingMaker(lat_grid.ravel(), lon_grid.ravel())
        for field in result:
            expected = getattr(maker, field.get("parameter.variable"))(field.get("time.valid_datetime"))
            np.testing.assert_allclose(field.to_numpy(flatten=True), expected, atol=1e-9)
            assert np.isfinite(field.to_numpy(flatten=True)).all()

    def test_units(self, result):
        for field in result:
            name = field.get("parameter.variable")
            if name.startswith("insolation"):
                assert str(field.get("parameter.units")) == "watt / meter ** 2"
            else:
                assert str(field.get("parameter.units")) == "dimensionless"

    def test_model_noon_on_grid(self, result):
        """The local-time forcings agree with the model insolation: noon cell is the brightest."""
        for date in self.DATES:
            fields = {f.get("parameter.variable"): f for f in result if f.get("time.valid_datetime") == date}
            insolation = fields["insolation"].to_numpy(flatten=True)
            cos_lt = fields["cos_local_time"].to_numpy(flatten=True)
            assert cos_lt[np.argmax(insolation)] < -0.95  # LT close to 12
            assert (cos_lt[insolation > 0.0] < 1e-9).all()  # lit side only between 06 and 18 LT

    def test_no_template_has_no_member(self, result):
        """Unchanged default: catalogue grid, no ensemble member set."""
        assert {f.get("ensemble.member", default=None) for f in result} <= {None, "0"}
        assert VenusForcingsSource(MagicMock(), param=["insolation"]).template is None

    def test_dates_as_strings_and_empty(self):
        source = VenusForcingsSource(MagicMock(), param=["insolation"])
        result = source.execute_valid_dates(["2018-09-01T06:00:00"])
        assert [f.get("time.valid_datetime") for f in result] == [T6]
        assert len(source.execute_valid_dates([])) == 0


class TestTemplate:
    """``template`` mode: grid and ensemble members come from another source."""

    DATES = [dt.datetime(2018, 9, 1, 6), dt.datetime(2018, 9, 1, 12)]
    PARAMS = ["cos_local_time", "insolation", "insolation_orbital"]

    @staticmethod
    def alerav_fields(member):
        """Fields of the ``alerav`` source for a member (list), with synthetic data."""
        from unittest.mock import patch

        import xarray as xr

        from anemoi.plugins.extraterrestrial.venus.source import AleraVSource
        from anemoi.plugins.extraterrestrial.venus.source import _postprocess_dataset

        from .test_source import DATES
        from .test_source import raw_dataset

        if isinstance(member, list):
            parts = [_postprocess_dataset(raw_dataset(seed=m)) for m in member]
            ds = xr.concat(parts, dim=xr.DataArray(member, dims="number", name="number"), join="exact")
        else:
            ds = _postprocess_dataset(raw_dataset())
        with patch.object(AleraVSource, "_get_dataset", return_value=ds):
            return AleraVSource(MagicMock(), member=member, param=["sp"]).execute_valid_dates(DATES)

    def test_members_replicated(self):
        template = self.alerav_fields([3, 1])
        source = VenusForcingsSource(MagicMock(), param=self.PARAMS, template=template)
        result = source.execute_valid_dates(self.DATES)

        assert len(result) == len(self.DATES) * len(self.PARAMS) * 2
        # sorted by member number, then date, parameter; every combination once
        got = [(f.get("time.valid_datetime"), f.get("parameter.variable"), f.get("ensemble.member")) for f in result]
        assert got == [(d, p, m) for d in self.DATES for p in self.PARAMS for m in ("1", "3")]

    def test_member_values_match_template_members(self):
        template = self.alerav_fields([2, 1])
        members_in_template = {f.get("ensemble.member") for f in template}
        result = VenusForcingsSource(MagicMock(), param=self.PARAMS, template=template).execute_valid_dates(self.DATES)
        assert {f.get("ensemble.member") for f in result} == members_in_template == {"1", "2"}
        assert all(isinstance(f.get("ensemble.member"), str) for f in result)

    def test_values_and_grid_identical_across_members(self):
        template = self.alerav_fields([1, 2])
        result = VenusForcingsSource(MagicMock(), param=self.PARAMS, template=template).execute_valid_dates(self.DATES)
        lat_grid, lon_grid = np.meshgrid(catalogue.LATITUDES, catalogue.LONGITUDES, indexing="ij")
        maker = VenusForcingMaker(lat_grid.ravel(), lon_grid.ravel())
        for field in result:
            lat, lon = field.geography.latlons(flatten=True)
            np.testing.assert_allclose(lat, lat_grid.ravel())
            np.testing.assert_allclose(lon, lon_grid.ravel())
            expected = getattr(maker, field.get("parameter.variable"))(field.get("time.valid_datetime"))
            np.testing.assert_allclose(field.to_numpy(flatten=True), expected, atol=1e-9)

    def test_matches_no_template_values(self):
        plain = VenusForcingsSource(MagicMock(), param=self.PARAMS).execute_valid_dates(self.DATES)
        templated = VenusForcingsSource(
            MagicMock(), param=self.PARAMS, template=self.alerav_fields([1])
        ).execute_valid_dates(self.DATES)
        assert len(plain) == len(templated)
        for a, b in zip(plain, templated, strict=True):
            assert a.get("parameter.variable") == b.get("parameter.variable")
            np.testing.assert_array_equal(a.to_numpy(flatten=True), b.to_numpy(flatten=True))

    def test_deterministic_template_gives_no_members(self):
        template = self.alerav_fields("mean")
        result = VenusForcingsSource(MagicMock(), param=["insolation"], template=template).execute_valid_dates(
            self.DATES
        )
        assert len(result) == len(self.DATES)
        assert {f.get("ensemble.member", default=None) for f in result} <= {None, "0"}

    def test_grid_comes_from_template(self):
        from earthkit.data import from_source

        lats = np.array([-10.0, 0.0, 10.0, 20.0])
        lons = np.array([0.0, 90.0, 180.0, 270.0])
        template = from_source(
            "forcings", latitudes=lats, longitudes=lons, date=[self.DATES[0]], param=["cos_latitude"]
        ).to_fieldlist()
        result = VenusForcingsSource(MagicMock(), param=["insolation"], template=template).execute_valid_dates(
            self.DATES
        )
        assert len(result) == len(self.DATES)
        for field in result:
            lat, lon = field.geography.latlons(flatten=True)
            np.testing.assert_allclose(lat, lats)
            np.testing.assert_allclose(lon, lons)
            expected = VenusForcingMaker(lats, lons).insolation(field.get("time.valid_datetime"))
            np.testing.assert_allclose(field.to_numpy(flatten=True), expected, atol=1e-9)

    def test_dataset_option_still_works_with_template(self):
        source = VenusForcingsSource(
            MagicMock(), param="insolation", dataset="alerav", template=self.alerav_fields([1, 2])
        )
        assert len(source.execute_valid_dates(self.DATES)) == len(self.DATES) * 2

    def test_empty_template_is_an_error(self):
        from anemoi.transform.fields import new_fieldlist_from_list

        source = VenusForcingsSource(MagicMock(), param=["insolation"], template=new_fieldlist_from_list([]))
        with pytest.raises(ValueError, match="template has no fields"):
            source.execute_valid_dates(self.DATES)
