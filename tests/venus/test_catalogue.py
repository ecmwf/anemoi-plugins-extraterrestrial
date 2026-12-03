# SPDX-FileCopyrightText: 2026 Anemoi contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ALERA-V catalogue.

Offline: the reference values below were read once from the header of
``alerav_v1.0.1_anal_mean_201809-201812.nc``.
"""

from __future__ import annotations

import datetime

import numpy as np
import pytest

from anemoi.plugins.extraterrestrial.venus import catalogue as cat


class TestGrid:
    """Grid shape and coordinates."""

    def test_shapes(self):
        assert cat.NLAT == 64
        assert cat.NLON == 128
        assert cat.LATITUDES.shape == (64,)
        assert cat.LONGITUDES.shape == (128,)

    def test_latitudes_match_header(self):
        start = [-87.86379884, -85.09652699, -82.31291295]
        end = [82.31291295, 85.09652699, 87.86379884]
        np.testing.assert_allclose(cat.LATITUDES[:3], start, atol=1e-6)
        np.testing.assert_allclose(cat.LATITUDES[-3:], end, atol=1e-6)

    def test_latitudes_ascending_and_symmetric(self):
        assert np.all(np.diff(cat.LATITUDES) > 0)
        np.testing.assert_allclose(cat.LATITUDES, -cat.LATITUDES[::-1], atol=1e-12)

    def test_longitudes(self):
        assert cat.LONGITUDES[0] == 0.0
        assert cat.LONGITUDES[1] == 2.8125
        assert cat.LONGITUDES[-1] == 357.1875
        np.testing.assert_allclose(np.diff(cat.LONGITUDES), 2.8125)


class TestLevels:
    """Vertical levels."""

    def test_count(self):
        assert len(cat.LEVEL_PRESSURES_PA) == 60

    def test_strictly_decreasing(self):
        assert np.all(np.diff(np.asarray(cat.LEVEL_PRESSURES_PA)) < 0)

    def test_ends(self):
        assert cat.LEVEL_PRESSURES_PA[0] == pytest.approx(8.64e6, rel=1e-3)
        assert cat.LEVEL_PRESSURES_PA[-1] == pytest.approx(0.004635, rel=1e-3)


class TestDates:
    """Time axis."""

    def test_bounds(self):
        assert cat.FIRST_DATE == datetime.datetime(2018, 9, 1, 6)
        assert cat.LAST_DATE == datetime.datetime(2018, 12, 31, 18)

    def test_hours_since_epoch(self):
        epoch = datetime.datetime(2000, 1, 1, 12)
        assert (cat.FIRST_DATE - epoch) // datetime.timedelta(hours=1) == 163626
        assert (cat.LAST_DATE - epoch) // datetime.timedelta(hours=1) == 166542

    def test_487_steps(self):
        step = datetime.timedelta(hours=cat.FREQUENCY_H)
        span = cat.LAST_DATE - cat.FIRST_DATE
        assert span % step == datetime.timedelta(0)
        assert span // step + 1 == 487


class TestFiles:
    """Member tokens and file names."""

    @pytest.mark.parametrize(
        ("member", "token"),
        [("mean", "mean"), ("sprd", "sprd"), (1, "mb01"), (9, "mb09"), (31, "mb31"), ("mb05", "mb05")],
    )
    def test_member_token(self, member, token):
        assert cat.member_token(member) == token

    @pytest.mark.parametrize("member", [0, 32, -1, "foo", "mb00", "mb32", "1", 1.0, None, True])
    def test_member_token_invalid(self, member):
        with pytest.raises(ValueError, match="member"):
            cat.member_token(member)

    def test_filename(self):
        assert cat.filename("anal", "mean") == "alerav_v1.0.1_anal_mean_201809-201812.nc"
        assert cat.filename("free", 12) == "alerav_v1.0.1_free_mb12_201809-201812.nc"
        assert cat.filename("back", "sprd") == "alerav_v1.0.1_back_sprd_201809-201812.nc"

    def test_filename_invalid_kind(self):
        with pytest.raises(ValueError, match="kind"):
            cat.filename("qsol", "mean")

    def test_filename_invalid_member(self):
        with pytest.raises(ValueError, match="member"):
            cat.filename("anal", 99)

    def test_default_base_url(self):
        assert cat.DEFAULT_BASE_URL.endswith("/alerav_v1.0.1/201809-201812/")
        assert cat.VERSION in cat.FILE_PATTERN
        assert cat.PERIOD in cat.FILE_PATTERN

    def test_members_and_kinds(self):
        assert cat.KINDS == ("anal", "back", "free")
        assert len(cat.MEMBERS) == 33
        assert cat.MEMBERS[:2] == ("mean", "sprd")
        assert cat.MEMBERS[-1] == "mb31"


class TestVariables:
    """Variable metadata."""

    def test_variables(self):
        assert cat.VARIABLES == {
            "u": ("u", "m s-1"),
            "v": ("v", "m s-1"),
            "temp": ("t", "K"),
            "omg": ("w", "Pa s-1"),
            "gph": ("gh", "m"),
            "ps": ("sp", "Pa"),
        }

    def test_covers_all_raw_variables(self):
        assert set(cat.VARIABLES) == set(cat.LEVEL_VARIABLES) | set(cat.SURFACE_VARIABLES)
