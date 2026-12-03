# ALERA-V Venus Dataset Configs for Anemoi

Recipe configs for creating anemoi-datasets from ALERA-V v1.0.1, an
experimental objective analysis of the Venus atmosphere (AFES-Venus model with
a LETKF assimilating Akatsuki UVI cloud-tracked winds; Fujisawa et al. 2026).

Two sources are provided:

- `alerav` reads the ALERA-V NetCDF files (remotely or from disk).
- `venus_forcings` computes solar forcings on the same grid, in two geometries
  (see [Forcings](#forcings)).

## Datasets

| Config | Content | Members | Forcings | Dates |
|---|---|---|---|---|
| `alerav.yaml` | Analysis, all variables | ensemble mean | model geometry | 2018-09-01T06:00 to 2018-12-31T18:00, 6 h |
| `alerav_ensemble.yaml` | Analysis, all variables | members 1 to 31 | model geometry | same |
| `alerav_smoke.yaml` | `t` and `sp` only, for a quick remote check | ensemble mean | both geometries | 2018-09-01T06:00 and T12:00 |

| Property | Value |
|---|---|
| Grid | 128 x 64 Gaussian (T42), 2.8125 deg in longitude, latitudes -87.86 to 87.86 (ascending, south first), longitudes 0 to 357.19 east |
| Vertical | 60 levels, see [Levels](#levels) |
| Time | 487 steps, every 6 h, 2018-09-01T06:00 to 2018-12-31T18:00 (real Earth calendar, no synthetic time axis) |
| Kinds | `anal` (analysis, default), `back` (6 h background forecast), `free` (free run) |
| Members | `mean`, `sprd` (ensemble spread), 1 to 31 |
| Files | one ~9.6 GB NetCDF4 per kind and member, `alerav_v1.0.1_{kind}_{member}_201809-201812.nc` with `member` one of `mean`, `sprd`, `mb01` to `mb31` |

Only v1.0.1 is supported (v1.0 had wrong `omg` and `ps`).

## Install

```bash
pip install "anemoi-plugins-extraterrestrial[venus]"
# building datasets (anemoi-datasets create) also needs the create dependencies:
pip install "anemoi-datasets[create]"
```

## Source options

```yaml
input:
  join:
    - alerav:
        kind: anal            # anal | back | free
        member: mean          # mean | sprd | 1-31 | [list of 1-31]
        backend: remote       # remote | local
        # local_path: /data/alerav     # backend local; else $ALERAV_LOCAL_ROOT
        # base_url: https://...        # backend remote; defaults to the CPS server
        param: [t, u, v, sp]  # optional, default all variables
        level: [1, 2, 3]      # optional, default all 60 levels
```

`param` and `level` are the usual anemoi-datasets xarray source selectors.

## Backends

| Backend | Value | Reads | Notes |
|---|---|---|---|
| Remote (default) | `remote` | HTTP range requests against the CPS server | Only the requested time steps and variables are transferred. The default base URL is `https://www.cps-jp.org/~akatsuki/pub/dataassim/alerav/alerav_v1.0.1/201809-201812/`; override with `base_url:`. |
| Local copy | `local` | Files in `local_path:` or `$ALERAV_LOCAL_ROOT` | Download the files you need from the same URL, keeping their names. No network is used. |

The files are opened lazily, once per member, and only when a build needs them.

## Time

Valid times are the Earth UTC times of the files and are used as they are, so
recipes use `frequency: 6h` and the exact bounds above. Requesting a date
outside the data (or off the 6-hourly grid) is an error.

## Variables

| Name | File name | Description | Units | Levels |
|---|---|---|---|---|
| `u` | `u` | Zonal wind | m s-1 | 1 to 60 |
| `v` | `v` | Meridional wind | m s-1 | 1 to 60 |
| `t` | `temp` | Temperature | K | 1 to 60 |
| `w` | `omg` | Pressure vertical velocity | Pa s-1 | 1 to 60 |
| `gh` | `gph` | Geopotential height (a height in m, not m2 s-2) | m | 1 to 60 |
| `sp` | `ps` | Surface pressure | Pa | none |

Anemoi variable names append the level index: `t_1` to `t_60`, `sp`. A recipe
with all variables has 5 x 60 + 1 = 301 variables.

## Levels

The file coordinate `plev` is renamed `level` and replaced by the integers 1 to
60 in file order, so **level 1 is the bottom** (8.64e6 Pa, a height of about
1 km) and level 60 the top (0.0046 Pa, about 119 km). The pressures are
kept as the coordinate `pressure` (Pa) of the dataset and are listed in
`anemoi.plugins.extraterrestrial.venus.catalogue.LEVEL_PRESSURES_PA`. Heights are
the global mean of `gph` on 2018-09-01T06:00 (analysis mean), rounded to 0.1 km;
they vary with time and place.

| Level | Pressure (Pa) | Height (km) | Level | Pressure (Pa) | Height (km) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8,640,729 | 1.0 | 31 | 15,814 | 60.7 |
| 2 | 7,588,160 | 3.0 | 32 | 10,802 | 62.7 |
| 3 | 6,643,054 | 5.0 | 33 | 7198 | 64.8 |
| 4 | 5,796,657 | 7.0 | 34 | 4678 | 66.8 |
| 5 | 5,040,741 | 9.0 | 35 | 2968 | 68.8 |
| 6 | 4,367,579 | 11.0 | 36 | 1840 | 70.8 |
| 7 | 3,769,931 | 13.0 | 37 | 1118 | 72.9 |
| 8 | 3,241,022 | 15.0 | 38 | 667.5 | 74.9 |
| 9 | 2,774,527 | 17.0 | 39 | 393.3 | 76.9 |
| 10 | 2,364,546 | 19.0 | 40 | 229.8 | 78.9 |
| 11 | 2,005,593 | 21.0 | 41 | 133.7 | 80.9 |
| 12 | 1,692,574 | 23.0 | 42 | 77.8 | 82.9 |
| 13 | 1,420,772 | 25.0 | 43 | 45.26 | 84.8 |
| 14 | 1,185,825 | 27.0 | 44 | 26.33 | 86.8 |
| 15 | 983,715 | 28.9 | 45 | 15.32 | 88.9 |
| 16 | 810,749 | 30.9 | 46 | 8.911 | 90.9 |
| 17 | 663,539 | 32.9 | 47 | 5.184 | 92.9 |
| 18 | 538,996 | 34.9 | 48 | 3.016 | 94.9 |
| 19 | 434,377 | 36.9 | 49 | 1.755 | 96.9 |
| 20 | 347,279 | 38.9 | 50 | 1.021 | 98.9 |
| 21 | 275,488 | 40.9 | 51 | 0.5938 | 100.9 |
| 22 | 216,904 | 42.9 | 52 | 0.3455 | 103.0 |
| 23 | 169,569 | 44.9 | 53 | 0.2010 | 105.0 |
| 24 | 131,628 | 46.9 | 54 | 0.1169 | 107.0 |
| 25 | 101,357 | 48.9 | 55 | 0.06802 | 109.0 |
| 26 | 77,287 | 50.9 | 56 | 0.03957 | 111.0 |
| 27 | 58,237 | 52.8 | 57 | 0.02302 | 113.0 |
| 28 | 43,252 | 54.8 | 58 | 0.01339 | 115.0 |
| 29 | 31,575 | 56.8 | 59 | 0.007791 | 117.0 |
| 30 | 22,597 | 58.7 | 60 | 0.004635 | 119.1 |

## Ensemble members

`member: [1, 2]` opens one file per member and stacks them as the anemoi
ensemble dimension (member numbers 1, 2). Memory use grows with the number of
members, so shorten the list or restrict `param` and `level` for large builds.
When joining with `venus_forcings`, pass `template: ${input.join.0.alerav}` to
the forcings (see [Forcings](#forcings)).

## Forcings

`venus_forcings` computes forcings on the ALERA-V grid (the order of the
`alerav` fields, so the two join cleanly). The choice between the two
geometries is yours: list the parameters you want. **Only the model geometry
matches ALERA-V.**

| Option | Description |
|---|---|
| `param` | Forcings to compute, see the table below. |
| `template` | Optional reference to the `alerav` source, `${input.join.0.alerav}` (adjust the index to its position in `join`). The grid is taken from its fields and every forcing is emitted once per ensemble member found there, with the same `ensemble.member` value as the data. **Required when `alerav` has a member list**, otherwise the ensemble cube is incomplete and the build fails with `Shape (...) does not match number of available fields`. Optional for `mean`, `sprd` or a single member (the catalogue grid is then used, which is identical). |
| `dataset` | Accepted for symmetry with `mars_forcings`; only `alerav`. |

```yaml
input:
  join:
    - alerav:
        member: [1, 2, 3]
    - venus_forcings:
        template: ${input.join.0.alerav}
        param: [cos_local_time, sin_local_time, insolation]
```

| Parameter | Geometry | Description | Units |
|---|---|---|---|
| `cos_local_time` | model | cos(2 pi LT / 24), LT = model local time | 1 |
| `sin_local_time` | model | sin(2 pi LT / 24) | 1 |
| `insolation` | model | top-of-atmosphere flux, `S0 max(0, cos(lat) cos(lon - lon_ss))`, `S0 = 1361 / 0.7233^2`, about 2601 | W m-2 |
| `cos_solar_longitude` | real orbit | cos(Ls) | 1 |
| `sin_solar_longitude` | real orbit | sin(Ls) | 1 |
| `insolation_orbital` | real orbit | `1361 / r^2 max(0, sin(lat) sin(dec) + cos(lat) cos(dec) cos(lon - lon_ss))` with real distance `r` (AU) and sub-solar latitude `dec` | W m-2 |

### Model geometry (matches AFES-Venus and ALERA-V)

The AFES-Venus model has no seasons: no orbital motion, no axial tilt, the
sub-solar point stays on the equator, the Sun-Venus distance is fixed and the
solar forcing is the same pattern shifted in longitude. The Sun moves
**westward** with a solar day of 117.007 Earth days (the model rotates
eastward, opposite to the real Venus). The phase of the model Sun was read from
the ALEDAS-V source code (Zenodo record 23386505, observation preparation
script):

```
lon_ss(h) = ((15.5 - (h + 16) / 21.93877551020408) * 2.8125) mod 360   [deg east]
LT        = (12 + (lon - lon_ss) / 15) mod 24                          [Venus hours]
```

with `h` the hours since 2018-09-01T00:00Z (`lon_ss` is 41.543 degrees east at
that time and 40.774 at 06Z). Local time uses the model longitude, so east of
the Sun is afternoon. Use `cos_local_time`, `sin_local_time` and `insolation`
for models of these data. The model itself prescribes a heating-rate profile,
not a flux, so `insolation` is a representative top-of-atmosphere flux for use
as an input feature.

### Real orbit (real Venus; not in the model)

`cos_solar_longitude`, `sin_solar_longitude` and `insolation_orbital` describe
the real planet: Ls, Sun-Venus distance and sub-solar latitude from Standish's
J2000 mean elements of Venus (valid 1800-2050) and the IAU 2015 pole,
checked against JPL Horizons (about 0.01 degrees in sub-solar latitude, 1e-5 AU
in distance). `Ls = 0` when the Sun crosses the Venus equator northwards and
`Ls = 90` at the northern maximum of the sub-solar latitude (about +2.64
degrees); the period is 224.70 days. In `insolation_orbital` the hour angle
still uses the **model** `lon_ss`, so the day and night pattern matches the
ALERA-V fields while the latitude dependence and the distance follow the real
orbit. ALERA-V has no seasonal cycle, so these parameters carry information the
model does not use. Offering them is a choice for users who want a real-orbit
signal; omit them if you want the model forcing only.

## Usage

```bash
# Quick check over HTTP: 2 dates, 2 variables (a few tens of MB)
anemoi-datasets create configs/venus/alerav_smoke.yaml smoke.zarr --overwrite
anemoi-datasets inspect smoke.zarr

# Analysis ensemble mean, all variables, with model-geometry forcings
anemoi-datasets create configs/venus/alerav.yaml \
    venus-alerav-anal-cps-2p8-2018-2018-6h-v1.zarr

# 31-member analysis ensemble
anemoi-datasets create configs/venus/alerav_ensemble.yaml \
    venus-alerav-anal-ens31-cps-2p8-2018-2018-6h-v1.zarr
```

To read downloaded files instead of the remote server, copy a recipe, add
`backend: local` to its `alerav` source and set `ALERAV_LOCAL_ROOT` (or
`local_path:`) to the directory holding them.

## Licence and citation

The data are released under CC-BY-4.0. Please cite:

- Fujisawa et al. (2026). Geoscience Data Journal, 13(3),
  [doi:10.1002/gdj3.70080](https://doi.org/10.1002/gdj3.70080)
- Data: [doi:10.5281/zenodo.23383461](https://doi.org/10.5281/zenodo.23383461)
- Code (ALEDAS-V): Zenodo record
  [23386505](https://zenodo.org/records/23386505)

The recipes carry this attribution in their `attribution:` field.
