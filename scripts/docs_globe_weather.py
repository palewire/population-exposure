"""Calculate one peak UTCI grid per day from the public ARCO-ERA5 archive.

The method and wind limits are the same as `notebooks/hottest-day-heat-stress.py`.
Checking July 22, 2024 against the grid saved by that notebook proves the two
agree.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
FIELDS = {
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "ssrd": "surface_solar_radiation_downwards",
    "ssr": "surface_net_solar_radiation",
    "strd": "surface_thermal_radiation_downwards",
    "str": "surface_net_thermal_radiation",
    "fdir": "total_sky_direct_solar_radiation_at_surface",
}
# UTCI is only defined for 10 m wind speeds from 0.5 to 17 meters per second.
# Calm air is raised to the floor. Hours with wind above the ceiling are left
# out of the peak.
WIND_FLOOR = 0.5
WIND_CEILING = 17.0
NOTEBOOK_GRID = (
    Path(__file__).parent.parent / "notebooks" / "data" / "utci-2024-07-22.csv.gz"
)


def supported_wind(speed: np.ndarray) -> np.ndarray:
    """Prepare wind speeds for UTCI.

    Args:
        speed: Array of 10 m wind speeds in meters per second.

    Returns:
        A copy with speeds below 0.5 raised to 0.5 and speeds above 17 set to
        NaN, so the hour is skipped.

    Examples:
        >>> supported_wind(np.array([0.0, 5.0, 20.0]))
        array([0.5, 5. , nan])
    """
    return np.where(speed > WIND_CEILING, np.nan, np.maximum(speed, WIND_FLOOR))


def daily_peak(era5: xr.Dataset, day: pd.Timestamp) -> np.ndarray:
    """Calculate each cell's highest UTCI over one day.

    Args:
        era5: The opened ERA5 archive.
        day: Midnight UTC at the start of the day.

    Returns:
        A latitude by longitude array of peak UTCI in degrees Celsius.

    Examples:
        >>> daily_peak(era5, pd.Timestamp("2024-07-22"))  # doctest: +SKIP
    """
    # Imported here so the helpers below can be tested without these packages.
    import thermofeel as tf
    from earthkit.meteo import solar, wind

    hours = era5[list(FIELDS.values())].sel(
        time=slice(day, day + pd.Timedelta(hours=23))
    )
    hours = hours.load()
    longitude, latitude = np.meshgrid(hours.longitude.values, hours.latitude.values)
    peak = None
    for step, when in enumerate(pd.to_datetime(hours.time.values)):
        hour = {
            name: hours[source].isel(time=step).values
            for name, source in FIELDS.items()
        }
        end = when.to_pydatetime()
        cossza = solar.cos_solar_zenith_angle_integrated(
            end - dt.timedelta(hours=1), end, latitude, longitude
        )
        # ERA5 radiation is stored as joules per square meter per hour.
        ssrd, ssr, strd, strr, fdir = (
            hour[name] / 3600.0 for name in ("ssrd", "ssr", "strd", "str", "fdir")
        )
        mean_radiant = tf.calculate_mean_radiant_temperature(
            ssrd, ssr, tf.approximate_dsrp(fdir, cossza), strd, fdir, strr, cossza
        )
        speed = wind.speed(hour["u10"], hour["v10"])
        utci = tf.kelvin_to_celsius(
            tf.calculate_utci(
                hour["t2m"], supported_wind(speed), mean_radiant, hour["d2m"]
            )
        )
        peak = utci if peak is None else np.fmax(peak, utci)
    return peak


def check_against_notebook(
    peak: np.ndarray, latitude: np.ndarray, longitude: np.ndarray
) -> float:
    """Compare a July 22, 2024 grid with the one saved by the notebook.

    Args:
        peak: Latitude by longitude peak UTCI for July 22, 2024.
        latitude: Latitude of each row.
        longitude: Longitude of each column.

    Returns:
        The largest absolute difference in degrees Celsius, over the cells that
        have a value in both grids.

    Raises:
        ValueError: If the two grids cover different cells, or if one has a
            missing value where the other does not.

    Examples:
        >>> check_against_notebook(peak, latitude, longitude)  # doctest: +SKIP
    """
    saved = pd.read_csv(NOTEBOOK_GRID)
    lon, lat = np.meshgrid(longitude, latitude)
    mine = pd.DataFrame(
        {
            "longitude": lon.ravel().round(2),
            "latitude": lat.ravel().round(2),
            "mine": peak.ravel(),
        }
    )
    both = saved.merge(
        mine,
        on=["longitude", "latitude"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if (both["_merge"] != "both").any():
        raise ValueError("The grids do not cover the same cells as the notebook's.")
    if (both["utci_max_c"].isna() != both["mine"].isna()).any():
        raise ValueError("The grids have missing values in different cells.")
    return float((both["utci_max_c"] - both["mine"]).abs().max())


def main() -> None:
    """Save one peak UTCI grid per day.

    Raises:
        ValueError: If the grid for July 22, 2024 differs from the notebook's.

    Examples:
        >>> main()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Folder for one .npz file per day")
    parser.add_argument("--start", default="2024-07-19", help="First day")
    parser.add_argument("--end", default="2024-07-25", help="Last day")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    era5 = None
    notebook_day = pd.Timestamp("2024-07-22")
    # Do July 22 first, so a mismatch with the notebook stops the run early.
    days = sorted(pd.date_range(args.start, args.end), key=lambda d: d != notebook_day)
    for day in days:
        path = args.output / f"utci-{day:%Y-%m-%d}.npz"
        cached = path.exists()
        if cached and day != notebook_day:
            print(f"{day:%Y-%m-%d}: already saved")
            continue
        if cached:
            with np.load(path) as grid:
                peak, latitude, longitude = (
                    grid["utci"],
                    grid["latitude"],
                    grid["longitude"],
                )
        else:
            if era5 is None:
                era5 = xr.open_zarr(
                    ERA5, chunks=None, storage_options={"token": "anon"}
                )
            peak = daily_peak(era5, day).astype("float32")
            latitude, longitude = era5.latitude.values, era5.longitude.values

        if day == notebook_day:
            worst = check_against_notebook(peak, latitude, longitude)
            print(f"{day:%Y-%m-%d}: largest difference from notebook {worst:.5f} C")
            if worst > 1e-3:
                raise ValueError("July 22 does not match the notebook's saved grid.")
        if cached:
            print(f"{day:%Y-%m-%d}: already saved")
            continue
        np.savez_compressed(path, utci=peak, latitude=latitude, longitude=longitude)
        print(f"{day:%Y-%m-%d}: saved, hottest cell {np.nanmax(peak):.1f} C")


if __name__ == "__main__":
    main()
