"""Calculate July 22, 2024 peak UTCI from the public ARCO-ERA5 archive."""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import thermofeel as tf
import xarray as xr
from earthkit.meteo import solar, wind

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


def main() -> None:
    """Calculate and save daily peak UTCI using the notebook's wind limits.

    Raises:
        ValueError: If no hours were processed or the resulting grid is invalid.

    Examples:
        >>> main()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Output CSV, optionally ending in .gz"
    )
    args = parser.parse_args()
    era5 = xr.open_zarr(
        "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
        chunks=None,
        storage_options={"token": "anon"},
    )
    longitude, latitude = np.meshgrid(era5.longitude.values, era5.latitude.values)
    peak = None
    for when in pd.date_range("2024-07-22", periods=24, freq="h"):
        hour = era5[list(FIELDS.values())].sel(time=when).load()
        fields = {name: hour[source].values for name, source in FIELDS.items()}
        end = when.to_pydatetime()
        cossza = solar.cos_solar_zenith_angle_integrated(
            end - dt.timedelta(hours=1), end, latitude, longitude
        )
        ssrd, ssr, strd, strr, fdir = (
            fields[name] / 3600.0 for name in ("ssrd", "ssr", "strd", "str", "fdir")
        )
        radiant = tf.calculate_mean_radiant_temperature(
            ssrd, ssr, tf.approximate_dsrp(fdir, cossza), strd, fdir, strr, cossza
        )
        speed = wind.speed(fields["u10"], fields["v10"])
        speed = np.where(speed > 17.0, np.nan, np.maximum(speed, 0.5))
        utci = tf.kelvin_to_celsius(
            tf.calculate_utci(fields["t2m"], speed, radiant, fields["d2m"])
        )
        peak = utci if peak is None else np.fmax(peak, utci)
        print(f"Processed {when}", flush=True)
    if peak is None:
        raise ValueError("No ERA5 hours were processed.")
    heat = pd.DataFrame(
        {
            "longitude": longitude.ravel().round(2),
            "latitude": latitude.ravel().round(2),
            "utci_max_c": peak.ravel(),
        }
    )
    if heat.duplicated(["longitude", "latitude"]).any() or heat.utci_max_c.isna().all():
        raise ValueError(
            "The calculated UTCI grid is empty or has duplicate coordinates."
        )
    heat.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
