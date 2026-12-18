"""Create a fictional quarter-degree temperature grid in ``climate.csv``.

The temperatures are simulated, not observations. Natural Earth's public
domain land boundaries add geographic variation to the example. Running this
script downloads those boundaries and writes the CSV in the current folder.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

land = gpd.read_file(
    "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_land.zip"
).geometry.union_all()
longitude, latitude = np.meshgrid(
    np.arange(-179.75, 180, 0.25),
    np.arange(-89.75, 90, 0.25),
)
temperature = (
    30
    - 0.42 * np.abs(latitude)
    + 4 * np.cos(np.radians(2 * longitude))
    + np.where(shapely.contains_xy(land, longitude, latitude), 5, 0)
)
pd.DataFrame(
    {
        "longitude": longitude.ravel(),
        "latitude": latitude.ravel(),
        "temperature": temperature.ravel(),
    }
).to_csv("climate.csv", index=False, float_format="%.2f")
