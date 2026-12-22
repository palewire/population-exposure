"""Line up population counts with a tiny made-up footprint raster."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.transform import from_origin

import population_exposure as pe

with TemporaryDirectory() as directory:
    directory_path = Path(directory)
    footprint_path = directory_path / "footprint.tif"
    population_path = directory_path / "population.tif"
    profile = {
        "driver": "GTiff",
        "width": 2,
        "height": 2,
        "count": 1,
        "crs": "EPSG:3857",
        "transform": from_origin(0, 2, 1, 1),
    }

    with rasterio.open(
        footprint_path,
        "w",
        **profile,
        dtype="int16",
        nodata=-32768,
    ) as footprint:
        footprint.write(np.array([[1, 2], [3, 4]], dtype=np.int16), 1)

    with rasterio.open(
        population_path,
        "w",
        **profile,
        dtype="float64",
        nodata=-9999,
    ) as population:
        population.write(np.array([[100, 200], [300, 400]], dtype=float), 1)

    print("illustrative population raster (reference year: not applicable):")
    exposed = pe.assign_population(footprint_path, population_path)
    print(exposed.footprint.values)
    print(exposed.population.values)

    # The result also says two things, each as a share from 0 to 1. First, how
    # much of the footprint grid the population raster reaches over. Second,
    # how much of it has real values, instead of no-data (cells with no
    # answer). A share of 1 means nothing is missing.
    print(exposed.attrs["population_assignment"]["population_coverage_fraction"])
    print(exposed.attrs["population_assignment"]["population_data_fraction"])
