# Boundary files for the homepage maps

Small public files used by `scripts/docs_charts.py`.

- `cb_2023_us_state_20m.zip`: 2023 U.S. Census Bureau state boundaries,
  1:20 million, from
  <https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip>.
  U.S. government work, public domain.
- `ne_110m_coastline.zip`: Natural Earth 1:110m coastlines, from
  <https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_coastline.zip>.
  Public domain.
- `ne_50m_admin_0_countries.zip`: Natural Earth 1:50m country outlines (about
  0.8 MB), from
  <https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip>.
  Public domain. The homepage continent example and the GPW validation
  notebook use it.

The Census file also shapes the fictional Louisiana flood.

Population rasters and heat data are large and are never committed.
