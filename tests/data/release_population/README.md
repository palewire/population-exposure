# Release population check data

- `united_states_50m.geojson`: the United States outline from Natural Earth
  1:50m Admin 0 Countries, version 5.1.1 (public domain,
  https://www.naturalearthdata.com/). Only the `ADM0_A3 == "USA"` feature is
  kept, unchanged, with its code and name.
- `expected_totals.json`: the people counted for the whole world and inside
  that outline, for each verified catalog file, written by
  `scripts/update_release_totals.py` from a cache of checked files. Each entry
  records the file's SHA-256 fingerprint, so a number always belongs to one
  exact file.

`make release-check` counts the seven files in `RELEASE_SET` in
`tests/release_population.py`. `make release-check-all` counts every recorded
file.

The GHS-POP United States totals were recounted in December 2026 after the
package began cutting converted boundary sides into pieces no longer than one
population cell (#200). The files and world totals did not change.

WorldPop 2020 is covered using the publisher's global 1 km aggregated TIFF
(`ppp_2020_1km_Aggregated.tif`). The release check counts a one-degree world
grid and the United States outline. WorldPop years 2000 through 2019 are
deferred until their publisher files can be verified. These checks detect
changes in the package's counts for fixed input files. They do not validate
the publishers' population estimates.
