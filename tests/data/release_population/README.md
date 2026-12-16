# Release population check data

- `united_states_50m.geojson`: the United States outline from Natural Earth
  1:50m Admin 0 Countries, version 5.1.1 (public domain,
  https://www.naturalearthdata.com/). Only the `ADM0_A3 == "USA"` feature is
  kept, unchanged, with its code and name.
- `expected_totals.json`: the people counted for the whole world and inside
  that outline, for every catalog source and year, written by
  `scripts/update_release_totals.py` from a cache of checked files. Each entry
  records the file's SHA-256 fingerprint, so a number always belongs to one
  exact file.
