"""Look through the built-in list of population sources. Nothing is downloaded."""

import population_exposure as pe

for source in pe.populations.list():
    print(source.source_id, source.supported_years)

selected = pe.populations.info("worldpop-global-1km:2020")
print(f"Population source and year: {selected.selection}")
print(selected.license)
print(selected.citation)
print(selected.download_size)
