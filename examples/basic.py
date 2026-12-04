"""Add population counts to a tiny made-up footprint table."""

import pandas as pd

import population_exposure as pe

population_source = "illustrative counts"
population_year = "not applicable"
footprint = pd.DataFrame(
    {
        "cell": ["A", "B", "C", "D"],
        "county": ["North", "North", "South", "South"],
        "severity": ["warning", "watch", "warning", "advisory"],
    }
)
population = pd.DataFrame(
    {
        "cell": ["D", "B", "A", "C"],
        "population": [400.5, 200.0, 100.0, 300.25],
    }
)

print(f"{population_source} ({population_year}):")
exposed = pe.assign_population(footprint, population, cell_columns="cell")
print(exposed)
print(exposed.groupby("severity")["population"].sum())
