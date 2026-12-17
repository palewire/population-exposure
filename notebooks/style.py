"""A plain, shared chart style for the example notebooks.

Import this module in a notebook, call `apply()` once, and every Altair chart
afterward gets the same fonts, colors and spacing. The look is deliberately
austere: grey text, light grid lines, and one orange for the thing to look at.
"""

from pathlib import Path

import altair as alt

ORANGE = "#fa6400"
DARK = "#222222"
MID = "#757575"
LIGHT = "#d9d9d9"
BACKGROUND = "#ffffff"
FONT = "Arial, Helvetica, sans-serif"

# A light-to-dark orange scale for amounts.
SEQUENTIAL = ["#fff1e6", "#fed1a8", "#fda265", "#fa6400", "#b84a00", "#5c2500"]

OUTPUT_DIRECTORY = Path(__file__).parent / "charts"


def _theme() -> alt.theme.ThemeConfig:
    """Build the Altair settings for the shared look.

    Returns:
        The Altair theme settings as a dictionary.

    Examples:
        >>> _theme()["config"]["view"]["stroke"]
        'transparent'
    """
    return {
        "config": {
            "background": BACKGROUND,
            "font": FONT,
            "view": {"stroke": "transparent"},
            "title": {
                "anchor": "start",
                "color": DARK,
                "fontSize": 20,
                "fontWeight": "bold",
                "subtitleColor": MID,
                "subtitleFontSize": 14,
                "offset": 12,
            },
            "axis": {
                "domain": False,
                "gridColor": LIGHT,
                "labelColor": MID,
                "labelFontSize": 12,
                "tickColor": LIGHT,
                "titleColor": MID,
                "titleFontSize": 12,
                "titleFontWeight": "normal",
            },
            "legend": {
                "labelColor": MID,
                "labelFontSize": 12,
                "titleColor": MID,
                "titleFontSize": 12,
                "titleFontWeight": "normal",
            },
            "range": {"category": [ORANGE, DARK, MID, LIGHT], "ramp": SEQUENTIAL},
            "mark": {"color": ORANGE},
        }
    }


def apply() -> None:
    """Turn on the shared chart style for every Altair chart that follows.

    Examples:
        >>> apply()
        >>> alt.theme.active
        'population_exposure'
    """
    alt.theme.register("population_exposure", enable=True)(_theme)


def save(chart: alt.TopLevelMixin, name: str) -> list[Path]:
    """Save a chart as an interactive web page and as a PNG picture.

    The files go in `notebooks/charts/`. The web page keeps the tooltips and
    zoom. The PNG is for places that cannot show an interactive chart, such as
    social media.

    Args:
        chart: The Altair chart to save.
        name: The file name without an extension, such as `ridgecrest`.

    Returns:
        The paths of the files that were written.

    Examples:
        >>> chart = alt.Chart(alt.Data(values=[{"x": 1}])).mark_point()
        >>> [path.suffix for path in save(chart, "doctest-example")]  # doctest: +SKIP
        ['.html', '.png']
    """
    OUTPUT_DIRECTORY.mkdir(exist_ok=True)
    html_path = OUTPUT_DIRECTORY / f"{name}.html"
    png_path = OUTPUT_DIRECTORY / f"{name}.png"
    chart.save(html_path)
    chart.save(png_path, scale_factor=2)
    return [html_path, png_path]
