"""Bike-share demand forecasting and rebalancing: shared library code."""

CITIES = {
    "nyc": {
        "label": "New York (Citi Bike)",
        "tz": "America/New_York",
        "isd_station": "725053-94728",   # Central Park
        "ghcn_station": "USW00094728",   # Central Park
        "holidays": ("US", "NY"),
    },
    "toronto": {
        "label": "Toronto (Bike Share Toronto)",
        "tz": "America/Toronto",
        "isd_station": "712650-99999",   # Billy Bishop / Toronto City Centre
        "ghcn_station": "CA006158355",   # Toronto City
        "holidays": ("CA", "ON"),
    },
}

YEAR = 2024
DAY_START_HOUR = 4  # operating day runs 04:00 -> 03:59; overnight rebalancing ends before 04:00
