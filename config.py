# =============================================================================
# Configuration
# =============================================================================

ALL_FEATURE_COLS = [
    "Daily_Cases",
    "people_vaccinated",
    "people_fully_vaccinated",
    "daily_vaccinations",
    "ICU Occupancies",
    "retail_and_recreation_percent_change_from_baseline",
    "workplaces_percent_change_from_baseline",
    "residential_percent_change_from_baseline",
]

CUMULATIVE_COLS = {"people_vaccinated", "people_fully_vaccinated"}

SIGNED_COLS = {
    "retail_and_recreation_percent_change_from_baseline",
    "workplaces_percent_change_from_baseline",
    "residential_percent_change_from_baseline",
}

CASE_LAGS = 14
EXTRA_LAGS = [1, 7]
SPARSE_THRESHOLD = 150
