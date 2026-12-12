# Bike-share demand forecasting and rebalancing (New York and Toronto)

**A day-ahead, station-level forecast would cut "empty station" misses at Citi Bike by 15% (95% CI 14% to 17%) with the same number of bikes placed overnight, or hold today's service with 8% fewer bikes positioned.** The gain comes from the busiest three quarters of stations; at the quietest quarter the forecast does slightly worse than the simple rule, so those stations should keep it.

Backtested on 44.2 million Citi Bike trips in 2024, nine held-out months (April to December), 1,836 stations. Toronto (Bike Share Toronto) runs through the same pipeline; see [Toronto status](#toronto-status).

![Shortfall by overnight budget](outputs/figures/budget_curves.png)

**Interactive dashboard:** [live version](https://claude.ai/artifact/2Tcta7p81hr3PfyXgxsqgs), or open `dashboard/index.html` (one self-contained file, rebuilt by `make dashboard`).

## Business questions and answers

| Question | Answer (New York, Apr to Dec 2024 test months) |
|---|---|
| How much does a forecast beat the rule operators use today? | Departures that find no bike fall from 3,773 to 3,207 a day (**−15.0%**, CI −13.6% to −16.7%). Arrivals that find no dock fall **9.6%** (CI 8.5% to 10.6%). |
| Can the same service be had for less? | Yes: the forecast plan matches the static plan's service with **8.2% fewer bikes** placed at 04:00, about 1,190 a day. |
| Is the hourly forecast actually better than simple baselines? | WAPE **32.7%** vs 40.7% for the best baseline (same hour, last 7 days); Diebold-Mariano p < 1e-8 against every baseline. |
| Does weather matter? | Heavy rain (>15 mm) cuts daily trips **42%** (CI 32% to 50%), light rain 11%. A cold day (5 °C) has 58% of the trips of a 22 °C day. Removing weather from the model raises WAPE from 32.7% to 37.1%, and on wet days from 45% to 55%. |
| Where does the gain come from? | Busiest quarter of stations −19%, middle half −16%, **quietest quarter +5% (worse)**. |
| How much is left on the table? | A perfect-hindsight plan with the same budget would remove 80% of the shortfall. Most of the remaining misses are day-to-day noise a 04:00 plan cannot see, so intraday rebalancing is still needed. |

## What I recommend

1. **Replace the static overnight plan with the forecast plan at the busiest three quarters of stations**, keep the static rule at the quietest quarter. Expected effect: about 15% fewer empty-station misses at no extra cost.
2. **Allocate by the forecast mean.** Allocating by the full predictive distribution (newsvendor) adds only 0.4 points over the mean and leaves *more* stations short (695 vs 664 a day), so it is not worth the complexity.
3. **Feed tomorrow's weather forecast in.** The gain survives realistic forecast error (hourly WAPE 33.5% instead of 32.7%; shortfall cut 14.6% instead of 15.0%).
4. Retrain monthly: the gain grows with history, from 6% in April (three months of training data) to 15% to 22% from July on.

One-page memo for an operations lead: [docs/decision_memo.md](docs/decision_memo.md).

## Approach

```
raw trips (Citi Bike, Bike Share Toronto) + NOAA weather
        │  bikeshare/ingest.py, weather.py   (DuckDB, both publishers' schemas)
        ▼
data/interim/<city>/station_hour.parquet, weather_*.parquet, audit.json
        │  dbt (DuckDB): staging ─► intermediate ─► marts, 64 data tests
        ▼
fct_station_hour · fct_station_day (need) · dim_stations · mart_city_daily
        │  analysis/run_analysis.py
        ▼
rolling-origin backtests ─► allocation policies ─► bootstrap CIs ─► outputs/
        │  make_figures.py, build_dashboard.py
        ▼
outputs/figures/*.png, dashboard/index.html
```

**What a station needs.** An operating day runs 04:00 to 03:59. For each station-day, *bikes needed* is the largest running deficit of departures over arrivals since 04:00: the number of bikes the station must hold at 04:00 to never run empty without intraday help. *Docks needed* is the mirror image for full stations. This turns trip data into the quantity a rebalancing crew actually acts on.

**Forecasts.**
- *Hourly departures* for the 100 busiest stations per city: one gradient-boosted model (Poisson loss) across stations, with calendar, lags (24 h, 168 h, same-hour 7-day mean, previous-day total), station hour profile and weather. 80% intervals come from quantile models, then split-conformal calibration on the latest 28 days.
- *Station-day need* for every modelled station: a Poisson-loss boosted model for the mean, with a negative-binomial dispersion estimated by decile of the mean on the latest 28 days, giving a full predictive distribution.

**Backtest.** Rolling origin by month: train on January to month m−1, test on month m, for m = April to December. No test day ever informs its own model. Weather is the observed weather of the test day (a day-ahead forecast in production); a robustness run perturbs it with realistic forecast errors.

**Baselines.** Same hour yesterday, same hour last week, same hour 7-day mean, station hour profile; for daily need, the **static plan**: each station's average need on the same weekday over the past four weeks, which is the kind of rule operators use.

**Policies.** Each morning the budget (number of bikes or docks to have at the modelled stations at 04:00) is fixed at the static plan's total, then shared out by: the static plan; the forecast mean (proportional, largest remainder); the forecast distribution (greedy multi-station newsvendor on P(need ≥ k)); and perfect hindsight. Shortfall = Σ max(0, need − plan). Budgets from 60% to 160% of today's give the curves above.

**Statistics.**
- Uncertainty on the shortfall reduction: moving-block bootstrap over test days (7-day blocks, 2,000 replications), so weekly correlation is kept.
- Forecast comparison: Diebold-Mariano on daily absolute-error sums, Newey-West variance with the Harvey-Leybourne-Newbold correction.
- Weather effect: negative-binomial GLM of city daily trips on weekday, holiday, month, a spline in temperature, rain bands and wind, with HAC (Newey-West, 7 lags) errors.

## Robustness

| Check | Bike shortfall cut vs static (95% CI) |
|---|---|
| Main result | 15.0% (13.6% to 16.7%) |
| Poisson instead of negative binomial | 14.9% (13.5% to 16.6%) |
| Weather forecast error injected | 14.6% (13.2% to 16.2%) |
| Holidays excluded | 14.9% (13.4% to 16.5%) |
| Docks instead of bikes | 9.6% (8.5% to 10.6%) |
| By month | 6% (Apr) rising to 15% to 22% (Jul to Dec) |

Calibration: the negative-binomial 80% interval for daily need covers 88.6% of station-days (Poisson only 68.1%, too narrow). Hourly conformal 80% intervals cover 82.8% overall, 75% to 90% by month.

## Toronto status

The pipeline reads Bike Share Toronto's file layout (cp1252 CSVs inside a zip, `Trip  Duration` header, minute-precision timestamps, Ontario holidays) and runs end to end on synthetic Toronto files in CI. The 2024 ridership file comes from the City of Toronto Open Data portal, which this build environment could not reach, so the numbers above are New York only. With network access, `make data && make all` adds Toronto everywhere: the analysis, a two-city comparison table in `outputs/results.json`, the figures and the dashboard. No code changes are needed.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make data   # ~5.7 GB of trips + NOAA weather into data/raw (not committed)
make all    # ingest → dbt build (with tests) → analysis → figures → dashboard
make test   # unit tests
make ci     # what GitHub Actions runs: unit tests + whole pipeline on synthetic data
```

A full run takes about 20 minutes on 4 cores for New York. Set `OMP_NUM_THREADS` if other jobs share the machine.

## Repository layout

| Path | What it holds |
|---|---|
| `bikeshare/` | Ingestion, weather, features, need calculation, allocation policies, evaluation metrics |
| `dbt/` | Staging, intermediate and mart models, seeds (holidays), generic and singular data tests |
| `analysis/` | `run_analysis.py` (all numbers), `make_figures.py` |
| `dashboard/` | `template.html`, `build_dashboard.py` |
| `outputs/` | `results.json` and CSVs behind every number in this README, figures |
| `tests/` | Unit tests and the synthetic-data generator used in CI |
| `docs/decision_memo.md` | One-page memo |

## Data and licences

| Data | Source | Licence | Committed? |
|---|---|---|---|
| Citi Bike trip histories, 2024 | `s3.amazonaws.com/tripdata` | [Citi Bike Data License Agreement](https://ride.citibikenyc.com/data-sharing-policy) | No (raw); derived aggregates only |
| Bike Share Toronto ridership, 2024 | [City of Toronto Open Data](https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/) | [Open Government Licence – Toronto](https://www.toronto.ca/city-government/data-research-maps/open-data/open-data-licence/) | No |
| NOAA ISD-Lite hourly (Central Park; Billy Bishop) and GHCN-Daily (Central Park; Toronto City) | NOAA Open Data on AWS | US government work, public domain | No |

Raw files are never committed; `outputs/` holds only aggregates.

## Limitations

- **Toronto is not yet in the numbers** (see above).
- **Need is measured from trips, not dock status.** A station that ran empty records fewer departures than people wanted, so need, shortfall and the value of the forecast are all understated where stations often run dry. Station status history (GBFS) would fix this but is not published as history for 2024.
- Operator rebalancing during the day is already in the trip data as it happened; the evaluation treats the 04:00 plan as the only lever.
- Plans are compared on stations, not trucks: the cost of moving a bike between particular stations is not modelled.
- Hourly forecasts cover the 100 busiest stations per city; daily need covers every station with trips on at least 95% of days (89% of New York trip ends).
- Toronto's daily weather station is missing 8 days of precipitation (filled with 0, flagged by a dbt warning test) and reports no snowfall.

