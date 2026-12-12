# Decision memo: switch the overnight rebalancing plan to a station forecast

**To:** Head of Operations, bike share
**Decision needed:** whether to pilot a forecast-based 04:00 rebalancing plan in place of the current static rule
**Evidence:** Citi Bike, New York, 2024: 44.2 million trips, 1,836 stations, nine held-out months (April to December)

## Recommendation

Pilot the forecast plan at the busiest three quarters of stations for eight weeks, keeping the current rule at the quietest quarter. At no extra cost in bikes or crew time, it should cut departures that find an empty station by about **15%**.

## Why

| | Static rule (today) | Forecast plan | Change |
|---|---|---|---|
| Departures that find no bike, per day | 3,773 | 3,207 | **−15.0%** (95% CI −13.6% to −16.7%) |
| Arrivals that find no free dock, per day | 3,376 | 3,052 | **−9.6%** (95% CI −8.5% to −10.6%) |
| Bikes placed at 04:00 for the same service | 100% | 91.8% | **about 1,190 fewer a day** |

- The static rule is each station's average need on the same weekday over the past four weeks. The forecast adds weather, holidays, seasonality and recent trends, and is checked only on days it never saw.
- Weather is the largest single driver the static rule ignores: heavy rain cuts trips by 42%, and a 5 °C day has 58% of the trips of a 22 °C day.
- The result holds with realistic weather-forecast error (−14.6%), without holidays (−14.9%) and with a simpler statistical model (−14.9%).

## What it will not do

- **Quiet stations:** the forecast is 5% *worse* than the rule at the quietest quarter of stations, which is why the pilot excludes them.
- **Most misses remain:** even a plan with perfect hindsight would leave 20% of today's misses, and the forecast captures only part of the rest. Intraday rebalancing is still needed.
- **Hidden demand:** need is measured from trips that happened. Riders who found an empty station and walked away are not counted, so the true benefit is probably larger at chronically empty stations.

## Pilot design

1. Pick 300 busy stations; alternate weeks between the forecast plan and the static rule (switchback), same total bikes.
2. Measure from dock-status data: minutes each station spends empty or full between 07:00 and 20:00, and departures lost.
3. Go/no-go after eight weeks: proceed if empty-station minutes fall by at least 8% (half the backtested effect) with the bootstrap interval excluding zero.

## Cost and risk

Model retraining is a monthly batch job on existing trip and weather feeds; the plan is a list of target bikes per station that dispatch already uses. If the forecast misbehaves, dispatch falls back to the static rule the same morning.

*Toronto (Bike Share Toronto) runs through the same pipeline; its numbers will be added once its 2024 file is loaded.*
